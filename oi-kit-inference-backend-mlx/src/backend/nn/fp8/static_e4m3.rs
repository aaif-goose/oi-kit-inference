//! Tensor-scale E4M3FN projections. The activation kernel exposes the exact
//! unscaled dot operands to observers. Weight bytes stay packed until the dot.
use super::*;

thread_local! {
    static ROUND: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static VECTOR: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static MATRIX: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
}

pub(crate) fn round(input: &Array, scale: &Array, stream: &Stream) -> Result<Array, Exception> {
    if input.size() == 0 {
        return Ok(input.clone());
    }
    let count = i32::try_from(input.size())
        .map_err(|_| Exception::custom("E4M3 activation grid overflow"))?;
    let config = CustomKernelConfig::new()
        .with_grid([count, 1, 1])
        .with_thread_group([256, 1, 1])
        .with_output_arg(input.shape(), Dtype::Float32);
    ROUND.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "static_e4m3_round",
                ["input", "scale"],
                ["out"],
                r#"
                uint i = thread_position_in_grid.x;
                float x = metal::precise::divide(float(input[i]), scale);
                float a = min(abs(x), 448.0f);
                // Subnormals are on a fixed 2^-9 lattice. Round the other
                // values to three fraction bits, including carries into E.
                uint bits = as_type<uint>(a);
                uint rounded = (bits + 0x7ffffu + ((bits >> 20) & 1u)) & 0xfff00000u;
                float code = a < 0.015625f ? rint(a * 512.0f) / 512.0f : as_type<float>(rounded);
                out[i] = copysign(code, x);
                "#,
                "",
                true,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("round kernel")
            .apply_one_device([input, scale], &config, stream)
    })
}

pub(super) fn project(
    input: &Array,
    weight: &Array,
    scales: Option<(&Array, &Array)>,
    stream: &Stream,
) -> Result<Array, Exception> {
    let &[columns, width] = weight.shape() else {
        return Err(Exception::custom("expected a static E4M3 matrix"));
    };
    if input.shape().last() != Some(&width)
        || width <= 0
        || columns <= 0
        || weight.dtype() != Dtype::Uint8
        || input.dtype() != Dtype::Float32
    {
        return Err(Exception::custom("invalid static E4M3 projection operands"));
    }
    let rows = i32::try_from(input.size() / width as usize)
        .map_err(|_| Exception::custom("E4M3 row count overflow"))?;
    let mut shape = input.shape().to_vec();
    *shape.last_mut().expect("input width") = columns;
    if rows == 0 {
        return Array::zeros::<f32>(&shape, stream);
    }
    let (slot, name, source, grid) = if rows == 1 && width % 128 == 0 {
        (
            &VECTOR,
            "static_e4m3_vector",
            include_str!("vector.metal"),
            [128, 1 + (columns - 1) / 32, rows],
        )
    } else {
        (
            &MATRIX,
            "static_e4m3_matrix",
            include_str!("matrix.metal"),
            [128, 1 + (columns - 1) / 64, 1 + (rows - 1) / 16],
        )
    };
    let config = CustomKernelConfig::new()
        .with_template_arg_int("K", width)
        .with_template_arg_int("N", columns)
        .with_template_arg_bool("SCALED", scales.is_some())
        .with_grid(grid)
        .with_thread_group([128, 1, 1])
        .with_output_arg(shape, Dtype::Float32);
    // Input shape is runtime data, so different prefill lengths reuse a pipeline.
    let flattened = input.reshape(&[rows, width], stream)?;
    let (a, b) = match scales {
        Some((a, b)) => (a.reshape(&[], stream)?, b.reshape(&[], stream)?),
        None => (Array::from_f32(1.), Array::from_f32(1.)),
    };
    slot.with(|cell| {
        if cell.borrow().is_none() {
            let header = format!("#include <metal_simdgroup_matrix>\n{METAL_HEADER}");
            *cell.borrow_mut() = Some(MetalKernel::new(
                name,
                ["x", "weight", "act_scale", "weight_scale"],
                ["out"],
                source,
                &header,
                true,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("static E4M3 kernel")
            .apply_one_device([&flattened, weight, &a, &b], &config, stream)
    })
}

/// Evaluates selected rows in route order without expanding an expert bank.
/// Each partition retains an independent BF16 activation/weight pair.
pub(super) fn grouped(
    input: &Array,
    weight: &Array,
    scale: &Array,
    ids: &Array,
    indices: Option<&Array>,
    layout: oi_kit_inference_nn::LinearRowLayout,
    stream: &Stream,
) -> Result<Array, Exception> {
    thread_local! {static GROUPED:RefCell<Option<MetalKernel>>=const{RefCell::new(None)};}
    let ([tokens, k], [groups, n, width], [routes]) = (input.shape(), weight.shape(), ids.shape())
    else {
        return Err(Exception::custom("invalid static E4M3 group ranks"));
    };
    let (tokens, k, groups, n, routes) = (*tokens, *k, *groups, *n, *routes);
    let rows = layout
        .rows_per_partition(n as usize)
        .map_err(|e| Exception::custom(e.to_string()))? as i32;
    if tokens <= 0
        || groups <= 0
        || n <= 0
        || rows <= 0
        || k <= 0
        || k % 128 != 0
        || *width != k
        || routes <= 0
        || indices.map_or(tokens != routes, |v| v.shape() != [routes])
        || scale.shape() != [groups, n / rows, 1]
        || scale.dtype() != Dtype::Uint32
        || weight.dtype() != Dtype::Uint8
    {
        return Err(Exception::custom("invalid static E4M3 grouped storage"));
    }
    let config = CustomKernelConfig::new()
        .with_template_arg_int("K", k)
        .with_template_arg_int("N", n)
        .with_template_arg_int("GROUPS", groups)
        .with_template_arg_int("TOKENS", tokens)
        .with_template_arg_int("PART_ROWS", rows)
        .with_template_arg_bool("GATHER", indices.is_some())
        .with_grid([128, 1 + (n - 1) / 32, routes])
        .with_thread_group([128, 1, 1])
        .with_output_arg([routes, n], Dtype::Float32);
    GROUPED.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "static_e4m3_grouped",
                ["x", "weight", "scales", "experts", "indices"],
                ["out"],
                include_str!("grouped_static.metal"),
                "",
                true,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("grouped static projection")
            .apply_one_device(
                [input, weight, scale, ids, indices.unwrap_or(ids)],
                &config,
                stream,
            )
    })
}
