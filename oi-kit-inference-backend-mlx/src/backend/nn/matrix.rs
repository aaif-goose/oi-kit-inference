//! Matrix projections and their FP32 reduction policies.
#[cfg(all(feature = "metal", not(feature = "cuda"), target_vendor = "apple"))]
pub(crate) mod block_rows;
#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub(crate) mod fragments;
use oi_kit_inference_nn::arithmetic::{bf16_row_block_ends, Bf16DotGeometry};
#[cfg(all(feature = "metal", not(feature = "cuda")))]
use safemlx::Dtype;
use safemlx::{error::Exception, Array, Stream};

pub(crate) fn host_compute_stream(context: &Stream) -> Result<Stream, Exception> {
    if context.get_device()?.get_type()? == safemlx::DeviceType::Cpu {
        return Ok(context.clone());
    }
    // The native scheduler retains a worker for each evaluated CPU stream.
    // Reuse a host stream across fallback operations within an execution thread.
    thread_local! {
        static HOST: Result<Stream, Exception> =
            Stream::try_new_with_device(&safemlx::Device::new(safemlx::DeviceType::Cpu, 0));
    }
    HOST.with(|stream| {
        stream
            .as_ref()
            .cloned()
            .map_err(|error| Exception::custom(error.to_string()))
    })
}

#[cfg(target_vendor = "apple")]
pub(crate) fn host_f32_projection(
    input: &Array,
    weight: &Array,
    independent_rows: bool,
    stream: &Stream,
) -> Result<Array, Exception> {
    let width = input.dim(-1) as usize;
    let mut shape = input.shape().to_vec();
    *shape.last_mut().expect("projection feature axis") = weight.dim(0);
    let input = input.contiguous(false, stream)?.into_evaluated()?;
    let weight = weight.contiguous(false, stream)?.into_evaluated()?;
    let values = safemlx::ops::aligned_f32_projection(
        input.as_slice::<f32>(),
        weight.as_slice::<f32>(),
        width,
        independent_rows,
    )?;
    Ok(Array::from_slice(&values, &shape))
}

/// Independent FP32 row products. Metal reads the original operand storage.
pub(crate) fn independent_f32_projection(
    input: &Array,
    weight: &Array,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    row_projection(input, weight, false, stream)
}

/// Independent row projection with optional fused multiply-add on Metal.
pub(crate) fn row_projection(
    input: &Array,
    weight: &Array,
    fused: bool,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
    let _ = fused;
    if input.size() == 0 {
        return Ok(None);
    }
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    if stream.get_device()?.get_type()? == safemlx::DeviceType::Gpu {
        use safemlx::fast::{CustomKernelConfig, MetalKernel};
        use std::cell::RefCell;
        thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
        let width = input.dim(-1);
        let columns = weight.dim(0);
        let rows = i32::try_from(input.size() / width as usize)
            .map_err(|_| Exception::custom("independent FP32 projection row count overflows"))?;
        let mut shape = input.shape().to_vec();
        *shape.last_mut().expect("validated input geometry") = columns;
        let lanes = if width >= 256 { 32 } else { 16 };
        const THREADS: i32 = 128;
        let groups = THREADS / lanes;
        let config = CustomKernelConfig::new()
            .with_template_arg_int("WIDTH", width)
            .with_template_arg_int("COLUMNS", columns)
            .with_template_arg_int("LANES", lanes)
            .with_template_arg_bool("FUSED", fused)
            .with_template_arg_int("THREADS", THREADS)
            .with_grid([THREADS, (columns - 1) / groups + 1, rows])
            .with_thread_group([THREADS, 1, 1])
            .with_output_arg(shape, Dtype::Float32);
        return KERNEL.with(|cell| {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(MetalKernel::new(
                    "independent_f32_projection",
                    ["input", "weight"],
                    ["out"],
                    include_str!("independent_f32_projection.metal"),
                    "",
                    true,
                    false,
                )?);
            }
            cell.borrow()
                .as_ref()
                .expect("independent FP32 projection kernel initialized")
                .apply_one_device([input, weight], &config, stream)
                .map(Some)
        });
    }
    #[cfg(target_vendor = "apple")]
    {
        let host = host_compute_stream(stream)?;
        host_f32_projection(
            &input.as_dtype(safemlx::Dtype::Float32, &host)?,
            &weight.as_dtype(safemlx::Dtype::Float32, &host)?,
            true,
            &host,
        )
        .map(Some)
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let _ = (input, weight, stream);
        Ok(None)
    }
}

/// Geometry-selected dot order retained across query tiles. Small products use
/// sequential accumulation; larger score products use the fixed row reduction.
/// Ordinary value GEMM remains independently selected. Batch/head axes do not
/// contribute to the small-product cutoff.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BatchedDotReduction {
    Native,
    Row32,
    Sequential,
}

impl BatchedDotReduction {
    pub(crate) fn for_scores(geometry: Bf16DotGeometry) -> Self {
        if geometry.uses_sequential() {
            Self::Sequential
        } else {
            Self::Row32
        }
    }

    pub(crate) fn for_native_values(geometry: Bf16DotGeometry) -> Self {
        if geometry.uses_sequential() {
            Self::Sequential
        } else {
            Self::Native
        }
    }
}

fn row_dot(width: usize, product: impl Fn(usize) -> f32) -> f32 {
    let [block_end, tail_end] = bf16_row_block_ends(width);
    let mut k = 0;
    let mut lanes = [0.0_f32; 32];
    while k < block_end {
        for (lane, partial) in lanes.iter_mut().enumerate() {
            *partial += product(k + lane);
        }
        k += 32;
    }
    for width in [16, 8, 4] {
        for lane in 0..width {
            lanes[lane] += lanes[lane + width];
        }
    }
    let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    let mut tail = [0.0_f32; 4];
    while k < tail_end {
        for (lane, partial) in tail.iter_mut().enumerate() {
            *partial += product(k + lane);
            *partial += product(k + lane + 4);
        }
        k += 8;
    }
    sum += (tail[0] + tail[1]) + (tail[2] + tail[3]);
    while k < width {
        sum += product(k);
        k += 1;
    }
    sum
}

/// Reference-ordered CPU BF16 dots with one final cast. Native GEMM can change
/// a BF16 tie when physical strides change. Shared KV heads stay unreplicated;
/// bounded BF16 layouts are borrowed and products convert in registers.
pub(crate) fn ordered_bf16_batched_product(
    lhs: &Array,
    rhs: &Array,
    reduction: BatchedDotReduction,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    use safemlx::{DeviceType, Dtype};
    if !matches!(
        reduction,
        BatchedDotReduction::Sequential | BatchedDotReduction::Row32
    ) || lhs.dtype() != Dtype::Bfloat16
        || rhs.dtype() != Dtype::Bfloat16
        || stream.get_device()?.get_type()? != DeviceType::Cpu
    {
        return Ok(None);
    }
    if lhs.ndim() != 4
        || rhs.ndim() != 4
        || lhs.dim(0) != rhs.dim(0)
        || rhs.dim(1) <= 0
        || lhs.dim(1) % rhs.dim(1) != 0
        || lhs.dim(3) != rhs.dim(2)
    {
        return Err(Exception::custom("invalid ordered batched BF16 geometry"));
    }
    let (batch, heads, rows, width) = (
        lhs.dim(0) as usize,
        lhs.dim(1) as usize,
        lhs.dim(2) as usize,
        lhs.dim(3) as usize,
    );
    let (physical_heads, columns) = (rhs.dim(1) as usize, rhs.dim(3) as usize);
    let left = lhs.evaluated()?;
    let right = rhs.evaluated()?;
    let left = left.indexed_reader::<half::bf16, 4>()?;
    let right = right.indexed_reader::<half::bf16, 4>()?;
    let count = batch
        .checked_mul(heads)
        .and_then(|n| n.checked_mul(rows))
        .and_then(|n| n.checked_mul(columns))
        .ok_or_else(|| Exception::custom("ordered product size overflow"))?;
    let mut output = vec![half::bf16::ZERO; count];
    for b in 0..batch {
        for h in 0..heads {
            for row in 0..rows {
                for column in 0..columns {
                    let group = h / (heads / physical_heads);
                    let product =
                        |k| left([b, h, row, k]).to_f32() * right([b, group, k, column]).to_f32();
                    let sum = if reduction == BatchedDotReduction::Row32 {
                        row_dot(width, product)
                    } else {
                        let mut sum = 0.0_f32;
                        for k in 0..width {
                            sum += product(k);
                        }
                        sum
                    };
                    output[((b * heads + h) * rows + row) * columns + column] =
                        half::bf16::from_f32(sum);
                }
            }
        }
    }
    Ok(Some(Array::from_slice(
        &output,
        &[lhs.dim(0), lhs.dim(1), lhs.dim(2), rhs.dim(3)],
    )))
}

/// Supplies the native row-dot mechanism when its dtype and device apply.
/// Weights remain row-major, including the leading bank axis for selected rows.
pub(crate) fn bf16_row_projection(
    input: &Array,
    weight: &Array,
    groups: Option<(&Array, bool)>,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    bf16_projection(input, weight, groups, false, None, stream, groups.is_none())
}

/// Reduced-precision column-major affine dot order. Parameters retain packed
/// BF16 storage; CPU borrowing converts individual products in registers only.
pub(crate) fn bf16_column_projection(
    input: &Array,
    weight: &Array,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    ordered_bf16_affine(input, weight, None, true, stream)
}

#[cfg(target_vendor = "apple")]
pub(crate) const AFFINE_WORKERS: usize = 8;
#[cfg(target_vendor = "apple")]
pub(crate) const AFFINE_TILE_ELEMENTS: usize = 262_144;

/// Complete a BF16 affine with one output rounding, or widen bounded
/// tiles for a bias-free single-row FP32 projection on Apple CPUs.
pub(crate) fn bf16_affine_projection(
    input: &Array,
    weight: &Array,
    bias: Option<&Array>,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    // Accelerate's one-row FP32 dot order depends on the weight address.
    // Convert whole rows in bounded tiles and use aligned BLAS operands.
    // Keep multi-row GEMM and reduced-precision arithmetic unchanged.
    #[cfg(target_vendor = "apple")]
    if input.dtype() == safemlx::Dtype::Float32
        && weight.dtype() == safemlx::Dtype::Bfloat16
        && bias.is_none()
        && input.ndim() > 0
        && input.size() > 0
        && input.size() == input.dim(-1) as usize
        && weight.ndim() == 2
        && weight.dim(1) == input.dim(-1)
        && weight.strides() == [input.size(), 1]
        && stream.get_device()?.get_type()? == safemlx::DeviceType::Cpu
    {
        let width = input.size();
        let mut shape = input.shape().to_vec();
        *shape.last_mut().expect("nonempty projection shape") = weight.dim(0);
        let x = input.contiguous(false, stream)?.into_evaluated()?;
        let w = weight.clone().into_evaluated()?;
        use rayon::prelude::*;

        let input = x.as_slice::<f32>();
        let weights = w.as_slice::<half::bf16>();
        let mut values = vec![0.0; weight.dim(0) as usize];
        // Accelerate also selects a reduction by matrix height. Schedule
        // whole tiles so only the last product can have a partial height.
        let tile_rows = (AFFINE_TILE_ELEMENTS / width).max(1);
        let tiles = values.len().div_ceil(tile_rows);
        let tasks = rayon::current_num_threads().min(AFFINE_WORKERS);
        let task_rows = tiles.div_ceil(tasks).max(1) * tile_rows;
        values
            .par_chunks_mut(task_rows)
            .zip(weights.par_chunks(task_rows * width))
            .try_for_each(|(dest, source)| -> Result<(), Exception> {
                let tile = tile_rows * width;
                let mut scratch = vec![0.0f32; tile.min(source.len()) + 15];
                let start = scratch.as_ptr().align_offset(64);
                for (out, rows) in dest.chunks_mut(tile_rows).zip(source.chunks(tile)) {
                    let wide = &mut scratch[start..start + rows.len()];
                    let (blocks, tail) = rows.as_chunks::<16>();
                    let (converted, rest) = wide.as_chunks_mut::<16>();
                    for (dst, src) in converted.iter_mut().zip(blocks) {
                        *dst = src.map(half::bf16::to_f32);
                    }
                    for (dst, src) in rest.iter_mut().zip(tail) {
                        *dst = src.to_f32();
                    }
                    out.copy_from_slice(&safemlx::ops::aligned_f32_projection(
                        input, wide, width, false,
                    )?);
                }
                Ok(())
            })?;
        return Ok(Some(Array::from_slice(&values, &shape)));
    }
    ordered_bf16_affine(input, weight, bias, false, stream)
}

fn ordered_bf16_affine(
    input: &Array,
    weight: &Array,
    bias: Option<&Array>,
    columns_order: bool,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    use safemlx::{DeviceType, Dtype};
    if input.dtype() != Dtype::Bfloat16 || weight.dtype() != Dtype::Bfloat16 {
        return Ok(None);
    }
    if input.ndim() < 2
        || weight.ndim() != 2
        || input.dim(-1) != weight.dim(1)
        || bias.is_some_and(|value| value.shape() != [weight.dim(0)])
    {
        return Err(Exception::custom("invalid ordered affine geometry"));
    }
    if stream.get_device()?.get_type()? != DeviceType::Cpu {
        let contiguous_input = input.contiguous(false, stream)?;
        let contiguous_weight = weight.contiguous(false, stream)?;
        let contiguous_bias = bias
            .map(|value| value.contiguous(false, stream))
            .transpose()?;
        if let Some(output) = bf16_projection(
            &contiguous_input,
            &contiguous_weight,
            None,
            columns_order,
            contiguous_bias.as_ref(),
            stream,
            false,
        )? {
            return Ok(Some(output));
        }
        let cpu = host_compute_stream(stream)?;
        let host_input = input.copy(&cpu)?;
        let host_weight = weight.copy(&cpu)?;
        let host_bias = bias.map(|value| value.copy(&cpu)).transpose()?;
        return ordered_bf16_affine(
            &host_input,
            &host_weight,
            host_bias.as_ref(),
            columns_order,
            &cpu,
        )?
        .map(|value| value.copy(stream))
        .transpose();
    }
    let width = input.dim(-1) as usize;
    let rows = input.size() / width;
    let columns = weight.dim(0) as usize;
    let left = input.contiguous(false, stream)?.into_evaluated()?;
    let right = weight.contiguous(false, stream)?.into_evaluated()?;
    let left = left.as_slice::<half::bf16>();
    let right = right.as_slice::<half::bf16>();
    let bias = bias
        .map(|value| {
            value
                .as_dtype(Dtype::Float32, stream)?
                .contiguous(false, stream)?
                .into_evaluated()
        })
        .transpose()?;
    let bias = bias.as_ref().map(|value| value.as_slice::<f32>());
    let count = rows
        .checked_mul(columns)
        .ok_or_else(|| Exception::custom("affine output size overflow"))?;
    let mut output = vec![half::bf16::ZERO; count];
    for row in 0..rows {
        for column in 0..columns {
            let product =
                |k: usize| left[row * width + k].to_f32() * right[column * width + k].to_f32();
            let mut sum = if columns_order {
                oi_kit_inference_nn::arithmetic::bf16_channel_dot(width, product)
            } else {
                row_dot(width, product)
            };
            if let Some(bias) = bias {
                sum += bias[column];
            }
            output[row * columns + column] = half::bf16::from_f32(sum);
        }
    }
    let mut shape = input.shape().to_vec();
    *shape.last_mut().expect("validated affine rank") = weight.dim(0);
    Ok(Some(Array::from_slice(&output, &shape)))
}

fn validate_projection_group_geometry(ids: &Array, rows: i32) -> Result<(), Exception> {
    if ids.ndim() != 1
        || ids.dim(0) != rows
        || !matches!(
            ids.dtype(),
            safemlx::Dtype::Int32
                | safemlx::Dtype::Uint32
                | safemlx::Dtype::Int64
                | safemlx::Dtype::Uint64
        )
    {
        return Err(Exception::custom("invalid row projection group indices"));
    }
    Ok(())
}

pub(super) fn validate_projection_groups(
    ids: &Array,
    rows: i32,
    banks: i32,
    stream: &Stream,
) -> Result<Array, Exception> {
    validate_projection_group_geometry(ids, rows)?;
    if banks <= 0 {
        return Err(Exception::custom("row projection bank is empty"));
    }
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    if (1..=32).contains(&rows)
        && matches!(ids.dtype(), Dtype::Int32 | Dtype::Uint32)
        && stream.get_device()?.get_type()? == safemlx::DeviceType::Gpu
    {
        return checked_slot_ids(ids, rows, banks, stream);
    }
    let first = Array::from_int(0).as_dtype(ids.dtype(), stream)?;
    let last = Array::from_int(banks - 1).as_dtype(ids.dtype(), stream)?;
    let invalid = ids
        .lt(&first, stream)?
        .logical_or(ids.gt(&last, stream)?, stream)?
        .any(false, stream)?;
    super::tensor::register_device_validation(
        invalid,
        "row projection group index is outside the bank",
    )?;
    // Keep unchecked native reads in bounds while the submission owns the
    // pending assertion. Clamping also preserves sorted index order.
    safemlx::ops::clip(ids, (&first, &last), stream)?.as_dtype(safemlx::Dtype::Int32, stream)
}

/// A single SIMD group returns both the safe native indices and the deferred
/// bounds assertion. Compare before narrowing so high unsigned IDs stay invalid.
#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn checked_slot_ids(
    ids: &Array,
    rows: i32,
    banks: i32,
    stream: &Stream,
) -> Result<Array, Exception> {
    use safemlx::fast::{CustomKernelConfig, MetalKernel};
    use std::cell::RefCell;
    thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    let config = CustomKernelConfig::new()
        .with_template_arg_int("ROWS", rows)
        .with_template_arg_int("BANKS", banks)
        .with_grid([32, 1, 1])
        .with_thread_group([32, 1, 1])
        .with_output_arg([rows], Dtype::Int32)
        .with_output_arg([], Dtype::Bool);
    let [safe, invalid]: [Array; 2] = KERNEL
        .with_borrow_mut(|kernel| {
            if kernel.is_none() {
                *kernel = Some(MetalKernel::new(
                    "checked_slot_ids",
                    ["ids"],
                    ["safe", "invalid"],
                    r#"
                uint lane = thread_position_in_grid.x;
                bool outside = false;
                if (lane < ROWS) {
                    auto id = ids[lane];
                    outside = uint(id) >= uint(BANKS);
                    safe[lane] = id < 0 ? 0 : int(min(uint(id), uint(BANKS - 1)));
                }
                bool any_invalid = simd_any(outside);
                if (lane == 0) invalid[0] = any_invalid;
                "#,
                    "",
                    true,
                    false,
                )?);
            }
            kernel
                .as_ref()
                .expect("slot validation initialized")
                .apply_device([ids], &config, stream)
        })?
        .try_into()
        .map_err(|_| Exception::custom("slot validation requires two outputs"))?;
    super::tensor::register_device_validation(
        invalid,
        "row projection group index is outside the bank",
    )?;
    Ok(safe)
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn row_dot_load_steps(width: i32, columns: i32) -> i32 {
    if columns > 128 || width < 256 {
        1
    } else if width >= 4096 {
        16
    } else {
        8
    }
}

fn bf16_projection(
    input: &Array,
    weight: &Array,
    groups: Option<(&Array, bool)>,
    columns: bool,
    bias: Option<&Array>,
    stream: &Stream,
    tile_dense: bool,
) -> Result<Option<Array>, Exception> {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        use safemlx::{
            fast::{CustomKernelConfig, MetalKernel},
            DeviceType,
        };
        use std::cell::RefCell;
        thread_local! {
            static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        }
        let width = input.dim(-1);
        if input.dtype() != Dtype::Bfloat16
            || weight.dtype() != Dtype::Bfloat16
            || (!columns && groups.is_some() && width % 32 != 0)
            || width == 0
            || stream.get_device()?.get_type()? != DeviceType::Gpu
        {
            return Ok(None);
        }
        let rows = input.size() / width as usize;
        // Partial groups need the ordered eight-element and scalar tails.
        // Keep them on device in the single-row kernel.
        let tile_dense = tile_dense && width % 32 == 0;
        let tile_rows = tile_dense && rows > 1;
        let outputs = weight.dim(-2);
        if rows == 0 {
            return Ok(None);
        }
        let rows =
            i32::try_from(rows).map_err(|_| Exception::custom("matrix row count overflow"))?;
        if weight.dim(-1) != width || weight.ndim() != if groups.is_some() { 3 } else { 2 } {
            return Err(Exception::custom("invalid row projection geometry"));
        }
        if columns
            && groups.is_none()
            && bias.is_none()
            && (4..=32).contains(&width)
            && width % 4 == 0
            && outputs >= 32
            // The vector tile binds both operands in Metal device address space.
            && (rows >= 32 || (outputs >= 1024 && input.size() >= 8))
        {
            return bf16_short_column_projection(input, weight, rows, outputs, stream).map(Some);
        }
        // A single activation row has no reuse across rows. Give each
        // output a full SIMD group and overlap eight loads per lane without
        // changing its stride-32 accumulation order or the bias epilogue.
        let vector = rows == 1
            && groups.is_none()
            && !columns
            && (512..=8192).contains(&width)
            && width % 32 == 0
            && (128..=8192).contains(&outputs)
            && outputs % 4 == 0;
        let tile_dense = tile_dense && !vector;
        // A wide, short projection amortizes a partial output tile over many full ones.
        if tile_dense && (1..=4).contains(&rows) && outputs >= 4096 && outputs % 32 != 0 {
            return bf16_paired_row_tile(input, weight, rows, width, outputs, stream).map(Some);
        }
        let paired_rows = rows > 1 && outputs % 32 == 0;
        if tile_dense
            && (rows == 1 || paired_rows || rows >= 8)
            && outputs >= 64
            && outputs % 8 == 0
        {
            return bf16_row_tile(
                input,
                weight,
                rows,
                width,
                outputs,
                RowProjectionTile::Dense,
                None,
                stream,
            )
            .map(Some);
        }
        let ids = match groups {
            Some((ids, sorted)) => {
                let banks = weight.dim(0);
                let ids = validate_projection_groups(ids, rows, banks, stream)?;
                if outputs >= 64 && outputs % 4 == 0 {
                    return bf16_group_tile(input, weight, &ids, sorted, None, stream).map(Some);
                }
                ids
            }
            None => Array::from_slice(&[0i32], &[1]),
        };
        let bias_values = bias
            .cloned()
            .unwrap_or_else(|| Array::from_slice(&[0f32], &[1]));
        let config = CustomKernelConfig::new()
            .with_template_arg_int(
                "LOAD_STEPS",
                if vector {
                    8
                } else if rows == 1 {
                    row_dot_load_steps(width, outputs)
                } else {
                    1
                },
            )
            .with_template_arg_int("BIAS", i32::from(bias.is_some()))
            .with_template_arg_int("WIDTH", width)
            .with_template_arg_int("COLUMNS", i32::from(columns))
            .with_template_arg_int("OUTPUTS", outputs)
            .with_template_arg_int("GROUPED", i32::from(groups.is_some()))
            // Each lane reuses one weight load across four independent dots.
            .with_template_arg_int("TILE_ROWS", i32::from(tile_rows))
            .with_template_arg_int("ROWS", if tile_rows { rows } else { 0 })
            .with_grid([
                32,
                if tile_rows { (rows - 1) / 4 + 1 } else { rows },
                outputs,
            ])
            .with_thread_group([32, 1, if vector { 4 } else { 1 }])
            .with_output_arg([rows, outputs], Dtype::Bfloat16);
        let mut output = KERNEL.with(|cell| -> Result<Vec<Array>, Exception> {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(MetalKernel::new(
                    "bf16_row_projection", ["input", "weight", "groups", "bias"], ["output"],
                    concat!(
                        "uint lane = thread_position_in_grid.x;",
                        "uint col = thread_position_in_grid.z;",
                        "uint row = thread_position_in_grid.y;",
                        "uint group = GROUPED ? uint(groups[row]) : 0;",
                        "size_t base = (size_t(group) * OUTPUTS + col) * WIDTH;",
                        "if (TILE_ROWS) {",
                        " row *= 4;",
                        " float a=0.0f, b=0.0f, c=0.0f, d=0.0f;",
                        " for (uint k=lane; k<WIDTH; k+=32) {",
                        "   float w=float(weight[base+k]);",
                        "   a += float(input[size_t(row+0)*WIDTH+k])*w;",
                        "   if(row+1<ROWS) b += float(input[size_t(row+1)*WIDTH+k])*w;",
                        "   if(row+2<ROWS) c += float(input[size_t(row+2)*WIDTH+k])*w;",
                        "   if(row+3<ROWS) d += float(input[size_t(row+3)*WIDTH+k])*w;",
                        " }",
                        " a += simd_shuffle_down(a,16);",
                        " a += simd_shuffle_down(a,8);",
                        " a += simd_shuffle_down(a,4);",
                        " float a1=simd_shuffle(a,1), a2=simd_shuffle(a,2), a3=simd_shuffle(a,3);",
                        " b += simd_shuffle_down(b,16);",
                        " b += simd_shuffle_down(b,8);",
                        " b += simd_shuffle_down(b,4);",
                        " float b1=simd_shuffle(b,1), b2=simd_shuffle(b,2), b3=simd_shuffle(b,3);",
                        " c += simd_shuffle_down(c,16);",
                        " c += simd_shuffle_down(c,8);",
                        " c += simd_shuffle_down(c,4);",
                        " float c1=simd_shuffle(c,1), c2=simd_shuffle(c,2), c3=simd_shuffle(c,3);",
                        " d += simd_shuffle_down(d,16);",
                        " d += simd_shuffle_down(d,8);",
                        " d += simd_shuffle_down(d,4);",
                        " float d1=simd_shuffle(d,1), d2=simd_shuffle(d,2), d3=simd_shuffle(d,3);",
                        " if(lane==0) {",
                        "   output[size_t(row+0)*OUTPUTS+col]=bfloat16_t((a+a1)+(a2+a3));",
                        "   if(row+1<ROWS) output[size_t(row+1)*OUTPUTS+col]=bfloat16_t((b+b1)+(b2+b3));",
                        "   if(row+2<ROWS) output[size_t(row+2)*OUTPUTS+col]=bfloat16_t((c+c1)+(c2+c3));",
                        "   if(row+3<ROWS) output[size_t(row+3)*OUTPUTS+col]=bfloat16_t((d+d1)+(d2+d3));",
                        " } return;",
                        "}",
                        "float sum = 0.0f;",
                        "if (COLUMNS) {",
                        " if(lane<4) { for(uint k=lane; k+3-lane<WIDTH; k+=4) sum+=float(input[size_t(row)*WIDTH+k])*float(weight[base+k]); }",
                        " if(lane==0) { for(uint k=(WIDTH/4)*4; k<WIDTH; ++k) sum+=float(input[size_t(row)*WIDTH+k])*float(weight[base+k]); }",
                        " float s1=simd_shuffle(sum,1), s2=simd_shuffle(sum,2), s3=simd_shuffle(sum,3);",
                        " if(lane==0) { float result=((sum+s1)+s2)+s3; output[size_t(row)*OUTPUTS+col]=bfloat16_t(BIAS ? result+float(bias[col]) : result); }",
                        " return; }",
                        "sum = row_dot32_chain<(WIDTH / 32) * 32, LOAD_STEPS>(input + size_t(row) * WIDTH, weight + base, lane);",
                        "sum += simd_shuffle_down(sum, 16);",
                        "sum += simd_shuffle_down(sum, 8);",
                        "sum += simd_shuffle_down(sum, 4);",
                        "float s1 = simd_shuffle(sum, 1);",
                        "float s2 = simd_shuffle(sum, 2);",
                        "float s3 = simd_shuffle(sum, 3);",
                        "if (lane == 0) { float result=(sum+s1)+(s2+s3);",
                        " if constexpr (WIDTH % 32 != 0) {",
                        "   float tail[4]={0.f,0.f,0.f,0.f};",
                        "   for (uint k=(WIDTH/32)*32; k<(WIDTH/8)*8; ++k)",
                        "     tail[k%4] += float(input[size_t(row)*WIDTH+k])*float(weight[base+k]);",
                        "   result += (tail[0]+tail[1])+(tail[2]+tail[3]);",
                        "   for (uint k=(WIDTH/8)*8; k<WIDTH; ++k)",
                        "     result += float(input[size_t(row)*WIDTH+k])*float(weight[base+k]);",
                        " }",
                        " output[size_t(row)*OUTPUTS+col]=bfloat16_t(BIAS ? result+float(bias[col]) : result); }"
                    ), include_str!("matrix/row_dot32.metal"), true, false,
                )?);
            }
            cell.borrow().as_ref().expect("row projection kernel initialized")
                .apply_device([input, weight, &ids, &bias_values], &config, stream)
        })?;
        let mut shape = input.shape().to_vec();
        *shape.last_mut().expect("matrix input rank") = outputs;
        output
            .pop()
            .expect("row projection output")
            .reshape(&shape, stream)
            .map(Some)
    }
    #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
    {
        let _ = (input, weight, groups, columns, bias, stream, tile_dense);
        Ok(None)
    }
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
enum RowProjectionTile<'a> {
    Dense,
    Indexed(&'a Array),
    Routed {
        tiles: &'a Array,
        rows: i32,
        columns: i32,
    },
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub(super) struct NvFp4Tile<'a> {
    pub scales: &'a Array,
    pub palette: &'a Array,
    pub partitions: i32,
}

pub(crate) const BF16_EXPERT_PANEL: oi_kit_inference_core::admission::Bf16ExpertPanel =
    oi_kit_inference_core::admission::Bf16ExpertPanel {
        max_experts: 1022,
        min_selections_per_expert: 8,
        max_input_width: 4096,
        input_multiple: std::num::NonZeroU32::new(32).unwrap(),
        output_multiple: std::num::NonZeroU32::new(4).unwrap(),
        block_width: std::num::NonZeroU32::new(256).unwrap(),
    };

/// Sorted selections with enough reuse to share a matrix panel across routed rows.
pub(super) fn uses_expert_panel(banks: i32, selections: i32, width: i32, outputs: i32) -> bool {
    BF16_EXPERT_PANEL.supports_shape(
        banks.max(0) as u64,
        selections.max(0) as u64,
        width.max(0) as u64,
        outputs.max(0) as u64,
    )
}

/// Fused sorted-row projection for a materialized BF16 bank.
pub(super) fn try_dense_expert_panel(
    input: &Array,
    weight: &Array,
    routes: &mut super::grouping::GroupedProjectionRows<'_>,
    source_rows: Option<&Array>,
    activation: Option<oi_kit_inference_nn::GatedProductPolicy>,
    sum: Option<&super::grouped::selection::RoutedColumnSum<'_>>,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    if weight.dtype() == Dtype::Bfloat16
        && input.dtype() == Dtype::Bfloat16
        && input.ndim() == 2
        && weight.ndim() == 3
        && weight.dim(2) == input.dim(1)
        && uses_expert_panel(
            weight.dim(0),
            routes.ids.dim(0),
            input.dim(1),
            weight.dim(1),
        )
        && stream.get_device()?.get_type()? == safemlx::DeviceType::Gpu
    {
        let softcaps = activation.and_then(super::gated_arithmetic::bf16_lookup_softcaps);
        if activation.is_some() && softcaps.is_none() {
            return Ok(None);
        }
        routes.validated_ids(weight.dim(0), stream)?;
        return sorted_expert_panel(
            input.clone(),
            weight,
            routes,
            None,
            source_rows,
            softcaps,
            sum,
            stream,
        )
        .map(Some);
    }
    #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
    let _ = (input, weight, routes, source_rows, activation, sum, stream);
    Ok(None)
}

/// Reuse the sorted expert runs across a gated pair and column reductions.
#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub(super) fn sorted_expert_panel(
    input: Array,
    weight: &Array,
    routes: &mut super::grouping::GroupedProjectionRows<'_>,
    packed: Option<NvFp4Tile<'_>>,
    source_rows: Option<&Array>,
    softcaps: Option<(f32, f32)>,
    sum: Option<&super::grouped::selection::RoutedColumnSum<'_>>,
    stream: &Stream,
) -> Result<Array, Exception> {
    use safemlx::fast::{CustomKernelConfig, MetalKernel};
    use std::cell::RefCell;
    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    let rows = routes.ids.dim(0);
    let factors = softcaps
        .map(|(gate, up)| super::gated_arithmetic::bf16_gate_factors(gate, up, stream))
        .transpose()?;
    let factors = factors.as_ref();
    let outputs = weight.dim(1);
    let result_width = if factors.is_some() {
        outputs / 2
    } else {
        outputs
    };
    let width = input.dim(1);
    let pairs = fragments::pack(&input, input.dim(0), width, false, stream)?;
    drop(input);
    // One descriptor covers one wave. Each SIMD group computes eight rows
    // for eight output columns, including the final partial expert tile.
    let panel_columns = if width <= 1024 { 16 } else { 8 };
    let threads = 256 * (panel_columns / 8);
    let runs = routes.tiles(weight.dim(0), rows.min(64), stream)?;
    let scales = packed.as_ref().map_or(&runs, |tile| tile.scales);
    let palette = packed.as_ref().map_or(&runs, |tile| tile.palette);
    let project = |first: i32, count: i32| {
        let offset = Array::from_slice(&[first, count], &[2]);
        let config = CustomKernelConfig::new()
            .with_template_arg_int("PANEL_COLUMNS", panel_columns)
            .with_template_arg_int("WIDTH", width)
            .with_template_arg_int("OUTPUTS", outputs)
            .with_template_arg_int("PARTITIONS", packed.as_ref().map_or(1, |p| p.partitions))
            .with_template_arg_bool("INDEXED", source_rows.is_some())
            .with_template_arg_bool("GATED", factors.is_some())
            .with_grid([threads, 1 + (count - 1) / panel_columns, runs.dim(0) - 1])
            .with_thread_group([threads, 1, 1])
            .with_output_arg(
                [rows, if factors.is_some() { count / 2 } else { count }],
                Dtype::Bfloat16,
            );
        KERNEL.with(|cell| {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(MetalKernel::new(
                    "bf16_expert_panel",
                    [
                        "input",
                        "weight",
                        "indices",
                        "scales",
                        "palette",
                        "rows",
                        "gate_factors",
                        "up_factors",
                        "column_offset",
                    ],
                    ["output"],
                    include_str!("bf16_expert_panel.metal"),
                    concat!(
                        include_str!("nvfp4_tile_weights.metal"),
                        include_str!("matrix/expert_weights.metal"),
                        include_str!("matrix/fragment_layout.metal"),
                        include_str!("matrix/weight_panel.metal"),
                        include_str!("matrix/fragments.metal")
                    ),
                    true,
                    false,
                )?);
            }
            cell.borrow()
                .as_ref()
                .expect("initialized expert panel")
                .apply_one_device(
                    [
                        &pairs,
                        weight,
                        &runs,
                        scales,
                        palette,
                        source_rows.unwrap_or(&runs),
                        factors.map_or(palette, |f| &f[0]),
                        factors.map_or(palette, |f| &f[1]),
                        &offset,
                    ],
                    &config,
                    stream,
                )
        })
    };
    let Some(sum) = sum else {
        let output = project(0, outputs)?;
        if factors.is_some()
            && output.nbytes() > super::gated_arithmetic::MAX_LAZY_EXPERT_ACTIVATION_BYTES
        {
            if routes.funded_panel {
                // The full-panel grant covers the live gate rows and their
                // packed consumer until the reduced output completes.
                safemlx::transforms::async_eval([&output])?;
            } else {
                safemlx::transforms::eval([&output])?;
            }
        }
        return Ok(output);
    };
    let inverse = super::grouped::selection::inverse_routed_slots(sum.plan, stream)?;
    let dtype = super::grouped::selection::routed_sum_dtype(
        sum.weights.dim(1),
        result_width,
        Dtype::Bfloat16,
        sum.weights.dtype(),
    )
    .ok_or_else(|| Exception::custom("invalid routed column sum"))?;
    let mut reduced = Vec::new();
    // Settle the paired operand before the column strips reuse it; each
    // strip releases its selected-slot rows after the original-order sum.
    safemlx::transforms::eval([&pairs])?;
    for first in (0..result_width).step_by(sum.columns as usize) {
        let values = project(first, sum.columns.min(result_width - first))?;
        let output = super::grouped::selection::sum_routed_columns(
            &values,
            sum.weights,
            super::grouped::selection::RoutedSumIndices::Rows(&inverse),
            dtype,
            stream,
        )?;
        safemlx::transforms::eval([&output])?;
        reduced.push(output);
    }
    safemlx::ops::concatenate_axis(&reduced, 1, stream)
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub(super) fn bf16_group_tile(
    input: &Array,
    weight: &Array,
    ids: &Array,
    sorted: bool,
    packed: Option<NvFp4Tile<'_>>,
    stream: &Stream,
) -> Result<Array, Exception> {
    let (rows, width, outputs, banks) = (ids.dim(0), input.dim(-1), weight.dim(1), weight.dim(0));
    if packed.is_none()
        && sorted
        && input.ndim() == 2
        && uses_expert_panel(banks, rows, width, outputs)
        && i64::from(rows) * i64::from((width + 255) / 256) * 512
            <= super::grouping::GROUPED_PREFILL_WORK_BYTES as i64
    {
        let mut routes = super::grouping::GroupedProjectionRows::new(ids);
        return sorted_expert_panel(
            input.clone(),
            weight,
            &mut routes,
            None,
            None,
            None,
            None,
            stream,
        );
    }
    let descriptors;
    let tile = if sorted && (1..=1022).contains(&banks) && rows / banks >= 4 {
        let (tile_rows, tile_columns) = if packed.is_some() {
            (4, if outputs % 8 == 0 { 2 } else { 1 })
        } else if width >= 1024 && outputs % 64 == 0 {
            (2, 4)
        } else {
            (8, 1)
        };
        descriptors = super::grouping::plan_group_tiles(ids, banks, tile_rows, stream)?;
        RowProjectionTile::Routed {
            tiles: &descriptors,
            rows: tile_rows,
            columns: tile_columns,
        }
    } else {
        RowProjectionTile::Indexed(ids)
    };
    bf16_row_tile(input, weight, rows, width, outputs, tile, packed, stream)
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn bf16_row_tile(
    input: &Array,
    weight: &Array,
    rows: i32,
    width: i32,
    outputs: i32,
    tile: RowProjectionTile<'_>,
    packed: Option<NvFp4Tile<'_>>,
    stream: &Stream,
) -> Result<Array, Exception> {
    use safemlx::fast::{CustomKernelConfig, MetalKernel};
    use std::cell::RefCell;

    thread_local! {
        static PACKED: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    if matches!(tile, RowProjectionTile::Dense) && fragments::eligible(rows, width, outputs) {
        return fragments::dense(input, weight, rows, width, outputs, stream);
    }
    // Four query rows per tile leave room for a second output accumulator
    // and let each activation load serve both output columns.
    if matches!(tile, RowProjectionTile::Dense) && rows > 1 && outputs % 32 == 0 {
        return bf16_paired_row_tile(input, weight, rows, width, outputs, stream);
    }
    let (indices, tiles, tile_columns) = match tile {
        RowProjectionTile::Dense => (None, None, 1),
        RowProjectionTile::Indexed(ids) => (Some(ids), None, 1),
        RowProjectionTile::Routed {
            tiles,
            rows,
            columns,
        } => (None, Some((tiles, rows)), columns),
    };
    let tile_rows = match (rows, indices.is_some(), tiles) {
        (_, _, Some((_, tile_rows))) => tile_rows,
        (1, _, _) | (_, true, _) => 1,
        _ => 8,
    };
    let grid_depth = tiles.map_or((rows - 1) / tile_rows + 1, |(tiles, _)| tiles.dim(0) - 1);
    let (grid_columns, simd_groups) = if indices.is_some() {
        (outputs / 4, 1)
    } else {
        let columns = outputs / (4 * tile_columns);
        let simd = if columns % 4 == 0 {
            4
        } else if columns % 2 == 0 {
            2
        } else {
            1
        };
        (columns, simd)
    };
    let ids = match indices.or_else(|| tiles.map(|(tiles, _)| tiles)) {
        Some(ids) => ids.clone(),
        // The Metal wrapper emits scalar arguments by value. A rank-one
        // placeholder keeps the index argument a pointer in every variant.
        None => Array::from_slice(&[0i32], &[1]),
    };
    let mut shape = input.shape().to_vec();
    let shared_input = indices.is_some() && rows > 1 && input.shape() == [1, width];
    if shared_input {
        shape[0] = rows;
    }
    *shape.last_mut().expect("matrix input rank") = outputs;
    let config = CustomKernelConfig::new()
        .with_template_arg_int("WIDTH", width)
        .with_template_arg_int("TILE_ROWS", tile_rows)
        .with_template_arg_int("TILE_COLUMNS", tile_columns)
        .with_template_arg_bool("INDEXED", indices.is_some())
        .with_template_arg_bool("SHARED_INPUT", shared_input)
        .with_template_arg_bool("ROUTED_TILES", tiles.is_some())
        .with_template_arg_int("OUTPUTS", outputs)
        .with_template_arg_int("ROWS", rows)
        .with_grid([32, grid_columns, grid_depth])
        .with_thread_group([32, simd_groups, 1])
        .with_output_arg(shape, Dtype::Bfloat16);
    if let Some(packed) = packed {
        let config = config.with_template_arg_int("PARTITIONS", packed.partitions);
        return PACKED.with(|cell| {
            if cell.borrow().is_none() {
                *cell.borrow_mut() = Some(MetalKernel::new(
                    "bf16_nvfp4_tile",
                    ["input", "weight", "indices", "scales", "palette"],
                    ["output"],
                    include_str!("bf16_dense_tile.metal"),
                    concat!(
                        "#define PACKED_NVFP4 1\n",
                        include_str!("nvfp4_tile_weights.metal")
                    ),
                    true,
                    false,
                )?);
            }
            cell.borrow()
                .as_ref()
                .expect("packed tile initialized")
                .apply_one_device(
                    [input, weight, &ids, packed.scales, packed.palette],
                    &config,
                    stream,
                )
        });
    }
    KERNEL.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(MetalKernel::new(
                "bf16_dense_tile",
                ["input", "weight", "indices"],
                ["output"],
                include_str!("bf16_dense_tile.metal"),
                "",
                true,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("dense tile kernel initialized")
            .apply_one_device([input, weight, &ids], &config, stream)
    })
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn bf16_paired_row_tile(
    input: &Array,
    weight: &Array,
    rows: i32,
    width: i32,
    outputs: i32,
    stream: &Stream,
) -> Result<Array, Exception> {
    use safemlx::fast::{CustomKernelConfig, MetalKernel};
    use std::cell::RefCell;

    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        static STAGED: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    // Two shared-memory fills cover this reduction without enlarging the
    // accumulator tile. Longer reductions keep the direct-load implementation.
    let staged = width == 2048 && rows >= 8;
    let mut shape = input.shape().to_vec();
    *shape.last_mut().expect("matrix input rank") = outputs;
    let config = CustomKernelConfig::new()
        .with_template_arg_int("WIDTH", width)
        .with_template_arg_int("OUTPUTS", outputs)
        .with_template_arg_int("ROWS", rows)
        .with_template_arg_int("UNROLL", if rows >= 512 { 4 } else { 2 })
        .with_grid([32, ((outputs - 1) / 32 + 1) * 4, (rows - 1) / 4 + 1])
        .with_thread_group([32, 4, 1])
        .with_output_arg(shape, Dtype::Bfloat16);
    let kernel = if staged { &STAGED } else { &KERNEL };
    kernel.with(|cell| {
        if cell.borrow().is_none() {
            let (name, source) = if staged {
                (
                    "bf16_staged_row_tile",
                    include_str!("bf16_staged_row_tile.metal"),
                )
            } else {
                (
                    "bf16_paired_row_tile",
                    include_str!("bf16_paired_row_tile.metal"),
                )
            };
            *cell.borrow_mut() = Some(MetalKernel::new(
                name,
                ["input", "weight"],
                ["output"],
                source,
                "",
                true,
                false,
            )?);
        }
        cell.borrow()
            .as_ref()
            .expect("paired row tile kernel initialized")
            .apply_one_device([input, weight], &config, stream)
    })
}

/// One lane computes a complete short four-chain dot. Adjacent lanes write
/// adjacent columns and read the same activation row.
#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn bf16_short_column_projection(
    input: &Array,
    weight: &Array,
    rows: i32,
    outputs: i32,
    stream: &Stream,
) -> Result<Array, Exception> {
    use safemlx::fast::{CustomKernelConfig, MetalKernel};
    use std::cell::RefCell;

    let mut shape = input.shape().to_vec();
    *shape.last_mut().expect("projection input rank") = outputs;
    let config = CustomKernelConfig::new()
        .with_template_arg_int("WIDTH", input.dim(-1))
        .with_grid([outputs, rows, 1])
        .with_thread_group([32, 4, 1])
        .with_output_arg(shape, Dtype::Bfloat16);
    thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }
    KERNEL.with_borrow_mut(|kernel| {
        if kernel.is_none() {
            *kernel = Some(MetalKernel::new(
                "bf16_short_column_projection",
                ["input", "weight"],
                ["output"],
                include_str!("bf16_short_column_projection.metal"),
                "",
                true,
                false,
            )?);
        }
        kernel
            .as_ref()
            .expect("short column projection initialized")
            .apply_one_device([input, weight], &config, stream)
    })
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn bf16_attention_tile(
    input: &Array,
    rhs: &Array,
    banks: i32,
    reduction: BatchedDotReduction,
    values: bool,
    stream: &Stream,
) -> Result<Array, Exception> {
    use safemlx::fast::{CustomKernelConfig, MetalKernel};
    use std::cell::RefCell;

    thread_local! {
        static SCORES: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        static VALUES: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    let rows = input.dim(2);
    let outputs = if values { rhs.dim(3) } else { rhs.dim(2) };
    let config = CustomKernelConfig::new()
        .with_template_arg_int("REPEATS", input.dim(1) / rhs.dim(1))
        .with_output_arg([input.dim(0), input.dim(1), rows, outputs], Dtype::Bfloat16);
    let (slot, name, inputs, source, config) = if values {
        (
            &VALUES,
            "bf16_grouped_value_tile",
            ["input", "values"],
            include_str!("bf16_grouped_value_tile.metal"),
            config
                .with_template_arg_bool("SEQUENTIAL", reduction == BatchedDotReduction::Sequential)
                .with_template_arg_int("OUTPUTS", outputs)
                .with_grid([outputs, rows, banks])
                .with_thread_group([32, 1, 1]),
        )
    } else {
        let threads = ((rows - 1) / 4 + 1)
            .checked_mul(32)
            .ok_or_else(|| Exception::custom("attention tile count overflow"))?;
        (
            &SCORES,
            "bf16_grouped_score_tile",
            ["q", "k"],
            include_str!("bf16_grouped_score_tile.metal"),
            config
                .with_template_arg_int("WIDTH", input.dim(3))
                .with_grid([threads, ((outputs - 1) / 16 + 1) * 4, banks])
                .with_thread_group([32, 4, 1]),
        )
    };
    slot.with_borrow_mut(|kernel| {
        if kernel.is_none() {
            *kernel = Some(MetalKernel::new(
                name,
                inputs,
                ["output"],
                source,
                "",
                true,
                false,
            )?);
        }
        kernel
            .as_ref()
            .expect("initialized attention tile")
            .apply_one_device([input, rhs], &config, stream)
    })
}

enum Bf16BatchedLayout {
    StridedScores(Array),
    TiledScores(Array),
    Values(Array),
}

/// Select the reduction before tiling. Prepare contiguous KV heads once for
/// tiled products, retaining strided cache views for single-query decode.
pub(crate) struct PreparedBf16BatchedProduct {
    layout: Bf16BatchedLayout,
    reduction: BatchedDotReduction,
}

impl PreparedBf16BatchedProduct {
    pub(crate) fn new(
        rhs: &Array,
        values: bool,
        reduction: BatchedDotReduction,
        query_rows: i32,
        stream: &Stream,
    ) -> Result<Option<Self>, Exception> {
        if !cfg!(all(feature = "metal", not(feature = "cuda")))
            || rhs.size() == 0
            || rhs.dtype() != safemlx::Dtype::Bfloat16
            || rhs.ndim() != 4
            || (!values && rhs.dim(2) % 32 != 0 && reduction != BatchedDotReduction::Sequential)
            || stream.get_device()?.get_type()? != safemlx::DeviceType::Gpu
        {
            return Ok(None);
        }
        let layout = if values {
            Bf16BatchedLayout::Values(if query_rows > 1 {
                rhs.contiguous(false, stream)?
            } else {
                rhs.clone()
            })
        } else if query_rows > 1 && reduction == BatchedDotReduction::Row32 && rhs.dim(3) >= 64 {
            Bf16BatchedLayout::TiledScores(
                rhs.swap_axes(-1, -2, stream)?.contiguous(false, stream)?,
            )
        } else {
            Bf16BatchedLayout::StridedScores(rhs.clone())
        };
        Ok(Some(Self { layout, reduction }))
    }

    pub(crate) fn apply(&self, lhs: &Array, stream: &Stream) -> Result<Option<Array>, Exception> {
        use super::ordered_bf16_attention::{decode_values, OrderedBf16Attention};
        let (rhs, width) = match &self.layout {
            Bf16BatchedLayout::StridedScores(rhs) | Bf16BatchedLayout::Values(rhs) => {
                (rhs, rhs.dim(2))
            }
            Bf16BatchedLayout::TiledScores(rhs) => (rhs, rhs.dim(3)),
        };
        if lhs.size() == 0
            || lhs.dtype() != safemlx::Dtype::Bfloat16
            || lhs.ndim() != 4
            || lhs.dim(0) != rhs.dim(0)
            || lhs.dim(1) % rhs.dim(1) != 0
            || lhs.dim(3) != width
        {
            return Ok(None);
        }
        let rows = lhs.dim(2);
        let heads = lhs.dim(1);
        let query_banks = lhs
            .dim(0)
            .checked_mul(heads)
            .ok_or_else(|| Exception::custom("matrix batch count overflow"))?;
        if matches!(self.layout, Bf16BatchedLayout::StridedScores(_)) {
            return OrderedBf16Attention::strided_scores(lhs, rhs, self.reduction, stream);
        }
        let values = matches!(self.layout, Bf16BatchedLayout::Values(_));
        if values && rows == 1 && self.reduction == BatchedDotReduction::Native {
            return decode_values(lhs, rhs, query_banks, stream).map(Some);
        }
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        {
            bf16_attention_tile(lhs, rhs, query_banks, self.reduction, values, stream).map(Some)
        }
        #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
        Ok(None)
    }
}

/// Independent matrices remain in their resident storage. Decode binds all of
/// them to a single grid, with an activation bank reused by each output bank.
#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub(super) fn project_banks(
    input: &Array,
    weights: &[&Array],
    arithmetic: oi_kit_inference_nn::arithmetic::ProjectionArithmetic,
    stream: &Stream,
) -> Result<Option<Array>, Exception> {
    use oi_kit_inference_nn::arithmetic::ProjectionArithmetic;
    use safemlx::fast::{CustomKernelConfig, MetalKernel};
    use std::cell::RefCell;
    let banks = input.dim(0);
    let width = input.dim(-1);
    if weights.is_empty()
        || weights.len() > 8
        || width <= 0
        || width % 32 != 0
        || input.size() != banks as usize * width as usize
        || stream.get_device()?.get_type()? != safemlx::DeviceType::Gpu
        || weights.iter().any(|w| w.dtype() != weights[0].dtype())
    {
        return Ok(None);
    }
    let cols = weights[0].dim(0);
    let mode = match (arithmetic, input.dtype(), weights[0].dtype()) {
        (ProjectionArithmetic::Linear, Dtype::Bfloat16, Dtype::Bfloat16)
            if cols >= 64 && cols % 8 == 0 =>
        {
            0
        }
        (ProjectionArithmetic::OrderedF32, Dtype::Float32, Dtype::Float32) => 1,
        (
            ProjectionArithmetic::IndependentF32,
            Dtype::Bfloat16 | Dtype::Float32,
            Dtype::Bfloat16 | Dtype::Float32,
        ) if width < 256 => 2,
        _ => return Ok(None),
    };
    let count = weights.len();
    let mut shape = input.shape().to_vec();
    shape[0] = count as i32;
    *shape.last_mut().unwrap() = cols;
    let steps = if mode == 1 {
        super::ordered_f32::dot_prefetch_steps(width, cols)
    } else {
        0
    };
    let lanes = if mode == 0 { 32 } else { 16 };
    let (threads, per_group) = if steps > 0 {
        (super::ordered_f32::PREFETCH_THREADS, 1)
    } else {
        let threads = if cols <= 128 { 32 } else { 128 };
        (threads, threads / lanes)
    };
    let output_dtype = if mode == 0 {
        Dtype::Bfloat16
    } else {
        Dtype::Float32
    };
    let config = CustomKernelConfig::new()
        .with_template_arg_dtype("Output", output_dtype)
        .with_template_arg_int("LANES", lanes)
        .with_template_arg_int("PER_GROUP", per_group)
        .with_template_arg_int("WIDTH", width)
        .with_template_arg_int("COLS", cols)
        .with_template_arg_int("BANKS", banks)
        .with_template_arg_int("LOAD_STEPS", row_dot_load_steps(width, cols))
        .with_template_arg_int("MATRICES", count as i32)
        .with_template_arg_int("MODE", mode)
        .with_template_arg_int("PREFETCH_STEPS", steps)
        .with_template_arg_int("PREFETCH_THREADS", super::ordered_f32::PREFETCH_THREADS)
        .with_grid([threads, (cols - 1) / per_group + 1, count as i32])
        .with_thread_group([threads, 1, 1])
        .with_output_arg(shape, output_dtype);
    thread_local! {
        static KERNELS: RefCell<[Option<MetalKernel>; 8]> = const { RefCell::new([const { None }; 8]) };
    }
    KERNELS.with_borrow_mut(|kernels| {
        let kernel = &mut kernels[count - 1];
        if kernel.is_none() {
            let names: Vec<_> = (0..count).map(|i| format!("weight{i}")).collect();
            let mut source =
                String::from("uint bank = threadgroup_position_in_grid.z;\nauto w = weight0;\n");
            for (i, name) in names.iter().enumerate().skip(1) {
                source.push_str(&format!("if (bank == {i}) w = {name};\n"));
            }
            source.push_str(include_str!("banked_projection.metal"));
            *kernel = Some(MetalKernel::new(
                "banked_projection",
                std::iter::once("input".to_owned()).chain(names),
                ["out"],
                source,
                [
                    super::ordered_f32::DOT_PREFETCH_SOURCE,
                    "#pragma clang fp reassociate(off)\n",
                    include_str!("matrix/row_dot32.metal"),
                ]
                .concat(),
                true,
                false,
            )?);
        }
        kernel
            .as_ref()
            .unwrap()
            .apply_one_device(
                std::iter::once(input).chain(weights.iter().copied()),
                &config,
                stream,
            )
            .map(Some)
    })
}

/// Project directly from encoded storage. On CPU the portable path
/// accumulates input columns in order, preserving FP32 rounding before
/// the next activation grid. Apple INT4 uses bounded aligned BLAS tiles.
pub(crate) fn block_row_projection(
    input: &Array,
    weight: &Array,
    stream: &Stream,
) -> Result<Array, Exception> {
    #[cfg(all(feature = "metal", not(feature = "cuda"), target_vendor = "apple"))]
    if stream.get_device()?.get_type()? == safemlx::DeviceType::Gpu {
        return block_rows::apply(input, weight, false, stream);
    }
    use oi_kit_inference_checkpoint::recipe::BlockEncoding;
    let dimensions = weight
        .shape()
        .iter()
        .map(|&n| n as usize)
        .collect::<Vec<_>>();
    let invalid = || Exception::custom("invalid packed projection shape");
    let [rows, width] = BlockEncoding::projection_shape(&dimensions).ok_or_else(invalid)?;
    if input.ndim() == 0 || input.dim(-1) as usize != width || input.size() == 0 {
        return Err(invalid());
    }
    let tokens = input.size() / width;
    let mut shape = input.shape().to_vec();
    *shape.last_mut().ok_or_else(invalid)? = weight.dim(0);
    let x = input.contiguous(false, stream)?.into_evaluated()?;
    let w = weight.clone().into_evaluated()?;
    let bytes = w
        .try_as_cow::<u8>()
        .map_err(|e| Exception::custom(e.to_string()))?;
    let input = x.as_slice::<f32>();
    let stride = dimensions[1] * dimensions[2];
    let len = tokens.checked_mul(rows).ok_or_else(invalid)?;
    #[cfg(target_vendor = "apple")]
    if dimensions[2] != 12 {
        let mut result = vec![0.; len];
        let tile_rows = (AFFINE_TILE_ELEMENTS / width).max(1).min(rows);
        let mut scratch = vec![0f32; tile_rows * width + 15];
        let alignment = scratch.as_ptr().align_offset(64);
        for start in (0..rows).step_by(tile_rows) {
            let count = tile_rows.min(rows - start);
            let tile = &mut scratch[alignment..alignment + count * width];
            BlockEncoding::projection_tile(
                dimensions[2],
                &bytes[start * stride..(start + count) * stride],
                tile,
            )
            .map_err(|e| Exception::custom(e.to_string()))?;
            let scores = safemlx::ops::aligned_f32_projection(input, tile, width, false)?;
            for (dst, src) in result
                .chunks_exact_mut(rows)
                .zip(scores.chunks_exact(count))
            {
                dst[start..start + count].copy_from_slice(src);
            }
        }
        return Ok(Array::from_slice(&result, &shape));
    }

    use rayon::prelude::*;
    let mut result = vec![0f32; len];
    result
        .par_chunks_mut(tokens)
        .zip(bytes.par_chunks_exact(stride))
        .try_for_each_init(
            || vec![0f32; width],
            |row, (scores, codes)| {
                BlockEncoding::projection_tile(dimensions[2], codes, row)?;
                for (score, x) in scores.iter_mut().zip(input.chunks_exact(width)) {
                    *score = x
                        .iter()
                        .zip(row.iter())
                        .fold(0., |sum, (&a, &b)| a.mul_add(b, sum));
                }
                Ok::<_, oi_kit_inference_checkpoint::store::StoreError>(())
            },
        )
        .map_err(|e| Exception::custom(e.to_string()))?;
    let transposed = Array::from_slice(
        &result,
        &[weight.dim(0), i32::try_from(tokens).map_err(|_| invalid())?],
    );
    transposed
        .transpose_axes(&[1, 0], stream)?
        .reshape(&shape, stream)
}
