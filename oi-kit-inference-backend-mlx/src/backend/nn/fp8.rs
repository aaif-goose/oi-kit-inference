//! Architecture-neutral block-scaled FP8 projections.
//!
//! Checkpoints store E4M3 bytes together with one inverse scale per declared
//! weight block. Native arithmetic quantizes each activation block to E4M3.
//! Explicit F32 arithmetic keeps the projection inputs in FP32. Both GPU
//! paths decode weights as they accumulate, including routed group banks.
//! The CPU fallback expands the selected matrices.

#[cfg(not(feature = "cuda"))]
pub(crate) mod static_e4m3;

/// Fused tensor-scale path on Metal. Other devices expand one matrix
/// per invocation and reuse the portable ordered FP32 contraction.
pub(crate) fn static_projection(
    input: &Array,
    weight: &Array,
    scales: Option<(&Array, &Array)>,
    stream: &Stream,
) -> Result<Array, Exception> {
    #[cfg(not(feature = "cuda"))]
    if !is_cpu_stream(stream)? {
        return static_e4m3::project(input, weight, scales, stream);
    }
    let dense = weight.from_fp8(Dtype::Float32, stream)?;
    let result = oi_kit_inference_nn::block_fp8::project_blocks(
        &crate::MlxTensor::from_array(input.clone()),
        &crate::MlxTensor::from_array(dense),
        stream,
    )
    .map_err(Exception::from_source)?;
    match scales {
        Some((a, b)) => result.as_array().multiply(a, stream)?.multiply(b, stream),
        None => Ok(result.as_array().clone()),
    }
}

use std::cell::RefCell;

use super::grouping::grouped_matmul;
#[cfg(feature = "cuda")]
use safemlx::fast::CudaKernel;
use safemlx::fast::CustomKernelConfig;
#[cfg(not(feature = "cuda"))]
use safemlx::fast::MetalKernel;
use safemlx::{
    error::Exception,
    ops::{
        concatenate_axis,
        indexing::{take, TryIndexOp},
        matmul,
    },
    transforms::eval,
    Array, DeviceType, Dtype, Stream,
};

#[cfg(not(feature = "cuda"))]
thread_local! {
    static ACT_QUANT_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static LINEAR_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static LINEAR_SCALAR_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static GROUPED_LINEAR_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static GROUPED_LINEAR_SCALAR_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static SEGMENTED_LINEAR_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static SEGMENTED_TRANSPOSED_LINEAR_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
}

#[cfg(feature = "cuda")]
thread_local! {
    static ACT_QUANT_KERNEL: RefCell<Option<CudaKernel>> = const { RefCell::new(None) };
    static LINEAR_KERNEL: RefCell<Option<CudaKernel>> = const { RefCell::new(None) };
    static GROUPED_LINEAR_KERNEL: RefCell<Option<CudaKernel>> = const { RefCell::new(None) };
    static SEGMENTED_LINEAR_KERNEL: RefCell<Option<CudaKernel>> = const { RefCell::new(None) };
    static SEGMENTED_TRANSPOSED_LINEAR_KERNEL: RefCell<Option<CudaKernel>> = const { RefCell::new(None) };
}

const OUT_TILE: i32 = 16;
const REDUCTION_TILE: i32 = 16;
pub(crate) const SCALE_BLOCK: i32 = 128;
pub(crate) const STANDARD_BLOCK: [i32; 2] = [SCALE_BLOCK; 2];
#[cfg(not(feature = "cuda"))]
const TILED_ROW_THRESHOLD: i32 = 8;

fn ceil_div(lhs: i32, rhs: i32) -> i32 {
    (lhs + rhs - 1) / rhs
}

/// Decodes native unsigned E8M0 scale bytes without expanding FP8 weights.
/// Float scale tensors are returned unchanged, allowing F16, BF16,
/// or F32 inverse scales and native unsigned scales to share every execution
/// kernel.
pub fn decode_scale(scale: &Array, stream: &Stream) -> Result<Array, Exception> {
    match scale.dtype() {
        Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32 => Ok(scale.clone()),
        Dtype::Uint8 => {
            let table = (0u32..=255)
                .map(|exponent| f32::from_bits(exponent << 23))
                .collect::<Vec<_>>();
            take(
                Array::from_slice(&table, &[256]),
                scale.as_dtype(Dtype::Uint32, stream)?,
                stream,
            )
        }
        dtype => Err(Exception::custom(format!(
            "block-FP8 scale must be Float16, Bfloat16, Float32, or native E8M0 bytes, got {dtype:?}"
        ))),
    }
}

fn linear_tiled_config(
    rows: i32,
    in_dim: i32,
    out_dim: i32,
    scale_cols: i32,
    block: [i32; 2],
) -> CustomKernelConfig {
    let out_grid = ceil_div(out_dim, OUT_TILE) * OUT_TILE;
    CustomKernelConfig::new()
        .with_template_arg_int("IN_DIM", in_dim)
        .with_template_arg_int("OUT_DIM", out_dim)
        .with_template_arg_int("OUT_TILE", OUT_TILE)
        .with_template_arg_int("REDUCTION_TILE", REDUCTION_TILE)
        .with_template_arg_int("SCALE_BLOCK", block[1])
        .with_template_arg_int("SCALE_BLOCK_ROWS", block[0])
        .with_template_arg_int("SCALE_COLS", scale_cols)
        .with_grid([out_grid, rows * REDUCTION_TILE, 1])
        .with_thread_group([OUT_TILE, REDUCTION_TILE, 1])
}

fn grouped_tiled_config(
    routes: i32,
    in_dim: i32,
    out_dim: i32,
    scale_out: i32,
    scale_cols: i32,
    row_width: i32,
    block: [i32; 2],
) -> CustomKernelConfig {
    linear_tiled_config(routes, in_dim, out_dim, scale_cols, block)
        .with_template_arg_int("SCALE_OUT", scale_out)
        .with_template_arg_int("ROW_WIDTH", row_width)
        .with_template_arg_int("ROW_SCALES", ceil_div(row_width, block[0]))
}

fn activation_dtype(input: &Array) -> Result<Dtype, Exception> {
    let dtype = input.dtype();
    if !dtype.is_float() {
        return Err(Exception::custom(format!(
            "block-FP8 activation input must be floating point, got {dtype:?}"
        )));
    }
    Ok(dtype)
}

fn restore_activation_dtype(
    output: Array,
    dtype: Dtype,
    stream: &Stream,
) -> Result<Array, Exception> {
    if dtype == Dtype::Float32 {
        Ok(output)
    } else {
        output.as_dtype(dtype, stream)
    }
}

fn is_cpu_stream(stream: &Stream) -> Result<bool, Exception> {
    Ok(stream.get_device()?.get_type()? == DeviceType::Cpu)
}

fn dequantize_blocks(
    weight: &Array,
    scale: &Array,
    block: [i32; 2],
    stream: &Stream,
) -> Result<Array, Exception> {
    let rows = weight.dim(-2);
    let cols = weight.dim(-1);
    let scale = decode_scale(scale, stream)?;
    let weights = weight.from_fp8(Dtype::Float32, stream)?;
    let block_rows = rows.min(block[0]);
    let block_cols = cols.min(block[1]);
    let row_blocks = scale.dim(-2);
    let col_blocks = scale.dim(-1);
    if block_rows > 0
        && block_cols > 0
        && row_blocks.checked_mul(block_rows) == Some(rows)
        && col_blocks.checked_mul(block_cols) == Some(cols)
    {
        // Expose the two within-block axes so their singleton scales broadcast.
        let groups = if weight.ndim() == 3 { weight.dim(0) } else { 1 };
        let weights = weights.reshape(
            &[groups, row_blocks, block_rows, col_blocks, block_cols],
            stream,
        )?;
        let scale = scale.reshape(&[groups, row_blocks, 1, col_blocks, 1], stream)?;
        return weights
            .multiply(scale, stream)?
            .reshape(weight.shape(), stream);
    }
    let scale = Array::repeat_axis::<f32>(scale, block[0], -2, stream)?;
    let scale = Array::repeat_axis::<f32>(scale, block[1], -1, stream)?;
    let scale = if weight.ndim() == 3 {
        scale.try_index_device((.., ..rows, ..cols), stream)?
    } else {
        scale.try_index_device((..rows, ..cols), stream)?
    };
    weights.multiply(scale, stream)
}

#[allow(clippy::too_many_arguments)]
fn segmented_reference(
    input: &Array,
    weight: &Array,
    scale: &Array,
    group_ids: &Array,
    group_stride: i32,
    row_offset: i32,
    output_dims: i32,
    transpose: bool,
    stream: &Stream,
) -> Result<Array, Exception> {
    let weight = dequantize(weight, scale, stream)?;
    let group_ids = group_ids.as_dtype(Dtype::Uint32, stream)?;
    eval([&group_ids])?;
    let evaluated = group_ids.evaluated()?;
    let mut outputs = Vec::with_capacity(input.dim(0) as usize);
    for (route, group) in evaluated.as_slice::<u32>().iter().copied().enumerate() {
        let start = group as i32 * group_stride + row_offset;
        let input_row = input.try_index_device(route as i32..route as i32 + 1, stream)?;
        let segment = weight.try_index_device(start..start + output_dims, stream)?;
        outputs.push(if transpose {
            matmul(&input_row, &segment, stream)?
        } else {
            matmul(&input_row, &segment.transpose(stream)?, stream)?
        });
    }
    let refs = outputs.iter().collect::<Vec<_>>();
    concatenate_axis(&refs, 0, stream)
}

struct ProjectionRows {
    values: Array,
    scales: Option<Array>,
}

impl ProjectionRows {
    fn kernel_scales(&self) -> &Array {
        // The F32 specialization never reads this argument. Alias an existing
        // buffer to keep one kernel signature without allocating unit scales.
        self.scales.as_ref().unwrap_or(&self.values)
    }
}

fn projection_rows(
    input: &Array,
    rows: i32,
    in_dim: i32,
    block_width: i32,
    preserve_fp32: bool,
    stream: &Stream,
) -> Result<ProjectionRows, Exception> {
    if preserve_fp32 {
        return Ok(ProjectionRows {
            values: input.as_dtype(Dtype::Float32, stream)?,
            scales: None,
        });
    }
    let scale_cols = ceil_div(in_dim, block_width);
    let tiled = (block_width as u32).is_power_of_two() && block_width <= SCALE_BLOCK;
    if !tiled || is_cpu_stream(stream)? {
        let input = input
            .as_dtype(Dtype::Float32, stream)?
            .reshape(&[rows, in_dim], stream)?;
        let mut values = Vec::with_capacity(scale_cols as usize);
        let mut scales = Vec::with_capacity(scale_cols as usize);
        for start in (0..in_dim).step_by(block_width as usize) {
            let block =
                input.try_index_device((.., start..(start + block_width).min(in_dim)), stream)?;
            let scale = safemlx::ops::maximum(
                block.abs(stream)?.max_axis(-1, true, stream)?,
                Array::from_f32(1.0e-4),
                stream,
            )?
            .divide(Array::from_f32(448.0), stream)?;
            values.push(block.divide(&scale, stream)?.to_fp8(stream)?);
            scales.push(scale);
        }
        return Ok(ProjectionRows {
            values: concatenate_axis(&values, 1, stream)?,
            scales: Some(concatenate_axis(&scales, 1, stream)?),
        });
    }
    let config = CustomKernelConfig::new()
        .with_template_arg_int("IN_DIM", in_dim)
        .with_template_arg_int("SCALE_COLS", scale_cols)
        .with_template_arg_int("SCALE_BLOCK", block_width)
        .with_grid([rows * scale_cols * block_width, 1, 1])
        .with_thread_group([block_width, 1, 1])
        .with_output_arg([rows, in_dim], Dtype::Uint8)
        .with_output_arg([rows, scale_cols], Dtype::Float32);

    #[cfg(feature = "cuda")]
    let mut outputs = ACT_QUANT_KERNEL.with(|cell| -> Result<_, Exception> {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(activation_quantization_kernel_cuda()?);
        }
        cell.borrow()
            .as_ref()
            .expect("CUDA activation quantization kernel initialized")
            .apply_device([input], &config, stream)
    })?;

    #[cfg(not(feature = "cuda"))]
    let mut outputs = ACT_QUANT_KERNEL.with(|cell| -> Result<_, Exception> {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(activation_quantization_kernel_metal()?);
        }
        cell.borrow()
            .as_ref()
            .expect("Metal activation quantization kernel initialized")
            .apply_device([input], &config, stream)
    })?;

    if outputs.len() != 2 {
        return Err(Exception::custom(format!(
            "block-FP8 activation quantization returned {} outputs, expected 2",
            outputs.len()
        )));
    }
    let scales = outputs.pop().expect("activation scale output");
    let values = outputs.pop().expect("quantized activation output");
    Ok(ProjectionRows {
        values,
        scales: Some(scales),
    })
}

fn activation_reference(
    input: &Array,
    rows: i32,
    in_dim: i32,
    block_width: i32,
    stream: &Stream,
) -> Result<Array, Exception> {
    let quantized = projection_rows(input, rows, in_dim, block_width, false, stream)?;
    dequantize_activations(&quantized, input.shape(), block_width, stream)
}

fn dequantize_activations(
    quantized: &ProjectionRows,
    shape: &[i32],
    block_width: i32,
    stream: &Stream,
) -> Result<Array, Exception> {
    let in_dim = *shape
        .last()
        .ok_or_else(|| Exception::custom("activation input has no feature axis"))?;
    let columns = Array::arange::<_, i32>(None, in_dim, None, stream)?;
    let blocks = columns.floor_divide(Array::from_int(block_width), stream)?;
    let scales = quantized
        .scales
        .as_ref()
        .ok_or_else(|| Exception::custom("expected scaled FP8 rows"))?
        .take_axis(&blocks, 1, stream)?;
    quantized
        .values
        .from_fp8(Dtype::Float32, stream)?
        .multiply(scales, stream)?
        .reshape(shape, stream)
}

#[cfg(not(feature = "cuda"))]
fn activation_quantization_kernel_metal() -> Result<MetalKernel, Exception> {
    MetalKernel::new(
        "block_fp8_activation_quantization",
        ["input"],
        ["quantized", "activation_scale"],
        concat!(
            "uint block = thread_position_in_grid.x / SCALE_BLOCK;",
            "uint lane = thread_position_in_grid.x % SCALE_BLOCK;",
            "uint row = block / SCALE_COLS;",
            "uint scale_col = block % SCALE_COLS;",
            "uint col = scale_col * SCALE_BLOCK + lane;",
            "bool valid = col < IN_DIM;",
            "float value = valid ? float(input[row * IN_DIM + col]) : 0.0f;",
            "threadgroup float maxima[SCALE_BLOCK];",
            "threadgroup float block_scale[1];",
            "maxima[lane] = abs(value);",
            "threadgroup_barrier(mem_flags::mem_threadgroup);",
            "for (uint stride = SCALE_BLOCK / 2; stride > 0; stride /= 2) {",
            " if (lane < stride) maxima[lane] = max(maxima[lane], maxima[lane + stride]);",
            " threadgroup_barrier(mem_flags::mem_threadgroup);",
            "}",
            "if (lane == 0) {",
            " block_scale[0] = max(maxima[0], 1.0e-4f) / 448.0f;",
            " activation_scale[block] = block_scale[0];",
            "}",
            "threadgroup_barrier(mem_flags::mem_threadgroup);",
            "if (valid) quantized[row * IN_DIM + col] = float_to_fp8_e4m3(value / block_scale[0]);"
        ),
        METAL_HEADER,
        true,
        false,
    )
}

#[cfg(feature = "cuda")]
fn activation_quantization_kernel_cuda() -> Result<CudaKernel, Exception> {
    CudaKernel::new(
        "block_fp8_activation_quantization",
        ["input"],
        ["quantized", "activation_scale"],
        concat!(
            "uint32_t block = blockIdx.x;",
            "uint32_t lane = threadIdx.x;",
            "uint32_t row = block / SCALE_COLS;",
            "uint32_t scale_col = block % SCALE_COLS;",
            "uint32_t col = scale_col * SCALE_BLOCK + lane;",
            "bool valid = col < IN_DIM;",
            "float value = valid ? float(input[row * IN_DIM + col]) : 0.0f;",
            "__shared__ float maxima[SCALE_BLOCK];",
            "__shared__ float block_scale;",
            "maxima[lane] = fabsf(value);",
            "__syncthreads();",
            "for (uint32_t stride = SCALE_BLOCK / 2; stride > 0; stride /= 2) {",
            " if (lane < stride) maxima[lane] = fmaxf(maxima[lane], maxima[lane + stride]);",
            " __syncthreads();",
            "}",
            "if (lane == 0) {",
            " block_scale = fmaxf(maxima[0], 1.0e-4f) / 448.0f;",
            " activation_scale[block] = block_scale;",
            "}",
            "__syncthreads();",
            "if (valid) quantized[row * IN_DIM + col] = float_to_fp8_e4m3(value / block_scale);"
        ),
        CUDA_HEADER,
        true,
        0,
    )
}

/// Expands one block-scaled E4M3 matrix or rank-3 matrix bank to floating point.
///
/// This is intended for algorithms that must absorb or slice a projection
/// matrix rather than apply it as a conventional linear operation. Callers
/// should keep the result transient.
pub fn dequantize(weight: &Array, scale: &Array, stream: &Stream) -> Result<Array, Exception> {
    dequantize_with_row_layout(
        weight,
        scale,
        oi_kit_inference_nn::LinearRowLayout::Contiguous,
        stream,
    )
}

/// Decodes architecture-declared independent row blocks without joining their tails.
pub fn dequantize_with_row_layout(
    weight: &Array,
    scale: &Array,
    layout: oi_kit_inference_nn::LinearRowLayout,
    stream: &Stream,
) -> Result<Array, Exception> {
    dequantize_with_block_geometry(weight, scale, layout, STANDARD_BLOCK, stream)
}

pub(crate) fn dequantize_with_block_geometry(
    weight: &Array,
    scale: &Array,
    layout: oi_kit_inference_nn::LinearRowLayout,
    block: [i32; 2],
    stream: &Stream,
) -> Result<Array, Exception> {
    if layout != oi_kit_inference_nn::LinearRowLayout::Contiguous {
        if !(2..=3).contains(&weight.ndim())
            || weight.ndim() != scale.ndim()
            || weight.shape().iter().any(|n| *n <= 0)
        {
            return Err(Exception::custom(
                "invalid independently blocked FP8 geometry",
            ));
        }
        let rows = weight.dim(-2);
        let columns = weight.dim(-1);
        let groups = if weight.ndim() == 3 { weight.dim(0) } else { 1 };
        let width = layout
            .rows_per_partition(rows as usize)
            .map_err(|error| Exception::custom(error.to_string()))?;
        let scale_rows = layout
            .scale_rows(rows as usize, block[0] as usize)
            .map_err(|error| Exception::custom(error.to_string()))?;
        if scale.dim(-2) as usize != scale_rows
            || scale.dim(-1) != ceil_div(columns, block[1])
            || (weight.ndim() == 3 && scale.dim(0) != groups)
        {
            return Err(Exception::custom(
                "independent FP8 scale rows disagree with declared layout",
            ));
        }
        let count = (groups as usize)
            .checked_mul(layout.partitions())
            .and_then(|n| i32::try_from(n).ok())
            .ok_or_else(|| Exception::custom("independent FP8 partition count overflows"))?;
        let weight_parts = weight.reshape(&[count, width as i32, columns], stream)?;
        let scale_parts = scale.reshape(
            &[
                count,
                (scale_rows / layout.partitions()) as i32,
                scale.dim(-1),
            ],
            stream,
        )?;
        return dequantize_blocks(&weight_parts, &scale_parts, block, stream)?
            .reshape(weight.shape(), stream);
    }
    if weight.ndim() == 3 && scale.ndim() == 3 {
        if weight.dim(0) <= 0
            || weight.dim(1) <= 0
            || weight.dim(2) <= 0
            || scale.dim(0) != weight.dim(0)
            || scale.dim(1) != ceil_div(weight.dim(1), block[0])
            || scale.dim(2) != ceil_div(weight.dim(2), block[1])
        {
            return Err(Exception::custom(
                "invalid grouped block-FP8 scale geometry",
            ));
        }
        return dequantize_blocks(weight, scale, block, stream);
    }
    if weight.ndim() != 2 || scale.ndim() != 2 {
        return Err(Exception::custom(
            "block-FP8 dequantization expects matching rank-2 or rank-3 weight and scale arrays",
        ));
    }
    dequantize_blocks(weight, scale, block, stream)
}

/// Applies a rank-2 block-scaled E4M3 weight matrix.
pub fn linear(
    input: &Array,
    weight: &Array,
    scale: &Array,
    stream: &Stream,
) -> Result<Array, Exception> {
    linear_with_input_observer(input, weight, scale, STANDARD_BLOCK, false, stream, None)
}

pub(crate) fn linear_with_input_observer(
    input: &Array,
    weight: &Array,
    scale: &Array,
    block: [i32; 2],
    preserve_fp32: bool,
    stream: &Stream,
    observer: Option<&mut dyn super::linear::NativeProjectionInputObserver>,
) -> Result<Array, Exception> {
    if input.ndim() < 1 || weight.ndim() != 2 || scale.ndim() != 2 {
        return Err(Exception::custom(
            "block-FP8 linear expects an input with at least one dimension and rank-2 weight/scale arrays",
        ));
    }
    let scale = decode_scale(scale, stream)?;
    let input_shape = input.shape();
    let output_dtype = activation_dtype(input)?;
    let in_dim = input.dim(-1);
    let out_dim = weight.dim(0);
    if in_dim <= 0
        || out_dim <= 0
        || weight.dim(1) != in_dim
        || scale.dim(0) != ceil_div(out_dim, block[0])
        || scale.dim(1) != ceil_div(in_dim, block[1])
    {
        return Err(Exception::custom(
            "invalid block-FP8 linear weight or scale dimensions",
        ));
    }
    let rows = (input.size() as i32) / in_dim;
    // Explicit F32 selects weight-only decoding, independent of the device.
    // Native block-FP8 arithmetic also quantizes the activation rows.
    if is_cpu_stream(stream)? {
        let weight = dequantize_blocks(weight, &scale, block, stream)?;
        let input = if preserve_fp32 {
            input.as_dtype(Dtype::Float32, stream)?
        } else {
            activation_reference(input, rows, in_dim, block[1], stream)?
        };
        if let Some(observer) = observer {
            observer.observe(&input)?;
        }
        let output = matmul(&input, &weight.transpose(stream)?, stream)?;
        return restore_activation_dtype(output, output_dtype, stream);
    }
    let prototype = input;
    let input = input.reshape(&[rows, in_dim], stream)?;
    let input = projection_rows(&input, rows, in_dim, block[1], preserve_fp32, stream)?;
    if let Some(observer) = observer {
        if preserve_fp32 {
            observer.observe(&input.values.reshape(input_shape, stream)?)?;
        } else {
            let creation_bytes =
                projection_input_capture_storage(prototype.size() as u64, in_dim as u64)
                    .ok_or_else(|| {
                        Exception::custom("projection-input capture storage overflow")
                    })?;
            let source = oi_kit_inference_nn::GeneratedTensorSource {
                creation_bytes,
                element_type: Some(oi_kit_inference_nn::TensorElementType::F32),
            };
            observer.observe_generated(prototype, &source, &mut || {
                dequantize_activations(&input, input_shape, block[1], stream)
            })?;
        }
    }
    #[cfg(feature = "cuda")]
    let out = restore_activation_dtype(
        linear_tiled_cuda(
            &input,
            weight,
            &scale,
            rows,
            in_dim,
            out_dim,
            scale.dim(1),
            block,
            stream,
        )?,
        output_dtype,
        stream,
    )?;
    #[cfg(not(feature = "cuda"))]
    let out = linear_metal(&input, weight, &scale, block, output_dtype, stream)?;
    let mut output_shape = input_shape.to_vec();
    *output_shape.last_mut().expect("linear input rank") = out_dim;
    out.reshape(&output_shape, stream)
}

/// Logical factory bound shared by live FP8 input capture and cold admission.
pub(crate) fn projection_input_capture_storage(elements: u64, width: u64) -> Option<u64> {
    // Scale gathering visits exactly the logical columns regardless of block
    // geometry. Count the two column-index arrays as well as tensor scratch.
    elements
        .checked_mul(16)?
        .checked_add(width.checked_mul(8)?)?
        .checked_add(4096)
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "cuda")]
fn linear_tiled_cuda(
    input: &ProjectionRows,
    weight: &Array,
    scale: &Array,
    rows: i32,
    in_dim: i32,
    out_dim: i32,
    scale_cols: i32,
    block: [i32; 2],
    stream: &Stream,
) -> Result<Array, Exception> {
    LINEAR_KERNEL.with(|cell| -> Result<_, Exception> {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(linear_kernel_cuda()?);
        }
        let config = linear_tiled_config(rows, in_dim, out_dim, scale_cols, block)
            .with_template_arg_bool("WEIGHT_ONLY", input.scales.is_none())
            .with_output_arg([rows, out_dim], Dtype::Float32);
        cell.borrow()
            .as_ref()
            .expect("CUDA FP8 linear kernel initialized")
            .apply_one_device(
                [&input.values, input.kernel_scales(), weight, scale],
                &config,
                stream,
            )
    })
}

// Shared by the tiled and scalar, dense and routed kernels. Compile out
// input-scale reads for F32 and apply the weight scale before accumulation.
macro_rules! accumulate_fp8 {
    ($input:literal, $weight:literal, $xs:literal, $ws:literal) => {
        concat!(
            "auto x = input[",
            $input,
            "];",
            "float w = fp8_e4m3_to_float(weight[",
            $weight,
            "]);",
            "float ws = float(scale[",
            $ws,
            "]);",
            "if constexpr (WEIGHT_ONLY) {",
            " acc += float(x) * (w * ws);",
            "} else {",
            " float xs = float(input_scale[",
            $xs,
            "]);",
            " acc += fp8_e4m3_to_float(x) * w * xs * ws;",
            "}",
        )
    };
}

#[cfg(feature = "cuda")]
fn linear_kernel_cuda() -> Result<CudaKernel, Exception> {
    CudaKernel::new(
        "block_fp8_linear_k16",
        ["input", "input_scale", "weight", "scale"],
        ["out"],
        concat!(
            "uint32_t out_col = blockIdx.x * blockDim.x + threadIdx.x;",
            "uint32_t row = blockIdx.y;",
            "uint32_t lane_k = threadIdx.y;",
            "__shared__ float partial[REDUCTION_TILE][OUT_TILE];",
            "float acc = 0.0f;",
            "if (out_col < OUT_DIM) {",
            " for (uint32_t k = lane_k; k < IN_DIM; k += REDUCTION_TILE) {",
            accumulate_fp8!("row * IN_DIM + k", "size_t(out_col) * IN_DIM + k",
                 "row * SCALE_COLS + k / SCALE_BLOCK", "(out_col / SCALE_BLOCK_ROWS) * SCALE_COLS + k / SCALE_BLOCK"),
            " }",
            "}",
            "partial[threadIdx.y][threadIdx.x] = acc;",
            "__syncthreads();",
            "if (lane_k == 0 && out_col < OUT_DIM) {",
            " float sum = 0.0f;",
            " for (uint32_t lane = 0; lane < REDUCTION_TILE; ++lane) sum += partial[lane][threadIdx.x];",
            " out[row * OUT_DIM + out_col] = sum;",
            "}"
        ),
        CUDA_HEADER,
        true,
        0,
    )
}

#[cfg(not(feature = "cuda"))]
fn linear_metal(
    input: &ProjectionRows,
    weight: &Array,
    scale: &Array,
    block: [i32; 2],
    output_dtype: Dtype,
    stream: &Stream,
) -> Result<Array, Exception> {
    let rows = input.values.dim(0);
    let in_dim = weight.dim(1);
    let out_dim = weight.dim(0);
    let scale_cols = scale.dim(1);
    let tiled = rows <= TILED_ROW_THRESHOLD;
    let (kernel, config) = if tiled {
        (
            &LINEAR_KERNEL,
            linear_tiled_config(rows, in_dim, out_dim, scale_cols, block),
        )
    } else {
        (
            &LINEAR_SCALAR_KERNEL,
            CustomKernelConfig::new()
                .with_template_arg_int("IN_DIM", in_dim)
                .with_template_arg_int("OUT_DIM", out_dim)
                .with_template_arg_int("SCALE_BLOCK", block[1])
                .with_template_arg_int("SCALE_BLOCK_ROWS", block[0])
                .with_template_arg_int("SCALE_COLS", scale_cols)
                .with_grid([rows * out_dim, 1, 1])
                .with_thread_group([256, 1, 1]),
        )
    };
    let config = config
        .with_template_arg_dtype("OutT", output_dtype)
        .with_template_arg_bool("WEIGHT_ONLY", input.scales.is_none())
        .with_output_arg([rows, out_dim], output_dtype);
    kernel.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(if tiled {
                linear_kernel()?
            } else {
                linear_scalar_kernel()?
            });
        }
        cell.borrow()
            .as_ref()
            .expect("FP8 linear kernel initialized")
            .apply_one_device(
                [&input.values, input.kernel_scales(), weight, scale],
                &config,
                stream,
            )
    })
}

#[cfg(not(feature = "cuda"))]
fn linear_kernel() -> Result<MetalKernel, Exception> {
    MetalKernel::new(
        "block_fp8_linear_k16",
        ["input", "input_scale", "weight", "scale"],
        ["out"],
        concat!(
            "uint out_col = thread_position_in_grid.x;",
            "uint row = thread_position_in_grid.y / 16;",
            "uint lane_k = thread_position_in_grid.y % 16;",
            "uint local_col = thread_position_in_grid.x % 16;",
            "uint input_base = row * IN_DIM;",
            "threadgroup float partial[REDUCTION_TILE][OUT_TILE];",
            "float acc = 0.0f;",
            "if (out_col < OUT_DIM) {",
            " for (uint k = lane_k; k < IN_DIM; k += REDUCTION_TILE) {",
            accumulate_fp8!(
                "input_base + k",
                "size_t(out_col) * IN_DIM + k",
                "row * SCALE_COLS + k / SCALE_BLOCK",
                "(out_col / SCALE_BLOCK_ROWS) * SCALE_COLS + k / SCALE_BLOCK"
            ),
            " }",
            "}",
            "partial[lane_k][local_col] = acc;",
            "threadgroup_barrier(mem_flags::mem_threadgroup);",
            "if (lane_k == 0 && out_col < OUT_DIM) {",
            " float sum = 0.0f;",
            " for (uint lane = 0; lane < REDUCTION_TILE; ++lane) sum += partial[lane][local_col];",
            " out[row * OUT_DIM + out_col] = OutT(sum);",
            "}"
        ),
        METAL_HEADER,
        true,
        false,
    )
}

#[cfg(not(feature = "cuda"))]
fn linear_scalar_kernel() -> Result<MetalKernel, Exception> {
    MetalKernel::new(
        "block_fp8_linear_scalar",
        ["input", "input_scale", "weight", "scale"],
        ["out"],
        concat!(
            "uint elem = thread_position_in_grid.x;",
            "uint out_col = elem % OUT_DIM;",
            "uint row = elem / OUT_DIM;",
            "float acc = 0.0f;",
            "size_t weight_base = size_t(out_col) * IN_DIM;",
            "uint input_base = row * IN_DIM;",
            "uint scale_row = out_col / SCALE_BLOCK_ROWS;",
            "for (uint k = 0; k < IN_DIM; ++k) {",
            accumulate_fp8!(
                "input_base + k",
                "weight_base + k",
                "row * SCALE_COLS + k / SCALE_BLOCK",
                "scale_row * SCALE_COLS + k / SCALE_BLOCK"
            ),
            "}",
            "out[elem] = OutT(acc);"
        ),
        METAL_HEADER,
        true,
        false,
    )
}

/// Applies a rank-3 block-scaled E4M3 group bank to group-major rows.
pub fn grouped_linear(
    input: &Array,
    weight: &Array,
    scale: &Array,
    group_ids: &Array,
    stream: &Stream,
) -> Result<Array, Exception> {
    grouped_linear_with_row_layout(
        input,
        weight,
        scale,
        group_ids,
        oi_kit_inference_nn::LinearRowLayout::Contiguous,
        stream,
    )
}

/// Applies a grouped projection with explicit independent row-block origins.
pub fn grouped_linear_with_row_layout(
    input: &Array,
    weight: &Array,
    scale: &Array,
    group_ids: &Array,
    layout: oi_kit_inference_nn::LinearRowLayout,
    stream: &Stream,
) -> Result<Array, Exception> {
    grouped_projection(
        input,
        weight,
        scale,
        group_ids,
        None,
        layout,
        STANDARD_BLOCK,
        false,
        stream,
    )
}

/// Reference execution for devices or local widths without a fused Metal operator.
/// Select before decoding so an invocation never expands the complete bank.
fn grouped_static_reference(
    input: &Array,
    weight: &Array,
    scale: &Array,
    ids: &Array,
    indices: Option<&Array>,
    layout: oi_kit_inference_nn::LinearRowLayout,
    stream: &Stream,
) -> Result<Array, Exception> {
    let ([tokens, k], [groups, n, width], [routes]) = (input.shape(), weight.shape(), ids.shape())
    else {
        return Err(Exception::custom("invalid static E4M3 group ranks"));
    };
    let (tokens, groups, n, routes) = (*tokens, *groups, *n, *routes);
    let rows = layout
        .rows_per_partition(n as usize)
        .map_err(|e| Exception::custom(e.to_string()))? as i32;
    if rows <= 0
        || *width != *k
        || routes <= 0
        || indices.map_or(tokens != routes, |v| v.shape() != [routes])
        || scale.shape() != [groups, n / rows, 1]
        || scale.dtype() != Dtype::Uint32
        || weight.dtype() != Dtype::Uint8
    {
        return Err(Exception::custom("invalid grouped static FP8 storage"));
    }
    let input = match indices {
        Some(index) => input.take_axis(index, 0, stream)?,
        None => input.clone(),
    };
    let ids = super::matrix::validate_projection_groups(
        &ids.as_dtype(Dtype::Int32, stream)?,
        routes,
        groups,
        stream,
    )?;
    let pairs = scale
        .view_dtype(Dtype::Bfloat16, stream)?
        .as_dtype(Dtype::Float32, stream)?;
    eval([&ids])?;
    let ids = ids.evaluated()?;
    let mut output = Vec::with_capacity(routes as usize);
    for (row, &expert) in ids.as_slice::<i32>().iter().enumerate() {
        let x = crate::MlxTensor::from_array(
            input.try_index_device(row as i32..row as i32 + 1, stream)?,
        );
        let mut parts = Vec::new();
        for part in 0..n / rows {
            let act = pairs.try_index_device((expert, part, 0), stream)?;
            let multiplier = pairs.try_index_device((expert, part, 1), stream)?;
            let codes = oi_kit_inference_nn::block_fp8::static_activation(
                &x,
                &crate::MlxTensor::from_array(act.clone()),
                stream,
            )
            .map_err(Exception::from_source)?;
            let matrix =
                weight.try_index_device((expert, part * rows..(part + 1) * rows, ..), stream)?;
            parts.push(static_projection(
                codes.as_array(),
                &matrix,
                Some((&act, &multiplier)),
                stream,
            )?);
        }
        output.push(concatenate_axis(
            &parts.iter().collect::<Vec<_>>(),
            1,
            stream,
        )?);
    }
    concatenate_axis(&output.iter().collect::<Vec<_>>(), 0, stream)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn grouped_encoded_projection(
    input: &Array,
    weight: &Array,
    scale: &Array,
    group_ids: &Array,
    token_indices: Option<&Array>,
    layout: oi_kit_inference_nn::LinearRowLayout,
    format: oi_kit_inference_checkpoint::BlockFp8Format,
    preserve_fp32: bool,
    stream: &Stream,
) -> Result<Array, Exception> {
    if format.scale_encoding == oi_kit_inference_checkpoint::BlockFp8ScaleEncoding::StaticBf16Pair {
        #[cfg(not(feature = "cuda"))]
        if !is_cpu_stream(stream)? && input.shape().last().is_some_and(|k| k % 128 == 0) {
            return static_e4m3::grouped(
                input,
                weight,
                scale,
                group_ids,
                token_indices,
                layout,
                stream,
            );
        }
        return grouped_static_reference(
            input,
            weight,
            scale,
            group_ids,
            token_indices,
            layout,
            stream,
        );
    }
    grouped_projection(
        input,
        weight,
        scale,
        group_ids,
        token_indices,
        layout,
        [format.block_rows, format.block_columns],
        preserve_fp32,
        stream,
    )
}

pub(super) fn grouped_projection(
    input: &Array,
    weight: &Array,
    scale: &Array,
    group_ids: &Array,
    token_indices: Option<&Array>,
    layout: oi_kit_inference_nn::LinearRowLayout,
    block: [i32; 2],
    preserve_fp32: bool,
    stream: &Stream,
) -> Result<Array, Exception> {
    if input.ndim() != 2 || weight.ndim() != 3 || scale.ndim() != 3 || group_ids.ndim() != 1 {
        return Err(Exception::custom(
            "grouped block-FP8 linear expects rank-2 input, rank-3 weight/scale, and rank-1 group ids",
        ));
    }
    let output_dtype = activation_dtype(input)?;
    let routes = group_ids.dim(0);
    let in_dim = input.dim(1);
    let groups = weight.dim(0);
    let out_dim = weight.dim(1);
    let row_width = layout
        .rows_per_partition(out_dim.max(0) as usize)
        .map_err(|error| Exception::custom(error.to_string()))? as i32;
    let scale_rows = layout
        .scale_rows(out_dim.max(0) as usize, block[0] as usize)
        .map_err(|error| Exception::custom(error.to_string()))? as i32;
    if token_indices.map_or(input.dim(0) != routes, |indices| {
        indices.shape() != [routes]
    }) || input.dim(0) <= 0
        || routes <= 0
        || groups <= 0
        || out_dim <= 0
        || in_dim <= 0
        || weight.dim(2) != in_dim
        || scale.dim(0) != groups
        || scale.dim(1) != scale_rows
        || scale.dim(2) != ceil_div(in_dim, block[1])
    {
        return Err(Exception::custom(
            "invalid grouped block-FP8 linear weight, scale, or route dimensions",
        ));
    }
    let floating_bank = matches!(
        weight.dtype(),
        Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16
    );
    let cpu = is_cpu_stream(stream)?;
    // Keep the dense gather's FP32 reduction across both prefill and decode.
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    if !cpu
        && preserve_fp32
        && output_dtype == Dtype::Float32
        && weight.dtype() == Dtype::Uint8
        && scale.dtype() == Dtype::Float32
        && block == [1, 32]
        && in_dim % 32 == 0
        && out_dim % 32 == 0
    {
        let gathered;
        let rows = if let Some(indices) = token_indices {
            gathered = input.take_axis(indices, 0, stream)?;
            &gathered
        } else {
            input
        };
        return super::grouping::grouped_mixed_f32(
            rows,
            &weight.swap_axes(-1, -2, stream)?,
            group_ids,
            Some(scale),
            stream,
        );
    }
    let tiled = !cpu && (preserve_fp32 || block == STANDARD_BLOCK);
    let share_tokens = !cfg!(feature = "cuda") && tiled && !floating_bank && input.dim(0) < routes;
    let gathered;
    let input = match token_indices {
        Some(indices) if !share_tokens => {
            gathered = input.take_axis(indices, 0, stream)?;
            &gathered
        }
        _ => input,
    };
    if floating_bank {
        // A parameter overlay promotes this complete bank to floating point,
        // including its projection input arithmetic, as for ordinary linears.
        return grouped_matmul(
            input,
            &weight.swap_axes(-1, -2, stream)?,
            group_ids,
            true,
            stream,
        );
    }
    if !tiled {
        let output = grouped_reference(
            input,
            weight,
            scale,
            group_ids,
            layout,
            block,
            preserve_fp32,
            stream,
        )?;
        return restore_activation_dtype(output, output_dtype, stream);
    }
    let scale = decode_scale(scale, stream)?;
    let input = projection_rows(input, input.dim(0), in_dim, block[1], preserve_fp32, stream)?;

    #[cfg(feature = "cuda")]
    let out = restore_activation_dtype(
        grouped_linear_tiled_cuda(
            &input,
            weight,
            &scale,
            group_ids,
            routes,
            in_dim,
            out_dim,
            scale.dim(2),
            row_width,
            block,
            stream,
        )?,
        output_dtype,
        stream,
    )?;

    #[cfg(not(feature = "cuda"))]
    let out = grouped_linear_metal(
        &input,
        weight,
        &scale,
        group_ids,
        token_indices.filter(|_| share_tokens),
        row_width,
        block,
        output_dtype,
        stream,
    )?;

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn grouped_reference(
    input: &Array,
    weight: &Array,
    scale: &Array,
    group_ids: &Array,
    layout: oi_kit_inference_nn::LinearRowLayout,
    block: [i32; 2],
    preserve_fp32: bool,
    stream: &Stream,
) -> Result<Array, Exception> {
    let routes = input.dim(0);
    let groups = weight.dim(0);
    // Gather the packed matrices when even one matrix per route uses at most
    // half the bank. Dense batches share a single expansion of each expert.
    let (weight, scale, indices) = if routes <= groups / 2 {
        let ids = match group_ids.dtype() {
            Dtype::Int8 | Dtype::Uint8 | Dtype::Int16 | Dtype::Uint16 => {
                group_ids.as_dtype(Dtype::Int32, stream)?
            }
            _ => group_ids.clone(),
        };
        let ids = super::matrix::validate_projection_groups(&ids, routes, groups, stream)?;
        (
            weight.take_axis(&ids, 0, stream)?,
            scale.take_axis(&ids, 0, stream)?,
            Array::arange::<i32, i32>(None, routes, None, stream)?,
        )
    } else {
        (weight.clone(), scale.clone(), group_ids.clone())
    };
    let weight = dequantize_with_block_geometry(&weight, &scale, layout, block, stream)?;
    let input = if preserve_fp32 {
        input.as_dtype(Dtype::Float32, stream)?
    } else {
        activation_reference(input, routes, input.dim(1), block[1], stream)?
    };
    grouped_matmul(
        &input,
        &weight.swap_axes(-1, -2, stream)?,
        &indices,
        true,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "cuda")]
fn grouped_linear_tiled_cuda(
    input: &ProjectionRows,
    weight: &Array,
    scale: &Array,
    group_ids: &Array,
    routes: i32,
    in_dim: i32,
    out_dim: i32,
    scale_cols: i32,
    row_width: i32,
    block: [i32; 2],
    stream: &Stream,
) -> Result<Array, Exception> {
    GROUPED_LINEAR_KERNEL.with(|cell| -> Result<_, Exception> {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(grouped_linear_kernel_cuda()?);
        }
        let config = grouped_tiled_config(
            routes,
            in_dim,
            out_dim,
            scale.dim(1),
            scale_cols,
            row_width,
            block,
        )
        .with_template_arg_bool("WEIGHT_ONLY", input.scales.is_none())
        .with_output_arg([routes, out_dim], Dtype::Float32);
        cell.borrow()
            .as_ref()
            .expect("CUDA grouped FP8 linear kernel initialized")
            .apply_one_device(
                [
                    &input.values,
                    input.kernel_scales(),
                    weight,
                    scale,
                    group_ids,
                ],
                &config,
                stream,
            )
    })
}

#[cfg(feature = "cuda")]
fn grouped_linear_kernel_cuda() -> Result<CudaKernel, Exception> {
    CudaKernel::new(
        "block_fp8_grouped_linear_k16",
        ["input", "input_scale", "weight", "scale", "group_ids"],
        ["out"],
        concat!(
            "uint32_t out_col = blockIdx.x * blockDim.x + threadIdx.x;",
            "uint32_t route = blockIdx.y;",
            "uint32_t lane_k = threadIdx.y;",
            "uint32_t group = uint32_t(group_ids[route]);",
            "__shared__ float partial[REDUCTION_TILE][OUT_TILE];",
            "float acc = 0.0f;",
            "if (out_col < OUT_DIM) {",
            " for (uint32_t k = lane_k; k < IN_DIM; k += REDUCTION_TILE) {",
            "  size_t wi = (size_t(group) * OUT_DIM + out_col) * IN_DIM + k;",
            "  uint32_t si = (group * SCALE_OUT + (out_col / ROW_WIDTH) * ROW_SCALES + (out_col % ROW_WIDTH) / SCALE_BLOCK_ROWS) * SCALE_COLS + k / SCALE_BLOCK;",
            accumulate_fp8!("route * IN_DIM + k", "wi", "route * SCALE_COLS + k / SCALE_BLOCK", "si"),
            " }",
            "}",
            "partial[threadIdx.y][threadIdx.x] = acc;",
            "__syncthreads();",
            "if (lane_k == 0 && out_col < OUT_DIM) {",
            " float sum = 0.0f;",
            " for (uint32_t lane = 0; lane < REDUCTION_TILE; ++lane) sum += partial[lane][threadIdx.x];",
            " out[route * OUT_DIM + out_col] = sum;",
            "}"
        ),
        CUDA_HEADER,
        true,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg(not(feature = "cuda"))]
fn grouped_linear_metal(
    input: &ProjectionRows,
    weight: &Array,
    scale: &Array,
    group_ids: &Array,
    token_indices: Option<&Array>,
    row_width: i32,
    block: [i32; 2],
    output_dtype: Dtype,
    stream: &Stream,
) -> Result<Array, Exception> {
    let routes = group_ids.dim(0);
    let in_dim = weight.dim(2);
    let out_dim = weight.dim(1);
    let tiled = routes <= TILED_ROW_THRESHOLD;
    let (kernel, config) = if tiled {
        (
            &GROUPED_LINEAR_KERNEL,
            grouped_tiled_config(
                routes,
                in_dim,
                out_dim,
                scale.dim(1),
                scale.dim(2),
                row_width,
                block,
            ),
        )
    } else {
        (
            &GROUPED_LINEAR_SCALAR_KERNEL,
            CustomKernelConfig::new()
                .with_template_arg_int("IN_DIM", in_dim)
                .with_template_arg_int("OUT_DIM", out_dim)
                .with_template_arg_int("SCALE_OUT", scale.dim(1))
                .with_template_arg_int("ROW_WIDTH", row_width)
                .with_template_arg_int("ROW_SCALES", ceil_div(row_width, block[0]))
                .with_template_arg_int("SCALE_BLOCK_ROWS", block[0])
                .with_template_arg_int("SCALE_BLOCK", block[1])
                .with_template_arg_int("SCALE_COLS", scale.dim(2))
                .with_grid([routes * out_dim, 1, 1])
                .with_thread_group([256, 1, 1]),
        )
    };
    let config = config
        .with_template_arg_bool("INDEXED_INPUT", token_indices.is_some())
        .with_template_arg_dtype("OutT", output_dtype)
        .with_template_arg_bool("WEIGHT_ONLY", input.scales.is_none())
        .with_output_arg([routes, out_dim], output_dtype);
    kernel.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(if tiled {
                grouped_linear_kernel()?
            } else {
                grouped_linear_scalar_kernel()?
            });
        }
        cell.borrow()
            .as_ref()
            .expect("grouped FP8 linear kernel initialized")
            .apply_one_device(
                [
                    &input.values,
                    input.kernel_scales(),
                    weight,
                    scale,
                    group_ids,
                    token_indices.unwrap_or(group_ids),
                ],
                &config,
                stream,
            )
    })
}

#[cfg(not(feature = "cuda"))]
fn grouped_linear_kernel() -> Result<MetalKernel, Exception> {
    MetalKernel::new(
        "block_fp8_grouped_linear_k16",
        ["input", "input_scale", "weight", "scale", "group_ids", "token_indices"],
        ["out"],
        concat!(
            "uint out_col = thread_position_in_grid.x;",
            "uint route = thread_position_in_grid.y / 16;",
            "uint lane_k = thread_position_in_grid.y % 16;",
            "uint local_col = thread_position_in_grid.x % 16;",
            "uint group = uint(group_ids[route]);",
            "uint input_row = INDEXED_INPUT ? uint(token_indices[route]) : route;",
            "uint input_base = input_row * IN_DIM;",
            "threadgroup float partial[REDUCTION_TILE][OUT_TILE];",
            "float acc = 0.0f;",
            "if (out_col < OUT_DIM) {",
            " for (uint k = lane_k; k < IN_DIM; k += REDUCTION_TILE) {",
            "  size_t wi = (size_t(group) * OUT_DIM + out_col) * IN_DIM + k;",
            "  uint si = (group * SCALE_OUT + (out_col / ROW_WIDTH) * ROW_SCALES + (out_col % ROW_WIDTH) / SCALE_BLOCK_ROWS) * SCALE_COLS + k / SCALE_BLOCK;",
            accumulate_fp8!("input_base + k", "wi", "input_row * SCALE_COLS + k / SCALE_BLOCK", "si"),
            " }",
            "}",
            "partial[lane_k][local_col] = acc;",
            "threadgroup_barrier(mem_flags::mem_threadgroup);",
            "if (lane_k == 0 && out_col < OUT_DIM) {",
            " float sum = 0.0f;",
            " for (uint lane = 0; lane < REDUCTION_TILE; ++lane) sum += partial[lane][local_col];",
            " out[route * OUT_DIM + out_col] = OutT(sum);",
            "}"
        ),
        METAL_HEADER,
        true,
        false,
    )
}

#[cfg(not(feature = "cuda"))]
fn grouped_linear_scalar_kernel() -> Result<MetalKernel, Exception> {
    MetalKernel::new(
        "block_fp8_grouped_linear_scalar",
        ["input", "input_scale", "weight", "scale", "group_ids", "token_indices"],
        ["out"],
        concat!(
            "uint elem = thread_position_in_grid.x;",
            "uint out_col = elem % OUT_DIM;",
            "uint route = elem / OUT_DIM;",
            "uint group = uint(group_ids[route]);",
            "float acc = 0.0f;",
            "size_t weight_base = (size_t(group) * OUT_DIM + out_col) * IN_DIM;",
            "uint input_row = INDEXED_INPUT ? uint(token_indices[route]) : route;",
            "uint input_base = input_row * IN_DIM;",
            "uint scale_base = (group * SCALE_OUT + (out_col / ROW_WIDTH) * ROW_SCALES + (out_col % ROW_WIDTH) / SCALE_BLOCK_ROWS) * SCALE_COLS;",
            "for (uint k = 0; k < IN_DIM; ++k) {",
            accumulate_fp8!("input_base + k", "weight_base + k", "input_row * SCALE_COLS + k / SCALE_BLOCK", "scale_base + k / SCALE_BLOCK"),
            "}",
            "out[elem] = OutT(acc);"
        ),
        METAL_HEADER,
        true,
        false,
    )
}

/// Applies one row segment per group from a rank-2 block-FP8 matrix.
///
/// `weight` is laid out as `[groups * group_stride, input_dims]`. Each input
/// row selects a group through `group_ids`; the output uses
/// `weight[group * group_stride + row_offset .. + output_dims]`. This is useful
/// for fused projections whose logical per-group matrices are concatenated in
/// the checkpoint output dimension.
///
/// This absorbed-MLA operation deliberately keeps floating-point activations:
/// The absorb path dequantizes this weight and applies an
/// einsum rather than invoking its dynamically activation-quantized linear.
#[allow(clippy::too_many_arguments)]
pub fn segmented_linear(
    input: &Array,
    weight: &Array,
    scale: &Array,
    group_ids: &Array,
    group_stride: i32,
    row_offset: i32,
    output_dims: i32,
    stream: &Stream,
) -> Result<Array, Exception> {
    if input.ndim() != 2 || weight.ndim() != 2 || scale.ndim() != 2 || group_ids.ndim() != 1 {
        return Err(Exception::custom(
            "segmented block-FP8 linear expects rank-2 input/weight/scale and rank-1 group ids",
        ));
    }
    let scale = decode_scale(scale, stream)?;
    if input.dim(0) != group_ids.dim(0)
        || input.dim(1) != weight.dim(1)
        || group_stride <= 0
        || row_offset < 0
        || output_dims <= 0
        || row_offset + output_dims > group_stride
        || weight.dim(0) % group_stride != 0
    {
        return Err(Exception::custom(
            "invalid segmented block-FP8 linear dimensions",
        ));
    }
    if is_cpu_stream(stream)? {
        return segmented_reference(
            input,
            weight,
            &scale,
            group_ids,
            group_stride,
            row_offset,
            output_dims,
            false,
            stream,
        );
    }
    let routes = input.dim(0);
    SEGMENTED_LINEAR_KERNEL.with(|cell| -> Result<_, Exception> {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(segmented_linear_kernel()?);
        }
        let config = CustomKernelConfig::new()
            .with_template_arg_int("IN_DIM", input.dim(1))
            .with_template_arg_int("OUT_DIM", output_dims)
            .with_template_arg_int("GROUP_STRIDE", group_stride)
            .with_template_arg_int("ROW_OFFSET", row_offset)
            .with_template_arg_int("SCALE_COLS", scale.dim(1))
            .with_template_arg_int("N_ELEMS", routes * output_dims)
            .with_grid([routes * output_dims, 1, 1])
            .with_thread_group([256, 1, 1])
            .with_output_arg([routes, output_dims], Dtype::Float32);
        cell.borrow()
            .as_ref()
            .expect("segmented FP8 linear kernel initialized")
            .apply_one_device([input, weight, &scale, group_ids], &config, stream)
    })
}

/// Applies the transpose of one row segment per group from a rank-2
/// block-FP8 matrix without dequantizing the complete matrix.
///
/// `input` has `segment_rows` columns and the result has `weight.dim(1)`
/// columns. Weight rows are selected with the same grouped segment layout as
/// [`segmented_linear`].
#[allow(clippy::too_many_arguments)]
pub fn segmented_transposed_linear(
    input: &Array,
    weight: &Array,
    scale: &Array,
    group_ids: &Array,
    group_stride: i32,
    row_offset: i32,
    stream: &Stream,
) -> Result<Array, Exception> {
    if input.ndim() != 2 || weight.ndim() != 2 || scale.ndim() != 2 || group_ids.ndim() != 1 {
        return Err(Exception::custom(
            "segmented transposed block-FP8 linear expects rank-2 input/weight/scale and rank-1 group ids",
        ));
    }
    let scale = decode_scale(scale, stream)?;
    if input.dim(0) != group_ids.dim(0)
        || group_stride <= 0
        || row_offset < 0
        || input.dim(1) <= 0
        || row_offset + input.dim(1) > group_stride
        || weight.dim(0) % group_stride != 0
    {
        return Err(Exception::custom(
            "invalid segmented transposed block-FP8 linear dimensions",
        ));
    }
    if is_cpu_stream(stream)? {
        return segmented_reference(
            input,
            weight,
            &scale,
            group_ids,
            group_stride,
            row_offset,
            input.dim(1),
            true,
            stream,
        );
    }
    let routes = input.dim(0);
    let output_dims = weight.dim(1);
    SEGMENTED_TRANSPOSED_LINEAR_KERNEL.with(|cell| -> Result<_, Exception> {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(segmented_transposed_linear_kernel()?);
        }
        let config = CustomKernelConfig::new()
            .with_template_arg_int("SEGMENT_ROWS", input.dim(1))
            .with_template_arg_int("OUT_DIM", output_dims)
            .with_template_arg_int("GROUP_STRIDE", group_stride)
            .with_template_arg_int("ROW_OFFSET", row_offset)
            .with_template_arg_int("SCALE_COLS", scale.dim(1))
            .with_template_arg_int("N_ELEMS", routes * output_dims)
            .with_grid([routes * output_dims, 1, 1])
            .with_thread_group([256, 1, 1])
            .with_output_arg([routes, output_dims], Dtype::Float32);
        cell.borrow()
            .as_ref()
            .expect("segmented transposed FP8 linear kernel initialized")
            .apply_one_device([input, weight, &scale, group_ids], &config, stream)
    })
}

#[cfg(not(feature = "cuda"))]
fn segmented_linear_kernel() -> Result<MetalKernel, Exception> {
    MetalKernel::new(
        "block_fp8_segmented_linear",
        ["input", "weight", "scale", "group_ids"],
        ["out"],
        concat!(
            "uint elem = thread_position_in_grid.x;",
            "if (elem >= N_ELEMS) return;",
            "uint out_col = elem % OUT_DIM;",
            "uint route = elem / OUT_DIM;",
            "uint group = uint(group_ids[route]);",
            "uint weight_row = group * GROUP_STRIDE + ROW_OFFSET + out_col;",
            "uint weight_base = weight_row * IN_DIM;",
            "uint input_base = route * IN_DIM;",
            "uint scale_base = (weight_row / 128) * SCALE_COLS;",
            "float acc = 0.0f;",
            "for (uint k = 0; k < IN_DIM; ++k) {",
            " float w = fp8_e4m3_to_float(weight[weight_base + k]);",
            " float s = float(scale[scale_base + k / 128]);",
            " acc += float(input[input_base + k]) * w * s;",
            "}",
            "out[elem] = acc;"
        ),
        METAL_HEADER,
        true,
        false,
    )
}

#[cfg(not(feature = "cuda"))]
fn segmented_transposed_linear_kernel() -> Result<MetalKernel, Exception> {
    MetalKernel::new(
        "block_fp8_segmented_transposed_linear",
        ["input", "weight", "scale", "group_ids"],
        ["out"],
        concat!(
            "uint elem = thread_position_in_grid.x;",
            "if (elem >= N_ELEMS) return;",
            "uint out_col = elem % OUT_DIM;",
            "uint route = elem / OUT_DIM;",
            "uint group = uint(group_ids[route]);",
            "uint input_base = route * SEGMENT_ROWS;",
            "uint first_weight_row = group * GROUP_STRIDE + ROW_OFFSET;",
            "float acc = 0.0f;",
            "for (uint k = 0; k < SEGMENT_ROWS; ++k) {",
            " uint weight_row = first_weight_row + k;",
            " uint weight_idx = weight_row * OUT_DIM + out_col;",
            " uint scale_idx = (weight_row / 128) * SCALE_COLS + out_col / 128;",
            " acc += float(input[input_base + k]) * fp8_e4m3_to_float(weight[weight_idx]) * float(scale[scale_idx]);",
            "}",
            "out[elem] = acc;"
        ),
        METAL_HEADER,
        true,
        false,
    )
}

#[cfg(feature = "cuda")]
fn segmented_linear_kernel() -> Result<CudaKernel, Exception> {
    CudaKernel::new(
        "block_fp8_segmented_linear",
        ["input", "weight", "scale", "group_ids"],
        ["out"],
        concat!(
            "auto elem = cooperative_groups::this_grid().thread_rank();",
            "if (elem >= N_ELEMS) return;",
            "uint32_t out_col = elem % OUT_DIM;",
            "uint32_t route = elem / OUT_DIM;",
            "uint32_t group = uint32_t(group_ids[route]);",
            "uint32_t weight_row = group * GROUP_STRIDE + ROW_OFFSET + out_col;",
            "uint32_t weight_base = weight_row * IN_DIM;",
            "uint32_t input_base = route * IN_DIM;",
            "uint32_t scale_base = (weight_row / 128) * SCALE_COLS;",
            "float acc = 0.0f;",
            "for (uint32_t k = 0; k < IN_DIM; ++k) {",
            " float w = fp8_e4m3_to_float(weight[weight_base + k]);",
            " float s = float(scale[scale_base + k / 128]);",
            " acc += float(input[input_base + k]) * w * s;",
            "}",
            "out[elem] = acc;"
        ),
        CUDA_HEADER,
        true,
        0,
    )
}

#[cfg(feature = "cuda")]
fn segmented_transposed_linear_kernel() -> Result<CudaKernel, Exception> {
    CudaKernel::new(
        "block_fp8_segmented_transposed_linear",
        ["input", "weight", "scale", "group_ids"],
        ["out"],
        concat!(
            "auto elem = cooperative_groups::this_grid().thread_rank();",
            "if (elem >= N_ELEMS) return;",
            "uint32_t out_col = elem % OUT_DIM;",
            "uint32_t route = elem / OUT_DIM;",
            "uint32_t group = uint32_t(group_ids[route]);",
            "uint32_t input_base = route * SEGMENT_ROWS;",
            "uint32_t first_weight_row = group * GROUP_STRIDE + ROW_OFFSET;",
            "float acc = 0.0f;",
            "for (uint32_t k = 0; k < SEGMENT_ROWS; ++k) {",
            " uint32_t weight_row = first_weight_row + k;",
            " uint32_t weight_idx = weight_row * OUT_DIM + out_col;",
            " uint32_t scale_idx = (weight_row / 128) * SCALE_COLS + out_col / 128;",
            " acc += float(input[input_base + k]) * fp8_e4m3_to_float(weight[weight_idx]) * float(scale[scale_idx]);",
            "}",
            "out[elem] = acc;"
        ),
        CUDA_HEADER,
        true,
        0,
    )
}

#[cfg(not(feature = "cuda"))]
pub(super) const METAL_HEADER: &str = concat!(
    "float fp8_e4m3_to_float(uint8_t bits) {",
    " if ((bits & 127) == 127) return as_type<float>(0x7fc00000u);",
    " uint16_t v = uint16_t(bits & 127) << 7;",
    " half converted = as_type<half>(v);",
    " converted *= 256.0h;",
    " return (bits & 128) ? -float(converted) : float(converted);",
    "}\n",
    "uint8_t float_to_fp8_e4m3(float value) {",
    " if (isnan(value)) return uint8_t(0x7f);",
    " uint sign = (as_type<uint>(value) >> 24) & 0x80u;",
    " float magnitude = min(abs(value), 448.0f);",
    " if (magnitude == 0.0f) return uint8_t(sign);",
    " uint code;",
    " if (magnitude < 0.015625f) {",
    "  int mantissa = int(rint(magnitude * 512.0f));",
    "  if (mantissa < 0) mantissa = 0;",
    "  code = mantissa >= 8 ? 8u : uint(mantissa);",
    " } else {",
    "  int exponent = int(floor(log2(magnitude)));",
    "  float base = exp2(float(exponent));",
    "  int mantissa = int(rint((magnitude / base - 1.0f) * 8.0f));",
    "  if (mantissa == 8) { exponent += 1; mantissa = 0; }",
    "  code = uint((exponent + 7) * 8 + mantissa);",
    "  if (code > 0x7eu) code = 0x7eu;",
    " }",
    " return uint8_t(sign | code);",
    "}\n",
);

#[cfg(feature = "cuda")]
const CUDA_HEADER: &str = concat!(
    "#include <cuda/std/cstddef>\n",
    "using cuda::std::size_t;\n",
    "#include <cooperative_groups.h>\n",
    "#include <cuda_fp16.h>\n",
    "#include <cuda/std/cstdint>\n",
    "using cuda::std::uint8_t;\n",
    "using cuda::std::uint16_t;\n",
    "using cuda::std::uint32_t;\n",
    "__device__ __forceinline__ float fp8_e4m3_to_float(uint8_t bits) {",
    " if ((bits & 127) == 127) return __uint_as_float(0x7fc00000u);",
    " uint16_t v = uint16_t(bits & 127) << 7;",
    " float converted = __half2float(__ushort_as_half(v)) * 256.0f;",
    " return (bits & 128) ? -converted : converted;",
    "}\n",
    "__device__ __forceinline__ uint8_t float_to_fp8_e4m3(float value) {",
    " if (isnan(value)) return uint8_t(0x7f);",
    " uint32_t sign = (__float_as_uint(value) >> 24) & 0x80u;",
    " float magnitude = fminf(fabsf(value), 448.0f);",
    " if (magnitude == 0.0f) return uint8_t(sign);",
    " uint32_t code;",
    " if (magnitude < 0.015625f) {",
    "  int mantissa = int(nearbyintf(magnitude * 512.0f));",
    "  if (mantissa < 0) mantissa = 0;",
    "  code = mantissa >= 8 ? 8u : uint32_t(mantissa);",
    " } else {",
    "  int exponent = int(floorf(log2f(magnitude)));",
    "  float base = exp2f(float(exponent));",
    "  int mantissa = int(nearbyintf((magnitude / base - 1.0f) * 8.0f));",
    "  if (mantissa == 8) { exponent += 1; mantissa = 0; }",
    "  code = uint32_t((exponent + 7) * 8 + mantissa);",
    "  if (code > 0x7eu) code = 0x7eu;",
    " }",
    " return uint8_t(sign | code);",
    "}\n",
);
