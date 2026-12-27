//! Packed Metal projections and lookups over native checkpoint byte buffers.

use candle_core::{DType, Result, Tensor};
use objc2_metal::MTLSize;
use oi_kit_inference_checkpoint::{AffineQuantization, GgmlType};

use crate::metal::{size, Launch};

pub(crate) fn decode_q4_0(weight: &Tensor, rows: usize, columns: usize) -> Result<Tensor> {
    let row_bytes = columns / 32 * 18;
    if !columns.is_multiple_of(32) || weight.dims2()? != (rows, row_bytes) {
        candle_core::bail!("Q4_0 tile does not match its block layout");
    }
    let shape = candle_core::Shape::from((rows, columns));
    Launch {
        kernel: "decode_q4_0",
        shape: &shape,
        dtype: DType::F32,
        grid: size(shape.elem_count()),
        group: 64,
    }
    .unary(weight, [])
}

pub(crate) fn decode_affine(
    weight: &Tensor,
    scale: &Tensor,
    offset: &Tensor,
    columns: usize,
    format: AffineQuantization,
) -> Result<Tensor> {
    let (rows, words) = weight.dims2()?;
    let shape = candle_core::Shape::from((rows, columns));
    Launch {
        kernel: "decode_affine_words",
        shape: &shape,
        dtype: DType::F32,
        grid: size(shape.elem_count()),
        group: 64,
    }
    .ternary(
        weight,
        &scale.to_dtype(DType::F32)?,
        &offset.to_dtype(DType::F32)?,
        [
            u32::try_from(columns)?,
            u32::try_from(words)?,
            u32::try_from(format.group_size)?,
            u32::try_from(format.bits)?,
        ],
    )
}

pub(crate) fn project(
    input: &Tensor,
    weight: &Tensor,
    format: GgmlType,
    columns: usize,
    outputs: usize,
    packed_activations: Option<&mut Option<Tensor>>,
    matrix_tiles: bool,
) -> Result<Tensor> {
    let (format_id, block_width, block_bytes) = format_geometry(format)?;
    let activation_bytes = if block_width == 32 { 36 } else { 292 };
    let mut shape = input.dims().to_vec();
    let width = shape.last_mut().ok_or_else(|| {
        candle_core::Error::Msg("packed projection requires a feature axis".into())
    })?;
    if *width != columns || columns == 0 || !columns.is_multiple_of(block_width) {
        candle_core::bail!("packed projection width does not match its block layout");
    }
    let rows = input.elem_count() / columns;
    *width = outputs;
    if rows == 0 {
        return Tensor::zeros(shape, DType::F32, input.device());
    }
    if matches!(format, GgmlType::IQ4NL | GgmlType::IQ4XS) {
        return Launch {
            kernel: "iq4_projection",
            shape: &shape.into(),
            dtype: DType::F32,
            grid: MTLSize {
                width: outputs,
                height: rows,
                depth: 1,
            },
            group: 64,
        }
        .binary(
            input,
            weight,
            [
                u32::try_from(columns)?,
                format_id,
                block_width as u32,
                block_bytes as u32,
            ],
        );
    }
    let Some(scratch) = packed_activations else {
        // Keep one group of 32 lanes on each output. Each lane unpacks one
        // weight at a time and shares it across up to four input rows.
        return Launch {
            kernel: "packed_weight_matmul",
            shape: &shape.into(),
            dtype: DType::F32,
            grid: MTLSize {
                width: 32,
                height: outputs,
                depth: rows.div_ceil(4),
            },
            group: 32,
        }
        .binary(
            input,
            weight,
            [
                u32::try_from(columns)?,
                format_id,
                u32::try_from(block_bytes)?,
                u32::try_from(rows)?,
            ],
        );
    };
    let blocks = columns / block_width;
    let blocks_total = input.elem_count() / block_width;
    let activation_shape = candle_core::Shape::from((rows, blocks, activation_bytes));
    // The activation kernel depends only on block width. Q4_K, Q5_K and
    // Q6_K therefore share one packing even with different output widths.
    if scratch
        .as_ref()
        .is_none_or(|packed| packed.shape() != &activation_shape)
    {
        *scratch = None;
        let quantized = Launch {
            kernel: if block_width == 32 {
                "quantize_activation32"
            } else {
                "quantize_activation256"
            },
            shape: &activation_shape,
            dtype: DType::U8,
            grid: size(blocks_total),
            group: 64,
        }
        .unary(input, [])?;
        oi_kit_inference_core::performance::record(|c| {
            oi_kit_inference_core::performance::peak(
                &mut c.peak_scratch_bytes,
                quantized.elem_count() as u64,
            );
        });
        *scratch = Some(quantized);
    } else {
        oi_kit_inference_core::performance::implementation("candle.metal.reuse_packed_input");
    }
    let (_, row_bytes) = weight.dims2()?;
    Launch {
        shape: &shape.into(),
        dtype: DType::F32,
        grid: MTLSize {
            width: outputs,
            height: rows,
            depth: 1,
        },
        kernel: if block_width == 32 {
            "packed_matmul32"
        } else {
            "packed_matmul256"
        },
        group: 64,
    }
    .binary(
        scratch.as_ref().expect("prepared packed input"),
        weight,
        [
            u32::try_from(blocks)?,
            u32::try_from(row_bytes)?,
            format_id,
            u32::try_from(if matrix_tiles { rows / 4 * 4 } else { 0 })?,
        ],
    )
}

pub(crate) fn embedding(
    weight: &Tensor,
    ids: &[u32],
    format: GgmlType,
    shape: Vec<usize>,
    hidden: usize,
    row_bytes: usize,
) -> Result<Tensor> {
    let (format_id, block_width, block_bytes) = format_geometry(format)?;
    if ids.is_empty() {
        return Tensor::zeros(shape, DType::F32, weight.device());
    }
    let ids = Tensor::from_slice(ids, ids.len(), weight.device())?;
    Launch {
        kernel: "packed_embedding",
        shape: &shape.into(),
        dtype: DType::F32,
        grid: MTLSize {
            width: hidden,
            height: ids.elem_count(),
            depth: 1,
        },
        group: 64,
    }
    .binary(
        weight,
        &ids,
        [
            u32::try_from(row_bytes)?,
            format_id,
            u32::try_from(block_width)?,
            u32::try_from(block_bytes)?,
        ],
    )
}

pub(crate) fn format_geometry(format: GgmlType) -> Result<(u32, usize, usize)> {
    let id = match format {
        GgmlType::Q5_0 => 0,
        GgmlType::Q8_0 => 1,
        GgmlType::Q4K => 2,
        GgmlType::Q5K => 3,
        GgmlType::Q6K => 4,
        GgmlType::IQ4NL => 5,
        GgmlType::IQ4XS => 6,
        _ => candle_core::bail!("unsupported packed Metal format"),
    };
    let (width, bytes) = format.block_and_bytes().map_err(candle_core::Error::wrap)?;
    Ok((id, usize::try_from(width)?, usize::try_from(bytes)?))
}
