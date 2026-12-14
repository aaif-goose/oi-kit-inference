//! E4M3 block-FP8 projections.
//!
//! A block-FP8 projection keeps its weight as the checkpoint's E4M3 bytes
//! (U8 `[rows, columns]`, tagged [`Encoding::BlockFp8`]) and its inverse
//! scales as their own parameter, one F32, F16 or BF16 value per 128 x 128
//! block, as stored. Only 128 x 128 blocks with floating-point scales are
//! supported.
//!
//! Loading binds the E4M3 bytes as U8 and records the encoding on them;
//! operations other than the projection refuse such a weight (see
//! `RocmTensor::logical`).

use oi_kit_inference_checkpoint::{BlockFp8Format, BlockFp8ScaleEncoding, LinearFormat};
use oi_kit_inference_nn::{Error, LinearFormatSpec, Parameter};
use saferocm::array::BLOCK_FP8_EDGE;

use crate::{
    error::{invalid, unsupported},
    tensor::Encoding,
    RocmContext, RocmTensor,
};

/// Whether this backend loads block-FP8 weights of `format`: 128 x 128
/// blocks with floating-point inverse scales.
pub(crate) fn supported_format(format: BlockFp8Format) -> bool {
    format.block_rows as usize == BLOCK_FP8_EDGE
        && format.block_columns as usize == BLOCK_FP8_EDGE
        && format.scale_encoding == BlockFp8ScaleEncoding::FloatingPoint
}

/// The encoding of a `[rows, columns]` projection weight declared by
/// `spec`, which must be block-FP8; a typed rejection for formats this
/// backend does not load.
pub(crate) fn encoding(spec: &LinearFormatSpec, rows: i32) -> Result<Encoding, Error> {
    spec.validate()?;
    let LinearFormat::E4M3BlockFp8(format) = spec.encoding() else {
        return Err(invalid("expected a block-FP8 projection"));
    };
    if !supported_format(format) {
        return Err(unsupported(format!(
            "the ROCm backend loads block-FP8 weights only in 128 x 128 blocks with \
             floating-point scales, not {format:?}"
        )));
    }
    let rows = usize::try_from(rows).map_err(|_| invalid("negative projection rows"))?;
    Ok(Encoding::BlockFp8 {
        rows_per_partition: spec.row_layout().rows_per_partition(rows)?,
    })
}

/// The slot of the scale companion of a `[rows, columns]` block-FP8 weight.
pub(crate) fn scale_slot(
    spec: &LinearFormatSpec,
    rows: i32,
    columns: i32,
    context: &RocmContext,
) -> Result<Parameter<RocmTensor>, Error> {
    let parameter = spec
        .scale()
        .ok_or_else(|| invalid("block-FP8 projection without a scale companion"))?;
    let extent = |value: i32| usize::try_from(value).map_err(|_| invalid("negative extent"));
    let shape = [
        spec.row_layout()
            .scale_rows(extent(rows)?, BLOCK_FP8_EDGE)?,
        extent(columns)?.div_ceil(BLOCK_FP8_EDGE),
    ];
    let shape = shape
        .iter()
        .map(|&dim| i32::try_from(dim).map_err(|_| invalid("scale extent exceeds i32")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Parameter::new(
        parameter.clone(),
        RocmTensor::placeholder(&shape, context)?,
    ))
}
