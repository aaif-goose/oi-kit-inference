//! GGUF block-quantized parameters.
//!
//! Blocks of the formats with device kernels (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
//! Q2_K, Q3_K, Q4_K, Q5_K, Q6_K; see [`device_format`]) stay packed on the
//! device: a parameter holds the encoded rows as a U8 `[rows, row bytes]`
//! array, so device memory equals the encoded size. Projections multiply
//! them through `saferocm`'s packed kernels, embeddings decode the gathered
//! rows, and the few operations without a packed kernel (a weighted sum
//! over the vocabulary) decode the whole matrix into a transient F32 array.
//! The numeric rule is `saferocm::array::packed`'s: weights decoded exactly
//! as the shared `BlockDecoder` decodes them, products accumulated in F32
//! against F32 activations, so results equal the dense product with the
//! decoded F32 weight up to summation order.
//!
//! Blocks of the other formats `BlockDecoder` reads (the IQ types, MXFP4,
//! NVFP4) are refused with `Unsupported` in every loading mode (see
//! [`refuse_decoded`]).

use oi_kit_inference_checkpoint::{Endian, GgmlType, LinearFormat};
use oi_kit_inference_gguf::{BlockDecoder, IQuantTensor};
use oi_kit_inference_nn::Tensor;
use oi_kit_inference_nn::{Error, LinearFormatSpec};
use saferocm::{array::BlockFormat, Array, DType};

use crate::{
    error::{invalid, unsupported},
    tensor::{native, wrap},
    RocmContext, RocmTensor,
};

/// The device block format GGUF blocks of `format` are kept packed in, or
/// `None` for a format this backend does not keep packed, which loading
/// refuses.
pub(crate) fn device_format(format: GgmlType) -> Option<BlockFormat> {
    Some(match format {
        GgmlType::Q4_0 => BlockFormat::Q4_0,
        GgmlType::Q4_1 => BlockFormat::Q4_1,
        GgmlType::Q5_0 => BlockFormat::Q5_0,
        GgmlType::Q5_1 => BlockFormat::Q5_1,
        GgmlType::Q8_0 => BlockFormat::Q8_0,
        GgmlType::Q4K => BlockFormat::Q4K,
        GgmlType::Q5K => BlockFormat::Q5K,
        GgmlType::Q6K => BlockFormat::Q6K,
        GgmlType::Q2K => BlockFormat::Q2K,
        GgmlType::Q3K => BlockFormat::Q3K,
        _ => return None,
    })
}

/// The values of a packed row of `row_bytes` bytes of `format`, or `None`
/// when `format` is not kept packed or the bytes are not whole blocks.
pub(crate) fn packed_columns(format: GgmlType, row_bytes: usize) -> Option<usize> {
    let format = device_format(format)?;
    (row_bytes > 0 && row_bytes.is_multiple_of(format.block_bytes()))
        .then(|| row_bytes / format.block_bytes() * format.block_values())
}

/// Bytes a parameter of `encoded` bytes of whole `format` blocks holds on
/// the device or in a host copy: the encoded bytes of a format kept packed;
/// `None` for another format or when they are not whole blocks.
pub(crate) fn held_bytes(format: GgmlType, encoded: u64) -> Option<u64> {
    let device = device_format(format)?;
    (encoded > 0 && encoded.is_multiple_of(device.block_bytes() as u64)).then_some(encoded)
}

/// Whether GGUF blocks of `format` stored with `endian` are loaded, which
/// they are only when kept packed.
pub(crate) fn decodes(format: GgmlType, endian: Endian) -> bool {
    cfg!(target_endian = "little")
        && endian == Endian::Little
        && device_format(format).is_some()
        && BlockDecoder::new(format, endian).is_ok()
}

/// Whether `BlockDecoder` reads GGUF blocks of `format` stored with
/// `endian`: the formats this backend loads and those it refuses with
/// [`refuse_decoded`]. Planning admits both, so that a refused format
/// reaches loading and is reported with its reason.
pub(crate) fn known_blocks(format: GgmlType, endian: Endian) -> bool {
    cfg!(target_endian = "little")
        && endian == Endian::Little
        && format.block_and_bytes().is_ok_and(|(block, _)| block > 1)
        && BlockDecoder::new(format, endian).is_ok()
}

/// The rejection of GGUF blocks of `format`, which has no device kernel.
/// Loading them would decode them to F32, several times the encoded bytes
/// that loading plans parameter memory and residency budgets from.
pub(crate) fn refuse_decoded(format: GgmlType) -> Error {
    unsupported(format!(
        "the ROCm backend does not load {format:?} GGUF blocks in any loading mode \
         (resident, host-layerwise or disk-streamed): it has no {format:?} kernel, and \
         their decoded F32 values exceed the encoded bytes parameter memory is planned from"
    ))
}

/// [`refuse_decoded`] for a format `BlockDecoder` reads but this backend
/// does not keep packed, the generic `fallback` otherwise.
pub(crate) fn refuse_blocks(format: GgmlType, endian: Endian, fallback: Error) -> Error {
    if device_format(format).is_none() && BlockDecoder::new(format, endian).is_ok() {
        refuse_decoded(format)
    } else {
        fallback
    }
}

/// The block format a projection's weight is loaded from, `None` for dense
/// weights, or a typed rejection for encodings this backend does not load.
pub(crate) fn weight_blocks(
    format: &LinearFormatSpec,
    columns: i32,
) -> Result<Option<GgmlType>, Error> {
    format.validate()?;
    match format.encoding() {
        LinearFormat::Dense => Ok(None),
        LinearFormat::GgufIQuant { ggml_type, endian } if decodes(ggml_type, endian) => {
            let (block, _) = ggml_type.block_and_bytes().map_err(Error::other_source)?;
            if columns <= 0 || columns % block as i32 != 0 {
                return Err(invalid(format!(
                    "{ggml_type:?} rows of {columns} values are not whole blocks of {block}"
                )));
            }
            Ok(Some(ggml_type))
        }
        LinearFormat::GgufIQuant { ggml_type, endian } => Err(refuse_blocks(
            ggml_type,
            endian,
            unsupported(format!(
                "the ROCm backend does not load {:?} projections",
                format.encoding()
            )),
        )),
        encoding => Err(unsupported(format!(
            "the ROCm backend does not load {encoding:?} projections"
        ))),
    }
}

/// Row geometry of packed blocks: the row count and the bytes per packed
/// row.
struct Geometry {
    rows: usize,
    row_bytes: usize,
}

fn geometry(value: &IQuantTensor) -> Result<Geometry, Error> {
    if !decodes(value.ggml_type, value.endian) {
        return Err(refuse_blocks(
            value.ggml_type,
            value.endian,
            unsupported(format!(
                "the ROCm backend does not load {:?} {:?} GGUF blocks",
                value.endian, value.ggml_type
            )),
        ));
    }
    let decoder = BlockDecoder::new(value.ggml_type, value.endian).map_err(Error::other_source)?;
    let shape = value
        .shape
        .iter()
        .map(|&dim| usize::try_from(dim))
        .collect::<Result<Vec<_>, _>>()
        .map_err(Error::from)?;
    let (&columns, outer) = shape
        .split_last()
        .ok_or_else(|| invalid("GGUF blocks need at least one axis"))?;
    let rows = outer
        .iter()
        .try_fold(1usize, |rows, &dim| rows.checked_mul(dim))
        .ok_or_else(|| invalid("GGUF block rows overflow"))?;
    if rows == 0 || columns == 0 || !value.data.len().is_multiple_of(rows) {
        return Err(invalid(
            "GGUF block bytes do not divide into the tensor's rows",
        ));
    }
    let row_bytes = value.data.len() / rows;
    if decoder.output_len(row_bytes).map_err(Error::other_source)? != columns {
        return Err(invalid("GGUF block row length differs from the row width"));
    }
    Ok(Geometry { rows, row_bytes })
}

/// A new device parameter holding `value`'s packed rows (the upload is
/// enqueued, not awaited).
pub(crate) fn load_blocks(
    value: &IQuantTensor,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    let Geometry {
        rows, row_bytes, ..
    } = geometry(value)?;
    let array = Array::from_bytes(context.stream(), DType::U8, &[rows, row_bytes], &value.data)
        .map_err(native(context, "upload GGUF blocks"))?;
    Ok(RocmTensor::from_array(array)?.with_blocks(value.ggml_type))
}

/// The shape of `value`'s host bytes as its device parameter holds them:
/// the packed rows, U8 `[rows, row bytes]`.
pub(crate) fn packed_host_layout(value: &IQuantTensor) -> Result<Vec<i32>, Error> {
    let Geometry {
        rows, row_bytes, ..
    } = geometry(value)?;
    let extent = |value: usize| i32::try_from(value).map_err(|_| invalid("GGUF rows exceed i32"));
    Ok(vec![extent(rows)?, extent(row_bytes)?])
}

fn packed_format(weight: &RocmTensor) -> Result<BlockFormat, Error> {
    weight
        .blocks()
        .filter(|_| weight.is_packed())
        .and_then(device_format)
        .ok_or_else(|| invalid("expected a packed GGUF parameter"))
}

/// `input @ weightᵀ + bias` with a packed weight, as a new F32 array: the
/// input is converted to F32 (the weight's value dtype) and the bias, if
/// any, added in F32 (`saferocm`'s `packed_linear`).
pub(crate) fn packed_projection(
    input: &RocmTensor,
    weight: &RocmTensor,
    bias: Option<&RocmTensor>,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    let format = packed_format(weight)?;
    if input.rank() == 0 || input.shape().last() != weight.shape().get(1) {
        return Err(invalid("linear input feature count differs from weight"));
    }
    let input = input.cast_dtype(DType::F32, context)?;
    let bias = bias
        .map(|bias| bias.cast_dtype(DType::F32, context))
        .transpose()?;
    wrap(
        context
            .gemm()
            .packed_linear(
                context.stream(),
                input.array(),
                weight.array(),
                format,
                bias.as_ref().map(RocmTensor::array),
            )
            .map(|(product, _)| product),
        context,
        "packed linear",
    )
}

/// Rows `ids` (any shape) of a packed weight decoded to F32, shaped
/// `[ids..., columns]`; invalid ids are reported as `take_axis` reports
/// them.
pub(crate) fn packed_rows(
    weight: &RocmTensor,
    ids: &RocmTensor,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    let format = packed_format(weight)?;
    let columns = weight.dim(1);
    let gathered = RocmTensor::from_array(weight.array().clone())?.take_axis(ids, 0, context)?;
    let count = ids.shape().iter().product::<i32>();
    let row_bytes = *gathered
        .shape()
        .last()
        .expect("gathered rows keep their bytes");
    let gathered = gathered.reshape(&[count, row_bytes], context)?;
    let decoded = wrap(
        gathered
            .array()
            .dequantize_blocks(context.stream(), format, columns as usize),
        context,
        "decode packed rows",
    )?;
    let mut shape = ids.shape().to_vec();
    shape.push(columns);
    decoded.reshape(&shape, context)
}

/// A packed weight decoded to a new dense F32 array of its logical shape,
/// counted in [`RocmContext::packed_decodes`].
pub(crate) fn dequantized(weight: &RocmTensor, context: &RocmContext) -> Result<RocmTensor, Error> {
    let format = packed_format(weight)?;
    context.record_packed_decode(weight.shape().iter().map(|&dim| dim as usize).product());
    wrap(
        weight
            .array()
            .dequantize_blocks(context.stream(), format, weight.dim(1) as usize),
        context,
        "decode packed weight",
    )
}
