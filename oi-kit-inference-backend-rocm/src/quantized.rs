//! GGUF block-quantized parameters.
//!
//! Loading refuses every block format with `Unsupported` (see
//! [`refuse_decoded`]): the backend has no kernels for them, and their
//! decoded F32 values exceed the encoded bytes that parameter memory and
//! residency reservations are planned from. Validation refuses each block
//! source before any of its bytes are read, so the decoding below (the
//! shared `BlockDecoder` into dense F32 for the dense path) does not run
//! while loading.
//!
//! Decoding is bounded: one tile of rows of at most one staging chunk of
//! F32 (or one row, if a row is larger) is decoded on the host at a time and
//! copied into the pinned staging pool before its upload is enqueued, so
//! host memory beyond the encoded tensor is one tile plus the pool's cap.

use oi_kit_inference_checkpoint::{Endian, GgmlType, LinearFormat};
use oi_kit_inference_gguf::{BlockDecoder, IQuantTensor};
use oi_kit_inference_nn::{Error, LinearFormatSpec};
use saferocm::{Array, DType};

use crate::{
    error::{invalid, unsupported},
    tensor::native,
    RocmContext, RocmTensor,
};

/// Whether the shared `BlockDecoder` decodes GGUF blocks of `format` stored
/// with `endian`; loading refuses all of them (see [`refuse_decoded`]).
pub(crate) fn decodes(format: GgmlType, endian: Endian) -> bool {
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

/// The block format a projection's weight is declared in, `None` for dense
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
        encoding => Err(unsupported(format!(
            "the ROCm backend does not load {encoding:?} projections"
        ))),
    }
}

/// Bytes of the dense F32 values decoded from `encoded` bytes of whole
/// `format` blocks, `None` when they are not whole blocks.
pub(crate) fn decoded_bytes(format: GgmlType, encoded: u64) -> Option<u64> {
    let (block, bytes) = format.block_and_bytes().ok()?;
    if bytes == 0 || !encoded.is_multiple_of(bytes) {
        return None;
    }
    (encoded / bytes)
        .checked_mul(block)?
        .checked_mul(std::mem::size_of::<f32>() as u64)
}

/// Row geometry of packed blocks: the decoder, the logical shape, the row
/// count, the row width in values and the bytes per packed row.
struct Geometry {
    decoder: BlockDecoder,
    shape: Vec<i32>,
    rows: usize,
    columns: usize,
    row_bytes: usize,
}

fn geometry(value: &IQuantTensor) -> Result<Geometry, Error> {
    if !decodes(value.ggml_type, value.endian) {
        return Err(unsupported(format!(
            "the ROCm backend does not decode {:?} {:?} GGUF blocks",
            value.endian, value.ggml_type
        )));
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
    let shape = shape
        .iter()
        .map(|&dim| i32::try_from(dim))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| invalid("GGUF tensor shape exceeds i32"))?;
    Ok(Geometry {
        decoder,
        shape,
        rows,
        columns,
        row_bytes,
    })
}

/// Decodes `value`'s packed rows on the host into a new dense F32 device
/// array of its logical shape, tile by tile, and records the block format.
pub(crate) fn decode_blocks(
    value: &IQuantTensor,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    let Geometry {
        decoder,
        shape,
        rows,
        columns,
        row_bytes,
    } = geometry(value)?;
    let dims = crate::tensor::dims(&shape)?;
    let fail = native(context, "upload decoded GGUF blocks");
    let output = Array::empty_on(context.stream(), DType::F32, &dims).map_err(&fail)?;
    let (chunk_bytes, _) = context.device().staging_limits();
    let row_f32_bytes = columns * std::mem::size_of::<f32>();
    let tile_rows = (chunk_bytes / row_f32_bytes).clamp(1, rows);
    let mut decoded = vec![0f32; tile_rows * columns];
    let mut bytes = Vec::with_capacity(tile_rows * row_f32_bytes);
    for first in (0..rows).step_by(tile_rows) {
        let count = tile_rows.min(rows - first);
        let values = &mut decoded[..count * columns];
        decoder
            .decode_into(
                &value.data[first * row_bytes..(first + count) * row_bytes],
                values,
            )
            .map_err(Error::other_source)?;
        bytes.clear();
        bytes.extend(values.iter().flat_map(|value| value.to_le_bytes()));
        context
            .stream()
            .upload_staged(&bytes, output.buffer(), first * row_f32_bytes)
            .map_err(&fail)?;
    }
    Ok(RocmTensor::from_array(output)?.with_blocks(value.ggml_type))
}

/// Decodes `value`'s packed rows into `output`, which must hold exactly its
/// dense F32 values, and returns their logical shape.
pub(crate) fn decode_blocks_into(
    value: &IQuantTensor,
    output: &mut [f32],
) -> Result<Vec<i32>, Error> {
    let Geometry {
        decoder,
        shape,
        rows,
        columns,
        ..
    } = geometry(value)?;
    if rows.checked_mul(columns) != Some(output.len()) {
        return Err(invalid("decoded GGUF extent differs from its destination"));
    }
    decoder
        .decode_into(&value.data, output)
        .map_err(Error::other_source)?;
    Ok(shape)
}
