//! Bounded accumulation of weighted rows from encoded embedding tables.

use crate::{Error, Index, Tensor, TensorElementType};

/// Uses the table's lookup arithmetic for coefficients, accumulating bounded
/// vocabulary blocks in FP32 before narrowing the completed embedding.
pub fn weighted_embedding_rows<T: Tensor>(
    coefficients: &T,
    vocabulary: i32,
    context: &T::Context,
    mut lookup: impl FnMut(&T) -> Result<T, Error>,
    mut settle: impl FnMut(&T) -> Result<(), Error>,
) -> Result<T, Error> {
    if vocabulary <= 0 || coefficients.shape().last() != Some(&vocabulary) {
        return Err(Error::backend(
            "weighted embedding requires a complete vocabulary axis",
        ));
    }
    let flat = coefficients.reshape(&[-1, vocabulary], context)?;
    let mut output: Option<T> = None;
    let mut element = None;
    for start in (0..vocabulary).step_by(512) {
        let end = start.saturating_add(512).min(vocabulary);
        let ids = T::from_i32_slice(&(start..end).collect::<Vec<_>>(), &[end - start], context)?;
        let rows = lookup(&ids)?;
        let dtype = rows
            .element_type()
            .ok_or_else(|| Error::backend("unknown embedding row dtype"))?;
        let weights = flat
            .index(&[Index::Full, Index::Range(start, end)], context)?
            .cast_float(dtype, context)?
            .cast_float(TensorElementType::F32, context)?;
        let contribution = T::matmul(
            &weights,
            &rows.cast_float(TensorElementType::F32, context)?,
            context,
        )?;
        let sum = match output {
            Some(previous) => previous.add(&contribution, context)?,
            None => contribution,
        };
        settle(&sum)?;
        output = Some(sum);
        element = Some(dtype);
    }
    let output = output.expect("positive vocabulary");
    let mut shape = coefficients.shape().to_vec();
    *shape.last_mut().expect("validated vocabulary axis") = output.dim(1);
    output
        .cast_float(element.expect("positive vocabulary"), context)?
        .reshape(&shape, context)
}

/// Gather complete four-bit projection rows before converting the selected
/// groups to FP32 activations. The backing table remains encoded.
pub fn lookup_block_rows<T: Tensor>(table: &T, ids: &T, context: &T::Context) -> Result<T, Error> {
    use oi_kit_inference_checkpoint::recipe::BlockEncoding;
    let invalid = || Error::backend("invalid packed embedding shape");
    let dimensions = table
        .shape()
        .iter()
        .map(|&n| n as usize)
        .collect::<Vec<_>>();
    let [_, width] = BlockEncoding::projection_shape(&dimensions).ok_or_else(invalid)?;
    let mut shape = ids.shape().to_vec();
    shape.push(i32::try_from(width).map_err(Error::from)?);
    let len = shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d as usize))
        .ok_or_else(invalid)?;
    let mut values = vec![0f32; len];
    table
        .take_axis(ids, 0, context)?
        .with_packed_bytes(context, |bytes| {
            BlockEncoding::projection_tile(dimensions[2], bytes, &mut values)
                .map_err(Error::other_source)
        })?;
    T::from_f32_slice(&values, &shape, context)
}
