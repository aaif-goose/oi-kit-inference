//! Device-resident stages for selectors that rank full-row F32 probabilities.
use super::*;

/// Metal arithmetic may flush F32 subnormals. CUDA scalar add and multiply
/// use gradual underflow in Candle's standard kernels.
pub(super) fn binary(
    lhs: &CandleTensor,
    rhs: &NativeTensor,
    product: bool,
) -> Result<CandleTensor, Error> {
    CandleTensor::wrap((|| {
        let rhs = rhs.to_dtype(DType::F32)?.broadcast_as(lhs.value.shape())?;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if lhs.value.device().is_metal() {
            return crate::metal::Launch {
                kernel: "router_binary",
                shape: lhs.value.shape(),
                dtype: DType::F32,
                grid: crate::metal::size(lhs.value.elem_count()),
                group: 32,
            }
            .binary(&lhs.value, &rhs, [u32::from(product)]);
        }
        if product {
            lhs.value.mul(&rhs)
        } else {
            lhs.value.add(&rhs)
        }
    })())
}

pub(super) fn weights(
    selector: &CandleSelector,
    scores: &CandleTensor,
    ids: CandleTensor,
    input_dtype: DType,
    caller_ids: bool,
) -> Result<GroupSelection<CandleTensor>, Error> {
    let shape = selector.checked_selection_shape(scores, &ids)?;
    let index = crate::tensor::widen_i32(&ids.value)
        .and_then(|v| v.reshape(shape.as_slice()))
        .map_err(Error::other_source)?;
    let ids = if ids.value.dims() == shape {
        ids
    } else {
        CandleTensor::wrap(crate::tensor::narrow_i64(&index))?
    };
    if caller_ids && index.elem_count() > 0 {
        let width = i64::from(selector.spec.selection().group_count());
        let valid = index
            .ge(0i64)
            .and_then(|ok| {
                ok.mul(&index.lt(width)?)?
                    .to_dtype(DType::F32)?
                    .min_all()?
                    .to_scalar::<f32>()
            })
            .map_err(Error::other_source)?;
        if valid == 0. {
            return Err(Error::backend("invalid selected group"));
        }
    }
    let gathered = CandleTensor::wrap(scores.value.gather(&index, 1))?;
    let spec = selector.spec.selection();
    let mut weights = CandleTensor::wrap(crate::row_kernels::normalize(&gathered.value, spec))?;
    if caller_ids && weights.value.elem_count() > 0 {
        let finite = weights
            .value
            .abs()
            .and_then(|v| {
                v.le(f32::MAX)?
                    .to_dtype(DType::F32)?
                    .min_all()?
                    .to_scalar::<f32>()
            })
            .map_err(Error::other_source)?;
        if finite == 0. {
            return Err(Error::backend("invalid selected score or normalization"));
        }
    }
    if let Some(scale) = &selector.coefficient_scale {
        let scales = scale
            .as_ref()
            .value
            .index_select(&index.flatten_all().map_err(Error::other_source)?, 0)
            .and_then(|v| v.reshape(shape.as_slice()))
            .map_err(Error::other_source)?;
        weights = binary(&weights, &scales, true)?;
    }
    let dtype = routing_dtype(
        selector.spec.arithmetic().coefficients,
        input_dtype,
        DType::F32,
    );
    Ok(GroupSelection::new(
        ids,
        gathered,
        CandleTensor::wrap(if dtype == DType::BF16 {
            crate::row_kernels::to_bfloat16(&weights.value)
        } else {
            weights.value.to_dtype(dtype)
        })?,
    ))
}
