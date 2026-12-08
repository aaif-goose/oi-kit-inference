//! Row and column controls over the regular Candle router projection.
use super::*;
use oi_kit_inference_nn::routing_intervention::{RoutingMechanism, RoutingRows};
use oi_kit_inference_nn::TopKGroupSelectionSpec;

pub(super) struct NativeRouting<'a> {
    pub selector: &'a mut CandleSelector,
    pub context: &'a CandleContext,
    pub input_dtype: DType,
}

impl NativeRouting<'_> {
    fn row_mask(&self, tokens: usize, rows: &[usize]) -> candle_core::Result<NativeTensor> {
        let mut mask = vec![0u8; tokens];
        for &row in rows {
            mask[row] = 1;
        }
        NativeTensor::from_vec(mask, (tokens, 1), &self.context.device)
    }

    fn columns(&self, ids: &[u32]) -> candle_core::Result<NativeTensor> {
        let width = self.selector.spec.selection().group_count() as usize;
        let mut mask = vec![0u8; width];
        for &id in ids {
            mask[id as usize] = 1;
        }
        NativeTensor::from_vec(mask, width, &self.context.device)
    }

    fn gathered_mask(
        &self,
        indices: &CandleTensor,
        ids: &[u32],
        rows: &[usize],
    ) -> candle_core::Result<NativeTensor> {
        let (tokens, _) = indices.value.dims2()?;
        let index = crate::tensor::widen_i32(&indices.value)?;
        let columns = self
            .columns(ids)?
            .to_dtype(DType::F32)?
            .index_select(&index.flatten_all()?, 0)?
            .reshape(indices.value.shape())?;
        columns
            .to_dtype(DType::U8)?
            .broadcast_mul(&self.row_mask(tokens, rows)?)
    }

    fn signs(&self, value: &CandleTensor) -> candle_core::Result<NativeTensor> {
        let value = value.value.to_dtype(DType::F32)?;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if value.device().is_metal() {
            return crate::metal::Launch {
                kernel: "router_sign",
                shape: value.shape(),
                dtype: DType::F32,
                grid: crate::metal::size(value.elem_count()),
                group: 32,
            }
            .unary(&value, []);
        }
        Ok(value)
    }
}

fn all(predicate: NativeTensor) -> candle_core::Result<bool> {
    Ok(predicate
        .to_dtype(DType::F32)?
        .min_all()?
        .to_scalar::<f32>()?
        == 1.)
}

impl RoutingMechanism for NativeRouting<'_> {
    type Value = CandleTensor;
    type Rows = Vec<usize>;
    type Error = Error;

    fn policy(&self) -> Result<(TopKGroupSelectionSpec, bool), Error> {
        Ok((
            self.selector.spec.selection(),
            self.selector.coefficient_scale.is_some(),
        ))
    }

    fn token_rows(&self, input: &CandleTensor) -> Result<u64, Error> {
        let width = self.selector.spec.input_dimensions() as usize;
        if input.value.dims().last() != Some(&width) || width == 0 {
            return Err(Error::backend("invalid routing input width"));
        }
        Ok((input.value.elem_count() / width) as u64)
    }

    fn rows(&self, range: RoutingRows, tokens: u64) -> Result<Self::Rows, Error> {
        let first = usize::try_from(range.first).map_err(Error::from)?;
        let end = usize::try_from(range.end).map_err(Error::from)?;
        let stride = usize::try_from(range.stride).map_err(Error::from)?;
        if tokens > i32::MAX as u64 {
            return Err(Error::backend("routing rows exceed native indexing"));
        }
        Ok((first..end).step_by(stride).collect())
    }

    fn project(&mut self, input: &CandleTensor) -> Result<CandleTensor, Error> {
        self.selector.project_logits(input, self.context)
    }

    fn transform(&self, raw: &CandleTensor) -> Result<CandleTensor, Error> {
        self.selector.score(raw, self.input_dtype, self.context)
    }

    fn ranking(&self, scores: &CandleTensor) -> Result<CandleTensor, Error> {
        self.selector.ranking(scores, self.context)
    }

    fn select(&self, ranking: &CandleTensor) -> Result<CandleTensor, Error> {
        self.selector.rank(ranking, self.context)
    }

    fn weights(
        &self,
        scores: &CandleTensor,
        ids: CandleTensor,
    ) -> Result<GroupSelection<CandleTensor>, Error> {
        self.selector
            .weights(scores, ids, self.input_dtype, self.context)
    }

    fn add_columns(
        &self,
        value: &CandleTensor,
        ids: &[u32],
        additions: &[f32],
        rows: &Self::Rows,
    ) -> Result<CandleTensor, Error> {
        let (tokens, width) = value.value.dims2().map_err(Error::other_source)?;
        let mut bias = vec![0f32; width];
        for (&id, &amount) in ids.iter().zip(additions) {
            bias[id as usize] = amount;
        }
        let bias = NativeTensor::from_vec(bias, width, &self.context.device)
            .and_then(|b| b.to_dtype(value.value.dtype()))
            .map_err(Error::other_source)?;
        #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
        let result = if self.selector.device_softmax(value, self.context) {
            device::binary(value, &bias, false)?
        } else {
            CandleTensor::wrap(value.value.broadcast_add(&bias))?
        };
        #[cfg(not(any(feature = "cuda", all(feature = "metal", target_os = "macos"))))]
        let result = CandleTensor::wrap(value.value.broadcast_add(&bias))?;
        CandleTensor::wrap(self.row_mask(tokens, rows).and_then(|m| {
            m.broadcast_as(value.value.shape())?
                .where_cond(&result.value, &value.value)
        }))
    }

    fn fill_columns(
        &self,
        value: &CandleTensor,
        ids: &[u32],
        fill: f32,
        rows: &Self::Rows,
    ) -> Result<CandleTensor, Error> {
        CandleTensor::wrap((|| {
            let (tokens, _) = value.value.dims2()?;
            let mask = self
                .row_mask(tokens, rows)?
                .broadcast_mul(&self.columns(ids)?)?;
            let fill = NativeTensor::new(fill, value.value.device())?
                .to_dtype(value.value.dtype())?
                .broadcast_as(value.value.shape())?;
            mask.where_cond(&fill, &value.value)
        })())
    }

    fn replace_rows(
        &self,
        indices: &CandleTensor,
        ids: &[u32],
        rows: &Self::Rows,
    ) -> Result<CandleTensor, Error> {
        CandleTensor::wrap((|| {
            let (tokens, width) = indices.value.dims2()?;
            let mut forced = vec![0i64; tokens * width];
            for (&row, values) in rows.iter().zip(ids.chunks_exact(width)) {
                for (target, &id) in forced[row * width..][..width].iter_mut().zip(values) {
                    *target = i64::from(id);
                }
            }
            let forced = NativeTensor::from_vec(forced, (tokens, width), &self.context.device)?;
            let chosen = self
                .row_mask(tokens, rows)?
                .broadcast_as(forced.shape())?
                .where_cond(&forced, &crate::tensor::widen_i32(&indices.value)?)?;
            crate::tensor::narrow_i64(&chosen)
        })())
    }

    fn fill_gathered(
        &self,
        value: &CandleTensor,
        indices: &CandleTensor,
        ids: &[u32],
        fill: f32,
        rows: &Self::Rows,
    ) -> Result<CandleTensor, Error> {
        CandleTensor::wrap(self.gathered_mask(indices, ids, rows).and_then(|m| {
            m.where_cond(
                &NativeTensor::new(fill, value.value.device())?
                    .to_dtype(value.value.dtype())?
                    .broadcast_as(value.value.shape())?,
                &value.value,
            )
        }))
    }

    fn excludes(
        &self,
        indices: &CandleTensor,
        ids: &[u32],
        rows: &Self::Rows,
    ) -> Result<bool, Error> {
        self.gathered_mask(indices, ids, rows)
            .and_then(|m| all(m.eq(0u8)?))
            .map_err(Error::other_source)
    }

    fn finite(&self, value: &CandleTensor) -> Result<bool, Error> {
        value
            .value
            .to_dtype(DType::F32)
            .and_then(|v| all(v.abs()?.le(f32::MAX)?))
            .map_err(Error::other_source)
    }

    fn nonnegative(&self, value: &CandleTensor) -> Result<bool, Error> {
        self.signs(value)
            .and_then(|v| all(v.ge(0f32)?))
            .map_err(Error::other_source)
    }

    fn positive_row_sums(&self, value: &CandleTensor) -> Result<bool, Error> {
        self.signs(value)
            .and_then(|v| all(v.max(1)?.gt(0f32)?))
            .map_err(Error::other_source)
    }
}
