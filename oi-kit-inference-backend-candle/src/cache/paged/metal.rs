//! Packed page products and ordered BF16 reduction lanes.

use super::{BackendFailure, CandleContext, CandleTensor, DType, Error, NativeTensor};
use candle_core::D;
use oi_kit_inference_nn::arithmetic::Bf16DotGeometry;

use crate::metal::{size, Launch};
use oi_kit_inference_nn::kv_encoding::PackedAttentionGrid;

fn grid(
    query: &NativeTensor,
    packed: &NativeTensor,
    features: usize,
) -> candle_core::Result<PackedAttentionGrid> {
    let (b, h, q, _) = query.dims4()?;
    let (batch, k, t, s) = packed.dims4()?;
    PackedAttentionGrid::new(
        &[b.try_into()?, h.try_into()?, q.try_into()?],
        &[
            batch.try_into()?,
            k.try_into()?,
            t.try_into()?,
            s.try_into()?,
        ],
        features.try_into()?,
    )
    .ok_or_else(|| candle_core::Error::Msg("invalid packed attention dimensions".into()))
}

fn products(
    dtype: &oi_kit_inference_checkpoint::StoredDtype,
) -> candle_core::Result<[&'static str; 2]> {
    use oi_kit_inference_checkpoint::StoredDtype;
    Ok(match dtype {
        StoredDtype::BF16 => ["kv_packed_scores_bf16", "kv_packed_product_bf16"],
        StoredDtype::F16 => ["kv_packed_scores_f16", "kv_packed_product_f16"],
        StoredDtype::F32 => ["kv_packed_scores_f32", "kv_packed_product_f32"],
        _ => candle_core::bail!("invalid KV precision"),
    })
}

pub(super) fn packed_product(
    p: &NativeTensor,
    v: &NativeTensor,
    table: &NativeTensor,
    binding: &oi_kit_inference_nn::kv_encoding::PackedKv<CandleTensor>,
) -> candle_core::Result<NativeTensor> {
    let features = binding.widths[1] as usize;
    let grid = grid(p, v, features)?;
    let parallel = binding.parallel_product_threads(&grid);
    let (b, h, q, width) = p.dims4()?;
    Launch {
        kernel: products(&binding.dtype)?[1],
        shape: &(b, h, q, features).into(),
        dtype: DType::F32,
        grid: size(parallel.unwrap_or(grid.product_threads) as usize),
        group: 256,
    }
    .ternary(
        p,
        v,
        table,
        [
            width as u32,
            grid.rows as u32,
            1,
            0,
            0,
            u32::from(parallel.is_some()),
        ],
    )
}

pub(super) fn packed_scores(
    q: &NativeTensor,
    k: &NativeTensor,
    table: &NativeTensor,
    features: usize,
    end: i64,
    dtype: &oi_kit_inference_checkpoint::StoredDtype,
) -> candle_core::Result<NativeTensor> {
    let grid = grid(q, k, features)?;
    let (b, h, queries, d) = q.dims4()?;
    let width = k.dim(2)?;
    let geometry = Bf16DotGeometry {
        rows: if crate::matmul::scalar_projections() {
            1
        } else {
            queries as u64
        },
        width: d as u64,
        columns: end as u64,
    };
    Launch {
        kernel: if q.dtype() == DType::BF16 {
            "kv_packed_bf16_scores"
        } else {
            products(dtype)?[0]
        },
        shape: &(b, h, queries, width).into(),
        dtype: q.dtype(),
        grid: size(grid.score_threads as usize),
        group: 32,
    }
    .ternary(
        q,
        k,
        table,
        [
            width as u32,
            grid.rows as u32,
            u32::from(q.dtype() == DType::BF16 && geometry.uses_sequential()),
        ],
    )
}

pub(super) struct OrderedMetalAttention {
    pub(super) packed: Option<(NativeTensor, usize)>,
    end: i64,
    pass: usize,
    frontier: i64,
    row_shape: Option<[usize; 4]>,
    maxima: Option<NativeTensor>,
    mass: Option<NativeTensor>,
    values: Option<NativeTensor>,
}

impl OrderedMetalAttention {
    pub(super) fn new(end: i64) -> Self {
        Self {
            end,
            packed: None,
            pass: 0,
            frontier: 0,
            row_shape: None,
            maxima: None,
            mass: None,
            values: None,
        }
    }

    pub(super) fn begin_pass(&mut self, pass: usize, end: i64) -> Result<(), BackendFailure> {
        if pass > 2 || pass != self.pass + 1 || self.frontier != end || end != self.end {
            return Err(BackendFailure::invalid_input(
                "paged attention sweep is incomplete",
            ));
        }
        self.pass = pass;
        self.frontier = 0;
        Ok(())
    }

    pub(super) fn accumulate(
        &mut self,
        start: i64,
        scores: &NativeTensor,
        values: &NativeTensor,
    ) -> Result<(), Error> {
        self.accumulate_native(start, scores, values)
            .map_err(Error::other_source)
    }

    fn accumulate_native(
        &mut self,
        start: i64,
        scores: &NativeTensor,
        values: &NativeTensor,
    ) -> candle_core::Result<()> {
        let (batch, heads, queries, width) = scores.dims4()?;
        let (value_batch, value_heads, value_tokens, features) = values.dims4()?;
        let packed = self.packed.as_ref().filter(|_| values.dtype() == DType::U8);
        let features = packed.map_or(features, |(_, v)| *v);
        let row_shape = [batch, heads, queries, features];
        if self.row_shape.is_some_and(|shape| shape != row_shape)
            || width == 0
            || queries == 0
            || features == 0
            || scores.dtype() != DType::F32
            || (batch, width) != (value_batch, value_tokens)
            || if packed.is_some() {
                values.dtype() != DType::U8 || value_heads == 0 || heads % value_heads != 0
            } else {
                values.dtype() != DType::F32 || heads != value_heads
            }
            || start != self.frontier
        {
            candle_core::bail!("paged attention sweep has noncontiguous or incompatible pages");
        }
        let frontier = start
            .checked_add(i64::try_from(width)?)
            .filter(|&next| next <= self.end)
            .ok_or_else(|| {
                candle_core::Error::Msg("attention sweep crosses its endpoint".into())
            })?;
        let width = u32::try_from(width)?;
        let start = u32::try_from(start)?;
        let end = u32::try_from(self.end)?;

        match self.pass {
            0 => {
                let maximum = scores.max_keepdim(D::Minus1)?;
                self.maxima = Some(if let Some(previous) = &self.maxima {
                    previous.maximum(&maximum)?
                } else {
                    maximum
                });
            }
            1 => {
                let maxima = self.maxima.as_ref().ok_or_else(|| {
                    candle_core::Error::Msg(
                        "paged attention mass requires the maximum sweep".into(),
                    )
                })?;
                let shape = (batch, heads, queries, 4);
                let previous = match &self.mass {
                    Some(previous) => previous.clone(),
                    None => NativeTensor::zeros(shape, DType::F32, scores.device())?,
                };
                self.mass = Some(crate::metal_bf16::page_pass(
                    "bf16_page_mass",
                    [scores, maxima, &previous],
                    shape.into(),
                    DType::F32,
                    [width, start],
                )?);
            }
            2 => {
                let (Some(maxima), Some(mass)) = (&self.maxima, &self.mass) else {
                    candle_core::bail!("paged attention values require the mass sweep");
                };
                let probabilities = crate::metal_bf16::page_pass(
                    "bf16_page_probabilities",
                    [scores, maxima, mass],
                    scores.shape().clone(),
                    DType::BF16,
                    [width, end],
                )?;
                let reduction = Bf16DotGeometry {
                    rows: queries as u64,
                    width: end.into(),
                    columns: features as u64,
                }
                .value_reduction();
                let lanes = reduction.lanes();
                let page = reduction.page(start.into(), width as usize);
                let shape = (batch, heads, queries, features, lanes);
                let previous = match &self.values {
                    Some(previous) => previous.clone(),
                    None => NativeTensor::zeros(shape, DType::F32, scores.device())?,
                };
                self.values = Some(if let Some((table, _)) = packed {
                    let grid = grid(scores, values, features)?;
                    Launch {
                        kernel: "kv_packed_bf16_values",
                        shape: &shape.into(),
                        dtype: DType::F32,
                        grid: size(grid.value_threads as usize),
                        group: 256,
                    }
                    .quaternary(
                        [&probabilities, values, table, &previous],
                        [
                            width,
                            grid.rows as u32,
                            lanes as u32,
                            page.first_lane as u32,
                            page.interleaved as u32,
                        ],
                    )?
                } else {
                    crate::metal_bf16::page_pass(
                        "bf16_page_values",
                        [&probabilities, values, &previous],
                        shape.into(),
                        DType::F32,
                        [
                            width,
                            page.first_lane as u32,
                            page.interleaved as u32,
                            u32::try_from(queries)?,
                            u32::try_from(features)?,
                            lanes as u32,
                        ],
                    )?
                });
            }
            _ => candle_core::bail!("unknown paged attention sweep"),
        }
        self.row_shape = Some(row_shape);
        self.frontier = frontier;
        Ok(())
    }

    pub(super) fn scratch_bytes(&self) -> u64 {
        [&self.maxima, &self.mass, &self.values]
            .into_iter()
            .flatten()
            .map(|tensor| (tensor.elem_count() as u64).saturating_mul(4))
            .fold(0, u64::saturating_add)
            // A pass keeps its previous buffer until the new result settles.
            .saturating_mul(2)
    }

    pub(super) fn finish(
        self,
        end: i64,
        _: &CandleContext,
    ) -> Result<CandleTensor, BackendFailure> {
        if self.pass != 2 || self.frontier != end {
            return Err(BackendFailure::invalid_input(
                "paged attention value sweep is incomplete",
            ));
        }
        let values = self
            .values
            .ok_or_else(|| BackendFailure::invalid_input("missing paged attention values"))?;
        CandleTensor::wrap((|| {
            let mut result = values.narrow(D::Minus1, 0, 1)?;
            for lane in 1..values.dim(D::Minus1)? {
                result = result.add(&values.narrow(D::Minus1, lane, 1)?)?;
            }
            result.squeeze(D::Minus1)?.to_dtype(DType::BF16)
        })())
        .map_err(BackendFailure::from_error)
    }
}

pub(super) fn transform(
    x: &NativeTensor,
    table: &NativeTensor,
    inverse: bool,
) -> candle_core::Result<NativeTensor> {
    let rows = x.elem_count() / x.dim(D::Minus1)?;
    let threads = u32::try_from(rows)?
        .checked_mul(32)
        .ok_or_else(|| candle_core::Error::Msg("KV transform grid overflow".into()))?;
    Launch {
        kernel: "kv_basis",
        shape: x.shape(),
        dtype: DType::F32,
        grid: size(threads as usize),
        group: 32,
    }
    .binary(x, table, [u32::from(inverse)])
}

pub(super) fn flash(
    plan: oi_kit_inference_nn::kv_encoding::FlashPages,
    q: &NativeTensor,
    params: [&NativeTensor; 2],
    normalizer: [&NativeTensor; 2],
    pages: &[[&NativeTensor; 2]],
) -> candle_core::Result<NativeTensor> {
    use oi_kit_inference_nn::kv_encoding::FlashPages;
    thread_local! {static TABLES: std::cell::RefCell<Vec<(FlashPages,NativeTensor)>>=const{std::cell::RefCell::new(Vec::new())};}
    let table = TABLES.with(|tables| -> candle_core::Result<_> {
        let mut tables = tables.borrow_mut();
        if let Some((_, a)) = tables
            .iter()
            .find(|(p, a)| *p == plan && a.device().same_device(q.device()))
        {
            return Ok(a.clone());
        }
        let data = plan
            .table()
            .into_iter()
            .map(|x| x as u32)
            .collect::<Vec<_>>();
        let a = NativeTensor::from_vec(data.clone(), data.len(), q.device())?;
        if tables.len() == 16 {
            tables.remove(0);
        }
        tables.push((plan, a.clone()));
        Ok(a)
    })?;
    let mut inputs = vec![
        params[0].clone(),
        params[1].clone(),
        table.clone(),
        normalizer[0].contiguous()?,
        normalizer[1].contiguous()?,
    ];
    for i in 0..2 {
        for j in 0..8 {
            inputs.push(pages[j % pages.len()][i].contiguous()?);
        }
    }
    let [b, h, s, d] = plan.shape.map(|x| x as usize);
    let partials = q
        .contiguous()?
        .apply_op1_no_bwd(&crate::metal::PageLaunch {
            launch: Launch {
                kernel: "kv_flash_pages",
                shape: &(b, h, s, d).into(),
                dtype: DType::F32,
                grid: size(plan.threads[0] as usize),
                group: 256,
            },
            pages: &inputs,
        })?;
    Launch {
        kernel: "kv_flash_merge",
        shape: &(b, h, 1, d).into(),
        dtype: DType::F32,
        grid: size(plan.threads[1] as usize),
        group: 256,
    }
    .binary(&partials, &table, [])
}
