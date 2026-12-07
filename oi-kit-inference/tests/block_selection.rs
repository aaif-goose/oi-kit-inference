//! Block selection on the Candle CPU backend: the shared entry point's
//! default (`compose_block_selection`) against a host reference, and the
//! Qwen4 QSA selector selecting whole prompt chunks against selecting one
//! token at a time.

use std::collections::BTreeMap;

use oi_kit_inference_architectures::qwen4_exp::qsa::{
    CachedQsaSelector, QsaError, QsaExecutionLimits, QsaIndexerSpec, QsaSelectionInput,
    QsaSelectionSpec, QsaStreamStateSpec,
};
use oi_kit_inference_backend_candle::{
    CandleCacheStorage, CandleContext, CandleNeuralBackend, CandleTensor,
};
use oi_kit_inference_checkpoint::LinearFormat;
use oi_kit_inference_core::{
    cache::append_stream::{AppendStreamBinding, AppendStreamLimits},
    LayerSchedule,
};
use oi_kit_inference_nn::{
    AttentionCache, BlockSelectionError, BlockSelectionInput, LinearFormatSpec, LinearSpec,
    NeuralBackend, NormalizationConstructionSpec, NormalizationReduction, NormalizationScale,
    ParameterMetadata, ParameterSpec, ParameterVisitorMut, Parameterized, RotaryAlgorithm,
    RotaryArithmetic, RotaryPosition, RotarySpec, Tensor, TensorElementType,
};
use oi_kit_inference_runtime::{
    cache::{live::CacheResidencyManager, PagedCacheOptions},
    state::HybridState,
    StateLayout,
};

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5eed)
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn pick<T: Copy>(&mut self, values: &[T]) -> T {
        values[self.below(values.len())]
    }
    fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Inputs of one lane, with small integer features so that every score is
/// exact in any summation order and many scores tie.
struct Lane {
    heads: usize,
    dims: usize,
    ratio: usize,
    budget: usize,
    tile: usize,
    scale: f32,
    queries: Vec<f32>,
    summaries: Vec<f32>,
    rows: Vec<Vec<i32>>,
    visible: Vec<usize>,
    tails: Vec<Vec<i32>>,
    query_positions: Vec<i32>,
}

impl Lane {
    fn draw(rng: &mut Rng) -> Self {
        let heads = rng.pick(&[1, 2, 3, 4]);
        let dims = rng.pick(&[1, 4, 8]);
        let ratio = rng.pick(&[1, 2, 4]);
        let budget = rng.pick(&[1, 2, 3, 8]);
        let blocks = rng.below(30);
        let tile = rng.pick(&[1, 2, 3, 5, 64]);
        let mut next = 0;
        let rows: Vec<Vec<i32>> = (0..blocks)
            .map(|_| {
                (0..ratio)
                    .map(|_| {
                        next += 1 + rng.below(3) as i32;
                        next
                    })
                    .collect()
            })
            .collect();
        let queries = 1 + rng.below(8);
        let (mut visible, mut tails, mut query_positions) = (vec![], vec![], vec![]);
        for _ in 0..queries {
            let seen = match rng.below(4) {
                0 => blocks,
                1 => blocks.min(budget),
                2 => blocks.min(budget + 1),
                _ => rng.below(blocks + 1),
            };
            let mut p = if seen > 0 {
                rows[seen - 1][ratio - 1]
            } else {
                0
            };
            let tail: Vec<i32> = (0..rng.below(ratio))
                .map(|_| {
                    p += 1 + rng.below(2) as i32;
                    p
                })
                .collect();
            visible.push(seen);
            tails.push(tail);
            query_positions.push(p.max(next + 1));
        }
        let feature = |rng: &mut Rng| rng.below(5) as f32 - 2.0;
        Self {
            heads,
            dims,
            ratio,
            budget,
            tile,
            scale: rng.pick(&[1.0, 0.5, 0.25]),
            queries: (0..heads * queries * dims).map(|_| feature(rng)).collect(),
            summaries: (0..blocks * dims).map(|_| feature(rng)).collect(),
            rows,
            visible,
            tails,
            query_positions,
        }
    }

    /// The selection the entry point specifies, computed on the host.
    fn expected(&self) -> Result<Vec<i32>, BlockSelectionError> {
        let queries = self.visible.len();
        let slots = self.budget * self.ratio + self.ratio - 1;
        let mut out = Vec::with_capacity(queries * slots);
        for query in 0..queries {
            let mut scores = Vec::with_capacity(self.visible[query]);
            for block in 0..self.visible[query] {
                let mut sum = 0f32;
                for head in 0..self.heads {
                    let q = &self.queries[(head * queries + query) * self.dims..][..self.dims];
                    let k = &self.summaries[block * self.dims..][..self.dims];
                    let dot: f32 = q.iter().zip(k).map(|(a, b)| a * b).sum();
                    sum += dot.max(0.0);
                }
                let score = sum * self.scale;
                if !score.is_finite() {
                    return Err(BlockSelectionError::Score);
                }
                scores.push(score);
            }
            let mut order: Vec<usize> = (0..scores.len()).collect();
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            order.truncate(self.budget);
            order.sort_unstable();
            let mut row: Vec<i32> = order.iter().flat_map(|b| self.rows[*b].clone()).collect();
            row.extend(&self.tails[query]);
            if !row.windows(2).all(|p| p[0] < p[1])
                || row.last().is_some_and(|p| *p > self.query_positions[query])
            {
                return Err(BlockSelectionError::Geometry);
            }
            row.resize(slots, -1);
            out.extend(row);
        }
        Ok(out)
    }

    fn select(&self, ctx: &CandleContext) -> Result<Vec<i32>, BlockSelectionError> {
        let queries = self.visible.len();
        let blocks = self.rows.len();
        let query_tensor = CandleTensor::from_f32_slice(
            &self.queries,
            &[self.heads as i32, queries as i32, self.dims as i32],
            ctx,
        )
        .unwrap();
        let mut summaries = Vec::new();
        let mut positions = Vec::new();
        for start in (0..blocks).step_by(self.tile) {
            let n = (blocks - start).min(self.tile);
            summaries.push(
                CandleTensor::from_f32_slice(
                    &self.summaries[start * self.dims..(start + n) * self.dims],
                    &[n as i32, self.dims as i32],
                    ctx,
                )
                .unwrap(),
            );
            let flat: Vec<i32> = self.rows[start..start + n].concat();
            positions.push(
                CandleTensor::from_i32_slice(&flat, &[n as i32, self.ratio as i32], ctx).unwrap(),
            );
        }
        let tails: Vec<&[i32]> = self.tails.iter().map(Vec::as_slice).collect();
        let selected = CandleNeuralBackend::block_selection(
            BlockSelectionInput {
                queries: &query_tensor,
                summaries: &summaries,
                positions: &positions,
                visible: &self.visible,
                tails: &tails,
                query_positions: &self.query_positions,
                budget: self.budget,
                ratio: self.ratio,
                tile: self.tile,
                scale: self.scale,
            },
            ctx,
        )
        .map_err(|error| BlockSelectionError::of(&error).expect("a block selection failure"))?;
        let slots = (self.budget * self.ratio + self.ratio - 1) as i32;
        assert_eq!(selected.shape(), [queries as i32, slots]);
        Ok(selected.to_i32_vec(ctx).unwrap())
    }
}

#[test]
fn default_block_selection_matches_the_host_reference() {
    let ctx = CandleContext::cpu();
    let mut past_budget = 0;
    for seed in 0..300 {
        let lane = Lane::draw(&mut Rng::new(seed));
        past_budget += lane.visible.iter().filter(|v| **v > lane.budget).count();
        assert_eq!(lane.select(&ctx), lane.expected(), "case {seed}");
    }
    assert!(past_budget > 300, "{past_budget} queries ranked");
}

#[test]
fn default_block_selection_fails_on_a_visible_infinite_score() {
    let ctx = CandleContext::cpu();
    let mut failed = 0;
    for seed in 0..100 {
        let mut lane = Lane::draw(&mut Rng::new(seed));
        let Some(block) = lane.rows.len().checked_sub(1) else {
            continue;
        };
        // Head 0 of every query scores this block +inf; the other heads add
        // +-inf, NaN or zero, so the head sum is not finite.
        let (queries, dims) = (lane.visible.len(), lane.dims);
        lane.summaries[block * dims..(block + 1) * dims].fill(f32::INFINITY);
        lane.queries[..queries * dims].fill(1.0);
        let expected = if lane.visible.iter().any(|v| *v > block) {
            failed += 1;
            Err(BlockSelectionError::Score)
        } else {
            lane.expected()
        };
        assert_eq!(lane.select(&ctx), expected, "case {seed}");
    }
    assert!(failed > 50, "{failed} cases saw the NaN block");
}

#[test]
fn default_block_selection_rejects_blocks_out_of_position_order() {
    let ctx = CandleContext::cpu();
    let mut rejected = 0;
    for seed in 0..200 {
        let mut lane = Lane::draw(&mut Rng::new(seed));
        if lane.rows.len() < 2 {
            continue;
        }
        lane.rows.reverse();
        let expected = lane.expected();
        if expected.is_err() {
            rejected += 1;
        }
        assert_eq!(lane.select(&ctx), expected, "case {seed}");
    }
    assert!(
        rejected > 50,
        "{rejected} cases selected reversed blocks together"
    );
}

const KV_HEADS: i32 = 1;
const KV_WIDTH: i32 = 4;

/// One Qwen4 QSA indexer, its state geometry and a prompt cut into chunks.
struct Prompt {
    batch: i32,
    heads: i32,
    dims: i32,
    hidden: i32,
    ratio: i32,
    budget_blocks: i32,
    tile: i32,
    page: usize,
    paged: bool,
    chunks: Vec<i32>,
    padding: bool,
    zero_heads: Vec<i32>,
    /// Index norms so large that scores overflow.
    overflow: bool,
}

impl Prompt {
    fn draw(rng: &mut Rng) -> Self {
        let heads = rng.pick(&[1, 2, 3]);
        let ratio = rng.pick(&[1, 2, 4]);
        let tokens = 1 + rng.below(56) as i32;
        let longest = rng.pick(&[1, 2, 3, 7, 16, 64]);
        let mut chunks = Vec::new();
        let mut left = tokens;
        while left > 0 {
            let size = (1 + rng.below(longest) as i32).min(left);
            chunks.push(size);
            left -= size;
        }
        let paged = rng.chance(0.25);
        Self {
            batch: if rng.chance(0.25) { 2 } else { 1 },
            heads,
            dims: rng.pick(&[4, 8]),
            hidden: 8,
            ratio,
            budget_blocks: rng.pick(&[1, 2, 3, 5]),
            tile: match rng.below(3) {
                0 => 1 + rng.below(3) as i32,
                1 => 5,
                _ => tokens / ratio + 1,
            },
            page: if paged {
                rng.pick(&[2, 4])
            } else {
                rng.pick(&[1, 3, 256])
            },
            paged,
            chunks,
            padding: rng.chance(0.25),
            zero_heads: if rng.chance(0.25) {
                (0..heads).filter(|_| rng.chance(0.7)).collect()
            } else {
                Vec::new()
            },
            overflow: rng.chance(0.15),
        }
    }

    fn tokens(&self) -> i32 {
        self.chunks.iter().sum()
    }

    fn selection(&self) -> QsaSelectionSpec {
        QsaSelectionSpec {
            heads: self.heads,
            dimensions: self.dims,
            ratio: self.ratio,
            token_budget: self.budget_blocks * self.ratio,
            tile_blocks: self.tile,
            workspace_bytes: u64::MAX,
        }
    }

    fn state_spec(&self) -> QsaStreamStateSpec {
        QsaStreamStateSpec::new(
            self.selection(),
            self.dims,
            TensorElementType::F32,
            TensorElementType::F32,
        )
        .unwrap()
    }

    fn indexer(&self) -> QsaIndexerSpec {
        let parameter = |name: &str| ParameterSpec::trainable(format!("ix.{name}.weight")).unwrap();
        let norm = |name: &str| NormalizationConstructionSpec {
            reduction: NormalizationReduction::Native,
            dimensions: self.dims,
            groups: None,
            epsilon: 1e-6,
            scale: NormalizationScale::LearnedOffset {
                weight: parameter(name),
                offset: 1.0,
            },
        };
        QsaIndexerSpec {
            selection: self.selection(),
            query_key: LinearSpec {
                input: self.hidden,
                output: (self.heads + 1) * self.dims,
                weight: parameter("qk"),
                bias: None,
                format: LinearFormatSpec::unscaled(LinearFormat::Dense).unwrap(),
            },
            query_norm: norm("q_norm"),
            key_norm: norm("k_norm"),
            rotary: RotarySpec {
                arithmetic: RotaryArithmetic::Float32Products,
                dimensions: self.dims,
                base: 10_000.0,
                traditional: false,
                algorithm: RotaryAlgorithm::Default,
            },
        }
    }

    fn selector(
        &self,
        rng: &mut Rng,
        ctx: &CandleContext,
    ) -> CachedQsaSelector<CandleNeuralBackend> {
        let limits = QsaExecutionLimits {
            batch: self.batch,
            tokens: self.tokens(),
            workspace_bytes: u64::MAX,
        };
        let mut selector =
            CachedQsaSelector::new(self.indexer(), self.state_spec(), limits, ctx).unwrap();
        let (h, d, w) = (self.heads, self.dims, self.hidden);
        let mut qk: Vec<f32> = (0..(h + 1) * d * w)
            .map(|_| ((rng.unit() * 2.0 - 1.0) / f64::from(w).sqrt()) as f32)
            .collect();
        for head in &self.zero_heads {
            qk[(head * d * w) as usize..((head + 1) * d * w) as usize].fill(0.0);
        }
        let scale = if self.overflow { 1e19 } else { 1.0 };
        let norm = |rng: &mut Rng| -> Vec<f32> {
            (0..d)
                .map(|_| (rng.unit() as f32 * 0.5 + 0.75) * scale - 1.0)
                .collect()
        };
        let mut values = BTreeMap::new();
        values.insert(
            "ix.qk.weight".to_string(),
            CandleTensor::from_f32_slice(&qk, &[(h + 1) * d, w], ctx).unwrap(),
        );
        for name in ["ix.q_norm.weight", "ix.k_norm.weight"] {
            values.insert(
                name.to_string(),
                CandleTensor::from_f32_slice(&norm(rng), &[d], ctx).unwrap(),
            );
        }
        let mut loader = Loader { values, loaded: 0 };
        selector.visit_parameters_mut(&mut loader);
        assert_eq!(loader.loaded, 3);
        selector
    }

    fn state(&self) -> HybridState<CandleCacheStorage> {
        let spec = self.state_spec();
        let policy = spec.cache_policy(KV_HEADS, KV_WIDTH).unwrap();
        let layout = StateLayout::new(LayerSchedule::new(1, vec![policy]).unwrap()).unwrap();
        let entries = (self.tokens() / self.ratio + 1) as usize;
        let bindings: Vec<AppendStreamBinding> = spec
            .streams()
            .into_iter()
            .map(|spec| AppendStreamBinding {
                layer: 0,
                lanes: self.batch as u32,
                spec,
                limits: AppendStreamLimits {
                    entries: entries.next_multiple_of(self.page),
                    page_entries: self.page,
                    read_entries: self.tile as usize,
                },
                payload_bytes: 1 << 24,
                scratch_bytes: 1 << 24,
                catalog_bytes: 1 << 24,
            })
            .collect();
        if self.paged {
            let options = PagedCacheOptions::new(self.page as _, 1 << 30, 1 << 30, 2)
                .unwrap()
                .with_full_attention(true);
            let manager = CacheResidencyManager::new(options).unwrap();
            HybridState::paged(layout, manager, None, &bindings).unwrap()
        } else {
            HybridState::device(layout, &bindings).unwrap()
        }
    }

    /// Selected positions of every chunk, or how the first failing chunk
    /// failed.
    fn run(
        &self,
        seed: u64,
        selector: &mut CachedQsaSelector<CandleNeuralBackend>,
        chunked: bool,
        ctx: &CandleContext,
    ) -> Vec<Result<Vec<i32>, String>> {
        let mut state = self.state();
        let mut outcomes = Vec::new();
        let mut offset = 0;
        for &size in &self.chunks {
            let mut rng = Rng::new(seed ^ ((offset as u64) << 32));
            let hidden: Vec<f32> = (0..self.batch * size * self.hidden)
                .map(|_| (rng.unit() * 2.0 - 1.0) as f32)
                .collect();
            let visible: Option<Vec<bool>> = self
                .padding
                .then(|| (0..self.batch * size).map(|_| !rng.chance(0.2)).collect());
            let hidden =
                CandleTensor::from_f32_slice(&hidden, &[self.batch, size, self.hidden], ctx)
                    .unwrap();
            let layer = state.layer(0).unwrap();
            let input = QsaSelectionInput {
                hidden: &hidden,
                offset,
                visible: visible.as_deref(),
                rotary: RotaryPosition::Offset(offset),
            };
            let result = if chunked {
                selector.select(input, layer, ctx)
            } else {
                selector.select_per_token(input, layer, ctx)
            };
            let outcome = match result {
                Ok(selected) => selected.to_i32_vec(ctx).map_err(|e| format!("read: {e}")),
                Err(QsaError::Score) => Err("score".into()),
                Err(QsaError::Geometry) => Err("geometry".into()),
                Err(other) => Err(format!("other: {other}")),
            };
            let failed = outcome.is_err();
            outcomes.push(outcome);
            if failed {
                break;
            }
            let kv = CandleTensor::from_f32_slice(
                &vec![0.5; (self.batch * KV_HEADS * size * KV_WIDTH) as usize],
                &[self.batch, KV_HEADS, size, KV_WIDTH],
                ctx,
            )
            .unwrap();
            AttentionCache::update_for_attention(layer, kv.clone(), kv, ctx).unwrap();
            offset += size;
        }
        outcomes
    }
}

struct Loader<T> {
    values: BTreeMap<String, T>,
    loaded: usize,
}

impl<'a, T: Clone + 'a> ParameterVisitorMut<'a, T> for Loader<T> {
    fn visit_mut(&mut self, metadata: ParameterMetadata, value: &'a mut T) {
        if let Some(tensor) = self.values.get(metadata.id.as_str()) {
            *value = tensor.clone();
            self.loaded += 1;
        }
    }
}

#[test]
fn qwen4_chunk_selection_matches_per_token_selection() {
    let ctx = CandleContext::cpu();
    let (mut multi, mut failed) = (0, 0);
    for seed in 0..120 {
        let mut rng = Rng::new(seed);
        let prompt = Prompt::draw(&mut rng);
        let mut selector = prompt.selector(&mut rng, &ctx);
        let per_token = prompt.run(seed, &mut selector, false, &ctx);
        let chunked = prompt.run(seed, &mut selector, true, &ctx);
        assert_eq!(chunked, per_token, "case {seed}");
        multi += prompt.chunks.iter().filter(|size| **size > 1).count();
        failed += usize::from(chunked.iter().any(Result::is_err));
    }
    assert!(multi > 200, "{multi} multi-token chunks");
    assert!(
        failed > 5,
        "{failed} prompts failed on an overflowing score"
    );
}
