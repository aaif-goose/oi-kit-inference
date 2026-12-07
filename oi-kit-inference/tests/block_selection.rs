//! Block selection on the Candle CPU backend: the shared entry point's
//! default (`compose_block_selection`) against a host reference.

use oi_kit_inference_backend_candle::{CandleContext, CandleNeuralBackend, CandleTensor};
use oi_kit_inference_nn::{BlockSelectionError, BlockSelectionInput, NeuralBackend, Tensor};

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
