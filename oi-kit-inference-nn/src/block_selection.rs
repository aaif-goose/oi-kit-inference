//! Causal top-k selection of pooled key blocks for the queries of one lane.
use std::{cmp::Ordering, collections::BinaryHeap};

use crate::{Error, Index, Tensor, TensorElementType};

/// Selection of complete key blocks for the queries of one lane of one
/// invocation, after the invocation's own blocks have been appended.
///
/// Query `i` may select among the first `visible[i]` blocks only: the
/// blocks completed at or before its own token. Each block is scored by
/// `sum over heads of max(query[h] . summary, 0) * scale` in F32, one
/// product of a query against at most `tile` consecutive summaries at a
/// time, starting at multiples of `tile`.
#[derive(Debug, Clone, Copy)]
pub struct BlockSelectionInput<'a, T> {
    /// Index queries `[heads, queries, dimensions]`.
    pub queries: &'a T,
    /// Block summaries in block order, `tile` rows per tensor (fewer in the
    /// last), each `[rows, dimensions]`.
    pub summaries: &'a [T],
    /// The blocks' original positions, I32 `[rows, ratio]` per tile of
    /// `summaries`. Positions ascend strictly within a row and across rows:
    /// each row's first position exceeds the previous row's last. Rows
    /// that violate this are malformed positions (see
    /// [`BlockSelectionError::Geometry`]) when a query selects them.
    pub positions: &'a [T],
    /// For each query, how many leading blocks it may select from.
    pub visible: &'a [usize],
    /// For each query, the ascending positions of its incomplete block.
    pub tails: &'a [&'a [i32]],
    /// For each query, its own original position.
    pub query_positions: &'a [i32],
    /// Most blocks selected for one query.
    pub budget: usize,
    /// Positions per block.
    pub ratio: usize,
    /// Summaries scored by one product.
    pub tile: usize,
    /// Score multiplier applied after the head sum.
    pub scale: f32,
}

/// Why a block selection failed, carried as the source of an [`Error`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BlockSelectionError {
    /// A visible block's score is not a finite real value.
    #[error("block selection score is not finite")]
    Score,
    /// Inconsistent geometry or malformed block positions.
    #[error("invalid block selection geometry or block positions")]
    Geometry,
}

impl BlockSelectionError {
    /// The selection failure carried by `error`, if it is one.
    pub fn of(error: &Error) -> Option<Self> {
        std::error::Error::source(error)?
            .downcast_ref::<Self>()
            .copied()
    }
}

impl From<BlockSelectionError> for Error {
    fn from(error: BlockSelectionError) -> Self {
        Error::invalid_input_source(error)
    }
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    score: f32,
    block: usize,
}
impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score && self.block == other.block
    }
}
impl Eq for Candidate {}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap's maximum is the worst retained score; equal scores
        // prefer the earlier block.
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.block.cmp(&other.block))
    }
}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Selects, for every query in order, the `budget` best visible blocks by
/// the IEEE total order of their scores, descending, equal scores by
/// ascending block, and returns their positions in block order followed by
/// the query's tail and padded with `-1`: I32
/// `[queries, budget * ratio + ratio - 1]`. Each query is scored, ranked
/// and checked before the next is scored; its scores are read to the host
/// and the positions of its selected blocks are read one block at a time.
/// A row of selected positions that is not strictly increasing, holds a
/// negative position or exceeds the query's position fails with
/// [`BlockSelectionError::Geometry`].
pub fn compose_block_selection<T: Tensor>(
    input: BlockSelectionInput<'_, T>,
    context: &T::Context,
) -> Result<T, Error> {
    let geometry = || Error::from(BlockSelectionError::Geometry);
    let [heads, queries, dimensions] = *input.queries.shape() else {
        return Err(geometry());
    };
    let ratio = input.ratio;
    let blocks = input
        .summaries
        .iter()
        .map(|tile| tile.dim(0) as usize)
        .sum::<usize>();
    let queries = usize::try_from(queries).map_err(|_| geometry())?;
    if input.budget == 0
        || input.tile == 0
        || ratio == 0
        || input.summaries.len() != input.positions.len()
        || input.visible.len() != queries
        || input.tails.len() != queries
        || input.query_positions.len() != queries
        || input.visible.iter().any(|visible| *visible > blocks)
        || input
            .summaries
            .iter()
            .zip(input.positions)
            .enumerate()
            .any(|(index, (keys, rows))| {
                let expected = blocks.saturating_sub(index * input.tile).min(input.tile) as i32;
                expected == 0
                    || keys.shape() != [expected, dimensions]
                    || rows.shape() != [expected, ratio as i32]
                    || rows.element_type() != Some(TensorElementType::I32)
            })
    {
        return Err(geometry());
    }
    let slots = input
        .budget
        .checked_mul(ratio)
        .and_then(|n| n.checked_add(ratio - 1))
        .ok_or_else(geometry)?;
    let mut rows = Vec::with_capacity(queries);
    for query in 0..queries {
        let tail = input.tails[query];
        if tail.len() >= ratio
            || tail.iter().any(|p| *p < 0)
            || !tail.windows(2).all(|p| p[0] < p[1])
        {
            return Err(geometry());
        }
        let visible = input.visible[query];
        let vector = input
            .queries
            .index(
                &[
                    Index::Full,
                    Index::Range(query as i32, query as i32 + 1),
                    Index::Full,
                ],
                context,
            )?
            .reshape(&[heads, dimensions], context)?
            .cast_float(TensorElementType::F32, context)?;
        let mut best = BinaryHeap::<Candidate>::with_capacity(input.budget.min(visible));
        for start in (0..visible).step_by(input.tile) {
            let end = (start + input.tile).min(visible);
            let tile = input.summaries[start / input.tile]
                .index(
                    &[Index::Range(0, (end - start) as i32), Index::Full],
                    context,
                )?
                .compact(context)?
                .cast_float(TensorElementType::F32, context)?;
            let scores = T::matmul(&vector, &tile.transpose(context)?, context)?
                .maximum_scalar(0., context)?;
            let scores = T::sum_axis(&scores, 0, false, context)?
                .multiply_scalar(input.scale, context)?
                .to_f32_vec(context)?;
            if scores.len() != end - start {
                return Err(geometry());
            }
            for (offset, score) in scores.into_iter().enumerate() {
                if !score.is_finite() {
                    return Err(BlockSelectionError::Score.into());
                }
                let candidate = Candidate {
                    score,
                    block: start + offset,
                };
                if best.len() < input.budget {
                    best.push(candidate)
                } else if candidate < *best.peek().expect("positive budget") {
                    best.pop();
                    best.push(candidate);
                }
            }
        }
        let mut chosen: Vec<usize> = best.into_iter().map(|block| block.block).collect();
        chosen.sort_unstable();
        let mut selected = Vec::with_capacity(slots);
        for block in chosen {
            let (tile, row) = (block / input.tile, block % input.tile);
            let values = input.positions[tile]
                .index(
                    &[Index::Range(row as i32, row as i32 + 1), Index::Full],
                    context,
                )?
                .compact(context)?
                .to_i32_vec(context)?;
            if values.len() != ratio {
                return Err(geometry());
            }
            selected.extend(values);
        }
        selected.extend_from_slice(tail);
        if selected.iter().any(|p| *p < 0)
            || !selected.windows(2).all(|p| p[0] < p[1])
            || selected
                .last()
                .is_some_and(|p| *p > input.query_positions[query])
        {
            return Err(geometry());
        }
        selected.resize(slots, -1);
        rows.push(T::from_i32_slice(&selected, &[1, slots as i32], context)?);
    }
    if rows.is_empty() {
        return Err(geometry());
    }
    T::concatenate(&rows, 0, context)
}
