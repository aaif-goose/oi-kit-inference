//! Block selection for all queries of one lane of a multi-token invocation.
use super::*;
use oi_kit_inference_nn::PadMode;

/// Largest product of the absolute sums of the queries' and of a tile's
/// summary values for which every score of that tile is finite. Each
/// partial sum of a head product, of the rectified head sum and its scaled
/// value is at most that product in magnitude, far below the F32 overflow
/// threshold of about 2^128 also after rounding.
const SCORE_BOUND: f64 = (1u128 << 100) as f64;

/// The queries of one lane of an invocation. Query `i` selects among the
/// first `visible[i]` complete blocks of the lane's streams, adds the
/// incomplete tail `tails[i]` and has the original position `positions[i]`.
pub(super) struct LaneQueries<'a, T> {
    /// Index queries `[heads, queries, dimensions]`.
    pub queries: &'a T,
    /// Complete blocks each query sees.
    pub visible: &'a [usize],
    /// Each query's incomplete tail.
    pub tails: &'a [Vec<i32>],
    /// Each query's original position.
    pub positions: &'a [i32],
}

/// Selected positions `[queries, token_budget + ratio - 1]` for every query
/// of one lane: for each query the values [`select_positions`] returns over
/// the streams as they were at that query, and its failures, including
/// [`QsaError::Score`] for a non-finite score of any visible block.
///
/// One history tile is read at a time and scored for every query that sees
/// into it. With the optional [`Tensor::topk_rows_within`] and
/// [`Tensor::checked_ascending_rows`], announced by
/// [`Tensor::supports_batched_row_selection`], each query carries at most
/// its block budget of candidates from tile to tile, and the assembled
/// result is validated on the device; there, block position rows out of
/// position order fail as malformed even where [`select_positions`] would
/// sort them. A query that does not see more than its budget keeps every
/// visible block and needs no scores. Before a tile is ranked one host read
/// bounds the magnitude of its scores; a tile whose scores could be
/// non-finite, or a mechanism that returns `None`, selects the lane through
/// [`select_positions_within`] instead, which checks every visible score.
/// Without the announcement the lane goes there directly.
pub(super) fn select_lane<B, K, P>(
    spec: QsaSelectionSpec,
    lane: LaneQueries<'_, B::Tensor>,
    keys: &mut K,
    positions: &mut P,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<B::Tensor, QsaError>
where
    B: NeuralBackend,
    K: AppendOnlyStream<B::Tensor> + ?Sized,
    P: AppendOnlyStream<B::Tensor> + ?Sized,
{
    let count = lane.visible.len();
    let queries = i32::try_from(count).map_err(|_| QsaError::Geometry)?;
    if count == 0
        || lane.tails.len() != count
        || lane.positions.len() != count
        || lane.queries.shape() != [spec.heads, queries, spec.dimensions]
    {
        return Err(QsaError::Geometry);
    }
    let mechanisms = C::ABS.union(C::BROADCAST_TO).union(C::SCATTER_LAST_AXIS);
    if B::Tensor::supports_batched_row_selection(context)
        && B::OPERATOR_CAPABILITIES.contains(mechanisms)
    {
        if let Some(selected) = select_on_device(spec, &lane, keys, positions, context)? {
            return Ok(selected);
        }
    }
    let vectors = (0..queries)
        .map(|query| {
            lane.queries
                .index(
                    &[Index::Full, Index::Range(query, query + 1), Index::Full],
                    context,
                )?
                .reshape(&[spec.heads, spec.dimensions], context)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let tails: Vec<&[i32]> = lane.tails.iter().map(Vec::as_slice).collect();
    let rows = select_positions_within(
        spec,
        &vectors,
        lane.visible,
        &tails,
        keys,
        positions,
        context,
    )?;
    if rows
        .iter()
        .zip(lane.positions)
        .any(|(row, position)| row.iter().any(|value| value > position))
    {
        return Err(QsaError::Geometry);
    }
    let slots = spec.token_budget + spec.ratio - 1;
    Ok(B::Tensor::from_i32_slice(
        &rows.concat(),
        &[queries, slots],
        context,
    )?)
}

/// The tile-outer selection on the optional mechanisms; `None` when a
/// mechanism declines or a tile's scores are not bounded, also when the
/// magnitude of the queries or of a tile cannot be computed.
fn select_on_device<T, K, P>(
    spec: QsaSelectionSpec,
    lane: &LaneQueries<'_, T>,
    keys: &mut K,
    positions: &mut P,
    context: &T::Context,
) -> Result<Option<T>, QsaError>
where
    T: Tensor,
    K: AppendOnlyStream<T> + ?Sized,
    P: AppendOnlyStream<T> + ?Sized,
{
    let queries = lane.visible.len() as i32;
    let budget = (spec.token_budget / spec.ratio) as usize;
    let tile = spec.tile_blocks as usize;
    let ratio = spec.ratio;
    let blocks = lane.visible.iter().copied().max().unwrap_or(0);
    if blocks > keys.len() || keys.len() != positions.len() {
        return Err(QsaError::Geometry);
    }
    let vectors = lane.queries.cast_float(TensorElementType::F32, context)?;
    let mut query_mass = None;
    let mut carry: Option<(T, T)> = None;
    for start in (0..blocks).step_by(tile) {
        let end = (start + tile).min(blocks);
        let n = (end - start) as i32;
        let summaries = keys
            .read(start..end, context)?
            .cast_float(TensorElementType::F32, context)?;
        let rows = positions.read(start..end, context)?;
        if summaries.shape() != [n, spec.dimensions]
            || rows.shape() != [n, ratio]
            || rows.element_type() != Some(TensorElementType::I32)
        {
            return Err(QsaError::Geometry);
        }
        // The bound is read before the tile is ranked: a ranking mechanism
        // reports a non-finite score as an untyped failure that cannot be
        // withdrawn once submitted.
        let masses = match query_mass {
            Some(_) => mass(&summaries, context)?,
            None => match (mass(&vectors, context)?, mass(&summaries, context)?) {
                (Some(queries_mass), Some(tile_mass)) => {
                    Some(T::concatenate(&[queries_mass, tile_mass], 0, context)?)
                }
                _ => None,
            },
        };
        let Some(masses) = masses else {
            return Ok(None);
        };
        let masses = masses.to_f32_vec(context)?;
        let (queries_mass, tile_mass) = match (query_mass, masses.as_slice()) {
            (Some(queries_mass), [tile_mass]) => (queries_mass, *tile_mass),
            (None, [queries_mass, tile_mass]) => (*queries_mass, *tile_mass),
            _ => return Err(QsaError::Geometry),
        };
        query_mass = Some(queries_mass);
        if !(queries_mass.is_finite()
            && tile_mass.is_finite()
            && f64::from(queries_mass) * f64::from(tile_mass) <= SCORE_BOUND)
        {
            return Ok(None);
        }
        let scores = tile_scores(spec, &vectors, &summaries, lane.visible, start, context)?;
        let kept = budget.min(start);
        let lengths: Vec<i32> = lane
            .visible
            .iter()
            .map(|seen| ((*seen).min(kept) + seen.saturating_sub(start).min(end - start)) as i32)
            .collect();
        // Carried candidates precede the tile's columns and hold earlier
        // blocks in block order, so ties to the lower column are ties to the
        // lower block.
        let (scores, rows) = match carry.take() {
            None => (scores, rows),
            Some((carried_scores, carried_rows)) => {
                let kept = kept as i32;
                let carried_scores =
                    carried_scores.index(&[Index::Full, Index::Range(0, kept)], context)?;
                let carried_rows = carried_rows
                    .reshape(&[queries, budget as i32, ratio], context)?
                    .index(&[Index::Full, Index::Range(0, kept), Index::Full], context)?;
                let rows = rows
                    .expand_dims(0, context)?
                    .broadcast_to(&[queries, n, ratio], context)?;
                (
                    T::concatenate(&[carried_scores, scores], 1, context)?,
                    T::concatenate(&[carried_rows, rows], 1, context)?,
                )
            }
        };
        let Some(merged) = scores.topk_rows_within(&rows, &lengths, budget as i32, context)? else {
            return Ok(None);
        };
        // The merged candidates retain neither the previous carry nor this
        // tile's work, also on a backend that defers evaluation, so the carry
        // stays within one tile's workspace however many tiles precede it.
        carry = Some(merged);
    }
    let width = budget as i32 * ratio;
    let mut selected = match carry {
        Some((_, rows)) => rows,
        None => T::full_i32(-1, &[queries, width], context)?,
    };
    if ratio > 1 {
        selected = T::concatenate(
            &[selected, T::full_i32(-1, &[queries, ratio - 1], context)?],
            1,
            context,
        )?;
    }
    let mut bounds = Vec::with_capacity(lane.visible.len());
    let mut slots = Vec::with_capacity(lane.visible.len() * (ratio as usize - 1));
    let mut values = Vec::with_capacity(slots.capacity());
    for (seen, tail) in lane.visible.iter().zip(lane.tails) {
        if tail.len() >= ratio as usize {
            return Err(QsaError::Geometry);
        }
        let first = ((*seen).min(budget) as i32) * ratio;
        bounds.push(first + tail.len() as i32);
        for slot in 0..ratio - 1 {
            slots.push(first + slot);
            values.push(tail.get(slot as usize).copied().unwrap_or(-1));
        }
    }
    if lane.tails.iter().any(|tail| !tail.is_empty()) {
        let shape = [queries, ratio - 1];
        selected = selected.scatter_last_axis(
            &T::from_i32_slice(&slots, &shape, context)?,
            &T::from_i32_slice(&values, &shape, context)?,
            context,
        )?;
    }
    if let Some(checked) = selected.checked_ascending_rows(&bounds, lane.positions, context)? {
        return Ok(Some(checked));
    }
    let width = (spec.token_budget + ratio - 1) as usize;
    let values = selected.to_i32_vec(context)?;
    if values.len() != width * lane.visible.len()
        || values
            .chunks_exact(width)
            .zip(bounds.iter().zip(lane.positions))
            .any(|(row, (bound, upper))| {
                let (used, unused) = row.split_at(*bound as usize);
                used.iter().any(|value| *value < 0 || value > upper)
                    || !used.windows(2).all(|pair| pair[0] < pair[1])
                    || unused.iter().any(|value| *value != -1)
            })
    {
        return Err(QsaError::Geometry);
    }
    Ok(Some(selected))
}

/// Sum of the absolute values of all elements, `[1]`; `None` when the
/// element count, the extent of the flattened tensor, exceeds `i32`.
fn mass<T: Tensor>(value: &T, context: &T::Context) -> Result<Option<T>, Error> {
    let Some(elements) = value
        .shape()
        .iter()
        .try_fold(1i32, |count, extent| count.checked_mul(*extent))
    else {
        return Ok(None);
    };
    T::sum_axis(
        &value.abs(context)?.reshape(&[elements], context)?,
        0,
        true,
        context,
    )
    .map(Some)
}

/// Scores `[queries, n]` of one tile of `n` summaries starting at block
/// `start`. A query that sees more blocks than its budget gets
/// [`block_scores`] against the tile prefix it sees, zero beyond it; the
/// scores of other queries are not needed and are zero.
fn tile_scores<T: Tensor>(
    spec: QsaSelectionSpec,
    queries: &T,
    summaries: &T,
    visible: &[usize],
    start: usize,
    context: &T::Context,
) -> Result<T, Error> {
    let budget = (spec.token_budget / spec.ratio) as usize;
    let n = summaries.dim(0);
    let ranks = |seen: usize| seen > budget && seen > start;
    if !visible.iter().any(|seen| ranks(*seen)) {
        return T::full_f32(0., &[visible.len() as i32, n], context);
    }
    let zeros = T::full_f32(0., &[n], context)?;
    let mut rows = Vec::with_capacity(visible.len());
    for (query, seen) in visible.iter().enumerate() {
        if !ranks(*seen) {
            rows.push(zeros.clone());
            continue;
        }
        let seen = ((seen - start) as i32).min(n);
        let query = query as i32;
        let vector = queries
            .index(
                &[Index::Full, Index::Range(query, query + 1), Index::Full],
                context,
            )?
            .reshape(&[spec.heads, spec.dimensions], context)?;
        let prefix = if seen == n {
            summaries.clone()
        } else {
            summaries.index(&[Index::Range(0, seen), Index::Full], context)?
        };
        let mut row = block_scores(spec, &vector, &prefix, context)?;
        if seen < n {
            row = T::pad(&row, &[(0, n - seen)], PadMode::Constant, context)?;
        }
        rows.push(row);
    }
    T::stack(&rows, 0, context)
}
