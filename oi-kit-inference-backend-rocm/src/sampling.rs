//! Score read-back and completion hand-off for host sampling.
//!
//! host path: tokens are sampled on the host from one vocabulary row read
//! back per token. The row is selected and widened to F32 on the device,
//! so exactly one row crosses to the host, and the read is the only wait of
//! a generated token: it waits for the forward that produced the scores.
//! Plain greedy requests read one selection word per position instead,
//! computed on the device behind the forward. When the runtime hints that
//! the next forward will be selected plain greedily, the selection and the
//! copy of its word into pinned memory are enqueued with that forward's
//! output, before any settlement wait, so a greedy token waits once.

use std::convert::Infallible;

use oi_kit_inference_core::{
    backend::{ScorePosition, TextSamplingNative},
    sampling::host::GreedyOutcome,
    BackendFailure, CompletionCancellationMode, Submission,
};
use oi_kit_inference_nn::{Index, Tensor};
use saferocm::array::{
    StatusObservation, WordMailbox, GREEDY_DTYPES, GREEDY_EMPTY, GREEDY_MAX_ROW, GREEDY_NON_FINITE,
};

use crate::{into_failure, RocmContext, RocmSessionCompletion, RocmTensor, RocmToken};

impl TextSamplingNative<RocmContext> for RocmContext {
    type SamplingCompletion = RocmSessionCompletion;
    type ScoreRow = Vec<f32>;
    type Sample = u32;
    type SamplingScope = ();
    type Token = RocmToken;

    /// Enqueued device work cannot be cancelled; an abandoned submission
    /// keeps its resources until it completed.
    fn completion_cancellation_mode() -> Option<CompletionCancellationMode> {
        Some(CompletionCancellationMode::QuarantineUntilComplete)
    }

    fn begin_sampling(_: &RocmSessionCompletion) -> Result<(), BackendFailure> {
        Ok(())
    }

    /// Reads the final score row (waits for the scores).
    fn last_score_row(
        output: &Option<RocmTensor>,
        context: &RocmContext,
    ) -> Result<Option<Vec<f32>>, BackendFailure> {
        output
            .as_ref()
            .map(|scores| score_row(scores, -1, context))
            .transpose()
    }

    fn hint_plain_greedy(admitted: Option<usize>, context: &RocmContext) {
        let mut prefetch = context.greedy_prefetch();
        prefetch.hint = admitted;
        prefetch.pending = None;
    }

    /// Selects on the device and reads one word per position (waits for
    /// the scores).
    fn greedy_tokens(
        output: &Option<RocmTensor>,
        positions: &[ScorePosition],
        admitted: usize,
        context: &RocmContext,
    ) -> Result<Option<Vec<GreedyOutcome>>, BackendFailure> {
        match output {
            Some(scores) => greedy_rows(scores, positions, admitted, context),
            None => Ok(None),
        }
    }

    fn sampling_group_coordinates(group: &Infallible) -> (usize, usize) {
        match *group {}
    }

    fn exchange_sampled_token(
        _: oi_kit_inference_core::backend::SampledTokenContribution<u32>,
        _: usize,
        group: &Infallible,
        _: &oi_kit_inference_core::communication::CommunicationAuthority,
        _: &RocmContext,
    ) -> Result<u32, BackendFailure> {
        match *group {}
    }

    fn finish_sampling(
        _: (),
        completion: RocmSessionCompletion,
        token: Result<u32, BackendFailure>,
        _: &RocmContext,
    ) -> Result<Submission<RocmToken, RocmSessionCompletion>, BackendFailure> {
        Ok(Submission {
            output: RocmToken(token?),
            completion,
        })
    }

    /// Host-only progress comes from speculation and block refinement,
    /// which ROCm does not offer.
    fn complete_host_progress(
        _: oi_kit_inference_core::SubmissionLease,
    ) -> Result<RocmSessionCompletion, BackendFailure> {
        Err(BackendFailure::unsupported("host-only progress on ROCm"))
    }

    fn sampled_token_value(token: RocmToken) -> u32 {
        token.0
    }
}

impl oi_kit_inference_core::backend::local_text::HostCausalVerification for RocmContext {
    type Values = crate::RocmTextValues;
    type Queues = Self;
    type Assistant = crate::prediction::RocmAssistantOperators;
    type Embedded = crate::prediction::RocmPredictionOperators;
    type ContextBinding = Self::Values;

    fn execution_device(&self) -> Result<oi_kit_inference_core::DevicePlan, BackendFailure> {
        Ok(self.placement().device_plan())
    }

    fn verification_memory(
        context: &Self,
    ) -> Result<oi_kit_inference_core::capability::ParameterMemoryFacts, BackendFailure> {
        Ok(context.parameter_memory())
    }

    type InputTransfer = crate::RocmPromptTransfer;

    fn verification_input_transfer(source: &Self) -> crate::RocmPromptTransfer {
        crate::RocmPromptTransfer::new(source)
    }

    fn verification_tokens(tokens: &[u32], context: &Self) -> Result<RocmTensor, BackendFailure> {
        crate::upload_token_ids(tokens, context)
    }

    /// Waits for the scores and the state the verification updated.
    fn settle_verification(
        scores: &RocmTensor,
        state_roots: &[&RocmTensor],
        context: &Self,
    ) -> Result<(), BackendFailure> {
        let roots = std::iter::once(scores).chain(state_roots.iter().copied());
        let completion = context.submit(roots)?;
        oi_kit_inference_core::Completion::wait(&completion).map_err(crate::into_failure)
    }

    /// Reads one verification row (waits for the scores).
    fn verification_score(
        scores: &RocmTensor,
        position: usize,
        context: &Self,
    ) -> Result<Vec<f32>, BackendFailure> {
        let position = i32::try_from(position).map_err(BackendFailure::from_error)?;
        score_row(scores, position, context)
    }

    fn verification_storage(scores: &RocmTensor) -> Option<u64> {
        let payload = (scores.array().element_count() as u64)
            .checked_mul(scores.array().dtype().size() as u64)?;
        payload.checked_add(4096)
    }
}

/// Reads row `position` (`-1` for the last) of `[1, vocabulary]` or
/// `[1, positions, vocabulary]` scores as F32. The row is selected and cast
/// on the device; only its values are copied to the host.
pub(crate) fn score_row(
    scores: &RocmTensor,
    position: i32,
    context: &RocmContext,
) -> Result<Vec<f32>, BackendFailure> {
    context.greedy_prefetch().clear();
    let axes = match scores.shape() {
        [1, _] if matches!(position, 0 | -1) => &[Index::At(0), Index::Full][..],
        [1, _, _] => &[Index::At(0), Index::At(position), Index::Full][..],
        _ => {
            return Err(BackendFailure::invalid_input(
                "invalid vocabulary score row",
            ))
        }
    };
    scores
        .index(axes, context)
        .and_then(|row| row.to_f32_vec(context))
        .map_err(crate::into_failure)
}

/// Greedy selections enqueued ahead of the request that reads them.
#[derive(Default)]
pub(crate) struct GreedyPrefetch {
    /// The runtime's hint for the next forward: the admitted prefix its
    /// last score row will be selected over, taken by the first output
    /// that enqueues the selection.
    hint: Option<usize>,
    pending: Option<PendingGreedy>,
    words: WordMailbox,
}

/// The selection of the last row of `scores` over `admitted` scores, its
/// word on its way to pinned memory.
struct PendingGreedy {
    scores: saferocm::Array,
    admitted: usize,
    word: StatusObservation,
}

impl GreedyPrefetch {
    /// Drops the hint and any pending selection (a request read a score
    /// row instead).
    fn clear(&mut self) {
        self.hint = None;
        self.pending = None;
    }
}

fn same_view(a: &saferocm::Array, b: &saferocm::Array) -> bool {
    a.buffer().device_ptr() == b.buffer().device_ptr()
        && a.dtype() == b.dtype()
        && a.layout() == b.layout()
}

/// Enqueues the hinted greedy selection of `output`'s last row and the
/// copy of its word into pinned memory, without waiting, when the runtime
/// hinted that the forward producing `output` is selected plain greedily.
/// Best effort: when the output is not a score tensor the selection
/// takes, or anything fails, nothing is pending and the selection runs
/// when it is asked for.
pub(crate) fn prefetch_greedy(output: &RocmTensor, context: &RocmContext) {
    let mut prefetch = context.greedy_prefetch();
    let Some(admitted) = prefetch.hint.take() else {
        return;
    };
    prefetch.pending = None;
    let Ok(Some(words)) = enqueue_greedy(output, &[ScorePosition::Last], admitted, context) else {
        return;
    };
    if let Ok(word) = prefetch.words.observe(context.stream(), &words) {
        prefetch.pending = Some(PendingGreedy {
            scores: output.array().clone(),
            admitted,
            word,
        });
    }
}

/// Greedy selection over the first `admitted` scores of rows `positions`
/// of `[1, vocabulary]` or `[1, positions, vocabulary]` scores, one word
/// per position read after the selection, which is the token's only wait.
/// A selection [`prefetch_greedy`] enqueued for the same scores is read
/// instead of selecting again. `None` for packed or F64 scores, rows the
/// kernel or host sampling does not take and positions outside the scores;
/// those go through the score row.
pub(crate) fn greedy_rows(
    scores: &RocmTensor,
    positions: &[ScorePosition],
    admitted: usize,
    context: &RocmContext,
) -> Result<Option<Vec<GreedyOutcome>>, BackendFailure> {
    let prefetched = {
        let mut prefetch = context.greedy_prefetch();
        prefetch.hint = None;
        match prefetch.pending.take() {
            Some(pending)
                if positions == [ScorePosition::Last]
                    && pending.admitted == admitted
                    && same_view(&pending.scores, scores.array()) =>
            {
                Some(pending.word)
            }
            _ => None,
        }
    };
    let words = match prefetched {
        Some(word) => vec![read_word(&word, scores, context).map_err(into_failure)?],
        None => match enqueue_greedy(scores, positions, admitted, context)? {
            Some(words) => scores.read::<u32>(&words, context).map_err(into_failure)?,
            None => return Ok(None),
        },
    };
    Ok(Some(
        words
            .into_iter()
            .map(|word| match word {
                GREEDY_NON_FINITE => GreedyOutcome::NonFinite,
                GREEDY_EMPTY => GreedyOutcome::Empty,
                token => GreedyOutcome::Token(token),
            })
            .collect(),
    ))
}

/// Reads a prefetched word with the checks and errors of a host read of
/// `scores` (`RocmTensor::read`).
fn read_word(
    word: &StatusObservation,
    scores: &RocmTensor,
    context: &RocmContext,
) -> Result<u32, oi_kit_inference_nn::Error> {
    context.check_device(scores.array())?;
    context
        .check_healthy()
        .map_err(oi_kit_inference_nn::Error::from)?;
    let native = |error| context.error(error, "read ROCm tensor");
    let probe = context
        .validation()
        .read_probe(context.stream())
        .map_err(native)?;
    let value = word.flags().map_err(native)?;
    match probe.flags().map_err(native)? {
        0 => Ok(value),
        flags => Err(crate::completion::index_failure(flags)),
    }
}

/// Enqueues the selection of [`greedy_rows`] into a U32 array of one word
/// per position: one launch (one per position unless they are
/// consecutive).
fn enqueue_greedy(
    scores: &RocmTensor,
    positions: &[ScorePosition],
    admitted: usize,
    context: &RocmContext,
) -> Result<Option<saferocm::Array>, BackendFailure> {
    let array = scores.array();
    if scores.is_packed() || !GREEDY_DTYPES.contains(&array.dtype()) || positions.is_empty() {
        return Ok(None);
    }
    let failure = |error| into_failure(context.error(error, "greedy selection"));
    let rows = match *array.shape() {
        [1, _] => Ok(array.clone()),
        [1, _, _] => array.squeeze(0),
        _ => return Ok(None),
    }
    .map_err(failure)?;
    let (count, width) = (rows.shape()[0], rows.shape()[1]);
    let vocabulary = width.min(admitted);
    if vocabulary == 0 || width > GREEDY_MAX_ROW {
        return Ok(None);
    }
    let rows = rows.narrow(1, 0, vocabulary).map_err(failure)?;
    let Some(indices) = positions
        .iter()
        .map(|position| match *position {
            ScorePosition::Last => count.checked_sub(1),
            ScorePosition::At(index) => (index < count).then_some(index),
        })
        .collect::<Option<Vec<usize>>>()
    else {
        return Ok(None);
    };
    let stream = context.stream();
    if indices.windows(2).all(|pair| pair[1] == pair[0] + 1) {
        return rows
            .narrow(0, indices[0], indices.len())
            .and_then(|rows| rows.greedy_rows(stream))
            .map(Some)
            .map_err(failure);
    }
    let words = saferocm::Array::empty_on(stream, saferocm::DType::U32, &[indices.len()])
        .map_err(failure)?;
    for (slot, &index) in indices.iter().enumerate() {
        let word = rows
            .narrow(0, index, 1)
            .and_then(|row| row.greedy_rows(stream))
            .map_err(failure)?;
        let mut target = words.narrow(0, slot, 1).map_err(failure)?;
        word.copy_into(stream, &mut target).map_err(failure)?;
    }
    Ok(Some(words))
}
