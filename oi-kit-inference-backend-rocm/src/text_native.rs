//! Native inputs, submission and retirement for prepared text sessions.
//!
//! Every invocation runs inside a [`crate::RocmTextScope`] on the session's
//! context: it owns the invocation's index faults, and its lease and
//! resource root are released after the invocation's work completed.
//! Nothing here waits on the token path: a decode token is uploaded
//! without waiting. A requested greedy reduction and its word transfer are
//! enqueued before the scope submits its validation and records completion.
//!
//! Host waits, each where the contract returns host values or establishes
//! completion: `read_token_ids`, `decoder_token_ids`, `settle_input`,
//! `synchronize_queues`, `read_observation_tensors`,
//! `complete_text_output`, `complete_prompt_tensors` and snapshot copies.

use std::{any::Any, convert::Infallible, rc::Rc};

use oi_kit_inference_core::{
    backend::{
        local_text::NoTextTransport, CausalTextGeneration, NativeTextValues, SharedTextNative,
        TextReadout, TextSessionNative,
    },
    communication::{CommunicationAuthority, CommunicationSessionIdentity},
    input::{InputTensorIdentity, PlainTextTokens, PreparedInputError, PreparedInputInspector},
    observation::{ObserverTensorMapping, TensorObservation, TensorObservationData},
    session_authority::SessionRetirement,
    BackendFailure, BackendFailureKind, CapabilityError, CollectiveGroupId, Submission,
    SubmissionLease,
};
use oi_kit_inference_nn::Tensor;

use crate::{
    settlement::settle_roots, upload_token_ids, RocmCacheStorage, RocmContext, RocmInputInspector,
    RocmNeuralBackend, RocmSessionCompletion, RocmTensor, RocmTextScope, RocmTextValues, RocmToken,
};

/// Metadata and host reads of prepared tensors without an execution
/// context: reads run on the process-wide inspection context of the
/// tensor's device, which `saferocm` orders after the tensor's writes.
#[derive(Clone, Copy, Debug, Default)]
pub struct RocmValueInspector;

impl RocmValueInspector {
    fn on_device(tensor: &RocmTensor) -> Result<RocmInputInspector, CapabilityError> {
        let ordinal = tensor.array().device().ordinal() as usize;
        crate::cache::inspection_context(ordinal)
            .map(|context| RocmInputInspector::new(&context))
            .map_err(|error| CapabilityError::Observation(error.to_string()))
    }

    /// Reads token ids (waits: host values are returned).
    fn token_ids(tensor: &RocmTensor) -> Result<Vec<u32>, BackendFailure> {
        Self.i32_values(tensor)
            .map_err(BackendFailure::from_error)?
            .into_iter()
            .map(|id| {
                u32::try_from(id)
                    .map_err(|_| BackendFailure::invalid_input("token ids must be non-negative"))
            })
            .collect()
    }
}

impl PreparedInputInspector<RocmTensor> for RocmValueInspector {
    fn identity(&self, tensor: &RocmTensor) -> Result<InputTensorIdentity, PreparedInputError> {
        crate::input_transfer::identity(tensor)
    }

    fn i32_values(&self, tensor: &RocmTensor) -> Result<Vec<i32>, CapabilityError> {
        Self::on_device(tensor)?.i32_values(tensor)
    }

    fn bool_values(&self, tensor: &RocmTensor) -> Result<Vec<bool>, CapabilityError> {
        Self::on_device(tensor)?.bool_values(tensor)
    }
}

/// Identity mapping between native and observer tensor handles.
pub struct RocmObserver<I>(std::marker::PhantomData<fn() -> I>);

trait ObservationError: std::error::Error + Send + Sync + 'static {
    fn from_observation(error: BackendFailure) -> Self;
}

impl ObservationError for BackendFailure {
    fn from_observation(error: BackendFailure) -> Self {
        error
    }
}

impl ObservationError for oi_kit_inference_nn::Error {
    fn from_observation(error: BackendFailure) -> Self {
        Self::from(error)
    }
}

#[allow(private_bounds)]
impl<I: ObservationError> ObserverTensorMapping for RocmObserver<I> {
    type InvocationTensor = RocmTensor;
    type ObserverTensor = RocmTensor;
    type InvocationError = I;
    type ObserverError = BackendFailure;

    fn borrow_tensor(value: &RocmTensor) -> &RocmTensor {
        value
    }
    fn borrow_invocation_tensor(value: &RocmTensor) -> &RocmTensor {
        value
    }
    fn generated_tensor(value: RocmTensor) -> RocmTensor {
        value
    }
    fn replacement_tensor(value: RocmTensor) -> RocmTensor {
        value
    }
    fn invocation_error(error: BackendFailure) -> I {
        I::from_observation(error)
    }
    fn observer_error(error: I) -> BackendFailure {
        BackendFailure::from_error(error)
    }
}

fn token_span(
    tokens: &RocmTensor,
    start: usize,
    end: usize,
    context: &RocmContext,
) -> Result<RocmTensor, BackendFailure> {
    let start = i32::try_from(start).map_err(BackendFailure::from_error)?;
    let end = i32::try_from(end).map_err(BackendFailure::from_error)?;
    if end < start {
        return Err(BackendFailure::invalid_input("invalid token span"));
    }
    tokens
        .index(
            &[
                oi_kit_inference_nn::Index::Full,
                oi_kit_inference_nn::Index::Range(start, end),
            ],
            context,
        )
        .map_err(crate::into_failure)
}

impl PlainTextTokens<RocmTensor> for RocmContext {
    /// Uploads the ids without waiting.
    fn materialize_tokens(&self, ids: &[u32]) -> Result<RocmTensor, BackendFailure> {
        upload_token_ids(ids, self)
    }

    fn token_identity(tokens: &RocmTensor) -> Result<InputTensorIdentity, PreparedInputError> {
        RocmValueInspector.identity(tokens)
    }

    fn token_count(tokens: &RocmTensor) -> Option<usize> {
        let [1, count] = *tokens.shape() else {
            return None;
        };
        usize::try_from(count).ok()
    }

    fn split_tokens(
        &self,
        tokens: &RocmTensor,
        at: std::num::NonZeroUsize,
    ) -> Result<(RocmTensor, RocmTensor), BackendFailure> {
        let count = Self::token_count(tokens)
            .ok_or_else(|| BackendFailure::invalid_input("invalid token shape"))?;
        Ok((
            token_span(tokens, 0, at.get(), self)?,
            token_span(tokens, at.get(), count, self)?,
        ))
    }
}

impl NativeTextValues for RocmTextValues {
    type InputTensor = RocmTensor;
    type Decode = RocmTensor;
    type Scores = RocmTensor;
    type Tensor = RocmTensor;
    type InvocationTensor = RocmTensor;
    type ObserverMapping = RocmObserver<BackendFailure>;
    type Context = RocmContext;
    type Error = BackendFailure;
    type StateError = BackendFailure;
    type Group = Infallible;
    type InputInspector = RocmValueInspector;
    type TensorInputInspector = RocmValueInspector;
    type TensorObserver = RocmObserver<oi_kit_inference_nn::Error>;
    type Neural = RocmNeuralBackend;
    type Cache = RocmCacheStorage;
    type Communication = NoTextTransport;
    type Materializer = crate::prediction::RocmPredictionMaterializer;
    type Embedded = crate::prediction::RocmPredictionOperators;

    fn input_inspector() -> RocmValueInspector {
        RocmValueInspector
    }

    fn tensor_input_inspector() -> RocmValueInspector {
        RocmValueInspector
    }

    /// Reads the ids (waits: host values are returned).
    fn read_token_ids(
        tokens: &RocmTensor,
        context: &RocmContext,
    ) -> Result<Vec<u32>, BackendFailure> {
        RocmInputInspector::new(context)
            .i32_values(tokens)
            .map_err(BackendFailure::from_error)?
            .into_iter()
            .map(|id| {
                u32::try_from(id)
                    .map_err(|_| BackendFailure::invalid_input("token ids must be non-negative"))
            })
            .collect()
    }

    fn input_tensor(value: &RocmTensor) -> RocmTensor {
        value.clone()
    }

    fn decode_tensor(value: &RocmTensor) -> RocmTensor {
        value.clone()
    }

    fn scores(value: RocmTensor) -> RocmTensor {
        value
    }

    fn prompt_tokens(value: &RocmTensor) -> RocmTensor {
        value.clone()
    }

    fn decode_prompt_tokens(value: &RocmTensor) -> RocmTensor {
        value.clone()
    }

    fn concatenate_token_parts(
        parts: &[&RocmTensor],
        context: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        let parts: Vec<RocmTensor> = parts.iter().map(|&part| part.clone()).collect();
        RocmTensor::concatenate(&parts, 1, context).map_err(crate::into_failure)
    }

    fn sampling_group(transport: &NoTextTransport, _: CollectiveGroupId) -> Option<&Infallible> {
        match *transport {}
    }

    fn authority(transport: &NoTextTransport) -> &CommunicationAuthority {
        match *transport {}
    }

    fn state_error(error: BackendFailure) -> BackendFailure {
        error
    }

    fn tensor_bytes(value: &RocmTensor) -> u64 {
        (value.array().element_count() as u64).saturating_mul(value.array().dtype().size() as u64)
    }

    /// Reads the ids (waits: host values are returned).
    fn decoder_token_ids(value: &RocmTensor) -> Result<Vec<u32>, BackendFailure> {
        RocmValueInspector::token_ids(value)
    }

    /// Waits for the work producing `value` (the contract settles it).
    fn settle_input(value: &RocmTensor) -> Result<(), BackendFailure> {
        settle_roots([value])
    }

    fn input_failure(error: BackendFailure) -> BackendFailure {
        error
    }
}

impl TextSessionNative<RocmContext> for RocmContext {
    type Generation = CausalTextGeneration;
    type Target = RocmContext;
    type Communication = NoTextTransport;
    type TextValues = RocmTextValues;
    type Retained = RocmContext;
    type ParameterValue = RocmTensor;
    type Retired<R: 'static> = Box<R>;
    type Output = TextReadout<RocmTensor, saferocm::array::StatusObservation>;
    type Completion = RocmSessionCompletion;
    type Scope<'a> = RocmTextScope;
    type SampledDecode = u32;
    type ControlTransport = NoTextTransport;

    /// Releases retired owners whose work completed and reports a fenced
    /// context. Never waits.
    fn check_native_health(&self) -> Result<(), BackendFailure> {
        self.refresh_native_session()
    }

    fn validate_target(backend: &Self, target: &Self) -> Result<(), BackendFailure> {
        backend.check_native_health()?;
        target.check_native_health()?;
        if backend.placement() != target.placement() {
            return Err(BackendFailure::invalid_input(
                "bound target belongs to a different ROCm device",
            ));
        }
        Ok(())
    }

    fn attach_native(
        target: Self,
        _: Option<NoTextTransport>,
    ) -> Result<(Self, Self), BackendFailure> {
        target.check_native_health()?;
        Ok((target.clone(), target))
    }

    fn retain_resources<R: 'static>(resources: R) -> Box<R> {
        Box::new(resources)
    }

    fn begin(&self, lease: SubmissionLease, _: bool) -> Result<RocmTextScope, BackendFailure> {
        RocmTextScope::begin(self, lease)
    }

    /// Uploads the id without waiting.
    fn decode_token_id(token: u32, backend: &Self) -> Result<RocmTensor, BackendFailure> {
        upload_token_ids(&[token], backend)
    }

    fn decode_sample(token: u32, backend: &Self) -> Result<RocmTensor, BackendFailure> {
        Self::decode_token_id(token, backend)
    }

    fn busy() -> BackendFailure {
        BackendFailure::new(
            BackendFailureKind::Busy,
            std::io::Error::other("text resources are retained"),
        )
    }

    fn context(backend: &Self) -> &Self {
        backend
    }

    type LocalCollector<'a> = crate::RocmCapture<'a>;

    fn local_capture<'a>(
        context: &'a Self,
        domain: Option<oi_kit_inference_core::capture::CaptureTokenDomain<'a>>,
    ) -> Option<crate::RocmCapture<'a>> {
        Some(crate::RocmCapture::new(context, domain))
    }

    fn local_intervention(
        &self,
    ) -> Option<(
        oi_kit_inference_core::intervention::InterventionMechanisms,
        std::sync::Arc<dyn oi_kit_inference_core::intervention::InterventionEstimator>,
    )> {
        Some((
            crate::intervention_mechanisms(),
            std::sync::Arc::new(crate::RocmInterventionCosts),
        ))
    }

    fn estimate_local_capture(
        source: &[u64],
        selection: &oi_kit_inference_core::capture::CaptureSelection,
        slice: &oi_kit_inference_core::capture::ResolvedCaptureSlice,
    ) -> Result<
        oi_kit_inference_core::capture::CaptureUsage,
        oi_kit_inference_core::capture::CaptureError,
    > {
        crate::capture::estimate_local_capture(source, selection, slice)
    }

    fn publish_scores(scores: RocmTensor, publish: bool) -> Self::Output {
        if publish {
            TextReadout::Scores(scores)
        } else {
            TextReadout::Absent
        }
    }

    fn prepare_greedy(
        scores: &RocmTensor,
        admitted: usize,
        context: &Self,
    ) -> Result<Option<Self::Output>, BackendFailure> {
        crate::sampling::enqueue_greedy(scores, admitted, context)
            .map(|pending| pending.map(TextReadout::Greedy))
    }

    fn read_greedy_projection(
        word: &RocmTensor,
        context: &Self,
    ) -> Result<Self::Output, BackendFailure> {
        let _profile = crate::performance::Profile::in_phase(
            oi_kit_inference_core::performance::Phase::Sampling,
        );
        context
            .words()
            .observe(context.stream(), word.array())
            .map(TextReadout::Greedy)
            .map_err(|error| context.failure(error, "enqueue ROCm projected greedy word"))
    }

    fn validate_native_target(
        &self,
        retained: &Self,
        backend: &Self,
    ) -> Result<(), BackendFailure> {
        self.check_native_health()?;
        Self::validate_target(backend, retained)
    }

    fn check_transport_active(_: &Self) -> Result<(), BackendFailure> {
        Ok(())
    }

    /// Waits for everything enqueued on the session's context.
    fn synchronize_queues(backend: &Self) -> Result<(), BackendFailure> {
        let completion = backend.submit(std::iter::empty())?;
        oi_kit_inference_core::Completion::wait(&completion).map_err(crate::into_failure)
    }

    fn control_transport(_: &Self) -> Option<&NoTextTransport> {
        None
    }

    fn control_transport_identity(transport: &NoTextTransport) -> CommunicationSessionIdentity {
        match *transport {}
    }

    fn parameter_control_supported(transport: &NoTextTransport) -> bool {
        match *transport {}
    }

    fn preparation_admission(
        transport: &NoTextTransport,
        _: usize,
    ) -> Result<
        Option<oi_kit_inference_core::run_preparation::TextPreparationAdmission>,
        BackendFailure,
    > {
        match *transport {}
    }

    fn output_scores(output: &Self::Output) -> Option<&RocmTensor> {
        output.scores()
    }

    /// Reads each tensor (waits: host values are returned), then keeps the
    /// root, the tensors and the lease until the context's work completed.
    fn read_observation_tensors(
        &self,
        lease: SubmissionLease,
        root: Rc<dyn Any>,
        backend: &Self,
        tensors: Vec<RocmTensor>,
    ) -> Result<Vec<TensorObservation>, BackendFailure> {
        let result = tensors
            .iter()
            .map(|tensor| {
                backend
                    .check_device(tensor.array())
                    .map_err(crate::into_failure)?;
                let values = tensor.to_f32_vec(backend).map_err(crate::into_failure)?;
                TensorObservation::new(
                    tensor.array().shape().to_vec(),
                    TensorObservationData::F32(values),
                )
                .map_err(BackendFailure::from_error)
            })
            .collect();
        let tail = backend.stream().completion();
        backend.retain_lease(&tail, lease);
        crate::retirement::after(tail, (root, tensors));
        result
    }
}

impl SharedTextNative for RocmContext {
    type Native = Self;

    fn shared_queue(&self) -> &Self {
        self
    }

    fn shared_token_id(&self, token: &RocmToken) -> Result<u32, BackendFailure> {
        Ok(token.0)
    }

    fn finish_shared_progress(
        submission: Submission<RocmTensor, RocmSessionCompletion>,
    ) -> Result<RocmSessionCompletion, BackendFailure> {
        Ok(submission.completion)
    }
}

impl oi_kit_inference_core::execution_control::TextSnapshotNative for RocmContext {
    fn prompt_tensor_identity(tensor: &RocmTensor) -> Option<InputTensorIdentity> {
        RocmValueInspector.identity(tensor).ok()
    }

    fn prompt_tensor_bytes(tensor: &RocmTensor) -> Option<u64> {
        <RocmCacheStorage as oi_kit_inference_core::cache::mechanisms::CacheTensorStorage>::snapshot_tensor_costs()?
            .bytes(RocmTextValues::tensor_bytes(tensor), tensor.shape().len())
    }

    fn token_bytes(_: &RocmToken) -> Option<u64> {
        Some(std::mem::size_of::<RocmToken>() as u64)
    }

    fn copy_token(_: &Self, token: &RocmToken) -> Result<RocmToken, BackendFailure> {
        Ok(token.clone())
    }

    /// Prompt tensors are immutable, so a whole contiguous tensor is shared
    /// and any other view is copied on the device.
    fn copy_prompt_tensor(
        backend: &Self,
        value: &RocmTensor,
    ) -> Result<RocmTensor, BackendFailure> {
        value.compact(backend).map_err(crate::into_failure)
    }

    /// Waits for the work producing the tensors (the contract settles them).
    fn complete_prompt_tensors<'a>(
        roots: impl Iterator<Item = &'a RocmTensor>,
    ) -> Result<(), BackendFailure> {
        settle_roots(roots)
    }
}

impl oi_kit_inference_core::checkpoint_mechanisms::NativeTextWeights for RocmTextValues {
    type Parameters = RocmNeuralBackend;

    fn text_output_row(
        output: RocmTensor,
        index: i32,
        context: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        output
            .index(
                &[
                    oi_kit_inference_nn::Index::Full,
                    oi_kit_inference_nn::Index::At(index),
                ],
                context,
            )
            .map_err(crate::into_failure)
    }

    /// Waits for the output and the state (the contract settles them).
    fn complete_text_output(
        output: &RocmTensor,
        state_roots: &[&RocmTensor],
        queue: &RocmContext,
    ) -> Result<(), BackendFailure> {
        let roots = std::iter::once(output).chain(state_roots.iter().copied());
        let completion = queue.submit(roots)?;
        oi_kit_inference_core::Completion::wait(&completion).map_err(crate::into_failure)
    }

    fn text_parameter_memory(
        queue: &RocmContext,
    ) -> Result<Option<oi_kit_inference_core::capability::ParameterMemoryFacts>, BackendFailure>
    {
        Ok(Some(queue.parameter_memory()))
    }
}

impl oi_kit_inference_core::checkpoint_mechanisms::TextComponentResources for RocmContext {
    type Values = RocmTextValues;
    type Components = Self;

    fn component_execution(&self) -> &Self {
        self
    }

    fn component_weights(&self) -> &Self {
        self
    }

    fn text_components(&self) -> Self {
        self.clone()
    }
}

impl oi_kit_inference_core::checkpoint_mechanisms::TextPublicationResources for RocmContext {
    type Values = RocmTextValues;
    type BankStorage = crate::RocmWeightResidency;

    fn publication_context(&self) -> &Self {
        self
    }
}

impl oi_kit_inference_core::execution_control::SnapshotValue for RocmTensor {
    fn estimate_snapshot_value(
        &self,
    ) -> Result<oi_kit_inference_core::execution_control::SnapshotEstimate, BackendFailure> {
        use oi_kit_inference_core::{
            cache::mechanisms::CompressedCacheStorage, execution_control::SnapshotCostOverflow,
        };
        let array = self.array();
        let payload = (array.element_count() * array.dtype().size()) as u64;
        RocmCacheStorage::snapshot_tensor_estimate(payload, self.shape().len())
            .ok_or_else(|| BackendFailure::from_error(SnapshotCostOverflow))
    }

    /// An independent copy, settled before returning (the contract leaves
    /// no pending copy). A failed copy keeps the source and the retention
    /// until the device work completed.
    fn copy_snapshot_value(
        &self,
        retention: &oi_kit_inference_core::execution_control::SnapshotRetention,
    ) -> Result<Self, BackendFailure> {
        use oi_kit_inference_core::cache::mechanisms::CacheTensorStorage;
        let copy = RocmCacheStorage::fork_tensor(self)?;
        if let Err(error) = settle_roots([&copy]) {
            crate::retirement::after(
                copy.array().buffer().last_use(),
                (self.clone(), copy, retention.clone()),
            );
            return Err(error);
        }
        Ok(copy)
    }
}
