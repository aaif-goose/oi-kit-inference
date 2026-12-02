//! Parameter binding and tensor operations for prediction modules and
//! conditioned assistants.
//!
//! These mechanisms serve speculative execution, which ROCm does not report
//! as a capability yet (see `RocmPreparation::speculative_capabilities`).
//! Their submissions settle on the host: `submit_verification` and
//! `submit_completion` wait for their roots, and module binding waits for
//! its weights' consumers, as the contracts' eager completion type
//! requires.

use oi_kit_inference_checkpoint::store::SharedCheckpointSource;
use oi_kit_inference_core::{
    backend::local_text::NoTextTransport,
    cache::mechanisms::{CacheTensorStorage, LiveCacheBackend},
    checkpoint_mechanisms::{prediction::NativePredictionMaterialization, NativePredictionRead},
    eager_completion::EagerCompletion,
    execution_control::SnapshotEstimate,
    input::TensorCopyTraffic,
    speculative::{embedded::EmbeddedPredictionOperators, AttentionCopyLayout},
    BackendFailure,
};
use oi_kit_inference_nn::Tensor;

use crate::{
    settlement::{settle_roots, RocmSettlement},
    upload_token_ids, RocmCacheStorage, RocmContext, RocmNeuralBackend, RocmTensor, RocmTextValues,
    RocmWeightResidency, RocmWeightTransfer,
};

/// The weights of one prediction module and the values derived from them,
/// retained until the module's work completed.
pub struct RocmModuleScope(RocmSettlement<(RocmWeightTransfer, Vec<RocmTensor>)>);

/// Native parameter transfer and state storage for an admitted prediction
/// unit.
#[derive(Debug)]
pub struct RocmPredictionMaterializer;

/// The retained checkpoint source and exact execution context of one
/// binding.
pub struct RocmPredictionSource<'a> {
    source: SharedCheckpointSource,
    context: &'a RocmContext,
}

impl NativePredictionRead for RocmTextValues {
    type Reader<'a> = RocmPredictionSource<'a>;

    fn prediction_reader(
        source: SharedCheckpointSource,
        context: &RocmContext,
    ) -> RocmPredictionSource<'_> {
        RocmPredictionSource { source, context }
    }
}

impl NativePredictionMaterialization<RocmNeuralBackend> for RocmPredictionMaterializer {
    type Error = BackendFailure;
    type Parameters = RocmNeuralBackend;
    type PoolingStorage = RocmCacheStorage;
    type SequentialStorage = RocmCacheStorage;
    type ModelCacheStorage = RocmCacheStorage;
    type Context<'a> = RocmPredictionSource<'a>;
    type ModuleParameters = RocmNeuralBackend;
    type ResidencyMechanisms = RocmWeightResidency;
    type ModuleScope = RocmModuleScope;
    type ModuleContext = RocmContext;

    fn bind_source<'a>(
        source: SharedCheckpointSource,
        context: &'a RocmContext,
        _: &'a RocmContext,
    ) -> RocmPredictionSource<'a> {
        RocmTextValues::prediction_reader(source, context)
    }

    fn retain_module_context(context: &RocmContext) -> RocmContext {
        context.clone()
    }

    fn begin_module(
        transfer: RocmWeightTransfer,
        context: &RocmContext,
    ) -> Result<Self::ModuleScope, BackendFailure> {
        use oi_kit_inference_core::residency::ResidencyTransferOrdering;
        transfer.order_after(context)?;
        Ok(RocmModuleScope(RocmSettlement::new(
            context,
            (transfer, Vec::new()),
        )))
    }

    fn module_weights(
        scope: &mut Self::ModuleScope,
    ) -> Result<Vec<(String, RocmTensor)>, BackendFailure> {
        scope.0.resources().0.unit_weights(0).map_err(Into::into)
    }

    /// Waits for the module's work (the contract settles the binding).
    fn finish_module(
        mut scope: Self::ModuleScope,
        roots: Vec<RocmTensor>,
    ) -> Result<(), BackendFailure> {
        scope.0.resources_mut().1.extend(roots);
        scope.0.finish().map(drop)
    }

    fn complete_prediction_values<'a>(
        roots: impl IntoIterator<Item = &'a RocmTensor>,
        _: &RocmContext,
    ) -> Result<(), BackendFailure> {
        settle_roots(roots)
    }

    fn parameter_source<'a>(
        context: &'a RocmPredictionSource<'_>,
    ) -> (&'a SharedCheckpointSource, &'a RocmContext) {
        (&context.source, context.context)
    }
}

/// Native values and settled completion for prediction invocations.
#[derive(Debug)]
pub struct RocmPredictionOperators;

impl EmbeddedPredictionOperators for RocmPredictionOperators {
    type Tensor = RocmTensor;
    type Logits = RocmTensor;
    type Capture = RocmTextValues;
    type Completion = EagerCompletion<BackendFailure>;
    type Error = BackendFailure;

    fn failure(error: BackendFailure) -> BackendFailure {
        error
    }

    fn invalid(message: impl Into<String>) -> BackendFailure {
        BackendFailure::invalid_input(message)
    }

    fn validate<T>(
        operation: impl FnOnce() -> Result<T, BackendFailure>,
    ) -> Result<T, BackendFailure> {
        operation()
    }

    fn token(token: u32, context: &RocmContext) -> Result<RocmTensor, BackendFailure> {
        upload_token_ids(&[token], context)
    }

    fn logits_estimate(value: &RocmTensor) -> Option<SnapshotEstimate> {
        Self::tensor_estimate(value)
    }

    fn tensor_estimate(value: &RocmTensor) -> Option<SnapshotEstimate> {
        let bytes = RocmCacheStorage::snapshot_tensor_costs()?
            .bytes(RocmCacheStorage::bytes(value), value.shape().len())?;
        Some(SnapshotEstimate {
            retained_bytes: bytes,
            copy_bytes: bytes,
        })
    }

    fn copy_tensor(
        value: &RocmTensor,
        context: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        value.compact(context).map_err(crate::into_failure)
    }

    fn logits_row(
        value: &RocmTensor,
        row: usize,
        context: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        oi_kit_inference_nn::sequence::row(value, row, false, context)
            .and_then(|row| row.squeeze_axes(&[0], context))
            .map_err(crate::into_failure)
    }

    fn target_tokens(
        tokens: &[u32],
        destination: &RocmContext,
        _: bool,
    ) -> Result<RocmTensor, BackendFailure> {
        upload_token_ids(tokens, destination)
    }

    /// Waits for the verification roots (the completion type is settled).
    fn submit_verification(roots: &[&RocmTensor]) -> Result<Self::Completion, BackendFailure> {
        settle_roots(roots.iter().copied())?;
        Ok(EagerCompletion::completed())
    }
}

impl oi_kit_inference_core::speculative::assistant::ExternalAssistantBinder for RocmContext {
    type Backend = RocmNeuralBackend;
    type Storage = Self;
    type Logits = RocmTensor;
    type ObservationError = BackendFailure;
    type Error = BackendFailure;
    type Parameters = RocmNeuralBackend;
    type ParameterReads = Self;

    fn context(&self) -> &Self {
        self
    }

    fn storage(&self) -> Self {
        self.clone()
    }

    fn recipe_workspace(
        recipe: &oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
        source: &dyn oi_kit_inference_checkpoint::store::CheckpointSource,
    ) -> Result<u64, BackendFailure> {
        oi_kit_inference_core::checkpoint_mechanisms::recipe_execution::conservative_workspace_bytes(
            recipe, source,
        )
        .map_err(BackendFailure::invalid_input)
    }

    fn parameter_reads(&self) -> Self {
        self.clone()
    }
}

/// Tensor and completion operations for a prepared conditioned assistant.
#[derive(Debug)]
pub struct RocmAssistantOperators;

impl oi_kit_inference_core::speculative::assistant::ExternalAssistantOperators
    for RocmAssistantOperators
{
    type Text = RocmTextValues;
    type NeuralBackend = RocmNeuralBackend;
    type Binder = RocmContext;
    type Cache = RocmCacheStorage;
    type Capture = RocmTextValues;
    type Tensor = RocmTensor;
    type Logits = RocmTensor;
    type Completion = EagerCompletion<BackendFailure>;
    type Error = BackendFailure;

    fn placement_memory(
        queue: &RocmContext,
    ) -> Result<oi_kit_inference_core::capability::ParameterMemoryFacts, BackendFailure> {
        Ok(queue.parameter_memory())
    }

    fn failure(error: impl std::error::Error + Send + Sync + 'static) -> BackendFailure {
        BackendFailure::from_error(error)
    }

    fn invalid(message: String) -> BackendFailure {
        BackendFailure::invalid_input(message)
    }

    fn target_input(value: &RocmTensor) -> RocmTensor {
        value.clone()
    }

    fn tensor_shape(value: &RocmTensor) -> Result<Vec<usize>, BackendFailure> {
        Ok(value.array().shape().to_vec())
    }

    fn sequence_len(value: &RocmTensor) -> Result<usize, BackendFailure> {
        oi_kit_inference_nn::sequence::length(value).map_err(crate::into_failure)
    }

    fn into_logits(value: RocmTensor) -> RocmTensor {
        value
    }

    /// Size classes of the distinct allocations behind `values`.
    fn tensor_backing_bytes(values: &[&RocmTensor]) -> Result<Option<u64>, BackendFailure> {
        Ok(Some(crate::residency::device_bytes(values.iter().copied())))
    }

    fn control_logits_estimate(logits: &RocmTensor) -> Option<SnapshotEstimate> {
        RocmPredictionOperators::logits_estimate(logits)
    }

    fn control_tensor_bytes(value: &RocmTensor) -> Option<u64> {
        RocmPredictionOperators::tensor_estimate(value).map(|estimate| estimate.copy_bytes)
    }

    fn bound_assistant_group<'a>(
        no_transport: &'a NoTextTransport,
        _: oi_kit_inference_core::CollectiveGroupId,
        _: &oi_kit_inference_core::communication::CommunicationManifest,
    ) -> Result<&'a std::convert::Infallible, BackendFailure> {
        match *no_transport {}
    }

    fn sequence_row(
        value: &RocmTensor,
        row: usize,
        keep: bool,
        context: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        oi_kit_inference_nn::sequence::row(value, row, keep, context).map_err(crate::into_failure)
    }

    fn sequence_suffix(
        value: &RocmTensor,
        maximum: i32,
        context: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        let length = Self::sequence_len(value)?;
        let width = usize::try_from(maximum).map_err(BackendFailure::from_error)?;
        oi_kit_inference_nn::sequence::span(value, length.saturating_sub(width)..length, context)
            .map_err(crate::into_failure)
    }

    fn token_prefix(
        value: &RocmTensor,
        end: usize,
        context: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        oi_kit_inference_nn::sequence::span(value, 0..end, context).map_err(crate::into_failure)
    }

    fn target_tokens(
        tokens: &[u32],
        destination: &RocmContext,
        _: bool,
    ) -> Result<RocmTensor, BackendFailure> {
        upload_token_ids(tokens, destination)
    }

    fn tensor_root(value: &RocmTensor) -> &RocmTensor {
        value
    }

    fn can_share_tensor(value: &RocmTensor, context: &RocmContext) -> bool {
        value.array().device().ordinal() as usize == context.placement().ordinal()
    }

    /// Same-card copies write their destination directly; copies between
    /// cards compact on the source and pass through the host.
    fn attention_copy_layout(
        source: &RocmContext,
        destination: &RocmContext,
    ) -> AttentionCopyLayout {
        if source.placement().ordinal() == destination.placement().ordinal() {
            AttentionCopyLayout::Direct
        } else {
            AttentionCopyLayout::CompactViaHost
        }
    }

    /// Copies as `copy_tensor` does and settles the copy before `owner` is
    /// released; on failure `owner` is retired after the destination's work.
    fn copy_attention_tensor(
        value: &RocmTensor,
        source: &RocmContext,
        destination: &RocmContext,
        owner: impl std::any::Any,
    ) -> Result<(RocmTensor, TensorCopyTraffic), BackendFailure> {
        let bytes =
            oi_kit_inference_nn::tensor_storage::logical_bytes(value.shape(), value.element_type())
                .map_err(crate::into_failure)?
                .ok_or_else(|| Self::invalid("attention copy needs a known scalar width".into()))?;
        let settlement = RocmSettlement::new(destination, owner);
        let copy = crate::input_transfer::copy_tensor(value, destination)?;
        settlement.finish()?;
        let layout = Self::attention_copy_layout(source, destination);
        let transport_bytes = if layout == AttentionCopyLayout::Direct {
            0
        } else {
            bytes.saturating_add(layout.extra_leg_bytes(bytes))
        };
        Ok((
            copy,
            TensorCopyTraffic {
                destination_bytes: bytes,
                transport_bytes,
                source_workspace_bytes: layout.source_bytes(bytes),
                host_workspace_bytes: layout.host_bytes(bytes),
            },
        ))
    }

    fn copy_tensor(
        value: &RocmTensor,
        context: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        crate::input_transfer::copy_tensor(value, context)
    }

    /// Waits for the roots (the completion type is settled).
    fn submit_completion<'a>(
        roots: impl IntoIterator<Item = &'a RocmTensor>,
    ) -> Result<Self::Completion, BackendFailure> {
        settle_roots(roots)?;
        Ok(EagerCompletion::completed())
    }
}

impl oi_kit_inference_core::backend::local_text::HostSpeculativeScoreRead for RocmTextValues {
    type Logits = RocmTensor;

    /// Reads the predictor's scores (waits: host values are returned).
    fn read_predictor_scores(
        logits: &RocmTensor,
        context: &RocmContext,
    ) -> Result<Vec<f32>, BackendFailure> {
        logits.to_f32_vec(context).map_err(crate::into_failure)
    }
}
