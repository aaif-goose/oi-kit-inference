use oi_kit_inference_nn::{NeuralBackend, Tensor};
use oi_kit_inference_runtime::{LayerRuntimeState, SelectedReplicatedTextRealization};

use super::*;
use crate::{
    composite_partitioned::*,
    partitioned_execution::*,
    prediction_extension::{MaterializedPredictionExtension, PredictionExtensionMaterializer},
    replicated_text::*,
    routed_text::*,
};

/// Architecture-owned authority for publishing an already selected prediction placement.
#[doc(hidden)]
pub struct RetainedPredictionBinding {
    facts: PredictionBinding,
    pub(crate) placement: (
        crate::prediction_extension::PredictionPlacementSlot,
        ParallelRankTopology,
    ),
}

impl RetainedPredictionBinding {
    pub(crate) fn new(
        selected: oi_kit_inference_runtime::SelectedSpeculativeRealization,
        capability: CapabilityEstimate,
        placement: crate::prediction_extension::PredictionPlacementSlot,
        topology: ParallelRankTopology,
    ) -> Self {
        Self {
            facts: PredictionBinding::new(selected, capability),
            placement: (placement, topology),
        }
    }

    pub(crate) fn into_facts(self) -> PredictionBinding {
        self.facts
    }
}

impl sealed::Sealed for WithoutPrediction {}
impl<M, S, V> sealed::Sealed for PredictionMechanisms<M, S, V> {}

/// Architecture-owned optional prediction construction for a selected route.
#[doc(hidden)]
pub trait PredictionConstruction<B: NeuralBackend, S, C, E>: sealed::Sealed {
    /// Consumes mutually agreeing selected prediction and source roles.
    fn construct(
        self,
        prediction: PreparedPredictionSelection,
        branch: PreparedConstructionBranch<S, C>,
        source_context: &<B::Tensor as Tensor>::Context,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<E, PreparedExecutionError>;
}
impl<B: NeuralBackend, S, C, E> PredictionConstruction<B, S, C, E> for WithoutPrediction {
    fn construct(
        self,
        _: PreparedPredictionSelection,
        _: PreparedConstructionBranch<S, C>,
        _: &<B::Tensor as Tensor>::Context,
        _: &<B::Tensor as Tensor>::Context,
    ) -> Result<E, PreparedExecutionError> {
        Err(PreparedExecutionError::UnavailablePrediction)
    }
}

fn materialize<B, M>(
    prediction: PreparedPredictionSelection,
    source_context: &<B::Tensor as Tensor>::Context,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<(MaterializedPredictionExtension<B, M>, PredictionBinding), PreparedExecutionError>
where
    B: oi_kit_inference_nn::BlockwiseAttentionBackend
        + oi_kit_inference_nn::DistributedNeuralBackend
        + oi_kit_inference_nn::GroupedNeuralBackend
        + oi_kit_inference_nn::HyperNeuralBackend,
    M: PredictionExtensionMaterializer<B>,
{
    let prepared = crate::prediction_extension::prepare::<B>(
        &prediction.parameters,
        prediction.topology,
        source_context,
        context,
    )?
    .with_residency(prediction.residency);
    let placement = prepared.retained_placement(prediction.topology);
    let mut materialization = M::bind_source(prediction.source, context, source_context);
    let extension = prepared.materialize::<M>(&mut materialization)?;
    prediction.placement.set(placement).map_err(|_| {
        PreparedExecutionError::Architecture(
            "prediction placement was already bound for these prepared sources".into(),
        )
    })?;
    Ok((
        extension,
        PredictionBinding::new(prediction.realization, prediction.capability),
    ))
}

impl<B, M, VF, V, C, E> PredictionConstruction<B, SelectedReplicatedTextRealization, C, E>
    for PredictionMechanisms<M, (), VF>
where
    B: oi_kit_inference_core::SubmissionBackend<
            Executor = <<B as oi_kit_inference_nn::NeuralBackend>::Tensor as Tensor>::Context,
        > + oi_kit_inference_nn::BlockwiseAttentionBackend
        + oi_kit_inference_nn::DistributedNeuralBackend
        + oi_kit_inference_nn::TensorParallelGroupedNeuralBackend
        + oi_kit_inference_nn::HyperNeuralBackend,
    M: PredictionExtensionMaterializer<B>,
    VF: FnOnce(PredictionBinding) -> V,
    V: ReplicatedPredictionProfileDispatcher<B, M, Output = E>,
    <V::State as LayerRuntimeState<B>>::LayerState:
        oi_kit_inference_nn::AttentionCache<B::Tensor>
            + oi_kit_inference_runtime::RuntimeStateComponents<B>,
{
    fn construct(
        self,
        prediction: PreparedPredictionSelection,
        branch: PreparedConstructionBranch<SelectedReplicatedTextRealization, C>,
        source_context: &<B::Tensor as Tensor>::Context,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<E, PreparedExecutionError> {
        let (extension, binding) = materialize::<B, M>(prediction, source_context, context)?;
        dispatch_replicated_prediction_target_architecture::<B, M, _>(
            branch.inspection.architecture_plan(),
            branch.selected,
            extension,
            branch.target,
            context,
            (self.visitor)(binding),
        )
    }
}

impl<B, M, S, PS, VF, V, C, E> PredictionConstruction<B, SelectedRoutedTextRealization, C, E>
    for PredictionMechanisms<M, (S, PS), VF>
where
    B: oi_kit_inference_core::SubmissionBackend<
            Executor = <<B as oi_kit_inference_nn::NeuralBackend>::Tensor as oi_kit_inference_nn::Tensor>::Context,
        > + oi_kit_inference_nn::BlockwiseAttentionBackend
        + oi_kit_inference_nn::DistributedNeuralBackend
        + oi_kit_inference_nn::TensorParallelGroupedNeuralBackend
        + oi_kit_inference_nn::HyperNeuralBackend,
    M: PredictionExtensionMaterializer<B>,
    S: LayerRuntimeState<B>,
    S::LayerState: oi_kit_inference_nn::AttentionCache<B::Tensor>
        + oi_kit_inference_nn::CompressedAttentionCache<B::Tensor>
        + oi_kit_inference_runtime::RuntimeStateComponents<B>,
    PS: LayerRuntimeState<B>,
    PS::LayerState: oi_kit_inference_nn::PoolingAttentionCache<B::Tensor>,
    VF: FnOnce(PredictionBinding) -> V,
    V: RoutedPredictionProfileDispatcher<
        B,
        M,
        crate::SelectedRoutedBank,
        GatedState = S,
        PoolingState = PS,
        Output = E,

    >,
{
    fn construct(
        self,
        prediction: PreparedPredictionSelection,
        branch: PreparedConstructionBranch<SelectedRoutedTextRealization, C>,
        source_context: &<B::Tensor as Tensor>::Context,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<E, PreparedExecutionError> {
        let (extension, binding) = materialize::<B, M>(prediction, source_context, context)?;
        dispatch_routed_prediction_target_architecture::<B, M, _>(
            &branch.inspection,
            branch.selected,
            extension,
            branch.target,
            context,
            (self.visitor)(binding),
        )
    }
}

impl<B, M, S, VF, V, C, E> PredictionConstruction<B, SelectedCompositeTextRealization, C, E>
    for PredictionMechanisms<M, S, VF>
where
    B: oi_kit_inference_core::SubmissionBackend<
            Executor = <<B as oi_kit_inference_nn::NeuralBackend>::Tensor as oi_kit_inference_nn::Tensor>::Context,
        > + oi_kit_inference_nn::BlockwiseAttentionBackend
        + oi_kit_inference_nn::DistributedNeuralBackend
        + oi_kit_inference_nn::TensorParallelGroupedNeuralBackend
        + oi_kit_inference_nn::HyperNeuralBackend
        + Clone,
    M: PredictionExtensionMaterializer<B>,
    S: LayerRuntimeState<B>,
    S::LayerState: oi_kit_inference_nn::AttentionCache<B::Tensor>
        + oi_kit_inference_runtime::RuntimeStateComponents<B>
        + oi_kit_inference_nn::AuxiliaryConvolutionState<B::Tensor>,
    VF: FnOnce(PredictionBinding) -> V,
    V: CompositePredictionTargetVisitor<
        B,
        S,
        M,
        crate::SelectedRoutedBank,
        crate::replicated_text::CompositeTextRequirements,
        crate::replicated_text::RoutedCompositeRequirements,
        Output = E,

    >,
{
    fn construct(
        self,
        prediction: PreparedPredictionSelection,
        branch: PreparedConstructionBranch<SelectedCompositeTextRealization, C>,
        source_context: &<B::Tensor as Tensor>::Context,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<E, PreparedExecutionError> {
        let requirements = composite_text_requirements(&branch.inspection)
            .map_err(PreparedExecutionError::architecture)?;
        let (extension, binding) = materialize::<B, M>(prediction, source_context, context)?;
        visit_composite_prediction_target_text_architecture::<B, S, M, _>(
            requirements,
            branch.selected,
            extension,
            branch.target,
            context,
            (self.visitor)(binding),
        )
    }
}

impl<B, M, S, VF, V, C, E> PredictionConstruction<B, SelectedDensePartitionedExecution, C, E>
    for PredictionMechanisms<M, S, VF>
where
    B: oi_kit_inference_nn::BlockwiseAttentionBackend
        + oi_kit_inference_nn::DistributedNeuralBackend
        + oi_kit_inference_nn::TensorParallelGroupedNeuralBackend
        + oi_kit_inference_nn::HyperNeuralBackend,
    M: PredictionExtensionMaterializer<B>,
    S: LayerRuntimeState<B>,
    S::LayerState: oi_kit_inference_nn::AttentionCache<B::Tensor>
        + oi_kit_inference_nn::CompressedAttentionCache<B::Tensor>
        + oi_kit_inference_runtime::RuntimeStateComponents<B>,
    VF: FnOnce(PreparedPartitionPredictionResources<C>) -> V,
    V: PartitionedPredictionTargetVisitor<B, S, M, Output = E>,
{
    fn construct(
        self,
        prediction: PreparedPredictionSelection,
        mut branch: PreparedConstructionBranch<SelectedDensePartitionedExecution, C>,
        source_context: &<B::Tensor as Tensor>::Context,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<E, PreparedExecutionError> {
        let partition = branch.partition_resources()?;
        let (extension, prediction) = materialize::<B, M>(prediction, source_context, context)?;
        visit_resident_partitioned_prediction_target_architecture::<B, S, M, _>(
            &branch.inspection,
            branch.selected,
            extension,
            branch.target,
            context,
            (self.visitor)(PreparedPartitionPredictionResources::new(
                partition, prediction,
            )),
        )
    }
}

impl<B, M, S, PS, VF, V, C, E> PredictionConstruction<B, SelectedRoutedPartitionedExecution, C, E>
    for PredictionMechanisms<M, (S, PS), VF>
where
    B: oi_kit_inference_nn::BlockwiseAttentionBackend
        + oi_kit_inference_nn::DistributedNeuralBackend
        + oi_kit_inference_nn::TensorParallelGroupedNeuralBackend
        + oi_kit_inference_nn::HyperNeuralBackend,
    M: PredictionExtensionMaterializer<B>,
    S: LayerRuntimeState<B>,
    S::LayerState: oi_kit_inference_nn::AttentionCache<B::Tensor>
        + oi_kit_inference_nn::CompressedAttentionCache<B::Tensor>
        + oi_kit_inference_runtime::RuntimeStateComponents<B>,
    PS: LayerRuntimeState<B>,
    PS::LayerState: oi_kit_inference_nn::PoolingAttentionCache<B::Tensor>,
    VF: FnOnce(PreparedPartitionPredictionResources<C>) -> V,
    V: RoutedPartitionedPredictionTargetProductionVisitor<
            B,
            S,
            M,
            crate::SelectedRoutedBank,
            Output = E,
        > + RoutedPartitionedPredictionTargetProductionVisitor<
            B,
            PS,
            M,
            crate::SelectedRoutedBank,
            Output = E,
        >,
{
    fn construct(
        self,
        prediction: PreparedPredictionSelection,
        mut branch: PreparedConstructionBranch<SelectedRoutedPartitionedExecution, C>,
        source_context: &<B::Tensor as Tensor>::Context,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<E, PreparedExecutionError> {
        let partition = branch.partition_resources()?;
        let (extension, prediction) = materialize::<B, M>(prediction, source_context, context)?;
        let visitor = (self.visitor)(PreparedPartitionPredictionResources::new(
            partition, prediction,
        ));
        dispatch_routed_partitioned_production(
            &branch.inspection,
            branch.selected,
            (branch.target, extension, visitor),
            |(target, extension, visitor), inspection, selected| {
                visit_routed_partitioned_prediction_target_production::<B, S, M, _>(
                    inspection, selected, extension, target, context, visitor,
                )
            },
            |(target, extension, visitor), inspection, selected| {
                visit_relu2_routed_partitioned_prediction_target_production::<B, S, M, _>(
                    inspection, selected, extension, target, context, visitor,
                )
            },
            |(target, extension, visitor), inspection, selected| {
                visit_pooling_routed_partitioned_prediction_target_production::<B, PS, M, _>(
                    inspection, selected, extension, target, context, visitor,
                )
            },
        )
    }
}

impl<B, M, S, VF, V, C, E> PredictionConstruction<B, SelectedCompositePartitionedExecution, C, E>
    for PredictionMechanisms<M, S, VF>
where
    B: oi_kit_inference_nn::BlockwiseAttentionBackend
        + oi_kit_inference_nn::DistributedNeuralBackend
        + oi_kit_inference_nn::TensorParallelGroupedNeuralBackend
        + oi_kit_inference_nn::HyperNeuralBackend,
    M: PredictionExtensionMaterializer<B>,
    S: LayerRuntimeState<B>,
    S::LayerState: oi_kit_inference_nn::AttentionCache<B::Tensor>
        + oi_kit_inference_runtime::RuntimeStateComponents<B>
        + oi_kit_inference_nn::AuxiliaryConvolutionState<B::Tensor>,
    VF: FnOnce(PreparedPartitionPredictionResources<C>) -> V,
    V: AuthoritativeCompositePartitionPredictionTargetVisitor<
        B,
        S,
        M,
        crate::SelectedRoutedBank,
        Output = E,
    >,
{
    fn construct(
        self,
        prediction: PreparedPredictionSelection,
        mut branch: PreparedConstructionBranch<SelectedCompositePartitionedExecution, C>,
        source_context: &<B::Tensor as Tensor>::Context,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<E, PreparedExecutionError> {
        let partition = branch.partition_resources()?;
        let (extension, prediction) = materialize::<B, M>(prediction, source_context, context)?;
        visit_authoritative_composite_prediction_target_partition::<B, S, M, _>(
            branch.selected,
            extension,
            context,
            (self.visitor)(PreparedPartitionPredictionResources::new(
                partition, prediction,
            )),
        )
    }
}
