//! Rank-local traversal delegates decoder operations to the same latent kernel.
use super::*;
use oi_kit_inference_runtime::{
    LayeredPartitionInput, LayeredPartitionOutput, ParallelComponentKernel,
    ParallelRoutedComponentKernel, PartitionComponentKernel,
};
impl<B, S> ParallelComponentKernel<B, S> for CompositeKernel<B>
where
    B: Backend + oi_kit_inference_nn::TensorParallelGroupedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState:
        CompressedAttentionCache<B::Tensor> + oi_kit_inference_runtime::RuntimeStateComponents<B>,
{
    fn parallel_observation_hooks(
        &self,
    ) -> oi_kit_inference_runtime::inspection::ObservationHookSupport {
        <Self as oi_kit_inference_runtime::ComponentEquations<B, S>>::observation_hooks(self)
    }
    fn begin_parallel<'a>(
        &mut self,
        input: Self::Input<'a>,
        _: &mut S,
        _: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Error> {
        self.prepare(input, context)
    }
    fn begin_parallel_observed<'a, O>(
        &mut self,
        input: Self::Input<'a>,
        state: &mut S,
        _: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Error>
    where
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        self.begin_observed(input, state, context, observer)
    }

    fn begin_group_parallel(
        &mut self,
        group: usize,
        initial: &B::Tensor,
        dependencies: &oi_kit_inference_runtime::GroupDependencies<'_, B::Tensor>,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        match group {
            0 => Ok(forward.image_initial.as_ref().unwrap_or(initial).clone()),
            1 => Ok(dependencies.get(0).unwrap_or(initial).clone()),
            2 => {
                if let Some(output) = dependencies.get(1) {
                    forward.image_output = Some(output.clone());
                }

                let prepared = self.statics.text.begin_parallel(
                    EmbeddedInput::Target {
                        tokens: &forward.tokens,
                        mask: None,
                    },
                    state,
                    parallel,
                    context,
                )?;
                let hidden = assemble_embeddings(forward, &prepared.hidden, context)?;
                forward.text = Some(prepared.context);
                Ok(hidden)
            }
            _ => Err(Error::backend("invalid Mistral group")),
        }
    }
    fn finish_parallel(
        &mut self,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &Self::ForwardContext,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.statics.text.finish_parallel(
            hidden,
            state,
            forward
                .text
                .as_ref()
                .ok_or_else(|| Error::backend("text context is absent"))?,
            parallel,
            context,
        )
    }
    fn finish_parallel_observed<
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    >(
        &mut self,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &Self::ForwardContext,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error> {
        self.statics.text.finish_parallel_observed(
            hidden,
            state,
            forward
                .text
                .as_ref()
                .ok_or_else(|| Error::backend("text context is absent"))?,
            parallel,
            context,
            observer,
        )
    }
    fn execute_parallel(
        &mut self,
        address: oi_kit_inference_runtime::ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.execute_parallel_observed(
            address,
            unit,
            hidden,
            state,
            forward,
            parallel,
            context,
            &mut oi_kit_inference_runtime::NoopObserver,
        )
    }
    fn execute_parallel_observed<
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    >(
        &mut self,
        address: oi_kit_inference_runtime::ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error> {
        self.execute_parallel_routed_observed(
            address,
            unit,
            hidden,
            state,
            forward,
            oi_kit_inference_runtime::ExpertPass::Decode,
            &mut oi_kit_inference_runtime::ResidentExpertProvider,
            parallel,
            context,
            observer,
        )
    }
}
impl<B, S> ParallelRoutedComponentKernel<B, S> for CompositeKernel<B>
where
    B: Backend + oi_kit_inference_nn::TensorParallelGroupedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState:
        CompressedAttentionCache<B::Tensor> + oi_kit_inference_runtime::RuntimeStateComponents<B>,
{
    fn parallel_routed_unit_observations(&self) -> bool {
        true
    }
    fn parallel_routed_sparse_observations(&self) -> bool {
        true
    }
    fn execute_parallel_routed<P>(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        pass: oi_kit_inference_runtime::ExpertPass,
        provider: &mut P,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error>
    where
        P: oi_kit_inference_runtime::TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        self.execute_parallel_routed_observed(
            address,
            unit,
            hidden,
            state,
            forward,
            pass,
            provider,
            parallel,
            context,
            &mut oi_kit_inference_runtime::NoopObserver,
        )
    }
    fn execute_parallel_routed_observed<P, O>(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        pass: oi_kit_inference_runtime::ExpertPass,
        provider: &mut P,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Self::Error>
    where
        P: oi_kit_inference_runtime::TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display,
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Self::Error> + ?Sized,
    {
        let index = address.index();
        match (address.group(), unit) {
            (0, Unit::Vision(layer)) => layer.forward_observed(
                hidden,
                forward
                    .image_state
                    .as_ref()
                    .ok_or_else(|| Error::backend("image layer has no positions"))?,
                Some(parallel),
                context,
                observer,
            ),
            (1, Unit::Projector(projector)) => projector.finish_observed(
                hidden,
                forward
                    .image_state
                    .as_ref()
                    .ok_or_else(|| Error::backend("image projection has no positions"))?,
                context,
                observer,
            ),

            (2, Unit::Text(layer)) => self.statics.text.execute_parallel_routed_observed(
                self.statics.text.definition().unit_address(0, index)?,
                layer,
                hidden,
                state,
                forward
                    .text
                    .as_mut()
                    .ok_or_else(|| Error::backend("missing decoder context"))?,
                pass,
                provider,
                parallel,
                context,
                observer,
            ),
            _ => Err(Error::backend("invalid Mistral execution unit")),
        }
    }
}
impl<B, S> PartitionComponentKernel<B, S> for CompositeKernel<B>
where
    B: Backend + oi_kit_inference_nn::TensorParallelGroupedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState:
        CompressedAttentionCache<B::Tensor> + oi_kit_inference_runtime::RuntimeStateComponents<B>,
{
    type Boundary = mla_moe::TargetBoundarySchema;
    fn boundary_schema(&self) -> Result<mla_moe::TargetBoundarySchema, Error> {
        Ok(mla_moe::TargetBoundarySchema::from_args(
            self.statics.text.args(),
        ))
    }
    fn partition_observation_hooks(
        &self,
        _: bool,
    ) -> oi_kit_inference_runtime::inspection::ObservationHookSupport {
        <Self as oi_kit_inference_runtime::ComponentEquations<B, S>>::observation_hooks(self)
    }
    fn begin_partition(
        &mut self,
        input: LayeredPartitionInput<'_, B::Tensor, mla_moe::TargetBoundary<B::Tensor>>,
        mask: Option<&B::Tensor>,
        state: &mut S,
        selected: oi_kit_inference_runtime::ComponentPartitionContext<'_, B>,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Error> {
        self.begin_partition_observed(
            input,
            mask,
            state,
            selected,
            &mut oi_kit_inference_runtime::NoopObserver,
        )
    }
    fn begin_partition_observed<
        'a,
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    >(
        &mut self,
        input: LayeredPartitionInput<'a, B::Tensor, mla_moe::TargetBoundary<B::Tensor>>,
        mask: Option<&B::Tensor>,
        state: &mut S,
        selected: oi_kit_inference_runtime::ComponentPartitionContext<'_, B>,
        observer: &mut O,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Error> {
        let result = self
            .statics
            .text
            .begin_partition_observed(input, mask, state, selected, observer)?;
        let tokens = result.context.tokens().clone();
        let invocation = AttentionInvocation::CAUSAL;
        Ok(LayeredForwardState {
            hidden: result.hidden,
            context: ForwardContext {
                tokens,
                segments: Vec::new(),
                image_initial: None,
                image_state: None,
                image_output: None,
                text: Some(result.context),
                invocation,
            },
        })
    }
    fn enter_partition_group(
        &mut self,
        _: usize,
        initial: &B::Tensor,
        _: &mut S,
        _: &mut Self::ForwardContext,
        _: Option<&B::ParallelContext>,
        _: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        Ok(initial.clone())
    }
    fn finish_partition(
        &mut self,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &Self::ForwardContext,
        owns_output: bool,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredPartitionOutput<B::Tensor, mla_moe::TargetBoundary<B::Tensor>>, Error> {
        self.finish_partition_observed(
            hidden,
            state,
            forward,
            owns_output,
            parallel,
            context,
            &mut oi_kit_inference_runtime::NoopObserver,
        )
    }
    fn finish_partition_observed<
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    >(
        &mut self,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &Self::ForwardContext,
        owns_output: bool,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<LayeredPartitionOutput<B::Tensor, mla_moe::TargetBoundary<B::Tensor>>, Error> {
        self.statics.text.finish_partition_observed(
            hidden,
            state,
            forward
                .text
                .as_ref()
                .ok_or_else(|| Error::backend("text boundary has no settled invocation"))?,
            owns_output,
            parallel,
            context,
            observer,
        )
    }
}
impl<B, S> oi_kit_inference_runtime::composite_execution::ParallelCompositeComponentKernel<B, S>
    for CompositeKernel<B>
where
    B: Backend + oi_kit_inference_nn::TensorParallelGroupedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState:
        CompressedAttentionCache<B::Tensor> + oi_kit_inference_runtime::RuntimeStateComponents<B>,
{
}
