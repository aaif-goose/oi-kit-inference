//! Pixtral context preparation and traversal of the singular text backbone.
/// Exact owned image/text construction and pipeline invocation transport.
pub mod partition;

use super::{
    input::{admit_input, InputPartPlan},
    model::{ForwardContext as TextForward, TextKernel, TextLayer},
    vision::{ImageEmbedding, ImageLayer, ImageProjector},
    FamilyConfig,
};
use crate::{
    composite_execution::{
        CompositeArchitecture, PreparedCompositeInput, SingleCompositePrefillRequest,
    },
    decoder::{Config, PartitionedConfig},
    media_plan::AdmittedCompositeInput,
};
use oi_kit_inference_core::decoding::AttentionInvocation;
use oi_kit_inference_nn::{
    DistributedNeuralBackend, Error, Parameterized, ReadOnlyAttentionCache, Tensor,
};
use oi_kit_inference_runtime::{ComponentEquations as _, LayerRuntimeState, LayeredForwardState};

/// Pinned roles have distinct first/last pipeline owners.
#[derive(Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct StaticModules<B: DistributedNeuralBackend> {
    /// One text embedding, normalization and readout catalog.
    pub text: TextKernel<B>,
    /// First image-owner parameters.
    pub image_embedding: ImageEmbedding<B>,
}
/// Typed access to physically retained composite text and image resources.
pub trait CompositeResources<B: DistributedNeuralBackend>:
    Parameterized<B::Tensor> + Sized + 'static
{
    /// Internal observation coverage of ordinary low-level parallel readout.
    const OBSERVED_PARALLEL_READOUT: bool;
    /// Selected decoder pinned storage.
    type TextModules: crate::decoder::DecoderStaticResources<B>;
    /// Selected decoder invocation/state geometry.
    type TextGeometry: crate::decoder::DecoderGeometry<FamilyConfig>;
    /// Text resources, absent on stateless media owners.
    fn text(&self) -> Option<&CompositeTextKernel<B, Self>>;
    /// Mutable access to those same resources.
    fn text_mut(&mut self) -> Option<&mut CompositeTextKernel<B, Self>>;
    /// Image ingress, only on its physical owner.
    fn image(&self) -> Option<&ImageEmbedding<B>>;
    /// Mutable access to the retained image ingress.
    fn image_mut(&mut self) -> Option<&mut ImageEmbedding<B>>;
}
/// Text equation specialization selected by the composite's physical aggregate.
pub type CompositeTextKernel<B, R> = TextKernel<
    B,
    <R as CompositeResources<B>>::TextModules,
    <R as CompositeResources<B>>::TextGeometry,
>;
impl<B: DistributedNeuralBackend> CompositeResources<B> for StaticModules<B> {
    const OBSERVED_PARALLEL_READOUT: bool = true;
    type TextModules = crate::decoder::StaticModules<B>;
    type TextGeometry = crate::decoder::CompleteDecoderGeometry<FamilyConfig>;
    fn text(&self) -> Option<&CompositeTextKernel<B, Self>> {
        Some(&self.text)
    }
    fn text_mut(&mut self) -> Option<&mut CompositeTextKernel<B, Self>> {
        Some(&mut self.text)
    }
    fn image(&self) -> Option<&ImageEmbedding<B>> {
        Some(&self.image_embedding)
    }
    fn image_mut(&mut self) -> Option<&mut ImageEmbedding<B>> {
        Some(&mut self.image_embedding)
    }
}
/// Each bounded unit contains exactly one image or text residual block.
#[derive(Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub enum Unit<B: DistributedNeuralBackend> {
    /// Independently materialized Pixtral block.
    Vision(ImageLayer<B>),
    /// Independent learned image merger and spatial projector.
    Projector(ImageProjector<B>),
    /// Shared causal/refinement/draft block and optional separate LoRA.
    Text(TextLayer<B>),
}
use crate::pixtral::composite::{assemble_embeddings, native_patch_positions};
/// Retained Pixtral and dense decoder invocation state.
pub type ForwardContext<T, C = TextForward<T>> = crate::pixtral::composite::ForwardContext<T, C>;
/// Complete composite execution through the shared validated runtime adapter.
pub type Model<B> = oi_kit_inference_runtime::ComponentAdapter<
    std::sync::Arc<oi_kit_inference_runtime::ComponentDefinition>,
    CompositeKernel<B>,
    oi_kit_inference_runtime::KernelParameterModules,
>;
/// Family-owned media assembly and context/refinement equations.
#[derive(Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct CompositeKernel<B: DistributedNeuralBackend, R: CompositeResources<B> = StaticModules<B>>
{
    #[parameter(skip)]
    config: FamilyConfig,
    #[parameter(skip)]
    definition: std::sync::Arc<oi_kit_inference_runtime::ComponentDefinition>,
    statics: R,
    #[parameter(skip)]
    local_layout: Option<oi_kit_inference_runtime::LocalModelLayout>,
    #[parameter(skip)]
    geometry: Option<partition::Geometry>,
    #[parameter(skip)]
    backend: std::marker::PhantomData<fn() -> B>,
}
impl<B: DistributedNeuralBackend, R: CompositeResources<B>> CompositeKernel<B, R> {
    /// Retained semantic declaration used by execution and inspection.
    pub fn definition(&self) -> &oi_kit_inference_runtime::ComponentDefinition {
        &self.definition
    }

    /// Shared family and checkpoint identity.
    pub fn config(&self) -> &FamilyConfig {
        &self.config
    }

    /// Borrows all independently bound pinned roles.
    pub fn static_modules(&self) -> &R {
        &self.statics
    }

    /// Binds the same pinned roles before execution or reload.
    pub fn static_modules_mut(&mut self) -> &mut R {
        &mut self.statics
    }

    fn text(&mut self) -> Result<&mut CompositeTextKernel<B, R>, Error> {
        self.statics
            .text_mut()
            .ok_or_else(|| Error::backend("partition owns no shared text stack"))
    }
    /// Constructs one declared resource within the retained local ownership.
    pub fn construct_unit(
        &self,
        group: usize,
        index: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Unit<B>, Error> {
        self.definition.unit_address(group, index)?;
        if let Some(g) = &self.geometry {
            let owned = match group {
                0 => g.vision.contains(&index),
                1 => g.projection && index == 0,
                2 => g
                    .text
                    .as_ref()
                    .is_some_and(|g| g.owned_units().contains(&index)),
                _ => false,
            };
            if !owned {
                return Err(Error::backend(
                    "partition attempted an unowned image/text unit",
                ));
            }
        }
        let layout = self
            .geometry
            .as_ref()
            .map(|g| &g.layout)
            .or(self.local_layout.as_ref());
        Ok(match group {
            0 => Unit::Vision(match layout {
                Some(layout) => ImageLayer::new_parallel(
                    self.config.vision.as_ref().expect("validated tower"),
                    index,
                    layout,
                    context,
                )?,
                None => ImageLayer::new(
                    self.config.vision.as_ref().expect("validated tower"),
                    index,
                    context,
                )?,
            }),
            1 => Unit::Projector(ImageProjector::new(&self.config, context)?),
            _ => Unit::Text(
                self.statics
                    .text()
                    .ok_or_else(|| Error::backend("partition owns no text layers"))?
                    .construct_unit(index, context)?,
            ),
        })
    }
    fn prepare(
        &mut self,
        input: PreparedCompositeInput<'_, B::Tensor, InputPartPlan>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, ForwardContext<B::Tensor>>, Error> {
        crate::pixtral::composite::prepare::<B, _>(
            &self.config,
            self.config.hidden_size(),
            self.statics.image_mut(),
            input,
            context,
        )
    }
    fn run_unit<S, O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized>(
        &mut self,
        address: oi_kit_inference_runtime::ExecutionUnitAddress,
        unit: &mut Unit<B>,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut ForwardContext<B::Tensor>,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        S: LayerRuntimeState<B>,
        S::LayerState: ReadOnlyAttentionCache<B::Tensor>,
    {
        let index = address.index();
        match (address.group(), unit) {
            (0, Unit::Vision(layer)) => layer.forward_observed(
                hidden,
                forward
                    .image_state
                    .as_ref()
                    .ok_or_else(|| Error::backend("image layer has no positions"))?,
                parallel,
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
            (2, Unit::Text(layer)) => {
                let text = self.text()?;
                let unit_address = text.definition().unit_address(0, index)?;
                text.run_unit(
                    unit_address,
                    layer,
                    hidden,
                    state,
                    forward
                        .text
                        .as_mut()
                        .ok_or_else(|| Error::backend("text ingress has not completed"))?,
                    parallel,
                    context,
                    observer,
                )
            }
            _ => Err(Error::backend("unit has a different execution group")),
        }
    }
    fn begin_group_inner<S>(
        &mut self,
        group: usize,
        initial: &B::Tensor,
        dependencies: &oi_kit_inference_runtime::GroupDependencies<'_, B::Tensor>,
        state: &mut S,
        forward: &mut ForwardContext<B::Tensor>,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        S: LayerRuntimeState<B>,
        S::LayerState: ReadOnlyAttentionCache<B::Tensor>,
    {
        match group {
            0 => Ok(forward.image_initial.as_ref().unwrap_or(initial).clone()),
            1 => Ok(dependencies.get(0).unwrap_or(initial).clone()),
            2 => {
                if let Some(output) = dependencies.get(1) {
                    forward.image_output = Some(output.clone());
                }
                let embedded = self
                    .text()?
                    .embed_tokens(&forward.tokens, parallel, context)?;
                let hidden = assemble_embeddings(forward, &embedded, context)?;
                let prepared = self.text()?.begin_embedded(
                    hidden,
                    None,
                    forward.invocation,
                    state,
                    context,
                )?;
                forward.text = Some(prepared.context);
                Ok(prepared.hidden)
            }
            _ => {
                let _ = initial;
                Err(Error::backend("invalid image/text group"))
            }
        }
    }
}
impl<B: DistributedNeuralBackend, R: CompositeResources<B>>
    oi_kit_inference_runtime::ComponentPinnedResources<B> for CompositeKernel<B, R>
{
    type Modules = R;
    fn pinned_modules(&self) -> &Self::Modules {
        &self.statics
    }
    fn pinned_modules_mut(&mut self) -> &mut Self::Modules {
        &mut self.statics
    }
    fn visit_pinned<V: oi_kit_inference_runtime::StaticParameterVisitor<B>>(
        &self,
        visitor: &mut V,
    ) -> Result<(), V::Error> {
        if let Some(text) = self.statics.text() {
            text.visit_pinned(visitor)?;
        }
        if let Some(image) = self.statics.image() {
            visitor.visit("vision_embedding", image)?;
        }
        Ok(())
    }
    fn visit_pinned_mut<V: oi_kit_inference_runtime::StaticParameterVisitorMut<B>>(
        &mut self,
        visitor: &mut V,
    ) -> Result<(), V::Error> {
        if let Some(text) = self.statics.text_mut() {
            text.visit_pinned_mut(visitor)?;
        }
        if let Some(image) = self.statics.image_mut() {
            visitor.visit_mut("vision_embedding", image)?;
        }
        Ok(())
    }
}
impl<B: DistributedNeuralBackend, R: CompositeResources<B>>
    oi_kit_inference_runtime::ComponentKernel<B> for CompositeKernel<B, R>
{
    type Input<'a>
        = PreparedCompositeInput<'a, B::Tensor, InputPartPlan>
    where
        Self: 'a;
    type Unit = Unit<B>;
    type ForwardContext = ForwardContext<B::Tensor>;
    type RetainedContextValues<'a>
        = std::vec::IntoIter<&'a B::Tensor>
    where
        Self: 'a,
        B::Tensor: 'a;
    type Error = Error;
    fn state_identity(
        &self,
        state: &oi_kit_inference_runtime::PartitionState,
        topology: oi_kit_inference_core::cache::PromptCacheTopology,
    ) -> Result<oi_kit_inference_runtime::ModelStateIdentity, Error> {
        self.statics
            .text()
            .ok_or_else(|| Error::backend("stateless vision owner has no text cache identity"))?
            .state_identity(state, topology)
    }
    fn static_parameter_recipes(
        &self,
        source: &dyn oi_kit_inference_checkpoint::store::CheckpointSource,
    ) -> Result<
        std::collections::BTreeMap<
            String,
            oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
        >,
        String,
    > {
        super::checkpoint::module_source_recipes(&self.config, &self.statics, source)
    }
    fn output_score_kind(
        forward: &Self::ForwardContext,
    ) -> Option<oi_kit_inference_core::refinement::PredictionScoreKind> {
        Some(forward.invocation.scores)
    }
    fn build_unit(
        &self,
        address: oi_kit_inference_runtime::ExecutionUnitAddress,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self::Unit, Error> {
        self.construct_unit(address.group(), address.index(), context)
    }
    fn executes_group(&self, group: usize, forward: &Self::ForwardContext) -> bool {
        group == 2 || ((group == 0 || group == 1) && forward.image_state.is_some())
    }
    fn retained_values<'a>(
        &'a self,
        forward: &'a Self::ForwardContext,
        _: oi_kit_inference_runtime::ExecutionUnitAddress,
    ) -> Self::RetainedContextValues<'a> {
        let mut values = vec![&forward.tokens];
        values.extend(forward.image_initial.iter());
        values.extend(forward.image_output.iter());
        if let Some(image) = &forward.image_state {
            values.extend(image.retained_values());
        }
        if let Some(text) = &forward.text {
            values.extend(text.mask.iter());
        }
        for segment in &forward.segments {
            values.push(&segment.tokens);
            values.extend(segment.projected.iter());
        }
        values.into_iter()
    }
}
impl<B, S, R> oi_kit_inference_runtime::ComponentEquations<B, S> for CompositeKernel<B, R>
where
    R: CompositeResources<B>,
    B: DistributedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: ReadOnlyAttentionCache<B::Tensor>,
{
    fn observation_hooks(&self) -> oi_kit_inference_runtime::inspection::ObservationHookSupport {
        oi_kit_inference_runtime::inspection::ObservationHookSupport::internal(true, true, true)
    }
    fn begin<'a>(
        &mut self,
        input: Self::Input<'a>,
        _: &mut S,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Error> {
        self.prepare(input, context)
    }
    fn begin_observed<'a, O>(
        &mut self,
        input: Self::Input<'a>,
        _: &mut S,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<LayeredForwardState<B::Tensor, Self::ForwardContext>, Error>
    where
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        let forward = self.prepare(input, context)?;
        if let Some(hidden) = &forward.context.image_initial {
            observer.observe("model.vision_tower.ln_pre.output", hidden)?;
        }
        Ok(forward)
    }
    fn begin_group(
        &mut self,
        group: usize,
        initial: &B::Tensor,
        dependencies: &oi_kit_inference_runtime::GroupDependencies<'_, B::Tensor>,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.begin_group_inner(group, initial, dependencies, state, forward, None, context)
    }
    fn complete_group(
        &mut self,
        group: usize,
        hidden: &B::Tensor,
        _: &mut S,
        forward: &mut Self::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        if group == 1 && (self.geometry.is_some() || forward.image_state.is_some()) {
            forward.image_output = Some(hidden.clone());
        }
        let _ = context;
        Ok(hidden.clone())
    }
    fn finish(
        &mut self,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &Self::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.text()?.finish(
            hidden,
            state,
            forward
                .text
                .as_ref()
                .ok_or_else(|| Error::backend("text context is absent"))?,
            context,
        )
    }
    fn finish_observed<
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    >(
        &mut self,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &Self::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error> {
        self.text()?.finish_observed(
            hidden,
            state,
            forward
                .text
                .as_ref()
                .ok_or_else(|| Error::backend("text context is absent"))?,
            context,
            observer,
        )
    }
    fn execute(
        &mut self,
        address: oi_kit_inference_runtime::ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.run_unit(
            address,
            unit,
            hidden,
            state,
            forward,
            None,
            context,
            &mut oi_kit_inference_runtime::NoopObserver,
        )
    }
    fn execute_observed<
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    >(
        &mut self,
        address: oi_kit_inference_runtime::ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error> {
        self.run_unit(
            address, unit, hidden, state, forward, None, context, observer,
        )
    }
}
impl<B, S, R> oi_kit_inference_runtime::ParallelComponentKernel<B, S> for CompositeKernel<B, R>
where
    R: CompositeResources<B>,
    B: DistributedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: ReadOnlyAttentionCache<B::Tensor>,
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
        self.begin_group_inner(
            group,
            initial,
            dependencies,
            state,
            forward,
            Some(parallel),
            context,
        )
    }
    fn finish_parallel(
        &mut self,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &Self::ForwardContext,
        parallel: &B::ParallelContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.text()?.finish_parallel(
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
        if !R::OBSERVED_PARALLEL_READOUT {
            return self.finish_parallel(hidden, state, forward, parallel, context);
        }
        self.text()?.finish_parallel_observed(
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
        self.run_unit(
            address,
            unit,
            hidden,
            state,
            forward,
            Some(parallel),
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
        self.run_unit(
            address,
            unit,
            hidden,
            state,
            forward,
            Some(parallel),
            context,
            observer,
        )
    }
}
impl<B, S> oi_kit_inference_runtime::composite_execution::CompositeComponentKernel<B, S>
    for CompositeKernel<B>
where
    B: DistributedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: ReadOnlyAttentionCache<B::Tensor>,
{
    fn prepared_input<'a>(
        input: PreparedCompositeInput<'a, B::Tensor, Self::InputPartPlan>,
    ) -> Self::Input<'a> {
        input
    }
    fn prepared_view<'a>(
        input: &Self::Input<'a>,
    ) -> Option<
        crate::composite_execution::PreparedCompositeInput<'a, B::Tensor, Self::InputPartPlan>,
    > {
        Some(*input)
    }

    type InputPartPlan = InputPartPlan;
    type PrefillRequest = SingleCompositePrefillRequest<B::Tensor, InputPartPlan>;
    type AdmissionConfig = FamilyConfig;
    fn supports_attention_invocation(
        config: &FamilyConfig,
        invocation: AttentionInvocation,
    ) -> bool {
        if config.is_causal() {
            return invocation == AttentionInvocation::CAUSAL;
        }
        [
            AttentionInvocation::CAUSAL,
            AttentionInvocation::DIFFUSION,
            AttentionInvocation::DRAFT,
        ]
        .contains(&invocation)
    }
    fn supports_chunked_text_prefill() -> bool {
        true
    }
    fn block_refinement_geometry(
        config: &FamilyConfig,
    ) -> Option<
        oi_kit_inference_runtime::generation::refinement::architecture::BlockRefinementGeometry,
    > {
        config.refinement_geometry()
    }
    fn prepare_prefill_request(
        prepared: oi_kit_inference_core::PreparedModelInput<B::Tensor>,
        admitted: AdmittedCompositeInput<InputPartPlan>,
        _: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self::PrefillRequest, Error> {
        SingleCompositePrefillRequest::new(prepared, admitted)
    }
    fn admission_config(&self) -> FamilyConfig {
        self.config.clone()
    }
    fn prepared_prediction_token_ids(
        input: PreparedCompositeInput<'_, B::Tensor, InputPartPlan>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let values = input
            .prepared()
            .parts()
            .iter()
            .zip(input.admitted().parts())
            .map(|(part, plan)| plan.token_ids(part, context))
            .collect::<Result<Vec<_>, _>>()?;
        B::Tensor::concatenate(&values, 1, context)
    }
    fn admit_prepared_input(
        config: &FamilyConfig,
        input: &oi_kit_inference_core::PreparedModelInput<B::Tensor>,
        inspector: &impl oi_kit_inference_core::input::PreparedInputInspector<B::Tensor>,
    ) -> Result<AdmittedCompositeInput<InputPartPlan>, oi_kit_inference_core::CapabilityError> {
        admit_input(config, input, inspector)
    }
    fn prepared_group_invocation(
        &self,
        group: usize,
        input: PreparedCompositeInput<'_, B::Tensor, Self::InputPartPlan>,
        tensor_partitions: usize,
        stage_units: &[std::ops::Range<usize>],
    ) -> Result<crate::composite_execution::CompositeGroupInvocation, String> {
        let adapter_rank = self
            .config
            .draft_parameters()
            .map(|adapter| {
                adapter
                    .layer(0)
                    .map(|declaration| declaration.projection().down.output)
                    .map_err(|error| error.to_string())
            })
            .transpose()?;
        crate::pixtral::composite::invocation(
            &self.config.request_geometry(),
            adapter_rank,
            group,
            input,
            tensor_partitions,
            stage_units,
        )
    }
    fn primary_ingress_collectives_pending(&self, forward: &Self::ForwardContext) -> bool {
        forward.text.is_none()
    }
    fn prepared_primary_ingress_collectives(
        &self,
        input: PreparedCompositeInput<'_, B::Tensor, InputPartPlan>,
        tensor_partitions: usize,
    ) -> Result<Option<Vec<crate::composite_execution::CompositeTensorCollective>>, String> {
        Ok(Some(if tensor_partitions > 1 {
            vec![crate::composite_execution::CompositeTensorCollective::Sum {
                shape: vec![
                    1,
                    i32::try_from(input.admitted().decoder_positions())
                        .map_err(|_| "decoder extent exceeds i32")?,
                    self.config.hidden_size(),
                ],
            }]
        } else {
            vec![]
        }))
    }

    fn partition_boundary_values(
        &self,
        source: usize,
        _: usize,
        schema: &oi_kit_inference_runtime::ResolvedBoundaryWireSchema,
        hidden: &B::Tensor,
        _: &Self::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Option<Vec<oi_kit_inference_runtime::ArchitectureBoundaryValue<B::Tensor>>>, Error>
    {
        encode_image_boundary(source, schema, hidden, context)
    }
    fn accept_partition_boundary(
        &mut self,
        source: usize,
        _: usize,
        _: &oi_kit_inference_runtime::ResolvedBoundaryWireSchema,
        values: Vec<B::Tensor>,
        _: &mut Self::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Option<B::Tensor>, Error> {
        accept_image_boundary(source, values, context)
    }
    fn partition_boundary_schema(
        &self,
        source: usize,
        destination: usize,
        selected: &oi_kit_inference_runtime::ResolvedBoundaryWireSchema,
        batch: i32,
        sequence: i32,
        _: &[crate::composite_execution::CompositeGroupInvocation],
        continuation: Option<(i32, i32)>,
    ) -> Result<Option<oi_kit_inference_runtime::ResolvedBoundaryWireSchema>, Error> {
        resolve_group_boundary(
            &self.config.request_geometry(),
            source,
            destination,
            selected,
            batch,
            sequence,
            continuation,
        )
    }
}
impl<B, S> oi_kit_inference_runtime::composite_execution::ParallelCompositeComponentKernel<B, S>
    for CompositeKernel<B>
where
    B: DistributedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: ReadOnlyAttentionCache<B::Tensor>,
{
}
use crate::pixtral::composite::{
    accept_image_boundary, encode_image_boundary, resolve_group_boundary,
};
/// Exact tower and projector activation wire shapes.
pub fn group_boundary_schema(
    config: &FamilyConfig,
    source: usize,
    destination: usize,
) -> Result<oi_kit_inference_runtime::BoundaryWireSchema, Error> {
    crate::pixtral::composite::group_boundary_schema(
        &config.request_geometry(),
        source,
        destination,
    )
}
impl<B, S, R> oi_kit_inference_runtime::RoutedComponentKernel<B, S> for CompositeKernel<B, R>
where
    R: CompositeResources<B>,
    B: oi_kit_inference_nn::GroupedNeuralBackend + DistributedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: ReadOnlyAttentionCache<B::Tensor>,
{
    fn execute_routed<P>(
        &mut self,
        address: oi_kit_inference_runtime::ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        _: oi_kit_inference_runtime::ExpertPass,
        _: &mut P,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        P: oi_kit_inference_runtime::ParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        self.execute(address, unit, hidden, state, forward, context)
    }
}

impl<B: DistributedNeuralBackend> CompositeKernel<B> {
    /// Materializes declared complete composite resources.
    pub fn from_definition(
        config: FamilyConfig,
        definition: std::sync::Arc<oi_kit_inference_runtime::ComponentDefinition>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Model<B>, Error> {
        let definition = super::definition::select_composite(
            &config,
            definition,
            config.text_declaration().state_layout(),
            None,
        )?;
        let image_embedding = ImageEmbedding::new(&config, context)?;
        let text_definition = super::definition::text_from_composite(&definition)?;
        let text = TextKernel::from_definition(config.clone(), text_definition, context)?
            .into_parts()
            .1;
        let kernel = Self {
            config,
            definition: definition.clone(),
            statics: StaticModules {
                text,
                image_embedding,
            },
            local_layout: None,
            geometry: None,
            backend: std::marker::PhantomData,
        };
        oi_kit_inference_runtime::ComponentAdapter::with_pinned_resources::<B>(definition, kernel)
            .map_err(Error::from)
    }
    /// Materializes declared complete composite resources.
    pub fn from_parallel_definition(
        config: FamilyConfig,
        definition: std::sync::Arc<oi_kit_inference_runtime::ComponentDefinition>,
        layout: oi_kit_inference_runtime::LocalModelLayout,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Model<B>, Error> {
        let geometry = crate::decoder::local_geometry(
            &config,
            config.text_declaration().as_ref(),
            &layout,
            |config, index, layout| {
                config.local_block_config(index, layout).map_err(|e| {
                    oi_kit_inference_runtime::ParallelPlanError::InvalidGroup(e.to_string())
                })
            },
        )
        .map_err(Error::backend)?;
        let definition = super::definition::select_composite(
            &config,
            definition,
            geometry.state_layout(),
            Some(&layout),
        )?;
        let image_embedding = ImageEmbedding::new(&config, context)?;
        let text_definition = super::definition::text_from_composite(&definition)?;
        let text = TextKernel::from_parallel_definition(
            config.clone(),
            text_definition,
            geometry,
            context,
        )?
        .into_parts()
        .1;
        let kernel = Self {
            config,
            definition: definition.clone(),
            statics: StaticModules {
                text,
                image_embedding,
            },
            local_layout: Some(layout),
            geometry: None,
            backend: std::marker::PhantomData,
        };
        oi_kit_inference_runtime::ComponentAdapter::with_pinned_resources::<B>(definition, kernel)
            .map_err(Error::from)
    }
}
