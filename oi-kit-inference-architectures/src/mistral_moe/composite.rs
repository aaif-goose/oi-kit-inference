//! Pixtral image groups feeding a causal latent-attention decoder.
use crate::{
    composite_execution::{PreparedCompositeInput, SingleCompositePrefillRequest},
    decoder::TARGET_EXECUTION_GROUP,
    latent_moe::{
        mla_moe::{self, MlaMoeKernel},
        mtp::EmbeddedInput,
        MlaMoeArgs,
    },
    media_plan::AdmittedCompositeInput,
    pixtral::{
        self,
        composite::assemble_embeddings,
        input::{self, InputPartPlan},
        vision::{ImageEmbedding, ImageLayer, ImageProjector},
    },
};
use oi_kit_inference_core::decoding::AttentionInvocation;
use oi_kit_inference_nn::{
    BlockwiseAttentionBackend, CompressedAttentionCache, DistributedNeuralBackend, Error,
    GroupedNeuralBackend, Parameterized, Tensor,
};
use oi_kit_inference_runtime::{
    ArchitectureParameterDescription, ArchitectureStatePartitionPlan,
    ArchitectureStatePartitionRule, ComponentDefinition, ComponentEquations, ComponentKernel,
    ComponentPinnedResources, ComponentUnit, ExecutionUnitAddress, LayerRuntimeState,
    LayeredForwardState, ParameterProvider, RoutedComponentKernel,
};
use std::sync::Arc;
pub(crate) trait Backend:
    DistributedNeuralBackend + GroupedNeuralBackend + BlockwiseAttentionBackend
{
}
impl<B: DistributedNeuralBackend + GroupedNeuralBackend + BlockwiseAttentionBackend> Backend for B {}
type ForwardContext<T> = pixtral::composite::ForwardContext<T, mla_moe::ForwardContext<T>>;
fn image(config: &MlaMoeArgs) -> Result<&pixtral::ImageConfig, Error> {
    config
        .image
        .as_ref()
        .ok_or_else(|| Error::backend("missing Pixtral declaration"))
}
pub(crate) fn geometry(config: &MlaMoeArgs) -> input::Geometry<'_> {
    input::Geometry {
        vision: config.image.as_ref().map(|i| &i.vision),
        spatial_merge_size: config.image.as_ref().map_or(1, |i| i.spatial_merge_size),
        hidden: config.hidden_size,
        causal: true,
        vocab: config.vocab_size as usize,
        layers: config.num_hidden_layers as usize,
        identity: &config.model_type,
    }
}
pub(crate) fn parameters(
    config: &MlaMoeArgs,
) -> Result<ArchitectureParameterDescription, oi_kit_inference_runtime::ParallelPlanError> {
    pixtral::parallel::composite_parameter_description(
        config.image.as_ref().ok_or_else(|| {
            oi_kit_inference_runtime::ParallelPlanError::InvalidGroup("missing Pixtral".into())
        })?,
        crate::latent_moe::parallel::mla_moe_parameters(config)?,
        TARGET_EXECUTION_GROUP,
    )
}
pub(crate) fn definition(config: &MlaMoeArgs) -> Result<ComponentDefinition, Error> {
    let parameters = parameters(config).map_err(Error::invalid_input_source)?;
    let layout = parameters.unit_layout();
    let units = (0..layout.len())
        .map(|ordinal| {
            let address = layout.address(ordinal).expect("declared invocation");
            let index = address.index();
            match address.group() {
                0 => ComponentUnit {
                    path: format!("model.vision_tower.transformer.layers.{index}"),
                    state: 0..0,
                },
                1 => ComponentUnit {
                    path: "model.multi_modal_projector".into(),
                    state: 0..0,
                },
                _ => ComponentUnit {
                    path: format!("model.layers.{index}"),
                    state: index..index + 1,
                },
            }
        })
        .collect();
    ComponentDefinition::new(
        "mistral_moe",
        parameters,
        units,
        (0..3).map(pixtral::parallel::group_transport).collect(),
        TARGET_EXECUTION_GROUP,
        vec![],
        mla_moe::state_layout(config)?,
        ArchitectureStatePartitionPlan::new([ArchitectureStatePartitionRule::group_units(
            2,
            0..config.num_hidden_layers as usize,
        )]),
    )
    .map_err(Error::from)
}
#[derive(Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub(crate) struct StaticModules<B: Backend> {
    text: MlaMoeKernel<B>,
    image_embedding: Option<ImageEmbedding<B>>,
}
pub(crate) struct CompositeKernel<B: Backend> {
    statics: StaticModules<B>,
    layout: Option<oi_kit_inference_runtime::LocalModelLayout>,
}
impl<B: Backend> CompositeKernel<B> {
    pub(crate) fn new(
        args: MlaMoeArgs,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        let image_embedding = ImageEmbedding::new(image(&args)?, context)?;
        let text_definition = Arc::new(mla_moe::component_definition(&args, None)?);
        let text = MlaMoeKernel::from_definition(args, text_definition, context)?;
        Ok(Self {
            statics: StaticModules {
                text,
                image_embedding: Some(image_embedding),
            },
            layout: None,
        })
    }
    pub(crate) fn from_partition(
        args: MlaMoeArgs,
        definition: Arc<ComponentDefinition>,
        partition: &oi_kit_inference_runtime::ArchitecturePartition<
            crate::latent_moe::parallel::MlaMoeLocalGeometry,
            mla_moe::TargetBoundarySchema,
        >,
        layout: oi_kit_inference_runtime::LocalModelLayout,
        plan: crate::ExpertRealizationPlan<oi_kit_inference_nn::GroupedGatedProductSpec>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<
        oi_kit_inference_runtime::ComponentAdapter<
            Arc<ComponentDefinition>,
            Self,
            oi_kit_inference_runtime::KernelParameterModules,
        >,
        Error,
    > {
        let selection = definition.select_partition(partition)?;
        let image_embedding = partition
            .ownership()
            .owns_static_role("vision_embedding")
            .then(|| ImageEmbedding::new(image(&args)?, context))
            .transpose()?;
        let local = partition.local_geometry().clone();
        let text_definition = Arc::new(mla_moe::component_definition(&args, Some(&local))?);
        let mut text = MlaMoeKernel::materialize(
            args,
            text_definition,
            Some(local),
            |_| Ok(Some(selection)),
            context,
        )?;
        text.install_expert_realization(plan);
        let kernel = Self {
            statics: StaticModules {
                text,
                image_embedding,
            },
            layout: Some(layout),
        };
        oi_kit_inference_runtime::ComponentAdapter::with_partition_resources::<B, _, _>(
            definition, kernel, partition,
        )
        .map_err(Error::from)
    }
    fn prepare(
        &mut self,
        input: PreparedCompositeInput<'_, B::Tensor, InputPartPlan>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<LayeredForwardState<B::Tensor, ForwardContext<B::Tensor>>, Error> {
        let args = self.statics.text.args();
        pixtral::composite::prepare::<B, _>(
            image(args)?,
            args.hidden_size,
            self.statics.image_embedding.as_mut(),
            input,
            context,
        )
    }
}
/// Each bounded unit contains exactly one image or text residual block.
#[derive(Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub(crate) enum Unit<B: Backend> {
    /// Independently materialized Pixtral block.
    Vision(ImageLayer<B>),
    /// Independent learned image merger and spatial projector.
    Projector(ImageProjector<B>),
    /// Latent decoder block.
    Text(mla_moe::Unit<B>),
}

impl<B: Backend> ComponentPinnedResources<B> for CompositeKernel<B> {
    type Modules = StaticModules<B>;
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
        self.statics.text.visit_pinned(visitor)?;
        if let Some(embedding) = self.statics.image_embedding.as_ref() {
            visitor.visit("vision_embedding", embedding)?;
        }
        Ok(())
    }
    fn visit_pinned_mut<V: oi_kit_inference_runtime::StaticParameterVisitorMut<B>>(
        &mut self,
        visitor: &mut V,
    ) -> Result<(), V::Error> {
        self.statics.text.visit_pinned_mut(visitor)?;
        if let Some(embedding) = self.statics.image_embedding.as_mut() {
            visitor.visit_mut("vision_embedding", embedding)?;
        }
        Ok(())
    }
}
impl<B: Backend> ComponentKernel<B> for CompositeKernel<B> {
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
        self.statics.text.state_identity(state, topology)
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
        let config = image(self.statics.text.args())?;
        Ok(match address.group() {
            0 => Unit::Vision(match &self.layout {
                Some(layout) => {
                    ImageLayer::new_parallel(&config.vision, address.index(), layout, context)?
                }
                None => ImageLayer::new(&config.vision, address.index(), context)?,
            }),
            1 => Unit::Projector(ImageProjector::new(config, context)?),
            2 => Unit::Text(
                self.statics
                    .text
                    .construct_unit(0, address.index(), context)?,
            ),
            _ => return Err(Error::backend("invalid Mistral group")),
        })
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
            values.extend(
                self.statics.text.retained_values(
                    text,
                    self.statics
                        .text
                        .definition()
                        .unit_address(0, 0)
                        .expect("target layer"),
                ),
            );
        }
        for segment in &forward.segments {
            values.push(&segment.tokens);
            values.extend(segment.projected.iter());
        }
        values.into_iter()
    }
}

impl<B: Backend, S> ComponentEquations<B, S> for CompositeKernel<B>
where
    S: LayerRuntimeState<B>,
    S::LayerState: CompressedAttentionCache<B::Tensor>,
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
        match group {
            0 => Ok(forward.image_initial.as_ref().unwrap_or(initial).clone()),
            1 => Ok(dependencies.get(0).unwrap_or(initial).clone()),
            2 => {
                if let Some(output) = dependencies.get(1) {
                    forward.image_output = Some(output.clone());
                }

                let prepared = self.statics.text.begin(
                    EmbeddedInput::Target {
                        tokens: &forward.tokens,
                        mask: None,
                    },
                    state,
                    context,
                )?;
                let hidden = assemble_embeddings(forward, &prepared.hidden, context)?;
                forward.text = Some(prepared.context);
                Ok(hidden)
            }
            _ => Err(Error::backend("invalid Mistral group")),
        }
    }
    fn complete_group(
        &mut self,
        group: usize,
        hidden: &B::Tensor,
        _: &mut S,
        forward: &mut Self::ForwardContext,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        if group == 1 && (self.layout.is_some() || forward.image_state.is_some()) {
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
        self.statics.text.finish(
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
        self.statics.text.finish_observed(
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
        self.execute_routed(
            address,
            unit,
            hidden,
            state,
            forward,
            oi_kit_inference_runtime::ExpertPass::Decode,
            &mut oi_kit_inference_runtime::ResidentExpertProvider,
            context,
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
        self.execute_routed_observed(
            address,
            unit,
            hidden,
            state,
            forward,
            oi_kit_inference_runtime::ExpertPass::Decode,
            &mut oi_kit_inference_runtime::ResidentExpertProvider,
            context,
            observer,
        )
    }
}
impl<B, S> RoutedComponentKernel<B, S> for CompositeKernel<B>
where
    B: GroupedNeuralBackend
        + oi_kit_inference_nn::DistributedNeuralBackend
        + BlockwiseAttentionBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: CompressedAttentionCache<B::Tensor>,
{
    fn routed_unit_observations(&self) -> bool {
        true
    }
    fn routed_sparse_observations(&self) -> bool {
        true
    }
    fn execute_routed<P>(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        pass: oi_kit_inference_runtime::ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Self::Error>
    where
        P: ParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        self.execute_routed_observed(
            address,
            unit,
            hidden,
            state,
            forward,
            pass,
            provider,
            context,
            &mut oi_kit_inference_runtime::NoopObserver,
        )
    }
    fn execute_routed_observed<P, O>(
        &mut self,
        address: ExecutionUnitAddress,
        unit: &mut Self::Unit,
        hidden: &B::Tensor,
        state: &mut S,
        forward: &mut Self::ForwardContext,
        pass: oi_kit_inference_runtime::ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Self::Error>
    where
        P: ParameterProvider<B>,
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
                None,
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

            (2, Unit::Text(layer)) => self.statics.text.forward_unit_observed_with_provider(
                0,
                index,
                layer,
                hidden,
                state,
                forward
                    .text
                    .as_mut()
                    .ok_or_else(|| Error::backend("missing decoder context"))?,
                pass,
                provider,
                context,
                observer,
            ),
            _ => Err(Error::backend("invalid Mistral execution unit")),
        }
    }
}
impl<B, S> oi_kit_inference_runtime::composite_execution::CompositeComponentKernel<B, S>
    for CompositeKernel<B>
where
    B: Backend,
    S: LayerRuntimeState<B>,
    S::LayerState: CompressedAttentionCache<B::Tensor>,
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
    type AdmissionConfig = MlaMoeArgs;

    fn supports_attention_invocation(_: &MlaMoeArgs, invocation: AttentionInvocation) -> bool {
        invocation == AttentionInvocation::CAUSAL
    }
    fn supports_chunked_text_prefill() -> bool {
        true
    }
    fn prepare_prefill_request(
        prepared: oi_kit_inference_core::PreparedModelInput<B::Tensor>,
        admitted: AdmittedCompositeInput<InputPartPlan>,
        _: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self::PrefillRequest, Error> {
        SingleCompositePrefillRequest::new(prepared, admitted)
    }
    fn admission_config(&self) -> MlaMoeArgs {
        self.statics.text.args().clone()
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
        config: &MlaMoeArgs,
        input: &oi_kit_inference_core::PreparedModelInput<B::Tensor>,
        inspector: &impl oi_kit_inference_core::input::PreparedInputInspector<B::Tensor>,
    ) -> Result<AdmittedCompositeInput<InputPartPlan>, oi_kit_inference_core::CapabilityError> {
        input::admit_input(&geometry(config), input, inspector)
    }
    fn prepared_group_invocation(
        &self,
        group: usize,
        input: PreparedCompositeInput<'_, B::Tensor, Self::InputPartPlan>,
        tensor_partitions: usize,
        stage_units: &[std::ops::Range<usize>],
    ) -> Result<crate::composite_execution::CompositeGroupInvocation, String> {
        pixtral::composite::invocation(
            &geometry(self.statics.text.args()),
            None,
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
                    self.statics.text.args().hidden_size,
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
        pixtral::composite::encode_image_boundary(source, schema, hidden, context)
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
        pixtral::composite::accept_image_boundary(source, values, context)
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
        pixtral::composite::resolve_group_boundary(
            &geometry(self.statics.text.args()),
            source,
            destination,
            selected,
            batch,
            sequence,
            continuation,
        )
    }
}

mod parallel;
