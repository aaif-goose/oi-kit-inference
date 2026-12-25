//! Shared decoder-block sequencing.

use oi_kit_inference_nn::{
    BlockwiseAttentionBackend, CompressedAttentionCache, Error, GroupedNeuralBackend,
    LinearOperator, NeuralBackend, NormalizationOperator, Parameterized, Tensor,
};
use oi_kit_inference_runtime::{
    observe_and_intervene, ActivationObserver, ExpertPass, ParameterProvider,
    ResidentExpertProvider,
};

use super::{
    attention::Attention as MlaMoeAttention,
    moe::{RouteSource, RoutedPlusShared},
    LayerPolicy, MlaMoeArgs,
};
use crate::decoder::ComponentInstrumentation;

/// SwiGLU used by dense-prefix MLA/MoE layers.
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct DenseSwiGlu<B: NeuralBackend> {
    gate: B::Linear,
    up: B::Linear,
    down: B::Linear,
    #[parameter(skip)]
    policy: oi_kit_inference_nn::GatedProductPolicy,
}

impl<B: NeuralBackend> DenseSwiGlu<B> {
    fn new(
        args: &MlaMoeArgs,
        layer: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        let parameters =
            super::specs::dense_parameters(args, &format!("model.layers.{layer}.mlp"))?;
        Ok(Self {
            gate: B::linear(parameters.gate, context)?,
            up: B::linear(parameters.up, context)?,
            down: B::linear(parameters.down, context)?,
            policy: parameters.policy,
        })
    }

    fn forward(
        &mut self,
        input: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.forward_instrumented(input, context, &mut ComponentInstrumentation::disabled())
    }

    fn forward_instrumented(
        &mut self,
        input: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
        instrumentation: &mut ComponentInstrumentation<'_, B::Tensor>,
    ) -> Result<B::Tensor, Error> {
        let write = self.forward_partial_instrumented(input, context, instrumentation)?;
        let write = instrumentation.apply("feed_forward.write", write)?;
        instrumentation.apply("feed_forward.output", write)
    }

    fn forward_partial_instrumented(
        &mut self,
        input: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
        instrumentation: &mut ComponentInstrumentation<'_, B::Tensor>,
    ) -> Result<B::Tensor, Error> {
        let gate = self.gate.forward(input, context)?;
        let up = self.up.forward(input, context)?;
        let activated = B::gated_product(gate, up, self.policy, context)?;
        let activated = instrumentation.apply("feed_forward.units", activated)?;
        instrumentation.project::<B>(
            "feed_forward.write_input",
            &mut self.down,
            &activated,
            None,
            context,
        )
    }
}

fn forward_mla_moe_block<B, C, F>(
    attention: &mut MlaMoeAttention<B>,
    input_norm: &mut B::Normalization,
    post_attention_norm: &mut B::Normalization,
    input: &B::Tensor,
    mask: Option<&B::Tensor>,
    cache: Option<&mut C>,
    context: &<B::Tensor as Tensor>::Context,
    instrumentation: &mut ComponentInstrumentation<'_, B::Tensor>,
    feed_forward: F,
) -> Result<B::Tensor, Error>
where
    B: BlockwiseAttentionBackend,
    C: CompressedAttentionCache<B::Tensor>,
    F: FnOnce(
        &B::Tensor,
        &<B::Tensor as Tensor>::Context,
        &mut ComponentInstrumentation<'_, B::Tensor>,
    ) -> Result<B::Tensor, Error>,
{
    forward_mla_moe_block_reduced(
        attention,
        input_norm,
        post_attention_norm,
        input,
        mask,
        cache,
        context,
        instrumentation,
        |value, _| Ok(value),
        |input, context, instrumentation, _| feed_forward(input, context, instrumentation),
    )
}

fn forward_mla_moe_block_reduced<B, C, F, R>(
    attention: &mut MlaMoeAttention<B>,
    input_norm: &mut B::Normalization,
    post_attention_norm: &mut B::Normalization,
    input: &B::Tensor,
    mask: Option<&B::Tensor>,
    cache: Option<&mut C>,
    context: &<B::Tensor as Tensor>::Context,
    instrumentation: &mut ComponentInstrumentation<'_, B::Tensor>,
    mut reduce: R,
    feed_forward: F,
) -> Result<B::Tensor, Error>
where
    R: FnMut(B::Tensor, &<B::Tensor as Tensor>::Context) -> Result<B::Tensor, Error>,
    B: BlockwiseAttentionBackend,
    C: CompressedAttentionCache<B::Tensor>,
    F: FnOnce(
        &B::Tensor,
        &<B::Tensor as Tensor>::Context,
        &mut ComponentInstrumentation<'_, B::Tensor>,
        &mut R,
    ) -> Result<B::Tensor, Error>,
{
    let normalized = input_norm.forward(input, context)?;
    let normalized = instrumentation.apply("attention.input", normalized)?;
    let attention =
        attention.forward_instrumented(&normalized, mask, cache, context, instrumentation)?;
    let attention = instrumentation.apply("attention.write", reduce(attention, context)?)?;
    // Retain the existing complete MLA-output intervention identity.
    let attention = instrumentation.apply("compressed_attention.output", attention)?;
    let residual = input.add(&attention, context)?;
    let residual = instrumentation.apply("attention.residual", residual)?;
    let normalized = post_attention_norm.forward(&residual, context)?;
    let normalized = instrumentation.apply("feed_forward.input", normalized)?;
    let feed_forward = feed_forward(&normalized, context, instrumentation, &mut reduce)?;
    instrumentation.apply(
        "feed_forward.residual",
        residual.add(&feed_forward, context)?,
    )
}

/// One MLA/MoE decoder block whose validated schedule contains no routed experts.
///
/// Keeping this type separate from [`MlaMoeBlock`] lets ordinary dense MLA/MoE models
/// use the neutral compressed-attention path without imposing grouped or
/// distributed backend capabilities that only sparse layers need.
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct DenseMlaMoeBlock<B: BlockwiseAttentionBackend> {
    /// Multi-head latent attention.
    pub attention: MlaMoeAttention<B>,
    feed_forward: DenseSwiGlu<B>,
    input_norm: B::Normalization,
    post_attention_norm: B::Normalization,
}

impl<B: BlockwiseAttentionBackend> DenseMlaMoeBlock<B> {
    /// Builds one unloaded dense target block from the validated layer schedule.
    pub fn new(
        args: &MlaMoeArgs,
        layer: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        args.validate().map_err(Error::backend)?;
        match args.layer_schedule.get(layer) {
            Some(LayerPolicy::DenseMlp) => {}
            Some(LayerPolicy::SparseMoe) => {
                return Err(Error::backend(format!(
                    "dense MLA/MoE block received routed layer {layer}"
                )));
            }
            None => {
                return Err(Error::backend(format!(
                    "missing MLA/MoE layer policy {layer}"
                )))
            }
        }
        let root = format!("model.layers.{layer}");
        let norm = |field: &str| {
            B::normalization(
                super::specs::normalization_spec(
                    args,
                    &format!("{root}.{field}.weight"),
                    args.hidden_size,
                )?,
                context,
            )
        };
        Ok(Self {
            attention: MlaMoeAttention::new(args, layer, context)?,
            feed_forward: DenseSwiGlu::new(args, layer, context)?,
            input_norm: norm("input_layernorm")?,
            post_attention_norm: norm("post_attention_layernorm")?,
        })
    }

    /// Executes pre-norm MLA and dense SwiGLU residual sequencing.
    pub fn forward<C: CompressedAttentionCache<B::Tensor>>(
        &mut self,
        input: &B::Tensor,
        mask: Option<&B::Tensor>,
        cache: Option<&mut C>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        self.forward_instrumented(
            input,
            mask,
            cache,
            context,
            &mut ComponentInstrumentation::disabled(),
        )
    }

    /// Runs the same compressed-attention and dense-unit boundaries with an
    /// admitted observer. The traversal owns block input/output publication.
    pub fn forward_instrumented<C: CompressedAttentionCache<B::Tensor>>(
        &mut self,
        input: &B::Tensor,
        mask: Option<&B::Tensor>,
        cache: Option<&mut C>,
        context: &<B::Tensor as Tensor>::Context,
        instrumentation: &mut ComponentInstrumentation<'_, B::Tensor>,
    ) -> Result<B::Tensor, Error> {
        let Self {
            attention,
            feed_forward,
            input_norm,
            post_attention_norm,
        } = self;
        forward_mla_moe_block(
            attention,
            input_norm,
            post_attention_norm,
            input,
            mask,
            cache,
            context,
            instrumentation,
            |normalized, context, instrumentation| {
                feed_forward.forward_instrumented(normalized, context, instrumentation)
            },
        )
    }
}

/// Dense-prefix or routed/shared MLA/MoE feed-forward policy.
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub enum MlaMoeFeedForward<B: GroupedNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend>
{
    /// Dense-prefix SwiGLU.
    Dense(DenseSwiGlu<B>),
    /// Routed plus shared experts.
    Routed(RoutedPlusShared<B>),
}

/// One backend-neutral MLA/MoE target or MTP decoder block.
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct MlaMoeBlock<
    B: GroupedNeuralBackend
        + oi_kit_inference_nn::DistributedNeuralBackend
        + BlockwiseAttentionBackend,
> {
    /// Multi-head latent attention.
    pub attention: MlaMoeAttention<B>,
    /// Schedule-selected dense or sparse feed-forward layer.
    pub feed_forward: MlaMoeFeedForward<B>,
    input_norm: B::Normalization,
    post_attention_norm: B::Normalization,
}

impl<
        B: GroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + BlockwiseAttentionBackend,
    > MlaMoeBlock<B>
{
    /// Builds one unloaded target block from the validated layer schedule.
    pub fn new(
        args: &MlaMoeArgs,
        layer: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        let policy = *args
            .layer_schedule
            .get(layer)
            .ok_or_else(|| Error::backend(format!("missing MLA/MoE layer policy {layer}")))?;
        Self::new_with_policy(args, layer, policy, None, context)
    }

    pub(crate) fn new_with_expert_spec(
        args: &MlaMoeArgs,
        layer: usize,
        expert_spec: oi_kit_inference_nn::GroupedGatedProductSpec,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        let policy = *args
            .layer_schedule
            .get(layer)
            .ok_or_else(|| Error::backend(format!("missing MLA/MoE layer policy {layer}")))?;
        if policy != LayerPolicy::SparseMoe {
            return Err(Error::backend(format!(
                "MLA/MoE expert realization names dense layer {layer}"
            )));
        }
        Self::new_with_policy(args, layer, policy, Some(expert_spec), context)
    }

    pub(crate) fn new_prediction(
        args: &MlaMoeArgs,
        layer: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        Self::new_with_policy(args, layer, LayerPolicy::SparseMoe, None, context)
    }

    fn new_with_policy(
        args: &MlaMoeArgs,
        layer: usize,
        policy: LayerPolicy,
        expert_spec: Option<oi_kit_inference_nn::GroupedGatedProductSpec>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        let root = format!("model.layers.{layer}");
        let norm = |field: &str| {
            B::normalization(
                super::specs::normalization_spec(
                    args,
                    &format!("{root}.{field}.weight"),
                    args.hidden_size,
                )?,
                context,
            )
        };
        Ok(Self {
            attention: MlaMoeAttention::new(args, layer, context)?,
            feed_forward: match policy {
                LayerPolicy::DenseMlp => {
                    MlaMoeFeedForward::Dense(DenseSwiGlu::new(args, layer, context)?)
                }
                LayerPolicy::SparseMoe => MlaMoeFeedForward::Routed(RoutedPlusShared::from_spec(
                    layer,
                    super::banks::routed_spec(args, layer, expert_spec)?,
                    context,
                )?),
            },
            input_norm: norm("input_layernorm")?,
            post_attention_norm: norm("post_attention_layernorm")?,
        })
    }

    /// Executes pre-norm attention and feed-forward residual sequencing.
    pub fn forward<C: CompressedAttentionCache<B::Tensor>>(
        &mut self,
        input: &B::Tensor,
        mask: Option<&B::Tensor>,
        cache: Option<&mut C>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let Self {
            attention,
            feed_forward,
            input_norm,
            post_attention_norm,
        } = self;
        forward_mla_moe_block(
            attention,
            input_norm,
            post_attention_norm,
            input,
            mask,
            cache,
            context,
            &mut ComponentInstrumentation::disabled(),
            |normalized, context, _| match feed_forward {
                MlaMoeFeedForward::Dense(mlp) => mlp.forward(normalized, context),
                MlaMoeFeedForward::Routed(moe) => {
                    moe.forward(normalized, RouteSource::Learned, context)
                }
            },
        )
    }

    /// Executes the MLA/MoE block with routed experts supplied by runtime policy.
    pub fn forward_with_provider<C, P>(
        &mut self,
        input: &B::Tensor,
        mask: Option<&B::Tensor>,
        cache: Option<&mut C>,
        pass: ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        C: CompressedAttentionCache<B::Tensor>,
        P: ParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        let normalized = self.input_norm.forward(input, context)?;
        let attention = self.attention.forward(&normalized, mask, cache, context)?;
        let residual = input.add(&attention, context)?;
        let normalized = self.post_attention_norm.forward(&residual, context)?;
        let feed_forward = match &mut self.feed_forward {
            MlaMoeFeedForward::Dense(mlp) => mlp.forward(&normalized, context)?,
            MlaMoeFeedForward::Routed(moe) => moe.forward_with_provider(
                &normalized,
                RouteSource::Learned,
                pass,
                provider,
                context,
            )?,
        };
        residual.add(&feed_forward, context)
    }

    /// Executes a tensor-partitioned MLA/MoE block, reducing partial output
    /// projections before both residual additions.
    pub fn forward_parallel<C, F>(
        &mut self,
        input: &B::Tensor,
        mask: Option<&B::Tensor>,
        cache: Option<&mut C>,
        context: &<B::Tensor as Tensor>::Context,
        mut reduce: F,
    ) -> Result<B::Tensor, Error>
    where
        C: CompressedAttentionCache<B::Tensor>,
        F: FnMut(B::Tensor, &<B::Tensor as Tensor>::Context) -> Result<B::Tensor, Error>,
    {
        let normalized = self.input_norm.forward(input, context)?;
        let attention = reduce(
            self.attention.forward(&normalized, mask, cache, context)?,
            context,
        )?;
        let residual = input.add(&attention, context)?;
        let normalized = self.post_attention_norm.forward(&residual, context)?;
        let feed_forward = match &mut self.feed_forward {
            MlaMoeFeedForward::Dense(mlp) => mlp.forward(&normalized, context)?,
            MlaMoeFeedForward::Routed(moe) => {
                moe.forward(&normalized, RouteSource::Learned, context)?
            }
        };
        residual.add(&reduce(feed_forward, context)?, context)
    }

    /// Observes the ordinary resident TP path. Dense writes are already reduced;
    /// shared sparse writes supply declared additive terms before the fused sum.
    pub fn forward_parallel_observed<C, O, F>(
        &mut self,
        path: &str,
        input: &B::Tensor,
        mask: Option<&B::Tensor>,
        cache: Option<&mut C>,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
        reduce: F,
    ) -> Result<B::Tensor, Error>
    where
        C: CompressedAttentionCache<B::Tensor>,
        O: ActivationObserver<B::Tensor, Error> + ?Sized,
        F: FnMut(B::Tensor, &<B::Tensor as Tensor>::Context) -> Result<B::Tensor, Error>,
    {
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        forward_mla_moe_block_reduced(
            &mut self.attention,
            &mut self.input_norm,
            &mut self.post_attention_norm,
            input,
            mask,
            cache,
            context,
            &mut ComponentInstrumentation::new(path, &mut borrowed),
            reduce,
            |input, context, instrumentation, reduce| match &mut self.feed_forward {
                MlaMoeFeedForward::Dense(mlp) => {
                    let partial =
                        mlp.forward_partial_instrumented(input, context, instrumentation)?;
                    let write =
                        instrumentation.apply("feed_forward.write", reduce(partial, context)?)?;
                    instrumentation.apply("feed_forward.output", write)
                }
                MlaMoeFeedForward::Routed(moe) => {
                    let output = moe.forward_tensor_parallel_resident_observed(
                        &format!("{path}.feed_forward"),
                        input,
                        RouteSource::Learned,
                        ExpertPass::Decode,
                        context,
                        instrumentation
                            .observer()
                            .expect("observed MLA/MoE block retains its observer"),
                        reduce,
                    )?;
                    instrumentation.apply("feed_forward.contribution", output)
                }
            },
        )
    }

    /// Tensor-partitioned MLA/MoE execution with runtime-supplied routed experts.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_parallel_with_provider<C, P, F>(
        &mut self,
        input: &B::Tensor,
        mask: Option<&B::Tensor>,
        cache: Option<&mut C>,
        pass: ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
        mut reduce: F,
    ) -> Result<B::Tensor, Error>
    where
        C: CompressedAttentionCache<B::Tensor>,
        P: oi_kit_inference_runtime::TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display,
        F: FnMut(B::Tensor, &<B::Tensor as Tensor>::Context) -> Result<B::Tensor, Error>,
    {
        let normalized = self.input_norm.forward(input, context)?;
        let attention = reduce(
            self.attention.forward(&normalized, mask, cache, context)?,
            context,
        )?;
        let residual = input.add(&attention, context)?;
        let normalized = self.post_attention_norm.forward(&residual, context)?;
        let feed_forward = match &mut self.feed_forward {
            MlaMoeFeedForward::Dense(mlp) => reduce(mlp.forward(&normalized, context)?, context)?,
            MlaMoeFeedForward::Routed(moe) => moe.forward_tensor_parallel_with_provider(
                &normalized,
                RouteSource::Learned,
                pass,
                provider,
                context,
                &mut reduce,
            )?,
        };
        residual.add(&feed_forward, context)
    }

    /// Provider-aware TP hooks at the actual component boundaries. The shared
    /// branch emits additive write terms; the existing fused reduction supplies
    /// the complete feed-forward output before the residual addition.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_parallel_observed_with_provider<C, P, O, F>(
        &mut self,
        path: &str,
        input: &B::Tensor,
        mask: Option<&B::Tensor>,
        cache: Option<&mut C>,
        pass: ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
        reduce: F,
    ) -> Result<B::Tensor, Error>
    where
        C: CompressedAttentionCache<B::Tensor>,
        P: oi_kit_inference_runtime::TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display,
        O: ActivationObserver<B::Tensor, Error> + ?Sized,
        F: FnMut(B::Tensor, &<B::Tensor as Tensor>::Context) -> Result<B::Tensor, Error>,
    {
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        forward_mla_moe_block_reduced(
            &mut self.attention,
            &mut self.input_norm,
            &mut self.post_attention_norm,
            input,
            mask,
            cache,
            context,
            &mut ComponentInstrumentation::new(path, &mut borrowed),
            reduce,
            |input, context, instrumentation, reduce| match &mut self.feed_forward {
                MlaMoeFeedForward::Dense(mlp) => {
                    let partial =
                        mlp.forward_partial_instrumented(input, context, instrumentation)?;
                    let write =
                        instrumentation.apply("feed_forward.write", reduce(partial, context)?)?;
                    instrumentation.apply("feed_forward.output", write)
                }
                MlaMoeFeedForward::Routed(moe) => {
                    let output = moe.forward_tensor_parallel_with_provider_observed(
                        &format!("{path}.feed_forward"),
                        input,
                        RouteSource::Learned,
                        pass,
                        provider,
                        context,
                        instrumentation
                            .observer()
                            .expect("observed MLA/MoE block retains its observer"),
                        reduce,
                    )?;
                    instrumentation.apply("feed_forward.contribution", output)
                }
            },
        )
    }

    /// Executes the MLA/MoE block with stable MLA, routing, and intervention points.
    pub fn forward_observed<C, O>(
        &mut self,
        path: &str,
        input: &B::Tensor,
        mask: Option<&B::Tensor>,
        cache: Option<&mut C>,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        C: CompressedAttentionCache<B::Tensor>,
        O: ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        let mut provider = ResidentExpertProvider;
        self.forward_observed_with_provider(
            path,
            input,
            mask,
            cache,
            ExpertPass::Decode,
            &mut provider,
            context,
            observer,
        )
    }

    /// Executes the observed MLA/MoE block with runtime-supplied routed experts.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_observed_with_provider<C, O, P>(
        &mut self,
        path: &str,
        input: &B::Tensor,
        mask: Option<&B::Tensor>,
        cache: Option<&mut C>,
        pass: ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        C: CompressedAttentionCache<B::Tensor>,
        O: ActivationObserver<B::Tensor, Error> + ?Sized,
        P: ParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        let input = observe_and_intervene(observer, &format!("{path}.input"), input)?;
        let output = self.forward_internal_observed_with_provider(
            path, &input, mask, cache, pass, provider, context, observer,
        )?;
        observe_and_intervene(observer, &format!("{path}.output"), &output)
    }

    /// Internal hooks; the traversal owns the unit input and output observations.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_internal_observed_with_provider<C, O, P>(
        &mut self,
        path: &str,
        input: &B::Tensor,
        mask: Option<&B::Tensor>,
        cache: Option<&mut C>,
        pass: ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        C: CompressedAttentionCache<B::Tensor>,
        O: ActivationObserver<B::Tensor, Error> + ?Sized,
        P: ParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        forward_mla_moe_block(
            &mut self.attention,
            &mut self.input_norm,
            &mut self.post_attention_norm,
            input,
            mask,
            cache,
            context,
            &mut ComponentInstrumentation::new(path, &mut borrowed),
            |normalized, context, instrumentation| match &mut self.feed_forward {
                MlaMoeFeedForward::Dense(mlp) => {
                    mlp.forward_instrumented(normalized, context, instrumentation)
                }
                MlaMoeFeedForward::Routed(moe) => {
                    let output = moe.forward_with_provider_observed(
                        &format!("{path}.feed_forward"),
                        normalized,
                        RouteSource::Learned,
                        pass,
                        provider,
                        context,
                        instrumentation
                            .observer()
                            .expect("observed MLA/MoE block retains its observer"),
                    )?;
                    instrumentation.apply("feed_forward.contribution", output)
                }
            },
        )
    }
}
