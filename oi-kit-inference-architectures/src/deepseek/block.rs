//! Shared decoder-block sequencing.

use oi_kit_inference_nn::{
    Error, GroupedNeuralBackend, HyperConnection, HyperNeuralBackend, NormalizationOperator,
    Parameter, Parameterized, PoolingAttentionCache, Tensor,
};
use oi_kit_inference_runtime::{
    ActivationObserver, ExpertPass, ParameterProvider, ResidentExpertProvider,
};

use super::{
    attention::v4::Attention as V4Attention,
    moe::{RouteSource, RoutedPlusShared},
    V4Args,
};
use crate::decoder::ComponentInstrumentation;

pub use crate::latent_moe::block::*;
/// One V4 hyper-connected decoder block with scheduled local/compressed
/// attention and shared routed-expert execution.
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct V4Block<B>
where
    B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend + GroupedNeuralBackend,
{
    /// Scheduled V4 attention operator.
    pub attention: V4Attention<B>,
    /// Learned or token-selected routed plus shared experts.
    pub feed_forward: RoutedPlusShared<B>,
    attention_norm: B::Normalization,
    feed_forward_norm: B::Normalization,
    attention_connection: HyperConnection<B>,
    feed_forward_connection: HyperConnection<B>,
    token_experts: Option<Parameter<B::Tensor>>,
    #[parameter(skip)]
    normalization_epsilon: f32,
}

impl<B> V4Block<B>
where
    B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend + GroupedNeuralBackend,
{
    /// Builds one unloaded target block, including its optional token-to-expert
    /// table for hash-routed prefix layers.
    pub fn new(
        args: &V4Args,
        layer: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        Self::new_at(args, layer, &format!("layers.{layer}"), None, context)
    }

    pub(crate) fn new_with_expert_spec(
        args: &V4Args,
        layer: usize,
        expert_spec: oi_kit_inference_nn::GroupedGatedProductSpec,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        Self::new_at(
            args,
            layer,
            &format!("layers.{layer}"),
            Some(expert_spec),
            context,
        )
    }

    /// Builds one appended DSpark block from the canonical prediction root.
    pub fn new_dspark(
        args: &V4Args,
        layer: usize,
        depth: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        Self::new_at(args, layer, &format!("mtp.{depth}"), None, context)
    }

    pub(crate) fn new_at(
        args: &V4Args,
        layer: usize,
        root: &str,
        expert_spec: Option<oi_kit_inference_nn::GroupedGatedProductSpec>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        args.validate().map_err(Error::backend)?;
        let total = usize::try_from(args.num_hidden_layers + args.num_nextn_predict_layers)
            .map_err(Error::backend)?;
        if layer >= total {
            return Err(Error::backend(format!("V4 layer {layer} is out of range")));
        }
        let [attention_norm, feed_forward_norm] =
            super::v4_specs::block_normalizations(args, root)?;
        let hyper = super::v4_specs::hyper_block_spec(args, root)?;
        let moe = super::v4_specs::moe_spec(args, layer, &format!("{root}.ffn"), expert_spec)?;
        Ok(Self {
            attention: V4Attention::new_at(args, layer, &format!("{root}.attn"), context)?,
            feed_forward: RoutedPlusShared::from_spec(layer, moe.routed, context)?,
            attention_norm: B::normalization(attention_norm, context)?,
            feed_forward_norm: B::normalization(feed_forward_norm, context)?,
            attention_connection: HyperConnection::new(hyper.attention, context)?,
            feed_forward_connection: HyperConnection::new(hyper.feed_forward, context)?,
            token_experts: moe
                .token_table
                .map(|spec| {
                    let shape = spec.shape();
                    Parameter::unloaded_i32(spec.parameter, &shape, context)
                })
                .transpose()?,
            normalization_epsilon: args.rms_norm_eps,
        })
    }

    /// The common serial/parallel/provider driver. Coefficients are existing
    /// mechanism outputs; disabled instrumentation creates no diagnostic views.
    #[allow(clippy::too_many_arguments)]
    fn forward_cycle<C, R, F>(
        &mut self,
        input: &B::Tensor,
        input_ids: &B::Tensor,
        mask: Option<&B::Tensor>,
        cache: Option<&mut C>,
        context: &<B::Tensor as Tensor>::Context,
        instrumentation: &mut ComponentInstrumentation<'_, B::Tensor>,
        mut reduce: R,
        feed_forward: F,
    ) -> Result<B::Tensor, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        R: FnMut(B::Tensor, &<B::Tensor as Tensor>::Context) -> Result<B::Tensor, Error>,
        F: FnOnce(
            &mut RoutedPlusShared<B>,
            &B::Tensor,
            RouteSource<'_, B::Tensor>,
            &<B::Tensor as Tensor>::Context,
            &mut R,
            &mut ComponentInstrumentation<'_, B::Tensor>,
        ) -> Result<B::Tensor, Error>,
    {
        let attention_state =
            self.attention_connection
                .collapse(input, self.normalization_epsilon, context)?;
        let collapsed = observe_v4_collapse(instrumentation, "hyper.attention", &attention_state)?;
        let normalized = self.attention_norm.forward(
            collapsed.as_ref().unwrap_or(&attention_state.collapsed),
            context,
        )?;
        let normalized = instrumentation.apply("compressed_attention.input", normalized)?;
        let attention = instrumentation.with_scope("compressed_attention", |instrumentation| {
            self.attention
                .forward_instrumented(&normalized, mask, cache, context, instrumentation)
        })?;
        let attention = reduce(attention, context)?;
        let attention = instrumentation.apply("compressed_attention.output", attention)?;
        let hidden =
            self.attention_connection
                .expand(&attention, input, &attention_state, context)?;
        let hidden = instrumentation.apply("hyper.attention.streams", hidden)?;

        let feed_forward_state =
            self.feed_forward_connection
                .collapse(&hidden, self.normalization_epsilon, context)?;
        let collapsed =
            observe_v4_collapse(instrumentation, "hyper.feed_forward", &feed_forward_state)?;
        let normalized = self.feed_forward_norm.forward(
            collapsed.as_ref().unwrap_or(&feed_forward_state.collapsed),
            context,
        )?;
        let normalized = instrumentation.apply("feed_forward.input", normalized)?;
        let selected = self
            .token_experts
            .as_ref()
            .map(|table| {
                table
                    .as_ref()
                    .take_axis(&input_ids.reshape(&[-1], context)?, 0, context)
            })
            .transpose()?;
        if let Some(selected) = &selected {
            instrumentation.observe("routing.selected_indexes", selected)?;
        }
        let source = selected
            .as_ref()
            .map_or(RouteSource::Learned, RouteSource::Selected);
        let feed_forward = feed_forward(
            &mut self.feed_forward,
            &normalized,
            source,
            context,
            &mut reduce,
            instrumentation,
        )?;
        let feed_forward = instrumentation.apply("feed_forward.contribution", feed_forward)?;
        self.feed_forward_connection
            .expand(&feed_forward, &hidden, &feed_forward_state, context)
    }

    /// Executes both V4 hyper-connection residual cycles.
    pub fn forward<C: PoolingAttentionCache<B::Tensor>>(
        &mut self,
        input: &B::Tensor,
        input_ids: &B::Tensor,
        mask: Option<&B::Tensor>,
        cache: Option<&mut C>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let mut provider = ResidentExpertProvider;
        self.forward_with_provider(
            input,
            input_ids,
            mask,
            cache,
            ExpertPass::Decode,
            &mut provider,
            context,
        )
    }

    /// Executes the V4 block with routed experts supplied by runtime policy.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_provider<C, P>(
        &mut self,
        input: &B::Tensor,
        input_ids: &B::Tensor,
        mask: Option<&B::Tensor>,
        cache: Option<&mut C>,
        pass: ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        P: ParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        self.forward_cycle(
            input,
            input_ids,
            mask,
            cache,
            context,
            &mut ComponentInstrumentation::disabled(),
            |value, _| Ok(value),
            |feed_forward, normalized, source, context, _, _| {
                feed_forward.forward_with_provider(normalized, source, pass, provider, context)
            },
        )
    }

    /// Executes a tensor-partitioned V4 block, reducing the partial attention
    /// and feed-forward projections before each hyper-connection expansion.
    pub fn forward_parallel<C, F>(
        &mut self,
        input: &B::Tensor,
        input_ids: &B::Tensor,
        mask: Option<&B::Tensor>,
        cache: Option<&mut C>,
        context: &<B::Tensor as Tensor>::Context,
        reduce: F,
    ) -> Result<B::Tensor, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        F: FnMut(B::Tensor, &<B::Tensor as Tensor>::Context) -> Result<B::Tensor, Error>,
    {
        self.forward_cycle(
            input,
            input_ids,
            mask,
            cache,
            context,
            &mut ComponentInstrumentation::disabled(),
            reduce,
            |feed_forward, normalized, source, context, reduce, _| {
                reduce(feed_forward.forward(normalized, source, context)?, context)
            },
        )
    }

    /// Tensor-partitioned V4 execution with runtime-supplied routed experts.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_parallel_with_provider<C, P, F>(
        &mut self,
        input: &B::Tensor,
        input_ids: &B::Tensor,
        mask: Option<&B::Tensor>,
        cache: Option<&mut C>,
        pass: ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
        reduce: F,
    ) -> Result<B::Tensor, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        P: oi_kit_inference_runtime::TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display,
        F: FnMut(B::Tensor, &<B::Tensor as Tensor>::Context) -> Result<B::Tensor, Error>,
    {
        self.forward_cycle(
            input,
            input_ids,
            mask,
            cache,
            context,
            &mut ComponentInstrumentation::disabled(),
            reduce,
            |feed_forward, normalized, source, context, reduce, _| {
                feed_forward.forward_tensor_parallel_with_provider(
                    normalized, source, pass, provider, context, reduce,
                )
            },
        )
    }

    /// Observes resident tensor-parallel units before the ordinary fused
    /// expert/shared reduction and records complete hyper-stream expansions.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_parallel_observed<C, O, F>(
        &mut self,
        path: &str,
        input: &B::Tensor,
        input_ids: &B::Tensor,
        mask: Option<&B::Tensor>,
        cache: Option<&mut C>,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
        reduce: F,
    ) -> Result<B::Tensor, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        O: ActivationObserver<B::Tensor, Error> + ?Sized,
        F: FnMut(B::Tensor, &<B::Tensor as Tensor>::Context) -> Result<B::Tensor, Error>,
    {
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        let mut instrumentation = ComponentInstrumentation::new(path, &mut borrowed);
        let input = instrumentation.apply("input", input.clone())?;
        let output = self.forward_cycle(
            &input,
            input_ids,
            mask,
            cache,
            context,
            &mut instrumentation,
            reduce,
            |feed_forward, normalized, source, context, reduce, instrumentation| {
                feed_forward.forward_tensor_parallel_resident_observed(
                    &format!("{path}.feed_forward"),
                    normalized,
                    source,
                    ExpertPass::Decode,
                    context,
                    instrumentation.observer().expect("observed V4 block"),
                    reduce,
                )
            },
        )?;
        instrumentation.apply("output", output)
    }

    /// The same component boundaries with runtime-supplied tensor-parallel banks.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_parallel_observed_with_provider<C, O, P, F>(
        &mut self,
        path: &str,
        input: &B::Tensor,
        input_ids: &B::Tensor,
        mask: Option<&B::Tensor>,
        cache: Option<&mut C>,
        pass: ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
        reduce: F,
    ) -> Result<B::Tensor, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        O: ActivationObserver<B::Tensor, Error> + ?Sized,
        P: oi_kit_inference_runtime::TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display,
        F: FnMut(B::Tensor, &<B::Tensor as Tensor>::Context) -> Result<B::Tensor, Error>,
    {
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        let mut instrumentation = ComponentInstrumentation::new(path, &mut borrowed);
        let input = instrumentation.apply("input", input.clone())?;
        let output = self.forward_cycle(
            &input,
            input_ids,
            mask,
            cache,
            context,
            &mut instrumentation,
            reduce,
            |feed_forward, normalized, source, context, reduce, instrumentation| {
                feed_forward.forward_tensor_parallel_with_provider_observed(
                    &format!("{path}.feed_forward"),
                    normalized,
                    source,
                    pass,
                    provider,
                    context,
                    instrumentation.observer().expect("observed V4 block"),
                    reduce,
                )
            },
        )?;
        instrumentation.apply("output", output)
    }

    /// Projects one target capture into this block's attention cache without
    /// advancing its residual or feed-forward path.
    ///
    /// Fused block drafters use this to commit accepted target context before
    /// proposing the next block with ordinary local-attention execution.
    pub fn prefill_attention_cache<C: PoolingAttentionCache<B::Tensor>>(
        &mut self,
        input: &B::Tensor,
        cache: &mut C,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<(), Error> {
        self.prefill_attention_cache_instrumented(
            input,
            cache,
            context,
            &mut ComponentInstrumentation::disabled(),
        )
    }

    /// Observes only the inputs that actually affect a context-cache update.
    /// The context is already normalized by the shared encoder.
    pub fn prefill_attention_cache_observed<C: PoolingAttentionCache<B::Tensor>>(
        &mut self,
        path: &str,
        input: &B::Tensor,
        cache: &mut C,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut dyn ActivationObserver<B::Tensor, Error>,
    ) -> Result<(), Error> {
        self.prefill_attention_cache_instrumented(
            input,
            cache,
            context,
            &mut ComponentInstrumentation::new(path, observer),
        )
    }

    fn prefill_attention_cache_instrumented<C: PoolingAttentionCache<B::Tensor>>(
        &mut self,
        input: &B::Tensor,
        cache: &mut C,
        context: &<B::Tensor as Tensor>::Context,
        instrumentation: &mut ComponentInstrumentation<'_, B::Tensor>,
    ) -> Result<(), Error> {
        let effective = if instrumentation.enabled() {
            Some(instrumentation.apply("input", input.clone())?)
        } else {
            None
        };
        self.attention.append_context(
            effective.as_ref().unwrap_or(input),
            cache,
            context,
            instrumentation,
        )
    }

    /// Executes the V4 block with stable compressed-attention,
    /// hyper-connection, routing, and output observation points.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_observed<C, O>(
        &mut self,
        path: &str,
        input: &B::Tensor,
        input_ids: &B::Tensor,
        mask: Option<&B::Tensor>,
        cache: Option<&mut C>,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        O: ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        let mut provider = ResidentExpertProvider;
        self.forward_observed_with_provider(
            path,
            input,
            input_ids,
            mask,
            cache,
            ExpertPass::Decode,
            &mut provider,
            context,
            observer,
        )
    }

    /// Executes the observed V4 block with runtime-supplied routed experts.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_observed_with_provider<C, O, P>(
        &mut self,
        path: &str,
        input: &B::Tensor,
        input_ids: &B::Tensor,
        mask: Option<&B::Tensor>,
        cache: Option<&mut C>,
        pass: ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<B::Tensor, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        O: ActivationObserver<B::Tensor, Error> + ?Sized,
        P: ParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        let mut instrumentation = ComponentInstrumentation::new(path, &mut borrowed);
        let input = instrumentation.apply("input", input.clone())?;
        let output = self.forward_cycle(
            &input,
            input_ids,
            mask,
            cache,
            context,
            &mut instrumentation,
            |value, _| Ok(value),
            |feed_forward, normalized, source, context, _, instrumentation| {
                feed_forward.forward_with_provider_observed(
                    &format!("{path}.feed_forward"),
                    normalized,
                    source,
                    pass,
                    provider,
                    context,
                    instrumentation.observer().expect("observed V4 block"),
                )
            },
        )?;
        instrumentation.apply("output", output)
    }
}

fn observe_v4_collapse<T: Tensor>(
    instrumentation: &mut ComponentInstrumentation<'_, T>,
    scope: &str,
    state: &oi_kit_inference_nn::HyperConnectionState<T>,
) -> Result<Option<T>, Error> {
    if !instrumentation.enabled() {
        return Ok(None);
    }
    instrumentation.with_scope(scope, |instrumentation| {
        instrumentation.observe("pre", &state.pre)?;
        instrumentation.observe("post", &state.post)?;
        instrumentation.observe("combination", &state.combination)?;
        instrumentation
            .apply("collapsed", state.collapsed.clone())
            .map(Some)
    })
}
