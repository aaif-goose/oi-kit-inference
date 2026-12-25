//! Embedded prediction layers shared by target capture and speculative draft
//! execution.

use oi_kit_inference_nn::{
    Error, GroupedNeuralBackend, HyperHead, HyperNeuralBackend, LinearOperator,
    NormalizationOperator, Parameterized, PoolingAttentionCache, Tensor,
};
use oi_kit_inference_runtime::{ExpertPass, ParameterProvider};

use crate::decoder::ComponentInstrumentation;

use super::{block::V4Block, V4Args};
pub use crate::latent_moe::mtp::*;
#[derive(Debug, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub(crate) struct V4PredictionVocabulary<B: HyperNeuralBackend> {
    pub embedding: B::Embedding,
    pub head: B::Linear,
}

impl<B: HyperNeuralBackend> Clone for V4PredictionVocabulary<B> {
    fn clone(&self) -> Self {
        Self {
            embedding: self.embedding.clone(),
            head: self.head.clone(),
        }
    }
}

/// One V4 embedded prediction layer reusing the ordinary local-attention mHC
/// decoder block.
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct V4PredictionLayer<B>
where
    B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend + GroupedNeuralBackend,
{
    pub(crate) vocabulary: Option<V4PredictionVocabulary<B>>,
    embedding_projection: B::Linear,
    hidden_projection: B::Linear,
    embedding_norm: B::Normalization,
    hidden_norm: B::Normalization,
    pub(crate) decoder: V4Block<B>,
    output_norm: B::Normalization,
    hyper_head: HyperHead<B>,
}

impl<B> V4PredictionLayer<B>
where
    B: HyperNeuralBackend + oi_kit_inference_nn::DistributedNeuralBackend + GroupedNeuralBackend,
{
    /// Builds one unloaded V4 prediction depth.
    pub fn new(
        args: &V4Args,
        depth: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        if args.dspark.is_some() {
            return Err(Error::backend(
                "fused DSpark checkpoints do not expose sequential V4 prediction layers",
            ));
        }
        let count = usize::try_from(args.num_nextn_predict_layers).map_err(Error::backend)?;
        if depth >= count {
            return Err(Error::backend(format!(
                "V4 prediction depth {depth} is outside {count} layers"
            )));
        }
        let global = usize::try_from(args.num_hidden_layers).map_err(Error::backend)? + depth;
        let root = format!("mtp.{depth}");
        let spec = super::v4_specs::prediction_spec(args, &root)?;
        Ok(Self {
            vocabulary: spec
                .vocabulary
                .map(|(embedding, head)| -> Result<_, Error> {
                    Ok(V4PredictionVocabulary {
                        embedding: B::embedding(embedding, context)?,
                        head: B::linear(head, context)?,
                    })
                })
                .transpose()?,
            embedding_projection: B::linear(spec.embedding_projection, context)?,
            hidden_projection: B::linear(spec.hidden_projection, context)?,
            embedding_norm: B::normalization(spec.embedding_norm, context)?,
            hidden_norm: B::normalization(spec.hidden_norm, context)?,
            decoder: V4Block::new_at(args, global, &root, None, context)?,
            output_norm: B::normalization(spec.output_norm, context)?,
            hyper_head: HyperHead::new(spec.hyper_head, context)?,
        })
    }

    /// Executes one V4 prediction depth using the target model's shared
    /// vocabulary head.
    pub fn forward<C: PoolingAttentionCache<B::Tensor>>(
        &mut self,
        hidden: &B::Tensor,
        embedded: &B::Tensor,
        tokens: &B::Tensor,
        cache: &mut C,
        output_head: &mut B::Linear,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<PredictionOutput<B::Tensor>, Error> {
        self.forward_with_execution(
            hidden,
            embedded,
            tokens,
            context,
            &mut ComponentInstrumentation::disabled(),
            |decoder, fused, context, _| decoder.forward(fused, tokens, None, Some(cache), context),
            |normalized, context, _| output_head.forward(normalized, context),
        )
    }

    /// Executes one V4 prediction depth with runtime-supplied routed experts.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_provider<C, P>(
        &mut self,
        hidden: &B::Tensor,
        embedded: &B::Tensor,
        tokens: &B::Tensor,
        cache: &mut C,
        output_head: &mut B::Linear,
        pass: ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<PredictionOutput<B::Tensor>, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        P: ParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        self.forward_with_execution(
            hidden,
            embedded,
            tokens,
            context,
            &mut ComponentInstrumentation::disabled(),
            |decoder, fused, context, _| {
                decoder.forward_with_provider(
                    fused,
                    tokens,
                    None,
                    Some(cache),
                    pass,
                    provider,
                    context,
                )
            },
            |normalized, context, _| output_head.forward(normalized, context),
        )
    }

    /// Executes a tensor-partitioned sequential predictor and delegates the
    /// vocabulary projection to the distributed composition.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_parallel<C, R, H>(
        &mut self,
        hidden: &B::Tensor,
        embedded: &B::Tensor,
        tokens: &B::Tensor,
        cache: &mut C,
        context: &<B::Tensor as Tensor>::Context,
        reduce: R,
        mut project: H,
    ) -> Result<PredictionOutput<B::Tensor>, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        R: FnMut(B::Tensor, &<B::Tensor as Tensor>::Context) -> Result<B::Tensor, Error>,
        H: FnMut(&B::Tensor, &<B::Tensor as Tensor>::Context) -> Result<B::Tensor, Error>,
    {
        self.forward_with_execution(
            hidden,
            embedded,
            tokens,
            context,
            &mut ComponentInstrumentation::disabled(),
            |decoder, fused, context, _| {
                decoder.forward_parallel(fused, tokens, None, Some(cache), context, reduce)
            },
            |normalized, context, _| project(normalized, context),
        )
    }

    /// Tensor-partitioned sequential predictor with supplied routed experts.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_parallel_with_provider<C, P, R, H>(
        &mut self,
        hidden: &B::Tensor,
        embedded: &B::Tensor,
        tokens: &B::Tensor,
        cache: &mut C,
        pass: ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
        reduce: R,
        mut project: H,
    ) -> Result<PredictionOutput<B::Tensor>, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        P: oi_kit_inference_runtime::TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display,
        R: FnMut(B::Tensor, &<B::Tensor as Tensor>::Context) -> Result<B::Tensor, Error>,
        H: FnMut(&B::Tensor, &<B::Tensor as Tensor>::Context) -> Result<B::Tensor, Error>,
    {
        self.forward_with_execution(
            hidden,
            embedded,
            tokens,
            context,
            &mut ComponentInstrumentation::disabled(),
            |decoder, fused, context, _| {
                decoder.forward_parallel_with_provider(
                    fused,
                    tokens,
                    None,
                    Some(cache),
                    pass,
                    provider,
                    context,
                    reduce,
                )
            },
            |normalized, context, _| project(normalized, context),
        )
    }
    /// Observes the separate prediction projections, decoder streams and actual head input.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_observed<C, O>(
        &mut self,
        path: &str,
        hidden: &B::Tensor,
        embedded: &B::Tensor,
        tokens: &B::Tensor,
        cache: &mut C,
        output_head: &mut B::Linear,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<PredictionOutput<B::Tensor>, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        self.forward_with_execution(
            hidden,
            embedded,
            tokens,
            context,
            &mut ComponentInstrumentation::new(path, &mut borrowed),
            |decoder, fused, context, instrumentation| {
                decoder.forward_observed(
                    &format!("{path}.decoder"),
                    fused,
                    tokens,
                    None,
                    Some(cache),
                    context,
                    instrumentation.observer().expect("observed V4 prediction"),
                )
            },
            |normalized, context, instrumentation| {
                instrumentation.project::<B>(
                    "projection_input",
                    output_head,
                    normalized,
                    None,
                    context,
                )
            },
        )
    }

    /// Observes the separate prediction projections, decoder streams and actual head input.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_observed_with_provider<C, O, P>(
        &mut self,
        path: &str,
        hidden: &B::Tensor,
        embedded: &B::Tensor,
        tokens: &B::Tensor,
        cache: &mut C,
        output_head: &mut B::Linear,
        pass: ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<PredictionOutput<B::Tensor>, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
        P: ParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        self.forward_with_execution(
            hidden,
            embedded,
            tokens,
            context,
            &mut ComponentInstrumentation::new(path, &mut borrowed),
            |decoder, fused, context, instrumentation| {
                decoder.forward_observed_with_provider(
                    &format!("{path}.decoder"),
                    fused,
                    tokens,
                    None,
                    Some(cache),
                    pass,
                    provider,
                    context,
                    instrumentation.observer().expect("observed V4 prediction"),
                )
            },
            |normalized, context, instrumentation| {
                instrumentation.project::<B>(
                    "projection_input",
                    output_head,
                    normalized,
                    None,
                    context,
                )
            },
        )
    }

    /// Observes the separate prediction projections, decoder streams and actual head input.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_parallel_observed<C, O, R>(
        &mut self,
        path: &str,
        hidden: &B::Tensor,
        embedded: &B::Tensor,
        tokens: &B::Tensor,
        cache: &mut C,
        output_head: &mut B::Linear,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
        reduce: R,
    ) -> Result<PredictionOutput<B::Tensor>, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
        R: FnMut(B::Tensor, &<B::Tensor as Tensor>::Context) -> Result<B::Tensor, Error>,
    {
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        self.forward_with_execution(
            hidden,
            embedded,
            tokens,
            context,
            &mut ComponentInstrumentation::new(path, &mut borrowed),
            |decoder, fused, context, instrumentation| {
                decoder.forward_parallel_observed(
                    &format!("{path}.decoder"),
                    fused,
                    tokens,
                    None,
                    Some(cache),
                    context,
                    instrumentation.observer().expect("observed V4 prediction"),
                    reduce,
                )
            },
            |normalized, context, instrumentation| match parallel {
                Some(parallel) => instrumentation.project_vocabulary::<B>(
                    "projection_input",
                    output_head,
                    normalized,
                    parallel,
                    context,
                ),
                None => instrumentation.project::<B>(
                    "projection_input",
                    output_head,
                    normalized,
                    None,
                    context,
                ),
            },
        )
    }

    /// Observes the separate prediction projections, decoder streams and actual head input.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_parallel_observed_with_provider<C, O, P, R>(
        &mut self,
        path: &str,
        hidden: &B::Tensor,
        embedded: &B::Tensor,
        tokens: &B::Tensor,
        cache: &mut C,
        output_head: &mut B::Linear,
        pass: ExpertPass,
        provider: &mut P,
        parallel: Option<&B::ParallelContext>,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
        reduce: R,
    ) -> Result<PredictionOutput<B::Tensor>, Error>
    where
        C: PoolingAttentionCache<B::Tensor>,
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
        P: oi_kit_inference_runtime::TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display,
        R: FnMut(B::Tensor, &<B::Tensor as Tensor>::Context) -> Result<B::Tensor, Error>,
    {
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        self.forward_with_execution(
            hidden,
            embedded,
            tokens,
            context,
            &mut ComponentInstrumentation::new(path, &mut borrowed),
            |decoder, fused, context, instrumentation| {
                decoder.forward_parallel_observed_with_provider(
                    &format!("{path}.decoder"),
                    fused,
                    tokens,
                    None,
                    Some(cache),
                    pass,
                    provider,
                    context,
                    instrumentation.observer().expect("observed V4 prediction"),
                    reduce,
                )
            },
            |normalized, context, instrumentation| match parallel {
                Some(parallel) => instrumentation.project_vocabulary::<B>(
                    "projection_input",
                    output_head,
                    normalized,
                    parallel,
                    context,
                ),
                None => instrumentation.project::<B>(
                    "projection_input",
                    output_head,
                    normalized,
                    None,
                    context,
                ),
            },
        )
    }

    fn forward_with_execution<D, H>(
        &mut self,
        hidden: &B::Tensor,
        embedded: &B::Tensor,
        tokens: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
        instrumentation: &mut ComponentInstrumentation<'_, B::Tensor>,
        execute: D,
        project: H,
    ) -> Result<PredictionOutput<B::Tensor>, Error>
    where
        D: FnOnce(
            &mut V4Block<B>,
            &B::Tensor,
            &<B::Tensor as Tensor>::Context,
            &mut ComponentInstrumentation<'_, B::Tensor>,
        ) -> Result<B::Tensor, Error>,
        H: FnOnce(
            &B::Tensor,
            &<B::Tensor as Tensor>::Context,
            &mut ComponentInstrumentation<'_, B::Tensor>,
        ) -> Result<B::Tensor, Error>,
    {
        let effective_input = if instrumentation.enabled() {
            Some(instrumentation.apply("input", hidden.clone())?)
        } else {
            None
        };
        let hidden = effective_input.as_ref().unwrap_or(hidden);
        instrumentation.observe("capture", hidden)?;
        instrumentation.observe("prediction.embedding", embedded)?;
        instrumentation.observe("prediction.hidden", hidden)?;
        let embedded = instrumentation.apply(
            "prediction.embedding.normalized",
            self.embedding_norm.forward(embedded, context)?,
        )?;
        let hidden = instrumentation.apply(
            "prediction.hidden.normalized",
            self.hidden_norm.forward(hidden, context)?,
        )?;
        let embedded = instrumentation.project::<B>(
            "prediction.embedding.projection_input",
            &mut self.embedding_projection,
            &embedded,
            None,
            context,
        )?;
        let embedded = instrumentation
            .apply("prediction.embedding.projected", embedded)?
            .expand_dims(2, context)?
            .broadcast_to(hidden.shape(), context)?;
        let hidden = instrumentation.project::<B>(
            "prediction.hidden.projection_input",
            &mut self.hidden_projection,
            &hidden,
            None,
            context,
        )?;
        let hidden = instrumentation.apply("prediction.hidden.projected", hidden)?;
        let fused =
            instrumentation.apply("prediction.fusion.output", embedded.add(&hidden, context)?)?;
        let hidden = execute(&mut self.decoder, &fused, context, instrumentation)?;
        let logits = instrumentation.with_scope("prediction.readout", |instrumentation| {
            let effective = if instrumentation.enabled() {
                Some(instrumentation.apply("streams", hidden.clone())?)
            } else {
                None
            };
            let collapsed = instrumentation.collapse_streams::<B>(
                "stream_coefficients",
                &mut self.hyper_head,
                effective.as_ref().unwrap_or(&hidden),
                context,
            )?;
            let normalized =
                instrumentation.normalize_readout(&collapsed, &mut self.output_norm, context)?;
            let logits = project(&normalized, context, instrumentation)?;
            instrumentation.apply("linear", logits)
        })?;
        Ok(PredictionOutput {
            logits,
            hidden: instrumentation.apply("output", hidden)?,
            tokens: tokens.clone(),
        })
    }
}
