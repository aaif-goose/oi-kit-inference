//! Embedded prediction layers shared by target capture and speculative draft
//! execution.

use oi_kit_inference_nn::{
    BlockwiseAttentionBackend, CompressedAttentionCache, EmbeddingOperator, Error,
    GroupedNeuralBackend, NormalizationOperator, Parameterized, Tensor,
};
use oi_kit_inference_runtime::{ExpertPass, ParameterProvider};

use crate::decoder::ComponentInstrumentation;

use super::{block::MlaMoeBlock, MlaMoeArgs};

/// Borrowed input selecting target execution or one embedded prediction depth.
pub enum EmbeddedInput<'a, T> {
    /// Execute all target layers and retain their final hidden capture.
    Target {
        /// Token ids shaped `[batch, sequence]`.
        tokens: &'a T,
        /// Optional caller-prepared target attention mask.
        mask: Option<&'a T>,
    },
    /// Execute exactly one appended prediction group from a target capture.
    Draft {
        /// Token ids embedded for the proposed position.
        tokens: &'a T,
        /// Target or prior prediction hidden state.
        hidden: &'a T,
        /// Zero-based embedded prediction depth.
        depth: usize,
    },
    /// Commit target captures into every DSpark draft-layer attention cache.
    DsparkContext {
        /// Concatenated target captures in configured layer order.
        captures: &'a T,
    },
    /// Execute one fused DSpark proposal block with greedy Markov transitions.
    DsparkProposal {
        /// One anchor token shaped `[batch, 1]`.
        anchor: &'a T,
        /// Number of positions in the proposed block.
        capacity: usize,
    },
}

impl<'a, T> EmbeddedInput<'a, T> {
    /// Creates target-model input.
    pub const fn target(tokens: &'a T, mask: Option<&'a T>) -> Self {
        Self::Target { tokens, mask }
    }

    /// Creates one embedded prediction input.
    pub const fn draft(tokens: &'a T, hidden: &'a T, depth: usize) -> Self {
        Self::Draft {
            tokens,
            hidden,
            depth,
        }
    }

    /// Creates a DSpark context-commit input.
    pub const fn dspark_context(captures: &'a T) -> Self {
        Self::DsparkContext { captures }
    }

    /// Creates a fused DSpark block-proposal input.
    pub const fn dspark_proposal(anchor: &'a T, capacity: usize) -> Self {
        Self::DsparkProposal { anchor, capacity }
    }
}

/// Execution selection retained in a forward context.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum ForwardMode {
    /// Target layers execute and prediction groups are bypassed.
    Target,
    /// Exactly one zero-based prediction depth executes.
    Draft(usize),
    /// Populate every DSpark draft attention cache from target captures.
    DsparkContext,
    /// Run every DSpark draft block over an anchor/noise proposal tensor.
    DsparkProposal,
}

/// Small allocation-free iterator over request-local tensors retained through
/// one layered submission.
pub struct RetainedValues<'a, T> {
    values: [Option<&'a T>; 6],
    next: usize,
    extras: Option<std::slice::Iter<'a, Option<T>>>,
}

impl<'a, T> RetainedValues<'a, T> {
    /// Creates an iterator from the fixed forward-value slots.
    pub const fn new(values: [Option<&'a T>; 6]) -> Self {
        Self {
            values,
            next: 0,
            extras: None,
        }
    }

    /// Appends a borrowed set of optional capture tensors.
    pub fn with_extras(mut self, extras: &'a [Option<T>]) -> Self {
        self.extras = Some(extras.iter());
        self
    }
}

impl<'a, T> Iterator for RetainedValues<'a, T> {
    type Item = &'a T;

    fn next(&mut self) -> Option<Self::Item> {
        while self.next < self.values.len() {
            let value = self.values[self.next];
            self.next += 1;
            if value.is_some() {
                return value;
            }
        }
        self.extras
            .as_mut()
            .and_then(|extras| extras.find_map(Option::as_ref))
    }
}

/// One embedded prediction result retained by the speculative runtime.
#[derive(Debug, Clone)]
pub struct PredictionOutput<T> {
    /// Vocabulary logits for the proposed position.
    pub logits: T,
    /// Hidden state passed to the next prediction depth.
    pub hidden: T,
    /// Token tensor that conditioned this prediction.
    pub tokens: T,
}

/// One MLA/MoE embedded prediction layer.
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct MlaMoePredictionLayer<
    B: GroupedNeuralBackend
        + oi_kit_inference_nn::DistributedNeuralBackend
        + BlockwiseAttentionBackend,
> {
    token_embedding: Option<B::Embedding>,
    embedding_norm: B::Normalization,
    hidden_norm: B::Normalization,
    fusion: B::Linear,
    pub(crate) decoder: MlaMoeBlock<B>,
    output_norm: B::Normalization,
    output_head: B::Linear,
}

impl<
        B: GroupedNeuralBackend
            + oi_kit_inference_nn::DistributedNeuralBackend
            + BlockwiseAttentionBackend,
    > MlaMoePredictionLayer<B>
{
    /// Builds one unloaded MLA/MoE prediction depth.
    pub fn new(
        args: &MlaMoeArgs,
        depth: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        let count = usize::try_from(args.num_nextn_predict_layers).map_err(Error::backend)?;
        if depth >= count {
            return Err(Error::backend(format!(
                "MLA/MoE prediction depth {depth} is outside {count} layers"
            )));
        }
        let global = usize::try_from(args.num_hidden_layers).map_err(Error::backend)? + depth;
        let root = format!("model.layers.{global}");
        let spec = super::specs::prediction_spec(args, &root)?;
        Ok(Self {
            token_embedding: spec
                .token_embedding
                .map(|embedding| B::embedding(embedding, context))
                .transpose()?,
            embedding_norm: B::normalization(spec.embedding_norm, context)?,
            hidden_norm: B::normalization(spec.hidden_norm, context)?,
            fusion: B::linear(spec.fusion, context)?,
            decoder: MlaMoeBlock::new_prediction(args, global, context)?,
            output_norm: B::normalization(spec.output_norm, context)?,
            output_head: B::linear(spec.output, context)?,
        })
    }

    /// Executes one prediction depth over the target capture and current token
    /// embedding.
    pub fn forward<C: CompressedAttentionCache<B::Tensor>>(
        &mut self,
        hidden: &B::Tensor,
        embedded: Option<&B::Tensor>,
        tokens: &B::Tensor,
        cache: &mut C,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<PredictionOutput<B::Tensor>, Error> {
        self.forward_with_decoder(
            hidden,
            embedded,
            tokens,
            context,
            &mut ComponentInstrumentation::disabled(),
            |decoder, fused, context, _| decoder.forward(fused, None, Some(cache), context),
        )
    }

    /// Executes one MLA/MoE prediction depth with runtime-supplied routed experts.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_provider<C, P>(
        &mut self,
        hidden: &B::Tensor,
        embedded: Option<&B::Tensor>,
        tokens: &B::Tensor,
        cache: &mut C,
        pass: ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<PredictionOutput<B::Tensor>, Error>
    where
        C: CompressedAttentionCache<B::Tensor>,
        P: ParameterProvider<B>,
        P::Error: std::fmt::Display,
    {
        self.forward_with_decoder(
            hidden,
            embedded,
            tokens,
            context,
            &mut ComponentInstrumentation::disabled(),
            |decoder, fused, context, _| {
                decoder.forward_with_provider(fused, None, Some(cache), pass, provider, context)
            },
        )
    }

    /// Executes a tensor-partitioned MLA/MoE prediction block while retaining its
    /// checkpoint-owned replicated prediction head.
    pub fn forward_parallel<C, F>(
        &mut self,
        hidden: &B::Tensor,
        embedded: Option<&B::Tensor>,
        tokens: &B::Tensor,
        cache: &mut C,
        context: &<B::Tensor as Tensor>::Context,
        reduce: F,
    ) -> Result<PredictionOutput<B::Tensor>, Error>
    where
        C: CompressedAttentionCache<B::Tensor>,
        F: FnMut(B::Tensor, &<B::Tensor as Tensor>::Context) -> Result<B::Tensor, Error>,
    {
        self.forward_with_decoder(
            hidden,
            embedded,
            tokens,
            context,
            &mut ComponentInstrumentation::disabled(),
            |decoder, fused, context, _| {
                decoder.forward_parallel(fused, None, Some(cache), context, reduce)
            },
        )
    }

    /// Tensor-partitioned MLA/MoE prediction with runtime-supplied experts.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_parallel_with_provider<C, P, F>(
        &mut self,
        hidden: &B::Tensor,
        embedded: Option<&B::Tensor>,
        tokens: &B::Tensor,
        cache: &mut C,
        pass: ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
        reduce: F,
    ) -> Result<PredictionOutput<B::Tensor>, Error>
    where
        C: CompressedAttentionCache<B::Tensor>,
        P: oi_kit_inference_runtime::TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display,
        F: FnMut(B::Tensor, &<B::Tensor as Tensor>::Context) -> Result<B::Tensor, Error>,
    {
        self.forward_with_decoder(
            hidden,
            embedded,
            tokens,
            context,
            &mut ComponentInstrumentation::disabled(),
            |decoder, fused, context, _| {
                decoder.forward_parallel_with_provider(
                    fused,
                    None,
                    Some(cache),
                    pass,
                    provider,
                    context,
                    reduce,
                )
            },
        )
    }

    /// Observes actual prediction fusion, decoder and head values. The caller
    /// supplies the canonical unit path and owns speculative phase attribution.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_observed_with_provider<C, P, O>(
        &mut self,
        path: &str,
        hidden: &B::Tensor,
        embedded: Option<&B::Tensor>,
        tokens: &B::Tensor,
        cache: &mut C,
        pass: ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
    ) -> Result<PredictionOutput<B::Tensor>, Error>
    where
        C: CompressedAttentionCache<B::Tensor>,
        P: ParameterProvider<B>,
        P::Error: std::fmt::Display,
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
    {
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        self.forward_with_decoder(
            hidden,
            embedded,
            tokens,
            context,
            &mut ComponentInstrumentation::new(path, &mut borrowed),
            |decoder, fused, context, instrumentation| {
                decoder.forward_internal_observed_with_provider(
                    path,
                    fused,
                    None,
                    Some(cache),
                    pass,
                    provider,
                    context,
                    instrumentation
                        .observer()
                        .expect("observed prediction retains observer"),
                )
            },
        )
    }

    /// Observes the existing resident TP decoder with a replicated prediction head.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_parallel_observed<C, O, F>(
        &mut self,
        path: &str,
        hidden: &B::Tensor,
        embedded: Option<&B::Tensor>,
        tokens: &B::Tensor,
        cache: &mut C,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
        reduce: F,
    ) -> Result<PredictionOutput<B::Tensor>, Error>
    where
        C: CompressedAttentionCache<B::Tensor>,
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
        F: FnMut(B::Tensor, &<B::Tensor as Tensor>::Context) -> Result<B::Tensor, Error>,
    {
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        self.forward_with_decoder(
            hidden,
            embedded,
            tokens,
            context,
            &mut ComponentInstrumentation::new(path, &mut borrowed),
            |decoder, fused, context, instrumentation| {
                decoder.forward_parallel_observed(
                    path,
                    fused,
                    None,
                    Some(cache),
                    context,
                    instrumentation
                        .observer()
                        .expect("observed prediction retains observer"),
                    reduce,
                )
            },
        )
    }

    /// Provider-aware TP prediction hooks reuse the target block's ordinary
    /// reductions and routed expert observations.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_parallel_observed_with_provider<C, P, O, F>(
        &mut self,
        path: &str,
        hidden: &B::Tensor,
        embedded: Option<&B::Tensor>,
        tokens: &B::Tensor,
        cache: &mut C,
        pass: ExpertPass,
        provider: &mut P,
        context: &<B::Tensor as Tensor>::Context,
        observer: &mut O,
        reduce: F,
    ) -> Result<PredictionOutput<B::Tensor>, Error>
    where
        C: CompressedAttentionCache<B::Tensor>,
        P: oi_kit_inference_runtime::TensorParallelParameterProvider<B>,
        P::Error: std::fmt::Display,
        O: oi_kit_inference_runtime::ActivationObserver<B::Tensor, Error> + ?Sized,
        F: FnMut(B::Tensor, &<B::Tensor as Tensor>::Context) -> Result<B::Tensor, Error>,
    {
        let mut borrowed = oi_kit_inference_runtime::BorrowedActivationObserver(observer);
        self.forward_with_decoder(
            hidden,
            embedded,
            tokens,
            context,
            &mut ComponentInstrumentation::new(path, &mut borrowed),
            |decoder, fused, context, instrumentation| {
                decoder.forward_parallel_observed_with_provider(
                    path,
                    fused,
                    None,
                    Some(cache),
                    pass,
                    provider,
                    context,
                    instrumentation
                        .observer()
                        .expect("observed prediction retains observer"),
                    reduce,
                )
            },
        )
    }

    fn forward_with_decoder<F>(
        &mut self,
        hidden: &B::Tensor,
        embedded: Option<&B::Tensor>,
        tokens: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
        instrumentation: &mut ComponentInstrumentation<'_, B::Tensor>,
        decoder: F,
    ) -> Result<PredictionOutput<B::Tensor>, Error>
    where
        F: FnOnce(
            &mut MlaMoeBlock<B>,
            &B::Tensor,
            &<B::Tensor as Tensor>::Context,
            &mut ComponentInstrumentation<'_, B::Tensor>,
        ) -> Result<B::Tensor, Error>,
    {
        // Inputs are already shifted by one token, including the first
        // prefill pair. GLM looks them up in the predictor's own table.
        let prediction_input = if let Some(table) = &mut self.token_embedding {
            table.forward(tokens, context)?
        } else {
            embedded
                .cloned()
                .ok_or_else(|| Error::backend("predictor requires the shared target embedding"))?
        };
        let embedded = instrumentation.apply(
            "prediction.embedding.normalized",
            self.embedding_norm.forward(&prediction_input, context)?,
        )?;
        let hidden = instrumentation.apply(
            "prediction.hidden.normalized",
            self.hidden_norm.forward(hidden, context)?,
        )?;
        let fused = B::Tensor::concatenate(&[embedded, hidden], -1, context)?;
        let fused = instrumentation.project::<B>(
            "prediction.fusion.input",
            &mut self.fusion,
            &fused,
            None,
            context,
        )?;
        let fused = instrumentation.apply("prediction.fusion.output", fused)?;
        let hidden = decoder(&mut self.decoder, &fused, context, instrumentation)?;
        let hidden = instrumentation.apply("prediction.readout.residual", hidden)?;
        let normalized = instrumentation.apply(
            "prediction.readout.normalized",
            self.output_norm.forward(&hidden, context)?,
        )?;
        let logits = instrumentation.project::<B>(
            "prediction.readout.projection_input",
            &mut self.output_head,
            &normalized,
            None,
            context,
        )?;
        let logits = instrumentation.apply("prediction.readout.linear", logits)?;
        Ok(PredictionOutput {
            logits,
            hidden: if self.token_embedding.is_some() {
                normalized
            } else {
                hidden
            },
            tokens: tokens.clone(),
        })
    }
}
