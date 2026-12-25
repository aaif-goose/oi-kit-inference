//! Multi-head latent attention with fused or absorbed key/value projections.

use oi_kit_inference_nn::{
    AttentionArithmetic, AttentionMask, AttentionRequest, BlockwiseAttentionBackend,
    BlockwiseAttentionSpec, CompressedAttentionCache, CompressedAttentionState, Error, Index,
    LinearOperator, LowRankProjection, NormalizationOperator, Parameterized, RotaryOperator,
    RotaryPosition, Tensor,
};

use crate::{decoder::ComponentInstrumentation, latent_moe::MlaMoeArgs};

use crate::decoder::StaticFp8Scales;
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "T")]
struct AttentionScales<T: Tensor> {
    q_a: StaticFp8Scales<T>,
    q_b: StaticFp8Scales<T>,
    kv_a: StaticFp8Scales<T>,
    kv_b: StaticFp8Scales<T>,
    output: StaticFp8Scales<T>,
}

/// Direct or normalized low-rank query projection.
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub enum QueryProjection<B: BlockwiseAttentionBackend> {
    /// Published checkpoints without query LoRA.
    Direct(B::Linear),
    /// Published checkpoints with query LoRA.
    LowRank(LowRankProjection<B>),
}

impl<B: BlockwiseAttentionBackend> QueryProjection<B> {
    fn forward(
        &mut self,
        scales: Option<&AttentionScales<B::Tensor>>,
        input: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
        instrumentation: &mut ComponentInstrumentation<'_, B::Tensor>,
    ) -> Result<B::Tensor, Error> {
        match self {
            Self::Direct(projection) => projection.forward(input, context),
            Self::LowRank(projection) => {
                if let Some(scales) = scales {
                    let first = projection
                        .first
                        .as_mut()
                        .ok_or_else(|| Error::backend("missing scaled query projection"))?;
                    let rank = scales.q_a.project(first, input, context)?;
                    let normalized = projection.normalization.forward(&rank, context)?;
                    let observed = instrumentation.apply("attention.query.latent", normalized)?;
                    return scales
                        .q_b
                        .project(&mut projection.second, &observed, context);
                }
                projection.forward_with_normalized_rank(input, context, |rank, _| {
                    instrumentation.apply("attention.query.latent", rank)
                })
            }
        }
    }
}

/// Projection on either side of the attention sum. Absorbed banks retain
/// their packed rows and project each query head into the common cache space.
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
enum LatentProjection<B: BlockwiseAttentionBackend> {
    Reconstruct(B::Linear),
    Absorbed { query: B::Linear, value: B::Linear },
}

impl<B: BlockwiseAttentionBackend> LatentProjection<B> {
    fn keys_values(
        &mut self,
        scales: Option<&StaticFp8Scales<B::Tensor>>,
        latent: &B::Tensor,
        rotary: &B::Tensor,
        heads: i32,
        nope: i32,
        value_dimensions: i32,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<(B::Tensor, B::Tensor), Error> {
        match self {
            Self::Absorbed { .. } => {
                let key = B::Tensor::concatenate(&[latent.clone(), rotary.clone()], -1, context)?;
                Ok((
                    key.expand_dims(1, context)?,
                    latent.expand_dims(1, context)?,
                ))
            }
            Self::Reconstruct(kv) => {
                let projected = match scales {
                    Some(scale) => scale.project(kv, latent, context)?,
                    None => kv.forward(latent, context)?,
                }
                .reshape(
                    &[latent.dim(0), latent.dim(1), heads, nope + value_dimensions],
                    context,
                )?;
                let key = slice_last(&projected, 0, nope, context)?;
                let value = slice_last(&projected, nope, nope + value_dimensions, context)?;
                let rotary = rotary.expand_dims(2, context)?;
                let rotary = B::Tensor::concatenate(
                    &vec![rotary; usize::try_from(heads).map_err(Error::backend)?],
                    2,
                    context,
                )?;
                let key = B::Tensor::concatenate(&[key, rotary], -1, context)?;
                Ok((
                    key.transpose_axes(&[0, 2, 1, 3], context)?,
                    value.transpose_axes(&[0, 2, 1, 3], context)?,
                ))
            }
        }
    }

    fn output(
        &mut self,
        attended: B::Tensor,
        heads: i32,
        width: i32,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let attended = match self {
            Self::Reconstruct(_) => attended,
            Self::Absorbed { value, .. } => oi_kit_inference_nn::project_group_diagonal(
                value, &attended, heads, width, context, None,
            )?,
        };
        let shape = [attended.dim(0), attended.dim(2), heads * width];
        attended
            .transpose_axes(&[0, 2, 1, 3], context)?
            .reshape(&shape, context)
    }
}

/// MLA with a head-independent latent and rotary cache.
#[derive(Debug, Clone, Parameterized)]
#[parameterized(tensor = "B::Tensor")]
pub struct Attention<B: BlockwiseAttentionBackend> {
    #[parameter(skip)]
    heads: i32,
    #[parameter(skip)]
    nope: i32,
    #[parameter(skip)]
    rope_dimensions: i32,
    #[parameter(skip)]
    value_dimensions: i32,
    #[parameter(skip)]
    latent_dimensions: i32,
    #[parameter(skip)]
    scale: f32,
    #[parameter(skip)]
    query_scaling: Option<crate::decoder::PositionQueryScaling>,
    #[parameter(skip)]
    arithmetic: AttentionArithmetic,
    scales: Option<Box<AttentionScales<B::Tensor>>>,
    query: QueryProjection<B>,
    kv_a: B::Linear,
    kv_norm: B::Normalization,
    kv_b: LatentProjection<B>,
    output: B::Linear,
    rotary: B::Rotary,
}

impl<B: BlockwiseAttentionBackend> Attention<B> {
    /// Builds one unloaded target or MTP MLA layer under its canonical global
    /// parameter root.
    pub fn new(
        args: &MlaMoeArgs,
        layer: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        args.validate().map_err(Error::backend)?;
        let spec = super::specs::attention_spec(args, &format!("model.layers.{layer}.self_attn"))?;
        let scales = if args.static_fp8 {
            let [qa, qb, ka, kb, o, _, _, _] = super::scales::names(layer);
            let [q_a, q_b, kv_a, kv_b, output] =
                [qa, qb, ka, kb, o].map(|pair| StaticFp8Scales::new(pair, context));
            Some(Box::new(AttentionScales {
                q_a: q_a?,
                q_b: q_b?,
                kv_a: kv_a?,
                kv_b: kv_b?,
                output: output?,
            }))
        } else {
            None
        };
        let geometry = spec.geometry;
        let query = match spec.query {
            super::specs::QuerySpec::Direct(projection) => {
                QueryProjection::Direct(B::linear(projection, context)?)
            }
            super::specs::QuerySpec::LowRank(projection) => {
                QueryProjection::LowRank(LowRankProjection::new(projection, context)?)
            }
        };
        Ok(Self {
            heads: geometry.heads(),
            nope: geometry.non_positional_dimensions(),
            rope_dimensions: geometry.positional_dimensions(),
            value_dimensions: geometry.value_dimensions(),
            latent_dimensions: geometry.latent_dimensions(),
            scales,
            scale: spec.scale,
            query_scaling: spec.query_scaling,
            arithmetic: spec.arithmetic,
            query,
            kv_a: B::linear(spec.kv_a, context)?,
            kv_norm: B::normalization(spec.kv_norm, context)?,
            kv_b: match spec.kv_b {
                super::specs::LatentProjectionSpec::Reconstruct(kv) => {
                    LatentProjection::Reconstruct(B::linear(kv, context)?)
                }
                super::specs::LatentProjectionSpec::Absorbed { query, value } => {
                    LatentProjection::Absorbed {
                        query: B::linear(query, context)?,
                        value: B::linear(value, context)?,
                    }
                }
            },
            output: B::linear(spec.output, context)?,
            rotary: B::rotary(spec.rotary.prepare()?, context)?,
        })
    }

    /// Runs MLA while retaining only head-independent latent and rotary state.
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

    /// Observes and edits the actual post-aggregation channels before the output
    /// projection. Resident and paged compressed caches share this same boundary.
    /// The caller owns normalization, residual addition and any parallel reduction.
    pub fn forward_instrumented<C: CompressedAttentionCache<B::Tensor>>(
        &mut self,
        input: &B::Tensor,
        mask: Option<&B::Tensor>,
        cache: Option<&mut C>,
        context: &<B::Tensor as Tensor>::Context,
        instrumentation: &mut ComponentInstrumentation<'_, B::Tensor>,
    ) -> Result<B::Tensor, Error> {
        let attended = self.attend(input, mask, cache, context, instrumentation)?;
        let attended = instrumentation.apply("attention.channels", attended)?;
        instrumentation.project_scaled::<B>(
            "attention.write_input",
            &mut self.output,
            &attended,
            self.scales.as_ref().map(|s| &s.output),
            None,
            context,
        )
    }

    fn attend<C: CompressedAttentionCache<B::Tensor>>(
        &mut self,
        input: &B::Tensor,
        mask: Option<&B::Tensor>,
        cache: Option<&mut C>,
        context: &<B::Tensor as Tensor>::Context,
        instrumentation: &mut ComponentInstrumentation<'_, B::Tensor>,
    ) -> Result<B::Tensor, Error> {
        let batch = input.dim(0);
        let tokens = input.dim(1);
        let offset = cache.as_ref().map_or(0, |cache| cache.offset());
        let query = self
            .query
            .forward(self.scales.as_deref(), input, context, instrumentation)?
            .reshape(
                &[batch, tokens, self.heads, self.nope + self.rope_dimensions],
                context,
            )?
            .transpose_axes(&[0, 2, 1, 3], context)?;
        // Rotary operators index positions along the penultimate axis. Keep
        // sequence there so the phase is independent of the local head count.
        let query_nope = slice_last(&query, 0, self.nope, context)?;
        let query_nope = match &mut self.kv_b {
            LatentProjection::Reconstruct(_) => query_nope,
            LatentProjection::Absorbed { query, .. } => {
                oi_kit_inference_nn::project_group_diagonal(
                    query,
                    &query_nope,
                    self.heads,
                    self.latent_dimensions,
                    context,
                    None,
                )?
            }
        };
        let query_rope = slice_last(&query, self.nope, self.nope + self.rope_dimensions, context)?;
        let query_rope =
            self.rotary
                .forward(&query_rope, RotaryPosition::Offset(offset), context)?;
        // Match the contiguous real and imaginary halves used for the
        // eager dot product after rotating adjacent projection pairs.
        let rotary_layout = |value: B::Tensor| -> Result<B::Tensor, Error> {
            if self.scales.is_none() {
                return Ok(value);
            }
            value
                .reshape(&[-1, self.rope_dimensions / 2, 2], context)?
                .transpose_axes(&[0, 2, 1], context)?
                .reshape(value.shape(), context)
        };
        let query_rope = rotary_layout(query_rope)?;
        let queries = B::Tensor::concatenate(&[query_nope, query_rope], -1, context)?;
        let queries = match self.query_scaling {
            Some(gain) => gain.apply(queries, offset, tokens, context)?,
            None => queries,
        };
        let kv = if let Some(scales) = &self.scales {
            scales.kv_a.project(&mut self.kv_a, input, context)?
        } else {
            self.kv_a.forward(input, context)?
        };
        let latent = self.kv_norm.forward(
            &slice_last(&kv, 0, self.latent_dimensions, context)?,
            context,
        )?;
        let latent = instrumentation.apply("attention.key_value.latent", latent)?;
        let rotary = slice_last(
            &kv,
            self.latent_dimensions,
            self.latent_dimensions + self.rope_dimensions,
            context,
        )?;
        let rotary = self
            .rotary
            .forward(&rotary, RotaryPosition::Offset(offset), context)?;
        let rotary = rotary_layout(rotary)?;
        let current = CompressedAttentionState { latent, rotary };

        let (latent, rotary) = match cache {
            None => (current.latent, current.rotary),
            Some(cache) => {
                let view = cache.append(current, context)?;
                if !view.is_paged() {
                    let state = view.observable();
                    (state.latent.clone(), state.rotary.clone())
                } else {
                    let mut accumulator = B::begin_blockwise_attention(
                        BlockwiseAttentionSpec {
                            arithmetic: self.arithmetic,
                            queries: &queries,
                            scale: self.scale,
                            mask,
                            query_start: i64::from(offset),
                            context_end: i64::from(offset) + i64::from(tokens),
                            sliding_window: None,
                            prefix_tokens: 0,
                            sinks: None,
                        },
                        context,
                    )?;
                    for pass in 0..B::blockwise_attention_passes(&accumulator) {
                        if pass > 0 {
                            B::begin_blockwise_attention_pass(&mut accumulator, pass, context)?;
                        }
                        cache.visit_blocks(tokens, context, |block| {
                            let (keys, values) = self.kv_b.keys_values(
                                self.scales.as_ref().map(|s| &s.kv_b),
                                &block.state.latent,
                                &block.state.rotary,
                                self.heads,
                                self.nope,
                                self.value_dimensions,
                                context,
                            )?;
                            B::accumulate_blockwise_attention(
                                &mut accumulator,
                                block.start,
                                block.end,
                                keys,
                                values,
                                context,
                            )
                        })?;
                    }
                    let attended = B::finish_blockwise_attention(accumulator, context)?;
                    return self
                        .kv_b
                        .output(attended, self.heads, self.value_dimensions, context);
                }
            }
        };
        let (keys, values) = self.kv_b.keys_values(
            self.scales.as_ref().map(|s| &s.kv_b),
            &latent,
            &rotary,
            self.heads,
            self.nope,
            self.value_dimensions,
            context,
        )?;
        let attended = if self.arithmetic != AttentionArithmetic::Fused {
            let causal = if mask.is_none() && tokens > 1 {
                Some(B::causal_mask(tokens, offset, None, context)?)
            } else {
                None
            };
            B::attention_with_sinks(
                AttentionRequest {
                    arithmetic: self.arithmetic,
                    queries,
                    keys,
                    values,
                    scale: self.scale,
                    softcap: None,
                    mask: mask.or(causal.as_ref()),
                    sinks: None,
                },
                context,
            )?
        } else {
            let attention_mask = match mask {
                Some(mask) => AttentionMask::Tensor(mask),
                None if tokens > 1 => AttentionMask::Causal,
                None => AttentionMask::None,
            };
            B::Tensor::scaled_dot_product_attention(
                &queries,
                &keys,
                &values,
                self.scale,
                attention_mask,
                context,
            )?
        };
        self.kv_b
            .output(attended, self.heads, self.value_dimensions, context)
    }
}

fn slice_last<T: Tensor>(
    value: &T,
    start: i32,
    end: i32,
    context: &T::Context,
) -> Result<T, Error> {
    let mut indexes = vec![Index::Full; value.shape().len()];
    let last = indexes.len() - 1;
    indexes[last] = Index::Range(start, end);
    value.index(&indexes, context)
}
