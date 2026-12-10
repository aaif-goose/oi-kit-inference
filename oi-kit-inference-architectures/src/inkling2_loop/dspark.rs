//! The conditioned draft body and recurrent proposal equations of Inkling 2.

use oi_kit_inference_nn::{
    AttentionMask, Error, Index, NeuralBackend, Parameter, ParameterSpec, ParameterVisitor,
    ParameterVisitorMut, Parameterized, PreparedRotaryAlgorithm, PreparedRotarySpec,
    RotaryArithmetic, RotaryOperator, RotaryPosition, Tensor, TensorElementType,
};

use super::{assistant::DsparkAssistantGeometry, attention::project, forward::norm, Draft};
use oi_kit_inference_runtime::{LayerwiseAcquireError, LayerwisePolicy, LayerwisePolicyForward};
use std::collections::BTreeMap;

const BF16: TensorElementType = TensorElementType::Bf16;
const F32: TensorElementType = TensorElementType::F32;

/// An Inkling 2 draft driven by its installed shared parameter policy.
pub struct Dspark<B: NeuralBackend, P> {
    geometry: DsparkAssistantGeometry,
    rotary: B::Rotary,
    policy: P,
    folded_head: Option<FoldedHead<B::Tensor>>,
}

struct FoldedHead<T> {
    weight: T,
    bias: T,
}

/// Parameters of one admitted DSpark execution unit.
#[derive(Clone)]
pub struct DsparkUnit<T> {
    parameters: BTreeMap<String, Parameter<T>>,
}

impl<T: Tensor> DsparkUnit<T> {
    pub(super) fn new<'a>(
        slots: impl Iterator<Item = (&'a str, &'a [i32])>,
        context: &T::Context,
    ) -> Result<Self, Error> {
        let placeholder = T::unloaded_f32(&[1], context)?;
        let parameters = slots
            .map(|(key, shape)| {
                let spec = ParameterSpec::trainable(key).map_err(Error::invalid_input_source)?;
                Ok((
                    key.to_owned(),
                    Parameter::new(spec, placeholder.broadcast_to(shape, context)?),
                ))
            })
            .collect::<Result<_, Error>>()?;
        Ok(Self { parameters })
    }

    fn weight(&self, key: &str) -> Result<&T, Error> {
        self.parameters
            .get(key)
            .map(Parameter::as_ref)
            .ok_or_else(|| Error::backend(format!("DSpark unit does not own parameter {key}")))
    }

    fn layer(&self, index: usize) -> Result<Layer<T>, Error> {
        let load = |suffix| {
            self.weight(&format!("layers.{index}.{suffix}.weight"))
                .cloned()
        };
        Ok(Layer {
            mix_gain: load("dflare_norm")?,
            input_gain: load("input_layernorm")?,
            output_gain: load("post_attention_layernorm")?,
            query: load("self_attn.q_proj")?,
            output: load("self_attn.o_proj")?,
            query_gain: load("self_attn.q_norm")?,
            block: KvProjection {
                key: load("self_attn.k_proj")?,
                value: load("self_attn.v_proj")?,
                key_gain: load("self_attn.k_norm")?,
            },
            context: KvProjection {
                key: load("self_attn.k_proj_ctx")?,
                value: load("self_attn.v_proj_ctx")?,
                key_gain: load("self_attn.k_norm_ctx")?,
            },
            gate: load("mlp.gate_proj")?,
            up: load("mlp.up_proj")?,
            down: load("mlp.down_proj")?,
        })
    }
}

impl<T: Tensor> Parameterized<T> for DsparkUnit<T> {
    fn visit_parameters<'a, V: ParameterVisitor<'a, T>>(&'a self, visitor: &mut V) {
        for parameter in self.parameters.values() {
            parameter.visit_parameters(visitor);
        }
    }

    fn visit_parameters_mut<'a, V: ParameterVisitorMut<'a, T>>(&'a mut self, visitor: &mut V) {
        for parameter in self.parameters.values_mut() {
            parameter.visit_parameters_mut(visitor);
        }
    }

    fn set_trainable(&mut self, trainable: bool) {
        for parameter in self.parameters.values_mut() {
            parameter.set_trainable(trainable);
        }
    }
}

struct Layer<T> {
    mix_gain: T,
    input_gain: T,
    output_gain: T,
    query: T,
    output: T,
    query_gain: T,
    block: KvProjection<T>,
    context: KvProjection<T>,
    gate: T,
    up: T,
    down: T,
}

struct KvProjection<T> {
    key: T,
    value: T,
    key_gain: T,
}

/// Immutable committed context. A proposal never adds its tentative KV rows here.
#[derive(Clone)]
pub struct DsparkCommitted<T> {
    layers: Vec<[T; 2]>,
    last_context: T,
    end: i32,
}

impl<T> DsparkCommitted<T> {
    /// Absolute position following the last committed target token.
    pub const fn end(&self) -> i32 {
        self.end
    }

    pub(super) fn tensors(&self) -> impl Iterator<Item = &T> {
        std::iter::once(&self.last_context).chain(self.layers.iter().flatten())
    }

    pub(super) fn map<E>(&self, mut copy: impl FnMut(&T) -> Result<T, E>) -> Result<Self, E> {
        Ok(Self {
            last_context: copy(&self.last_context)?,
            layers: self
                .layers
                .iter()
                .map(|[k, v]| Ok([copy(k)?, copy(v)?]))
                .collect::<Result<_, E>>()?,
            end: self.end,
        })
    }
}

/// State of one tentative anchor-and-mask block for a shared speculative sampler.
#[derive(Clone)]
pub struct DsparkProposal<T> {
    base: T,
    recurrent: T,
    state: T,
    next: i32,
}

impl<T: Tensor> DsparkProposal<T> {
    /// Number of conditional score rows left in this block.
    pub fn remaining(&self) -> usize {
        (self.base.dim(1) - self.next) as usize
    }
}

pub(crate) const TARGET_HEAD: &str = "model.llm.unembed.weight";

impl<B: NeuralBackend, P> Dspark<B, P> {
    pub(super) fn new(
        geometry: DsparkAssistantGeometry,
        policy: P,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        let rotary = B::rotary(
            PreparedRotarySpec {
                arithmetic: RotaryArithmetic::Native,
                dimensions: dim(geometry.draft.head_dim)?,
                base: geometry.draft.rope_theta,
                traditional: false,
                algorithm: PreparedRotaryAlgorithm::Standard { factor: 1.0 },
            },
            context,
        )?;
        Ok(Self {
            geometry,
            rotary,
            policy,
            folded_head: None,
        })
    }

    pub(super) fn retained_derived_parameter_bytes(&self) -> u64 {
        self.folded_head.as_ref().map_or(0, |head| {
            head.weight.dim(0) as u64 * (head.weight.dim(1) as u64 + 1) * 2
        })
    }

    pub(super) fn policy(&self) -> &P {
        &self.policy
    }

    pub(super) fn tap_count(&self) -> usize {
        self.geometry.draft.target_layer_ids.len()
    }

    /// Maximum proposal count after the anchor in the trained block.
    pub fn proposal_capacity(&self) -> usize {
        self.geometry.draft.block_size - 1
    }
}

impl<B, P> Dspark<B, P>
where
    B: NeuralBackend,
    P: LayerwisePolicy<B, DsparkUnit<B::Tensor>>,
    P::Error: std::error::Error + Send + Sync + 'static,
{
    /// Builds the independent FP64 tiles from resident weights. Keeping the
    /// tiles as submission roots leaves the target queue free for prefill.
    pub(super) fn resident_head_tiles(
        &mut self,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Option<Vec<B::Tensor>>, Error> {
        if self.geometry.mainline
            || self.folded_head.is_some()
            || !B::Tensor::matmul_cast_uses_separate_executor(TensorElementType::F64, context)?
        {
            return Ok(None);
        }
        let mut basis = None;
        let mut head = None;
        let resident = self.policy.visit_resident_units(&mut |unit| {
            if unit
                .parameters
                .contains_key("markov_head.hidden_out.weight")
            {
                basis = Some(head_basis(unit, context));
            }
            if let Some(weight) = unit.parameters.get(TARGET_HEAD) {
                head = Some(weight.as_ref().clone());
            }
        });
        if !resident {
            return Ok(None);
        }
        let basis = basis.ok_or_else(|| Error::backend("resident DSpark readout is absent"))??;
        let head = head.ok_or_else(|| Error::backend("resident DSpark vocabulary is absent"))?;
        // Submit several independent 4096-row products together. This keeps
        // their accumulation geometry while reducing host queue backpressure.
        const ROWS: usize = 4096;
        const BATCH: usize = 6;
        let vocabulary = self.geometry.vocabulary;
        let columns = basis.dim(1);
        let width = basis.dim(0);
        let grouped_basis = basis
            .expand_dims(0, context)?
            .broadcast_to(&[dim(BATCH)?, width, columns], context)?
            .compact(context)?;
        let mut tiles = Vec::new();
        let mut start = 0;
        while vocabulary - start >= ROWS * BATCH {
            let end = start + ROWS * BATCH;
            let rows = head
                .index(&[Index::Range(dim(start)?, dim(end)?)], context)?
                .reshape(&[dim(BATCH)?, dim(ROWS)?, width], context)?;
            tiles.push(B::Tensor::matmul_cast(
                &rows,
                &grouped_basis,
                TensorElementType::F64,
                BF16,
                context,
            )?);
            start = end;
        }
        if start < vocabulary {
            let tail = head.index(&[Index::Range(dim(start)?, dim(vocabulary)?)], context)?;
            tiles.extend(head_tiles(&tail, &basis, vocabulary - start, context)?);
        }
        Ok(Some(tiles))
    }

    pub(super) fn install_head_tiles(
        &mut self,
        tiles: &[B::Tensor],
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<(), Error> {
        self.folded_head = Some(join_head_tiles(tiles, context)?);
        Ok(())
    }

    /// Appends target-confirmed features and returns a new context, leaving the
    /// prior context valid for rollback or fork.
    pub(super) fn append_ordered(
        &mut self,
        previous: Option<&DsparkCommitted<B::Tensor>>,
        taps: Vec<B::Tensor>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<DsparkCommitted<B::Tensor>, Error> {
        let geometry = &self.geometry;
        let draft = &geometry.draft;
        let width = dim(draft.hidden_size)?;
        let [batch, tokens, _] = *taps
            .first()
            .ok_or_else(|| Error::backend("empty DSpark taps"))?
            .shape()
        else {
            return Err(Error::backend(
                "DSpark taps must have batch, sequence, and hidden axes",
            ));
        };
        if batch <= 0
            || tokens <= 0
            || taps.len() != draft.target_layer_ids.len()
            || taps.iter().any(|tap| {
                tap.shape() != [batch, tokens, width] || tap.element_type() != Some(BF16)
            })
            || previous.is_some_and(|state| {
                state.layers.len() != draft.num_hidden_layers || state.last_context.dim(0) != batch
            })
        {
            return Err(Error::backend("DSpark committed feature geometry differs"));
        }
        let start = previous.map_or(0, DsparkCommitted::end);
        let end = check_positions(start, tokens, draft)?;
        let window = dim(draft.sliding_window_size)?;
        let mut forward = LayerwisePolicyForward::begin(&mut self.policy, &taps[0], context)
            .map_err(Into::into)?;
        let fusion = if geometry.mainline {
            None
        } else {
            let stem = acquire(geometry, &mut forward, 0)?;
            let weights = stem
                .weight("fuse_weight")?
                .cast_float(F32, context)?
                .softmax_axis(-1, true, context)?
                .cast_float(BF16, context)?;
            forward
                .complete(&weights, std::iter::empty(), taps.iter())
                .map_err(Into::into)?;
            Some(weights)
        };
        let mut layers = Vec::with_capacity(draft.num_hidden_layers);
        for index in 0..draft.num_hidden_layers {
            let unit = acquire(geometry, &mut forward, index + 1)?;
            let layer = unit.layer(index)?;
            let alpha = match &fusion {
                Some(weights) => weights.index(&[Index::At(dim(index)?)], context)?,
                None => unit
                    .weight(&format!("layers.{index}.ctx_mix.weight"))?
                    .clone(),
            };
            let mixed = mix::<B>(&taps, &alpha, &layer.mix_gain, draft.rms_norm_eps, context)?;
            let projected = kv::<B>(
                &layer.context,
                &mixed,
                draft,
                &mut self.rotary,
                start,
                context,
            )?;
            let prior = previous.map(|state| &state.layers[index]);
            let retained = match prior {
                Some(prior) => join(prior, projected, context)?,
                None => projected,
            };
            let retained = if draft.local_layer_ids.contains(&index) {
                [
                    tail(&retained[0], window, context)?,
                    tail(&retained[1], window, context)?,
                ]
            } else {
                retained
            };
            forward
                .complete(
                    &retained[0],
                    std::iter::once(&retained[1]),
                    fusion
                        .iter()
                        .chain(taps.iter())
                        .chain(prior.into_iter().flatten()),
                )
                .map_err(Into::into)?;
            layers.push(retained);
        }
        let last = taps
            .iter()
            .map(|value| value.index(&[Index::Full, Index::Range(tokens - 1, tokens)], context))
            .collect::<Result<Vec<_>, _>>()?;
        let readout = acquire(geometry, &mut forward, draft.num_hidden_layers + 1)?;
        let alpha = match &fusion {
            Some(weights) => weights.index(&[Index::At(dim(draft.num_hidden_layers)?)], context)?,
            None => readout.weight("markov_head.ctx_mix.weight")?.clone(),
        };
        let last_context = mix::<B>(
            &last,
            &alpha,
            readout.weight("markov_head.dflare_norm.weight")?,
            draft.rms_norm_eps,
            context,
        )?;
        forward
            .complete(
                &last_context,
                std::iter::empty(),
                last.iter().chain(fusion.iter()),
            )
            .map_err(Into::into)?;
        forward.finish(&last_context).map_err(Into::into)?;
        Ok(DsparkCommitted {
            layers,
            last_context,
            end,
        })
    }

    /// Builds a tentative block from the target's normalized anchor embedding
    /// and learned masks. The target state is borrowed without mutation.
    pub fn begin_proposal(
        &mut self,
        committed: &DsparkCommitted<B::Tensor>,
        anchor_embedding: &B::Tensor,
        maximum: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<DsparkProposal<B::Tensor>, Error> {
        let geometry = &self.geometry;
        let draft = &geometry.draft;
        let width = dim(draft.hidden_size)?;
        let rank = dim(draft.markov_rank)?;
        let batch = committed.last_context.dim(0);
        if anchor_embedding.shape() != [batch, 1, width]
            || !geometry.mainline && anchor_embedding.element_type() != Some(BF16)
            || maximum == 0
            || maximum > self.proposal_capacity()
            || committed.layers.len() != draft.num_hidden_layers
        {
            return Err(Error::backend("DSpark anchor or proposal extent differs"));
        }
        let count = dim(maximum)?;
        let block = dim(draft.block_size)?;
        check_positions(committed.end, block, draft)?;
        let mut forward =
            LayerwisePolicyForward::begin(&mut self.policy, anchor_embedding, context)
                .map_err(Into::into)?;
        let stem = acquire(geometry, &mut forward, 0)?;
        let (anchor, masks) = if geometry.mainline {
            let anchor = norm::<B>(
                anchor_embedding,
                stem.weight("token_embd_norm.weight")?,
                draft.rms_norm_eps,
                BF16,
                context,
            )?;
            let masks = stem.weight("mask_embed")?.expand_dims(0, context)?;
            (anchor, masks)
        } else {
            (
                anchor_embedding.clone(),
                stem.weight("mask_embed")?
                    .reshape(&[1, 1, width], context)?,
            )
        };
        let masks = masks
            .broadcast_to(&[batch, block - 1, width], context)?
            .cast_float(BF16, context)?;
        let mut sum = B::Tensor::concatenate(&[anchor, masks], 1, context)?;
        forward
            .complete(&sum, std::iter::empty(), std::iter::once(anchor_embedding))
            .map_err(Into::into)?;
        let heads = dim(draft.num_attention_heads)?;
        let dim_head = dim(draft.head_dim)?;
        for (index, prior) in committed.layers.iter().enumerate() {
            let unit = acquire(geometry, &mut forward, index + 1)?;
            let layer = unit.layer(index)?;
            let input = norm::<B>(&sum, &layer.input_gain, draft.rms_norm_eps, BF16, context)?;
            let query = heads_view(
                &project(&input, &layer.query, context)?,
                heads,
                dim_head,
                context,
            )?;
            let query = norm::<B>(&query, &layer.query_gain, draft.rms_norm_eps, BF16, context)?;
            let query = rotate::<B>(&mut self.rotary, &query, committed.end, context)?;
            let current = kv::<B>(
                &layer.block,
                &input,
                draft,
                &mut self.rotary,
                committed.end,
                context,
            )?;
            let [keys, values] = join(prior, current, context)?;
            let attention = B::Tensor::scaled_dot_product_attention(
                &query,
                &keys,
                &values,
                (dim_head as f32).sqrt().recip(),
                AttentionMask::None,
                context,
            )?
            .swap_axes(1, 2, context)?
            .reshape(&[batch, block, heads * dim_head], context)?;
            // All block rows contribute keys and values. After the last attention
            // there is no cross-position operation, so only proposal slots need
            // the output projection, residual and feed-forward network.
            let (attention, residual) = if index + 1 == committed.layers.len() {
                let slots = [Index::Full, Index::Range(1, count + 1)];
                (
                    attention.index(&slots, context)?,
                    sum.index(&slots, context)?,
                )
            } else {
                (attention, sum.clone())
            };
            // Each add/RMSNorm observes the FP32 sum while the carried residual
            // is rounded to BF16.
            let residual = residual
                .cast_float(BF16, context)?
                .cast_float(F32, context)?;
            let attention =
                project(&attention, &layer.output, context)?.cast_float(F32, context)?;
            let attention_sum = residual.add(&attention, context)?;
            let input = norm::<B>(
                &attention_sum,
                &layer.output_gain,
                draft.rms_norm_eps,
                BF16,
                context,
            )?;
            let gate = project(&input, &layer.gate, context)?.cast_float(F32, context)?;
            let up = project(&input, &layer.up, context)?.cast_float(F32, context)?;
            let expanded = B::silu(gate, context)?
                .multiply(&up, context)?
                .cast_float(BF16, context)?;
            let residual = attention_sum
                .cast_float(BF16, context)?
                .cast_float(F32, context)?;
            let feed_forward =
                project(&expanded, &layer.down, context)?.cast_float(F32, context)?;
            let next = residual.add(&feed_forward, context)?;
            forward
                .complete(&next, prior.iter(), std::iter::once(&sum))
                .map_err(Into::into)?;
            sum = next;
        }
        let readout = acquire(geometry, &mut forward, draft.num_hidden_layers + 1)?;
        let hidden = norm::<B>(
            &sum,
            readout.weight("norm.weight")?,
            draft.rms_norm_eps,
            BF16,
            context,
        )?;
        let features = committed
            .last_context
            .broadcast_to(&[batch, count, width], context)?;
        let input = B::Tensor::concatenate(&[hidden.clone(), features], 2, context)?
            .cast_float(F32, context)?;
        let recurrent_context = recurrent_columns(readout, rank * 2, None, context)?;
        let recurrent = project(&input, &recurrent_context, context)?.add(
            &readout
                .weight("markov_head.rnn_proj.bias")?
                .cast_float(F32, context)?,
            context,
        )?;
        let basis = if !geometry.mainline && self.folded_head.is_none() {
            Some(head_basis(readout, context)?)
        } else {
            None
        };
        forward
            .complete(
                &hidden,
                std::iter::once(&recurrent).chain(basis.iter()),
                [&sum, &committed.last_context].into_iter(),
            )
            .map_err(Into::into)?;

        let vocabulary = acquire(geometry, &mut forward, draft.num_hidden_layers + 2)?;
        let head = vocabulary.weight(TARGET_HEAD)?;
        let folded = basis
            .as_ref()
            .map(|basis| {
                let tiles = head_tiles(head, basis, geometry.vocabulary, context)?;
                join_head_tiles(&tiles, context)
            })
            .transpose()?;
        let target_head = head.index(&[Index::Range(0, dim(geometry.vocabulary)?)], context)?;
        let base = project(&hidden, &target_head, context)?.cast_float(BF16, context)?;
        forward
            .complete(
                &base,
                folded.iter().flat_map(|head| [&head.weight, &head.bias]),
                std::iter::once(&hidden).chain(basis.iter()),
            )
            .map_err(Into::into)?;
        forward.finish(&base).map_err(Into::into)?;
        if let Some(folded) = folded {
            self.folded_head = Some(folded);
        }
        let state = B::Tensor::full_f32(0., &[batch, rank], context)?.cast_float(BF16, context)?;
        Ok(DsparkProposal {
            base,
            recurrent,
            state,
            next: 0,
        })
    }

    /// Computes the next full-vocabulary score row from the sampler's previous
    /// token IDs and advances only the tentative recurrent cursor.
    pub fn proposal_scores(
        &mut self,
        proposal: &mut DsparkProposal<B::Tensor>,
        previous_ids: &B::Tensor,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<B::Tensor, Error> {
        let geometry = &self.geometry;
        let rank = dim(geometry.draft.markov_rank)?;
        let batch = proposal.state.dim(0);
        if proposal.remaining() == 0 || previous_ids.shape() != [batch] {
            return Err(Error::backend(
                "DSpark proposal slot or token geometry differs",
            ));
        }
        let anchor_state = proposal.state.expand_dims(1, context)?;
        let mut forward = LayerwisePolicyForward::begin(&mut self.policy, &anchor_state, context)
            .map_err(Into::into)?;
        let readout = acquire(geometry, &mut forward, geometry.draft.num_hidden_layers + 1)?;
        let token_table = readout
            .weight("markov_head.markov_w1.weight")?
            .index(&[Index::Range(0, dim(geometry.vocabulary)?)], context)?;
        let token = token_table.take_axis(previous_ids, 0, context)?;
        let projection = recurrent_columns(readout, 0, Some(rank * 2), context)?;
        let recurrent_input = B::Tensor::concatenate(&[proposal.state.clone(), token], 1, context)?
            .cast_float(F32, context)?;
        let raw = project(&recurrent_input, &projection, context)?
            .add(
                &proposal
                    .recurrent
                    .index(&[Index::Full, Index::At(proposal.next)], context)?,
                context,
            )?
            .cast_float(BF16, context)?;
        let gate_input = raw
            .index(&[Index::Full, Index::Range(0, rank)], context)?
            .cast_float(F32, context)?;
        let gate = B::sigmoid(gate_input, context)?.cast_float(BF16, context)?;
        let candidate = raw
            .index(&[Index::Full, Index::Range(rank, 2 * rank)], context)?
            .cast_float(F32, context)?
            .tanh(context)?
            .cast_float(BF16, context)?;
        let latent = raw
            .index(&[Index::Full, Index::Range(2 * rank, 3 * rank)], context)?
            .cast_float(F32, context)?
            .tanh(context)?
            .cast_float(BF16, context)?;
        let retained = gate
            .multiply(&proposal.state, context)?
            .cast_float(BF16, context)?;
        let one = B::Tensor::full_f32(1., &[1], context)?;
        let update = one
            .subtract(&gate.cast_float(F32, context)?, context)?
            .cast_float(BF16, context)?
            .multiply(&candidate, context)?
            .cast_float(BF16, context)?;
        let state = retained.add(&update, context)?.cast_float(BF16, context)?;
        let (correction_weight, correction_bias) = if geometry.mainline {
            (
                readout.weight("markov_head.fold.weight")?.clone(),
                readout.weight("markov_head.fold.bias")?.clone(),
            )
        } else {
            let folded = self
                .folded_head
                .as_ref()
                .ok_or_else(|| Error::backend("DSpark projected vocabulary is absent"))?;
            (folded.weight.clone(), folded.bias.clone())
        };
        let correction = project(
            &latent.cast_float(F32, context)?,
            &correction_weight,
            context,
        )?
        .add(&correction_bias.cast_float(F32, context)?, context)?
        .cast_float(BF16, context)?;
        let base = proposal
            .base
            .index(&[Index::Full, Index::At(proposal.next)], context)?;
        let scores = base
            .add(&correction, context)?
            .cast_float(BF16, context)?
            .cast_float(F32, context)?
            .multiply_scalar(geometry.softcap.recip(), context)?
            .tanh(context)?
            .multiply_scalar(geometry.softcap, context)?
            .cast_float(BF16, context)?;
        let scores = scores.cast_float(F32, context)?;
        forward
            .complete(
                &scores,
                std::iter::once(&state),
                [
                    &proposal.state,
                    &proposal.base,
                    &proposal.recurrent,
                    previous_ids,
                    &correction_weight,
                    &correction_bias,
                ]
                .into_iter(),
            )
            .map_err(Into::into)?;
        forward.finish(&scores).map_err(Into::into)?;
        proposal.state = state;
        proposal.next += 1;
        Ok(scores)
    }
}

fn acquire<'forward, B, P>(
    geometry: &DsparkAssistantGeometry,
    forward: &'forward mut LayerwisePolicyForward<'_, B, DsparkUnit<B::Tensor>, P>,
    ordinal: usize,
) -> Result<&'forward DsparkUnit<B::Tensor>, Error>
where
    B: NeuralBackend,
    P: LayerwisePolicy<B, DsparkUnit<B::Tensor>>,
    P::Error: std::error::Error + Send + Sync + 'static,
{
    let address = geometry
        .layout
        .address(ordinal)
        .ok_or_else(|| Error::backend("DSpark unit lies outside its admitted layout"))?;
    forward
        .acquire(ordinal, address, |context| {
            geometry.build::<B>(Some(ordinal), context)
        })
        .map(|lease| &**lease)
        .map_err(|error| match error {
            LayerwiseAcquireError::Architecture(error) => error,
            LayerwiseAcquireError::Policy(error) => Into::into(error),
        })
}

fn recurrent_columns<T: Tensor>(
    readout: &DsparkUnit<T>,
    start: i32,
    end: Option<i32>,
    context: &T::Context,
) -> Result<T, Error> {
    let weight = readout.weight("markov_head.rnn_proj.weight")?;
    weight
        .index(
            &[
                Index::Full,
                Index::Range(start, end.unwrap_or(weight.dim(1))),
            ],
            context,
        )?
        .cast_float(F32, context)?
        .compact(context)
}

fn head_basis<T: Tensor>(readout: &DsparkUnit<T>, context: &T::Context) -> Result<T, Error> {
    let weight = readout.weight("markov_head.hidden_out.weight")?;
    let bias = readout.weight("markov_head.hidden_out.bias")?;
    let (weight, bias) = if weight.element_type() == bias.element_type() {
        (weight.clone(), bias.clone())
    } else {
        (
            weight.cast_float(F32, context)?,
            bias.cast_float(F32, context)?,
        )
    };
    T::concatenate(&[weight, bias.expand_dims(1, context)?], 1, context)
}

fn head_tiles<T: Tensor>(
    head: &T,
    basis: &T,
    vocabulary: usize,
    context: &T::Context,
) -> Result<Vec<T>, Error> {
    (0..vocabulary)
        .step_by(4096)
        .map(|start| {
            let end = (start + 4096).min(vocabulary);
            let rows = head.index(&[Index::Range(dim(start)?, dim(end)?)], context)?;
            T::matmul_cast(&rows, basis, TensorElementType::F64, BF16, context)
        })
        .collect()
}

fn join_head_tiles<T: Tensor>(tiles: &[T], context: &T::Context) -> Result<FoldedHead<T>, Error> {
    let columns = *tiles
        .first()
        .and_then(|tile| tile.shape().last())
        .ok_or_else(|| Error::backend("empty DSpark vocabulary"))?;
    let rank = columns - 1;
    let mut weights = Vec::with_capacity(tiles.len());
    let mut biases = Vec::with_capacity(tiles.len());
    for tile in tiles {
        let row = tile.reshape(&[-1, rank + 1], context)?;
        weights.push(row.index(&[Index::Full, Index::Range(0, rank)], context)?);
        biases.push(row.index(&[Index::Full, Index::At(rank)], context)?);
    }
    // Keep the BF16 matrix dense so mixed-precision projections can widen
    // coefficients as they are loaded for each proposal.
    Ok(FoldedHead {
        weight: T::concatenate(&weights, 0, context)?.compact(context)?,
        bias: T::concatenate(&biases, 0, context)?.compact(context)?,
    })
}

fn dim(size: usize) -> Result<i32, Error> {
    i32::try_from(size).map_err(Error::from)
}

fn check_positions(start: i32, positions: i32, draft: &Draft) -> Result<i32, Error> {
    start
        .checked_add(positions)
        .filter(|&end| start >= 0 && end as usize <= draft.max_position_embeddings)
        .ok_or_else(|| Error::backend("DSpark positions exceed the admitted range"))
}

fn mix<B: NeuralBackend>(
    taps: &[B::Tensor],
    alpha: &B::Tensor,
    gain: &B::Tensor,
    epsilon: f32,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<B::Tensor, Error> {
    let alpha = alpha.cast_float(F32, context)?;
    let initial = B::Tensor::full_f32(0., taps[0].shape(), context)?;
    let value = taps
        .iter()
        .enumerate()
        .try_fold(initial, |sum, (index, tap)| {
            let coefficient = alpha.index(&[Index::At(dim(index)?)], context)?;
            sum.add(
                &tap.cast_float(F32, context)?
                    .multiply(&coefficient, context)?,
                context,
            )
        })?;
    norm::<B>(&value, gain, epsilon, BF16, context)
}

fn heads_view<T: Tensor>(
    value: &T,
    heads: i32,
    dimension: i32,
    context: &T::Context,
) -> Result<T, Error> {
    value
        .reshape(&[value.dim(0), value.dim(1), heads, dimension], context)?
        .swap_axes(1, 2, context)
}

fn rotate<B: NeuralBackend>(
    rotary: &mut B::Rotary,
    input: &B::Tensor,
    start: i32,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<B::Tensor, Error> {
    rotary
        .forward(
            &input.cast_float(F32, context)?,
            RotaryPosition::Offset(start),
            context,
        )?
        .cast_float(BF16, context)
}

fn kv<B: NeuralBackend>(
    projection: &KvProjection<B::Tensor>,
    input: &B::Tensor,
    draft: &Draft,
    rotary: &mut B::Rotary,
    start: i32,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<[B::Tensor; 2], Error> {
    let view = |tensor: &B::Tensor| {
        heads_view(
            tensor,
            dim(draft.num_key_value_heads)?,
            dim(draft.head_dim)?,
            context,
        )
    };
    let keys = view(&project(input, &projection.key, context)?)?;
    let keys = norm::<B>(
        &keys,
        &projection.key_gain,
        draft.rms_norm_eps,
        BF16,
        context,
    )?;
    Ok([
        rotate::<B>(rotary, &keys, start, context)?,
        view(&project(input, &projection.value, context)?)?.cast_float(BF16, context)?,
    ])
}

fn join<T: Tensor>(
    previous: &[T; 2],
    [keys, values]: [T; 2],
    context: &T::Context,
) -> Result<[T; 2], Error> {
    Ok([
        T::concatenate(&[previous[0].clone(), keys], 2, context)?,
        T::concatenate(&[previous[1].clone(), values], 2, context)?,
    ])
}

fn tail<T: Tensor>(value: &T, window: i32, context: &T::Context) -> Result<T, Error> {
    let end = value.dim(2);
    if end > window {
        value
            .index(
                &[Index::Full, Index::Full, Index::Range(end - window, end)],
                context,
            )?
            .compact(context)
    } else {
        Ok(value.clone())
    }
}
