//! Retained typed MLA/MoE target and prediction ownership and its explicit projections.
use super::{
    moe::RoutedSpec,
    specs::{self, AttentionSpec, LatentProjectionSpec, PredictionSpec, QuerySpec},
    LayerPolicy, MlaMoeArgs,
};
use oi_kit_inference_nn::{
    DeclareLogicalParameters, Error, LinearSpec, NormalizationConstructionSpec as Norm,
    NormalizationScale,
};

#[derive(Debug, Clone)]
pub(crate) struct Block {
    root: String,
    pub norms: [Norm; 2],
    pub attention: AttentionSpec,
    pub dense: Option<oi_kit_inference_nn::SplitGatedProductSpec>,
    pub routed: Option<RoutedSpec>,
    prediction: Option<PredictionSpec>,
}
#[derive(Debug, Clone)]
pub(crate) struct Parameters {
    pub statics: crate::decoder::StaticModuleConstruction,
    blocks: Vec<Block>,
    target_count: usize,
}
impl Parameters {
    pub fn declare(args: &MlaMoeArgs) -> Result<Self, Error> {
        let target_count = args.num_hidden_layers as usize;
        let total = target_count
            .checked_add(args.num_nextn_predict_layers as usize)
            .ok_or_else(|| Error::backend("MLA/MoE invocation count overflow"))?;
        let blocks = (0..total)
            .map(|layer| {
                let root = format!("model.layers.{layer}");
                let dense = layer < target_count
                    && args.layer_schedule.get(layer) == Some(&LayerPolicy::DenseMlp);
                Ok(Block {
                    norms: [
                        specs::declare_normalization_spec(
                            args,
                            &format!("{root}.input_layernorm.weight"),
                            args.hidden_size,
                        )?,
                        specs::declare_normalization_spec(
                            args,
                            &format!("{root}.post_attention_layernorm.weight"),
                            args.hidden_size,
                        )?,
                    ],
                    attention: specs::declare_attention_spec(args, &format!("{root}.self_attn"))?,
                    dense: dense
                        .then(|| specs::declare_dense_parameters(args, &format!("{root}.mlp")))
                        .transpose()?,
                    routed: (!dense)
                        .then(|| super::banks::declare_routed_spec(args, layer))
                        .transpose()?,
                    prediction: (layer >= target_count)
                        .then(|| specs::declare_prediction_spec(args, &root))
                        .transpose()?,
                    root,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let mut statics = super::banks::declare_static_spec(args).construction_specs()?;
        statics.set_f32_lookup();
        let p = Self {
            statics,
            blocks,
            target_count,
        };
        p.into_formats(args)
    }
    pub fn block(&self, root: &str) -> Result<&Block, Error> {
        self.blocks
            .iter()
            .find(|b| b.root == root)
            .ok_or_else(|| Error::backend(format!("undeclared MLA/MoE invocation {root}")))
    }
    pub fn prediction(&self, root: &str) -> Result<&PredictionSpec, Error> {
        self.block(root)?
            .prediction
            .as_ref()
            .ok_or_else(|| Error::backend("MLA/MoE invocation is not a predictor"))
    }
    pub fn target_only(&self) -> Self {
        let mut p = self.clone();
        p.blocks.truncate(p.target_count);
        p
    }
    pub fn normalization(&self, name: &str) -> Result<&Norm, Error> {
        let mut norms = vec![self.statics.normalization_spec()];
        for b in &self.blocks {
            norms.extend(&b.norms);
            norms.push(&b.attention.kv_norm);
            if let QuerySpec::LowRank(q) = &b.attention.query {
                norms.push(&q.normalization);
            }
            if let Some(p) = &b.prediction {
                norms.extend([&p.embedding_norm, &p.hidden_norm, &p.output_norm]);
            }
        }
        norms
            .into_iter()
            .find(|n| match &n.scale {
                NormalizationScale::Learned(p)
                | NormalizationScale::LearnedOffset { weight: p, .. } => p.id.as_str() == name,
                NormalizationScale::Unit => false,
            })
            .ok_or_else(|| Error::backend(format!("undeclared MLA/MoE normalization {name}")))
    }
    pub fn with_formats(&self, args: &MlaMoeArgs) -> Result<Self, Error> {
        self.clone().into_formats(args)
    }

    fn into_formats(self, args: &MlaMoeArgs) -> Result<Self, Error> {
        let mut p = self;
        use crate::linear_format::fp32_block_format;
        let project = |s: &mut LinearSpec| -> Result<(), Error> {
            if args.static_fp8 && s.weight.id.as_str().starts_with("model.layers.") {
                return Ok(());
            }
            s.format = fp32_block_format(crate::linear_format::project_matrix_format(
                &s.weight,
                &s.format,
                args.linear_format_for(s.weight.id.as_str()),
            )?)?;
            Ok(())
        };
        let mut e = p.statics.embedding_spec().clone();
        e.format = crate::linear_format::project_matrix_format(
            &e.weight,
            &e.format,
            args.linear_format_for(e.weight.id.as_str()),
        )?;
        let mut h = p.statics.head_spec().cloned();
        if let Some(h) = &mut h {
            project(h)?;
        }
        p.statics = crate::decoder::StaticModuleConstruction::new(
            e,
            h,
            p.statics.normalization_spec().clone(),
        )?;
        for b in &mut p.blocks {
            match &mut b.attention.query {
                QuerySpec::Direct(q) => project(q)?,
                QuerySpec::LowRank(q) => {
                    if let Some(a) = &mut q.first {
                        project(a)?;
                    }
                    project(&mut q.second)?;
                }
            }
            match &mut b.attention.kv_b {
                LatentProjectionSpec::Reconstruct(kv) => project(kv)?,
                LatentProjectionSpec::Absorbed { query, value } => {
                    project(query)?;
                    project(value)?;
                }
            }
            for s in [&mut b.attention.kv_a, &mut b.attention.output] {
                project(s)?;
            }
            if let Some(d) = &mut b.dense {
                for s in [&mut d.gate, &mut d.up, &mut d.down] {
                    project(s)?;
                }
            }
            if let Some(r) = &mut b.routed {
                let selector = &r.parameters.selector;
                let format = args
                    .linear_formats
                    .get(selector.weight().id.as_str())
                    .copied()
                    .unwrap_or(oi_kit_inference_checkpoint::LinearFormat::Dense);
                r.parameters.selector =
                    selector
                        .clone()
                        .with_format(crate::linear_format::project_matrix_format(
                            selector.weight(),
                            selector.format(),
                            format,
                        )?)?;
                r.parameters.experts = crate::linear_format::project_packed_gated_formats(
                    &r.parameters.experts,
                    |name| args.linear_format_for(name),
                )?
                .map_projections(|p| {
                    p.clone()
                        .with_format(fp32_block_format(p.format().clone())?)
                })?;
                for s in [&mut r.shared.gate, &mut r.shared.up, &mut r.shared.down] {
                    project(s)?;
                }
            }
            if let Some(d) = &mut b.prediction {
                if let Some(e) = &mut d.token_embedding {
                    e.format = crate::linear_format::project_matrix_format(
                        &e.weight,
                        &e.format,
                        args.linear_format_for(e.weight.id.as_str()),
                    )?;
                }
                project(&mut d.fusion)?;
                project(&mut d.output)?;
            }
        }
        oi_kit_inference_nn::validate_logical_parameter_topology(&p.logical_parameters()?)
            .map_err(Error::from)?;
        Ok(p)
    }
    pub fn with_geometry(&self, heads: i32, dense: i32, routed: i32) -> Result<Self, Error> {
        let mut p = self.clone();
        for b in &mut p.blocks {
            let a = &mut b.attention;
            let old = a.geometry;
            let geometry = oi_kit_inference_nn::LatentAttentionGeometry::new(
                heads,
                old.non_positional_dimensions(),
                old.positional_dimensions(),
                old.value_dimensions(),
                old.latent_dimensions(),
            )?;
            match &mut a.query {
                QuerySpec::Direct(q) => q.output = geometry.query_width(),
                QuerySpec::LowRank(q) => q.second.output = geometry.query_width(),
            }
            match &mut a.kv_b {
                LatentProjectionSpec::Reconstruct(kv) => {
                    kv.output = geometry.reconstruction_width()?
                }
                LatentProjectionSpec::Absorbed { query, value } => {
                    query.output = heads
                        .checked_mul(geometry.latent_dimensions())
                        .ok_or_else(|| Error::backend("MLA local absorbed query width overflow"))?;
                    value.output = geometry.value_width();
                }
            }
            a.output.input = geometry.value_width();
            a.geometry = geometry;
            if let Some(d) = &mut b.dense {
                d.gate.output = dense;
                d.up.output = dense;
                d.down.input = dense;
            }
            if let Some(r) = &mut b.routed {
                let ratio = r.shared.gate.output / r.parameters.experts.intermediate_dimensions();
                let shared = ratio
                    .checked_mul(routed)
                    .ok_or_else(|| Error::backend("MLA/MoE selected shared width overflow"))?;
                r.parameters.experts = r
                    .parameters
                    .experts
                    .clone()
                    .with_group_geometry(r.parameters.experts.group_count(), routed)?;
                r.shared.gate.output = shared;
                r.shared.up.output = shared;
                r.shared.down.input = shared;
            }
        }
        oi_kit_inference_nn::validate_logical_parameter_topology(&p.logical_parameters()?)
            .map_err(Error::from)?;
        Ok(p)
    }
}
impl DeclareLogicalParameters for Parameters {
    fn logical_parameters(
        &self,
    ) -> Result<Vec<oi_kit_inference_nn::LogicalParameterDeclaration<'_>>, Error> {
        let mut p = self.statics.logical_parameters()?;
        for b in &self.blocks {
            p.extend(b.norms.as_slice().logical_parameters()?);
            p.extend(b.attention.logical_parameters()?);
            if let Some(d) = &b.dense {
                p.extend(d.logical_parameters()?);
            }
            if let Some(r) = &b.routed {
                p.extend(r.logical_parameters()?);
            }
            if let Some(d) = &b.prediction {
                p.extend(d.logical_parameters()?);
            }
        }
        Ok(p)
    }
}
impl DeclareLogicalParameters for MlaMoeArgs {
    fn logical_parameters(
        &self,
    ) -> Result<Vec<oi_kit_inference_nn::LogicalParameterDeclaration<'_>>, Error> {
        self.parameters().logical_parameters()
    }
}

impl Parameters {
    pub(crate) fn execution_topology(
        &self,
        args: &MlaMoeArgs,
        prediction: bool,
    ) -> Result<oi_kit_inference_runtime::execution_topology::TextExecutionTopology, Error> {
        use oi_kit_inference_runtime::execution_topology::*;
        let blocks = if prediction {
            &self.blocks[self.target_count..]
        } else {
            &self.blocks[..self.target_count]
        };
        let mut output = self.statics.output_projection_spec().into_owned();
        let mut layers = Vec::with_capacity(blocks.len());
        let gated = |spec: &oi_kit_inference_nn::SplitGatedProductSpec| -> Result<_, Error> {
            Ok(FeedForwardTopology::Gated {
                intermediate_size: spec.down.input as u64,
                projections: spec
                    .projections()
                    .into_iter()
                    .map(ProjectionTopology::from_spec)
                    .collect::<Result<_, _>>()?,
            })
        };
        for block in blocks {
            let attention = &block.attention;
            let mut projections = Vec::new();
            let query_rank = match &attention.query {
                QuerySpec::Direct(query) => {
                    projections.push(query);
                    None
                }
                QuerySpec::LowRank(query) => {
                    projections.extend(query.first.iter());
                    projections.push(&query.second);
                    Some(query.normalization.dimensions as u64)
                }
            };
            projections.push(&attention.kv_a);
            match &attention.kv_b {
                LatentProjectionSpec::Reconstruct(kv) => projections.push(kv),
                LatentProjectionSpec::Absorbed { query, value } => {
                    projections.extend([query, value])
                }
            }
            projections.push(&attention.output);
            let geometry = attention.geometry;
            let mixer = TokenMixerTopology::LatentAttention {
                // Static FP8 projections already emit FP32. Both explicit
                // paths retain their input precision for scores and probabilities.
                input_scores: attention.arithmetic
                    != oi_kit_inference_nn::AttentionArithmetic::Fused,
                heads: geometry.heads() as u64,
                query_rank,
                latent: geometry.latent_dimensions() as u64,
                non_rotary: geometry.non_positional_dimensions() as u64,
                rotary: geometry.positional_dimensions() as u64,
                value: geometry.value_dimensions() as u64,
                absorbed: matches!(attention.kv_b, LatentProjectionSpec::Absorbed { .. }),
                projections: projections
                    .into_iter()
                    .map(ProjectionTopology::from_spec)
                    .collect::<Result<_, _>>()?,
            };
            let feed_forward = match (&block.dense, &block.routed) {
                (Some(dense), None) => gated(dense)?,
                (None, Some(routed)) => FeedForwardTopology::Additive {
                    branches: vec![
                        FeedForwardTopology::from_grouped_specs(
                            &routed.parameters.selector,
                            &routed.parameters.experts,
                        )?,
                        gated(&routed.shared)?,
                    ],
                },
                _ => {
                    return Err(Error::backend(
                        "MLA block requires one feed-forward definition",
                    ))
                }
            };
            let mut layer = TextLayerTopology {
                auxiliary_row_elements: 0,
                auxiliary_projections: Vec::new(),
                mixer,
                feed_forward,
                input_projections: Vec::new(),
                normalization_count: block.norms.len() as u64,
            };
            if let Some(prediction) = &block.prediction {
                layer
                    .input_projections
                    .push(ProjectionTopology::from_spec(&prediction.fusion)?);
                layer.normalization_count += 3;
                output = prediction.output.clone();
            }
            layers.push(layer);
        }
        Ok(TextExecutionTopology {
            eager_layer_workspace: false,
            bf16_expert_panel: None,
            hidden_size: args.hidden_size as u64,
            vocabulary_size: args.vocab_size as u64,
            output_invocations: if prediction { layers.len() as u64 } else { 1 },
            layers,
            output: ProjectionTopology::from_spec(&output)?,
            output_softcap: false,
            iterative: None,
            selected_parameter_promotion_bytes: None,
            selected_parameter_promotion_payloads: Default::default(),
            projection_storage: Default::default(),
            token_attention: None,
            projection_input_normalizations: Default::default(),
            f32_rms_normalization_gains: Default::default(),
            missing: Vec::new(),
        })
    }
}
