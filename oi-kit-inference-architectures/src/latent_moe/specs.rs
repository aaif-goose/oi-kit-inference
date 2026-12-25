//! Typed construction declarations for MLA/MoE target and prediction invocations.

use super::MlaMoeArgs;
use oi_kit_inference_nn::{
    DeclareLogicalParameters, Error, LinearSpec, LogicalParameterDeclaration,
    LowRankProjectionSpec, NormalizationConstructionSpec, ParameterSpec, RotarySpec,
};

pub(super) fn projection_format(
    args: &MlaMoeArgs,
    name: &str,
) -> Result<oi_kit_inference_nn::LinearFormatSpec, Error> {
    let format = crate::linear_format::standard_linear_format(name, args.linear_format_for(name))?;
    if args.static_fp8 && name.starts_with("model.layers.") {
        format.with_arithmetic(oi_kit_inference_nn::LinearArithmetic::StaticE4M3)
    } else {
        Ok(format)
    }
}

pub(super) fn declare_linear_spec(
    args: &MlaMoeArgs,
    name: &str,
    input: i32,
    output: i32,
) -> Result<LinearSpec, Error> {
    let spec = LinearSpec {
        input,
        output,
        weight: ParameterSpec::trainable(name).map_err(Error::backend)?,
        bias: None,
        format: projection_format(args, name)?,
    };
    spec.logical_parameters()?;
    Ok(spec)
}

pub(super) fn declare_normalization_spec(
    args: &MlaMoeArgs,
    name: &str,
    dimensions: i32,
) -> Result<NormalizationConstructionSpec, Error> {
    learned_norm(args, name, dimensions, args.rms_norm_eps)
}

fn learned_norm(
    args: &MlaMoeArgs,
    name: &str,
    dimensions: i32,
    epsilon: f32,
) -> Result<NormalizationConstructionSpec, Error> {
    let mut spec = NormalizationConstructionSpec::learned(
        dimensions,
        epsilon,
        ParameterSpec::trainable(name).map_err(Error::backend)?,
    );
    if args.static_fp8 || args.layout == super::config::MlaLayout::GlmSafeTensors {
        spec.reduction = oi_kit_inference_nn::NormalizationReduction::EightLaneInputPrecision;
    }
    spec.logical_parameters()?;
    Ok(spec)
}

pub(super) fn declare_dense_parameters(
    args: &MlaMoeArgs,
    root: &str,
) -> Result<oi_kit_inference_nn::SplitGatedProductSpec, Error> {
    oi_kit_inference_nn::SplitGatedProductSpec::new(
        declare_linear_spec(
            args,
            &format!("{root}.gate_proj.weight"),
            args.hidden_size,
            args.intermediate_size,
        )?,
        declare_linear_spec(
            args,
            &format!("{root}.up_proj.weight"),
            args.hidden_size,
            args.intermediate_size,
        )?,
        declare_linear_spec(
            args,
            &format!("{root}.down_proj.weight"),
            args.intermediate_size,
            args.hidden_size,
        )?,
        oi_kit_inference_nn::GatedProductPolicy::default(),
    )
}

#[derive(Debug, Clone)]
pub(crate) enum QuerySpec {
    Direct(LinearSpec),
    LowRank(LowRankProjectionSpec),
}
impl DeclareLogicalParameters for QuerySpec {
    fn logical_parameters(&self) -> Result<Vec<LogicalParameterDeclaration<'_>>, Error> {
        match self {
            Self::Direct(spec) => spec.logical_parameters(),
            Self::LowRank(spec) => spec.logical_parameters(),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum LatentProjectionSpec {
    Reconstruct(LinearSpec),
    Absorbed {
        query: LinearSpec,
        value: LinearSpec,
    },
}

impl DeclareLogicalParameters for LatentProjectionSpec {
    fn logical_parameters(&self) -> Result<Vec<LogicalParameterDeclaration<'_>>, Error> {
        match self {
            Self::Reconstruct(kv) => kv.logical_parameters(),
            Self::Absorbed { query, value } => {
                let mut parameters = query.logical_parameters()?;
                parameters.extend(value.logical_parameters()?);
                Ok(parameters)
            }
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct AttentionSpec {
    pub arithmetic: oi_kit_inference_nn::AttentionArithmetic,
    pub query: QuerySpec,
    pub kv_a: LinearSpec,
    pub kv_norm: NormalizationConstructionSpec,
    pub kv_b: LatentProjectionSpec,
    pub output: LinearSpec,
    pub geometry: oi_kit_inference_nn::LatentAttentionGeometry,
    pub rotary: RotarySpec,
    pub scale: f32,
    pub query_scaling: Option<crate::decoder::PositionQueryScaling>,
}
impl DeclareLogicalParameters for AttentionSpec {
    fn logical_parameters(&self) -> Result<Vec<LogicalParameterDeclaration<'_>>, Error> {
        let (query_input, query_output) = match &self.query {
            QuerySpec::Direct(query) => (query.input, query.output),
            QuerySpec::LowRank(query) => (
                query
                    .first
                    .as_ref()
                    .ok_or_else(|| Error::backend("MLA requires its query input projection"))?
                    .input,
                query.second.output,
            ),
        };
        let geometry = self.geometry;
        let reconstruction_matches = match &self.kv_b {
            LatentProjectionSpec::Reconstruct(kv) => {
                kv.input == geometry.latent_dimensions()
                    && kv.output == geometry.reconstruction_width()?
            }
            LatentProjectionSpec::Absorbed { query, value } => {
                query.input == geometry.non_positional_dimensions()
                    && Some(query.output)
                        == geometry.heads().checked_mul(geometry.latent_dimensions())
                    && value.input == geometry.latent_dimensions()
                    && value.output == geometry.value_width()
            }
        };
        if !reconstruction_matches
            || query_input != self.kv_a.input
            || query_output != geometry.query_width()
            || self.kv_a.output != geometry.ingress_width()
            || self.kv_norm.dimensions != geometry.latent_dimensions()
            || self.output.input != geometry.value_width()
            || self.output.output != query_input
            || self.rotary.dimensions != geometry.positional_dimensions()
            || self.rotary.dimensions <= 0
        {
            return Err(Error::backend(
                "MLA query, ingress, reconstruction, residual or rotary geometry mismatch",
            ));
        }
        let mut parameters = self.query.logical_parameters()?;
        parameters.extend(self.kv_a.logical_parameters()?);
        parameters.extend(self.kv_norm.logical_parameters()?);
        parameters.extend(self.kv_b.logical_parameters()?);
        parameters.extend(self.output.logical_parameters()?);
        oi_kit_inference_nn::validate_logical_parameter_topology(&parameters)
            .map_err(Error::from)?;
        Ok(parameters)
    }
}

pub(super) fn declare_attention_spec(
    args: &MlaMoeArgs,
    root: &str,
) -> Result<AttentionSpec, Error> {
    let geometry = oi_kit_inference_nn::LatentAttentionGeometry::new(
        args.num_attention_heads,
        args.qk_nope_head_dim,
        args.qk_rope_head_dim,
        args.v_head_dim,
        args.kv_lora_rank,
    )?;
    let linear = |field: &str, input, output| {
        declare_linear_spec(args, &format!("{root}.{field}.weight"), input, output)
    };
    let rank_epsilon = match args.layout {
        super::config::MlaLayout::GlmSafeTensors => 1e-6,
        _ => args.rms_norm_eps,
    };
    let query = if let Some(rank) = args.q_lora_rank {
        QuerySpec::LowRank(LowRankProjectionSpec {
            first: Some(linear("q_a_proj", args.hidden_size, rank)?),
            normalization: learned_norm(
                args,
                &format!("{root}.q_a_layernorm.weight"),
                rank,
                rank_epsilon,
            )?,
            second: linear("q_b_proj", rank, geometry.query_width())?,
        })
    } else {
        QuerySpec::Direct(linear("q_proj", args.hidden_size, geometry.query_width())?)
    };
    let spec = AttentionSpec {
        arithmetic: if args.static_fp8 {
            oi_kit_inference_nn::AttentionArithmetic::Float32
        } else if args.layout == super::config::MlaLayout::GlmSafeTensors {
            oi_kit_inference_nn::AttentionArithmetic::InputScores
        } else {
            oi_kit_inference_nn::AttentionArithmetic::Fused
        },
        query,
        kv_a: linear(
            "kv_a_proj_with_mqa",
            args.hidden_size,
            geometry.ingress_width(),
        )?,
        kv_norm: learned_norm(
            args,
            &format!("{root}.kv_a_layernorm.weight"),
            geometry.latent_dimensions(),
            rank_epsilon,
        )?,
        kv_b: if args.split_kv {
            LatentProjectionSpec::Absorbed {
                query: linear(
                    "k_b_proj",
                    geometry.non_positional_dimensions(),
                    geometry
                        .heads()
                        .checked_mul(geometry.latent_dimensions())
                        .ok_or_else(|| Error::backend("MLA absorbed query width overflow"))?,
                )?,
                value: linear(
                    "v_b_proj",
                    geometry.latent_dimensions(),
                    geometry.value_width(),
                )?,
            }
        } else {
            LatentProjectionSpec::Reconstruct(linear(
                "kv_b_proj",
                geometry.latent_dimensions(),
                geometry.reconstruction_width()?,
            )?)
        },
        output: linear("o_proj", geometry.value_width(), args.hidden_size)?,
        geometry,
        rotary: RotarySpec {
            arithmetic: if args.static_fp8 {
                oi_kit_inference_nn::RotaryArithmetic::VectorInputProducts
            } else if args.layout == super::config::MlaLayout::GlmSafeTensors {
                oi_kit_inference_nn::RotaryArithmetic::InputProducts
            } else {
                oi_kit_inference_nn::RotaryArithmetic::Native
            },
            dimensions: geometry.positional_dimensions(),
            base: args.rope_theta,
            traditional: args.rope_interleave,
            algorithm: args
                .rope_scaling
                .as_ref()
                .map_or(oi_kit_inference_nn::RotaryAlgorithm::Default, |yarn| {
                    yarn.rotary_algorithm()
                }),
        },
        query_scaling: args.query_scaling,
        scale: (geometry.query_head_dimensions() as f32).sqrt().recip()
            * args
                .rope_scaling
                .as_ref()
                .map_or(1.0, |yarn| yarn.attention_multiplier()),
    };
    spec.logical_parameters()?;
    Ok(spec)
}

#[derive(Debug, Clone)]
pub(crate) struct PredictionSpec {
    pub token_embedding: Option<oi_kit_inference_nn::EmbeddingSpec>,
    pub embedding_norm: NormalizationConstructionSpec,
    pub hidden_norm: NormalizationConstructionSpec,
    pub fusion: LinearSpec,
    pub output_norm: NormalizationConstructionSpec,
    pub output: LinearSpec,
}
impl DeclareLogicalParameters for PredictionSpec {
    fn logical_parameters(&self) -> Result<Vec<LogicalParameterDeclaration<'_>>, Error> {
        let mut parameters = self.embedding_norm.logical_parameters()?;
        if let Some(embedding) = &self.token_embedding {
            parameters.extend(embedding.logical_parameters()?);
        }
        parameters.extend(self.hidden_norm.logical_parameters()?);
        parameters.extend(self.fusion.logical_parameters()?);
        parameters.extend(self.output_norm.logical_parameters()?);
        parameters.extend(self.output.logical_parameters()?);
        oi_kit_inference_nn::validate_logical_parameter_topology(&parameters)
            .map_err(Error::from)?;
        Ok(parameters)
    }
}

pub(super) fn declare_prediction_spec(
    args: &MlaMoeArgs,
    root: &str,
) -> Result<PredictionSpec, Error> {
    let input = args
        .hidden_size
        .checked_mul(2)
        .ok_or_else(|| Error::backend("MLA/MoE prediction fusion width overflowed"))?;
    let token_embedding = if args.layout == super::config::MlaLayout::GlmSafeTensors {
        let name = format!("{root}.embed_tokens.weight");
        Some(oi_kit_inference_nn::EmbeddingSpec {
            f32_lookup: true,
            vocabulary: args.vocab_size,
            dimensions: args.hidden_size,
            weight: ParameterSpec::trainable(&name).map_err(Error::backend)?,
            format: crate::linear_format::standard_linear_format(
                &name,
                args.linear_format_for(&name),
            )?,
        })
    } else {
        None
    };
    let spec = PredictionSpec {
        token_embedding,
        embedding_norm: declare_normalization_spec(
            args,
            &format!("{root}.enorm.weight"),
            args.hidden_size,
        )?,
        hidden_norm: declare_normalization_spec(
            args,
            &format!("{root}.hnorm.weight"),
            args.hidden_size,
        )?,
        fusion: declare_linear_spec(
            args,
            &format!("{root}.eh_proj.weight"),
            input,
            args.hidden_size,
        )?,
        output_norm: declare_normalization_spec(
            args,
            &format!("{root}.shared_head.norm.weight"),
            args.hidden_size,
        )?,
        output: declare_linear_spec(
            args,
            &format!("{root}.shared_head.head.weight"),
            args.hidden_size,
            args.vocab_size,
        )?,
    };
    spec.logical_parameters()?;
    Ok(spec)
}

/// Projects retained scope identities; construction factories are used only at the source boundary.
pub(crate) fn attention_spec(args: &MlaMoeArgs, root: &str) -> Result<AttentionSpec, Error> {
    Ok(args
        .parameters()
        .block(
            root.strip_suffix(".self_attn")
                .ok_or_else(|| Error::backend("unknown MLA/MoE attention root"))?,
        )?
        .attention
        .clone())
}
pub(crate) fn dense_parameters(
    args: &MlaMoeArgs,
    root: &str,
) -> Result<oi_kit_inference_nn::SplitGatedProductSpec, Error> {
    args.parameters()
        .block(
            root.strip_suffix(".mlp")
                .ok_or_else(|| Error::backend("unknown MLA/MoE MLP root"))?,
        )?
        .dense
        .clone()
        .ok_or_else(|| Error::backend("MLA/MoE invocation has no dense scope"))
}
pub(crate) fn prediction_spec(args: &MlaMoeArgs, root: &str) -> Result<PredictionSpec, Error> {
    args.parameters().prediction(root).cloned()
}
pub(crate) fn normalization_spec(
    args: &MlaMoeArgs,
    name: &str,
    dimensions: i32,
) -> Result<NormalizationConstructionSpec, Error> {
    let spec = args.parameters().normalization(name)?;
    if spec.dimensions != dimensions {
        return Err(Error::backend(
            "MLA/MoE normalization geometry differs from retained slot",
        ));
    }
    Ok(spec.clone())
}
