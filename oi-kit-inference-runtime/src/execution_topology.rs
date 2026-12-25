//! Ordinary reusable text-module topology retained by cold preparation.
//!
//! Architecture records describe construction and invocation geometry. Optional
//! backend storage refinements attach only to loaded observations; allocator
//! policy and native hardware selection remain outside this topology.

use oi_kit_inference_checkpoint::LinearFormat;
use oi_kit_inference_nn::{Error, LinearSpec};
use serde::{Deserialize, Serialize};

/// Selected projection geometry and authoritative parameter owner.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectionTopology {
    /// Complete input width.
    pub input: u64,
    /// Output width.
    pub output: u64,
    /// Physical matrix encoding.
    #[serde(with = "linear_format")]
    pub format: LinearFormat,
    /// Maximum number of full scale/bias arrays that may need promotion to
    /// F32 once per selected grouped projection invocation. An older or
    /// unselected report carries no separate allowance.
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    pub shared_affine_gather_companions: u8,
    /// Retained affine reduction and rounding equation.
    #[serde(default, with = "linear_arithmetic")]
    pub arithmetic: oi_kit_inference_nn::LinearArithmetic,
    /// Whether an output bias is applied.
    pub bias: bool,
    /// Canonical parameter identity, preserving explicit aliases.
    pub parameter: String,
}

fn is_zero_u8(value: &u8) -> bool {
    *value == 0
}

impl ProjectionTopology {
    /// Reuses the exact specification consumed by `NeuralBackend::linear`.
    pub fn from_spec(spec: &LinearSpec) -> Result<Self, Error> {
        if spec.input <= 0 || spec.output <= 0 {
            return Err(Error::backend(
                "projection topology dimensions must be positive",
            ));
        }
        Ok(Self {
            shared_affine_gather_companions: 0,
            input: spec.input as u64,
            output: spec.output as u64,
            format: spec.format.encoding(),
            arithmetic: spec.format.arithmetic(),
            bias: spec.bias.is_some(),
            parameter: spec
                .weight
                .alias_of
                .as_ref()
                .unwrap_or(&spec.weight.id)
                .as_str()
                .into(),
        })
    }
}

/// Reusable token-mixer equations selected for a layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TokenMixerTopology {
    /// An ordinary mixer whose invocation geometry is not yet available.
    Unknown {
        /// Concrete missing mechanism, never interpreted as zero work.
        reason: String,
    },
    /// Ordinary grouped-query attention with its selected arithmetic contract.
    Attention {
        /// Query heads.
        query_heads: u64,
        /// Key/value heads.
        kv_heads: u64,
        /// Query/key width per head.
        key_width: u64,
        /// Value width per head.
        value_width: u64,
        /// Preserve the input-dtype score/probability rounding boundaries.
        input_scores: bool,
        /// Widen projected operands and attention intermediates to FP32.
        #[serde(default)]
        float32_attention: bool,
        /// Scores require a tanh cap.
        softcap: bool,
        /// Learned sink logits are present.
        sinks: bool,
        /// Exact split/fused input and output projections in invocation order.
        projections: Vec<ProjectionTopology>,
        /// A sigmoid gate multiplies the attended query features.
        #[serde(default)]
        output_gate: bool,
        /// Q/K normalization is applied before attention.
        query_key_normalization: bool,
        /// Rotary transforms are applied to query and key values.
        rotary: bool,
    },
    /// One rotary key and normalized latent per token, shared across query heads.
    LatentAttention {
        /// Number of query heads on this invocation.
        heads: u64,
        /// Width of the optional normalized low-rank query.
        query_rank: Option<u64>,
        /// Shared compressed key/value width.
        latent: u64,
        /// Position-independent query/key channels per head.
        non_rotary: u64,
        /// Rotary query/key channels per head.
        rotary: u64,
        /// Output value channels per head.
        value: u64,
        /// Preserve input precision at the score and probability boundaries.
        input_scores: bool,
        /// Project each head into and out of latent space around attention.
        absorbed: bool,
        /// Query, latent ingress, reconstruction or per-head banks, and output.
        projections: Vec<ProjectionTopology>,
    },
    /// Selected-position attention with bounded selector and gathered K/V rows.
    IndexedAttention {
        /// Number of query heads.
        query_heads: u64,
        /// Number of distinct key/value heads.
        kv_heads: u64,
        /// Key and value dimensions per head.
        head_width: u64,
        /// Padded selected positions per query.
        max_slots: u64,
        /// Admitted position selection and projection workspace per invocation.
        selection_workspace_bytes: u64,
        /// Native gather and attention finish one query before the next.
        serial_rows: bool,
        /// Selected affine projections in invocation order.
        projections: Vec<ProjectionTopology>,
    },
    /// Projected features feeding a causal depthwise convolution.
    ProjectedConvolution {
        /// Width of the flattened residual streams.
        channels: u64,
        /// Causal convolution kernel width.
        kernel: u64,
        /// Token spacing of convolution taps.
        dilation: u64,
        /// Selected affine projections in invocation order.
        projections: Vec<ProjectionTopology>,
    },
    /// Gated-delta recurrence with FP32 normalized Q/K and accumulated state.
    GatedDelta {
        /// Selected scan workspace and completion schedule reported by the backend.
        #[serde(default)]
        scan: Option<oi_kit_inference_core::recurrent::GatedDeltaScanWorkspace>,
        /// Heads after query/key expansion.
        value_heads: u64,
        /// Recurrent matrix key width.
        key_width: u64,
        /// Recurrent matrix value width.
        value_width: u64,
        /// QKV convolution channels before head expansion.
        convolution_channels: u64,
        /// Causal convolution kernel width.
        kernel: u64,
        /// Input QKV, gate, update, decay and output projections.
        projections: Vec<ProjectionTopology>,
    },
    /// Three-way gated causal convolution and output projection.
    GatedConvolution {
        /// Independent convolution channels.
        channels: u64,
        /// Causal kernel width.
        kernel: u64,
        /// Spacing between consecutive kernel taps in token positions.
        dilation: u64,
        /// Input and output projections in invocation order.
        projections: Vec<ProjectionTopology>,
    },
}

/// Feed-forward equations composed with a token mixer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FeedForwardTopology {
    /// A standalone mixer unit has no feed-forward invocation.
    None,
    /// Independent branches whose hidden-width outputs are added.
    Additive {
        /// Branch equations in invocation order.
        branches: Vec<FeedForwardTopology>,
    },
    /// Split or fused gated product followed by an output projection.
    Gated {
        /// Width of the gated intermediate.
        intermediate_size: u64,
        /// Exact input and output projections in invocation order.
        projections: Vec<ProjectionTopology>,
    },
    /// Top-k routing into a packed gated-product expert bank.
    Routed {
        /// Available expert count.
        experts: u64,
        /// Selected experts per input row.
        selected: u64,
        /// Intermediate width within each expert.
        intermediate_size: u64,
        /// Router projection before scoring and selection.
        router: ProjectionTopology,
        /// Packed bank projections, with dimensions per expert.
        projections: Vec<ProjectionTopology>,
    },
    /// A mechanism not yet described by ordinary preparation.
    Unknown {
        /// Concrete missing invocation fact; never interpreted as zero work.
        reason: String,
    },
}

impl FeedForwardTopology {
    /// Visits leaf mechanisms in invocation order, preserving additive storage.
    pub fn components(&self) -> Vec<&Self> {
        match self {
            Self::Additive { branches } => branches.iter().flat_map(Self::components).collect(),
            _ => vec![self],
        }
    }

    /// Applies selected materialization facts to every projection owner.
    pub fn visit_projections_mut(&mut self, visitor: &mut impl FnMut(&mut ProjectionTopology)) {
        match self {
            Self::Additive { branches } => {
                for branch in branches {
                    branch.visit_projections_mut(visitor);
                }
            }
            Self::Gated { projections, .. } => projections.iter_mut().for_each(visitor),
            Self::Routed {
                router,
                projections,
                ..
            } => {
                visitor(router);
                projections.iter_mut().for_each(visitor);
            }
            Self::None | Self::Unknown { .. } => {}
        }
    }
    /// Derives invocation geometry from the exact selector and expert construction specs.
    pub fn from_grouped_specs(
        selector: &oi_kit_inference_nn::TopKGroupSelectorSpec,
        bank: &oi_kit_inference_nn::GroupedGatedProductSpec,
    ) -> Result<Self, Error> {
        bank.validate()?;
        selector.validate()?;
        if selector.selection().group_count() != bank.group_count() {
            return Err(Error::backend("selector and bank group counts disagree"));
        }
        let oi_kit_inference_nn::GatedProductGroupLayout::Packed { gate_up, down } = bank.layout()
        else {
            return Ok(Self::Unknown { reason: "independently materialized grouped parameters need invocation and reduction topology".into() });
        };
        let projection = |spec: &oi_kit_inference_nn::GroupedProjectionSpec,
                          input: i32,
                          output: i32| ProjectionTopology {
            shared_affine_gather_companions: 0,
            arithmetic: oi_kit_inference_nn::LinearArithmetic::Native,
            input: input as u64,
            output: output as u64,
            format: spec.format().encoding(),
            bias: spec.bias().is_some(),
            parameter: spec
                .weight()
                .alias_of
                .as_ref()
                .unwrap_or(&spec.weight().id)
                .as_str()
                .into(),
        };
        let doubled = bank
            .intermediate_dimensions()
            .checked_mul(2)
            .ok_or_else(|| Error::backend("grouped gate/up width overflow"))?;
        Ok(Self::Routed {
            experts: bank.group_count() as u64,
            selected: selector.selection().top_k() as u64,
            intermediate_size: bank.intermediate_dimensions() as u64,
            router: ProjectionTopology {
                shared_affine_gather_companions: 0,
                arithmetic: oi_kit_inference_nn::LinearArithmetic::Native,
                input: selector.input_dimensions() as u64,
                output: selector.selection().group_count() as u64,
                format: selector.format().encoding(),
                bias: selector.bias().is_some(),
                parameter: selector
                    .weight()
                    .alias_of
                    .as_ref()
                    .unwrap_or(&selector.weight().id)
                    .as_str()
                    .into(),
            },
            projections: vec![
                projection(gate_up, bank.input_dimensions(), doubled),
                projection(
                    down,
                    bank.intermediate_dimensions(),
                    bank.output_dimensions(),
                ),
            ],
        })
    }
}

/// One sequential residual block using the reusable mechanisms above.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextLayerTopology {
    /// Additional per-token FP32 activation elements from the selected equations.
    pub auxiliary_row_elements: u64,
    /// Affine operations in auxiliary residual, gating and lexical paths.
    pub auxiliary_projections: Vec<ProjectionTopology>,
    /// Ordered fusion projections applied before the residual block.
    #[serde(default)]
    pub input_projections: Vec<ProjectionTopology>,
    /// Stateful token mixing.
    pub mixer: TokenMixerTopology,
    /// Dense or routed feed-forward execution.
    pub feed_forward: FeedForwardTopology,
    /// Hidden-width normalization invocations (Q/K norms are described above).
    pub normalization_count: u64,
}

/// Whole-canvas operations retained alongside an ordinary shared text stack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IterativeWorkspaceTopology {
    /// Each mixer reads the corresponding state layer's retained prefix plus
    /// its current query rows, including during authoritative context updates.
    #[serde(default)]
    pub uses_retained_layer_windows: bool,
    /// Authoritative context appends return normalized hidden states and skip
    /// the vocabulary readout. Absent evidence retains the logits allowance.
    #[serde(default)]
    pub context_returns_hidden_states: bool,
    /// Canvas rows evaluated together, independently of committed output count.
    pub query_rows: u64,
    /// Feedback projections applied before the residual stack.
    pub conditioning: Vec<ProjectionTopology>,
    /// Gated intermediate width of the feedback module.
    pub intermediate_size: u64,
    /// Calibrated simultaneous full-vocabulary FP32 score-buffer allowance.
    pub score_buffer_copies: u64,
}

impl IterativeWorkspaceTopology {
    /// FP32 score, feedback and processing copies, including three copies for
    /// fixed-position masks and one-hot feedback.
    pub(crate) fn score_bytes_per_entry(
        &self,
    ) -> Result<u64, oi_kit_inference_core::CapabilityError> {
        self.score_buffer_copies
            .checked_add(3)
            .and_then(|n| n.checked_mul(4))
            .ok_or(oi_kit_inference_core::CapabilityError::ArithmeticOverflow {
                operation: "iterative score storage per vocabulary entry",
            })
    }
}

/// Plain-token attention whose Q/K/V operators preserve the embedding type for
/// compatible parameter representations, including across residual layers.
/// Plain prefill uses no mask or boolean visibility. The architecture declares
/// the lookup owner and selection resolves its physical operand representation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenAttentionFlow {
    /// The first attention projection produces only queries. Its backing and
    /// the query norm/rotary results have no consumer outside this attention
    /// call. Cached or published keys and values have separate producers.
    #[serde(default)]
    pub private_query_path: bool,
    /// Plain-token visibility has one physical head. Windowed attention takes
    /// a suffix view of this same backing before the native head broadcast.
    #[serde(default)]
    pub shared_head_visibility: bool,
    /// All routed banks receive the token operand dtype and return the combined
    /// token rows using ordinary GELU and group-ordered reduction with F32 coefficients.
    #[serde(default)]
    pub ordered_token_experts: bool,
    /// Physical reduction selected for the local immutable, resident token path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub indexed_expert_reduction: Option<oi_kit_inference_core::admission::IndexedExpertReduction>,
    /// Canonical vocabulary parameter used by token ingress.
    pub embedding: String,
    /// Uniform selected Q/K/V dtype, absent until the complete flow is proven.
    pub element: Option<oi_kit_inference_core::checkpoint::TensorDtype>,
}

/// Ordinary construction topology for one target or prediction execution stack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextExecutionTopology {
    /// A completed layer releases its operator temporaries before the next layer.
    pub eager_layer_workspace: bool,
    /// Selected backend layout for packed routed BF16 operands.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bf16_expert_panel: Option<oi_kit_inference_core::admission::Bf16ExpertPanel>,
    /// Optional whole-canvas feedback and sampling geometry.
    #[serde(default)]
    pub iterative: Option<IterativeWorkspaceTopology>,
    /// Residual stream width.
    pub hidden_size: u64,
    /// Output vocabulary width.
    pub vocabulary_size: u64,
    /// Ordered layer invocations; shared parameters keep their original identities.
    pub layers: Vec<TextLayerTopology>,
    /// Output projection, including the tied embedding owner when applicable.
    pub output: ProjectionTopology,
    /// Number of output projection invocations in this execution stack.
    #[serde(default = "one_output_invocation")]
    pub output_invocations: u64,
    /// Final vocabulary logits require a tanh cap.
    #[serde(default)]
    pub output_softcap: bool,
    /// Potential F32 parameter conversion payload from selected physical tasks.
    #[serde(default)]
    pub selected_parameter_promotion_bytes: Option<u64>,
    /// Canonical selected task identities for the promotion payload above.
    /// Empty means attribution is unavailable, so observed conversions cannot credit it.
    #[serde(default)]
    pub selected_parameter_promotion_payloads: std::collections::BTreeMap<String, u64>,
    /// Optional token-to-attention operand flow for ordinary contiguous prefill.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_attention: Option<TokenAttentionFlow>,
    /// Architecture dtype-flow declarations. For each ordinary projection owner,
    /// all listed ungrouped learned RMS gains must produce F32 for its input to
    /// be F32. The equations between normalization and projection must preserve
    /// that dtype. List every source when an owner has multiple invocations.
    /// Absence means unknown; state storage width is not an activation contract.
    #[serde(default)]
    pub projection_input_normalizations: std::collections::BTreeMap<String, Vec<String>>,
    /// Backend observations: these bound gains make ungrouped learned RMS output
    /// F32 for every supported floating activation dtype, without evaluation.
    #[serde(default)]
    pub f32_rms_normalization_gains: std::collections::BTreeSet<String>,
    /// Current backend binding facts. Cold/older reports default to no coverage.
    #[serde(default)]
    pub projection_storage: std::collections::BTreeMap<
        String,
        oi_kit_inference_core::residency::projection::ProjectionStorageFacts,
    >,
    /// Additional unsupported module equations or invocation facts.
    pub missing: Vec<String>,
}

fn one_output_invocation() -> u64 {
    1
}

impl TextExecutionTopology {
    /// Visits every projection, including feedback and additive feed-forward branches.
    pub fn visit_projections_mut(&mut self, mut visit: impl FnMut(&mut ProjectionTopology)) {
        visit(&mut self.output);
        if let Some(iteration) = &mut self.iterative {
            iteration.conditioning.iter_mut().for_each(&mut visit);
        }
        for layer in &mut self.layers {
            layer
                .input_projections
                .iter_mut()
                .chain(&mut layer.auxiliary_projections)
                .for_each(&mut visit);
            match &mut layer.mixer {
                TokenMixerTopology::IndexedAttention { projections, .. }
                | TokenMixerTopology::ProjectedConvolution { projections, .. }
                | TokenMixerTopology::Attention { projections, .. }
                | TokenMixerTopology::LatentAttention { projections, .. }
                | TokenMixerTopology::GatedDelta { projections, .. }
                | TokenMixerTopology::GatedConvolution { projections, .. } => {
                    projections.iter_mut().for_each(&mut visit);
                }
                TokenMixerTopology::Unknown { .. } => {}
            }
            layer.feed_forward.visit_projections_mut(&mut visit);
        }
    }
}

// Checkpoint formats deliberately have no frontend serde dependency. Preserve the
// full encoding here using the GGML wire code rather than a lossy debug string.
mod linear_format {
    use super::*;
    use oi_kit_inference_checkpoint::{BlockFp8Format, BlockFp8ScaleEncoding, WeightQuantization};
    #[derive(Serialize, Deserialize)]
    #[serde(tag = "kind", rename_all = "snake_case")]
    enum Wire {
        Dense,
        Quantized {
            quantization: WeightQuantization,
        },
        E4M3BlockFp8 {
            rows: i32,
            columns: i32,
            exponent_scales: bool,
        },
        StaticE4M3 {
            rows: i32,
            columns: i32,
        },
    }
    pub fn serialize<S: serde::Serializer>(
        format: &LinearFormat,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let wire = match *format {
            LinearFormat::Dense => Wire::Dense,
            format @ (LinearFormat::Affine(_)
            | LinearFormat::MxFp4
            | LinearFormat::MxFp8
            | LinearFormat::NvFp4Block
            | LinearFormat::NvFp4
            | LinearFormat::GgufIQuant { .. }) => Wire::Quantized {
                quantization: format
                    .weight_quantization()
                    .expect("matched quantized format"),
            },
            LinearFormat::E4M3BlockFp8(v)
                if v.scale_encoding == BlockFp8ScaleEncoding::StaticBf16Pair =>
            {
                Wire::StaticE4M3 {
                    rows: v.block_rows,
                    columns: v.block_columns,
                }
            }
            LinearFormat::E4M3BlockFp8(v) => Wire::E4M3BlockFp8 {
                rows: v.block_rows,
                columns: v.block_columns,
                exponent_scales: v.scale_encoding == BlockFp8ScaleEncoding::Ue8m0,
            },
        };
        wire.serialize(serializer)
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<LinearFormat, D::Error> {
        let format = match Wire::deserialize(deserializer)? {
            Wire::Dense => LinearFormat::Dense,
            Wire::StaticE4M3 { rows, columns } => LinearFormat::E4M3BlockFp8(BlockFp8Format {
                block_rows: rows,
                block_columns: columns,
                scale_encoding: BlockFp8ScaleEncoding::StaticBf16Pair,
            }),
            Wire::Quantized { quantization } => quantization.into(),
            Wire::E4M3BlockFp8 {
                rows,
                columns,
                exponent_scales,
            } => LinearFormat::E4M3BlockFp8(BlockFp8Format {
                block_rows: rows,
                block_columns: columns,
                scale_encoding: if exponent_scales {
                    BlockFp8ScaleEncoding::Ue8m0
                } else {
                    BlockFp8ScaleEncoding::FloatingPoint
                },
            }),
        };
        format.validate().map_err(serde::de::Error::custom)?;
        Ok(format)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oi_kit_inference_nn::*;

    #[test]
    fn grouped_provider_preserves_routed_geometry_with_selector_modules() {
        let parameter = |name| ParameterSpec::trainable(name).unwrap();
        let format = || LinearFormatSpec::unscaled(LinearFormat::Dense).unwrap();
        let selector = TopKGroupSelectorSpec::new(
            8,
            parameter("router"),
            format(),
            TopKGroupSelectionSpec::new(4, 2, GroupScoring::Softmax, true).unwrap(),
        )
        .unwrap();
        let bank = GroupedGatedProductSpec::new(
            4,
            8,
            16,
            8,
            GatedProductPolicy::ordinary_silu(),
            GatedProductGroupLayout::Packed {
                gate_up: GroupedProjectionSpec::new(parameter("gate_up"), None, format()).unwrap(),
                down: GroupedProjectionSpec::new(parameter("down"), None, format()).unwrap(),
            },
        )
        .unwrap();
        assert!(matches!(
            FeedForwardTopology::from_grouped_specs(&selector, &bank).unwrap(),
            FeedForwardTopology::Routed { .. }
        ));
        let transformed = selector.clone().with_input_transform(
            SelectorInputTransformSpec::new(1e-5, parameter("scale"), true).unwrap(),
        );
        let scaled = selector.with_coefficient_scale(parameter("coefficient"));
        for selector in [transformed, scaled] {
            assert!(matches!(
                FeedForwardTopology::from_grouped_specs(&selector, &bank).unwrap(),
                FeedForwardTopology::Routed {
                    experts: 4,
                    selected: 2,
                    intermediate_size: 16,
                    ..
                }
            ));
        }
    }
}

mod linear_arithmetic {
    use oi_kit_inference_nn::{LinearArithmetic, TensorElementType};
    use serde::{Deserialize, Deserializer, Serializer};
    pub fn serialize<S: Serializer>(
        value: &LinearArithmetic,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(match value {
            LinearArithmetic::Native => "native",
            LinearArithmetic::GgmlBlockDot => "ggml_block_dot",
            LinearArithmetic::Compute(TensorElementType::F32) => "float32",
            LinearArithmetic::Compute(TensorElementType::F16) => "float16",
            LinearArithmetic::Compute(TensorElementType::Bf16) => "bfloat16",
            LinearArithmetic::Compute(_) => {
                return Err(serde::ser::Error::custom(
                    "projection compute precision must be floating",
                ))
            }
            LinearArithmetic::RowMajorAffine => "row_major_affine",
            LinearArithmetic::StaticE4M3 => "static_e4m3",
            LinearArithmetic::ChannelMajorAffine => "channel_major_affine",
            LinearArithmetic::Q8Blocks(oi_kit_inference_nn::Q8BlockReduction::Serial) => {
                "q8_block_serial"
            }
            LinearArithmetic::Q8Blocks(oi_kit_inference_nn::Q8BlockReduction::Pairs) => {
                "q8_block_pairs"
            }
        })
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<LinearArithmetic, D::Error> {
        match String::deserialize(deserializer)?.as_str() {
            "native" => Ok(LinearArithmetic::Native),
            "ggml_block_dot" => Ok(LinearArithmetic::GgmlBlockDot),
            "float32" => Ok(LinearArithmetic::Compute(TensorElementType::F32)),
            "float16" => Ok(LinearArithmetic::Compute(TensorElementType::F16)),
            "bfloat16" => Ok(LinearArithmetic::Compute(TensorElementType::Bf16)),
            "q8_block_serial" => Ok(LinearArithmetic::Q8Blocks(
                oi_kit_inference_nn::Q8BlockReduction::Serial,
            )),
            "q8_block_pairs" => Ok(LinearArithmetic::Q8Blocks(
                oi_kit_inference_nn::Q8BlockReduction::Pairs,
            )),
            "row_major_affine" => Ok(LinearArithmetic::RowMajorAffine),
            "static_e4m3" => Ok(LinearArithmetic::StaticE4M3),
            "channel_major_affine" => Ok(LinearArithmetic::ChannelMajorAffine),
            _ => Err(serde::de::Error::custom("unknown projection arithmetic")),
        }
    }
}
