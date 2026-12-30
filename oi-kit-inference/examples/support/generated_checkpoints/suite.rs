realtime! {
#[cfg(feature = "audio")]
#[path = "audio.rs"]
mod audio;
#[path = "categorical.rs"]
mod categorical;
}
#[path = "dense_profiles.rs"]
mod dense_profiles;
#[path = "diffusion.rs"]
mod diffusion;
#[path = "causal.rs"]
mod fixtures;
#[path = "flash_next.rs"]
mod flash_next;
#[path = "flash_next_gguf.rs"]
mod flash_next_gguf;
#[path = "gemma4_gguf.rs"]
mod gemma4_gguf;
#[path = "inkling.rs"]
mod inkling;
#[path = "inkling2.rs"]
mod inkling2;
#[path = "lfm2_gguf.rs"]
mod lfm2_gguf;
#[cfg(feature = "image")]
#[path = "multimodal.rs"]
mod multimodal;
#[path = "muse_gguf.rs"]
mod muse_gguf;
#[path = "muse_glimmer_gguf.rs"]
mod muse_glimmer_gguf;
#[path = "packed_profiles.rs"]
mod packed_profiles;

#[cfg(feature = "image")]
#[path = "qwen35_gguf.rs"]
mod qwen35_gguf;

#[path = "voicechat.rs"]
mod voicechat;

#[path = "deepseek_draft.rs"]
mod deepseek_draft;
#[path = "speculative.rs"]
mod speculative;

use anyhow::{ensure, Context, Result};
use backend::{NativeTensor, Runtime, TextDriver};
use oi_kit_inference::api::{inspect_artifact, ArtifactSource, PreparedTextModel};
use oi_kit_inference_architectures::configuration::ModelKind;
use oi_kit_inference_core::{
    ArtifactFormat, ExecutionPlan, InputModality, PreparedInputPart, PreparedInputPayload,
};
use oi_kit_inference_evaluation::compare_checkpoint_logit_rows;
use oi_kit_inference_gguf::GgmlType;
use oi_kit_inference_runtime::text_session_driver::{PreparedTextPrompt, TextPromptView};
use std::path::{Path, PathBuf};

fn parallel_request(
    rank: Option<oi_kit_inference_core::ParallelRankTopology>,
) -> Result<Option<oi_kit_inference_runtime::ParallelLoadRequest>> {
    rank.map(|rank| -> Result<_> {
        use oi_kit_inference_core::communication::{
            CommunicationCompletionPolicy, PipelineActivationDtype,
        };
        use oi_kit_inference_runtime::{ParallelLoadRequest, PipelineWireContract};
        Ok(ParallelLoadRequest::new(
            rank,
            PipelineWireContract::new(PipelineActivationDtype::Float32),
            1,
            32,
            CommunicationCompletionPolicy::new(
                std::time::Duration::from_secs(30),
                oi_kit_inference_core::CompletionCancellationMode::QuarantineUntilComplete,
            )?,
        )?)
    })
    .transpose()
}

// Keep the sample phase in FP32 and use the same sine implementation
// everywhere. Even one ULP of PCM can change discrete log-mel inputs.
fn audio_sample(index: usize) -> f32 {
    libm::sinf(index as f32 * 0.11) * 0.15
}

#[derive(Clone, Copy)]
enum Encoding {
    F32,
    Bf16,
    MuseSparkBf16,
    GlimmerPacked(bool),
    MuseSparkNvFp4(usize),
    MuseSparkMlx(&'static str),
    MuseGlimmerMlx(&'static str),
    DiffusionGemmaMlx(&'static str),
    MuseSparkGguf(muse_gguf::SparkGguf),
    NemotronMoeBf16,
    LfmMoeBf16,
    Lfm2Gguf(&'static str),
    Lfm2MoeMlx(i32),
    Lfm3OptiQ,
    K2Mlx(i32),
    NanbeigeOptiQ,
    GptOssGguf,
    PublishedTextGguf(&'static str),
    RoutedQ4,
    IndependentQ2,
    Qwen3MoeMlx(&'static str),
    Inkling2Mixed,
    Inkling2Mlx(inkling2::MlxLayout),
    Inkling2Iq4Nl,
    Inkling2NvFp4,
    Inkling2Unsloth(inkling2::UnslothGguf),
    InklingBf16,
    InklingNvFp4,
    InklingMlxMxFp4,
    InklingGgufMxFp4,
    InklingGgufUd(inkling::PublishedGguf),
    Gemma4Qat,
    Gemma4MixedFp8NvFp4,
    Gemma4Q4Zero,
    Gemma4Unsloth(&'static str, GgmlType),
    FlashNextBf16,
    FlashNextFp8,
    FlashNextAffineTable(i32, bool),
    FlashNextMlx(flash_next::MlxEdition),
    MlxAffine(i32),
    GlmMlx(&'static str),
    GlmCompressed(bool),
    Affine4,
    Affine4G32,
    OptiQ4,
    Affine5,
    Affine6,
    Affine8,
    MxFp4,
    MxFp8,
    NvFp4Block,
    BlockFp8,
    StaticFp8 { dequantize: bool },
    V4Mixed,
    V4Mlx(&'static str),
    V4Fp8,
    V4GgufMx,
    V4GgufQ2,
    V4GgufQ2Small,
    V4PublisherGguf(fixtures::V4PublisherGguf),
    GgufF16,
    GgufBf16,
    QadQ4Zero,
    Lfm3NvFp4,
    Q8,
    Q4Zero,
    Q5Zero,
    Q2K,
    Q3Km,
    Q4Km,
    Q5Km,
    Q6K,
}

impl Encoding {
    fn gemma4_mlx_storage(self) -> Option<oi_kit_inference_checkpoint::WeightQuantization> {
        use oi_kit_inference_checkpoint::{AffineQuantization, WeightQuantization};
        let bits = match self {
            Self::Affine4 | Self::OptiQ4 => 4,
            Self::MlxAffine(bits) => bits,
            Self::Affine4G32 => {
                return Some(WeightQuantization::Affine(
                    AffineQuantization::new(32, 4).expect("fixture encoding"),
                ));
            }
            Self::Affine5 => 5,
            Self::Affine6 => 6,
            Self::Affine8 => 8,
            Self::MxFp4 => return Some(WeightQuantization::MxFp4),
            Self::MxFp8 => return Some(WeightQuantization::MxFp8),
            Self::NvFp4Block => return Some(WeightQuantization::NvFp4Block),
            _ => return None,
        };
        Some(WeightQuantization::Affine(
            AffineQuantization::new(64, bits).expect("fixture encoding"),
        ))
    }

    fn label(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::Bf16 => "BF16",
            Self::MuseSparkBf16 => "BF16-F32-ROUTER",
            Self::GlimmerPacked(true) => "MIXED_PRECISION",
            Self::GlimmerPacked(false) => "INT4",
            Self::MuseSparkNvFp4(_) => "NVFP4",
            Self::MuseSparkMlx(profile) => match profile {
                "3bit" => "MLX-AFFINE3-G64",
                "4bit" => "MLX-AFFINE4-G64",
                "oq3e" => "MLX-OQ3E",
                _ => "MLX-OQ4E",
            },
            Self::MuseSparkGguf(profile) => profile.label,
            Self::NemotronMoeBf16 => "BF16-F32-RECURRENT-AND-ROUTER",
            Self::LfmMoeBf16 => "BF16-F32-EXPERT-BIAS",
            Self::Lfm2Gguf(label) => label,
            Self::Lfm2MoeMlx(bits) => match bits {
                3 => "MLX-AFFINE3-G64-ROUTER8",
                4 => "MLX-AFFINE4-G64-ROUTER8",
                5 => "MLX-AFFINE5-G64-ROUTER8",
                6 => "MLX-AFFINE6-G64-ROUTER8",
                _ => "MLX-AFFINE8-G64-ROUTER8",
            },
            Self::Lfm3OptiQ => "MLX-OPTIQ4-G64",
            Self::K2Mlx(bits) => match bits {
                4 => "MLX-AFFINE4-G32-MLP-AFFINE8-G64",
                6 => "MLX-OPTIMAL6-G64",
                _ => "MLX-AFFINE8-G64",
            },
            Self::NanbeigeOptiQ => "MLX-OPTIQ4-G64",
            Self::GptOssGguf => "MXFP4",
            Self::PublishedTextGguf(label) => label,
            Self::RoutedQ4 => "Q4_K_M",
            Self::Qwen3MoeMlx(profile) => match profile {
                "3bit" => "MLX-AFFINE3-G64",
                "4bit" => "MLX-AFFINE4-G64",
                "6bit" => "MLX-AFFINE6-G64",
                "8bit" => "MLX-AFFINE8-G64",
                "odwq" => "MLX-AFFINE4-G64-ROUTER8",
                _ => "MLX-AFFINE3-4-G64",
            },
            Self::Inkling2Mixed => "NVFP4-MXFP8",
            Self::Inkling2Mlx(inkling2::MlxLayout::Split { optiq: false }) => {
                "MLX-AFFINE4-NVFP4-MXFP8"
            }
            Self::Inkling2Mlx(inkling2::MlxLayout::Split { optiq: true }) => {
                "MLX-OPTIQ4-NVFP4-MXFP8"
            }
            Self::Inkling2Mlx(inkling2::MlxLayout::Fused { expert_bits: 2 }) => {
                "MLX-AFFINE2-AFFINE3"
            }
            Self::Inkling2Mlx(inkling2::MlxLayout::Fused { expert_bits: 3 }) => "MLX-AFFINE3",
            Self::Inkling2Mlx(inkling2::MlxLayout::Fused { .. }) => "MLX-AFFINE4-NVFP4",
            Self::Inkling2Iq4Nl => "IQ4_NL",
            Self::Inkling2NvFp4 => "NVFP4",
            Self::Inkling2Unsloth(profile) => profile.label,
            Self::InklingBf16 => "BF16-F32-ROUTER",
            Self::InklingNvFp4 => "NVFP4",
            Self::InklingMlxMxFp4 => "MXFP4",
            Self::InklingGgufMxFp4 => "MXFP4_MOE",
            Self::InklingGgufUd(profile) => profile.label,
            Self::Gemma4Qat => "Q4_0-Q6_K",
            Self::Gemma4MixedFp8NvFp4 => "FP8-NVFP4",
            Self::Gemma4Q4Zero => "Q4_0-Q8_0",
            Self::Gemma4Unsloth(label, _) => label,
            Self::FlashNextBf16 => "BF16-I64-LEXICAL-CONTROLS",
            Self::FlashNextFp8 => "FP8-BLOCK128-SCALAR-LEXICAL",
            Self::FlashNextAffineTable(4, _) => "MLX-AFFINE4-G32",
            Self::FlashNextAffineTable(6, _) => "MLX-AFFINE6-G32",
            Self::FlashNextAffineTable(..) => "MLX-AFFINE8-G32",
            Self::FlashNextMlx(edition) => edition.label(),
            Self::MlxAffine(bits) => match bits {
                2 => "MLX-AFFINE2-G64",
                3 => "MLX-AFFINE3-G64",
                4 => "MLX-AFFINE4-G64",
                5 => "MLX-AFFINE5-G64",
                6 => "MLX-AFFINE6-G64",
                _ => "MLX-AFFINE8-G64",
            },
            Self::GlmMlx(label) => label,
            Self::GlmCompressed(false) => "FP8-E4M3-CHANNEL",
            Self::GlmCompressed(true) => "NVFP4-FP8-E4M3-CHANNEL",
            Self::Affine4 => "MLX-AFFINE4-G64",
            Self::Affine4G32 => "MLX-AFFINE4-G32",
            Self::OptiQ4 => "MLX-OPTIQ4-G64",
            Self::MuseGlimmerMlx(label) => label,
            Self::DiffusionGemmaMlx(label) => label,
            Self::Affine5 => "MLX-AFFINE5-G64",
            Self::Affine6 => "MLX-AFFINE6-G64",
            Self::Affine8 => "MLX-AFFINE8-G64",
            Self::MxFp4 => "MXFP4",
            Self::MxFp8 => "MXFP8",
            Self::NvFp4Block => "NVFP4",
            Self::BlockFp8 => "FP8-E4M3-BLOCK128",
            Self::StaticFp8 { dequantize: false } => "FP8-E4M3-STATIC",
            Self::StaticFp8 { dequantize: true } => "FP8-E4M3-DEQUANTIZED",
            Self::V4Mixed => "MXFP4-FP8-UE8M0",
            Self::V4Mlx(profile) => match profile {
                "legacy-3bit" => "MLX-AFFINE3-G64",
                "legacy-4bit" => "MLX-AFFINE4-G64",
                "legacy-6bit" => "MLX-AFFINE6-G64",
                "legacy-8bit" => "MLX-AFFINE8-G64",
                "flash-4bit" | "pro-4bit" => "MLX-AFFINE4-G64-MXFP4",
                "flash-5bit" => "MLX-AFFINE5-G64-MXFP4",
                "flash-6bit" => "MLX-AFFINE6-G64-MXFP4",
                "flash-bf16" | "pro-bf16" => "BF16-MXFP4",
                "flash-mtp" => "BF16-MXFP4-MTP-MXFP8-MXFP4",
                "flash-2bit-m-dq" => "MLX-AFFINE8-G64-EXPERT2-G32-G64",
                "flash-2bit-dq" => "MLX-AFFINE4-G64-EXPERT2-SPLIT-G32-G64",
                "flash-3bit-dq" => "MLX-AFFINE8-G64-EXPERT3",
                "mxfp4" => "MXFP4",
                "mxfp8" => "MXFP8-MXFP4",
                "nvfp4" => "NVFP4-MXFP4",
                "mixed-2bit" => "MLX-AFFINE2-G128-MIXED",
                "optiq-2bit" => "MLX-AFFINE2-G128-OPTIQ",
                _ => "MLX-AFFINE8-G64-MXFP4",
            },
            Self::V4Fp8 => "FP8-UE8M0",
            Self::V4GgufMx => "MXFP4",
            Self::V4GgufQ2 => "Q2_K",
            Self::V4GgufQ2Small => "Q2_K_S",
            Self::V4PublisherGguf(profile) => profile.label,
            Self::GgufF16 => "F16",
            Self::GgufBf16 => "BF16",
            Self::QadQ4Zero => "QAD-Q4_0",
            Self::Lfm3NvFp4 => "NVFP4",
            Self::Q8 => "Q8_0",
            Self::Q4Zero => "Q4_0",
            Self::Q5Zero => "Q5_0",
            Self::Q2K | Self::IndependentQ2 => "Q2_K",
            Self::Q3Km => "Q3_K_M",
            Self::Q4Km => "Q4_K_M",
            Self::Q5Km => "Q5_K_M",
            Self::Q6K => "Q6_K",
        }
    }

    fn uses_f32(self, name: &str) -> bool {
        match self {
            Self::F32 => true,
            Self::MuseSparkBf16 => {
                name.ends_with(".mlp.gate.weight")
                    || name.ends_with(".mlp.gate.e_score_correction_bias")
            }
            Self::NemotronMoeBf16 => {
                name.ends_with(".mixer.A_log")
                    || name.ends_with(".mixer.D")
                    || name.ends_with(".mixer.gate.e_score_correction_bias")
            }
            Self::LfmMoeBf16 => name.ends_with(".feed_forward.expert_bias"),
            Self::InklingBf16 | Self::InklingNvFp4 => {
                name.ends_with(".mlp.gate.bias") || name.ends_with(".mlp.gate.global_scale")
            }
            _ => false,
        }
    }

    fn assert_selected(
        self,
        family: &str,
        inspection: &oi_kit_inference::api::ArtifactInspection,
    ) -> Result<()> {
        let projection = if family == "lfm3" {
            "blk.0.shortconv.in_proj.weight"
        } else {
            "blk.0.attn_q.weight"
        };
        let expected = match self {
            Self::V4PublisherGguf(profile) => {
                let checkpoint = inspection
                    .gguf_checkpoint()
                    .context("missing DeepSeek V4 GGUF catalog")?;
                for (key, dtype) in [
                    ("blk.0.ffn_gate_exps.weight", profile.gate),
                    ("blk.0.ffn_down_exps.weight", profile.down),
                    ("blk.0.attn_q_a.weight", profile.query_a),
                    ("output.weight", profile.output),
                ] {
                    ensure!(
                        checkpoint.tensors().any(|entry| {
                            let descriptor = entry.descriptor();
                            descriptor.name == key && descriptor.ggml_type == dtype
                        }),
                        "missing DeepSeek V4 tensor {key} with {dtype:?} encoding"
                    );
                }
                return Ok(());
            }
            Self::MuseSparkGguf(profile) => {
                let checkpoint = inspection
                    .gguf_checkpoint()
                    .context("missing Muse Spark GGUF catalog")?;
                for (key, dtype) in [
                    ("blk.0.ffn_gate_exps.weight", profile.gate),
                    ("blk.0.ffn_down_exps.weight", profile.down),
                    ("blk.0.attn_q.weight", profile.attention),
                ] {
                    ensure!(
                        checkpoint.tensors().any(|entry| {
                            let descriptor = entry.descriptor();
                            descriptor.name == key && descriptor.ggml_type == dtype
                        }),
                        "missing Muse Spark tensor {key} with {dtype:?} encoding"
                    );
                }
                return Ok(());
            }
            Self::Inkling2Unsloth(profile) => {
                let checkpoint = inspection
                    .gguf_checkpoint()
                    .context("missing Inkling 2 GGUF catalog")?;
                for tensor in checkpoint.tensors() {
                    let descriptor = tensor.descriptor();
                    if let Some(expected) = profile.tensor_type(&descriptor.name) {
                        ensure!(
                            descriptor.ggml_type == expected,
                            "expected {expected:?} encoding for {}",
                            descriptor.name
                        );
                    }
                }
                return Ok(());
            }
            Self::Gemma4Qat => &[
                ("token_embd.weight", GgmlType::Q6K),
                ("blk.0.attn_q.weight", GgmlType::Q4_0),
            ][..],
            Self::Gemma4Q4Zero => &[
                ("token_embd.weight", GgmlType::Q8_0),
                ("blk.0.attn_q.weight", GgmlType::Q4_0),
            ][..],
            Self::Q8 => &[(projection, GgmlType::Q8_0)][..],
            Self::InklingGgufMxFp4 => &[
                ("blk.1.ffn_gate_exps.weight", GgmlType::MxFp4),
                ("blk.1.ffn_down_exps.weight", GgmlType::MxFp4),
                (projection, GgmlType::Q8_0),
            ],
            Self::GptOssGguf => &[
                ("blk.0.ffn_gate_exps.weight", GgmlType::MxFp4),
                ("blk.0.ffn_up_exps.weight", GgmlType::MxFp4),
                ("blk.0.ffn_down_exps.weight", GgmlType::MxFp4),
                ("output.weight", GgmlType::Q8_0),
            ],
            Self::PublishedTextGguf(_) => {
                ensure!(
                    inspection.gguf_checkpoint().is_some(),
                    "missing published text GGUF catalog"
                );
                return Ok(());
            }
            Self::GlmMlx(label) => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                let expected = if label == "BF16" { TensorDtype::Bf16 } else { TensorDtype::U32 };
                for key in [
                    "model.layers.0.self_attn.embed_q.weight",
                    "model.layers.0.self_attn.unembed_out.weight",
                    "model.layers.1.mlp.switch_mlp.gate_proj.weight",
                ] {
                    ensure!(
                        inspection.tensors().get(key).is_some_and(|tensor| tensor.dtype == expected),
                        "missing GLM MLX projection {key} with dtype {expected:?}",
                    );
                }
                return Ok(());
            }
            Self::GlmCompressed(nvfp4) => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                let tensors = inspection.tensors();
                ensure!(
                    tensors.get("model.layers.0.self_attn.q_a_proj.weight").is_some_and(
                        |tensor| matches!(&tensor.dtype, TensorDtype::Encoded(name) if name == "F8_E4M3")
                    ),
                    "missing compressed GLM channel-FP8 attention weight",
                );
                if nvfp4 {
                    ensure!(
                        tensors.get("model.layers.2.mlp.experts.0.gate_proj.weight_packed")
                            .is_some_and(|tensor| tensor.dtype == TensorDtype::U8),
                        "missing compressed GLM NVFP4 expert weight",
                    );
                }
                return Ok(());
            }
            Self::RoutedQ4 => &[
                ("blk.0.ffn_gate_exps.weight", GgmlType::Q4K),
                ("blk.0.ffn_down_exps.weight", GgmlType::Q6K),
                ("blk.1.ffn_down_exps.weight", GgmlType::Q4K),
                ("output.weight", GgmlType::Q6K),
            ],
            Self::Gemma4Unsloth(_, query) => {
                let checkpoint = inspection
                    .gguf_checkpoint()
                    .context("missing Gemma 4 GGUF catalog")?;
                ensure!(
                    checkpoint.tensors().any(|entry| {
                        let descriptor = entry.descriptor();
                        descriptor.name == projection && descriptor.ggml_type == query
                    }),
                    "missing Gemma 4 tensor {projection} with {query:?} encoding"
                );
                return Ok(());
            }
            Self::InklingGgufUd(profile) => {
                let checkpoint = inspection
                    .gguf_checkpoint()
                    .context("missing Inkling GGUF catalog")?;
                for key in [
                    "blk.0.attn_q.weight",
                    "blk.0.attn_k.weight",
                    "blk.0.attn_output.weight",
                    "blk.1.ffn_gate_exps.weight",
                    "blk.1.ffn_up_exps.weight",
                    "blk.1.ffn_down_exps.weight",
                    "blk.1.ffn_gate_shexp.weight",
                    "blk.1.ffn_down_shexp.weight",
                ] {
                    let dtype = profile.encoding(key);
                    ensure!(
                        checkpoint.tensors().any(|entry| {
                            let descriptor = entry.descriptor();
                            descriptor.name == key && descriptor.ggml_type == dtype
                        }),
                        "missing {} tensor {key} with {dtype:?} encoding",
                        profile.label
                    );
                }
                return Ok(());
            }
            Self::Inkling2Iq4Nl => &[("blk.0.ffn_gate_up_exps.weight", GgmlType::IQ4NL)],
            Self::Inkling2NvFp4 => &[
                ("blk.0.ffn_gate_up_exps.weight", GgmlType::NvFp4),
                ("blk.0.ffn_down_exps.weight", GgmlType::NvFp4),
                ("blk.5.ffn_gate_up_exps.weight", GgmlType::Q8_0),
            ],
            Self::Q4Zero => &[(projection, GgmlType::Q4_0)][..],
            Self::Q5Zero => &[
                (projection, GgmlType::Q5_0),
                ("token_embd.weight", GgmlType::Q6K),
            ],
            Self::IndependentQ2 => &[
                ("blk.0.ffn_gate.0.weight", GgmlType::Q2K),
                ("blk.0.ffn_up.3.weight", GgmlType::Q2K),
                ("blk.1.ffn_down.7.weight", GgmlType::Q2K),
            ],
            Self::Q2K if family == "mixtral" => {
                let checkpoint = inspection.gguf_checkpoint().context("missing Mixtral GGUF catalog")?;
                ensure!(
                    checkpoint.tensors().any(|tensor| {
                        let descriptor = tensor.descriptor();
                        descriptor.name == "blk.0.ffn_gate_inp.weight"
                            && descriptor.ggml_type == GgmlType::F16
                    }),
                    "expected an F16 Mixtral router"
                );
                &[
                    ("blk.0.ffn_gate_exps.weight", GgmlType::Q2K),
                    ("blk.0.ffn_down_exps.weight", GgmlType::Q3K),
                    ("blk.0.attn_v.weight", GgmlType::Q8_0),
                ]
            }
            Self::Q2K => &[
                (projection, GgmlType::Q2K),
                ("blk.0.ffn_down.weight", GgmlType::Q3K),
                ("blk.0.attn_v.weight", GgmlType::Q4K),
            ],
            Self::Q3Km => &[
                (projection, GgmlType::Q3K),
                ("blk.0.ffn_down.weight", GgmlType::Q5K),
                ("blk.1.ffn_down.weight", GgmlType::Q4K),
            ],
            Self::Q4Km if family == "lfm3" && inspection.gguf_checkpoint().is_some_and(|gguf|
                matches!(gguf.metadata().get("general.basename"), Some(oi_kit_inference_gguf::MetadataValue::String(name)) if matches!(name.as_str(), "LFM3-Omni" | "LFM3-Audio"))
            ) => &[
                (projection, GgmlType::Q6K),
                ("blk.15.shortconv.in_proj.weight", GgmlType::Q4K),
            ],
            Self::Q4Km if family == "diffusion_gemma" => &[
                (projection, GgmlType::Q4K),
                ("blk.0.ffn_down.weight", GgmlType::Q8_0),
                ("self_cond_down.weight", GgmlType::Q5_0),
            ],
            Self::Q5Km if family == "diffusion_gemma" => &[
                (projection, GgmlType::Q5K),
                ("blk.0.ffn_down.weight", GgmlType::Q8_0),
                ("self_cond_down.weight", GgmlType::Q5_1),
            ],
            Self::Q4Km => &[
                (projection, GgmlType::Q4K),
                ("blk.0.ffn_down.weight", GgmlType::Q6K),
            ],
            Self::Q5Km => &[
                (projection, GgmlType::Q5K),
                ("blk.0.ffn_down.weight", GgmlType::Q6K),
            ],
            Self::Q6K => &[(projection, GgmlType::Q6K)],
            Self::V4GgufMx => &[
                ("blk.0.ffn_gate_exps.weight", GgmlType::MxFp4),
                ("blk.0.attn_q_a.weight", GgmlType::Q8_0),
            ],
            Self::V4GgufQ2 => &[
                ("blk.0.ffn_gate_exps.weight", GgmlType::Q2K),
                ("blk.0.ffn_down_exps.weight", GgmlType::MxFp4),
                ("output.weight", GgmlType::Q6K),
            ],
            Self::V4GgufQ2Small => &[
                ("blk.0.ffn_gate_exps.weight", GgmlType::Q2K),
                ("blk.0.ffn_down_exps.weight", GgmlType::Q2K),
                ("output.weight", GgmlType::Q6K),
            ],
            Self::Lfm3NvFp4 => &[
                ("blk.0.ffn_gate.weight", GgmlType::NvFp4),
                ("token_embd.weight", GgmlType::Q8_0),
            ],
            Self::QadQ4Zero => &[
                (projection, GgmlType::Q4_0),
                ("token_embd.weight", GgmlType::Q6K),
            ],
            Self::GgufF16 | Self::GgufBf16 => {
                let storage = if matches!(self, Self::GgufF16) {
                    GgmlType::F16
                } else {
                    GgmlType::Bf16
                };
                let checkpoint = inspection
                    .gguf_checkpoint()
                    .context("missing selected GGUF catalog")?;
                ensure!(
                    checkpoint.tensors().any(|entry| {
                        let descriptor = entry.descriptor();
                        descriptor.name == projection && descriptor.ggml_type == storage
                    }),
                    "expected {storage:?} GGUF projection {projection}"
                );
                return Ok(());
            }
            Self::Affine4 | Self::Affine5 | Self::Affine6 | Self::Affine8 => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                let prefix = "model.layers.0.self_attn.q_proj";
                for (suffix, dtype) in [
                    ("weight", TensorDtype::U32),
                    ("scales", TensorDtype::F16),
                    ("biases", TensorDtype::F16),
                ] {
                    let name = format!("{prefix}.{suffix}");
                    ensure!(
                        inspection
                            .tensors()
                            .get(&name)
                            .is_some_and(|tensor| tensor.dtype == dtype),
                        "expected affine companion {name} with dtype {dtype:?}"
                    );
                }
                return Ok(());
            }
            Self::MxFp8 | Self::NvFp4Block | Self::Affine4G32 => {
                anyhow::bail!("Gemma 4 storage is verified by its generated fixture")
            }
            Self::MxFp4 => {
                let prefix = "model.layers.0.mlp.experts.gate_up_proj";
                for suffix in ["blocks", "scales"] {
                    let name = format!("{prefix}_{suffix}");
                    ensure!(
                        inspection.tensors().get(&name).is_some_and(|tensor| {
                            tensor.dtype == oi_kit_inference_core::checkpoint::TensorDtype::U8
                        }),
                        "expected MXFP4 expert source {name}"
                    );
                }
                return Ok(());
            }
            Self::StaticFp8 { .. } => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                if let Some(tensor)=inspection.tensors().get("layers.0.attention.wq_a.qscale_act"){
                    ensure!(tensor.dtype==TensorDtype::Bf16 && inspection.tensors().get("layers.0.experts.0.w3.qscale_weight").is_some_and(|t|t.dtype==TensorDtype::Bf16),"expected native static FP8 scales");
                    return Ok(());
                }
                let prefix = ["language_model.model", "model.language_model", "model"].into_iter()
                    .flat_map(|root| ["q_proj","q_a_proj"].map(|proj| format!("{root}.layers.0.self_attn.{proj}")))
                    .find(|prefix| inspection.tensors().get(&format!("{prefix}.weight")).is_some())
                    .context("missing static FP8 projection")?;
                let get=|field:&str|inspection.tensors().get(&format!("{prefix}.{field}")).map(|t|&t.dtype);
                ensure!(matches!(get("weight"),Some(TensorDtype::Encoded(name)) if name=="F8_E4M3")
                    && ["activation_scale","weight_scale_inv"].iter().all(|field| get(field)==Some(&TensorDtype::Bf16)), "expected static FP8 weights and both scalar scales");
                return Ok(());
            }
            Self::BlockFp8 => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                if let Some(scale)=inspection.tensors().get("layers.0.attention.wq_b.weight_scale"){
                    ensure!(scale.dtype==TensorDtype::Bf16 && matches!(inspection.tensors().get("layers.0.attention.wq_b.weight").map(|t|&t.dtype),Some(TensorDtype::Encoded(name)) if name=="F8_E4M3"),"expected native block FP8 codes and scales");
                    return Ok(());
                }
                let prefix = "model.layers.0.self_attn.q_a_proj";
                let weight = inspection.tensors().get(&format!("{prefix}.weight"));
                let scale = inspection
                    .tensors()
                    .get(&format!("{prefix}.weight_scale_inv"));
                ensure!(
                    matches!(
                        weight.map(|tensor| &tensor.dtype),
                        Some(TensorDtype::Encoded(name)) if name == "F8_E4M3"
                    ) && scale.is_some_and(|tensor| tensor.dtype == TensorDtype::F32),
                    "expected block-FP8 projection and inverse scales"
                );
                return Ok(());
            }
            Self::Inkling2Mlx(layout) => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                let [attention, experts] = match layout {
                    inkling2::MlxLayout::Split { .. } => [
                        "model.language_model.layers.0.self_attn.q_proj.weight",
                        "model.language_model.layers.0.mlp.experts.gate_up_proj.weight",
                    ],
                    inkling2::MlxLayout::Fused { .. } => [
                        "model.layers.0.attn.in_proj.weight",
                        "model.layers.0.mlp.experts.w13.weight",
                    ],
                };
                for key in ["lm_head.weight", attention, experts] {
                    ensure!(
                        inspection
                            .tensors()
                            .get(key)
                            .is_some_and(|tensor| tensor.dtype == TensorDtype::U32),
                        "expected MLX packed weights at {key}",
                    );
                }
                return Ok(());
            }
            Self::Inkling2Mixed => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                let banks = [
                    (
                        "model.llm.layers.0.mlp.experts.w13_weight",
                        TensorDtype::U8,
                        TensorDtype::Encoded("F8_E4M3".into()),
                    ),
                    (
                        "model.llm.layers.5.mlp.experts.w13_weight",
                        TensorDtype::Encoded("F8_E4M3".into()),
                        TensorDtype::U8,
                    ),
                ];
                for (weight, packed, scale) in banks {
                    for (name, dtype) in [
                        (weight.to_owned(), packed),
                        (format!("{weight}_scale"), scale),
                    ] {
                        ensure!(
                            inspection
                                .tensors()
                                .get(&name)
                                .is_some_and(|tensor| tensor.dtype == dtype),
                            "expected {dtype:?} tensor {name}"
                        );
                    }
                }
                return Ok(());
            }
            Self::MuseSparkMlx(profile) => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                let tensors = inspection.tensors();
                for (name, dtype) in [
                    (
                        "model.language_model.layers.0.self_attn.qkvg_proj.weight",
                        if profile.starts_with("oq") {
                            TensorDtype::U32
                        } else {
                            TensorDtype::Bf16
                        },
                    ),
                    (
                        "model.language_model.layers.1.mlp.experts.gate_proj.weight",
                        TensorDtype::U32,
                    ),
                    (
                        "model.vision_tower.layers.0.attn.qkv_proj.weight",
                        TensorDtype::Bf16,
                    ),
                ] {
                    ensure!(
                        tensors
                            .get(name)
                            .is_some_and(|tensor| tensor.dtype == dtype),
                        "expected Muse Spark MLX source {name}"
                    );
                }
                return Ok(());
            }
            Self::GlimmerPacked(modelopt) => {
                let names = if modelopt {
                    [
                        "lm_head.weight_scale_2",
                        "model.language_model.layers.0.mlp.down_proj.input_scale",
                        "model.vision_tower.layers.0.attn.proj.weight_scale_inv",
                    ]
                } else {
                    [
                        "lm_head.weight_offset",
                        "model.vision_tower.layers.0.attn.k_proj.weight_min",
                        "model.vision_tower.layers.0.attn.v_proj.weight_scale",
                    ]
                };
                for name in names {
                    ensure!(
                        inspection.tensors().get(name).is_some(),
                        "missing packed Glimmer companion {name}"
                    );
                }
                return Ok(());
            }
            Self::MuseSparkNvFp4(first_quantized) => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                let root = format!("model.language_model.layers.{first_quantized}.mlp.experts");
                if first_quantized > 0 {
                    for layer in [0, first_quantized + 1] {
                        let name =
                            format!("model.language_model.layers.{layer}.mlp.experts.gate_up_proj");
                        ensure!(
                            inspection
                                .tensors()
                                .get(&name)
                                .is_some_and(|tensor| tensor.dtype == TensorDtype::Bf16),
                            "expected dense BF16 expert bank at {name}"
                        );
                    }
                }
                for slot in ["gate_up_proj", "down_proj"] {
                    for (suffix, dtype) in [
                        ("", TensorDtype::U8),
                        ("_weight_scale", TensorDtype::Encoded("F8_E4M3".into())),
                        ("_weight_scale_2", TensorDtype::F32),
                        ("_input_scale", TensorDtype::F32),
                    ] {
                        let name = format!("{root}.{slot}{suffix}");
                        ensure!(
                            inspection
                                .tensors()
                                .get(&name)
                                .is_some_and(|tensor| tensor.dtype == dtype),
                            "expected {dtype:?} tensor {name}"
                        );
                    }
                }
                return Ok(());
            }
            Self::Lfm2Gguf(_) => {
                let checkpoint = inspection
                    .gguf_checkpoint()
                    .context("missing LFM2 GGUF catalog")?;
                ensure!(
                    checkpoint
                        .tensors()
                        .any(|entry| entry.descriptor().name == "blk.0.shortconv.conv.weight"),
                    "missing published LFM2 convolution layout"
                );
                return Ok(());
            }
            Self::Qwen3MoeMlx(profile) => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                let (bank, router, down) = match profile {
                    "3bit" => (6, 6, 6),
                    "4bit" => (8, 8, 8),
                    "6bit" => (12, 12, 12),
                    "8bit" => (16, 16, 16),
                    "odwq" => (8, 16, 8),
                    _ => (6, 6, 8),
                };
                for (key, width) in [
                    ("model.layers.0.mlp.switch_mlp.gate_proj.weight", bank),
                    ("model.layers.0.mlp.switch_mlp.down_proj.weight", down),
                    ("model.layers.0.mlp.gate.weight", router),
                ] {
                    ensure!(
                        inspection.tensors().get(key).is_some_and(|tensor| {
                            tensor.dtype == TensorDtype::U32 && tensor.shape.last() == Some(&width)
                        }),
                        "unexpected Qwen MoE packed storage at {key}",
                    );
                }
                return Ok(());
            }
            Self::Lfm2MoeMlx(bits) => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                let router = "model.layers.2.feed_forward.gate";
                let expert = "model.layers.2.feed_forward.switch_mlp.gate_proj";
                for (root, words) in [(router, 16), (expert, 2 * bits as usize)] {
                    for (terminal, dtype, width) in [
                        ("weight", TensorDtype::U32, words),
                        ("scales", TensorDtype::F32, 1),
                        ("biases", TensorDtype::F32, 1),
                    ] {
                        let name = format!("{root}.{terminal}");
                        ensure!(
                            inspection
                                .tensors()
                                .get(&name)
                                .is_some_and(|tensor| tensor.dtype == dtype
                                    && tensor.shape.last() == Some(&width)),
                            "expected packed LFM2 source {name}"
                        );
                    }
                }
                return Ok(());
            }
            Self::Lfm3OptiQ => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                for (name, width) in [
                    ("model.embed_tokens.weight", 16),
                    ("model.layers.0.conv.out_proj.weight", 16),
                    ("model.layers.3.feed_forward.w1.weight", 8),
                ] {
                    ensure!(
                        inspection
                            .tensors()
                            .get(name)
                            .is_some_and(|tensor| tensor.dtype == TensorDtype::U32
                                && tensor.shape.last() == Some(&width)),
                        "expected packed LFM3 source {name}"
                    );
                }
                return Ok(());
            }
            Self::K2Mlx(bits) => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                let vocabulary_words = if bits == 6 { 12 } else { 16 };
                for (name, width) in [
                    ("model.embed_tokens.weight", vocabulary_words),
                    ("model.layers.0.self_attn.q_proj.weight", 16),
                    ("model.layers.1.mlp.gate_proj.weight", 2 * bits as usize),
                ] {
                    ensure!(
                        inspection
                            .tensors()
                            .get(name)
                            .is_some_and(|tensor| tensor.dtype == TensorDtype::U32
                                && tensor.shape.last() == Some(&width)),
                        "expected packed K2 source {name}"
                    );
                }
                return Ok(());
            }
            Self::NanbeigeOptiQ => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                for (name, width) in [
                    ("model.embed_tokens.weight", 48),
                    ("model.layers.0.self_attn.q_proj.weight", 48),
                    ("model.layers.1.self_attn.q_proj.weight", 24),
                ] {
                    ensure!(
                        inspection
                            .tensors()
                            .get(name)
                            .is_some_and(|tensor| tensor.dtype == TensorDtype::U32
                                && tensor.shape.last() == Some(&width)),
                        "expected packed Nanbeige source {name}"
                    );
                }
                return Ok(());
            }
            Self::MuseGlimmerMlx(label) => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                let embedding = if label == "MLX-OPTIQ4-G64" {
                    "model.embed_tokens.weight"
                } else {
                    "language_model.model.embed_tokens.weight"
                };
                for (key, dtype) in [
                    (embedding, TensorDtype::U32),
                    (
                        "vision_tower.patch_embedder.patch_embedding.weight",
                        TensorDtype::Bf16,
                    ),
                ] {
                    ensure!(
                        inspection
                            .tensors()
                            .get(key)
                            .is_some_and(|tensor| tensor.dtype == dtype),
                        "unexpected Glimmer storage for {key}"
                    );
                }
                return Ok(());
            }
            Self::DiffusionGemmaMlx(_) => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                for key in [
                    "model.decoder.embed_tokens.weight",
                    "model.decoder.layers.0.experts.gate_up_proj.weight",
                    "model.decoder.layers.0.experts.down_proj.weight",
                ] {
                    ensure!(
                        inspection
                            .tensors()
                            .get(key)
                            .is_some_and(|tensor| tensor.dtype == TensorDtype::U32),
                        "expected packed DiffusionGemma weight {key}"
                    );
                }
                return Ok(());
            }
            Self::MlxAffine(_) | Self::OptiQ4 => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                let bits = if let Self::MlxAffine(bits) = self {
                    bits
                } else {
                    8
                };
                let prefix = match inspection.configuration().family() {
                    "nemotron_labs_diffusion" | "mistral3" => "language_model.model.embed_tokens",
                    "nemotron_h" => "backbone.embeddings",
                    _ => "model.embed_tokens",
                };
                for (suffix, dtype, width) in [
                    ("weight", TensorDtype::U32, 2 * bits as usize),
                    ("scales", TensorDtype::Bf16, 1),
                    ("biases", TensorDtype::Bf16, 1),
                ] {
                    let name = format!("{prefix}.{suffix}");
                    ensure!(
                        inspection
                            .tensors()
                            .get(&name)
                            .is_some_and(|tensor| tensor.dtype == dtype
                                && tensor.shape.last() == Some(&width)),
                        "expected MLX affine tensor {name}"
                    );
                }
                return Ok(());
            }
            Self::V4Mlx(profile) => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                let (embed, expert) = if profile.starts_with("legacy-") {
                    ("embed.weight", "layers.0.ffn.experts.w1.weight")
                } else {
                    (
                        "model.embed_tokens.weight",
                        "model.layers.0.ffn.switch_mlp.gate_proj.weight",
                    )
                };
                let embed_dtype = if profile.ends_with("-bf16") || profile == "flash-mtp" {
                    TensorDtype::Bf16
                } else {
                    TensorDtype::U32
                };
                for (key, dtype) in [(embed, embed_dtype), (expert, TensorDtype::U32)] {
                    ensure!(
                        inspection
                            .tensors()
                            .get(key)
                            .is_some_and(|tensor| tensor.dtype == dtype),
                        "expected MLX DeepSeek V4 source {key} with dtype {dtype:?}"
                    );
                }
                return Ok(());
            }
            Self::V4Mixed | Self::V4Fp8 => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                let expert = if matches!(self, Self::V4Fp8) {
                    TensorDtype::Encoded("F8_E4M3".into())
                } else {
                    TensorDtype::I8
                };
                for (name, dtype) in [
                    ("layers.0.ffn.experts.0.w1.weight", expert),
                    (
                        "layers.0.attn.wq_a.weight",
                        TensorDtype::Encoded("F8_E4M3".into()),
                    ),
                    (
                        "layers.0.attn.wq_a.scale",
                        TensorDtype::Encoded("F8_E8M0".into()),
                    ),
                    ("layers.0.ffn.gate.tid2eid", TensorDtype::I64),
                ] {
                    ensure!(
                        inspection
                            .tensors()
                            .get(name)
                            .is_some_and(|tensor| tensor.dtype == dtype),
                        "expected {dtype:?} tensor {name}"
                    );
                }
                return Ok(());
            }
            Self::FlashNextMlx(edition) => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                let root = if edition.flat() {
                    "model"
                } else {
                    "language_model.model"
                };
                let mut modules = vec![
                    format!("{root}.embed_tokens"),
                    format!("{root}.layers.0.linear_attn.in_proj_qkv"),
                    format!("{root}.layers.0.mlp.switch_mlp.gate_proj"),
                    format!("{root}.layers.1.self_attn.indexer.index_qk_proj"),
                ];
                if edition.mtp() {
                    modules.push("mtp.layers.0.mlp.switch_mlp.down_proj".into());
                }
                for module in modules {
                    for (suffix, dtype) in [
                        ("weight", TensorDtype::U32),
                        ("scales", TensorDtype::Bf16),
                        ("biases", TensorDtype::Bf16),
                    ] {
                        let name = format!("{module}.{suffix}");
                        ensure!(
                            inspection
                                .tensors()
                                .get(&name)
                                .is_some_and(|tensor| tensor.dtype == dtype),
                            "expected MLX operand {name}"
                        );
                    }
                }
                ensure!(
                    inspection
                        .architecture_plan()
                        .safetensors_architecture()
                        .and_then(|plan| plan.qwen4_exp_target_plan())
                        .is_some_and(|header| header.configuration().prediction.is_some())
                        == edition.mtp(),
                    "unexpected Flash Next prediction admission",
                );
                return Ok(());
            }
            Self::FlashNextAffineTable(_, flat_namespace) => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                let root = if flat_namespace {
                    "model"
                } else {
                    "language_model.model"
                };
                let prefix = format!("{root}.layers.0.ple.ple_embedding.ngram_embedding.shards.0");
                for (slot, dtype) in [
                    ("weight", TensorDtype::U32),
                    ("scales", TensorDtype::Bf16),
                    ("biases", TensorDtype::Bf16),
                ] {
                    let key = format!("{prefix}.{slot}");
                    ensure!(
                        inspection
                            .tensors()
                            .get(&key)
                            .is_some_and(|tensor| tensor.dtype == dtype),
                        "expected affine lexical table tensor {key}",
                    );
                }
                ensure!(
                    inspection
                        .tensors()
                        .get(&format!("{root}.layers.0.linear_attn.conv1d.weight"))
                        .is_some_and(|tensor| tensor.dtype == TensorDtype::Bf16
                            && tensor.shape == [128, 4, 1]),
                    "expected MLX channels-last depthwise kernel",
                );
                ensure!(
                    inspection
                        .tensors()
                        .get("vision_tower.patch_embed.proj.weight")
                        .is_some_and(|tensor| tensor.dtype == TensorDtype::Bf16
                            && tensor.shape == [32, 2, 2, 2, 3]),
                    "expected MLX channels-last vision patch kernel",
                );
                return Ok(());
            }
            Self::FlashNextBf16 | Self::FlashNextFp8 => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                let fp8 = matches!(self, Self::FlashNextFp8);
                let packed = if fp8 {
                    TensorDtype::Encoded("F8_E4M3".into())
                } else {
                    TensorDtype::Bf16
                };
                let expert = if fp8 {
                    "model.language_model.layers.0.mlp.experts.0.gate_proj.weight"
                } else {
                    "model.language_model.layers.0.mlp.experts.gate_up_proj"
                };
                let mut expected = vec![
                    (expert, packed.clone()),
                    ("model.language_model.layers.0.ple.ple_embedding.layer_multipliers", TensorDtype::I64),
                    ("model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_1.weight", packed),
                ];
                if fp8 {
                    expected.extend([
                        ("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv", TensorDtype::F32),
                        ("model.language_model.layers.0.ple.ple_embedding.ngram_embedding.weight_scale", TensorDtype::F32),
                    ]);
                }
                for (name, dtype) in expected {
                    ensure!(
                        inspection
                            .tensors()
                            .get(name)
                            .is_some_and(|tensor| tensor.dtype == dtype),
                        "expected {dtype:?} tensor {name}"
                    );
                }
                return Ok(());
            }
            Self::Gemma4MixedFp8NvFp4 => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                for (suffix, dtype) in [
                    (
                        "self_attn.q_proj.weight",
                        TensorDtype::Encoded("F8_E4M3".into()),
                    ),
                    ("mlp.gate_proj.weight_packed", TensorDtype::U8),
                    ("experts.0.gate_proj.weight_packed", TensorDtype::U8),
                ] {
                    let name = format!("model.language_model.layers.0.{suffix}");
                    ensure!(
                        inspection
                            .tensors()
                            .get(&name)
                            .is_some_and(|tensor| tensor.dtype == dtype),
                        "expected {dtype:?} tensor {name}"
                    );
                }
                return Ok(());
            }
            Self::InklingNvFp4 => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                for projection in ["w13_weight", "w2_weight"] {
                    for (suffix, dtype) in [
                        ("", TensorDtype::U8),
                        (".scale", TensorDtype::Encoded("F8_E4M3".into())),
                        (".scale2", TensorDtype::F32),
                        (".input_amax", TensorDtype::Bf16),
                        (".original_shape", TensorDtype::I64),
                    ] {
                        let name = format!("model.llm.layers.1.mlp.experts.{projection}{suffix}");
                        ensure!(
                            inspection
                                .tensors()
                                .get(&name)
                                .is_some_and(|tensor| tensor.dtype == dtype),
                            "expected physical NVFP4 tensor {name} with dtype {dtype:?}"
                        );
                    }
                }
                return Ok(());
            }
            Self::InklingMlxMxFp4 => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                for (module, slots) in [
                    ("language_model.model.embed_tokens", ["weight", "scales"]),
                    (
                        "language_model.model.layers.1.mlp.switch_mlp.gate_proj",
                        ["weight", "scales"],
                    ),
                    (
                        "language_model.model.layers.1.mlp.shared_experts.down_proj",
                        ["weight", "scales"],
                    ),
                ] {
                    for (slot, dtype) in slots.into_iter().zip([TensorDtype::U32, TensorDtype::U8])
                    {
                        let name = format!("{module}.{slot}");
                        ensure!(
                            inspection
                                .tensors()
                                .get(&name)
                                .is_some_and(|tensor| tensor.dtype == dtype),
                            "expected physical MXFP4 tensor {name} with dtype {dtype:?}"
                        );
                    }
                }
                return Ok(());
            }
            Self::F32
            | Self::Bf16
            | Self::MuseSparkBf16
            | Self::NemotronMoeBf16
            | Self::LfmMoeBf16
            | Self::InklingBf16 => {
                use oi_kit_inference_core::checkpoint::TensorDtype;
                ensure!(
                    inspection.tensors().descriptors().all(|weight| {
                        let dtype = if self.uses_f32(&weight.name) {
                            TensorDtype::F32
                        } else {
                            TensorDtype::Bf16
                        };
                        weight.dtype == dtype
                    }),
                    "unexpected floating dtype in selected checkpoint"
                );
                return Ok(());
            }
        };
        let checkpoint = inspection
            .gguf_checkpoint()
            .context("missing selected GGUF catalog")?;
        for &(name, encoding) in expected {
            ensure!(
                checkpoint.tensors().any(|tensor| {
                    let descriptor = tensor.descriptor();
                    descriptor.name == name
                        && descriptor.ggml_type == encoding
                        && backend::uses_checked_gguf_representation(tensor)
                }),
                "expected a supported representation of selected {encoding:?} tensor {name}"
            );
        }
        Ok(())
    }
}

struct Fixture {
    checkpoint: PathBuf,
    reference_checkpoint: PathBuf,
    format: ArtifactFormat,
    encoding: Encoding,
    family: &'static str,
    vocabulary: usize,
    shards: usize,
}

fn load(path: &Path, fixture: &Fixture, check_encoding: bool) -> Result<Runtime> {
    load_with_residency(path, fixture, check_encoding, Default::default())
}

fn load_with_residency(
    path: &Path,
    fixture: &Fixture,
    check_encoding: bool,
    residency: oi_kit_inference_core::ResidencyPlan,
) -> Result<Runtime> {
    let inspected = inspect_artifact(&ArtifactSource::new(path))?;
    load_inspected(inspected, fixture, check_encoding, residency)
}

fn load_inspected(
    inspected: oi_kit_inference::api::ArtifactInspection,
    fixture: &Fixture,
    check_encoding: bool,
    residency: oi_kit_inference_core::ResidencyPlan,
) -> Result<Runtime> {
    ensure!(
        inspected.format() == fixture.format,
        "unexpected artifact format"
    );
    ensure!(
        inspected.configuration().family() == fixture.family,
        "unexpected architecture {}",
        inspected.configuration().family()
    );
    let prepared = PreparedTextModel::from_artifact(inspected, Default::default())?;
    let (device, factory) = backend::selection()?;
    let plan = ExecutionPlan::fully_resident(device)
        .with_residency(residency)
        .with_prompt_cache_persistence(matches!(fixture.encoding, Encoding::GlimmerPacked(false)));
    let selected = oi_kit_inference_core::select_execution_plan_target(
        &factory,
        &plan,
        prepared.artifact().clone(),
        None,
    )?;
    ensure!(
        selected.report().checkpoint_shards == Some(fixture.shards),
        "unexpected shard count: {:?}",
        selected.report().checkpoint_shards
    );
    if check_encoding {
        fixture
            .encoding
            .assert_selected(fixture.family, selected.inspection())?;
    }
    Ok(
        oi_kit_inference_core::realize_execution_plan_target(&factory, &plan, selected)?
            .install::<TextDriver>()?,
    )
}

#[path = "prefill.rs"]
mod prefill;

fn text_prompt(
    runtime: &Runtime,
    ids: &[i32],
) -> Result<PreparedTextPrompt<backend::DeviceTensor>> {
    let tokens = backend::tokens(runtime, ids)?;
    let parts = [PreparedInputPart::new_with_extents(
        InputModality::Text,
        PreparedInputPayload::TokenIds(tokens),
        [],
        [],
    )?];
    Ok(PreparedTextPrompt::from(TextPromptView::new(&parts)))
}

fn prefill(runtime: &mut Runtime, ids: &[i32]) -> Result<NativeTensor> {
    let input = text_prompt(runtime, ids)?;
    backend::logits(runtime.prefill(input)?.wait()?).context("missing prefill scores")
}

/// Retain the last full-vocabulary prefill row and replay the supplied token
/// IDs through the same session cache, independently of sampled output.
fn cached_rows(
    runtime: &mut Runtime,
    scores: NativeTensor,
    continuation: &[i32],
) -> Result<Vec<Vec<f32>>> {
    use oi_kit_inference_nn::Tensor;
    let vocabulary = usize::try_from(*scores.shape().last().context("missing vocabulary")?)?;
    let mut rows = vec![row(runtime, scores, vocabulary)?];
    for &id in continuation {
        let token = backend::tokens(runtime, &[id])?;
        let scores =
            backend::logits(runtime.decode(token)?.wait()?).context("missing decode scores")?;
        rows.push(row(runtime, scores, vocabulary)?);
    }
    Ok(rows)
}

fn row(runtime: &Runtime, scores: NativeTensor, vocabulary: usize) -> Result<Vec<f32>> {
    let scores = backend::scores(runtime, scores)?;
    ensure!(
        vocabulary > 0 && scores.len() >= vocabulary && scores.len() % vocabulary == 0,
        "unexpected vocabulary axis"
    );
    let row = &scores[scores.len() - vocabulary..];
    ensure!(
        row.iter().all(|value| value.is_finite()),
        "nonfinite scores"
    );
    Ok(row.to_vec())
}

fn greedy(scores: &[f32]) -> usize {
    scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .expect("nonempty vocabulary")
        .0
}

/// Persist the logical prefix, discard the live state, and resume the
/// same continuation. Physical row encodings can differ after restore.
fn restore_prefix(runtime: &mut Runtime, tokens: &[i32]) -> Result<()> {
    use oi_kit_inference_core::{
        backend::TextOperationDriver,
        cache::{PromptCacheDescriptor, PromptCacheOptions, PromptCacheStore},
        AutomaticPromptCacheSession as Cache,
    };
    let directory = tempfile::tempdir()?;
    let store = oi_kit_inference_runtime::DirectoryPromptCacheStore::new(
        directory.path().join("prefix"),
        64 << 20,
    );
    let prefix = tokens
        .iter()
        .copied()
        .map(u32::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    let input = <TextDriver as TextOperationDriver<_>>::prepare_text_prompt(
        runtime.backend(),
        prefix.clone(),
    )?;
    runtime.reset()?;
    runtime.prefill(input)?.wait()?;
    let descriptor = PromptCacheDescriptor::from_model_identity(
        <TextDriver as Cache<_>>::prompt_cache_model_identity(runtime)?,
        "generated-fixture",
        <TextDriver as Cache<_>>::prompt_cache_prefix_fingerprint(runtime, &prefix)?,
        1,
    )?;
    <TextDriver as Cache<_>>::save_prompt_cache(
        runtime,
        &store,
        descriptor.clone(),
        &prefix,
        &PromptCacheOptions::new(None, false)?,
    )?;
    runtime.reset()?;
    let read = store.open()?.context("generated prefix is absent")?;
    <TextDriver as Cache<_>>::restore_prompt_cache(runtime, &*read, &descriptor, &prefix)?;
    Ok(())
}

/// Compare committed decisions to the score consumer on the identical
/// artifact and cached continuation. Keep the final vocabulary ID excluded
/// so a padded projection cannot leak into the admitted domain.
fn greedy_readout(fixture: &Fixture) -> Result<()> {
    use oi_kit_inference_core::{
        resolve_generation_config, GenerationConfigOverrides, TextGeneration, TextGenerationConfig,
        TokenFilter, TokenOutput,
    };
    let mut runtime = load(&fixture.checkpoint, fixture, true)?;
    let prefix = [1, 17, 7, 4, 17];
    let admitted = fixture.vocabulary - 1;
    let mut scores = prefill(&mut runtime, &prefix)?;
    let mut expected = Vec::new();
    for step in 0..3 {
        let values = row(&runtime, scores, fixture.vocabulary)?;
        let token = greedy(&values[..admitted]);
        expected.push(u32::try_from(token)?);
        if step == 2 {
            break;
        }
        let input = backend::tokens(&runtime, &[i32::try_from(token)?])?;
        scores =
            backend::logits(runtime.decode(input)?.wait()?).context("missing decode scores")?;
    }
    runtime.reset()?;
    let config = resolve_generation_config(
        None,
        GenerationConfigOverrides {
            max_new_tokens: Some(expected.len()),
            temperature: Some(0.0),
            repetition_penalty: Some(1.0),
            ..Default::default()
        },
    )?;
    let _recording = oi_kit_inference_core::performance::Recorder::start();
    let output = TextGeneration::with_token_filter(
        &mut runtime,
        prefix.into_iter().map(|id| id as u32).collect(),
        TextGenerationConfig::new(config),
        TokenFilter::allowed(vec![true; admitted])?,
    )?
    .map(|token| Ok(token?.token_id()?))
    .collect::<Result<Vec<_>>>()?;
    ensure!(
        output == expected,
        "greedy decisions {output:?} differ from score rows {expected:?}"
    );
    Ok(())
}

fn causal(fixture: Fixture) -> Result<()> {
    causal_probe(fixture, None, None)
}

fn causal_probe(
    fixture: Fixture,
    audio: Option<&Path>,
    precision: Option<oi_kit_inference::api::DenseActivationPrecision>,
) -> Result<()> {
    let mut actual = match precision {
        Some(precision) => {
            let source = ArtifactSource::new(&fixture.checkpoint);
            let inspected = oi_kit_inference::api::inspect_dense_artifact(&source, precision)?;
            load_inspected(inspected, &fixture, true, Default::default())?
        }
        None => load(&fixture.checkpoint, &fixture, true)?,
    };
    // Compare cache state with the same per-row arithmetic when the backend
    // can retain it across a batch.
    let causal_prefill = |runtime: &mut Runtime, ids: &[i32]| {
        let _projections = backend::scope_scalar_projections(runtime, ids.len() as i32);
        prefill(runtime, ids)
    };
    let prefix = if audio.is_some() {
        vec![1, 0, 62, 61, 60]
    } else if matches!(fixture.encoding, Encoding::GlimmerPacked(_)) {
        // Fill a resident 128-position allocation on the first decode,
        // then grow it while sliding layers have already dropped history.
        // Include visual placeholders in the ID-only request to exercise
        // the publisher's embedding substitution without attached features.
        (1..=127).map(|id| id % 64).collect()
    } else if fixture.family == "deepseek_v4" {
        // Complete a ratio-128 block and select from multiple ratio-four blocks.
        (1..=129).map(|id| id % 64).collect()
    } else {
        vec![1, 17, 7, 4, 17]
    };
    let continuation = if audio.is_some() {
        [0, 61, 62, 60]
    } else {
        [21, 12, 31, 4]
    };
    let decode_scores = |runtime: &mut Runtime, next| {
        let token = backend::tokens(runtime, &[next])?;
        backend::logits(runtime.decode(token)?.wait()?).context("missing decode scores")
    };
    let collect = |runtime: &mut Runtime, scalar: bool| -> Result<Vec<Vec<f32>>> {
        let scores = if scalar {
            causal_prefill(runtime, &prefix)?
        } else {
            prefill(runtime, &prefix)?
        };
        let mut rows = vec![row(runtime, scores, fixture.vocabulary)?];
        for next in continuation {
            let _projections = scalar.then(|| backend::scope_scalar_projections(runtime, 1));
            let scores = decode_scores(runtime, next)?;
            rows.push(row(runtime, scores, fixture.vocabulary)?);
        }
        Ok(rows)
    };
    let observed = collect(&mut actual, false)?;
    let separate_batch = backend::scope_scalar_projections(&actual, prefix.len() as i32).is_some();
    let cache_rows = if separate_batch {
        actual.reset()?;
        collect(&mut actual, true)?
    } else {
        observed.clone()
    };
    check("cache_conformance", "text", || {
        let mut history = prefix.clone();
        for (step, cached) in cache_rows.iter().enumerate() {
            actual.reset()?;
            let scores = causal_prefill(&mut actual, &history)?;
            let expected = row(&actual, scores, fixture.vocabulary)?;
            compare_row("cache conformance", step, cached, expected)?;
            if let Some(next) = continuation.get(step) {
                history.push(*next);
            }
        }
        if matches!(fixture.encoding, Encoding::GlimmerPacked(_))
            && super::selected_device()?.device().starts_with("cpu")
        {
            let mut staged = load_with_residency(
                &fixture.checkpoint,
                &fixture,
                true,
                oi_kit_inference_core::ResidencyPlan::LayerwiseHost {
                    device_layer_window: 1,
                    device_budget_bytes: None,
                    host_budget_bytes: None,
                },
            )?;
            let rows = collect(&mut staged, false)?;
            for (step, (cached, expected)) in rows.iter().zip(&observed).enumerate() {
                compare_row("host layerwise", step, cached, expected.clone())?;
            }
        }
        if matches!(fixture.encoding, Encoding::GlimmerPacked(false)) {
            // Resume on both sides of the 128-token page boundary.
            for consumed in [0, 2] {
                restore_prefix(&mut actual, &history[..prefix.len() + consumed])?;
                for (step, &id) in continuation.iter().enumerate().skip(consumed) {
                    let scores = decode_scores(&mut actual, id)?;
                    let resumed = row(&actual, scores, fixture.vocabulary)?;
                    compare_row("restored prefix", step, &observed[step + 1], resumed)?;
                }
            }
        }
        Ok(())
    });
    if fixture.family == "deepseek_v4" {
        // The ratio-four indexer keeps two entries. Decode the same IDs as
        // the long prompt through completion of the third window, then use
        // the new selection again without completing another window.
        check("publisher_fp32", "pool-transition", || {
            actual.reset()?;
            let (prompt, following) = prefix[..13].split_at(9);
            let scores = prefill(&mut actual, prompt)?;
            let rows = cached_rows(&mut actual, scores, following)?;
            let rows = prefill::with_earlier_rows(&mut actual, prompt, rows)?;
            publisher(
                &fixture.checkpoint,
                fixture.family,
                prompt,
                following,
                &rows,
                "pool-transition",
            )
        });
    }
    let observed = prefill::with_earlier_rows(&mut actual, &prefix, observed);
    drop(actual);
    if fixture.checkpoint != fixture.reference_checkpoint {
        check("storage_equivalence", "text", || {
            let mut storage = load(&fixture.reference_checkpoint, &fixture, false)?;
            let alternate = collect(&mut storage, true)?;
            for (step, expected) in alternate.into_iter().enumerate() {
                compare_row("storage equivalence", step, &cache_rows[step], expected)?;
            }
            Ok(())
        });
    }
    check("publisher_fp32", "text", || {
        publisher(
            audio.unwrap_or(&fixture.checkpoint),
            fixture.family,
            &prefix,
            &continuation,
            &observed?,
            "text",
        )
    });
    Ok(())
}

#[path = "reference.rs"]
mod reference;
use reference::{check, conformance, publisher, publisher_request};

fn compare_row(check: &str, step: usize, actual: &[f32], expected: Vec<f32>) -> Result<()> {
    ensure!(
        !actual.is_empty()
            && expected.len() == actual.len()
            && expected.iter().chain(actual).all(|v| v.is_finite()),
        "{check}: invalid reference row at step {step}"
    );
    let id = greedy(actual);
    let expected_id = greedy(&expected);
    // Native conformance accepts a tie at the maximum. Publisher acceptance
    // compares the exact greedy IDs separately.
    let matches_greedy = expected[id] == expected[expected_id];
    let report = compare_checkpoint_logit_rows(actual.to_vec(), expected, 1, actual.len())?;
    ensure!(
        report.passed && matches_greedy,
        "{check} failed at step {step}, greedy {id} versus {expected_id}: {report:?}"
    );
    println!("{check} step {step}: greedy {id}");
    Ok(())
}

fn affine_bits(width: &str) -> Result<i32> {
    ensure!(
        matches!(width, "2" | "3" | "4" | "5" | "6" | "8"),
        "invalid or noncanonical MLX affine width {width}"
    );
    Ok(width.parse()?)
}

#[path = "calibration.rs"]
mod calibration;

pub(super) fn run(args: &crate::Args) -> Result<()> {
    if let Some(request) = &args.calibration {
        return calibration::run(request);
    }
    fixtures::select_distribution(args.stress);
    exercise(args)?;
    if args.stress {
        fixtures::verify_stress()?;
    }
    if crate::selected_ring_rank().is_none() {
        reference::finish(
            args.recipe
                .as_deref()
                .context("missing checkpoint recipe")?,
        )?;
    }
    Ok(())
}

fn exercise(args: &crate::Args) -> Result<()> {
    let arguments = CaseArguments(args);
    let scratch = tempfile::tempdir()?;
    let recipe = args
        .recipe
        .as_deref()
        .context("missing checkpoint recipe")?;
    let admission = match recipe {
        "voicechat-admission-f32" => Some((None, Encoding::F32)),
        "voicechat-admission-affine4" => Some((Some(4), Encoding::Affine4)),
        "voicechat-admission-affine8" => Some((Some(8), Encoding::Affine8)),
        _ => None,
    };
    if let Some(planned) = args.workload.as_deref() {
        let actual = if admission.is_some() {
            "admission"
        } else {
            "execution"
        };
        ensure!(
            planned == actual,
            "catalog workload {planned} differs from recipe {actual}"
        );
    }
    if let Some((bits, encoding)) = admission {
        arguments.validate_case("nemotron_voicechat", "safetensors", encoding)?;
        return voicechat::admit(scratch.path(), bits);
    }
    if recipe == "voicechat-facade-gguf-f16" {
        arguments.validate_case("nemotron_voicechat", "gguf", Encoding::GgufF16)?;
        return voicechat::facade_gguf(scratch.path(), false);
    }
    if recipe == "voicechat-facade-split-gguf-q4-0" {
        arguments.validate_case("nemotron_voicechat", "gguf", Encoding::Q4Zero)?;
        return voicechat::facade_gguf(scratch.path(), true);
    }
    if let Some((bits, encoding, host_layerwise)) = match recipe {
        "voicechat-facade-f32" => Some((None, Encoding::F32, false)),
        "voicechat-facade-affine4" => Some((Some(4), Encoding::Affine4, false)),
        "voicechat-facade-affine4-host" => Some((Some(4), Encoding::Affine4, true)),
        "voicechat-facade-affine8" => Some((Some(8), Encoding::Affine8, false)),
        _ => None,
    } {
        arguments.validate_case("nemotron_voicechat", "safetensors", encoding)?;
        return voicechat::facade_artifact(scratch.path(), bits, host_layerwise);
    }
    #[cfg(all(feature = "image", feature = "audio"))]
    if let Some((ggml, encoding)) = match recipe {
        "muse-spark-projector-gguf-bf16" => Some((GgmlType::Bf16, Encoding::GgufBf16)),
        "muse-spark-projector-gguf-f16" => Some((GgmlType::F16, Encoding::GgufF16)),
        "muse-spark-projector-gguf-q8-0" => Some((GgmlType::Q8_0, Encoding::Q8)),
        _ => None,
    } {
        arguments.validate_case("muse_spark", "gguf", encoding)?;
        return muse_gguf::spark_projector(scratch.path(), ggml);
    }
    #[cfg(feature = "image")]
    for (prefix, encoding) in [
        ("gemma4-projector-q8-0-", Encoding::Q8),
        ("gemma4-projector-bf16-", Encoding::GgufBf16),
        ("gemma4-projector-f16-", Encoding::GgufF16),
        ("gemma4-projector-f32-", Encoding::F32),
    ] {
        if let Some(profile) = recipe.strip_prefix(prefix) {
            arguments.validate_case("gemma4", "gguf", encoding)?;
            return fixtures::gemma4_community_projector(scratch.path(), profile, encoding);
        }
    }

    #[cfg(all(feature = "image", feature = "audio"))]
    if let Some((encoding, target_encoding)) = match recipe {
        "gemma4-unified-projector-qat" => Some((Encoding::GgufBf16, Encoding::Gemma4Qat)),
        "gemma4-unified-projector-bf16" => Some((Encoding::GgufBf16, Encoding::GgufBf16)),
        "gemma4-unified-projector-q8-0" => Some((Encoding::Q8, Encoding::Q8)),
        "gemma4-unified-projector-f16" => Some((Encoding::GgufF16, Encoding::GgufBf16)),
        "gemma4-unified-projector-f32" => Some((Encoding::F32, Encoding::GgufBf16)),
        _ => None,
    } {
        arguments.validate_case("gemma4", "gguf", encoding)?;
        return fixtures::gemma4_unified_projector(scratch.path(), encoding, target_encoding);
    }

    #[cfg(feature = "audio")]
    #[cfg(feature = "image")]
    if let Some(encoding) = match recipe {
        "gemma4-e2b-projector-gguf-bf16" => Some(Encoding::GgufBf16),
        "gemma4-e2b-projector-gguf-q8-0" => Some(Encoding::Q8),
        "gemma4-e2b-projector-gguf-f16" => Some(Encoding::GgufF16),
        "gemma4-e2b-projector-gguf-f32" => Some(Encoding::F32),
        _ => None,
    } {
        arguments.validate_case("gemma4", "gguf", encoding)?;
        return fixtures::gemma4_projector_gguf(scratch.path(), encoding);
    }

    #[cfg(feature = "image")]
    if recipe == "gemma4-26b-a4b-media-safetensors-unsloth-fp8-nvfp4" {
        arguments.validate_case("gemma4", "safetensors", Encoding::Gemma4MixedFp8NvFp4)?;
        return multimodal::gemma4_safetensors(
            scratch.path(),
            multimodal::Gemma4MediaProfile::Moe,
            multimodal::Gemma4MediaConversion::MixedFp8NvFp4,
        );
    }
    #[cfg(feature = "image")]
    if let Some(profile) = match recipe {
        "gemma4-e2b-media-safetensors-bf16" => Some(multimodal::Gemma4MediaProfile::E2b),
        "gemma4-e4b-media-safetensors-bf16" => Some(multimodal::Gemma4MediaProfile::E4b),
        "gemma4-31b-media-safetensors-bf16" => Some(multimodal::Gemma4MediaProfile::Dense),
        "gemma4-26b-a4b-media-safetensors-bf16" => Some(multimodal::Gemma4MediaProfile::Moe),
        "gemma4-unified-media-safetensors-bf16" => Some(multimodal::Gemma4MediaProfile::Unified),
        _ => None,
    } {
        arguments.validate_case("gemma4", "safetensors", Encoding::Bf16)?;
        return multimodal::gemma4_safetensors(
            scratch.path(),
            profile,
            multimodal::Gemma4MediaConversion::Standard,
        );
    }
    #[cfg(feature = "image")]
    if let Some((variant, model)) = ["unified", "31b", "26b-a4b", "e2b", "e4b"]
        .into_iter()
        .find_map(|model| {
            recipe
                .strip_prefix(&format!("gemma4-{model}-media-mlx-"))
                .map(|variant| (variant, model))
        })
    {
        let (dense_projectors, variant) = variant
            .strip_prefix("unsloth-")
            .map_or((false, variant), |storage| (true, storage));
        let (base, storage) = variant
            .strip_prefix("base-")
            .map_or((false, variant), |storage| (true, storage));
        let qat = storage.starts_with("qat-");
        ensure!(
            !base || (model != "31b" && !dense_projectors && !qat),
            "unexpected Gemma 4 base modifier in {recipe}"
        );
        ensure!(
            !dense_projectors || matches!(storage, "affine8" | "ud3" | "ud4"),
            "unexpected Gemma 4 Unsloth storage in {recipe}"
        );
        let ud_bits = match storage {
            "ud3" => Some(3),
            "ud4" => Some(4),
            _ => None,
        };
        let encoding = match storage.strip_prefix("qat-").unwrap_or(storage) {
            "bf16" if !qat => Encoding::Bf16,
            "affine4" => Encoding::Affine4,
            "affine4-g32" if qat => Encoding::Affine4G32,
            "optiq4" if !qat && !base => Encoding::OptiQ4,
            "affine5" => Encoding::Affine5,
            "affine6" => Encoding::Affine6,
            "affine8" => Encoding::Affine8,
            "ud3" if dense_projectors => Encoding::MlxAffine(3),
            "ud4" if dense_projectors => Encoding::Affine4,
            "mxfp4" => Encoding::MxFp4,
            "mxfp8" => Encoding::MxFp8,
            "nvfp4" => Encoding::NvFp4Block,
            _ => anyhow::bail!("unknown Gemma 4 MLX storage {storage}"),
        };
        arguments.validate_case("gemma4", "safetensors", encoding)?;
        let conversion = match (dense_projectors, ud_bits) {
            (true, Some(bits)) => multimodal::Gemma4MediaConversion::UnslothUd(bits),
            (true, None) => multimodal::Gemma4MediaConversion::Unsloth8,
            _ if qat => multimodal::Gemma4MediaConversion::Qat,
            _ if matches!(encoding, Encoding::OptiQ4) => multimodal::Gemma4MediaConversion::OptiQ,
            _ => multimodal::Gemma4MediaConversion::Standard,
        };
        let storage = if model == "31b" && ud_bits == Some(3) {
            Encoding::Affine4.gemma4_mlx_storage()
        } else {
            encoding.gemma4_mlx_storage()
        };
        let profile = match model {
            "unified" => multimodal::Gemma4MediaProfile::UnifiedMlx { storage, base },
            "26b-a4b" => multimodal::Gemma4MediaProfile::MoeMlx { storage, base },
            "e2b" | "e4b" => multimodal::Gemma4MediaProfile::SmallMlx {
                storage,
                e4b: model == "e4b",
                base: base || dense_projectors,
            },
            _ => multimodal::Gemma4MediaProfile::DenseMlx { storage },
        };
        return multimodal::gemma4_safetensors(scratch.path(), profile, conversion);
    }

    if recipe == "inkling2-mini-dspark-bf16" {
        arguments.validate_case("inkling2_loop", "safetensors", Encoding::Bf16)?;
        return inkling2::mini_dspark(scratch.path(), None);
    }
    if recipe == "inkling2-mini-dspark-mlx-sidecar-bf16" {
        arguments.validate_case("inkling2_loop", "safetensors", Encoding::Bf16)?;
        return inkling2::mini_dspark_mlx_sidecar(scratch.path());
    }
    if let Some(layout) = match recipe {
        "inkling2-mini-mlx-4bit" => Some(inkling2::MlxLayout::Split { optiq: false }),
        "inkling2-mini-mlx-optiq-4bit" => Some(inkling2::MlxLayout::Split { optiq: true }),
        "inkling2-mini-mlx-oq2-5e-mtp" => Some(inkling2::MlxLayout::Fused { expert_bits: 2 }),
        "inkling2-mini-mlx-oq3e-mtp" => Some(inkling2::MlxLayout::Fused { expert_bits: 3 }),
        "inkling2-mini-mlx-oq4e-mtp" => Some(inkling2::MlxLayout::Fused { expert_bits: 4 }),
        _ => None,
    } {
        arguments.validate_case(
            "inkling2_loop",
            "safetensors",
            Encoding::Inkling2Mlx(layout),
        )?;
        return inkling2::mini_dspark_mlx_target(scratch.path(), layout);
    }
    if let Some((embedding, readout, separate_attention_layout)) = match recipe {
        "inkling2-mini-dspark-mlx-vocabulary-4bit" => Some((4, 4, true)),
        "inkling2-mini-dspark-mlx-vocabulary-optiq" => Some((8, 4, true)),
        "inkling2-mini-dspark-mlx-vocabulary-6bit" => Some((8, 6, false)),
        "inkling2-mini-dspark-mlx-vocabulary-8bit" => Some((8, 8, false)),
        _ => None,
    } {
        arguments.validate_case("inkling2_loop", "safetensors", Encoding::MlxAffine(readout))?;
        return inkling2::mini_dspark_mlx_packed_vocabulary(
            scratch.path(),
            embedding,
            readout,
            separate_attention_layout,
        );
    }
    if let Some(bits) = match recipe {
        "inkling2-mini-dspark-mlx-readout-6bit" => Some(6),
        "inkling2-mini-dspark-mlx-readout-8bit" => Some(8),
        _ => None,
    } {
        arguments.validate_target(
            "inkling2_loop",
            "safetensors",
            Encoding::MlxAffine(bits),
            true,
        )?;
        return inkling2::mini_dspark_mlx_packed_readout(scratch.path(), bits);
    }

    if let Some((ggml, encoding, mainline)) = match recipe {
        "inkling2-mini-dspark-gguf-legacy-bf16" => {
            Some((GgmlType::Bf16, Encoding::GgufBf16, false))
        }
        "inkling2-mini-dspark-gguf-legacy-q8-0" => Some((GgmlType::Q8_0, Encoding::Q8, false)),
        "inkling2-mini-dspark-gguf-mainline-bf16" => {
            Some((GgmlType::Bf16, Encoding::GgufBf16, true))
        }
        "inkling2-mini-dspark-gguf-mainline-q8-0" => Some((GgmlType::Q8_0, Encoding::Q8, true)),
        _ => None,
    } {
        arguments.validate_case("inkling2_loop", "gguf", encoding)?;
        return inkling2::mini_dspark_gguf(scratch.path(), ggml, mainline);
    }

    if let Some(encoding) = match recipe {
        "gemma4-e2b-assistant-safetensors-bf16" => Some(Encoding::Bf16),
        "gemma4-e2b-assistant-gguf-bf16" => Some(Encoding::GgufBf16),
        "gemma4-e2b-assistant-gguf-q4-0" => Some(Encoding::Q4Zero),
        "gemma4-e2b-assistant-gguf-q8-0" => Some(Encoding::Q8),
        _ => None,
    } {
        let format = if matches!(encoding, Encoding::Bf16) {
            "safetensors"
        } else {
            "gguf"
        };
        arguments.validate_target("gemma4", format, encoding, true)?;
        return fixtures::gemma4_assistant(scratch.path(), encoding, None);
    }

    if let Some(target) = match recipe {
        "gemma4-e4b-assistant-safetensors-bf16" => Some("gemma4-e4b-text-bf16"),
        "gemma4-12b-assistant-safetensors-bf16" => Some("gemma4-12b-text-bf16"),
        "gemma4-31b-assistant-safetensors-bf16" => Some("gemma4-31b-text-bf16"),
        "gemma4-26b-a4b-assistant-safetensors-bf16" => Some("gemma4-26b-a4b-text-bf16"),
        _ => None,
    } {
        arguments.validate_case("gemma4", "safetensors", Encoding::Bf16)?;
        return fixtures::gemma4_assistant(scratch.path(), Encoding::Bf16, Some(target));
    }
    if let Some((variant, target)) = [
        (
            "gemma4-12b-assistant-mlx-",
            "gemma4-12b-assistant-mlx-target",
        ),
        (
            "gemma4-e2b-assistant-mlx-",
            "gemma4-e2b-assistant-mlx-target",
        ),
        (
            "gemma4-31b-assistant-mlx-",
            "gemma4-31b-assistant-mlx-target",
        ),
        (
            "gemma4-26b-a4b-assistant-mlx-",
            "gemma4-26b-a4b-assistant-mlx-target",
        ),
        (
            "gemma4-e4b-assistant-mlx-",
            "gemma4-e4b-assistant-mlx-target",
        ),
    ]
    .into_iter()
    .find_map(|(prefix, target)| recipe.strip_prefix(prefix).map(|variant| (variant, target)))
    {
        let encoding = match variant {
            "bf16" => Encoding::Bf16,
            "affine4" => Encoding::Affine4,
            "affine5" => Encoding::Affine5,
            "affine6" => Encoding::Affine6,
            "affine8" => Encoding::Affine8,
            "mxfp4" => Encoding::MxFp4,
            "mxfp8" => Encoding::MxFp8,
            "nvfp4" => Encoding::NvFp4Block,
            _ => anyhow::bail!("unknown Gemma 4 MLX assistant storage {variant}"),
        };
        arguments.validate_case("gemma4", "safetensors", encoding)?;
        return fixtures::gemma4_assistant(scratch.path(), encoding, Some(target));
    }
    for (prefix, encoding) in [
        ("gemma4-dflash-bf16-", Encoding::GgufBf16),
        ("gemma4-dflash-q8-0-", Encoding::Q8),
    ] {
        if let Some(profile) = recipe.strip_prefix(prefix) {
            arguments.validate_case("gemma4", "gguf", encoding)?;
            return fixtures::gemma4_dflash(scratch.path(), profile, encoding);
        }
    }
    for (prefix, encoding) in [
        ("gemma4-community-assistant-bf16-", Encoding::GgufBf16),
        ("gemma4-community-assistant-f16-", Encoding::GgufF16),
        ("gemma4-community-assistant-q4-0-", Encoding::Q4Zero),
        ("gemma4-community-assistant-q8-0-", Encoding::Q8),
    ] {
        if let Some(profile) = recipe.strip_prefix(prefix) {
            arguments.validate_case("gemma4", "gguf", encoding)?;
            return fixtures::gemma4_community_assistant(scratch.path(), profile, encoding);
        }
    }

    if let Some((bits, encoding)) = match recipe {
        "voicechat-coupled-f32" => Some((None, Encoding::F32)),
        "voicechat-function-affine4" => Some((Some(4), Encoding::Affine4)),
        "voicechat-function-affine8" => Some((Some(8), Encoding::Affine8)),
        _ => None,
    } {
        arguments.validate_case("nemotron_voicechat", "safetensors", encoding)?;
        return voicechat::pcm_round_trip(scratch.path(), bits);
    }
    #[cfg(feature = "audio")]
    if recipe == "lfm3-audio-bf16" {
        arguments.validate_case("lfm3_audio", "safetensors", Encoding::Bf16)?;
        return realtime!(run audio::lfm3(scratch.path()));
    }
    #[cfg(feature = "audio")]
    if let Some(encoding) = match recipe {
        "lfm3-audio-gguf-bf16" | "lfm3-omni-gguf-bf16" => Some(Encoding::GgufBf16),
        "lfm3-audio-gguf-f16" | "lfm3-omni-gguf-f16" => Some(Encoding::GgufF16),
        "lfm3-audio-gguf-q4-0" | "lfm3-omni-gguf-q4-0" => Some(Encoding::Q4Zero),
        "lfm3-audio-gguf-q4-k-m" | "lfm3-omni-gguf-q4-k-m" => Some(Encoding::Q4Km),
        "lfm3-audio-gguf-q8-0" | "lfm3-omni-gguf-q8-0" => Some(Encoding::Q8),
        _ => None,
    } {
        arguments.validate_case("lfm3_audio", "gguf", encoding)?;
        return realtime!(run audio::lfm3_gguf(scratch.path(), encoding, recipe.starts_with("lfm3-omni-")));
    }
    #[cfg(feature = "image")]
    if recipe == "lfm3-vl-mlx-optiq-4bit" {
        arguments.validate_case("lfm3_vl", "safetensors", Encoding::Lfm3OptiQ)?;
        return multimodal::lfm3(scratch.path(), Some(Encoding::Lfm3OptiQ));
    }
    #[cfg(feature = "image")]
    if recipe == "lfm3-vl-bf16" {
        arguments.validate_case("lfm3_vl", "safetensors", Encoding::Bf16)?;
        return multimodal::lfm3(scratch.path(), None);
    }
    #[cfg(feature = "image")]
    if let Some(encoding) = match recipe {
        "lfm3-vl-gguf-bf16" => Some(Encoding::GgufBf16),
        "lfm3-vl-gguf-f16" => Some(Encoding::GgufF16),
        "lfm3-vl-gguf-q4-k-m" => Some(Encoding::Q4Km),
        "lfm3-vl-gguf-q5-k-m" => Some(Encoding::Q5Km),
        "lfm3-vl-gguf-q6-k" => Some(Encoding::Q6K),
        "lfm3-vl-gguf-q8-0" => Some(Encoding::Q8),
        "lfm3-vl-gguf-nvfp4" => Some(Encoding::Lfm3NvFp4),
        "lfm3-vl-gguf-qad-q4-0" => Some(Encoding::QadQ4Zero),
        _ => None,
    } {
        arguments.validate_case("lfm3_vl", "gguf", encoding)?;
        return multimodal::lfm3(scratch.path(), Some(encoding));
    }
    #[cfg(feature = "image")]
    if recipe.starts_with("qwen3-vl-unsloth-") {
        let projector = match recipe {
            "qwen3-vl-unsloth-projector-bf16" => Some((Encoding::GgufBf16, GgmlType::Bf16)),
            "qwen3-vl-unsloth-projector-f16" => Some((Encoding::GgufF16, GgmlType::F16)),
            "qwen3-vl-unsloth-projector-f32" => Some((Encoding::F32, GgmlType::F32)),
            _ => None,
        };
        let (profile_recipe, projector_encoding) = projector
            .map(|(_, dtype)| ("qwen3-vl-unsloth-q8-0", dtype))
            .unwrap_or((recipe, GgmlType::F16));
        let profile = packed_profiles::qwen_vl_gguf_profile(profile_recipe)?;
        arguments.validate_case(
            "qwen3_vl",
            "gguf",
            projector.map_or(
                Encoding::PublishedTextGguf(profile.label),
                |(encoding, _)| encoding,
            ),
        )?;
        return multimodal::qwen3_vl_gguf(scratch.path(), false, Some(profile), projector_encoding);
    }
    #[cfg(feature = "image")]
    if matches!(recipe, "qwen3-vl-gguf-q8-0" | "qwen3-vl-moe-gguf-q8-0") {
        let moe = recipe.starts_with("qwen3-vl-moe");
        arguments.validate_case(
            if moe { "qwen3_vl_moe" } else { "qwen3_vl" },
            "gguf",
            Encoding::Q8,
        )?;
        return multimodal::qwen3_vl_gguf(scratch.path(), moe, None, GgmlType::Q8_0);
    }
    #[cfg(feature = "image")]
    if recipe.starts_with("qwen35-ggml-org-") || recipe.starts_with("qwen35-unsloth-") {
        let encoding = qwen35_gguf::encoding(recipe)
            .ok_or_else(|| anyhow::anyhow!("unknown Qwen3.5 GGUF layout {recipe}"))?;
        arguments.validate_case("qwen3_5", "gguf", encoding)?;
        return qwen35_gguf::exercise(scratch.path(), recipe);
    }
    #[cfg(feature = "image")]
    if let Some(profile) = match recipe {
        "qwen35-mlx-affine4" => Some(multimodal::QwenMlx::Uniform(4)),
        "qwen35-mlx-affine8" => Some(multimodal::QwenMlx::Uniform(8)),
        "qwen35-mlx-optiq4" => Some(multimodal::QwenMlx::OptiQ),
        "qwen35-moe-mlx-optiq4" => Some(multimodal::QwenMlx::RoutedOptiQ),
        _ => None,
    } {
        arguments.validate_case("qwen3_5", "safetensors", profile.encoding())?;
        let model_type = if matches!(profile, multimodal::QwenMlx::RoutedOptiQ) {
            "qwen3_5_moe"
        } else {
            "qwen3_5"
        };
        return multimodal::qwen(scratch.path(), model_type, false, Some(profile));
    }
    #[cfg(feature = "image")]
    if let Some(model_type) = match recipe {
        "qwen3-vl-bf16" => Some("qwen3_vl"),
        "qwen3-vl-moe-bf16" => Some("qwen3_vl_moe"),
        "qwen35-bf16" => Some("qwen3_5"),
        "qwen35-moe-bf16" | "qwen35-moe-fp8" => Some("qwen3_5_moe"),
        _ => None,
    } {
        let family = if model_type == "qwen3_5_moe" {
            "qwen3_5"
        } else {
            model_type
        };
        let fp8 = recipe == "qwen35-moe-fp8";
        let encoding = if fp8 {
            Encoding::BlockFp8
        } else {
            Encoding::Bf16
        };
        arguments.validate_case(family, "safetensors", encoding)?;
        return multimodal::qwen(scratch.path(), model_type, fp8, None);
    }
    #[cfg(feature = "image")]
    if let Some((model_type, fp8)) = match recipe {
        "qwen35-text-view-bf16" => Some(("qwen3_5", false)),
        "qwen35-moe-text-view-bf16" => Some(("qwen3_5_moe", false)),
        "qwen35-moe-text-view-fp8" => Some(("qwen3_5_moe", true)),
        _ => None,
    } {
        let encoding = if fp8 {
            Encoding::BlockFp8
        } else {
            Encoding::Bf16
        };
        arguments.validate_case("qwen3_5", "safetensors", encoding)?;
        return multimodal::qwen_text_view(scratch.path(), model_type, fp8);
    }
    if matches!(recipe, "moshi-bf16" | "personaplex-bf16") {
        arguments.validate_case("moshi", "safetensors", Encoding::Bf16)?;
        return realtime!(run categorical::moshi(scratch.path(), recipe == "personaplex-bf16"));
    }
    if let Some((dspark, precision, encoding)) = {
        use oi_kit_inference_architectures::deepseek::checkpoint::V4GgufDraftPrecision;
        match recipe {
            "deepseek-v4-gguf-mtp-bf16" => {
                Some((false, V4GgufDraftPrecision::Bf16, Encoding::GgufBf16))
            }
            "deepseek-v4-gguf-mtp-mxfp4" => {
                Some((false, V4GgufDraftPrecision::MxFp4, Encoding::V4GgufMx))
            }
            "deepseek-v4-gguf-dspark-bf16" => {
                Some((true, V4GgufDraftPrecision::Bf16, Encoding::GgufBf16))
            }
            "deepseek-v4-gguf-dspark-bf16-matrices" => {
                Some((true, V4GgufDraftPrecision::Bf16Matrices, Encoding::GgufBf16))
            }
            "deepseek-v4-gguf-dspark-mxfp4" => {
                Some((true, V4GgufDraftPrecision::MxFp4, Encoding::V4GgufMx))
            }
            _ => None,
        }
    } {
        arguments.validate_case("deepseek_v4", "gguf", encoding)?;
        return deepseek_draft::exercise_deepseek_gguf_draft(scratch.path(), dspark, precision);
    }
    if let Some(format @ ("bf16" | "int4" | "nvfp4")) =
        recipe.strip_prefix("muse-glimmer-15-draft-")
    {
        arguments.validate_case(
            "muse_glimmer",
            "safetensors",
            dense_profiles::glimmer_encoding(format),
        )?;
        #[cfg(all(feature = "mlx", feature = "distributed"))]
        let root = args.ring_workdir.as_deref().unwrap_or(scratch.path());
        #[cfg(not(all(feature = "mlx", feature = "distributed")))]
        let root = scratch.path();
        return dense_profiles::glimmer_draft(root, recipe, format);
    }
    if let Some(encoding) = muse_glimmer_gguf::auxiliary_encoding(recipe)? {
        arguments.validate_case("muse_glimmer", "gguf", encoding)?;
        #[cfg(feature = "image")]
        if recipe.starts_with("muse-glimmer-projector-") {
            return muse_glimmer_gguf::projector(scratch.path(), recipe);
        }
        return muse_glimmer_gguf::draft(scratch.path(), recipe);
    }
    if let Some((label, encoding)) = match recipe {
        "flash-next-mtp-gguf-shared-bf16" => Some(("unsloth-shared-BF16", Encoding::GgufBf16)),
        "flash-next-mtp-gguf-shared-q4-k-m" => Some(("unsloth-shared-Q4_K_M", Encoding::Q4Km)),
        "flash-next-mtp-gguf-shared-q8-0" => Some(("unsloth-shared-Q8_0", Encoding::Q8)),
        "flash-next-mtp-gguf-unsloth-bf16" => Some(("unsloth-BF16", Encoding::GgufBf16)),
        "flash-next-mtp-gguf-unsloth-q4-k-m" => Some(("unsloth-Q4_K_M", Encoding::Q4Km)),
        "flash-next-mtp-gguf-unsloth-q8-0" => Some(("unsloth-Q8_0", Encoding::Q8)),
        "flash-next-mtp-gguf-ggml-org-bf16" => Some(("ggml-org-BF16", Encoding::GgufBf16)),
        "flash-next-mtp-gguf-ggml-org-q4-0" => Some(("ggml-org-Q4_0", Encoding::Q4Zero)),
        "flash-next-mtp-gguf-ggml-org-q8-0" => Some(("ggml-org-Q8_0", Encoding::Q8)),
        _ => None,
    } {
        arguments.validate_case("qwen4_exp", "gguf", encoding)?;
        return flash_next_gguf::mtp(scratch.path(), label);
    }
    #[cfg(feature = "image")]
    if recipe.starts_with("flash-next-projector-") {
        let encoding = flash_next_gguf::projector(scratch.path(), recipe)?;
        return arguments.validate_case("qwen4_exp", "gguf", encoding);
    }
    if let Some((ggml, encoding)) = match recipe {
        "flash-next-dflash2-gguf-bf16" => Some((GgmlType::Bf16, Encoding::GgufBf16)),
        "flash-next-dflash2-gguf-q4-0" => Some((GgmlType::Q4_0, Encoding::Q4Zero)),
        "flash-next-dflash2-gguf-q8-0" => Some((GgmlType::Q8_0, Encoding::Q8)),
        _ => None,
    } {
        arguments.validate_case("qwen4_exp", "gguf", encoding)?;
        #[cfg(all(feature = "mlx", feature = "distributed"))]
        let root = args.ring_workdir.as_deref().unwrap_or(scratch.path());
        #[cfg(not(all(feature = "mlx", feature = "distributed")))]
        let root = scratch.path();
        return flash_next_gguf::dflash2(root, ggml);
    }
    let fixture = match args
        .recipe
        .as_deref()
        .context("missing checkpoint recipe")?
    {
        recipe
            if recipe.starts_with("lfm2-350m-gguf-") || recipe.starts_with("lfm2-8b-a1b-gguf-") =>
        {
            lfm2_gguf::generate(scratch.path(), recipe)?
        }
        "lfm3-gguf-nvfp4" => fixtures::lfm3_gguf(scratch.path(), Encoding::Lfm3NvFp4)?,
        "lfm3-gguf-bf16" => fixtures::lfm3_gguf(scratch.path(), Encoding::GgufBf16)?,
        "lfm3-gguf-f16" => fixtures::lfm3_gguf(scratch.path(), Encoding::GgufF16)?,
        "lfm3-gguf-q4-k-m" => fixtures::lfm3_gguf(scratch.path(), Encoding::Q4Km)?,
        "lfm3-gguf-q5-k-m" => fixtures::lfm3_gguf(scratch.path(), Encoding::Q5Km)?,
        "lfm3-gguf-q6-k" => fixtures::lfm3_gguf(scratch.path(), Encoding::Q6K)?,
        "lfm3-gguf-q8-0" => fixtures::lfm3_gguf(scratch.path(), Encoding::Q8)?,
        "lfm3-gguf-qad-q4-0" => fixtures::lfm3_gguf(scratch.path(), Encoding::QadQ4Zero)?,
        "llama-bf16" => fixtures::safetensors(scratch.path(), false)?,
        "llama-affine4" => fixtures::affine_safetensors(scratch.path(), 4)?,
        "llama-affine8" => fixtures::affine_safetensors(scratch.path(), 8)?,
        "llama-f16" => fixtures::gguf(scratch.path(), "llama", Encoding::GgufF16)?,
        "llama-q8-0" => fixtures::gguf(scratch.path(), "llama", Encoding::Q8)?,
        "llama-q2-k" => fixtures::gguf(scratch.path(), "llama", Encoding::Q2K)?,
        "llama-q3-k-m" => fixtures::gguf(scratch.path(), "llama", Encoding::Q3Km)?,
        "llama-q4-k-m" => fixtures::gguf(scratch.path(), "llama", Encoding::Q4Km)?,
        "llama-q5-k-m" => fixtures::gguf(scratch.path(), "llama", Encoding::Q5Km)?,
        "llama-q6-k" => fixtures::gguf(scratch.path(), "llama", Encoding::Q6K)?,
        "qwen3-ggml-gguf-bf16" => {
            fixtures::gguf_text(scratch.path(), "qwen3", Encoding::GgufBf16, true)?
        }
        "qwen3-ggml-gguf-f16" => {
            fixtures::gguf_text(scratch.path(), "qwen3", Encoding::GgufF16, true)?
        }
        "qwen3-ggml-gguf-q4-0" => {
            fixtures::gguf_text(scratch.path(), "qwen3", Encoding::Q4Zero, true)?
        }
        "qwen3-ggml-gguf-q8-0" => fixtures::gguf_text(scratch.path(), "qwen3", Encoding::Q8, true)?,
        "qwen3-q4-k-m" => fixtures::gguf(scratch.path(), "qwen3", Encoding::Q4Km)?,
        "qwen3-q5-0" => fixtures::gguf(scratch.path(), "qwen3", Encoding::Q5Zero)?,
        "qwen3-q5-k-m" => fixtures::gguf(scratch.path(), "qwen3", Encoding::Q5Km)?,
        "qwen3-q6-k" => fixtures::gguf(scratch.path(), "qwen3", Encoding::Q6K)?,
        "qwen3-q8-0" => fixtures::gguf(scratch.path(), "qwen3", Encoding::Q8)?,
        "qwen2-bf16" => fixtures::safetensors(scratch.path(), true)?,
        "gpt-oss-mxfp4" => packed_profiles::gpt_oss(scratch.path())?,
        "gpt-oss-gguf-mxfp4" => packed_profiles::gpt_oss_gguf(scratch.path())?,
        "lfm3-mlx-optiq-4bit" => packed_profiles::lfm3_optiq(scratch.path())?,
        "k2-horizon-mlx-4bit" => packed_profiles::k2_horizon_mlx(scratch.path(), 4)?,
        "k2-horizon-mlx-8bit" => packed_profiles::k2_horizon_mlx(scratch.path(), 8)?,
        "k2-horizon-mlx-oq6e" => packed_profiles::k2_horizon_mlx(scratch.path(), 6)?,
        "nanbeige-mlx-optiq-4bit" => packed_profiles::nanbeige_optiq(scratch.path())?,
        recipe if recipe.starts_with("lfm2-moe-mlx-affine") => {
            let bits = affine_bits(&recipe["lfm2-moe-mlx-affine".len()..])?;
            ensure!(
                (3..=6).contains(&bits) || bits == 8,
                "invalid LFM2 MLX width"
            );
            packed_profiles::lfm2_moe_mlx(scratch.path(), bits)?
        }
        "qwen3-moe-mlx-3bit" => packed_profiles::qwen3_moe_mlx(scratch.path(), "3bit")?,
        "qwen3-moe-mlx-4bit" => packed_profiles::qwen3_moe_mlx(scratch.path(), "4bit")?,
        "qwen3-moe-mlx-6bit" => packed_profiles::qwen3_moe_mlx(scratch.path(), "6bit")?,
        "qwen3-moe-mlx-8bit" => packed_profiles::qwen3_moe_mlx(scratch.path(), "8bit")?,
        "qwen3-moe-mlx-odwq-4bit" => packed_profiles::qwen3_moe_mlx(scratch.path(), "odwq")?,
        "qwen3-moe-mlx-mixed-3-4bit" => packed_profiles::qwen3_moe_mlx(scratch.path(), "mixed")?,
        "mixtral-gguf-individual-q2-k" => packed_profiles::routed_gqa_gguf(
            scratch.path(),
            ModelKind::Mixtral,
            Encoding::IndependentQ2,
        )?,
        "mixtral-gguf-q2-k" => {
            packed_profiles::routed_gqa_gguf(scratch.path(), ModelKind::Mixtral, Encoding::Q2K)?
        }
        "mixtral-gguf-q4-k-m" => packed_profiles::routed_gqa_gguf(
            scratch.path(),
            ModelKind::Mixtral,
            Encoding::RoutedQ4,
        )?,
        "qwen3-moe-gguf-f16" => {
            packed_profiles::routed_gqa_gguf(scratch.path(), ModelKind::Qwen3, Encoding::GgufF16)?
        }
        "qwen3-moe-gguf-q4-k-m" => {
            packed_profiles::routed_gqa_gguf(scratch.path(), ModelKind::Qwen3, Encoding::RoutedQ4)?
        }
        "qwen3-moe-gguf-q8-0" => {
            packed_profiles::routed_gqa_gguf(scratch.path(), ModelKind::Qwen3, Encoding::Q8)?
        }
        "deepseek-v3-unsloth-bf16" => packed_profiles::deepseek_v3(scratch.path(), true)?,
        "deepseek-v3-fp8" => packed_profiles::deepseek_v3(scratch.path(), false)?,
        "glm-47-flash-safetensors-bf16" => packed_profiles::glm_47_flash(scratch.path())?,
        "glm-47-flash-unsloth-fp8-dynamic" => {
            packed_profiles::glm_47_flash_compressed(scratch.path(), false)?
        }
        "glm-47-flash-unsloth-nvfp4" => {
            packed_profiles::glm_47_flash_compressed(scratch.path(), true)?
        }
        recipe if recipe.starts_with("glm-47-flash-mlx-") => {
            packed_profiles::glm_47_flash_mlx(scratch.path(), recipe)?
        }
        recipe if recipe.starts_with("muse-glimmer-gguf-") => {
            muse_glimmer_gguf::text(scratch.path(), recipe, 0)?
        }
        "deepseek-v3-mlx-affine5" => packed_profiles::deepseek_v3_mlx(scratch.path())?,
        "nemotron-h-mlx-affine4"
        | "nemotron-h-mlx-affine6"
        | "nemotron-h-mlx-affine8"
        | "nemotron-h-mlx-optiq4"
        | "nemotron-h-moe-mlx-optiq4" => packed_profiles::nemotron_mlx(scratch.path(), recipe)?,
        "deepseek-v4-mlx-standalone-mtp" => {
            packed_profiles::deepseek_v4_standalone_mlx_mtp(scratch.path())?
        }
        recipe if recipe.starts_with("deepseek-v4-mlx-") => {
            let profile = [
                "flash-4bit",
                "flash-5bit",
                "flash-6bit",
                "flash-8bit",
                "flash-bf16",
                "flash-2bit-m-dq",
                "flash-2bit-dq",
                "flash-3bit-dq",
                "pro-4bit",
                "pro-8bit",
                "pro-bf16",
                "legacy-3bit",
                "legacy-4bit",
                "legacy-6bit",
                "legacy-8bit",
                "mxfp4",
                "mxfp8",
                "nvfp4",
                "mixed-2bit",
                "optiq-2bit",
            ]
            .into_iter()
            .find(|profile| recipe == format!("deepseek-v4-mlx-{profile}"))
            .context("unknown DeepSeek V4 MLX profile")?;
            packed_profiles::deepseek_v4_mlx(scratch.path(), profile)?
        }
        "deepseek-v4-flash"
        | "deepseek-v4-flash-base"
        | "deepseek-v4-flash-0731"
        | "deepseek-v4-pro"
        | "deepseek-v4-pro-unsloth"
        | "deepseek-v4-pro-base"
        | "deepseek-v4-pro-0813" => packed_profiles::deepseek_v4(scratch.path(), recipe)?,
        "deepseek-v4-gguf-mxfp4" => fixtures::deepseek_v4_gguf(scratch.path(), Encoding::V4GgufMx)?,
        "deepseek-v4-gguf-q2-k" => fixtures::deepseek_v4_gguf(scratch.path(), Encoding::V4GgufQ2)?,
        "deepseek-v4-gguf-q2-k-s" => {
            fixtures::deepseek_v4_gguf(scratch.path(), Encoding::V4GgufQ2Small)?
        }
        "gemma4-e2b-gguf-bf16" => fixtures::gemma4_gguf(scratch.path(), Encoding::GgufBf16)?,
        "gemma4-e2b-gguf-q4-0" => fixtures::gemma4_gguf(scratch.path(), Encoding::Q4Zero)?,
        "gemma4-e2b-gguf-q8-0" => fixtures::gemma4_gguf(scratch.path(), Encoding::Q8)?,
        "diffusion-gemma-gguf-bf16" => {
            fixtures::diffusion_gemma_gguf(scratch.path(), Encoding::GgufBf16)?
        }
        "diffusion-gemma-gguf-q4-k-m" => {
            fixtures::diffusion_gemma_gguf(scratch.path(), Encoding::Q4Km)?
        }
        "diffusion-gemma-gguf-q5-k-m" => {
            fixtures::diffusion_gemma_gguf(scratch.path(), Encoding::Q5Km)?
        }
        "diffusion-gemma-gguf-q6-k" => {
            fixtures::diffusion_gemma_gguf(scratch.path(), Encoding::Q6K)?
        }
        "diffusion-gemma-gguf-q8-0" => {
            fixtures::diffusion_gemma_gguf(scratch.path(), Encoding::Q8)?
        }
        "inkling-small-media-safetensors-bf16" => {
            inkling::small_safetensors_media(scratch.path(), Encoding::InklingBf16)?
        }
        "inkling-small-media-safetensors-nvfp4" => {
            inkling::small_safetensors_media(scratch.path(), Encoding::InklingNvFp4)?
        }
        "inkling-small-media-safetensors-mlx-mxfp4" => {
            inkling::small_safetensors_media(scratch.path(), Encoding::InklingMlxMxFp4)?
        }
        "inkling-small-gguf-bf16" => {
            inkling::small_gguf(scratch.path(), Encoding::GgufBf16, GgmlType::Bf16)?
        }
        "inkling-small-gguf-q8-0" => {
            inkling::small_gguf(scratch.path(), Encoding::Q8, GgmlType::F16)?
        }
        "inkling-small-gguf-mxfp4-moe" => {
            inkling::small_gguf(scratch.path(), Encoding::InklingGgufMxFp4, GgmlType::F16)?
        }
        "inkling-small-projector-f16" => {
            inkling::small_gguf(scratch.path(), Encoding::GgufBf16, GgmlType::F16)?
        }
        "inkling-small-projector-f32" => {
            inkling::small_gguf(scratch.path(), Encoding::GgufBf16, GgmlType::F32)?
        }
        "inkling2-mini-gguf-bf16" => {
            inkling2::mini_gguf(scratch.path(), Encoding::GgufBf16, GgmlType::Bf16)?
        }
        "inkling2-mini-gguf-q8-0" => {
            inkling2::mini_gguf(scratch.path(), Encoding::Q8, GgmlType::Q8_0)?
        }
        "inkling2-mini-gguf-iq4-nl" => {
            inkling2::mini_gguf(scratch.path(), Encoding::Inkling2Iq4Nl, GgmlType::F16)?
        }
        "inkling2-mini-gguf-nvfp4" => {
            inkling2::mini_gguf(scratch.path(), Encoding::Inkling2NvFp4, GgmlType::Q8_0)?
        }
        "inkling2-mini-projector-f32" => {
            inkling2::mini_gguf(scratch.path(), Encoding::GgufBf16, GgmlType::F32)?
        }
        "inkling2-mini-mixed" => inkling2::mini(scratch.path())?,
        other if other.starts_with("inkling2-mini-legacy-unsloth-gguf-") => {
            let profile = inkling2::UnslothGguf::from_recipe(other)
                .context("unknown legacy Unsloth Inkling 2 variant")?;
            inkling2::legacy_mini_gguf(scratch.path(), profile)?
        }
        other if other.starts_with("inkling2-mini-unsloth-gguf-") => {
            let profile = inkling2::UnslothGguf::from_recipe(other)
                .context("unknown Unsloth Inkling 2 variant")?;
            inkling2::mini_gguf(
                scratch.path(),
                Encoding::Inkling2Unsloth(profile),
                GgmlType::F16,
            )?
        }
        "flash-next-bf16" => flash_next::generate(scratch.path(), false)?,
        "flash-next-fp8" => flash_next::generate(scratch.path(), true)?,
        "flash-next-mlx-lexical-table-4bit" => flash_next::affine_table(scratch.path(), 4, false)?,
        "flash-next-mlx-lexical-table-optiq" => flash_next::affine_table(scratch.path(), 4, true)?,
        "flash-next-mlx-lexical-table-6bit" => flash_next::affine_table(scratch.path(), 6, false)?,
        "flash-next-mlx-lexical-table-8bit" => flash_next::affine_table(scratch.path(), 8, false)?,
        "flash-next-mlx-4bit" => flash_next::mlx(scratch.path(), flash_next::MlxEdition::Uniform4)?,
        "flash-next-mlx-optiq-2bit" => {
            flash_next::mlx(scratch.path(), flash_next::MlxEdition::OptiQ)?
        }
        "flash-next-mlx-4bit-mtp" => {
            flash_next::mlx(scratch.path(), flash_next::MlxEdition::Uniform4Mtp)?
        }
        "flash-next-mlx-oq4-mtp" => {
            flash_next::mlx(scratch.path(), flash_next::MlxEdition::Mixed4Mtp)?
        }
        "flash-next-mlx-oq6e-mtp" => {
            flash_next::mlx(scratch.path(), flash_next::MlxEdition::Mixed6Mtp)?
        }
        "flash-next-mlx-oq8e-mtp" => {
            flash_next::mlx(scratch.path(), flash_next::MlxEdition::Mixed8Mtp)?
        }
        other if other.starts_with("flash-next-gguf-") => {
            flash_next_gguf::text(scratch.path(), other)?
        }
        other if other.starts_with("gemma4-qat-") => fixtures::gemma4_publisher_gguf(
            scratch.path(),
            &other["gemma4-qat-".len()..],
            Encoding::Gemma4Qat,
        )?,
        other if other.starts_with("gemma4-q8-0-") => fixtures::gemma4_publisher_gguf(
            scratch.path(),
            &other["gemma4-q8-0-".len()..],
            Encoding::Q8,
        )?,
        other if other.starts_with("gemma4-bf16-") => fixtures::gemma4_publisher_gguf(
            scratch.path(),
            &other["gemma4-bf16-".len()..],
            Encoding::GgufBf16,
        )?,
        other if other.starts_with("gemma4-q4-0-") => fixtures::gemma4_publisher_gguf(
            scratch.path(),
            &other["gemma4-q4-0-".len()..],
            Encoding::Gemma4Q4Zero,
        )?,
        other if other.starts_with("gemma4-unsloth-") => {
            gemma4_gguf::unsloth(scratch.path(), other)?
        }
        other => match inkling::PublishedGguf::from_recipe(other) {
            Some(profile) => inkling::small_gguf(
                scratch.path(),
                Encoding::InklingGgufUd(profile),
                GgmlType::F16,
            )?,
            None => match muse_gguf::SparkGguf::from_recipe(other) {
                Some(profile) => muse_gguf::spark(scratch.path(), profile)?,
                None => match fixtures::V4PublisherGguf::from_recipe(other) {
                    Some(profile) => fixtures::deepseek_v4_gguf(
                        scratch.path(),
                        Encoding::V4PublisherGguf(profile),
                    )?,
                    None => match packed_profiles::published_text_gguf(scratch.path(), other)? {
                        Some(fixture) => fixture,
                        None => dense_profiles::generate(scratch.path(), other)?,
                    },
                },
            },
        },
    };
    let format = match fixture.format {
        ArtifactFormat::SafeTensors => "safetensors",
        ArtifactFormat::Gguf => "gguf",
        other => anyhow::bail!("unknown generated checkpoint format {other:?}"),
    };
    arguments.validate_case(fixture.family, format, fixture.encoding)?;
    if recipe == "inkling2-mini-gguf-iq4-nl" {
        inkling2::mini_dspark(scratch.path(), Some(&fixture.checkpoint))?;
    }
    #[cfg(feature = "image")]
    if fixture.family == "inkling2_loop"
        || (fixture.family == "mistral3"
            && fixture.format == ArtifactFormat::SafeTensors
            && !matches!(recipe, "mistral-small32-mlx-affine4" | "devstral2-fp8"))
        || (fixture.family == "inkling" && recipe != "inkling-small-text-bf16")
    {
        multimodal::compare_media(&fixture.checkpoint, fixture.family, false)?;
        if crate::selected_ring_rank().is_some() {
            // The shared media run also exercises plain causal generation.
            return Ok(());
        }
    }
    #[cfg(feature = "image")]
    if fixture.family == "qwen4_exp" && fixture.format == ArtifactFormat::SafeTensors {
        if matches!(
            fixture.encoding,
            Encoding::FlashNextAffineTable(..) | Encoding::FlashNextMlx(..)
        ) {
            multimodal::compare_media_layouts(
                &fixture.checkpoint,
                &fixture.reference_checkpoint,
                fixture.family,
            )?;
        } else {
            multimodal::compare_media(&fixture.checkpoint, fixture.family, true)?;
        }
    }
    #[cfg(feature = "image")]
    if recipe.starts_with("muse-spark-mlx-")
        || recipe.starts_with("muse-glimmer-mlx-")
        || recipe.starts_with("muse-glimmer-15-text-")
        || recipe == "muse-glimmer-text-bf16"
    {
        multimodal::compare_media_parts(
            &fixture.checkpoint,
            fixture.family,
            true,
            false,
            Default::default(),
        )?;
    }
    #[cfg(feature = "image")]
    if matches!(recipe, "muse-spark-media-bf16" | "muse-spark-unsloth-nvfp4") {
        multimodal::compare_media(&fixture.checkpoint, fixture.family, true)?;
    }
    #[cfg(feature = "image")]
    if recipe == "muse-spark-text-nvfp4" {
        let media = dense_profiles::generate(scratch.path(), "muse-spark-media-bf16")?;
        let sources = oi_kit_inference_core::MediaCompanionSources::default()
            .with_vision(&media.checkpoint)
            .with_audio(&media.checkpoint);
        multimodal::compare_media_with_companions(
            &fixture.checkpoint,
            fixture.family,
            true,
            sources,
        )?;
    }
    if matches!(
        fixture.family,
        "diffusion_gemma" | "nemotron_labs_diffusion"
    ) {
        conformance("controlled_session", "diffusion", || {
            diffusion::compare_generation(&fixture.checkpoint, None)
        })?;
        #[cfg(feature = "image")]
        if recipe == "diffusion-gemma-text-bf16" || recipe.starts_with("diffusion-gemma-mlx-") {
            let pixels = (0..12 * 12 * 3)
                .map(|offset| ((offset * 13) % 256) as u8)
                .collect();
            let image = oi_kit_inference_core::RgbImage::new(pixels, 12, 12)?;
            conformance("controlled_session", "diffusion-image", || {
                diffusion::compare_generation(
                    &fixture.checkpoint,
                    Some(oi_kit_inference::api::ChatPart::Image(image)),
                )
            })?;
        }
    }
    if fixture.family == "diffusion_gemma" {
        check("publisher_fp32", "diffusion", || {
            diffusion::publisher_scores(&fixture, "diffusion")
        });
        #[cfg(feature = "image")]
        if fixture.format == ArtifactFormat::SafeTensors {
            for input in ["diffusion-image", "diffusion-video"] {
                check("publisher_fp32", input, || {
                    diffusion::publisher_scores(&fixture, input)
                });
            }
        }
        return Ok(());
    }
    if fixture.family == "nemotron_labs_diffusion" {
        check("publisher_fp32", "masked", || {
            diffusion::publisher_scores(&fixture, "masked")
        });
    }
    let flash_next_mtp = matches!(fixture.encoding, Encoding::FlashNextMlx(edition) if edition.mtp())
        || matches!(fixture.encoding, Encoding::FlashNextAffineTable(..))
        || matches!(recipe, "flash-next-bf16" | "flash-next-fp8");
    if flash_next_mtp {
        let inspection =
            oi_kit_inference_architectures::configuration::inspect_artifact(&fixture.checkpoint)?;
        ensure!(
            oi_kit_inference_architectures::model_inspection::artifact_embedded_prediction_capacity(
                &inspection
            )? > 0,
            "Flash Next checkpoint did not advertise its embedded MTP"
        );
        speculative::compare_embedded(&fixture.checkpoint, 1)?;
    }
    if matches!(recipe, "deepseek-v4-flash-0731" | "deepseek-v4-pro-0813")
        || matches!(
            fixture.encoding,
            Encoding::V4Mlx("mixed-2bit" | "optiq-2bit")
        )
    {
        deepseek_draft::safetensors_dspark(&fixture.checkpoint)?;
    } else if matches!(
        recipe,
        "qwen3-next-bf16"
            | "deepseek-v3-unsloth-bf16"
            | "deepseek-v3-fp8"
            | "glm-47-flash-safetensors-bf16"
            | "glm-47-flash-unsloth-nvfp4"
            | "deepseek-v4-flash"
            | "deepseek-v4-flash-base"
            | "deepseek-v4-pro"
            | "deepseek-v4-pro-unsloth"
            | "deepseek-v4-pro-base"
            | "inkling-small-text-bf16"
            | "inkling-small-media-safetensors-bf16"
            | "inkling-small-media-safetensors-nvfp4"
    ) {
        speculative::compare_embedded(&fixture.checkpoint, 1)?;
    }
    if recipe == "deepseek-v4-mlx-standalone-mtp" {
        speculative::compare_standalone_mtp(
            &fixture.checkpoint,
            &scratch.path().join("DeepSeek-V4-Flash-MTP-bf16"),
        )?;
    }
    if matches!(recipe, "qwen2-bf16" | "qwen3-q4-k-m") && crate::selected_ring_rank().is_none() {
        check("greedy_readout", "text", || greedy_readout(&fixture));
    }
    // Only the calibrated dense recipes need explicit FP32 for the compact
    // and stress publisher. Sparse recipes can share the same family and dtype.
    let precision = match recipe {
        "qwen2-bf16" | "qwen3-bf16" | "lfm2-bf16" => {
            Some(oi_kit_inference::api::DenseActivationPrecision::Float32)
        }
        _ => None,
    };
    causal_probe(fixture, None, precision)
}

struct CaseArguments<'a>(&'a crate::Args);

impl CaseArguments<'_> {
    fn validate_case(&self, family: &str, format: &str, encoding: Encoding) -> Result<()> {
        self.validate_target(family, format, encoding, false)
    }

    fn validate_target(
        &self,
        family: &str,
        format: &str,
        encoding: Encoding,
        builds_gguf_target: bool,
    ) -> Result<()> {
        // GGUF recipes already participate through their primary format.
        let cross_format = builds_gguf_target && format != "gguf";
        if let Some(planned) = self.0.gguf_target {
            ensure!(
                planned == cross_format,
                "catalog gguf-target {planned} differs from recipe {cross_format}"
            );
        }
        for (field, planned, actual) in [
            ("family", self.0.family.as_deref(), family),
            ("format", self.0.format.as_deref(), format),
            (
                "quantization",
                self.0.quantization.as_deref(),
                encoding.label(),
            ),
        ] {
            if let Some(planned) = planned {
                ensure!(
                    planned == actual,
                    "catalog {field} {planned} differs from recipe {actual}"
                );
            }
        }
        Ok(())
    }
}
