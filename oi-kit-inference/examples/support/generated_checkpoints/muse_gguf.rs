use super::{
    fixtures::{vocabulary, write_schema_gguf_with_values},
    Encoding, Fixture,
};
use anyhow::{anyhow, Result};
use oi_kit_inference_architectures::muse::{gguf_plan, DecoderConfig};
use oi_kit_inference_core::ArtifactFormat;
use oi_kit_inference_gguf::{GgmlType, MetadataArray, MetadataValue as V};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

#[derive(Clone, Copy)]
pub(super) struct SparkGguf {
    pub label: &'static str,
    pub gate: GgmlType,
    pub down: GgmlType,
    pub attention: GgmlType,
    attention_output: GgmlType,
    latent: GgmlType,
}

impl SparkGguf {
    pub fn from_recipe(recipe: &str) -> Option<Self> {
        use GgmlType::*;
        let quantization = recipe.strip_prefix("muse-spark-gguf-")?;
        let (label, [gate, down, attention, attention_output, latent]) = match quantization {
            "bf16" => ("BF16", [Bf16; 5]),
            "q8-0" => ("Q8_0", [Q8_0; 5]),
            "q2-k" => ("Q2_K", [Q2K, Q3K, Q2K, Q3K, Q8_0]),
            "q4-k-s" => ("Q4_K_S", [Q4K, Q5K, Q4K, Q4K, Q8_0]),
            "ud-iq1-m" => ("UD-IQ1_M", [IQ1S, IQ2S, Q6K, Q6K, Q8_0]),
            "ud-iq1-s" => ("UD-IQ1_S", [IQ1S, IQ1S, Q6K, Q6K, Q8_0]),
            "ud-iq2-s" => ("UD-IQ2_S", [IQ2S, IQ2S, Q6K, Q6K, Q8_0]),
            "ud-iq2-xxs" => ("UD-IQ2_XXS", [IQ2XXS, IQ2XXS, Q6K, Q6K, Q8_0]),
            "ud-iq3-xxs" => ("UD-IQ3_XXS", [IQ3XXS, Q3K, Q8_0, Q8_0, Q8_0]),
            "ud-q2-k-xl" => ("UD-Q2_K_XL", [Q2K, Q3K, Q8_0, Q8_0, Q8_0]),
            "ud-q3-k-xl" => ("UD-Q3_K_XL", [Q3K, Q4K, Q8_0, Q8_0, Q8_0]),
            "ud-q4-k-xl" => ("UD-Q4_K_XL", [Q4K, Q5K, Q8_0, Q8_0, Q8_0]),
            _ => return None,
        };
        Some(Self {
            label,
            gate,
            down,
            attention,
            attention_output,
            latent,
        })
    }
}

// A publisher Q/K scale is scalar. Spark residual alpha and beta are both
// derived from a single gate. Generate points in the converter's image so
// the exact GGUF coefficients can be inverted for the publisher model.
pub(super) fn publisher_coefficients(
    tensor: &oi_kit_inference_checkpoint::schema::GgufTensorConstraint,
) -> Option<Vec<f32>> {
    let name = tensor.key.as_str();
    let value = if name.ends_with("attn_q_norm.weight") {
        3.87
    } else if name.ends_with("attn_k_norm.weight") {
        1.0
    } else if name.ends_with("_resid_alpha.weight") {
        0.75_f32.sqrt()
    } else if name.ends_with("_resid_beta.weight") {
        0.5
    } else {
        return None;
    };
    Some(vec![value; tensor.shape.iter().product()])
}

pub(super) fn spark(root: &Path, profile: SparkGguf) -> Result<Fixture> {
    let mut tokens = vocabulary();
    tokens[57] = "<|audio|>".into();
    tokens[58] = "<|soft_audio_start|>".into();
    tokens[59] = "<|soft_audio_end|>".into();
    tokens[60] = "<|patch|>".into();
    tokens[61] = "<|video|>".into();
    let vocab = tokens.len();
    let mut metadata = BTreeMap::from([
        (
            "general.architecture".into(),
            V::String("muse-spark".into()),
        ),
        ("tokenizer.ggml.model".into(), V::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), V::String("llama-bpe".into())),
        (
            "tokenizer.ggml.tokens".into(),
            V::Array(MetadataArray::String(tokens.into_iter().collect())),
        ),
        (
            "tokenizer.ggml.merges".into(),
            V::Array(MetadataArray::String([].into())),
        ),
        ("tokenizer.ggml.bos_token_id".into(), V::Uint32(1)),
        ("tokenizer.ggml.eos_token_id".into(), V::Uint32(2)),
        ("muse-spark.expert_weights_norm".into(), V::Bool(true)),
        (
            "muse-spark.attention.sliding_window_pattern".into(),
            V::Array(MetadataArray::Bool([true, false].into())),
        ),
    ]);
    for (key, value) in [
        ("block_count", 2),
        ("context_length", 128),
        ("vocab_size", vocab as u32),
        ("embedding_length", 256),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 64),
        ("attention.sliding_window", 5),
        ("expert_count", 4),
        ("expert_used_count", 2),
        ("expert_gating_func", 2),
        ("expert_feed_forward_length", 256),
        ("moe_latent_size", 256),
        ("image_token_id", 60),
        ("video_token_id", 61),
    ] {
        metadata.insert(format!("muse-spark.{key}"), V::Uint32(value));
    }
    for (key, value) in [
        ("attention.layer_norm_rms_epsilon", 1e-5),
        ("post_norm_epsilon", 1e-8),
        ("rope.freq_base_swa", 500_000.0),
        ("expert_weights_scale", 1.0),
        ("logit_scale", 0.17677669),
        ("final_logit_softcapping", 20.0),
    ] {
        metadata.insert(format!("muse-spark.{key}"), V::Float32(value));
    }
    let names = BTreeSet::from(["output.weight".into()]);
    let args = DecoderConfig::from_gguf_catalog(&names, &metadata.clone().into_iter().collect())?;
    let plan = gguf_plan(&args).map_err(|error| anyhow!(error))?;
    let checkpoint = root.join("muse-spark-00001-of-00002.gguf");
    let second_shard = root.join("muse-spark-00002-of-00002.gguf");
    write_schema_gguf_with_values(
        &checkpoint,
        Some(&second_shard),
        &metadata,
        &plan,
        |tensor| {
            let key = tensor.key.as_str();
            if matches!(key, "output.weight" | "token_embd.weight") {
                return match profile.label {
                    "BF16" => GgmlType::Bf16,
                    "Q8_0" => GgmlType::Q8_0,
                    _ => GgmlType::Q6K,
                };
            }
            if key.ends_with("ffn_gate_exps.weight") || key.ends_with("ffn_up_exps.weight") {
                profile.gate
            } else if key.ends_with("ffn_down_exps.weight") {
                profile.down
            } else if key.ends_with("ffn_latent_down.weight")
                || key.ends_with("ffn_latent_up.weight")
            {
                profile.latent
            } else if key.ends_with("attn_output.weight") {
                profile.attention_output
            } else if key.contains(".attn_") && tensor.shape.len() == 2 {
                profile.attention
            } else {
                GgmlType::F32
            }
        },
        publisher_coefficients,
    )?;
    Ok(Fixture {
        checkpoint: checkpoint.clone(),
        reference_checkpoint: checkpoint,
        family: "muse_spark",
        encoding: Encoding::MuseSparkGguf(profile),
        format: ArtifactFormat::Gguf,
        vocabulary: vocab,
        shards: 2,
    })
}

#[cfg(all(feature = "image", feature = "audio"))]
pub(super) fn spark_projector(root: &Path, encoding: GgmlType) -> Result<()> {
    use super::{fixtures::write_schema_gguf, multimodal};
    use oi_kit_inference_architectures::muse::projector_gguf_plan;
    use oi_kit_inference_gguf::Checkpoint;

    let profile = SparkGguf::from_recipe("muse-spark-gguf-bf16").expect("Spark BF16 fixture");
    let base = spark(root, profile)?;
    let primary = Checkpoint::open(&base.checkpoint)?;
    let text = DecoderConfig::from_gguf_catalog(
        &primary,
        &primary.metadata().clone().into_iter().collect(),
    )?;
    let mut metadata = BTreeMap::from([
        ("general.architecture".into(), V::String("clip".into())),
        ("general.type".into(), V::String("mmproj".into())),
        ("clip.has_vision_encoder".into(), V::Bool(true)),
        ("clip.has_audio_encoder".into(), V::Bool(true)),
        (
            "clip.vision.projector_type".into(),
            V::String("muse-glimmer".into()),
        ),
        (
            "clip.audio.projector_type".into(),
            V::String("muse-spark-audio".into()),
        ),
        (
            "clip.vision.image_mean".into(),
            V::Array(MetadataArray::Float32(vec![0.5; 3])),
        ),
        (
            "clip.vision.image_std".into(),
            V::Array(MetadataArray::Float32(vec![0.5; 3])),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            V::Float32(1e-5),
        ),
        (
            "clip.audio.attention.layer_norm_epsilon".into(),
            V::Float32(1e-6),
        ),
    ]);
    for (key, value) in [
        ("vision.embedding_length", 32),
        ("vision.feed_forward_length", 64),
        ("vision.block_count", 2),
        ("vision.attention.head_count", 2),
        ("vision.patch_size", 14),
        ("vision.spatial_merge_size", 2),
        ("vision.image_size", 896),
        ("vision.projection_dim", 256),
        ("audio.projection_dim", 256),
        ("audio.embedding_length", 64),
        ("audio.feed_forward_length", 256),
        ("audio.block_count", 8),
        ("audio.attention.head_count", 1),
        ("audio.num_mel_bins", 1),
        ("audio.conv_kernel_size", 7),
    ] {
        metadata.insert(format!("clip.{key}"), V::Uint32(value));
    }
    for (key, values) in [
        ("hidden_sizes", [32, 32, 64, 64]),
        ("patch_sizes", [16, 6, 5, 4]),
        ("depths", [2, 2, 2, 2]),
    ] {
        metadata.insert(
            format!("clip.audio.{key}"),
            V::Array(MetadataArray::Uint32(values.into())),
        );
    }
    let projected = text.with_gguf_projector_metadata(
        &metadata.clone().into_iter().collect(),
        Default::default(),
    )?;
    let plan = projector_gguf_plan(&projected).map_err(anyhow::Error::msg)?;
    let path = root.join("mmproj-muse-spark.gguf");
    write_schema_gguf(&path, &metadata, &plan, |tensor| {
        let name = tensor.key.as_str();
        if name == "v.patch_embd.weight" && encoding == GgmlType::F16 {
            return GgmlType::F16;
        }
        if name.starts_with("a.conv1d.") && tensor.shape.len() == 3 || name == "a.patch.0.weight" {
            return if encoding == GgmlType::Q8_0 {
                GgmlType::F16
            } else {
                encoding
            };
        }
        if matches!(name, "v.patch_embd.weight" | "v.position_embd.weight")
            || tensor.shape.len() != 2
        {
            GgmlType::F32
        } else {
            encoding
        }
    })?;
    let physical = Checkpoint::open(&path)?;
    for name in [
        "v.blk.0.attn_q.weight",
        "a.blk.0.ffn_up.weight",
        "mm.2.weight",
    ] {
        anyhow::ensure!(
            physical.tensors().any(|tensor| {
                let descriptor = tensor.descriptor();
                descriptor.name == name && descriptor.ggml_type == encoding
            }),
            "missing Muse Spark projector {name} with {encoding:?} encoding"
        );
    }
    multimodal::compare_media_parts(
        &base.checkpoint,
        "muse_spark",
        false,
        true,
        Default::default(),
    )
}
