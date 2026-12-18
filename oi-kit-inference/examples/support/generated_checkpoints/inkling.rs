use super::{
    fixtures::{iter_dense_values, vocabulary, write_safetensors, write_schema_gguf, SafeTensor},
    Encoding, Fixture,
};
use anyhow::{Context, Result};
use half::bf16;
use oi_kit_inference_architectures::inkling::{gguf_plan, mmproj_gguf_plan, ModelArgs};
use oi_kit_inference_checkpoint::{
    schema::{StoredDtypeConstraint, TensorRequirement},
    StoredDtype,
};
use oi_kit_inference_core::ArtifactFormat;
use oi_kit_inference_gguf::{GgmlType, MetadataArray, MetadataValue as V};
use safetensors::Dtype;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};

// The released hMLP selects its spatial-stage width from the decoder width.
const DECODER_WIDTH: u32 = 4096;

// Only content slots are replaced by the publisher. Keep the separately
// embedded opening markers at 60 and 61 in both artifact formats.
const IMAGE_SLOT: u32 = 58;
const AUDIO_SLOT: u32 = 59;

pub(super) fn small_config(width: u32) -> Value {
    let text = json!({
        "model_max_length": 128, "torch_dtype": "bfloat16",
        "hidden_size": width, "num_hidden_layers": 2, "vocab_size": 64,
        "unpadded_vocab_size": 63, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 16, "d_rel": 8, "rel_extent": 16,
        "q_bias": false, "o_bias": false, "log_scaling_n_floor": 8,
        "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6,
        "use_embed_norm": true, "local_layer_ids": [0], "dense_mlp_idx": 1,
        "use_sconv": true, "sconv_kernel_size": 4, "logits_mup_width_multiplier": 16.0,
        "swa_head_dim": 16, "swa_num_attention_heads": 4, "swa_num_key_value_heads": 2,
        "sliding_window_size": 4, "n_routed_experts": 4, "num_experts_per_tok": 2,
        "n_shared_experts": 2, "shared_expert_sink": true,
        "dense_intermediate_size": 128, "intermediate_size": 32, "route_scale": 8.0,
        "use_gate_bias": true, "gate_activation": "sigmoid",
        "norm_after_topk": true, "use_global_scale": true
    });
    json!({
        "model_type": "inkling_mm_model", "architectures": ["InklingForConditionalGeneration"],
        "image_token_id": IMAGE_SLOT, "audio_token_id": AUDIO_SLOT, "text_config": text,
        "mtp_config": {"num_nextn_predict_layers": 1, "chain_hidden_post_norm": false, "local_layer_ids": [0]}
    })
}

pub(super) fn small_safetensors_media(root: &Path, encoding: Encoding) -> Result<Fixture> {
    let packed = matches!(encoding, Encoding::InklingNvFp4);
    let mlx = matches!(encoding, Encoding::InklingMlxMxFp4);
    let path = root.join("inkling");
    let mut config = small_config(DECODER_WIDTH);
    let config_fields = config.as_object_mut().context("missing model config")?;
    if mlx {
        let quantization = json!({"group_size": 32, "bits": 4, "mode": "mxfp4"});
        config_fields.insert("quantization".into(), quantization.clone());
        config_fields.insert("quantization_config".into(), quantization);
    }
    config_fields.insert("image_bos_token_id".into(), 60.into());
    config_fields.insert("audio_bos_token_id".into(), 61.into());
    config_fields.insert(
        "vision_config".into(),
        json!({
            "vision_encoder_type": "hmlp", "text_hidden_size": DECODER_WIDTH,
            "patch_size": 40, "temporal_patch_size": 2, "num_channels": 3,
            "num_hidden_layers": 4, "use_vision_norm": true, "rms_norm_eps": 1e-6
        }),
    );
    config_fields.insert(
        "audio_config".into(),
        json!({
            "text_hidden_size": DECODER_WIDTH, "num_codebooks": 80, "codebook_size": 16,
            "bias": false, "use_audio_norm": true, "audio_mode": "dmel", "rms_norm_eps": 1e-6
        }),
    );
    let mut args = ModelArgs::from_hf_json(&serde_json::to_vec(&config)?)?;
    if packed {
        use oi_kit_inference_checkpoint::WeightQuantization;
        args = oi_kit_inference_architectures::inkling::checkpoint::with_checkpoint_formats(
            &args,
            ["gate_up_proj", "down_proj"]
                .into_iter()
                .map(|name| {
                    (
                        format!("model.layers.1.moe.experts.{name}"),
                        WeightQuantization::NvFp4,
                    )
                })
                .collect(),
        )
        .map_err(anyhow::Error::msg)?;
    }
    let plan = oi_kit_inference_architectures::inkling::safetensors_plan(&args)
        .map_err(anyhow::Error::msg)?;
    let mut tensors = plan.common_tensors.iter().collect::<Vec<_>>();
    for group in plan.layout_groups.iter().filter(|group| group.required) {
        let variant = match group.variants.as_slice() {
            [variant] => Some(variant),
            variants => variants
                .iter()
                .find(|variant| variant.id == "released interleaved"),
        }
        .with_context(|| format!("no released fixture layout for {}", group.id))?;
        tensors.extend(&variant.tensors);
    }
    // Released BF16 and NVFP4 shards also contain a dense prediction tail.
    // Append it after the decoder and both media towers so the seed index
    // of each target parameter is independent of the predictor.
    tensors.sort_by_key(|entry| entry.key.starts_with("model.mtp."));
    let weights = tensors
        .into_iter()
        .filter(|entry| entry.requirement == TensorRequirement::Required)
        .enumerate()
        .map(|(index, entry)| -> Result<SafeTensor> {
            if packed && entry.key.contains(".mlp.experts.") {
                return nvfp4_tensor(entry, &plan, index);
            }
            if mlx {
                return mlx_tensor(entry, index);
            }
            let values = iter_dense_values(&entry.key, &entry.shape, 64, index);
            let dtype = if encoding.uses_f32(&entry.key) {
                Dtype::F32
            } else {
                Dtype::BF16
            };
            let bytes = if dtype == Dtype::F32 {
                values.into_iter().flat_map(f32::to_le_bytes).collect()
            } else {
                values
                    .into_iter()
                    .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                    .collect()
            };
            Ok(SafeTensor {
                name: entry.key.clone(),
                shape: entry.shape.clone(),
                dtype,
                bytes,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    write_safetensors(&path, &config, 2, true, &weights)?;
    if packed {
        std::fs::write(
            path.join("hf_quant_config.json"),
            br#"{"quantization":{"quant_algo":"NVFP4"}}"#,
        )?;
    }
    Ok(Fixture {
        checkpoint: path.clone(),
        reference_checkpoint: path,
        format: ArtifactFormat::SafeTensors,
        encoding,
        family: "inkling",
        vocabulary: 63,
        shards: 2,
    })
}

fn mlx_tensor(
    entry: &oi_kit_inference_checkpoint::schema::SafetensorsTensorConstraint,
    index: usize,
) -> Result<SafeTensor> {
    let count = entry.shape.iter().product::<usize>();
    let values = || iter_dense_values(&entry.key, &entry.shape, 64, index);
    let (dtype, bytes) = match &entry.dtype {
        StoredDtypeConstraint::Exact(StoredDtype::U32) => (
            Dtype::U32,
            (0..count)
                .scan(0x9e3779b9_u32.wrapping_mul(index as u32 + 1), |state, _| {
                    *state ^= *state << 13;
                    *state ^= *state >> 17;
                    *state ^= *state << 5;
                    Some(state.to_le_bytes())
                })
                .flatten()
                .collect(),
        ),
        StoredDtypeConstraint::Exact(StoredDtype::U8) => (
            Dtype::U8,
            (0..count).map(|i| 119 + ((i + index) % 3) as u8).collect(),
        ),
        StoredDtypeConstraint::Exact(StoredDtype::F32) => (
            Dtype::F32,
            (0..count).flat_map(|_| 1_f32.to_le_bytes()).collect(),
        ),
        dtype
            if dtype.accepts(&StoredDtype::F32)
                && (entry.key.ends_with("e_score_correction_bias")
                    || entry.key.ends_with("layers.1.mlp.global_scale")) =>
        {
            (Dtype::F32, values().flat_map(f32::to_le_bytes).collect())
        }
        dtype if dtype.accepts(&StoredDtype::BF16) => (
            Dtype::BF16,
            values()
                .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                .collect(),
        ),
        _ => anyhow::bail!("unexpected MLX source type for {}", entry.key),
    };
    Ok(SafeTensor {
        name: entry.key.clone(),
        shape: entry.shape.clone(),
        dtype,
        bytes,
    })
}

fn nvfp4_tensor(
    entry: &oi_kit_inference_checkpoint::schema::SafetensorsTensorConstraint,
    plan: &oi_kit_inference_checkpoint::schema::SafetensorsCheckpointPlan,
    salt: usize,
) -> Result<SafeTensor> {
    use oi_kit_inference_checkpoint::{schema::StoredDtypeConstraint::Exact, StoredDtype};
    let count = entry.shape.iter().product::<usize>();
    let (dtype, bytes) = match entry.dtype {
        Exact(StoredDtype::U8) => (
            Dtype::U8,
            (0..count).map(|i| (i * 13 + salt * 29) as u8).collect(),
        ),
        Exact(StoredDtype::F8E4M3) => (
            Dtype::F8_E4M3,
            (0..count).map(|i| 0x28 + (i % 7) as u8).collect(),
        ),
        Exact(StoredDtype::F32) => (
            Dtype::F32,
            (0..count)
                .flat_map(|i| ((i + 1) as f32 / 128.0).to_le_bytes())
                .collect(),
        ),
        Exact(StoredDtype::BF16) => (Dtype::BF16, bf16::ONE.to_le_bytes().repeat(count)),
        Exact(StoredDtype::I64) => {
            let key = entry
                .key
                .strip_suffix(".original_shape")
                .context("missing NVFP4 bank key")?;
            let packed = plan
                .common_tensors
                .iter()
                .find(|tensor| tensor.key == key)
                .context("missing NVFP4 bank")?;
            let [experts, rows, columns] = packed.shape.as_slice() else {
                anyhow::bail!("invalid NVFP4 bank shape");
            };
            (
                Dtype::I64,
                [*experts as i64, *rows as i64, (2 * columns) as i64]
                    .into_iter()
                    .flat_map(i64::to_le_bytes)
                    .collect(),
            )
        }
        ref dtype => anyhow::bail!("unexpected NVFP4 source dtype {dtype:?}"),
    };
    Ok(SafeTensor {
        name: entry.key.clone(),
        shape: entry.shape.clone(),
        dtype,
        bytes,
    })
}

/// A compact sample of the tensor encodings present in a published Unsloth shard.
#[derive(Clone, Copy)]
pub(super) struct PublishedGguf {
    pub label: &'static str,
    routed: [GgmlType; 3],
    shared: [GgmlType; 2],
    attention: [GgmlType; 2],
}

impl PublishedGguf {
    pub fn from_recipe(recipe: &str) -> Option<Self> {
        use GgmlType::*;
        let suffix = recipe.strip_prefix("inkling-small-gguf-")?;
        let label = PUBLISHED_GGUF_LABELS.iter().copied().find(|label| {
            label
                .bytes()
                .map(|b| {
                    if b == b'_' {
                        b'-'
                    } else {
                        b.to_ascii_lowercase()
                    }
                })
                .eq(suffix.bytes())
        })?;
        let [gate, up, down, shared_up, shared_down, attention, kv] = match label {
            "UD-IQ1_M" => [IQ1M, IQ2XXS, IQ3XXS, Q5K, Q6K, Q5K, Q5K],
            "UD-IQ1_S" => [IQ1S, IQ2XXS, IQ3XXS, Q5K, Q6K, Q5K, Q5K],
            "UD-IQ2_M" => [IQ2XXS, IQ2XXS, IQ3XXS, Q5K, Q6K, Q5K, Q6K],
            "UD-IQ2_XXS" => [IQ2XXS, IQ2XXS, IQ3XXS, Q5K, Q6K, Q5K, Q5K],
            "UD-IQ3_S" => [IQ2S, IQ2S, IQ4XS, Q6K, Q6K, Q6K, Q6K],
            "UD-IQ3_XXS" => [IQ2S, IQ2S, IQ3S, Q6K, Q6K, Q6K, Q6K],
            "UD-IQ4_NL" => [IQ3S, IQ3S, IQ4NL, Q8_0, Q8_0, Q8_0, Q8_0],
            "UD-IQ4_XS" => [IQ3S, IQ3S, IQ4XS, Q8_0, Q8_0, Q8_0, Q8_0],
            "UD-Q2_K_XL" => [IQ2XS, IQ2XS, IQ3XXS, Q5K, Q6K, Q5K, Q6K],
            "UD-Q3_K_M" | "UD-Q3_K_XL" => [IQ3XXS, IQ3XXS, IQ4XS, Q8_0, Q8_0, Q8_0, Q8_0],
            "UD-Q4_K_M" | "UD-Q4_K_XL" => [Q4K, Q4K, Q5K, Q8_0, Q8_0, Q8_0, Q8_0],
            "UD-Q4_K_S" => [Q4K, Q4K, Q4K, Q8_0, Q8_0, Q8_0, Q8_0],
            "UD-Q5_K_M" | "UD-Q5_K_XL" => [Q5K, Q5K, Q6K, Q8_0, Q8_0, Q8_0, Q8_0],
            "UD-Q5_K_S" => [Q5K, Q5K, Q5K, Q8_0, Q8_0, Q8_0, Q8_0],
            "UD-Q6_K" => [Q6K, Q6K, Q6K, Q8_0, Q8_0, Q8_0, Q8_0],
            "UD-Q6_K_XL" => [Q6K, Q6K, Q8_0, Q8_0, Q8_0, Q8_0, Q8_0],
            "UD-Q8_K_XL" => [Q8_0, Q8_0, Q8_0, Q8_0, Q8_0, Q8_0, Q8_0],
            _ => return None,
        };
        Some(Self {
            label,
            routed: [gate, up, down],
            shared: [shared_up, shared_down],
            attention: [attention, kv],
        })
    }

    pub fn encoding(self, key: &str) -> GgmlType {
        let parameter = key
            .strip_suffix(".weight")
            .and_then(|name| name.rsplit('.').next());
        match parameter {
            Some("ffn_gate_exps") => self.routed[0],
            Some("ffn_up_exps") => self.routed[1],
            Some("ffn_down_exps") => self.routed[2],
            Some("ffn_gate_shexp" | "ffn_up_shexp") => self.shared[0],
            Some("ffn_down_shexp") => self.shared[1],
            Some("attn_k" | "attn_v") => self.attention[1],
            _ => self.attention[0],
        }
    }
}

const PUBLISHED_GGUF_LABELS: &[&str] = &[
    "UD-IQ1_M",
    "UD-IQ1_S",
    "UD-IQ2_M",
    "UD-IQ2_XXS",
    "UD-IQ3_S",
    "UD-IQ3_XXS",
    "UD-IQ4_NL",
    "UD-IQ4_XS",
    "UD-Q2_K_XL",
    "UD-Q3_K_M",
    "UD-Q3_K_XL",
    "UD-Q4_K_M",
    "UD-Q4_K_S",
    "UD-Q4_K_XL",
    "UD-Q5_K_M",
    "UD-Q5_K_S",
    "UD-Q5_K_XL",
    "UD-Q6_K",
    "UD-Q6_K_XL",
    "UD-Q8_K_XL",
];

pub(super) fn small_gguf(root: &Path, target: Encoding, projector: GgmlType) -> Result<Fixture> {
    use V::Uint32 as U;

    let (main_type, file_type, published) = match target {
        Encoding::GgufBf16 => (GgmlType::Bf16, Some(32), None),
        Encoding::Q8 => (GgmlType::Q8_0, Some(7), None),
        Encoding::InklingGgufMxFp4 => (GgmlType::MxFp4, Some(38), None),
        // Mixed variants are checked against the physical tensor encodings.
        Encoding::InklingGgufUd(profile) => (GgmlType::F32, None, Some(profile)),
        _ => anyhow::bail!("unexpected Inkling GGUF target encoding"),
    };
    let expert_width = if published.is_some() { 256 } else { 64 };
    let attention_width = if published.is_some() { 64 } else { 16 };
    let mut tokens = vocabulary();
    tokens[IMAGE_SLOT as usize] = "<|unused_200054|>".into();
    tokens[AUDIO_SLOT as usize] = "<|unused_200053|>".into();
    tokens[60] = "<|content_image|>".into();
    tokens[61] = "<|content_audio_input|>".into();
    let mut metadata = BTreeMap::from([
        ("general.architecture".into(), V::String("inkling".into())),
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
        ("tokenizer.ggml.bos_token_id".into(), U(1)),
        ("tokenizer.ggml.eos_token_id".into(), U(2)),
        (
            "tokenizer.chat_template".into(),
            V::String("{{ messages[0].content }}".into()),
        ),
        (
            "inkling.attention.sliding_window_pattern".into(),
            V::Array(MetadataArray::Bool([true, false].into())),
        ),
        (
            "inkling.attention.head_count_kv".into(),
            V::Array(MetadataArray::Uint32([2, 2].into())),
        ),
    ]);
    for (name, value) in [
        ("context_length", 128),
        ("embedding_length", DECODER_WIDTH),
        ("vocab_size", 64),
        ("unpadded_vocab_size", 63),
        ("block_count", 2),
        ("dense_block_count", 1),
        ("attention.head_count", 4),
        ("attention.key_length", attention_width),
        ("attention.sliding_window", 4),
        ("d_rel", 8),
        ("rel_extent", 16),
        ("log_scaling_n_floor", 8),
        ("shortconv_kernel", 4),
        ("expert_count", 4),
        ("expert_used_count", 2),
        ("expert_shared_count", 2),
        ("expert_feed_forward_length", expert_width),
        ("feed_forward_length", expert_width * 2),
        ("image_token_id", IMAGE_SLOT),
        ("audio_token_id", AUDIO_SLOT),
    ] {
        metadata.insert(format!("inkling.{name}"), U(value));
    }
    for (name, value) in [
        ("log_scaling_alpha", 0.1),
        ("logit_scale_denom", 16.0),
        ("attention.layer_norm_rms_epsilon", 1e-6),
        ("expert_weights_scale", 8.0),
    ] {
        metadata.insert(format!("inkling.{name}"), V::Float32(value));
    }
    if let Some(file_type) = file_type {
        metadata.insert("general.file_type".into(), U(file_type));
    }
    let model_metadata = metadata.clone().into_iter().collect();
    let args = ModelArgs::from_gguf_metadata(&model_metadata)?;
    let checkpoint = root.join("inkling.gguf");
    write_schema_gguf(
        &checkpoint,
        &metadata,
        &gguf_plan(&args).map_err(anyhow::Error::msg)?,
        |tensor| {
            if let Some(profile) = published {
                profile.encoding(&tensor.key)
            } else if main_type == GgmlType::MxFp4 && !tensor.key.ends_with("_exps.weight") {
                GgmlType::Q8_0
            } else {
                main_type
            }
        },
    )?;

    let metadata = BTreeMap::from([
        ("general.architecture".into(), V::String("clip".into())),
        (
            "clip.vision.projector_type".into(),
            V::String("inkling".into()),
        ),
        (
            "clip.audio.projector_type".into(),
            V::String("inkling".into()),
        ),
        ("clip.has_vision_encoder".into(), V::Bool(true)),
        ("clip.has_audio_encoder".into(), V::Bool(true)),
        ("clip.vision.projection_dim".into(), U(DECODER_WIDTH)),
        ("clip.vision.patch_size".into(), U(40)),
        ("clip.vision.image_size".into(), U(40)),
        ("clip.vision.embedding_length".into(), U(3)),
        ("clip.vision.block_count".into(), U(4)),
        ("clip.audio.projection_dim".into(), U(DECODER_WIDTH)),
        ("clip.audio.embedding_length".into(), U(DECODER_WIDTH)),
        ("clip.audio.num_mel_bins".into(), U(80)),
    ]);
    let projector_args = args.with_gguf_projector_metadata(
        &model_metadata,
        &metadata.clone().into_iter().collect(),
        HashMap::new(),
    )?;
    write_schema_gguf(
        &root.join("mmproj-inkling.gguf"),
        &metadata,
        &mmproj_gguf_plan(&projector_args).map_err(anyhow::Error::msg)?,
        |_| projector,
    )?;

    Ok(Fixture {
        checkpoint: checkpoint.clone(),
        reference_checkpoint: checkpoint,
        format: ArtifactFormat::Gguf,
        encoding: target,
        family: "inkling",
        vocabulary: 63,
        shards: 1,
    })
}
