//! Mistral Small 4, Leanstral and Large 3 use a softmax-routed latent decoder and Pixtral.
use crate::{
    decoder::PositionQueryScaling,
    latent_moe::{
        config::{MlaLayout, MlaMoePolicy, Routing, YarnConfig},
        LayerPolicy, MlaMoeArgs,
    },
    pixtral::{vision::specs::ProjectorSpec, ImageConfig, PixtralConfig},
};
use oi_kit_inference_checkpoint::{BlockFp8Format, BlockFp8ScaleEncoding, LinearFormat};
use oi_kit_inference_core::LayerSchedule;
use serde_json::{json, Value};
use std::collections::BTreeMap;
pub(crate) mod checkpoint;
pub(crate) mod composite;

pub(crate) fn recognizes(source: &Value) -> bool {
    source["text_config"]["model_type"] == "mistral4"
        || (!source["moe"].is_null() && !source["kv_lora_rank"].is_null())
}

fn integer(source: &Value, key: &str) -> Result<i32, String> {
    source[key]
        .as_i64()
        .and_then(|n| i32::try_from(n).ok())
        .ok_or_else(|| format!("invalid Mistral {key}"))
}
fn scalar(source: &Value, key: &str) -> Result<f32, String> {
    source[key]
        .as_f64()
        .map(|n| n as f32)
        .filter(|n| n.is_finite())
        .ok_or_else(|| format!("invalid Mistral {key}"))
}

pub(crate) fn parse(source: &Value) -> Result<MlaMoeArgs, String> {
    let native = source.get("model_type").is_none();
    let text = if native {
        source
    } else {
        &source["text_config"]
    };
    let moe = if native { &text["moe"] } else { text };
    let rope = if native {
        &text["yarn"]
    } else {
        &text["rope_parameters"]
    };
    let field = |hf, n| integer(text, if native { n } else { hf });
    let expert = |hf, n| integer(moe, if native { n } else { hf });
    let hidden = field("hidden_size", "dim")?;
    let layers = field("num_hidden_layers", "n_layers")?;
    let heads = field("num_attention_heads", "n_heads")?;
    let dense = integer(moe, "first_k_dense_replace")?;
    let original = integer(rope, "original_max_position_embeddings")?;
    let eps = scalar(text, if native { "norm_eps" } else { "rms_norm_eps" })?;
    if !(1..=4096).contains(&layers)
        || !(0..layers).contains(&dense)
        || field("num_key_value_heads", "n_kv_heads")? != heads
        || !text["sliding_window"].is_null()
        || text["tied_embeddings"] == true
        || text["tie_word_embeddings"] == true
        || text["attention_bias"] == true
        || text["mlp_bias"] == true
        || (native
            && (moe["route_every_n"] != 1
                || rope["apply_scale"] != false
                || text["llama_4_scaling"]["original_max_position_embeddings"] != original))
        || (!native
            && (text["hidden_act"] != "silu"
                || text["norm_topk_prob"] != true
                || text["rope_interleave"] != true
                || rope["rope_type"] != "yarn"
                || source["multimodal_projector_bias"] == true
                || source["projector_hidden_act"] != "gelu"
                || source["image_token_index"] != 10))
    {
        return Err("unsupported Mistral latent-attention or routing policy".into());
    }
    let quant = &source["quantization_config"];
    let static_fp8 = if native {
        source["quantization"]["qformat_weight"] == "fp8_e4m3"
            && source["quantization"]["qscheme_act"] == "TENSOR"
    } else {
        quant["quant_method"] == "fp8"
            && quant["activation_scheme"] == "static"
            && quant["weight_block_size"].is_null()
    };
    let group = &quant["config_groups"]["FP8_BLOCK"];
    let block = native
        && group["weights"]["block_structure"] == json!([128, 128])
        && group["input_activations"]["group_size"] == 128
        && group["input_activations"]["dynamic"] == true;
    let mlx = !native && source["quantization"]["mode"] == "affine";
    if !(mlx || static_fp8 || block || (quant.is_null() && source["quantization"].is_null())) {
        return Err("unsupported Mistral latent-attention quantization".into());
    }
    if static_fp8 && dense != 0 {
        return Err("static E4M3 requires a fully routed checkpoint".into());
    }
    let mut formats = BTreeMap::new();
    if static_fp8 {
        let width = expert("moe_intermediate_size", "expert_hidden_dim")?;
        for layer in 0..layers {
            for (field, rows, cols) in [
                ("gate_up_proj", width, hidden),
                ("down_proj", hidden, width),
            ] {
                formats.insert(
                    format!("model.layers.{layer}.mlp.experts.{field}"),
                    LinearFormat::E4M3BlockFp8(
                        BlockFp8Format::new(rows, cols, BlockFp8ScaleEncoding::StaticBf16Pair)
                            .map_err(|e| e.to_string())?,
                    ),
                );
            }
        }
    }
    let linear_format = if mlx {
        // The MLX-VLM layout packs the embedding, readout, routers and
        // experts. Every router override must agree with the global format.
        let format = oi_kit_inference_checkpoint::AffineQuantization::new(64, 8)
            .map_err(|e| e.to_string())?;
        let mut expected =
            json!({"mode":"affine","group_size":format.group_size,"bits":format.bits});
        for layer in 0..layers {
            let router = format!("model.layers.{layer}.mlp.gate");
            expected[format!("language_model.{router}")] =
                json!({"group_size":format.group_size,"bits":format.bits});
            formats.insert(format!("{router}.weight"), LinearFormat::Affine(format));
        }
        if dense != 0
            || source["quantization"] != expected
            || (!quant.is_null() && quant != &expected)
        {
            return Err("unsupported MLX Mistral affine configuration".into());
        }
        for name in ["model.embed_tokens.weight", "lm_head.weight"] {
            formats.insert(name.into(), LinearFormat::Affine(format));
        }
        LinearFormat::Affine(format)
    } else if block {
        for layer in 0..layers {
            for field in ["q_a_proj", "kv_a_proj_with_mqa"] {
                formats.insert(
                    format!("model.layers.{layer}.self_attn.{field}.weight"),
                    LinearFormat::Dense,
                );
            }
        }
        LinearFormat::E4M3BlockFp8(
            BlockFp8Format::new(128, 128, BlockFp8ScaleEncoding::FloatingPoint)
                .map_err(|e| e.to_string())?,
        )
    } else {
        LinearFormat::Dense
    };
    let schedule = (0..layers)
        .map(|i| {
            if i < dense {
                LayerPolicy::DenseMlp
            } else {
                LayerPolicy::SparseMoe
            }
        })
        .collect();
    let mut args = MlaMoeArgs::new(MlaMoePolicy {
        static_fp8,
        layout: MlaLayout::Mistral4,
        model_type: "mistral3".into(),
        split_kv: false,
        routing: Routing::Softmax,
        query_scaling: Some(PositionQueryScaling {
            original_max_positions: original,
            beta: if native {
                scalar(&text["llama_4_scaling"], "beta")?
            } else {
                scalar(rope, "llama_4_scaling_beta")?
            },
        }),
        hidden_size: hidden,
        intermediate_size: field("intermediate_size", "hidden_dim")?,
        moe_intermediate_size: expert("moe_intermediate_size", "expert_hidden_dim")?,
        num_hidden_layers: layers,
        num_attention_heads: heads,
        vocab_size: integer(text, "vocab_size")?,
        rms_norm_eps: eps,
        max_position_embeddings: integer(text, "max_position_embeddings")?,
        rope_theta: scalar(if native { text } else { rope }, "rope_theta")?,
        rope_interleave: true,
        rope_scaling: Some(YarnConfig {
            r#type: "yarn".into(),
            factor: scalar(rope, "factor")?,
            original_max_position_embeddings: original,
            beta_fast: scalar(rope, if native { "beta" } else { "beta_fast" })?,
            beta_slow: scalar(rope, if native { "alpha" } else { "beta_slow" })?,
            mscale: if native { 1. } else { scalar(rope, "mscale")? },
            mscale_all_dim: if native {
                1.
            } else {
                scalar(rope, "mscale_all_dim")?
            },
        }),
        q_lora_rank: Some(integer(text, "q_lora_rank")?),
        kv_lora_rank: integer(text, "kv_lora_rank")?,
        qk_nope_head_dim: integer(text, "qk_nope_head_dim")?,
        qk_rope_head_dim: integer(text, "qk_rope_head_dim")?,
        v_head_dim: integer(text, "v_head_dim")?,
        layer_schedule: LayerSchedule::new(layers as usize, schedule).map_err(|e| e.to_string())?,
        n_routed_experts: expert("n_routed_experts", "num_experts")?,
        n_shared_experts: expert("n_shared_experts", "num_shared_experts")?,
        num_experts_per_tok: integer(moe, "num_experts_per_tok")?,
        n_group: expert("n_group", "num_expert_groups")?,
        topk_group: expert("topk_group", "num_expert_groups_per_tok")?,
        norm_topk_prob: true,
        routed_scaling_factor: scalar(
            moe,
            if native {
                "routed_scale"
            } else {
                "routed_scaling_factor"
            },
        )?,
        num_nextn_predict_layers: 0,
        linear_format,
        linear_formats: formats,
        tie_word_embeddings: false,
    })
    .map_err(|e| e.to_string())?;
    args.independent_experts = native;
    args.mlx_switch_mlp = mlx;
    args.source_name = Some(if native {
        checkpoint::native_name
    } else if mlx {
        checkpoint::mlx_name
    } else {
        checkpoint::hf_name
    });

    let mut tower = source[if native {
        "vision_encoder"
    } else {
        "vision_config"
    }]
    .clone();
    if native {
        if tower["mm_projector_id"] != "patch_merge"
            || tower["image_token_id"] != 10
            || tower["image_break_token_id"] != 12
            || tower["image_end_token_id"] != 13
            || tower["adapter_bias"] == true
            || tower["add_pre_mm_projector_layer_norm"] != true
        {
            return Err("invalid Mistral image protocol".into());
        }
        tower["head_dim"] = json!(integer(&tower, "hidden_size")?
            .checked_div(integer(&tower, "num_attention_heads")?)
            .ok_or("invalid Pixtral heads")?);
        tower["model_type"] = json!("pixtral");
        tower["hidden_act"] = json!("silu");
        tower["rope_parameters"] = json!({"rope_type":"default","rope_theta":tower["rope_theta"]});
    }
    let merge = integer(if native { &tower } else { source }, "spatial_merge_size")?;
    if merge != 2 {
        return Err("invalid Mistral patch merge".into());
    }
    let mut vision: PixtralConfig = serde_json::from_value(tower).map_err(|e| e.to_string())?;
    let mut projector = ProjectorSpec::new(&vision, 2, hidden, eps).map_err(|e| e.to_string())?;
    if static_fp8 || mlx {
        std::sync::Arc::make_mut(&mut vision.tower)
            .eager_f32(crate::pixtral::vision::specs::EagerF32::Vector)
            .map_err(|e| e.to_string())?;
        projector
            .eager_f32(crate::pixtral::vision::specs::EagerF32::Vector)
            .map_err(|e| e.to_string())?;
    }
    args.image = Some(ImageConfig {
        vision,
        spatial_merge_size: 2,
        projector: projector.into(),
        causal: true,
        image_break: 12,
    });
    Ok(args)
}

use crate::latent_moe::{
    config::{invalid, ConfigError},
    gguf,
};
use oi_kit_inference_gguf::MetadataValue;
use std::collections::HashMap;

pub(crate) fn recognizes_gguf(metadata: &HashMap<String, MetadataValue>) -> bool {
    let get = |key: &str| metadata.get(key).and_then(MetadataValue::as_str);
    get("general.architecture") == Some("mistral4")
        || (get("general.architecture") == Some("deepseek2")
            && get("tokenizer.ggml.pre") == Some("tekken")
            && ["general.name", "general.basename"]
                .iter()
                .filter_map(|k| get(k))
                .any(|s| {
                    let name = s.to_ascii_lowercase().replace(' ', "-");
                    name.starts_with("mistral-large-3")
                        || matches!(
                            name.strip_prefix("mistralai_").unwrap_or(&name),
                            "leanstral" | "leanstral-2603"
                        )
                }))
}

pub(crate) fn parse_gguf(
    catalog: &impl crate::GgufTensorCatalog,
    metadata: &HashMap<String, MetadataValue>,
) -> Result<MlaMoeArgs, ConfigError> {
    if !crate::pixtral::tokenizer::matches_gguf(|key| metadata.get(key)) {
        return Err(invalid("invalid Mistral GGUF control vocabulary"));
    }
    let arch = gguf::gguf_string(metadata, "general.architecture")?;
    let key = |s: &str| format!("{arch}.{s}");
    let extent = gguf::gguf_i32(metadata, &key("rope.scaling.original_context_length"))?;
    if gguf::gguf_optional_i64(metadata, &key("attention.temperature_length"))?
        .is_some_and(|n| n != i64::from(extent))
    {
        return Err(invalid(
            "Mistral GGUF temperature and original context disagree",
        ));
    }
    let beta =
        gguf::gguf_optional_f32(metadata, &key("attention.temperature_scale"))?.unwrap_or(0.1);
    gguf::parse(
        catalog,
        metadata,
        MlaLayout::Mistral4,
        Routing::Softmax,
        Some(PositionQueryScaling {
            beta,
            original_max_positions: extent,
        }),
    )
}

pub(crate) fn is_gguf(c: &oi_kit_inference_gguf::Checkpoint) -> bool {
    let metadata = c.metadata();
    if !matches!(
        metadata
            .get("general.architecture")
            .and_then(MetadataValue::as_str),
        Some("deepseek2" | "mistral4")
    ) {
        return false;
    }
    recognizes_gguf(
        &[
            "general.architecture",
            "tokenizer.ggml.pre",
            "general.name",
            "general.basename",
        ]
        .into_iter()
        .filter_map(|k| metadata.get(k).map(|v| (k.to_owned(), v.clone())))
        .collect(),
    )
}
pub(crate) fn with_companion(
    args: &MlaMoeArgs,
    primary: &oi_kit_inference_gguf::Checkpoint,
    companion: &oi_kit_inference_gguf::Checkpoint,
) -> Result<(MlaMoeArgs, crate::pixtral::gguf::VisionGgufPlan), String> {
    let name = primary
        .metadata()
        .get("general.name")
        .and_then(MetadataValue::as_str)
        .ok_or("missing decoder release")?;
    if companion
        .metadata()
        .get("general.name")
        .and_then(MetadataValue::as_str)
        != Some(name)
    {
        return Err("Pixtral companion and decoder releases differ".into());
    }
    let (hidden_size, intermediate_size, num_hidden_layers, head_dim) = match args.hidden_size {
        4096 => (1024, 4096, 24, 64),
        7168 => (1664, 8192, 48, 104),
        _ => return Err("unknown Mistral Pixtral configuration".into()),
    };
    let vision = PixtralConfig::new(crate::pixtral::PixtralPolicy {
        model_type: "pixtral".into(),
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads: 16,
        head_dim,
        num_channels: 3,
        patch_size: 14,
        image_size: 1540,
        hidden_act: "silu".into(),
        rope_parameters: json!({"rope_type":"default","rope_theta":10000.0}),
    })?;
    let projector = ProjectorSpec::new(&vision, 2, args.hidden_size, args.rms_norm_eps)
        .map_err(|e| e.to_string())?;
    let image = ImageConfig {
        vision,
        projector: projector.into(),
        spatial_merge_size: 2,
        causal: true,
        image_break: 12,
    };
    let profile = crate::pixtral::gguf::Profile {
        image,
        hidden: args.hidden_size,
        intermediate: args.intermediate_size,
        theta: args.rope_theta as f64,
        large_moe: args.hidden_size == 7168,
    };
    let plan = crate::pixtral::gguf::VisionGgufPlan::from_checkpoint(companion, &profile)
        .map_err(|e| e.to_string())?;
    let mut config = args.clone();
    config.image = Some(profile.image);
    Ok((config, plan))
}
