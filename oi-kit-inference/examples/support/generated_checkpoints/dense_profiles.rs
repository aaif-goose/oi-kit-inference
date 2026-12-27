use super::{
    fixtures::{self, DenseStorage},
    Encoding, Fixture,
};
use anyhow::{ensure, Context, Result};
use oi_kit_inference_architectures::configuration::{resolve_model_config, ModelKind};
use oi_kit_inference_checkpoint::{schema::TensorRequirement, StoredDtype};
use serde_json::{json, Value};
use std::path::Path;

pub(super) fn gemma4_e4b_text() -> Value {
    json!({
        "model_type": "gemma4_text", "hidden_size": 64, "intermediate_size": 128,
        "num_hidden_layers": 5, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 16, "global_head_dim": 32, "vocab_size": 64,
        "max_position_embeddings": 160, "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true, "num_kv_shared_layers": 2,
        "hidden_size_per_layer_input": 32, "vocab_size_per_layer_input": 64,
        "attention_k_eq_v": false, "use_double_wide_mlp": false, "sliding_window": 5,
        "layer_types": ["sliding_attention", "sliding_attention", "full_attention",
                        "sliding_attention", "full_attention"],
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0,
                               "partial_rotary_factor": 0.25}
        }
    })
}

pub(super) fn gemma4_large_text(moe: bool) -> Value {
    let mut text = json!({
        "model_type": "gemma4_text", "hidden_size": 32, "intermediate_size": 64,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 8, "global_head_dim": 16, "num_global_key_value_heads": 1,
        "vocab_size": 64, "max_position_embeddings": 128, "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true, "num_kv_shared_layers": 0,
        "attention_k_eq_v": true, "sliding_window": 5,
        "layer_types": ["sliding_attention", "full_attention"],
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25}
        }
    });
    if moe {
        text["enable_moe_block"] = true.into();
        text["num_experts"] = 4.into();
        text["top_k_experts"] = 2.into();
        text["moe_intermediate_size"] = 24.into();
    }
    text
}

pub(super) fn generate(root: &Path, recipe: &str) -> Result<Fixture> {
    let assistant = recipe.strip_prefix("muse-glimmer-15-draft-");
    let glimmer_15 = recipe.starts_with("muse-glimmer-15-text-") || assistant.is_some();
    let packed = match recipe {
        "muse-glimmer-15-text-int4" => Some(false),
        "muse-glimmer-15-text-nvfp4" => Some(true),
        _ => None,
    };
    let glimmer_mlx = recipe.strip_prefix("muse-glimmer-mlx-");
    let diffusion_mlx = recipe.strip_prefix("diffusion-gemma-mlx-");
    let recipe = if diffusion_mlx.is_some() {
        "diffusion-gemma-text-bf16"
    } else if glimmer_mlx.is_some() || glimmer_15 {
        "muse-glimmer-text-bf16"
    } else {
        recipe
    };
    let (recipe, affine) = match recipe.rsplit_once("-mlx-affine") {
        Some((
            base @ ("lfm2"
            | "qwen2"
            | "qwen3"
            | "qwen3-next"
            | "mistral-small32"
            | "leanstral"
            | "nemotron-labs-diffusion"
            | "kimi-linear"),
            bits,
        )) => (base, Some(super::affine_bits(bits)?)),
        _ => (recipe, None),
    };
    let recipe = match (recipe, affine) {
        ("mistral-small32", Some(_)) => "mistral-small32-bf16",
        ("lfm2", Some(_)) => "lfm2-bf16",
        ("qwen2", Some(_)) => "qwen2-mlx-base",
        ("qwen3", Some(_)) => "qwen3-bf16",
        ("qwen3-next", Some(_)) => "qwen3-next-bf16",
        ("kimi-linear", Some(_)) => "kimi-linear-bf16",
        ("nemotron-labs-diffusion", Some(_)) => "nemotron-labs-diffusion-text-bf16",
        _ => recipe,
    };
    let (model_type, family, shards, options, signatures, layout) = match recipe {
        "llama32-bf16" => (
            "llama",
            ModelKind::Llama,
            1,
            json!({
                "tie_word_embeddings": true, "rope_theta": 500000.0,
                "rope_scaling": {
                    "rope_type": "llama3", "factor": 32.0, "original_max_position_embeddings": 8,
                    "low_freq_factor": 1.0, "high_freq_factor": 4.0
                }
            }),
            &[
                "model.embed_tokens.weight",
                "model.layers.0.self_attn.q_proj.weight",
            ][..],
            None,
        ),
        "mistral-small4-fp8"
        | "leanstral"
        | "mistral-small4-native"
        | "mistral-large3-fp8"
        | "mistral-large3-bf16" => (
            "mistral3",
            ModelKind::Mistral3,
            1,
            json!({
                "text_config":{
                    "model_type":"mistral4","hidden_size":128,"intermediate_size":256,"num_hidden_layers":2,
                    "num_attention_heads":4,"num_key_value_heads":4,"head_dim":64,"rms_norm_eps":1e-6,
                    "hidden_act":"silu","vocab_size":64,"tie_word_embeddings":false,
                    "first_k_dense_replace":0,"max_position_embeddings":2048,
                    "n_routed_experts":8,"num_experts_per_tok":4,"n_shared_experts":1,
                    "n_group":1,"topk_group":1,"norm_topk_prob":true,"routed_scaling_factor":1.0,
                    "moe_intermediate_size":256,"kv_lora_rank":128,"q_lora_rank":128,
                    "qk_nope_head_dim":32,"qk_rope_head_dim":32,"v_head_dim":64,"rope_interleave":true,
                    "rope_parameters":{"rope_type":"yarn","rope_theta":10000.0,
                        "factor":128.0,"original_max_position_embeddings":16,"llama_4_scaling_beta":0.1,
                        "beta_fast":32.0,"beta_slow":1.0,"mscale":1.0,"mscale_all_dim":1.0}
                },
                "vision_config":{"model_type":"pixtral","hidden_size":32,"intermediate_size":64,
                    "num_hidden_layers":2,"num_attention_heads":4,"head_dim":8,"hidden_act":"silu",
                    "num_channels":3,"image_size":32,"patch_size":2,
                    "rope_parameters":{"rope_type":"default","rope_theta":10000.0}},
                "image_token_index":10,"spatial_merge_size":2,"projector_hidden_act":"gelu",
                "vision_feature_layer":-1,"multimodal_projector_bias":false
            }),
            &["model.vision_tower.patch_conv.weight","model.layers.0.mlp.experts.gate_up_proj"][..],
            None,
        ),
        "pixtral-bf16" | "pixtral-large-bf16" | "ministral3-bf16" | "ministral3-fp8" | "ministral3-fp8-dequantized" | "mistral-small32-bf16"
        | "devstral-small2-fp8" | "devstral2-fp8" | "mistral-medium35-fp8" => {
            let ministral = recipe.starts_with("ministral3-");
            let mut text = json!({
                "model_type":"mistral","hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,
                "num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"rms_norm_eps":1e-5,
                "hidden_act":"silu","vocab_size":64,"tie_word_embeddings":ministral,
                "max_position_embeddings":128,"rope_theta":1000000000.0,"sliding_window":null
            });
            let yarn = match recipe {
                "devstral-small2-fp8" => Some((48, 1e8, 32.0, 0.1, 1.0)),
                "devstral2-fp8" | "mistral-medium35-fp8" => Some((64, 1e6, 4.0, 0.0, 0.0)),
                _ if ministral => Some((16, 1e6, 32.0, 0.1, 1.0)),
                _ => None,
            };
            if let Some((factor, theta, fast, gain, all_dim)) = yarn {
                text["model_type"] = json!("ministral3");
                text["max_position_embeddings"] = json!(8 * factor);
                text["rope_theta"] = json!(theta);
                text["rope_parameters"] = json!({"rope_type":"yarn","rope_theta":theta,
                    "factor":f64::from(factor),"original_max_position_embeddings":8,
                    "llama_4_scaling_beta":gain,"beta_fast":fast,"beta_slow":1.0,
                    "mscale":1.0,"mscale_all_dim":all_dim});
            }
            let (heads, head_dim) = if recipe == "mistral-medium35-fp8" { (2, 104) } else { (4, 8) };
            (
                "mistral3",
                ModelKind::Mistral3,
                2,
                json!({
                    "text_config":text,"vision_config":{"model_type":"pixtral","hidden_size":heads * head_dim,
                        "intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":heads,"head_dim":head_dim,
                        "hidden_act":"silu","num_channels":3,"image_size":32,"patch_size":2,"rope_theta":10000.0},
                    "tie_word_embeddings":ministral,"image_token_index":10,"spatial_merge_size":2,
                    "projector_hidden_act":"gelu","vision_feature_layer":-1,"multimodal_projector_bias":false
                }),
                if recipe == "devstral2-fp8" {
                    &["model.layers.0.self_attn.q_proj.weight"][..]
                } else {
                    &["model.vision_tower.patch_conv.weight", "model.layers.0.self_attn.q_proj.weight"][..]
                },
                None,
            )
        }
        "mistral-bf16" => (
            "mistral",
            ModelKind::Llama,
            2,
            json!({"sliding_window": 4}),
            &["model.layers.0.self_attn.q_proj.weight"][..],
            None,
        ),
        "phi4-bf16" => (
            "phi3",
            ModelKind::Llama,
            2,
            json!({"rope_theta": 250000.0}),
            &[
                "model.layers.0.self_attn.qkv_proj.weight",
                "model.layers.0.mlp.gate_up_proj.weight",
            ][..],
            None,
        ),
        "gemma2-bf16" => (
            "gemma2",
            ModelKind::Gemma2,
            2,
            json!({
                "tie_word_embeddings": true, "head_dim": 16, "query_pre_attn_scalar": 16,
                "sliding_window": 4, "layer_types": ["sliding_attention", "full_attention"],
                "attn_logit_softcapping": 50.0, "final_logit_softcapping": 30.0
            }),
            &[
                "model.layers.0.pre_feedforward_layernorm.weight",
                "model.layers.0.post_feedforward_layernorm.weight",
            ][..],
            None,
        ),
        "diffusion-gemma-text-bf16" => (
            "diffusion_gemma",
            ModelKind::DiffusionGemma,
            2,
            json!({"canvas_length": 4, "tie_word_embeddings": true, "text_config": {
                "model_type": "diffusion_gemma_text", "hidden_size": 32, "intermediate_size": 48,
                "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                "head_dim": 8, "global_head_dim": 16, "num_global_key_value_heads": 1,
                "vocab_size": 64, "max_position_embeddings": 128, "rms_norm_eps": 1e-6,
                "hidden_activation": "gelu_pytorch_tanh", "use_bidirectional_attention": "vision",
                "num_experts": 4, "top_k_experts": 2, "moe_intermediate_size": 24,
                "sliding_window": 8, "final_logit_softcapping": 30.0,
                "layer_types": ["sliding_attention", "full_attention"],
                "rope_parameters": {
                    "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                    "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25}
                }
            }}),
            &[][..],
            Some("single fused gate and up"),
        ),
        "gemma4-text-bf16" => (
            "gemma4",
            ModelKind::Gemma4,
            1,
            json!({"text_config": {
                "model_type": "gemma4_text", "hidden_size": 32, "intermediate_size": 64,
                "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
                "head_dim": 8, "vocab_size": 64, "max_position_embeddings": 128,
                "rms_norm_eps": 1e-5, "tie_word_embeddings": true, "num_kv_shared_layers": 2,
                "hidden_size_per_layer_input": 8, "vocab_size_per_layer_input": 64,
                "attention_k_eq_v": false, "sliding_window": 5,
                "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"]
            }}),
            &[][..],
            None,
        ),
        "gemma4-e2b-assistant-mlx-target" => {
            let mut text = gemma4_e4b_text();
            text["num_hidden_layers"] = 4.into();
            text["layer_types"] = json!([
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention"
            ]);
            (
                "gemma4",
                ModelKind::Gemma4,
                1,
                json!({"text_config": text}),
                &[][..],
                None,
            )
        }
        "gemma4-e4b-text-bf16" | "gemma4-e4b-assistant-mlx-target" => (
            "gemma4",
            ModelKind::Gemma4,
            1,
            json!({"text_config": gemma4_e4b_text()}),
            &[][..],
            None,
        ),
        "gemma4-12b-text-bf16" | "gemma4-12b-assistant-mlx-target" => {
            let mut text = gemma4_large_text(false);
            text["model_type"] = "gemma4_unified_text".into();
            if recipe == "gemma4-12b-assistant-mlx-target" {
                text["hidden_size"] = 64.into();
                text["head_dim"] = 16.into();
                text["global_head_dim"] = 32.into();
            }
            (
                "gemma4_unified",
                ModelKind::Gemma4,
                1,
                json!({"text_config": text, "tie_word_embeddings": true}),
                &[][..],
                None,
            )
        }
        "gemma4-31b-text-bf16"
        | "gemma4-26b-a4b-text-bf16"
        | "gemma4-31b-assistant-mlx-target"
        | "gemma4-26b-a4b-assistant-mlx-target" => {
            let moe = recipe.starts_with("gemma4-26b-a4b-");
            let mut text = gemma4_large_text(moe);
            if recipe.ends_with("-mlx-target") {
                text["hidden_size"] = 64.into();
                text["head_dim"] = 16.into();
                text["global_head_dim"] = 32.into();
            }
            (
                "gemma4",
                ModelKind::Gemma4,
                2,
                json!({"text_config": text}),
                &[][..],
                moe.then_some("single fused gate and up"),
            )
        }
        "nanbeige-bf16" => (
            "nanbeige",
            ModelKind::Nanbeige,
            2,
            json!({"num_loops": 2, "skip_loop_final_norm": false, "head_dim": 16, "rope_theta": 70000000.0}),
            &["model.layers.0.self_attn.q_proj.weight", "lm_head.weight"][..],
            None,
        ),
        "muse-glimmer-text-bf16" => (
            "muse_glimmer",
            ModelKind::MuseGlimmer,
            2,
            json!({
                "image_token_id": 60, "video_token_id": 61, "out_hidden_size": 128,
                "projector_hidden_size": 48, "projector_hidden_act": "gelu",
                "text_config": {
                    "model_type": "muse_glimmer_text", "hidden_size": 64,
                    "num_hidden_layers": 2, "intermediate_size": 128, "num_attention_heads": 4,
                    "num_key_value_heads": 2, "head_dim": 8, "vocab_size": 64,
                    "max_position_embeddings": 128, "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8,
                    "layer_types": ["sliding_attention", "full_attention"],
                    "layer_rope_theta": [500000.0, 0.0], "sliding_window": 4,
                    "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
                    "tie_word_embeddings": false, "qk_scale_factor": 3.87,
                    "output_multiplier": 0.19611614, "final_logit_softcapping": 20.0
                },
                "vision_config": {
                    "model_type": "muse_glimmer_vision", "hidden_act": "gelu", "layer_norm_eps": 1e-5,
                    "hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 4,
                    "num_hidden_layers": 2, "layer_types": ["window_attention", "full_attention"],
                    "patch_size": 2, "patch_temporal": 2, "merge_size": 2,
                    "pos_emb_height": 4, "pos_emb_width": 4, "max_position_embeddings": 16,
                    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}
                }
            }),
            &["model.language_model.layers.0.self_attn.q_proj.weight"][..],
            None,
        ),
        "muse-spark-text-bf16"
        | "muse-spark-media-bf16"
        | "muse-spark-mlx-3bit"
        | "muse-spark-mlx-4bit"
        | "muse-spark-mlx-oq3e"
        | "muse-spark-mlx-oq4e"
        | "muse-spark-text-nvfp4"
        | "muse-spark-unsloth-nvfp4" => (
            "muse_spark",
            ModelKind::MuseSpark,
            2,
            json!({
                "audio_token_id": 59, "image_token_id": 60, "video_token_id": 61,
                "out_hidden_size": 128, "projector_hidden_size": 48, "projector_hidden_act": "gelu",
                "text_config": {
                    "model_type": "muse_spark_text", "hidden_size": 64,
                    "num_hidden_layers": 2, "intermediate_size": 128, "num_attention_heads": 4,
                    "num_key_value_heads": 2, "head_dim": 16, "vocab_size": 64,
                    "max_position_embeddings": 128, "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8,
                    "layer_types": ["sliding_attention", "full_attention"],
                    "layer_rope_theta": [500000.0, 0.0], "sliding_window": 4,
                    "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
                    "tie_word_embeddings": false, "qk_scale_factor": 5.4730065,
                    "output_multiplier": 0.17677669, "final_logit_softcapping": 20.0,
                    "mlp_layer_types": ["sparse", "sparse"], "num_local_experts": 4,
                    "num_experts_per_tok": 2, "num_shared_experts": 0,
                    "moe_hidden_size": 32, "moe_intermediate_size": 32,
                    "residual_gate_temperature": 0.3, "routed_scaling_factor": 1.0
                }
            }),
            &["model.language_model.layers.0.mlp.experts.gate_up_proj"][..],
            Some("packed gate/up bank"),
        ),
        "inkling-small-text-bf16" => (
            "inkling_mm_model",
            ModelKind::Inkling,
            2,
            super::inkling::small_config(64),
            &[
                "model.llm.layers.0.mlp.w13_dn.weight",
                "model.llm.layers.1.mlp.experts.w13_weight",
            ][..],
            Some("released interleaved"),
        ),
        "qwen2-mlx-base" => (
            "qwen2",
            ModelKind::Qwen2,
            1,
            json!({"tie_word_embeddings": true, "rope_theta": 1000000.0}),
            &["model.layers.0.self_attn.k_proj.bias"][..],
            None,
        ),
        "qwen3-bf16" => (
            "qwen3",
            ModelKind::Qwen3,
            1,
            json!({"tie_word_embeddings": true, "head_dim": 16, "rope_theta": 1000000.0}),
            &[
                "model.layers.0.self_attn.q_norm.weight",
                "model.layers.0.self_attn.k_norm.weight",
            ][..],
            None,
        ),
        "mixtral-bf16" => (
            "mixtral", ModelKind::Mixtral, 2,
            json!({"rope_theta": 1000000.0, "num_local_experts": 8, "num_experts_per_tok": 2, "sliding_window": null, "tie_word_embeddings": false}),
            &["model.layers.0.block_sparse_moe.gate.weight", "model.layers.0.block_sparse_moe.experts.0.gate_proj.weight"][..],
            Some("split"),
        ),
        "qwen3-moe-bf16" => (
            "qwen3_moe",
            ModelKind::Qwen3,
            2,
            json!({
                "head_dim": 16, "rope_theta": 1000000.0, "num_experts": 4,
                "num_experts_per_tok": 2, "moe_intermediate_size": 24, "norm_topk_prob": true,
            }),
            &[
                "model.layers.0.mlp.experts.0.gate_proj.weight",
                "model.layers.0.mlp.gate.weight",
            ][..],
            Some("split"),
        ),
        "qwen3-next-bf16" => (
            "qwen3_next",
            ModelKind::Qwen3Next,
            2,
            json!({
                "head_dim": 16, "rope_theta": 10000000.0, "partial_rotary_factor": 0.25,
                "full_attention_interval": 2, "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 16, "linear_value_head_dim": 16,
                "linear_num_key_heads": 2, "linear_num_value_heads": 4,
                "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 24,
                "shared_expert_intermediate_size": 24, "norm_topk_prob": true, "rms_norm_eps": 1e-6
            }),
            &[
                "model.layers.0.linear_attn.in_proj_qkvz.weight",
                "model.layers.0.mlp.experts.0.gate_proj.weight",
            ][..],
            Some("independent"),
        ),
        "k2-horizon-f32" => (
            "k2_horizon",
            ModelKind::K2Horizon,
            2,
            json!({
                "num_key_value_heads": 1, "head_dim": 16, "rope_head_dim": 16,
                "layernorm_num_groups": 1, "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32,
                    "attention_factor": 1.1, "beta_fast": 128.0, "beta_slow": 4.0, "truncate": true,
                    "rope_theta": 1000000.0
                }
            }),
            &["model.layers.0.self_attn.q_proj.weight", "lm_head.weight"][..],
            None,
        ),
        "kimi-linear-bf16" => (
            "kimi_linear",
            ModelKind::KimiLinear,
            2,
            json!({
                "num_key_value_heads": 4, "head_dim": 16,
                "linear_attn_config": {"kda_layers": [1], "full_attn_layers": [2],
                    "num_heads": 4, "head_dim": 16, "short_conv_kernel_size": 4},
                "num_experts": 4, "moe_intermediate_size": 24, "kv_lora_rank": 16,
                "qk_nope_head_dim": 16, "qk_rope_head_dim": 8, "v_head_dim": 16,
                "mla_use_nope": true, "num_experts_per_token": 2, "num_shared_experts": 1,
                "routed_scaling_factor": 2.446, "first_k_dense_replace": 1,
                "num_expert_group": 1, "topk_group": 1
            }),
            &[
                "model.layers.0.self_attn.q_conv1d.weight",
                "model.layers.1.mlp.experts.0.w1.weight",
            ][..],
            Some("split"),
        ),
        "lfm2-bf16" => (
            "lfm2",
            ModelKind::Lfm2,
            1,
            json!({
                "tie_word_embeddings": true, "block_dim": 64, "block_ff_dim": 128,
                "block_auto_adjust_ff_dim": false, "block_multiple_of": 32, "conv_L_cache": 3,
                "conv_dim": 64, "conv_dim_out": 64, "full_attn_idxs": [1], "rope_theta": 1000000.0
            }),
            &[
                "model.layers.0.conv.in_proj.weight",
                "model.layers.1.self_attn.q_proj.weight",
            ][..],
            None,
        ),
        "lfm2-moe-bf16" => (
            "lfm2_moe",
            ModelKind::Lfm2,
            2,
            json!({
                "tie_word_embeddings": true, "conv_L_cache": 3, "conv_bias": false,
                "full_attn_idxs": [1], "rope_theta": 1000000.0, "num_dense_layers": 1,
                "moe_intermediate_size": 24, "num_experts": 4, "num_experts_per_tok": 2,
                "norm_topk_prob": true, "routed_scaling_factor": 1.0, "use_expert_bias": true
            }),
            &[
                "model.layers.1.feed_forward.experts.0.w1.weight",
                "model.layers.1.feed_forward.expert_bias",
            ][..],
            Some("per-expert split"),
        ),
        "lfm3-bf16" => (
            "lfm3",
            ModelKind::Lfm3,
            1,
            json!({
                "tie_word_embeddings": true, "hidden_size": 32, "intermediate_size": 64,
                "num_hidden_layers": 3, "head_dim": 8,
                "norm_eps": 1e-5, "conv_L_cache": 7, "conv_bias": false, "use_sandwich_norm": true,
                "sliding_window": 4, "layer_types": ["conv", "sliding_attention", "full_attention"],
                "rope_parameters": {
                    "full_attention": {"rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 0.5},
                    "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}
                }
            }),
            &[
                "model.layers.0.conv.in_proj.weight",
                "model.layers.1.self_attn.q_proj.weight",
            ][..],
            None,
        ),
        "nemotron-h-bf16" => (
            "nemotron_h",
            ModelKind::NemotronH,
            2,
            json!({
                "num_hidden_layers": 3, "hybrid_override_pattern": "M*-", "head_dim": 16,
                "ssm_state_size": 4, "mamba_num_heads": 4, "mamba_head_dim": 32,
                "n_groups": 1, "conv_kernel": 3, "expand": 2, "chunk_size": 4,
                "tie_word_embeddings": true
            }),
            &[
                "backbone.layers.0.mixer.A_log",
                "backbone.embeddings.weight",
            ][..],
            None,
        ),
        "nemotron-h-moe-bf16" => (
            "nemotron_h",
            ModelKind::NemotronH,
            2,
            json!({
                "num_hidden_layers": 3, "hybrid_override_pattern": "ME*", "head_dim": 16,
                "ssm_state_size": 4, "mamba_num_heads": 4, "mamba_head_dim": 32,
                "n_groups": 1, "conv_kernel": 4, "expand": 2, "chunk_size": 4,
                "n_routed_experts": 4, "num_experts_per_tok": 2, "n_shared_experts": 1,
                "moe_intermediate_size": 24, "moe_shared_expert_intermediate_size": 48,
                "routed_scaling_factor": 2.5
            }),
            &[
                "backbone.layers.1.mixer.experts.0.up_proj.weight",
                "backbone.layers.1.mixer.shared_experts.up_proj.weight",
            ][..],
            Some("split"),
        ),
        "nemotron-labs-diffusion-text-bf16" => (
            "nemotron_labs_diffusion",
            ModelKind::NemotronLabsDiffusion,
            1,
            json!({
                "head_dim": 24, "hidden_act": "silu", "dlm_paradigm": "bidirectional",
                "block_size": 4, "mask_token_id": 63, "attention_bias": false, "mlp_bias": false,
                "rope_parameters": {
                    "rope_type": "yarn", "rope_theta": 1000000.0, "factor": 4.0,
                    "beta_fast": 32.0, "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0,
                    "original_max_position_embeddings": 4, "llama_4_scaling_beta": 0.1
                }
            }),
            &["model.layers.0.self_attn.q_proj.weight", "lm_head.weight"][..],
            None,
        ),
        other => anyhow::bail!("unknown checkpoint recipe {other}"),
    };
    let mut config = json!({
        "model_type": model_type, "hidden_size": 64, "intermediate_size": 128,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "vocab_size": 64, "max_position_embeddings": 128, "rms_norm_eps": 1e-5,
        "tie_word_embeddings": false, "bos_token_id": 1, "eos_token_id": 2
    });
    let Value::Object(ref mut config_fields) = config else {
        unreachable!("fixture configuration is an object")
    };
    config_fields.extend(options.as_object().context("fixture options")?.clone());

    if matches!(recipe, "pixtral-bf16" | "pixtral-large-bf16") {
        config["model_type"] = json!("llava");
        config["vision_feature_select_strategy"] = json!("full");
        config["vision_config"]["patch_size"] = json!(4);
        config["spatial_merge_size"] = json!(1);
        config["multimodal_projector_bias"] = json!(recipe == "pixtral-bf16");
    }
    let native_moe = matches!(
        recipe,
        "mistral-large3-bf16" | "mistral-large3-fp8" | "mistral-small4-native"
    );
    if native_moe {
        let small = recipe == "mistral-small4-native";
        let mut vision = config["vision_config"].take();
        vision.as_object_mut().unwrap().extend(
            json!({
                "mm_projector_id":"patch_merge","image_token_id":10,"image_break_token_id":12,
                "image_end_token_id":13,"spatial_merge_size":2,"rope_theta":10000.0,
                "adapter_bias":false,"add_pre_mm_projector_layer_norm":true
            })
            .as_object()
            .unwrap()
            .clone(),
        );
        config = json!({
            "dim":128,"hidden_dim":256,"n_layers":2,"n_heads":4,"n_kv_heads":4,"vocab_size":64,
            "head_dim":192,"q_lora_rank":128,"kv_lora_rank":128,"qk_nope_head_dim":128,
            "qk_rope_head_dim":64,"v_head_dim":128,"norm_eps":1e-6,"rope_theta":10000.0,
            "max_position_embeddings":2048,"llama_4_scaling":{"beta":0.1,"original_max_position_embeddings":16},
            "moe":{"expert_hidden_dim":256,"num_experts":8,"num_shared_experts":1,
              "num_experts_per_tok":4,"route_every_n":1,"num_expert_groups":1,"num_expert_groups_per_tok":1,
              "first_k_dense_replace":if small{0}else{1},"routed_scale":1.0},
            "yarn":{"factor":128,"original_max_position_embeddings":16,"apply_scale":false,"beta":32,"alpha":1},
            "vision_encoder":vision
        });
        if small {
            config["quantization"] = json!({"qformat_weight":"fp8_e4m3","qscheme_act":"TENSOR"});
        } else if recipe == "mistral-large3-fp8" {
            config["quantization_config"] = json!({"quant_method":"compressed-tensors","format":"float-quantized",
              "config_groups":{"FP8_BLOCK":{"weights":{"block_structure":[128,128]},"input_activations":{"group_size":128,"dynamic":true}}}});
        }
    }
    let fp8_dequantize = match recipe {
        "mistral-small4-fp8"
        | "ministral3-fp8"
        | "devstral-small2-fp8"
        | "devstral2-fp8"
        | "mistral-medium35-fp8" => Some(false),
        "ministral3-fp8-dequantized" => Some(true),
        _ => None,
    };
    if let Some(dequantize) = fp8_dequantize {
        // Exercise two accumulation blocks and a partial final block.
        config["text_config"]["intermediate_size"] = json!(320);
        if recipe == "devstral2-fp8" {
            config = config["text_config"].take();
        }
        config["quantization_config"] =
            json!({"quant_method":"fp8","activation_scheme":"static","weight_block_size":null,"dequantize":dequantize});
    }
    if let Some(profile) = glimmer_mlx {
        return muse_glimmer_mlx(root, config, profile);
    }

    if matches!(recipe, "muse-spark-media-bf16" | "muse-spark-unsloth-nvfp4")
        || recipe.starts_with("muse-spark-mlx-")
    {
        config["vision_config"] = json!({
            "model_type": "muse_spark_vision", "hidden_size": 32, "intermediate_size": 64,
            "num_attention_heads": 4, "num_hidden_layers": 2, "patch_size": 2,
            "patch_temporal": 2, "merge_size": 2, "pos_emb_height": 4, "pos_emb_width": 4,
            "max_position_embeddings": 16, "layer_norm_eps": 1e-5, "hidden_act": "gelu",
            "layer_types": ["window_attention", "full_attention"],
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "axial"}
        });
        config["audio_config"] = json!({
            "model_type": "muse_spark_audio", "hidden_sizes": [8, 12, 16, 24],
            "depths": [1, 1, 1, 1], "patch_sizes": [16, 5, 4, 6], "num_hidden_layers": 4,
            "conv_kernel_size": 3, "mlp_ratio": 2.0, "rms_norm_eps": 1e-6,
            "out_hidden_size": 64, "hidden_act": "gelu", "samples_per_token": 1920
        });
    }

    if let Some(profile) = ["3bit", "4bit", "oq3e", "oq4e"]
        .into_iter()
        .find(|profile| recipe == format!("muse-spark-mlx-{profile}"))
    {
        return muse_spark_mlx(root, config, profile);
    }

    if matches!(recipe, "muse-spark-text-nvfp4" | "muse-spark-unsloth-nvfp4") {
        return muse_spark_nvfp4(root, config, recipe == "muse-spark-unsloth-nvfp4");
    }

    if cfg!(feature = "image") && recipe == "diffusion-gemma-text-bf16" {
        // The encoded prefix includes both frames and their timestamp delimiters.
        config["text_config"]["max_position_embeddings"] = 192.into();
        config["image_token_id"] = 60.into();
        config["boi_token_id"] = 61.into();
        config["eoi_token_id"] = 62.into();
        config["vision_soft_tokens_per_image"] = 70.into();
        config["vision_config"] = json!({
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
            "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 8,
            "patch_size": 2, "pooling_kernel_size": 3, "position_embedding_size": 32,
            "rms_norm_eps": 1e-6, "standardize": true, "use_clipped_linears": false,
            "rope_parameters": {"rope_theta": 100.0, "rope_type": "default"}
        });
    }

    if let Some(profile) = diffusion_mlx {
        return super::diffusion::generate_mlx(root, config, profile);
    }

    let storage = match recipe {
        "k2-horizon-f32" => DenseStorage::F32,
        "muse-spark-text-bf16" | "muse-spark-media-bf16" => {
            DenseStorage::MixedBf16(Encoding::MuseSparkBf16)
        }
        "nemotron-h-moe-bf16" => DenseStorage::MixedBf16(Encoding::NemotronMoeBf16),
        "lfm2-moe-bf16" => DenseStorage::MixedBf16(Encoding::LfmMoeBf16),
        "inkling-small-text-bf16" => DenseStorage::MixedBf16(Encoding::InklingBf16),
        // The recurrent and sandwich-normalized path is compared at source
        // precision to isolate cache state from BF16/F32 arithmetic drift.
        "lfm3-bf16"
        | "qwen3-next-bf16"
        | "kimi-linear-bf16"
        | "gemma4-text-bf16"
        | "gemma4-e4b-text-bf16"
        | "gemma4-31b-text-bf16"
        | "gemma4-26b-a4b-text-bf16"
        | "diffusion-gemma-text-bf16"
        | "muse-glimmer-text-bf16"
        | "nemotron-labs-diffusion-text-bf16" => DenseStorage::Bf16,
        _ => DenseStorage::Bf16WithF32Reference,
    };
    if glimmer_15 {
        config["vision_config"]["use_ij_pos_encoding"] = true.into();
        config["vision_config"]["video_compression_ratio"] = 4.into();
        config["text_config"]["max_position_embeddings"] = 1048576.into();
        if let Some(format) = assistant {
            let text = &mut config["text_config"];
            text["num_hidden_layers"] = 52.into();
            text["layer_types"] = json!((0..52)
                .map(|i| if i % 4 == 3 {
                    "full_attention"
                } else {
                    "sliding_attention"
                })
                .collect::<Vec<_>>());
            text["layer_rope_theta"] = json!((0..52)
                .map(|i| if i % 4 == 3 { 0. } else { 500000. })
                .collect::<Vec<_>>());
            return packed_glimmer(root, config, format);
        }
        if let Some(modelopt) = packed {
            return packed_glimmer(root, config, if modelopt { "nvfp4" } else { "int4" });
        }
    }
    if let Some(bits) = affine {
        config["quantization"] = json!({"group_size": 64, "bits": bits});
        let leanstral = recipe == "leanstral";
        let small_text = family == ModelKind::Mistral3 && !leanstral;
        if leanstral {
            config["text_config"]["hidden_size"] = 64.into();
            config["vision_config"]["hidden_size"] = 64.into();
            config["vision_config"]["head_dim"] = 16.into();
            config["quantization"]["mode"] = "affine".into();
            for layer in 0..2 {
                config["quantization"][format!("language_model.model.layers.{layer}.mlp.gate")] =
                    json!({"group_size":64, "bits":8});
            }
            config["quantization_config"] = config["quantization"].clone();
        }
        if small_text {
            config.as_object_mut().unwrap().remove("vision_config");
            config["text_config"]["head_dim"] = 16.into();
            config["quantization_config"] = config["quantization"].clone();
        }
        let kimi = family == ModelKind::KimiLinear;
        if kimi {
            config["linear_attn_config"]["head_dim"] = 64.into();
            config["kv_lora_rank"] = 64.into();
            config["moe_intermediate_size"] = 64.into();
            config["quantization"]["mode"] = "affine".into();
            config["quantization"]["model.layers.1.mlp.gate"] =
                json!({"group_size": 64, "bits": 8});
            config["quantization_config"] = config["quantization"].clone();
        }
        let next = family == ModelKind::Qwen3Next;
        if next {
            config["moe_intermediate_size"] = 64.into();
            config["shared_expert_intermediate_size"] = 64.into();
            config["quantization"]["mode"] = "affine".into();
            for layer in 0..2 {
                for router in ["gate", "shared_expert_gate"] {
                    config["quantization"][format!("model.layers.{layer}.mlp.{router}")] =
                        json!({"group_size": 64, "bits": 8});
                }
            }
            config["quantization_config"] = config["quantization"].clone();
        }
        let mlxdiffusion = family == ModelKind::NemotronLabsDiffusion;
        if mlxdiffusion {
            config["head_dim"] = 32.into();
            config["quantization"]["mode"] = "affine".into();
            config["quantization_config"] = config["quantization"].clone();
        }
        let resolved = resolve_model_config(&config)?;
        let plan = resolved.architecture.checkpoint();
        let mut tensors = plan.common_tensors.iter().collect::<Vec<_>>();
        for group in plan.layout_groups.iter().filter(|group| group.required) {
            let variant = if next {
                let layout = if group.id.ends_with("linear-attention inputs") {
                    "fused"
                } else {
                    "mlx switch"
                };
                group
                    .variants
                    .iter()
                    .find(|variant| variant.id == layout)
                    .with_context(|| format!("missing Qwen3-Next MLX variant for {}", group.id))?
            } else if kimi {
                group
                    .variants
                    .iter()
                    .find(|variant| variant.id == "mlx separate packed")
                    .context("missing MLX Kimi expert variant")?
            } else {
                let [variant] = group.variants.as_slice() else {
                    anyhow::bail!("expected one storage variant in {}", group.id);
                };
                variant
            };
            tensors.extend(&variant.tensors);
        }
        let storage = oi_kit_inference_checkpoint::AffineQuantization::new(64, bits)?.into();
        let physical_name =
            |tensor: &oi_kit_inference_checkpoint::schema::SafetensorsTensorConstraint| {
                if leanstral {
                    tensor.aliases[0].clone()
                } else if mlxdiffusion || small_text {
                    tensor
                        .aliases
                        .iter()
                        .find(|alias| alias.starts_with("language_model."))
                        .unwrap_or(&tensor.key)
                        .clone()
                } else if kimi {
                    tensor
                        .aliases
                        .iter()
                        .find(|alias| !alias.contains(".block_sparse_moe."))
                        .unwrap_or(&tensor.key)
                        .clone()
                } else {
                    tensor.key.clone()
                }
            };
        let weights = tensors
            .into_iter()
            .filter(|tensor| tensor.requirement == TensorRequirement::Required)
            .enumerate()
            .map(|(index, tensor)| {
                let name = physical_name(tensor);
                let mut shape = tensor.shape.clone();
                let format = tensor
                    .linear_format
                    .and_then(|format| format.weight_quantization())
                    .unwrap_or_else(|| {
                        if (kimi || next)
                            && tensor.linear_companion.as_ref().is_some_and(|c| {
                                c.primary.ends_with(".mlp.gate.weight")
                                    || c.primary.ends_with(".mlp.shared_expert_gate.weight")
                            })
                        {
                            oi_kit_inference_checkpoint::AffineQuantization::new(64, 8)
                                .expect("fixture affine format")
                                .into()
                        } else {
                            storage
                        }
                    });
                let (dtype, bytes) = fixtures::mlx_fixture_bytes(tensor, format, index)
                    .unwrap_or_else(|| {
                        let values = fixtures::dense_values(&tensor.key, &tensor.shape, 64, index);
                        if (kimi && name.ends_with(".conv.conv.weight"))
                            || (next && name.ends_with(".linear_attn.conv1d.weight"))
                        {
                            shape.swap(1, 2);
                        }
                        if kimi && name.ends_with(".A_log") {
                            let heads = values.len();
                            shape = if matches!(bits, 3 | 5) {
                                vec![heads]
                            } else {
                                vec![1, 1, heads, 1]
                            };
                        }
                        if kimi && (name.ends_with(".A_log") || name.ends_with(".dt_bias")) {
                            (
                                safetensors::Dtype::F32,
                                values.into_iter().flat_map(f32::to_le_bytes).collect(),
                            )
                        } else {
                            (
                                safetensors::Dtype::BF16,
                                values
                                    .into_iter()
                                    .flat_map(|x| half::bf16::from_f32(x).to_le_bytes())
                                    .collect(),
                            )
                        }
                    });
                fixtures::SafeTensor {
                    name,
                    shape,
                    dtype,
                    bytes,
                }
            })
            .collect::<Vec<_>>();
        let signatures = if leanstral {
            &[
                "model.vision_tower.patch_conv.weight",
                "model.layers.0.mlp.switch_mlp.gate_proj.weight",
            ][..]
        } else if small_text {
            &["model.layers.0.self_attn.q_proj.weight", "lm_head.weight"][..]
        } else if next {
            &[
                "model.layers.0.linear_attn.in_proj_qkvz.weight",
                "model.layers.0.linear_attn.in_proj_ba.weight",
                "model.layers.0.mlp.switch_mlp.gate_proj.weight",
            ][..]
        } else if kimi {
            &[
                "model.layers.0.self_attn.q_conv.conv.weight",
                "model.layers.1.mlp.switch_mlp.gate_proj.weight",
            ][..]
        } else {
            signatures
        };
        for required in signatures {
            ensure!(
                ((kimi || next) && weights.iter().any(|weight| weight.name == *required))
                    || plan
                        .common_tensors
                        .iter()
                        .any(|tensor| tensor.key == *required
                            && weights
                                .iter()
                                .any(|weight| weight.name == physical_name(tensor))),
                "publisher layout requires {required}"
            );
        }
        let path = root.join(format!("{model_type}-mlx-affine{bits}"));
        fixtures::write_safetensors(&path, &config, shards, true, &weights)?;
        let reference_checkpoint = if small_text || leanstral {
            expanded_storage(root, &config, shards, weights)?
        } else {
            path.clone()
        };
        return Ok(Fixture {
            checkpoint: path,
            reference_checkpoint,
            format: super::ArtifactFormat::SafeTensors,
            encoding: Encoding::MlxAffine(bits),
            family: family.canonical_name(),
            vocabulary: 64,
            shards,
        });
    }

    if recipe == "qwen3-next-bf16" {
        // The official index has a single full-attention MTP layer. The
        // MLX publications above contain only the target blocks.
        config["mtp_num_hidden_layers"] = 1.into();
    }
    let resolved = resolve_model_config(&config)?;
    let plan = resolved.architecture.checkpoint();
    let mut tensors: Vec<_> = plan.common_tensors.iter().collect();
    for group in plan.layout_groups.iter().filter(|group| group.required) {
        let layout = if recipe == "qwen3-next-bf16" && group.id.ends_with("linear-attention inputs")
        {
            Some("fused")
        } else {
            layout
        };
        let variant = match group.variants.as_slice() {
            [variant] => Some(variant),
            variants => variants
                .iter()
                .find(|variant| Some(variant.id.as_str()) == layout),
        };
        let variant = variant.with_context(|| format!("no fixture layout for {}", group.id))?;
        tensors.extend(&variant.tensors);
    }
    tensors.retain(|entry| entry.requirement == TensorRequirement::Required);
    if recipe == "qwen3-next-bf16" {
        // Assign target seeds independently of any prediction parameters.
        tensors.sort_by_key(|entry| entry.key.starts_with("mtp."));
    }
    for signature in signatures.iter().filter(|_| !native_moe) {
        ensure!(
            tensors.iter().any(|entry| entry.key == *signature),
            "publisher layout requires {signature}"
        );
    }
    if matches!(
        recipe,
        "gemma4-26b-a4b-text-bf16" | "gemma4-26b-a4b-assistant-mlx-target"
    ) {
        for slot in ["gate_up_proj", "down_proj"] {
            let source = format!("model.language_model.layers.0.experts.{slot}");
            ensure!(
                tensors.iter().any(|entry| entry.aliases.contains(&source)),
                "publisher layout requires {source}"
            );
        }
    }

    let mistral_name =
        |entry: &oi_kit_inference_checkpoint::schema::SafetensorsTensorConstraint| {
            entry.aliases.iter().position(|k| {
                k.starts_with("language_model.")
                    || k.starts_with("multi_modal_projector.")
                    || k.starts_with("vision_tower.")
            })
        };
    if let Some(dequantize) = fp8_dequantize.or(native_moe.then_some(false)) {
        use safetensors::Dtype;
        let weights = tensors
            .iter()
            .enumerate()
            .map(|(index, entry)| {
                let name = match recipe {
                    _ if native_moe => entry.aliases[0].clone(),
                    "devstral2-fp8" => entry.key.clone(),
                    "mistral-medium35-fp8"
                        if entry.key.starts_with("model.layers.")
                            || entry.key.starts_with("model.embed_tokens.")
                            || entry.key.starts_with("model.norm.") =>
                    {
                        entry.key.replacen("model.", "model.language_model.", 1)
                    }
                    "mistral-medium35-fp8" => entry.key.clone(),
                    _ => entry.aliases[mistral_name(entry).context("missing publisher alias")?].clone(),
                };
                let shape = entry.shape.clone();
                let (dtype, bytes) = if entry.dtype.accepts(&StoredDtype::F8E4M3) {
                    let count = shape.iter().product::<usize>();
                    let codes = (0..count)
                        .map(|i| {
                            ((i * 13 + i / 7 + index) % 23 + 0x38 + ((i + i / 11) % 2) * 128) as u8
                        })
                        .collect();
                    (Dtype::F8_E4M3, codes)
                } else {
                    let values = if name.ends_with(".weight_scale"){
                        vec![0.004;shape.iter().product()]
                    }else if name.ends_with(".qscale_weight") || name.ends_with(".qscale_act"){
                        vec![if name.ends_with(".qscale_act"){0.011}else{0.003}]
                    }else if name.ends_with("_activation_scale") || name.ends_with("_scale_inv") && shape.len()==3 {
                        let base=if name.ends_with("_activation_scale"){0.011}else{0.003};
                        (0..shape[0]).map(|e|base*(1.0+e as f32/16.0)).collect()
                    } else if name.ends_with(".activation_scale") {
                        vec![0.013]
                    } else if name.ends_with(".weight_scale_inv") {
                        vec![0.0065]
                    } else {
                        fixtures::dense_values(&entry.key, &shape, 64, index)
                    };
                    (
                        Dtype::BF16,
                        values
                            .into_iter()
                            .flat_map(|x| half::bf16::from_f32(x).to_le_bytes())
                            .collect(),
                    )
                };
                Ok(fixtures::SafeTensor {
                    name,
                    shape,
                    dtype,
                    bytes,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let path = root.join("encoded");
        fixtures::write_safetensors(&path, &config, 1, false, &weights)?;
        let alternate = expanded_storage(root, &config, 1, weights)?;
        return Ok(Fixture {
            checkpoint: path,
            reference_checkpoint: alternate,
            format: super::ArtifactFormat::SafeTensors,
            encoding: match recipe {
                "mistral-large3-fp8" => Encoding::BlockFp8,
                "mistral-large3-bf16" => Encoding::Bf16,
                _ => Encoding::StaticFp8 { dequantize },
            },
            family: family.canonical_name(),
            vocabulary: 64,
            shards: 1,
        });
    }
    let mut total_values = 0usize;
    let weights = tensors
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            let dtype = if storage.encoding().uses_f32(&entry.key) {
                StoredDtype::F32
            } else {
                StoredDtype::BF16
            };
            ensure!(
                entry.dtype.accepts(&dtype),
                "storage dtype {dtype:?} incompatible with {}",
                entry.key
            );
            let elements = entry
                .shape
                .iter()
                .try_fold(1usize, |n, axis| n.checked_mul(*axis))
                .context("fixture tensor geometry overflow")?;
            total_values = total_values
                .checked_add(elements)
                .context("fixture size overflow")?;
            ensure!(
                total_values <= 4 * 1024 * 1024,
                "fixture exceeds its compact weight budget"
            );
            let mut values = fixtures::dense_values(&entry.key, &entry.shape, 64, index);
            if recipe == "mixtral-bf16" && entry.key.ends_with(".gate.weight") {
                // Give each embedding channel a distinct expert pair. A clear
                // cutoff keeps BF16 rounding from changing the top-two set.
                let [experts, width] = entry.shape[..] else { anyhow::bail!("expected a router matrix") };
                for channel in 0..width {
                    let first = channel % experts;
                    let second = (first + 1 + channel / experts % (experts - 1)) % experts;
                    values[first * width + channel] += 0.5;
                    values[second * width + channel] += 0.375;
                }
            }
            if recipe == "mistral-bf16" && entry.key == "lm_head.weight" {
                for token in 0..64 {
                    values[token * 64 + token] += 0.125;
                }
            }
            Ok(values)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut fixture = fixtures::write_dense_pair(
        root,
        family.canonical_name(),
        &config,
        shards,
        storage,
        tensors
            .into_iter()
            .zip(&weights)
            .map(|(entry, values)| {
                let physical = match recipe {
                    "gemma4-26b-a4b-text-bf16" | "gemma4-26b-a4b-assistant-mlx-target" => {
                        entry.aliases.iter().find(|name| {
                            name.starts_with("model.language_model.layers.")
                                && (name.ends_with(".experts.gate_up_proj")
                                    || name.ends_with(".experts.down_proj"))
                        })
                    }
                    "pixtral-bf16" | "pixtral-large-bf16" | "ministral3-bf16" | "mistral-small32-bf16" => {
                        mistral_name(entry).map(|i| &entry.aliases[i])
                    }
                    "mixtral-bf16" if entry.key.contains(".experts.") => entry.aliases.first(),
                    "nemotron-labs-diffusion-text-bf16" => entry.aliases.first(),
                    "diffusion-gemma-text-bf16" => entry.aliases.iter().find(|name| {
                        name.starts_with("model.decoder.layers.")
                            && name.contains(".experts.")
                            && !name.ends_with(".weight")
                    }),
                    _ => None,
                };
                (
                    physical.unwrap_or(&entry.key).as_str(),
                    entry.shape.as_slice(),
                    values.as_slice(),
                )
            })
            .collect(),
    )?;
    if recipe == "inkling-small-text-bf16" {
        fixture.vocabulary = 63;
    }
    #[cfg(feature = "image")]
    if recipe == "diffusion-gemma-text-bf16" {
        super::multimodal::write_gemma_video_processor(&fixture.checkpoint, &config)?;
    }
    if matches!(recipe, "muse-glimmer-text-bf16" | "muse-spark-media-bf16") {
        write_muse_media_metadata(
            &fixture.checkpoint,
            family == ModelKind::MuseSpark,
            glimmer_15,
        )?;
    }
    Ok(fixture)
}

fn write_muse_media_metadata(path: &Path, audio: bool, glimmer_15: bool) -> Result<()> {
    let visual = json!({"patch_size": 2, "temporal_patch_size": 2, "merge_size": 2});
    let mut processor = json!({"image_processor": visual, "video_processor": visual});
    if glimmer_15 {
        processor["video_processor"]["video_compression_ratio"] = 4.into();
    }
    if audio {
        processor["feature_extractor"] = json!({
            "feature_extractor_type": "MuseSparkFeatureExtractor", "feature_size": 1,
            "sampling_rate": 24000, "samples_per_token": 1920, "padding_side": "right",
            "padding_value": 0.0, "return_attention_mask": true
        });
    }
    std::fs::write(
        path.join("processor_config.json"),
        serde_json::to_vec(&processor)?,
    )?;
    write_muse_tokenizer(path)
}

fn write_muse_tokenizer(path: &Path) -> Result<()> {
    let mut tokens = fixtures::vocabulary();
    for (index, token) in [
        "<|image_start|>",
        "<|image_end|>",
        "<|soft_audio_start|>",
        "<|soft_audio_end|>",
        "<|vid_start|>",
        "<|vid_end|>",
        "<|vid_frame_separator|>",
    ]
    .into_iter()
    .enumerate()
    {
        tokens[52 + index] = token.into();
    }
    fixtures::write_fixture_tokenizer(path, tokens)
}

fn muse_spark_nvfp4(root: &Path, mut config: Value, unsloth: bool) -> Result<Fixture> {
    use oi_kit_inference_architectures::muse::{
        safetensors_plan, with_checkpoint_formats, DecoderConfig,
    };
    use oi_kit_inference_checkpoint::WeightQuantization;
    use safetensors::Dtype;

    if unsloth {
        let text = &mut config["text_config"];
        text["num_hidden_layers"] = 3.into();
        text["layer_types"] = json!(["sliding_attention", "sliding_attention", "full_attention"]);
        text["layer_rope_theta"] = json!([500000.0, 500000.0, 0.0]);
        text["mlp_layer_types"] = json!(["sparse", "sparse", "sparse"]);
    }
    let args = DecoderConfig::from_hf_value(&config)?;
    let first_quantized = usize::from(unsloth);
    let end_quantized = args.num_hidden_layers as usize - usize::from(unsloth);
    let formats = (first_quantized..end_quantized)
        .flat_map(|layer| {
            ["gate_up_proj", "down_proj"].map(|slot| {
                (
                    format!("model.layers.{layer}.mlp.experts.{slot}"),
                    WeightQuantization::NvFp4,
                )
            })
        })
        .collect();
    let args = with_checkpoint_formats(&args, formats).map_err(anyhow::Error::msg)?;
    let plan = safetensors_plan(&args).map_err(anyhow::Error::msg)?;
    let mut tensors = plan.common_tensors.iter().collect::<Vec<_>>();
    for group in &plan.layout_groups {
        let packed = group
            .variants
            .iter()
            .find(|variant| variant.id == "packed gate/up bank")
            .with_context(|| format!("no ModelOpt bank in {}", group.id))?;
        tensors.extend(&packed.tensors);
    }
    let weights = tensors
        .into_iter()
        .filter(|tensor| tensor.requirement == TensorRequirement::Required)
        .enumerate()
        .map(|(index, tensor)| {
            let count = tensor.shape.iter().product();
            let values = || fixtures::iter_dense_values(&tensor.key, &tensor.shape, 64, index);
            let (dtype, bytes) = if tensor.dtype.accepts(&StoredDtype::U8) {
                (
                    Dtype::U8,
                    (0..count)
                        .map(|offset| [0x12, 0x9a, 0x23, 0xa2][(offset + index) % 4])
                        .collect(),
                )
            } else if tensor.dtype.accepts(&StoredDtype::F8E4M3)
                && tensor.key.ends_with("_weight_scale")
            {
                (Dtype::F8_E4M3, vec![0x38; count])
            } else if tensor.key.ends_with("_weight_scale_2")
                || tensor.key.ends_with("_input_scale")
            {
                (
                    Dtype::F32,
                    (0..count).flat_map(|_| 0.125_f32.to_le_bytes()).collect(),
                )
            } else if Encoding::MuseSparkBf16.uses_f32(&tensor.key) {
                (Dtype::F32, values().flat_map(f32::to_le_bytes).collect())
            } else {
                (
                    Dtype::BF16,
                    values()
                        .flat_map(|value| half::bf16::from_f32(value).to_le_bytes())
                        .collect(),
                )
            };
            fixtures::SafeTensor {
                name: tensor.key.clone(),
                shape: tensor.shape.clone(),
                dtype,
                bytes,
            }
        })
        .collect::<Vec<_>>();
    config["quantization_config"] =
        json!({"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16});
    let checkpoint = root.join("muse-spark");
    fixtures::write_safetensors(&checkpoint, &config, 2, true, &weights)?;
    if unsloth {
        write_muse_media_metadata(&checkpoint, true, false)?;
    } else {
        write_muse_tokenizer(&checkpoint)?;
    }
    Ok(Fixture {
        checkpoint: checkpoint.clone(),
        reference_checkpoint: checkpoint,
        format: oi_kit_inference_core::ArtifactFormat::SafeTensors,
        family: "muse_spark",
        encoding: Encoding::MuseSparkNvFp4(first_quantized),
        vocabulary: 64,
        shards: 2,
    })
}

fn muse_glimmer_mlx(root: &Path, mut config: Value, profile: &str) -> Result<Fixture> {
    use oi_kit_inference_architectures::muse::{self, DecoderConfig};
    use oi_kit_inference_checkpoint::{AffineQuantization, WeightQuantization};
    use std::collections::{BTreeMap, HashMap};

    let affine = |bits| AffineQuantization::new(64, bits).map(WeightQuantization::from);
    let (format, label) = match profile {
        "affine4" => (affine(4)?, "MLX-AFFINE4-G64"),
        "affine5" => (affine(5)?, "MLX-AFFINE5-G64"),
        "affine6" => (affine(6)?, "MLX-AFFINE6-G64"),
        "affine8" => (affine(8)?, "MLX-AFFINE8-G64"),
        "optiq4" => (affine(4)?, "MLX-OPTIQ4-G64"),
        "mxfp4" => (WeightQuantization::MxFp4, "MXFP4"),
        "mxfp8" => (WeightQuantization::MxFp8, "MXFP8"),
        "nvfp4" => (WeightQuantization::NvFp4Block, "NVFP4"),
        _ => anyhow::bail!("unknown Glimmer MLX layout {profile}"),
    };
    config["projector_hidden_size"] = 64.into();
    config["text_config"]["head_dim"] = 16.into();
    let optiq = profile == "optiq4";
    let mut formats = HashMap::new();
    if optiq {
        let wide = affine(8)?;
        formats.insert("model.embed_tokens.weight".into(), wide);
        formats.insert("lm_head.weight".into(), wide);
        // First occurrence of each published attention policy and bit-width combination.
        let layers = [
            (true, true, true, &["gate_proj", "up_proj", "down_proj"][..]),
            (true, true, true, &["up_proj"][..]),
            (true, true, true, &[][..]),
            (false, true, true, &[][..]),
            (true, true, true, &["gate_proj"][..]),
            (false, true, true, &["up_proj", "down_proj"][..]),
            (true, true, true, &["down_proj"][..]),
            (true, true, true, &["up_proj", "down_proj"][..]),
            (false, true, false, &[][..]),
            (true, false, false, &["down_proj"][..]),
            (true, false, false, &[][..]),
            (false, false, false, &["down_proj"][..]),
            (false, false, false, &[][..]),
            (
                false,
                true,
                true,
                &["gate_proj", "up_proj", "down_proj"][..],
            ),
        ];
        let mut layer_types = Vec::new();
        let mut rope = Vec::new();
        for (index, (sliding, query, gate, wide_mlp)) in layers.iter().enumerate() {
            layer_types.push(if *sliding {
                "sliding_attention"
            } else {
                "full_attention"
            });
            rope.push(if *sliding { 500_000.0 } else { 0.0 });
            for (field, is_wide) in [
                ("q_proj", *query),
                ("gate_proj", *gate),
                ("k_proj", true),
                ("v_proj", true),
                ("o_proj", true),
            ] {
                formats.insert(
                    format!("model.layers.{index}.self_attn.{field}.weight"),
                    if is_wide { wide } else { format },
                );
            }
            for field in ["gate_proj", "up_proj", "down_proj"] {
                formats.insert(
                    format!("model.layers.{index}.mlp.{field}.weight"),
                    if wide_mlp.contains(&field) {
                        wide
                    } else {
                        format
                    },
                );
            }
        }
        config["text_config"]["num_hidden_layers"] = layers.len().into();
        config["text_config"]["layer_types"] = json!(layer_types);
        config["text_config"]["layer_rope_theta"] = json!(rope);
        config["optiq_vision"] =
            json!({"sidecar": "optiq_vision.safetensors", "dtype": "bfloat16"});
    }
    let dense = DecoderConfig::from_hf_value(&config)?;
    let dense_plan = muse::safetensors_plan(&dense).map_err(anyhow::Error::msg)?;
    let physical = |name: &str| {
        if let Some(tail) = name.strip_prefix("model.language_model.") {
            let canonical = format!("model.{tail}");
            if optiq {
                canonical
            } else {
                format!("language_model.{canonical}")
            }
        } else if name.starts_with("model.vision_") {
            name.strip_prefix("model.")
                .expect("vision namespace")
                .to_owned()
        } else if name.starts_with("lm_head.") && !optiq {
            format!("language_model.{name}")
        } else {
            name.to_owned()
        }
    };
    if !optiq {
        for input in &dense_plan.common_tensors {
            let key = input.key.as_str();
            if input.linear_format.is_some()
                && (key.starts_with("model.language_model.")
                    || key.starts_with("lm_head.")
                    || key.starts_with("model.vision_adapter.")
                    || key.starts_with("model.vision_projection."))
            {
                formats.insert(key.replacen("model.language_model.", "model.", 1), format);
            }
        }
    }
    let projected =
        muse::with_checkpoint_formats(&dense, formats.clone()).map_err(anyhow::Error::msg)?;
    let plan = muse::safetensors_plan(&projected).map_err(anyhow::Error::msg)?;
    let mut quantization = serde_json::to_value(format)?;
    if profile == "nvfp4" {
        quantization["mode"] = "nvfp4".into();
    }
    if optiq {
        for (name, &format) in &formats {
            let module = name
                .strip_suffix(".weight")
                .context("Glimmer format has no matrix name")?;
            quantization[module] = serde_json::to_value(format)?;
        }
    }
    config["quantization"] = quantization.clone();
    config["quantization_config"] = quantization;
    let mut weights = BTreeMap::<String, Vec<fixtures::SafeTensor>>::new();
    for (index, entry) in plan.common_tensors.iter().enumerate() {
        let name = physical(&entry.key);
        let primary = [".scales", ".biases"].iter().find_map(|suffix| {
            name.strip_suffix(suffix)
                .map(|name| format!("{name}.weight"))
        });
        let selected = primary
            .as_deref()
            .and_then(|key| formats.get(key))
            .or_else(|| formats.get(&name))
            .copied()
            .unwrap_or(format);
        let (dtype, bytes) =
            fixtures::mlx_fixture_bytes(entry, selected, index).unwrap_or_else(|| {
                (
                    safetensors::Dtype::BF16,
                    fixtures::dense_values(&name, &entry.shape, 64, index)
                        .into_iter()
                        .flat_map(|x| half::bf16::from_f32(x).to_le_bytes())
                        .collect(),
                )
            });
        let file = if optiq && name.starts_with("vision_") {
            "optiq/optiq_vision.safetensors"
        } else if optiq {
            "model.safetensors"
        } else if index.is_multiple_of(2) {
            "model-00001-of-00002.safetensors"
        } else {
            "model-00002-of-00002.safetensors"
        };
        weights
            .entry(file.into())
            .or_default()
            .push(fixtures::SafeTensor {
                name,
                shape: entry.shape.clone(),
                dtype,
                bytes,
            });
    }
    let checkpoint = root.join(format!("muse-glimmer-mlx-{profile}"));
    let groups = weights
        .iter()
        .map(|(name, weights)| (name.clone(), weights.iter().collect()))
        .collect();
    fixtures::write_safetensors_groups(&checkpoint, &config, true, groups)?;
    write_muse_media_metadata(&checkpoint, false, false)?;
    Ok(Fixture {
        reference_checkpoint: checkpoint.clone(),
        checkpoint,
        format: super::ArtifactFormat::SafeTensors,
        encoding: Encoding::MuseGlimmerMlx(label),
        family: "muse_glimmer",
        vocabulary: 64,
        shards: weights.len(),
    })
}

fn muse_spark_mlx(root: &Path, mut config: Value, profile: &'static str) -> Result<Fixture> {
    use oi_kit_inference_architectures::muse::{
        resolve_safetensors_config, safetensors_plan, DecoderConfig,
    };
    use oi_kit_inference_checkpoint::{
        recipe::RecipeCatalog,
        schema::StoredDtypeConstraint,
        store::{StoreError, TensorMetadata},
        validation::{CatalogTensorMetadata, SafetensorsCatalog},
        WeightQuantization,
    };
    use safetensors::Dtype;
    use std::collections::BTreeSet;

    struct LayoutKeys(BTreeSet<String>);
    impl RecipeCatalog for LayoutKeys {
        fn tensor_metadata(&self, key: &str) -> Result<TensorMetadata, StoreError> {
            if !self.0.contains(key) {
                return Err(StoreError::UnknownTensor {
                    key: key.to_owned(),
                });
            }
            Ok(TensorMetadata {
                name: key.to_owned(),
                logical_shape: vec![1],
                physical_shape: vec![1],
                stored_dtype: StoredDtype::BF16,
                encoded_byte_len: 2,
                backing_shard: None,
            })
        }
    }
    impl SafetensorsCatalog for LayoutKeys {
        fn keys(&self) -> Vec<String> {
            self.0.iter().cloned().collect()
        }
        fn metadata(&self, key: &str) -> Result<CatalogTensorMetadata, String> {
            let tensor = self
                .tensor_metadata(key)
                .map_err(|error| error.to_string())?;
            Ok(CatalogTensorMetadata {
                shape: tensor.logical_shape,
                stored_dtype: tensor.stored_dtype,
            })
        }
    }

    let bits = if matches!(profile, "3bit" | "oq3e") {
        3
    } else {
        4
    };
    let mixed = matches!(profile, "oq3e" | "oq4e");
    let mut keys = LayoutKeys(BTreeSet::from([
        "model.vision_tower.ln_pre.weight".to_owned()
    ]));
    let text = &mut config["text_config"];
    text["num_hidden_layers"] = 3.into();
    text["layer_types"] = json!(["sliding_attention", "full_attention", "sliding_attention"]);
    text["layer_rope_theta"] = json!([500000.0, 0.0, 500000.0]);
    text["mlp_layer_types"] = json!(["sparse", "sparse", "sparse"]);
    text["moe_hidden_size"] = 64.into();
    text["moe_intermediate_size"] = 64.into();
    let mut quantization = json!({"bits": bits, "group_size": 64, "mode": "affine"});
    for layer in 0..3 {
        let root = format!("model.language_model.layers.{layer}");
        let qkvg = format!("{root}.self_attn.qkvg_proj");
        keys.0.insert(format!("{qkvg}.weight"));
        if layer == 1 || mixed && profile == "oq3e" {
            for field in ["gate_proj", "up_proj", "down_proj"] {
                let module = format!("{root}.mlp.experts.{field}");
                keys.0
                    .extend([format!("{module}.weight"), format!("{module}.scales")]);
                if profile == "oq4e" {
                    quantization[&module] = json!({"bits": 4, "group_size": 16, "mode": "nvfp4"});
                } else if profile == "oq3e" && layer == 0 {
                    quantization[&module] = json!({"bits": 5, "group_size": 64, "mode": "affine"});
                }
            }
        }
        if mixed {
            for module in [
                qkvg,
                format!("{root}.self_attn.o_proj"),
                format!("{root}.mlp.pre_expert_proj"),
                format!("{root}.mlp.post_expert_proj"),
            ] {
                let bits = if profile == "oq4e" {
                    8
                } else if layer == 1 {
                    5
                } else {
                    4
                };
                quantization[&module] = json!({"bits": bits, "group_size": 64, "mode": "affine"});
                keys.0
                    .extend([format!("{module}.weight"), format!("{module}.scales")]);
            }
        }
    }
    if mixed {
        let module = "model.language_model.embed_tokens";
        quantization[module] = json!({"bits": 8, "group_size": 64, "mode": "affine"});
        keys.0
            .extend([format!("{module}.weight"), format!("{module}.scales")]);
    }
    config["quantization"] = quantization.clone();
    config["quantization_config"] = quantization.clone();
    let args = DecoderConfig::from_hf_json(&serde_json::to_vec(&config)?)?;
    let args = resolve_safetensors_config(&args, &config, &keys).map_err(anyhow::Error::msg)?;
    let plan = safetensors_plan(&args).map_err(anyhow::Error::msg)?;
    let mut tensors = plan.common_tensors.iter().collect::<Vec<_>>();
    for group in &plan.layout_groups {
        let split = group
            .variants
            .iter()
            .find(|variant| variant.id == "split expert banks")
            .context("missing Muse Spark split expert source")?;
        tensors.extend(&split.tensors);
    }
    let path = root.join(format!("muse-spark-mlx-{profile}"));
    let weights = tensors
        .into_iter()
        .enumerate()
        .map(|(index, tensor)| {
            let shape = tensor.shape.clone();
            let count = shape.iter().product::<usize>();
            let mut name = tensor.key.clone();
            if let Some(alias) = tensor
                .aliases
                .iter()
                .find(|alias| alias.contains(".add_attn_") || alias.contains(".add_ffn_"))
            {
                name = alias.clone();
            }
            let module = name
                .strip_suffix(".weight")
                .or_else(|| name.strip_suffix(".scales"))
                .or_else(|| name.strip_suffix(".biases"))
                .or_else(|| name.strip_suffix(".global_scale"))
                .unwrap_or(&name);
            let format = quantization.get(module).unwrap_or(&quantization);
            let format: WeightQuantization = serde_json::from_value(format.clone())?;
            let (dtype, bytes) = if tensor.dtype == StoredDtypeConstraint::Exact(StoredDtype::U8) {
                (Dtype::U8, vec![0x28; count])
            } else if name.ends_with(".global_scale") {
                (Dtype::F32, 0.25f32.to_le_bytes().repeat(count))
            } else if format == WeightQuantization::NvFp4 && tensor.dtype.accepts(&StoredDtype::U32)
            {
                (Dtype::U32, [0x93, 0x1a, 0x2b, 0x98].repeat(count))
            } else if let Some(affine) = fixtures::mlx_fixture_bytes(tensor, format, index) {
                affine
            } else if name.ends_with("_alpha") || name.ends_with("_beta") {
                // Both coefficients derive from the same zero publisher gate.
                let value = if name.ends_with("_alpha") {
                    0.75f32.sqrt()
                } else {
                    0.5f32
                };
                (
                    Dtype::BF16,
                    half::bf16::from_f32(value).to_le_bytes().repeat(count),
                )
            } else {
                let dtype = if name.ends_with("e_score_correction_bias") {
                    Dtype::F32
                } else {
                    Dtype::BF16
                };
                let values = fixtures::dense_values(&name, &shape, 64, index);
                let bytes = if dtype == Dtype::F32 {
                    values.into_iter().flat_map(f32::to_le_bytes).collect()
                } else {
                    values
                        .into_iter()
                        .flat_map(|x| half::bf16::from_f32(x).to_le_bytes())
                        .collect()
                };
                (dtype, bytes)
            };
            Ok(fixtures::SafeTensor {
                name,
                shape,
                dtype,
                bytes,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    fixtures::write_safetensors(&path, &config, 2, true, &weights)?;
    write_muse_media_metadata(&path, true, false)?;
    Ok(Fixture {
        family: "muse_spark",
        reference_checkpoint: path.clone(),
        checkpoint: path,
        format: super::ArtifactFormat::SafeTensors,
        encoding: Encoding::MuseSparkMlx(profile),
        vocabulary: 64,
        shards: 2,
    })
}

fn packed_glimmer(root: &Path, mut config: Value, format: &str) -> Result<Fixture> {
    use oi_kit_inference_architectures::muse::{safetensors_plan, DecoderConfig};
    let text = &mut config["text_config"];
    text["hidden_size"] = 256.into();
    text["head_dim"] = 64.into();
    text["intermediate_size"] = 512.into();
    let args = DecoderConfig::from_hf_value(&config)?;
    let plan = safetensors_plan(&args).map_err(anyhow::Error::msg)?;
    let weights = glimmer_weights(&mut config, format, &plan, None);
    let checkpoint = root.join("glimmer-packed");
    fixtures::write_safetensors(&checkpoint, &config, 2, true, &weights)?;
    write_muse_media_metadata(&checkpoint, false, true)?;
    Ok(Fixture {
        checkpoint: checkpoint.clone(),
        reference_checkpoint: checkpoint,
        format: oi_kit_inference_core::ArtifactFormat::SafeTensors,
        family: "muse_glimmer",
        encoding: glimmer_encoding(format),
        vocabulary: 64,
        shards: 2,
    })
}

pub(super) fn glimmer_encoding(format: &str) -> Encoding {
    match format {
        "bf16" => Encoding::Bf16,
        "int4" => Encoding::GlimmerPacked(false),
        "nvfp4" => Encoding::GlimmerPacked(true),
        _ => unreachable!(),
    }
}

fn glimmer_weights(
    config: &mut Value,
    format: &str,
    plan: &oi_kit_inference_checkpoint::schema::SafetensorsCheckpointPlan,
    draft_seed: Option<usize>,
) -> Vec<fixtures::SafeTensor> {
    use safetensors::Dtype;
    let draft = draft_seed.is_some();
    let modelopt = format == "nvfp4";
    let mut weights = Vec::new();
    let mut layers = json!({});
    let depth = config["text_config"]["num_hidden_layers"]
        .as_u64()
        .unwrap_or_default();
    let full_depth = depth == 52;
    for (i, t) in plan.common_tensors.iter().enumerate() {
        let base = t.key.strip_suffix(".weight").unwrap_or("");
        let vision = base.starts_with("model.vision_tower.layers.");
        let text = base.starts_with("model.language_model.") || base == "lm_head";
        let draft_matrix = base == "fc" || base.starts_with("layers.") && base.ends_with("_proj");
        if format == "bf16" || t.shape.len() != 2 || !(vision || text || draft_matrix) {
            // Bound the sum of residual branch gains by the unit RMS of the
            // input even for correlated branches. HF stores gains relative to one.
            let post_norm =
                full_depth && text && base.contains(".post_") && base.ends_with("layernorm");
            // The narrow adapter has three consecutive matrices before the
            // media RMS norm. Initialize by fan-in so its signal exceeds eps.
            let adapter = full_depth
                && (base.starts_with("model.vision_adapter.") || base == "model.vision_projection");
            let initialize = |value: f32| {
                if post_norm {
                    value / (2. * depth as f32) - 1.
                } else if adapter {
                    // iter_dense_values spans [-1/64, 1/64] at width 256.
                    value * 64. * (3. / t.shape[1] as f32).sqrt()
                } else {
                    value
                }
            };
            weights.push(fixtures::SafeTensor {
                name: t.key.clone(),
                shape: t.shape.clone(),
                dtype: Dtype::BF16,
                bytes: fixtures::iter_dense_values(&t.key, &t.shape, 256, i)
                    .flat_map(|x| half::bf16::from_f32(initialize(x)).to_le_bytes())
                    .collect(),
            });
            continue;
        }
        let (r, k) = (t.shape[0], t.shape[1]);
        let mut add = |suffix: &str, shape: Vec<usize>, dtype: Dtype, pattern: &[u8]| {
            let size = shape.iter().product::<usize>() * dtype.bitsize() / 8;
            weights.push(fixtures::SafeTensor {
                name: format!("{base}.{suffix}"),
                shape,
                dtype,
                bytes: pattern.iter().copied().cycle().take(size).collect(),
            });
        };
        let codes = if full_depth || draft {
            let seed = i + draft_seed.unwrap_or_default();
            (0..r * k)
                .map(|j| fixtures::fixture_pattern(j, seed) as u8)
                .collect::<Vec<_>>()
        } else {
            (0..251)
                .map(|j| ((i + j * 113 + j * j * 37) % 256) as u8)
                .collect()
        };
        let fp16 = |x| half::f16::from_f32(x).to_le_bytes();
        if modelopt {
            if vision && !base.ends_with("fc1") {
                layers[base] = json!({"quant_algo":"MXFP8","group_size":32});
                add(
                    "weight",
                    vec![r, k],
                    Dtype::F8_E4M3,
                    &[0x38, 0xc0, 0x24, 0x32, 0xaf, 0xb0, 0x34],
                );
                add("weight_scale_inv", vec![r, k / 32], Dtype::U8, &[122, 121]);
            } else {
                let activation = text && base.contains(".mlp.");
                layers[base] =
                    json!({"quant_algo":if activation{"NVFP4"}else{"W4A16_NVFP4"},"group_size":16});
                add("weight", vec![r, k / 2], Dtype::U8, &codes);
                add(
                    "weight_scale",
                    vec![r, k / 16],
                    Dtype::F8_E4M3,
                    &[0x30, 0x38, 0x40],
                );
                add(
                    "weight_scale_2",
                    if activation || draft { vec![] } else { vec![1] },
                    Dtype::F32,
                    &0.0078125f32.to_le_bytes(),
                );
                if activation {
                    add("input_scale", vec![], Dtype::F32, &0.002f32.to_le_bytes());
                }
            }
        } else if vision && (base.ends_with("v_proj") || base.ends_with("fc2")) {
            add("weight", vec![r, k], Dtype::I8, &codes);
            add("weight_scale", vec![r, k / 32], Dtype::F16, &fp16(0.0004));
        } else {
            let group = if vision { 32 } else { 256 };
            add("weight_packed", vec![r, k / 2], Dtype::U8, &codes);
            add("weight_scale", vec![r, k / group], Dtype::F16, &fp16(0.005));
            if vision {
                add("weight_min", vec![r, k / group], Dtype::F16, &fp16(-0.035));
            } else {
                add("weight_offset", vec![r, k / group], Dtype::F16, &fp16(-7.5));
            }
        }
    }
    if format != "bf16" {
        config["quantization_config"] = if modelopt && draft {
            json!({"quant_method":"modelopt","quant_algo":"W4A16_NVFP4","group_size":16})
        } else if modelopt {
            json!({"quant_method":"modelopt","quant_algo":"MIXED_PRECISION","quantized_layers":layers})
        } else {
            json!({"quant_method":"fractional_q4","bits":4,"group_size":256,"format":"packed"})
        };
    }
    weights
}

pub(super) fn glimmer_draft(root: &Path, recipe: &str, format: &str) -> Result<()> {
    use oi_kit_inference_architectures::muse::assistant::{
        integration::{MuseAssistantConfig, MuseAssistantParameterDefinition},
        spark::{SparkAssistantConfig, SparkAssistantLoadConfig},
    };
    let target = root.join("glimmer-packed");
    let draft = root.join("glimmer-assistant");
    let acceptance = (format == "int4").then(|| root.join("glimmer-assistant-accept"));
    let write = || -> Result<()> {
        generate(root, recipe)?;
        // Publish the template with the checkpoint before any rank opens it.
        #[cfg(feature = "image")]
        super::multimodal::write_chat_template(&target)?;
        let mut config = json!({
            "architectures":["DFlash2DraftModel"], "model_type":"qwen3",
            "hidden_size":256,"intermediate_size":512,"num_hidden_layers":5,
            "num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,
            "vocab_size":64,"max_position_embeddings":1048576,"sliding_window":4,
            "hidden_act":"silu","rms_norm_eps":1e-5,"num_target_layers":52,
            "attention_bias":false,"tie_word_embeddings":false,"is_causal":false,
            "use_sliding_window":true,"max_window_layers":5,"layer_types":vec!["sliding_attention";5],
            "rope_parameters":{"rope_type":"default","rope_theta":500000.0},
            "dflash_config":{"block_size":16,"mask_token_id":4,"target_layer_ids":[1,13,25,37,49],
                "conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16}
        });
        let args = MuseAssistantConfig::Spark(SparkAssistantLoadConfig::new(
            SparkAssistantConfig::from_hf_value(&config)?,
        ));
        let plan = MuseAssistantParameterDefinition::new(&args)
            .and_then(|d| d.safetensors_plan())
            .map_err(anyhow::Error::msg)?;
        // Vary only the packed draft matrices. Seed 8 commits a proposal
        // against the same target and prefix as the rejection fixture.
        for (path, seed) in std::iter::once((&draft, 0)).chain(acceptance.as_ref().map(|p| (p, 8))) {
            let weights = glimmer_weights(&mut config, format, &plan, Some(seed));
            fixtures::write_safetensors(path, &config, 1, false, &weights)?;
            // The released draft borrows its tokenizer from the target.
            std::fs::remove_file(path.join("tokenizer.json"))?;
        }
        Ok(())
    };
    #[cfg(all(feature = "mlx", feature = "distributed"))]
    crate::ring::prepare_shared(root, write)?;
    #[cfg(not(all(feature = "mlx", feature = "distributed")))]
    write()?;
    if crate::selected_ring_rank().is_none() {
        #[cfg(feature = "image")]
        super::multimodal::compare_media_parts(
            &target,
            "muse_glimmer",
            true,
            false,
            Default::default(),
        )?;
        #[cfg(not(feature = "image"))]
        anyhow::bail!("Glimmer draft acceptance requires image");
    }
    super::speculative::compare_selector_request(&target, &draft, None, "draft")?;
    if let Some(path) = acceptance {
        super::speculative::compare_selector_request(&target, &path, None, "draft-accept")?;
    }
    Ok(())
}

/// Keep the encoded projections and round-tripped values while varying the
/// floating storage of calibration, normalization and image parameters.
fn expanded_storage(
    root: &Path,
    config: &Value,
    shards: usize,
    mut weights: Vec<fixtures::SafeTensor>,
) -> Result<std::path::PathBuf> {
    use safetensors::Dtype;
    for tensor in &mut weights {
        // The packed expert operator consumes exact pairs of BF16 calibration values.
        if tensor.dtype == Dtype::BF16 && !(tensor.name.contains(".experts.") && (tensor.name.contains(".qscale_")||tensor.name.ends_with("_scale_inv")||tensor.name.ends_with("_activation_scale"))) {
            tensor.bytes = tensor.bytes.chunks_exact(2)
                .flat_map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32().to_le_bytes())
                .collect();
            tensor.dtype = Dtype::F32;
        }
    }
    let alternate = root.join("expanded");
    fixtures::write_safetensors(&alternate, config, shards, shards > 1, &weights)?;
    Ok(alternate)
}
