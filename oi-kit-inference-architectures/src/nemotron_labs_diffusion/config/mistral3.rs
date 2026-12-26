//! Published causal text policies over the shared Pixtral and dense decoder components.
use super::{
    CausalDecoder, ConfigError, FamilyConfig, FamilyPolicy, PositionQueryScaling, TensorFp8,
};
use serde_json::{json, Value};
use std::num::NonZeroU32;

impl FamilyConfig {
    // LLaVA also wraps unrelated decoders and image encoders.
    pub(crate) fn is_pixtral(root: &Value) -> bool {
        root["model_type"] == "llava"
            && root["text_config"]["model_type"] == "mistral"
            && root["vision_config"]["model_type"] == "pixtral"
    }

    fn native_pixtral(params: &Value) -> bool {
        let v = &params["vision_encoder"];
        v["patch_size"] == 16
            && v["image_size"] == 1024
            && v["image_token_id"] == 10
            && v["mm_projector_id"].is_null()
            && matches!(
                (params["dim"].as_i64(), v["hidden_size"].as_i64()),
                (Some(5120), Some(1024)) | (Some(12288), Some(1408))
            )
    }

    /// Native causal layouts have no Transformers model type. The standalone
    /// text signature must not claim arbitrary params.json or MLA/MoE checkpoints.
    pub(crate) fn is_consolidated(params: &Value) -> bool {
        params.get("model_type").is_none()
            && (Self::native_pixtral(params)
                || params["vision_encoder"]["mm_projector_id"] == "patch_merge"
                || (params["vision_encoder"].is_null()
                    && params["dim"] == 12288
                    && params["n_layers"] == 88
                    && params["hidden_dim"] == 28672
                    && params["n_heads"] == 96
                    && params["n_kv_heads"] == 8
                    && params["head_dim"] == 128
                    && params["yarn"]["factor"] == 64
                    && params["moe"].is_null()
                    && params["kv_lora_rank"].is_null()))
    }

    pub(super) fn from_consolidated(params: &Value) -> Result<Self, ConfigError> {
        let invalid = || ConfigError::Invalid("incompatible consolidated Mistral 3 policy".into());
        let v = &params["vision_encoder"];
        // Medium's native encoder leaves the delimiters to its Tekken
        // processor. The tokenizer still reserves IMG_BREAK and IMG_END.
        let markers = (
            v["image_break_token_id"].as_i64(),
            v["image_end_token_id"].as_i64(),
        );
        let processor_markers = markers == (Some(-1), Some(-1))
            && v["hidden_size"] == 1664
            && v["num_hidden_layers"] == 48;
        let direct = Self::native_pixtral(params);
        let large = params["dim"] == 12288;
        if direct
            && (markers
                != if large {
                    (Some(14), Some(15))
                } else {
                    (Some(12), Some(13))
                }
                || v.get("adapter_bias").is_some_and(|bias| *bias != !large)
                || v.get("spatial_merge_size").is_some_and(|size| size != 1)
                || v["add_pre_mm_projector_layer_norm"] == true)
        {
            return Err(invalid());
        }
        if !params["sliding_window"].is_null()
            || !params["moe"].is_null()
            || !params["kv_lora_rank"].is_null()
            || (!direct
                && !v.is_null()
                && ((!processor_markers && markers != (Some(12), Some(13)))
                    || v["add_pre_mm_projector_layer_norm"] != true
                    || v["image_size"] != v["max_image_size"]))
        {
            return Err(invalid());
        }
        let mut text = json!({"model_type":"mistral","hidden_size":params["dim"],"num_hidden_layers":params["n_layers"],
            "intermediate_size":params["hidden_dim"],"num_attention_heads":params["n_heads"],
            "num_key_value_heads":params["n_kv_heads"],"head_dim":params["head_dim"],"rms_norm_eps":params["norm_eps"],
            "rope_theta":params["rope_theta"],"max_position_embeddings":params["max_position_embeddings"],
            "rope_traditional":true,"hidden_act":"silu","vocab_size":params["vocab_size"],
            "tie_word_embeddings":params.get("tied_embeddings").cloned().unwrap_or(json!(false))});
        let gain = &params["llama_4_scaling"];
        let yarn = &params["yarn"];
        if !yarn.is_null() || !gain.is_null() {
            let apply_scale = yarn["apply_scale"].as_bool().ok_or_else(invalid)?;
            let beta = if gain.is_null() && apply_scale {
                json!(0.0)
            } else {
                if yarn["original_max_position_embeddings"]
                    != gain["original_max_position_embeddings"]
                {
                    return Err(invalid());
                }
                gain["beta"].clone()
            };
            text["model_type"] = json!("ministral3");
            text["rope_parameters"] = json!({"rope_type":"yarn","factor":yarn["factor"],
                "original_max_position_embeddings":yarn["original_max_position_embeddings"],
                "beta_fast":yarn["beta"],"beta_slow":yarn["alpha"],"mscale":1.0,"mscale_all_dim":if apply_scale {0.0} else {1.0},
                "llama_4_scaling_beta":beta});
        }
        let mut root = if v.is_null() {
            text
        } else {
            let mut vision = v.clone();
            vision["model_type"] = json!("pixtral");
            vision["head_dim"] = json!(v["hidden_size"]
                .as_u64()
                .and_then(|width| width.checked_div(v["num_attention_heads"].as_u64()?))
                .ok_or_else(invalid)?);
            vision["hidden_act"] = json!("silu");
            json!({"model_type":"mistral3","text_config":text,"vision_config":vision,
                "image_token_index":v["image_token_id"],"spatial_merge_size":v["spatial_merge_size"],
                "multimodal_projector_bias":v["adapter_bias"],"projector_hidden_act":"gelu","vision_feature_layer":-1})
        };
        if direct {
            root["model_type"] = json!("llava");
            root["spatial_merge_size"] = json!(1);
            root["multimodal_projector_bias"] = json!(!large);
        }
        if let Some(q) = params.get("quantization").filter(|q| !q.is_null()) {
            if q["qformat_weight"] != "fp8_e4m3" || q["qscheme_act"] != "TENSOR" {
                return Err(invalid());
            }
            // The FP8 source recipe places adjacent Q/K rows in split-half order.
            let decoder = if v.is_null() {
                &mut root
            } else {
                &mut root["text_config"]
            };
            decoder["rope_traditional"] = json!(false);
            root["quantization_config"] =
                json!({"quant_method":"fp8","activation_scheme":"static"});
        }
        let mut config = Self::from_mistral3(&root)?;
        config.policy.consolidated = true;
        Ok(config)
    }

    pub(super) fn from_mistral3(root: &Value) -> Result<Self, ConfigError> {
        let invalid =
            |s: &str| ConfigError::Invalid(format!("invalid Mistral 3 configuration: {s}"));
        let direct = Self::is_pixtral(root);
        let standalone = root["model_type"] == "ministral3";
        if standalone && (!root["vision_config"].is_null() || !root["text_config"].is_null()) {
            return Err(invalid("unexpected nested model in standalone decoder"));
        }
        let mut text = if standalone {
            root.clone()
        } else {
            root["text_config"].clone()
        };
        // Projection arithmetic is selected separately from dense decoder parsing.
        if let Some(fields) = text.as_object_mut().filter(|_| standalone) {
            fields.remove("quantization_config");
            fields.remove("quantization");
        }
        let mut vision = root["vision_config"].clone();
        let direct_projector_bias = if direct {
            // Transformers omits default Mistral and Pixtral values. The Large
            // conversion also serializes a disabled sliding window as "null".
            if text["sliding_window"] == "null" {
                text["sliding_window"] = Value::Null;
            }
            if text["rms_norm_eps"].is_null() {
                text["rms_norm_eps"] = text["norm_eps"].clone();
            }
            for (key, value) in [
                ("num_attention_heads", json!(32)),
                ("head_dim", json!(128)),
                ("hidden_act", json!("silu")),
            ] {
                if text[key].is_null() {
                    text[key] = value;
                }
            }
            for (key, value) in [
                ("hidden_size", 1024),
                ("intermediate_size", 4096),
                ("num_hidden_layers", 24),
                ("num_attention_heads", 16),
                ("num_channels", 3),
            ] {
                if vision[key].is_null() {
                    vision[key] = json!(value);
                }
            }
            if vision["patch_size"].as_u64().is_none_or(|patch| {
                patch == 0
                    || vision["image_size"]
                        .as_u64()
                        .is_none_or(|size| !size.is_multiple_of(patch))
            }) || root
                .get("vision_feature_select_strategy")
                .is_some_and(|s| s != "full")
                || root.get("spatial_merge_size").is_some_and(|m| m != 1)
                || vision.get("image_token_id").is_some_and(|id| id != 10)
            {
                return Err(invalid("original Pixtral patch or vocabulary policy"));
            }
            Some(match root.get("multimodal_projector_bias") {
                None => true,
                Some(v) => v
                    .as_bool()
                    .ok_or_else(|| invalid("invalid projector bias"))?,
            })
        } else {
            None
        };
        let kind = match text["model_type"].as_str() {
            Some("mistral") => CausalDecoder::Mistral,
            Some("ministral3") => CausalDecoder::Ministral,
            _ => return Err(invalid("unknown causal decoder")),
        };
        if (!standalone
            && (root["image_token_index"] != 10
                || (!direct && root["spatial_merge_size"] != 2)
                || root["vision_feature_layer"] != -1
                || (!direct && root["multimodal_projector_bias"] != false)
                || root["projector_hidden_act"] != "gelu"))
            || text["hidden_act"] != "silu"
            || !text["sliding_window"].is_null()
            || ["attention_bias", "mlp_bias"]
                .iter()
                .any(|key| text.get(key).is_some_and(|v| v != false))
            || text["head_dim"].as_u64().unwrap_or_default() == 0
            || text["vocab_size"].as_u64().unwrap_or_default() <= 13
            || root.get("dlm_paradigm").is_some()
            || root.get("mask_token_id").is_some()
        {
            return Err(invalid("incompatible image, projection or decoder policy"));
        }
        let language_only = standalone
            || (vision.is_null()
                && kind == CausalDecoder::Mistral
                && root["quantization"].is_object());
        let vision = if language_only {
            None
        } else {
            if !vision.is_object() {
                return Err(invalid("missing Pixtral geometry"));
            }
            if vision["rope_parameters"].is_null() {
                vision["rope_parameters"] =
                    json!({"rope_type":"default","rope_theta":vision["rope_theta"]});
            } else if vision
                .get("rope_theta")
                .is_some_and(|v| v != &vision["rope_parameters"]["rope_theta"])
            {
                return Err(invalid("conflicting image rotary bases"));
            }
            Some(serde_json::from_value(vision)?)
        };
        text["model_type"] = json!("mistral");
        if text["tie_word_embeddings"].is_null() {
            text["tie_word_embeddings"] = root
                .get("tie_word_embeddings")
                .cloned()
                .unwrap_or(json!(false));
        }
        let rope = text
            .get("rope_parameters")
            .or_else(|| text.get("rope_scaling"))
            .cloned()
            .unwrap_or_default();
        if text
            .get("rope_scaling")
            .is_some_and(|value| !value.is_null() && value != &rope)
        {
            return Err(invalid("conflicting text rotary parameters"));
        }
        if let Some(theta) = rope.get("rope_theta") {
            if text.get("rope_theta").is_some_and(|t| t != theta) {
                return Err(invalid("conflicting text rotary bases"));
            }
            text["rope_theta"] = theta.clone();
        }
        if !text["rope_theta"]
            .as_f64()
            .is_some_and(|v| v > 0.0 && (v as f32).is_finite())
        {
            return Err(invalid("missing rotary base"));
        }
        let query_scaling = match kind {
            CausalDecoder::Ministral => {
                if rope["rope_type"] != "yarn" {
                    return Err(invalid("Ministral requires YaRN"));
                }
                let gain = PositionQueryScaling {
                    beta: rope["llama_4_scaling_beta"]
                        .as_f64()
                        .ok_or_else(|| invalid("missing query gain"))?
                        as f32,
                    original_max_positions: rope["original_max_position_embeddings"]
                        .as_i64()
                        .and_then(|v| v.try_into().ok())
                        .ok_or_else(|| invalid("invalid original context"))?,
                };
                text["rope_scaling"] = rope;
                Some(gain)
            }
            CausalDecoder::Mistral => {
                if !rope.is_null() && rope["rope_type"] != "default" {
                    return Err(invalid("unexpected Small rotary scaling"));
                }
                None
            }
        };
        if let (Some(a), Some(b)) = (root.get("quantization"), root.get("quantization_config")) {
            if a != b {
                return Err(invalid("conflicting storage policies"));
            }
        }
        let tensor_fp8 = if root["quantization_config"]["quant_method"] == "fp8" {
            let q = &root["quantization_config"];
            if q["activation_scheme"] != "static" || !q["weight_block_size"].is_null() {
                return Err(invalid("expected static tensor FP8"));
            }
            match q.get("dequantize") {
                None | Some(Value::Bool(false)) => TensorFp8::StaticActivations,
                Some(Value::Bool(true)) => TensorFp8::WeightsOnly,
                _ => return Err(invalid("dequantize must be boolean")),
            }
        } else {
            for field in ["quantization", "quantization_config"] {
                if let Some(value) = root.get(field) {
                    text[field] = value.clone();
                }
            }
            TensorFp8::None
        };
        let text = crate::llama::model_args_from_config_value(&text)?;
        let mlx_affine = match text.weight_quantization() {
            Some(oi_kit_inference_checkpoint::WeightQuantization::Affine(format)) => Some(format),
            None if !language_only || standalone => None,
            _ => return Err(invalid("unrecognized packed layout")),
        };
        Self::new(FamilyPolicy {
            causal: Some(kind),
            consolidated: false,
            identity: "mistral3".into(),
            dense_mlx_outputs: mlx_affine.is_some()
                && vision.is_some()
                && kind == CausalDecoder::Ministral
                && !text.tie_word_embeddings
                && matches!(
                    (text.hidden_size, text.intermediate_size),
                    (5120, 32768) | (12288, 28672)
                ),
            vision,
            mlx_affine,
            spatial_merge_size: if direct { 1 } else { 2 },
            direct_projector_bias,
            text,
            query_scaling,
            tensor_fp8,
            draft_adapter: None,
            text_projection: language_only,
            block_size: NonZeroU32::MIN,
            mask_token_id: 0,
        })
    }
}
