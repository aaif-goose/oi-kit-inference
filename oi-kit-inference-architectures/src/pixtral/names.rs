// Publisher-native and Transformers spellings of the same logical parameters.
// The inverse map supplies exact aliases to the schema before reading tensors.
pub(crate) fn consolidated_name(key: &str, to_logical: bool) -> Option<String> {
    let roots = [
        ("tok_embeddings.", "model.embed_tokens."),
        ("norm.", "model.norm."),
        ("output.", "lm_head."),
        ("layers.", "model.layers."),
        ("vision_encoder.", "model.vision_tower."),
        (
            "vision_language_adapter.w_in.",
            "model.multi_modal_projector.linear_1.",
        ),
        (
            "vision_language_adapter.w_out.",
            "model.multi_modal_projector.linear_2.",
        ),
        (
            "pre_mm_projector_norm.",
            "model.multi_modal_projector.norm.",
        ),
        ("patch_merger.", "model.multi_modal_projector.patch_merger."),
    ];
    let (native, logical, suffix) = roots.iter().find_map(|&(native, logical)| {
        key.strip_prefix(if to_logical { native } else { logical })
            .map(|s| (native, logical, s))
    })?;
    let text = native == "layers.";
    let suffix = suffix
        .split('.')
        .map(|component| {
            let names = [
                ("wq_a", "q_a_proj"),
                ("wq_b", "q_b_proj"),
                ("wkv_a_with_mqa", "kv_a_proj_with_mqa"),
                ("wkv_b", "kv_b_proj"),
                ("q_a_norm", "q_a_layernorm"),
                ("kv_a_norm", "kv_a_layernorm"),
                ("wq", "q_proj"),
                ("wk", "k_proj"),
                ("wv", "v_proj"),
                ("wo", "o_proj"),
                ("w1", "gate_proj"),
                ("w2", "down_proj"),
                ("w3", "up_proj"),
                ("qscale_act", "activation_scale"),
                ("qscale_weight", "weight_scale_inv"),
                ("attention", if text { "self_attn" } else { "attention" }),
                ("feed_forward", if text { "mlp" } else { "feed_forward" }),
                (
                    "attention_norm",
                    if text {
                        "input_layernorm"
                    } else {
                        "attention_norm"
                    },
                ),
                (
                    "ffn_norm",
                    if text {
                        "post_attention_layernorm"
                    } else {
                        "ffn_norm"
                    },
                ),
            ];
            names
                .into_iter()
                .find_map(|(a, b)| {
                    if to_logical {
                        (component == a).then_some(b)
                    } else {
                        (component == b).then_some(a)
                    }
                })
                .unwrap_or(component)
        })
        .collect::<Vec<_>>()
        .join(".");
    Some(format!(
        "{}{suffix}",
        if to_logical { logical } else { native }
    ))
}
