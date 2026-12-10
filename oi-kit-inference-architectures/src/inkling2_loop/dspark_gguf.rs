//! Published DFlash-format Inkling 2 DSpark companions.

use std::{collections::BTreeMap, path::Path};

use oi_kit_inference_checkpoint::{
    schema::{
        CatalogPolicy, GgufCheckpointPlan, GgufTensorConstraint, GgufTypeConstraint,
        SafetensorsTensorConstraint, StoredDtypeConstraint,
    },
    StoredDtype,
};
use oi_kit_inference_gguf::{
    Checkpoint, GgmlType, MetadataArray, MetadataValue, QuantizedTensorRepresentation,
};

use super::{draft_plan_for, Draft, DsparkAssistantGeometry, DsparkTargetProfile};

fn is_dspark(checkpoint: &Checkpoint) -> bool {
    checkpoint
        .metadata()
        .get("general.architecture")
        .and_then(MetadataValue::as_str)
        == Some("dflash")
        && checkpoint.tensors().any(|entry| {
            matches!(
                entry.descriptor().name.as_str(),
                "dspark_fuse.weight" | "markov_ctx_mix.weight"
            )
        })
}

pub(crate) fn open(path: &Path) -> Result<Option<Checkpoint>, String> {
    if path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_none_or(|ext| {
            !ext.eq_ignore_ascii_case("gguf") && !ext.eq_ignore_ascii_case("gguf_file")
        })
    {
        return Ok(None);
    }
    let checkpoint = Checkpoint::open(path).map_err(|error| error.to_string())?;
    Ok(is_dspark(&checkpoint).then_some(checkpoint))
}

pub(crate) fn plan(
    checkpoint: &Checkpoint,
    target: &DsparkTargetProfile,
) -> Result<
    (
        DsparkAssistantGeometry,
        GgufCheckpointPlan,
        BTreeMap<String, String>,
    ),
    String,
> {
    let metadata = checkpoint.metadata();
    let value = |suffix: &str| {
        let key = format!("dflash.{suffix}");
        metadata
            .get(&key)
            .ok_or_else(|| format!("Inkling 2 DSpark metadata omits {key}"))
    };
    let integer = |key| {
        value(key)?
            .as_i64()
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| format!("invalid Inkling 2 DSpark integer {key}"))
    };
    let float = |key| {
        value(key)?
            .as_f32()
            .ok_or_else(|| format!("invalid Inkling 2 DSpark float {key}"))
    };
    let depth = integer("block_count")?;
    let head_dim = integer("attention.key_length")?;
    let mainline = metadata
        .get("dflash.has_markov_context")
        .and_then(MetadataValue::as_bool)
        == Some(true);
    let MetadataValue::Array(MetadataArray::Bool(pattern)) =
        value("attention.sliding_window_pattern")?
    else {
        return Err("invalid Inkling 2 DSpark attention pattern".into());
    };
    if depth != 3
        || pattern.len() != depth
        || integer("attention.value_length")? != head_dim
        || integer("rope.dimension_count")? != head_dim
        || !mainline && integer("vocab_size")? != target.text.vocab_size
        || !mainline && integer("vocab_size_unpadded")? != target.text.unpadded_vocab_size
        || float("final_logit_softcapping")?.to_bits()
            != target.text.final_logit_softcapping.to_bits()
        || value("sample_from_anchor")?.as_bool() != Some(false)
        || value("has_confidence_head")?.as_bool() != Some(false)
        || !mainline && value("attention.causal")?.as_bool() != Some(false)
    {
        return Err("unsupported Inkling 2 DSpark target or attention contract".into());
    }
    let rank = if mainline {
        checkpoint
            .tensors()
            .find(|tensor| tensor.descriptor().name == "markov_w1.weight")
            .and_then(|tensor| tensor.descriptor().dimensions.first())
            .and_then(|rank| usize::try_from(*rank).ok())
            .ok_or("missing Inkling 2 DSpark Markov rank")?
    } else {
        integer("dspark.markov_rank")?
    };
    let window = integer("attention.sliding_window")?
        .checked_sub(usize::from(mainline))
        .ok_or("invalid Inkling 2 DSpark sliding window")?;
    let draft = Draft {
        hidden_size: integer("embedding_length")?,
        num_hidden_layers: depth,
        num_attention_heads: integer("attention.head_count")?,
        num_key_value_heads: integer("attention.head_count_kv")?,
        head_dim,
        intermediate_size: integer("feed_forward_length")?,
        q_bias: false,
        o_bias: false,
        block_size: integer("block_size")?,
        rms_norm_eps: float("attention.layer_norm_rms_epsilon")?,
        rope_theta: float("rope.freq_base")?,
        max_position_embeddings: integer("context_length")?,
        local_layer_ids: pattern
            .iter()
            .enumerate()
            .filter_map(|(index, &local)| local.then_some(index))
            .collect(),
        sliding_window_size: window,
        markov_rank: rank,
        markov_head_type: "rnn_hidden".into(),
        target_layer_ids: value("target_layers")?
            .to_i64_vec()
            .ok_or("invalid Inkling 2 DSpark target taps")?
            .into_iter()
            .map(usize::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| error.to_string())?,
    };
    let matrix = match metadata
        .get("general.file_type")
        .and_then(MetadataValue::as_i64)
    {
        Some(7) => GgmlType::Q8_0,
        Some(32) => GgmlType::Bf16,
        _ => return Err("unsupported Inkling 2 DSpark GGUF precision".into()),
    };
    let mut logical = draft_plan_for(&target.text, &draft).map_err(|error| error.to_string())?;
    if mainline {
        logical.common_tensors.retain(|tensor| {
            !matches!(
                tensor.key.as_str(),
                "fuse_weight" | "markov_head.hidden_out.weight" | "markov_head.hidden_out.bias"
            )
        });
        let vocabulary = target.text.unpadded_vocab_size;
        for tensor in &mut logical.common_tensors {
            match tensor.key.as_str() {
                "mask_embed" => tensor.shape.insert(0, draft.block_size - 1),
                "markov_head.markov_w1.weight" => tensor.shape[0] = vocabulary,
                _ => {}
            }
        }
        let taps = draft.target_layer_ids.len();
        let mut add = |name, shape| {
            logical
                .common_tensors
                .push(SafetensorsTensorConstraint::required(
                    name,
                    shape,
                    StoredDtypeConstraint::Exact(StoredDtype::BF16),
                ))
        };
        for layer in 0..depth {
            add(format!("layers.{layer}.ctx_mix.weight"), vec![taps]);
        }
        add("markov_head.ctx_mix.weight".into(), vec![taps]);
        add("markov_head.fold.weight".into(), vec![vocabulary, rank]);
        add("markov_head.fold.bias".into(), vec![vocabulary]);
        add("token_embd_norm.weight".into(), vec![draft.hidden_size]);
    }
    let mut names = BTreeMap::new();
    let constraints = logical
        .common_tensors
        .iter()
        .map(|tensor| {
            let (key, dtype) = physical_tensor(&tensor.key, matrix, mainline)?;
            names.insert(key.clone(), tensor.key.clone());
            Ok(GgufTensorConstraint::required(
                key,
                tensor.shape.clone(),
                GgufTypeConstraint::Exact(dtype),
            ))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let plan = GgufCheckpointPlan::new(
        if mainline {
            "Inkling 2 mainline DSpark GGUF"
        } else {
            "Inkling 2 legacy DSpark GGUF"
        },
        constraints,
        Vec::new(),
        CatalogPolicy::strict(),
    )
    .map_err(|error| error.to_string())?;
    let geometry = DsparkAssistantGeometry::from_plan(&target.text, draft, logical, mainline)
        .map_err(|error| error.to_string())?;
    Ok((geometry, plan, names))
}

fn physical_tensor(
    name: &str,
    matrix: GgmlType,
    mainline: bool,
) -> Result<(String, GgmlType), String> {
    let (physical, dtype) = match name {
        "fuse_weight" => ("dspark_fuse.weight", GgmlType::F32),
        "mask_embed" => (
            "mask_embd.weight",
            if mainline && matrix == GgmlType::Bf16 {
                GgmlType::Bf16
            } else {
                GgmlType::F32
            },
        ),
        "norm.weight" => ("output_norm.weight", GgmlType::F32),
        "markov_head.dflare_norm.weight" if mainline => ("markov_ctx_norm.weight", GgmlType::F32),
        "markov_head.dflare_norm.weight" => ("dspark_norm.weight", GgmlType::F32),
        "markov_head.ctx_mix.weight" => ("markov_ctx_mix.weight", GgmlType::F32),
        "markov_head.fold.weight" => ("markov_w2.weight", GgmlType::Bf16),
        "markov_head.fold.bias" => ("markov_w2.bias", GgmlType::F32),
        "token_embd_norm.weight" => ("token_embd_norm.weight", GgmlType::F32),
        "markov_head.hidden_out.bias" => ("dspark_hidden_out.bias", GgmlType::F32),
        "markov_head.hidden_out.weight" => ("dspark_hidden_out.weight", GgmlType::Bf16),
        "markov_head.markov_w1.weight" => ("markov_w1.weight", GgmlType::Bf16),
        "markov_head.rnn_proj.weight" => ("joint_proj.weight", GgmlType::Bf16),
        "markov_head.rnn_proj.bias" => ("joint_proj.bias", GgmlType::F32),
        _ => {
            let (layer, suffix) = name
                .strip_prefix("layers.")
                .and_then(|name| name.split_once('.'))
                .ok_or_else(|| format!("unknown Inkling 2 DSpark parameter {name}"))?;
            let (suffix, dtype) = match suffix {
                "dflare_norm.weight" if mainline => ("ctx_norm.weight", GgmlType::F32),
                "dflare_norm.weight" => ("dflare_norm.weight", GgmlType::F32),
                "ctx_mix.weight" => ("ctx_mix.weight", GgmlType::F32),
                "input_layernorm.weight" => ("attn_norm.weight", GgmlType::F32),
                "post_attention_layernorm.weight" => ("ffn_norm.weight", GgmlType::F32),
                "self_attn.q_norm.weight" => ("attn_q_norm.weight", GgmlType::F32),
                "self_attn.k_norm.weight" => ("attn_k_norm.weight", GgmlType::F32),
                "self_attn.k_norm_ctx.weight" => ("attn_k_ctx_norm.weight", GgmlType::F32),
                "self_attn.q_proj.weight" => ("attn_q.weight", matrix),
                "self_attn.k_proj.weight" => ("attn_k.weight", matrix),
                "self_attn.v_proj.weight" => ("attn_v.weight", matrix),
                "self_attn.k_proj_ctx.weight" => ("attn_k_ctx.weight", matrix),
                "self_attn.v_proj_ctx.weight" => ("attn_v_ctx.weight", matrix),
                "self_attn.o_proj.weight" => ("attn_output.weight", matrix),
                "mlp.gate_proj.weight" => ("ffn_gate.weight", matrix),
                "mlp.up_proj.weight" => ("ffn_up.weight", matrix),
                "mlp.down_proj.weight" => ("ffn_down.weight", matrix),
                _ => return Err(format!("unknown Inkling 2 DSpark layer parameter {name}")),
            };
            return Ok((format!("blk.{layer}.{suffix}"), dtype));
        }
    };
    Ok((physical.into(), dtype))
}

pub(crate) fn decode_matrices(
    checkpoint: Checkpoint,
    names: impl Iterator<Item = String>,
) -> Result<Checkpoint, String> {
    let packed = names
        .filter(|name| {
            checkpoint.tensors().any(|tensor| {
                let desc = tensor.descriptor();
                desc.name == *name
                    && desc
                        .ggml_type
                        .block_and_bytes()
                        .is_ok_and(|(block, _)| block > 1)
            })
        })
        .collect::<Vec<_>>();
    checkpoint
        .into_tensor_representation(packed, QuantizedTensorRepresentation::DecodedF32)
        .map_err(|error| error.to_string())
}
