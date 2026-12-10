use std::{collections::BTreeMap, path::Path};

use anyhow::{ensure, Context, Result};
use oi_kit_inference_architectures::lfm2::{config::model_args_from_config_value, Declaration};
use oi_kit_inference_core::ArtifactFormat;
use oi_kit_inference_gguf::{GgmlType, MetadataArray, MetadataValue as V};
use serde::Deserialize;
use serde_json::json;

use super::{fixtures, Encoding, Fixture};

const WIDTH: usize = 256;
const VOCABULARY: usize = 64;

#[derive(Deserialize)]
struct Profile {
    label: String,
    file_type: u32,
    pinned: BTreeMap<String, u32>,
    layers: Vec<usize>,
}

#[derive(Deserialize)]
struct PublishedLayouts {
    layers: Vec<BTreeMap<String, u32>>,
    profiles: BTreeMap<String, Profile>,
}

static PUBLISHED: std::sync::LazyLock<Result<PublishedLayouts, serde_json::Error>> =
    std::sync::LazyLock::new(|| serde_json::from_str(include_str!("lfm2_gguf_layouts.json")));

pub(super) fn generate(root: &Path, recipe: &str) -> Result<Fixture> {
    let source = PUBLISHED
        .as_ref()
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let profile = source
        .profiles
        .get(recipe)
        .context("unknown LFM2 GGUF profile")?;
    let mut encodings = profile.pinned.clone();
    let mut heads = Vec::new();
    let mut dense_layers = 0;
    for (index, &layer) in profile.layers.iter().enumerate() {
        let tensors = source
            .layers
            .get(layer)
            .context("unknown LFM2 GGUF layer layout")?;
        heads.push(if tensors.contains_key("attn_q.weight") {
            2
        } else {
            0
        });
        if !tensors.contains_key("ffn_gate_exps.weight") {
            ensure!(
                dense_layers == index,
                "LFM2 dense layers must lead the schedule"
            );
            dense_layers += 1;
        }
        encodings.extend(
            tensors
                .iter()
                .map(|(key, ty)| (format!("blk.{index}.{key}"), *ty)),
        );
    }
    let moe = dense_layers < heads.len();
    let architecture = if moe { "lfm2moe" } else { "lfm2" };
    let config = json!({
        "model_type": if moe { "lfm2_moe" } else { "lfm2" },
        "tie_word_embeddings": true,
        "hidden_size": WIDTH, "intermediate_size": WIDTH,
        "block_dim": WIDTH, "block_ff_dim": WIDTH, "block_multiple_of": 32,
        "block_auto_adjust_ff_dim": false, "conv_dim": WIDTH, "conv_dim_out": WIDTH,
        "num_hidden_layers": heads.len(), "num_attention_heads": 4, "num_key_value_heads": 2,
        "rms_norm_eps": 1e-5, "vocab_size": VOCABULARY, "max_position_embeddings": 160,
        "conv_L_cache": 3, "conv_bias": false, "rope_theta": 1000000.0,
        "full_attn_idxs": heads.iter().enumerate().filter_map(|(i, h)| (*h > 0).then_some(i)).collect::<Vec<_>>(),
        "num_dense_layers": if moe { dense_layers } else { 0 }, "moe_intermediate_size": WIDTH,
        "num_experts": 4, "num_experts_per_tok": 2, "norm_topk_prob": true,
        "routed_scaling_factor": 1.0, "use_expert_bias": true
    });
    let args = model_args_from_config_value(&config)?;
    let declaration = Declaration::new(args)?;
    let mut schema = oi_kit_inference_architectures::lfm2::gguf_plan(&declaration)
        .map_err(anyhow::Error::msg)?;
    for tensor in &mut schema.common_tensors {
        let physical = std::iter::once(&tensor.key)
            .chain(&tensor.aliases)
            .find(|key| encodings.contains_key(*key))
            .with_context(|| format!("published LFM2 source missing {}", tensor.key))?
            .clone();
        let kind = GgmlType::from_code(encodings[&physical]);
        let (block, _) = kind.block_and_bytes()?;
        ensure!(
            tensor.encoding.accepts(kind)
                && (block == 1
                    || tensor
                        .shape
                        .last()
                        .is_some_and(|axis| axis.is_multiple_of(block as usize))),
            "generated LFM2 tensor {physical} cannot retain published encoding {kind:?}"
        );
        tensor.key = physical;
    }
    let mut metadata = BTreeMap::from([
        (
            "general.architecture".into(),
            V::String(architecture.into()),
        ),
        ("general.file_type".into(), V::Uint32(profile.file_type)),
        ("tokenizer.ggml.model".into(), V::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), V::String("lfm2".into())),
        (
            "tokenizer.ggml.tokens".into(),
            V::Array(MetadataArray::String(
                fixtures::vocabulary().into_iter().collect(),
            )),
        ),
        (
            "tokenizer.ggml.merges".into(),
            V::Array(MetadataArray::String([].into())),
        ),
        ("tokenizer.ggml.bos_token_id".into(), V::Uint32(1)),
        ("tokenizer.ggml.eos_token_id".into(), V::Uint32(2)),
    ]);
    for (field, value) in [
        ("block_count", heads.len() as u32),
        ("embedding_length", WIDTH as u32),
        ("feed_forward_length", WIDTH as u32),
        ("attention.head_count", 4),
        ("context_length", 160),
        ("vocab_size", VOCABULARY as u32),
        ("shortconv.l_cache", 3),
        ("leading_dense_block_count", dense_layers as u32),
        ("expert_feed_forward_length", WIDTH as u32),
        ("expert_count", 4),
        ("expert_used_count", 2),
        ("expert_weights_norm", 1),
    ] {
        metadata.insert(format!("{architecture}.{field}"), V::Uint32(value));
    }
    metadata.insert(
        format!("{architecture}.attention.layer_norm_rms_epsilon"),
        V::Float32(1e-5),
    );
    metadata.insert(
        format!("{architecture}.rope.freq_base"),
        V::Float32(1000000.0),
    );
    metadata.insert(
        format!("{architecture}.attention.head_count_kv"),
        V::Array(MetadataArray::Uint32(heads.into())),
    );
    let checkpoint = root.join("lfm2.gguf");
    fixtures::write_schema_gguf(&checkpoint, &metadata, &schema, |tensor| {
        GgmlType::from_code(encodings[&tensor.key])
    })?;
    Ok(Fixture {
        reference_checkpoint: checkpoint.clone(),
        checkpoint,
        format: ArtifactFormat::Gguf,
        encoding: Encoding::Lfm2Gguf(&profile.label),
        family: "lfm2",
        vocabulary: VOCABULARY,
        shards: 1,
    })
}
