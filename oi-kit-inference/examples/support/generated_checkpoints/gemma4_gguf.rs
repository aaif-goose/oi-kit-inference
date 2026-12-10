//! Compact representatives of Unsloth's Gemma 4 text tensor encodings.

use super::{fixtures, ArtifactFormat, Encoding, Fixture};
use anyhow::{ensure, Context, Result};
use fixtures::VOCAB;
use oi_kit_inference_architectures::gemma4::{
    checkpoint::gguf_plan, family_from_gguf_metadata, ModelArgs,
};
use oi_kit_inference_checkpoint::schema::TensorRequirement;
use oi_kit_inference_gguf::{GgmlType, MetadataArray, MetadataValue as V};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

#[derive(Deserialize)]
struct Layouts<'a> {
    slots: Vec<String>,
    #[serde(borrow)]
    layouts: BTreeMap<String, Layout<'a>>,
}

#[derive(Deserialize)]
struct Layout<'a> {
    profile: &'a str,
    label: &'a str,
    file_type: u32,
    split: bool,
    shared_layers: u32,
    sliding: Vec<bool>,
    statics: Vec<Option<u32>>,
    layers: Vec<Vec<Option<u32>>>,
}

pub(super) fn unsloth(root: &Path, recipe: &str) -> Result<Fixture> {
    let layouts: Layouts<'static> = serde_json::from_str(include_str!("gemma4_gguf_layouts.json"))?;
    let layout = layouts
        .layouts
        .get(recipe)
        .context("unknown Unsloth Gemma 4 layout")?;
    let (_, local_kv, full_kv, experts) = fixtures::gemma4_publisher_geometry(layout.profile)?;
    let tensor_types = layout.tensor_types(&layouts.slots);
    let names = tensor_types.keys().cloned().collect::<BTreeSet<_>>();
    let mut metadata = fixtures::gemma4_gguf_metadata(VOCAB, "gemma4", layout.file_type);
    for (key, value) in [
        ("vocab_size", VOCAB as u32),
        ("embedding_length", 256),
        ("block_count", layout.layers.len().try_into()?),
        ("context_length", 128),
        ("feed_forward_length", 256),
        (
            "embedding_length_per_layer_input",
            if layout.shared_layers > 0 { 256 } else { 0 },
        ),
        ("attention.head_count", 8),
        ("attention.key_length", 64),
        ("attention.key_length_swa", 32),
        ("attention.shared_kv_layers", layout.shared_layers),
        ("attention.sliding_window", 5),
        ("expert_count", experts),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", 256),
    ] {
        metadata.insert(format!("gemma4.{key}"), V::Uint32(value));
    }
    metadata.extend([
        (
            "gemma4.attention.layer_norm_rms_epsilon".into(),
            V::Float32(1e-6),
        ),
        (
            "gemma4.attention.sliding_window_pattern".into(),
            V::Array(MetadataArray::Bool(layout.sliding.clone().into())),
        ),
        (
            "gemma4.attention.head_count_kv".into(),
            V::Array(MetadataArray::Uint32(
                layout
                    .sliding
                    .iter()
                    .map(|&sliding| if sliding { local_kv } else { full_kv })
                    .collect(),
            )),
        ),
    ]);
    let values = metadata.clone().into_iter().collect();
    let text = ModelArgs::from_gguf_metadata(&names, &values)?;
    let family = family_from_gguf_metadata(text, &values, None)?;
    let mut schema = gguf_plan(&family).map_err(anyhow::Error::msg)?;
    for group in std::mem::take(&mut schema.layout_groups) {
        let variant = group
            .variants
            .into_iter()
            .find(|variant| {
                variant.tensors.iter().all(|tensor| {
                    tensor.requirement != TensorRequirement::Required
                        || tensor_types.contains_key(&tensor.key)
                })
            })
            .with_context(|| format!("no published Gemma 4 storage layout for {}", group.id))?;
        schema.common_tensors.extend(variant.tensors);
    }
    schema.common_tensors.retain(|tensor| {
        tensor.requirement == TensorRequirement::Required || tensor_types.contains_key(&tensor.key)
    });
    for tensor in &schema.common_tensors {
        let dtype = tensor_types
            .get(&tensor.key)
            .with_context(|| format!("no published Gemma 4 encoding for {}", tensor.key))?;
        let (block, _) = dtype.block_and_bytes()?;
        ensure!(
            tensor.encoding.accepts(*dtype)
                && (block == 1
                    || tensor
                        .shape
                        .last()
                        .is_some_and(|axis| axis.is_multiple_of(block as usize))),
            "unsupported published Gemma 4 encoding {dtype:?} for {} with shape {:?}",
            tensor.key,
            tensor.shape
        );
    }
    let (checkpoint, second) = if layout.split {
        (
            root.join("gemma4-00001-of-00002.gguf"),
            Some(root.join("gemma4-00002-of-00002.gguf")),
        )
    } else {
        (root.join("gemma4.gguf"), None)
    };
    fixtures::write_schema_gguf_with_values(
        &checkpoint,
        second.as_deref(),
        &metadata,
        &schema,
        |tensor| tensor_types[&tensor.key],
        |tensor| {
            (tensor.key == "rope_freqs.weight").then(|| {
                (0..tensor.shape[0])
                    .map(|pair| {
                        if pair < tensor.shape[0] / 4 {
                            1.0
                        } else {
                            1e30
                        }
                    })
                    .collect()
            })
        },
    )?;
    Ok(Fixture {
        reference_checkpoint: checkpoint.clone(),
        checkpoint,
        family: "gemma4",
        format: ArtifactFormat::Gguf,
        encoding: Encoding::Gemma4Unsloth(layout.label, tensor_types["blk.0.attn_q.weight"]),
        shards: if layout.split { 2 } else { 1 },
        vocabulary: VOCAB,
    })
}

impl Layout<'_> {
    fn tensor_types(&self, slots: &[String]) -> BTreeMap<String, GgmlType> {
        std::iter::once((None, &self.statics))
            .chain(
                self.layers
                    .iter()
                    .enumerate()
                    .map(|(layer, types)| (Some(layer), types)),
            )
            .flat_map(|(layer, types)| {
                slots.iter().zip(types).filter_map(move |(name, code)| {
                    let code = (*code)?;
                    let name = match layer {
                        None => name.clone(),
                        Some(layer) => format!("blk.{layer}.{name}"),
                    };
                    Some((name, GgmlType::from_code(code)))
                })
            })
            .collect()
    }
}
