use super::{fixtures, multimodal, packed_profiles, Encoding};
use anyhow::{ensure, Context, Result};
use oi_kit_inference_architectures::qwen::{hybrid, vision};
use oi_kit_inference_checkpoint::schema::{GgufTensorConstraint, GgufTypeConstraint};
use oi_kit_inference_gguf::{GgmlType, MetadataArray, MetadataValue as V};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::LazyLock,
};

type Encodings = BTreeMap<String, u32>;

#[derive(serde::Deserialize)]
struct Layouts {
    layers: Vec<Encodings>,
    profiles: BTreeMap<String, TextProfile>,
    projectors: BTreeMap<String, ProjectorProfile>,
}

#[derive(serde::Deserialize)]
struct TextProfile {
    moe: bool,
    label: String,
    file_type: u32,
    globals: Encodings,
    layers: Vec<usize>,
    tail: Vec<usize>,
}

#[derive(serde::Deserialize)]
struct ProjectorProfile {
    file_type: u32,
    tensors: Encodings,
}

static LAYOUTS: LazyLock<serde_json::Result<Layouts>> =
    LazyLock::new(|| serde_json::from_str(include_str!("qwen35_gguf_layouts.json")));

pub(super) fn encoding(recipe: &str) -> Option<Encoding> {
    LAYOUTS
        .as_ref()
        .ok()?
        .profiles
        .get(recipe)
        .map(|p| Encoding::PublishedTextGguf(&p.label))
}

pub(super) fn exercise(root: &Path, recipe: &str) -> Result<()> {
    let layouts = LAYOUTS
        .as_ref()
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let profile = layouts
        .profiles
        .get(recipe)
        .context("missing Qwen3.5 GGUF profile")?;
    let mut encodings = profile.globals.clone();
    for (layer, &pattern) in profile.layers.iter().enumerate() {
        encodings.extend(
            layouts.layers[pattern]
                .iter()
                .map(|(key, ty)| (format!("blk.{layer}.{key}"), *ty)),
        );
    }
    let names = encodings.keys().cloned().collect::<BTreeSet<_>>();
    let architecture = if profile.moe { "qwen35moe" } else { "qwen35" };
    let mut metadata =
        packed_profiles::text_gguf_metadata(architecture, profile.file_type, "qwen2");
    let mut tokens = fixtures::vocabulary();
    for (index, token) in [
        "<|image_pad|>",
        "<|video_pad|>",
        "<|vision_start|>",
        "<|vision_end|>",
    ]
    .into_iter()
    .enumerate()
    {
        tokens[60 + index] = token.into();
    }
    metadata.insert(
        "tokenizer.ggml.tokens".into(),
        V::Array(MetadataArray::String(tokens.into_iter().collect())),
    );
    let width = 256;
    let group_count = 2;
    let time_step_rank = if profile.moe { 4 } else { group_count };
    for (key, value) in [
        (
            "block_count",
            (profile.layers.len() + profile.tail.len()) as u32,
        ),
        ("embedding_length", width),
        ("context_length", 128),
        ("feed_forward_length", width),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 64),
        ("attention.value_length", 64),
        ("rope.dimension_count", 16),
        ("full_attention_interval", 4),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 128),
        ("ssm.group_count", group_count),
        ("ssm.time_step_rank", time_step_rank),
        ("ssm.inner_size", time_step_rank * 128),
    ] {
        metadata.insert(format!("{architecture}.{key}"), V::Uint32(value));
    }
    if profile.moe {
        for (key, value) in [
            ("expert_count", 4),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", width),
            ("expert_shared_feed_forward_length", width),
        ] {
            metadata.insert(format!("{architecture}.{key}"), V::Uint32(value));
        }
    }
    if !profile.tail.is_empty() {
        metadata.insert(
            format!("{architecture}.nextn_predict_layers"),
            V::Uint32(profile.tail.len() as u32),
        );
    }
    metadata.insert(
        format!("{architecture}.rope.dimension_sections"),
        V::Array(MetadataArray::Int32([6, 5, 5, 0].into())),
    );
    metadata.insert(
        format!("{architecture}.rope.freq_base"),
        V::Float32(10_000_000.0),
    );
    metadata.insert(
        format!("{architecture}.attention.layer_norm_rms_epsilon"),
        V::Float32(1e-6),
    );
    let parsed =
        hybrid::model_args_from_gguf_catalog(&names, &metadata.clone().into_iter().collect())?;
    // Construct the tail independently from the published tensor list below.
    let mut plan =
        hybrid::gguf_plan(&parsed.text.without_prediction()).map_err(anyhow::Error::msg)?;
    for group in std::mem::take(&mut plan.layout_groups) {
        let variant = group
            .variants
            .into_iter()
            .find(|var| {
                var.discriminator_keys
                    .iter()
                    .all(|key| encodings.contains_key(key))
            })
            .with_context(|| {
                format!("published {recipe} omits a compatible {} layout", group.id)
            })?;
        plan.common_tensors.extend(variant.tensors);
    }
    packed_profiles::apply_published_encodings(recipe, &mut plan, &encodings)?;
    if !profile.tail.is_empty() {
        let attention_layer = format!("blk.{}.", profile.layers.len() - 1);
        let shapes = plan
            .common_tensors
            .iter()
            .filter_map(|tensor| {
                tensor
                    .key
                    .strip_prefix(&attention_layer)
                    .map(|name| (name.to_owned(), tensor.shape.clone()))
            })
            .collect::<BTreeMap<_, _>>();
        for (ordinal, &pattern) in profile.tail.iter().enumerate() {
            let layer = profile.layers.len() + ordinal;
            for (name, &code) in &layouts.layers[pattern] {
                let shape = if let Some(shape) = shapes.get(name) {
                    shape.clone()
                } else {
                    match name.as_str() {
                        "nextn.eh_proj.weight" => vec![width as usize, 2 * width as usize],
                        "nextn.enorm.weight"
                        | "nextn.hnorm.weight"
                        | "nextn.shared_head_norm.weight" => vec![width as usize],
                        _ => anyhow::bail!("unknown prediction tensor {name}"),
                    }
                };
                let key = format!("blk.{layer}.{name}");
                encodings.insert(key.clone(), code);
                plan.common_tensors.push(GgufTensorConstraint::required(
                    key,
                    shape,
                    GgufTypeConstraint::Exact(GgmlType::from_code(code)),
                ));
            }
        }
    }
    let split = profile.moe && profile.label == "BF16";
    let target = root.join(if split {
        "qwen35-00001-of-00002.gguf"
    } else {
        "qwen35.gguf"
    });
    let next_shard = split.then(|| root.join("qwen35-00002-of-00002.gguf"));
    fixtures::write_schema_gguf_with_values(
        &target,
        next_shard.as_deref(),
        &metadata,
        &plan,
        |tensor| GgmlType::from_code(encodings[&tensor.key]),
        |tensor| {
            tensor.key.ends_with(".ssm_a").then(|| {
                fixtures::dense_values(&tensor.key, &tensor.shape, width as usize, 1)
                    .into_iter()
                    .map(|value| -value)
                    .collect()
            })
        },
    )?;
    let projector = if recipe.starts_with("qwen35-ggml-org-") {
        match (profile.moe, profile.label.as_str()) {
            (true, _) => "ggml-org-moe-q8-0",
            (false, "BF16") => "ggml-org-dense-bf16",
            (false, _) => "ggml-org-dense-q8-0",
        }
    } else {
        match (profile.moe, profile.label.as_str()) {
            (true, "BF16") => "unsloth-moe-bf16",
            (false, "BF16") => "unsloth-dense-bf16",
            (true, "Q8_0") => "unsloth-moe-f32",
            (false, "Q8_0") => "unsloth-dense-f32",
            (true, _) => "unsloth-moe-f16",
            (false, _) => "unsloth-dense-f16",
        }
    };
    write_projector(
        &root.join("mmproj-qwen35.gguf"),
        parsed,
        &layouts.projectors[projector],
    )?;
    // The additional Ring run partitions the target and its attached
    // predictor. The ordinary run always exercises the projector as well.
    if crate::selected_ring_rank().is_some() {
        multimodal::write_chat_template(&target)?;
    } else {
        multimodal::compare_media(&target, "qwen3_5", true)?;
    }
    if !profile.tail.is_empty() {
        ensure!(!profile.moe && profile.tail.len() == 1 && profile.layers.len() == 4);
        super::speculative::compare_embedded(&target, 1)?;
    }
    Ok(())
}

fn write_projector(
    path: &Path,
    parsed: hybrid::ParsedHybridConfig,
    profile: &ProjectorProfile,
) -> Result<()> {
    let mut metadata = BTreeMap::from([
        ("general.architecture".into(), V::String("clip".into())),
        ("general.type".into(), V::String("mmproj".into())),
        ("general.file_type".into(), V::Uint32(profile.file_type)),
        ("clip.has_vision_encoder".into(), V::Bool(true)),
        (
            "clip.projector_type".into(),
            V::String("qwen3vl_merger".into()),
        ),
        ("clip.use_gelu".into(), V::Bool(true)),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            V::Float32(1e-6),
        ),
        (
            "clip.vision.is_deepstack_layers".into(),
            V::Array(MetadataArray::Bool([false].into())),
        ),
        (
            "clip.vision.image_mean".into(),
            V::Array(MetadataArray::Float32([0.5; 3].into())),
        ),
        (
            "clip.vision.image_std".into(),
            V::Array(MetadataArray::Float32([0.5; 3].into())),
        ),
    ]);
    for (field, value) in [
        ("projection_dim", parsed.text.hidden_size as u32),
        ("image_size", 8),
        ("image_min_pixels", 16),
        ("image_max_pixels", 256),
        ("patch_size", 2),
        ("embedding_length", 32),
        ("feed_forward_length", 64),
        ("block_count", 1),
        ("attention.head_count", 4),
        ("spatial_merge_size", 2),
    ] {
        metadata.insert(format!("clip.vision.{field}"), V::Uint32(value));
    }
    struct ProjectorGeometry;
    impl vision::VisionGgufCatalog for ProjectorGeometry {
        fn shape(&self, name: &str) -> Option<Vec<usize>> {
            (name == "v.position_embd.weight").then(|| vec![16, 32])
        }
    }
    let vision = hybrid::vision_config_from_gguf_catalog(
        &ProjectorGeometry,
        &metadata.clone().into_iter().collect(),
    )?;
    let model = hybrid::with_gguf_vision_projector(parsed, vision)?;
    let mut plan = hybrid::conditional_projector_gguf_plan(&model).map_err(anyhow::Error::msg)?;
    packed_profiles::apply_published_encodings("Qwen3.5 projector", &mut plan, &profile.tensors)?;
    ensure!(
        plan.layout_groups.is_empty(),
        "unexpected projector layout alternatives"
    );
    fixtures::write_schema_gguf_shards(path, None, &metadata, &plan, |tensor| {
        GgmlType::from_code(profile.tensors[&tensor.key])
    })
}
