use super::{fixtures, packed_profiles, Encoding, Fixture};
use anyhow::{Context, Result};
use oi_kit_inference_architectures::muse::{gguf_plan, DecoderConfig};
use oi_kit_inference_core::ArtifactFormat;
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
    #[cfg(feature = "image")]
    projectors: BTreeMap<String, AuxiliaryProfile>,
    drafts: BTreeMap<String, AuxiliaryProfile>,
}

#[derive(serde::Deserialize)]
struct TextProfile {
    label: String,
    file_type: u32,
    globals: Encodings,
    layers: Vec<usize>,
    sliding: Vec<bool>,
    period: Option<u32>,
    split: bool,
}

#[derive(serde::Deserialize)]
struct AuxiliaryProfile {
    label: String,
    file_type: u32,
    globals: Encodings,
}

static LAYOUTS: LazyLock<serde_json::Result<Layouts>> =
    LazyLock::new(|| serde_json::from_str(include_str!("muse_glimmer_gguf_layouts.json")));

fn layouts() -> Result<&'static Layouts> {
    LAYOUTS.as_ref().map_err(|error| anyhow::anyhow!("{error}"))
}

pub(super) fn auxiliary_encoding(recipe: &str) -> Result<Option<Encoding>> {
    if !(recipe.starts_with("muse-glimmer-projector-")
        || recipe.starts_with("muse-glimmer-dflash-"))
    {
        return Ok(None);
    }
    let layouts = layouts()?;
    #[cfg(feature = "image")]
    if let Some(profile) = layouts.projectors.get(recipe) {
        return Ok(Some(Encoding::PublishedTextGguf(&profile.label)));
    }
    Ok(layouts
        .drafts
        .get(recipe)
        .map(|p| Encoding::PublishedTextGguf(&p.label)))
}

pub(super) fn text(root: &Path, recipe: &str, minimum_layers: usize) -> Result<Fixture> {
    let layouts = layouts()?;
    let profile = layouts
        .profiles
        .get(recipe)
        .context("unknown Muse Glimmer GGUF profile")?;
    let mut encodings = profile.globals.clone();
    let layers = profile.layers.len().max(minimum_layers);
    for (layer, &pattern) in profile.layers.iter().cycle().take(layers).enumerate() {
        encodings.extend(
            layouts.layers[pattern]
                .iter()
                .map(|(key, ty)| (format!("blk.{layer}.{key}"), *ty)),
        );
    }
    let width = 256;
    let names = encodings.keys().cloned().collect::<BTreeSet<_>>();
    let mut metadata =
        packed_profiles::text_gguf_metadata("muse-glimmer", profile.file_type, "llama-bpe");
    metadata.insert("tokenizer.ggml.tokens".into(), glimmer_vocabulary());
    metadata.insert(
        "tokenizer.chat_template".into(),
        V::String("{{ messages[0].content }}".into()),
    );
    for (field, value) in [
        ("block_count", layers as u32),
        ("embedding_length", width),
        ("feed_forward_length", width),
        ("context_length", 128),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 64),
        ("attention.value_length", 64),
        ("attention.sliding_window", 5),
        ("image_token_id", 60),
        ("video_token_id", 61),
    ] {
        metadata.insert(format!("muse-glimmer.{field}"), V::Uint32(value));
    }
    let pattern = if let Some(period) = profile.period {
        V::Uint32(period)
    } else {
        V::Array(MetadataArray::Bool(
            profile
                .sliding
                .iter()
                .copied()
                .cycle()
                .take(layers)
                .collect::<Vec<_>>()
                .into(),
        ))
    };
    metadata.extend([
        (
            "muse-glimmer.attention.sliding_window_pattern".into(),
            pattern,
        ),
        (
            "muse-glimmer.attention.layer_norm_rms_epsilon".into(),
            V::Float32(1e-5),
        ),
        ("muse-glimmer.rope.freq_base".into(), V::Float32(500_000.0)),
        ("muse-glimmer.logit_scale".into(), V::Float32(0.19611613)),
        (
            "muse-glimmer.final_logit_softcapping".into(),
            V::Float32(20.0),
        ),
    ]);
    let config = DecoderConfig::from_gguf_catalog(&names, &metadata.clone().into_iter().collect())?;
    let mut plan = gguf_plan(&config).map_err(anyhow::Error::msg)?;
    packed_profiles::apply_published_encodings(recipe, &mut plan, &encodings)?;
    let (checkpoint, second) = if profile.split {
        (
            root.join("muse-glimmer-00001-of-00002.gguf"),
            Some(root.join("muse-glimmer-00002-of-00002.gguf")),
        )
    } else {
        (root.join("muse-glimmer.gguf"), None)
    };
    fixtures::write_schema_gguf_with_values(
        &checkpoint,
        second.as_deref(),
        &metadata,
        &plan,
        |tensor| GgmlType::from_code(encodings[&tensor.key]),
        super::muse_gguf::publisher_coefficients,
    )?;
    Ok(Fixture {
        reference_checkpoint: checkpoint.clone(),
        checkpoint,
        format: ArtifactFormat::Gguf,
        encoding: Encoding::PublishedTextGguf(&profile.label),
        family: "muse_glimmer",
        vocabulary: 64,
        shards: if second.is_some() { 2 } else { 1 },
    })
}

#[cfg(feature = "image")]
pub(super) fn projector(root: &Path, recipe: &str) -> Result<()> {
    let profile = layouts()?
        .projectors
        .get(recipe)
        .context("unknown Glimmer projector profile")?;
    let ggml = recipe.contains("-ggml-org-");
    let temporal = profile.globals.contains_key("v.patch_embd.weight.1");
    let text_recipe = match (ggml, profile.label.as_str()) {
        _ if temporal => "muse-glimmer-gguf-15-q4-k",
        (true, "BF16") => "muse-glimmer-gguf-ggml-org-bf16",
        (true, _) => "muse-glimmer-gguf-ggml-org-q8-0",
        (false, "BF16") => "muse-glimmer-gguf-unsloth-bf16",
        (false, "Q8_0") => "muse-glimmer-gguf-unsloth-q8-0",
        (false, _) => "muse-glimmer-gguf-unsloth-ud-q4-k-xl",
    };
    let target = text(root, text_recipe, 0)?;
    let checkpoint = oi_kit_inference_gguf::Checkpoint::open(&target.checkpoint)?;
    let config = DecoderConfig::from_gguf_catalog(
        &checkpoint,
        &checkpoint.metadata().clone().into_iter().collect(),
    )?;
    let mut metadata = BTreeMap::from([
        ("general.architecture".into(), V::String("clip".into())),
        ("general.type".into(), V::String("mmproj".into())),
        ("general.file_type".into(), V::Uint32(profile.file_type)),
        ("clip.has_vision_encoder".into(), V::Bool(true)),
        (
            "clip.vision.projector_type".into(),
            V::String(
                if temporal {
                    "muse-glimmer-1.5"
                } else {
                    "muse-glimmer"
                }
                .into(),
            ),
        ),
        (
            "clip.vision.image_mean".into(),
            V::Array(MetadataArray::Float32([0.5; 3].into())),
        ),
        (
            "clip.vision.image_std".into(),
            V::Array(MetadataArray::Float32([0.5; 3].into())),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            V::Float32(1e-5),
        ),
    ]);
    for (field, value) in [
        ("embedding_length", 256),
        ("feed_forward_length", 256),
        ("block_count", 1),
        ("attention.head_count", 4),
        ("patch_size", 14),
        ("spatial_merge_size", 2),
        ("image_size", 896),
        ("projection_dim", 256),
    ] {
        metadata.insert(format!("clip.vision.{field}"), V::Uint32(value));
    }
    let projected = config.with_gguf_projector_metadata(
        &metadata.clone().into_iter().collect(),
        Default::default(),
    )?;
    let mut plan = oi_kit_inference_architectures::muse::projector_gguf_plan(&projected)
        .map_err(anyhow::Error::msg)?;
    packed_profiles::apply_published_encodings(recipe, &mut plan, &profile.globals)?;
    fixtures::write_schema_gguf_shards(
        &root.join("mmproj-muse-glimmer.gguf"),
        None,
        &metadata,
        &plan,
        |tensor| GgmlType::from_code(profile.globals[&tensor.key]),
    )?;
    super::multimodal::compare_media_parts(
        &target.checkpoint,
        "muse_glimmer",
        temporal,
        false,
        Default::default(),
    )
}

pub(super) fn draft(root: &Path, recipe: &str) -> Result<()> {
    use oi_kit_inference_architectures::muse::{
        assistant::integration::{MuseAssistantConfig, MuseAssistantParameterDefinition},
        DFlashConfig,
    };
    let profile = layouts()?
        .drafts
        .get(recipe)
        .context("unknown Glimmer DFlash profile")?;
    let selector = profile.globals.contains_key("selector_hidden.weight");
    let text_recipe = if selector {
        "muse-glimmer-gguf-15-q4-k"
    } else if recipe.contains("-ggml-org-") {
        "muse-glimmer-gguf-ggml-org-bf16"
    } else {
        "muse-glimmer-gguf-unsloth-ud-q4-k-xl"
    };
    let target = text(root, text_recipe, if selector { 52 } else { 6 })?;
    let mut metadata =
        packed_profiles::text_gguf_metadata("dflash", profile.file_type, "llama-bpe");
    metadata.insert("tokenizer.ggml.tokens".into(), glimmer_vocabulary());
    for (field, value) in [
        ("block_count", 5),
        ("embedding_length", 256),
        ("feed_forward_length", 256),
        ("context_length", 128),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 64),
        ("attention.value_length", 64),
        ("block_size", 16),
        ("attention.sliding_window", 5),
    ] {
        metadata.insert(format!("dflash.{field}"), V::Uint32(value));
    }
    metadata.extend([
        ("general.name".into(), V::String("Muse-Glimmer-30B".into())),
        ("tokenizer.ggml.mask_token_id".into(), V::Uint32(4)),
        (
            "dflash.attention.layer_norm_rms_epsilon".into(),
            V::Float32(1e-5),
        ),
        ("dflash.rope.freq_base".into(), V::Float32(500_000.0)),
        (
            "dflash.target_layers".into(),
            V::Array(MetadataArray::Int32([1, 2, 3, 4, 5].into())),
        ),
        (
            "dflash.attention.sliding_window_pattern".into(),
            V::Array(MetadataArray::Bool([true; 5].into())),
        ),
    ]);
    let config = if selector {
        use oi_kit_inference_architectures::muse::assistant::spark::{
            SparkAssistantConfig, SparkAssistantLoadConfig,
        };
        metadata.extend([
            ("dflash.attention.causal".into(), V::Bool(false)),
            (
                "dflash.target_layers".into(),
                V::Array(MetadataArray::Uint32(vec![2, 14, 26, 38, 50])),
            ),
            ("dflash.conv_group_size".into(), V::Uint32(16)),
            ("dflash.conv_kernel_size".into(), V::Uint32(2)),
            ("dflash.selector_rank".into(), V::Uint32(256)),
            ("dflash.selector_top_k".into(), V::Uint32(16)),
        ]);
        let released =
            SparkAssistantConfig::from_dflash2_gguf(&metadata.clone().into_iter().collect(), 64)?;
        MuseAssistantConfig::Spark(SparkAssistantLoadConfig::new(released))
    } else {
        MuseAssistantConfig::Glimmer(DFlashConfig::from_gguf_metadata(
            &metadata.clone().into_iter().collect(),
        )?)
    };
    let definition = MuseAssistantParameterDefinition::new(&config).map_err(anyhow::Error::msg)?;
    let mut plan = definition.gguf_plan().map_err(anyhow::Error::msg)?;
    packed_profiles::apply_published_encodings(recipe, &mut plan, &profile.globals)?;
    let draft = root.join("dflash-muse-glimmer.gguf");
    fixtures::write_schema_gguf_shards(&draft, None, &metadata, &plan, |tensor| {
        GgmlType::from_code(profile.globals[&tensor.key])
    })?;
    if selector {
        super::speculative::compare_selector_request(&target.checkpoint, &draft, None, "draft")
    } else {
        super::speculative::compare_assistant(&target.checkpoint, &draft)
    }
}

fn glimmer_vocabulary() -> V {
    let mut tokens = fixtures::vocabulary();
    tokens[60] = "<|patch|>".into();
    tokens[61] = "<|video|>".into();
    V::Array(MetadataArray::String(tokens.into_iter().collect()))
}
