use super::{fixtures, packed_profiles, Encoding, Fixture};
use anyhow::{bail, Context, Result};
use oi_kit_inference_checkpoint::schema::{
    CatalogPolicy, GgufCheckpointPlan, GgufTensorConstraint, GgufTypeConstraint,
};
use oi_kit_inference_core::ArtifactFormat;
use oi_kit_inference_gguf::{GgmlType, MetadataArray, MetadataValue as V};
use serde::Deserialize;
use std::{collections::BTreeMap, path::Path, sync::OnceLock};

const WIDTH: usize = 256;
const RECURRENT_WIDTH: usize = 512;
const RESIDUAL_WIDTH: usize = WIDTH * 4;
const EXPERTS: usize = 4;
const VOCABULARY: usize = 64;
const HEAD_WIDTH: usize = 64;

#[derive(Deserialize)]
struct Layouts {
    layers: Vec<BTreeMap<String, u32>>,
    profiles: BTreeMap<String, Profile>,
    projectors: BTreeMap<String, Projector>,
}

#[derive(Deserialize)]
struct Profile {
    label: String,
    file_type: u32,
    layers: Vec<usize>,
    tensors: BTreeMap<String, u32>,
}

#[derive(Deserialize)]
struct Projector {
    label: String,
    file_type: u32,
    tensors: BTreeMap<String, u32>,
}

fn layouts() -> Result<&'static Layouts> {
    static LAYOUTS: OnceLock<Result<Layouts, serde_json::Error>> = OnceLock::new();
    LAYOUTS
        .get_or_init(|| serde_json::from_str(include_str!("flash_next_gguf_layouts.json")))
        .as_ref()
        .map_err(|error| anyhow::anyhow!("invalid Flash Next layouts: {error}"))
}

fn text_shape(key: &str) -> Result<Vec<usize>> {
    let shape = match key {
        "token_embd.weight" | "output.weight" => vec![VOCABULARY, WIDTH],
        "per_layer_token_embd.weight" => vec![88, WIDTH / 4],
        "per_layer_token_embd.scale" => vec![1],
        "attn_qkv.weight" => vec![RECURRENT_WIDTH, WIDTH],
        "attn_qkv_gate.weight" => vec![RECURRENT_WIDTH + WIDTH, WIDTH],
        "attn_gate.weight"
        | "ssm_out.weight"
        | "attn_output.weight"
        | "ffn_gate_shexp.weight"
        | "ffn_up_shexp.weight"
        | "ffn_down_shexp.weight"
        | "indexer.q_proj.weight"
        | "ple_value.weight" => vec![WIDTH, WIDTH],
        "ssm_alpha.weight" | "ssm_beta.weight" => vec![4, WIDTH],
        "ssm_beta_alpha.weight" => vec![8, WIDTH],
        "ssm_a" | "ssm_dt.bias" => vec![4],
        "ssm_conv1d.weight" => vec![RECURRENT_WIDTH, 4],
        "ssm_norm.weight"
        | "attn_k_norm.weight"
        | "attn_q_norm.weight"
        | "indexer.k_norm.weight"
        | "indexer.q_norm.weight" => vec![HEAD_WIDTH],
        "attn_q.weight" => vec![2 * WIDTH, WIDTH],
        "attn_k.weight" | "attn_v.weight" => vec![2 * HEAD_WIDTH, WIDTH],
        "indexer.k_proj.weight" => vec![HEAD_WIDTH, WIDTH],
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight" => {
            vec![EXPERTS, WIDTH, WIDTH]
        }
        "ffn_gate_inp.weight" => vec![EXPERTS, WIDTH],
        "ffn_gate_exps.scale"
        | "ffn_up_exps.scale"
        | "ffn_down_exps.scale"
        | "ffn_gate_exps.input_scale"
        | "ffn_up_exps.input_scale"
        | "ffn_down_exps.input_scale" => vec![EXPERTS],
        "ffn_gate_inp_shexp.weight" => vec![WIDTH],
        "ple_key.weight" => vec![RESIDUAL_WIDTH, WIDTH],
        "ple_conv1d.weight" => vec![RESIDUAL_WIDTH, 4],
        "ple_norm_conv.weight" | "ple_norm_key.weight" | "ple_norm_query.weight" => {
            vec![RESIDUAL_WIDTH]
        }
        key if key.ends_with("hc_norm.weight") || key.ends_with("_norm.weight") => {
            vec![RESIDUAL_WIDTH]
        }
        key if key.ends_with("_down.weight") => vec![WIDTH, RESIDUAL_WIDTH],
        key if key.ends_with("_up.weight") => vec![RESIDUAL_WIDTH, WIDTH],
        key if key.ends_with("_inject.weight") => vec![
            if key.ends_with("_down_inject.weight") {
                WIDTH + 4
            } else {
                4
            },
            RESIDUAL_WIDTH,
        ],
        _ => bail!("unknown Flash Next GGUF tensor {key}"),
    };
    Ok(shape)
}

fn constraint(name: &str, shape: Vec<usize>, encoding: u32) -> Result<GgufTensorConstraint> {
    let encoding = GgmlType::from_code(encoding);
    let (block, _) = encoding.block_and_bytes()?;
    anyhow::ensure!(
        shape
            .last()
            .is_some_and(|width| width.is_multiple_of(block as usize)),
        "published encoding {encoding:?} is not aligned in compact tensor {name}"
    );
    Ok(GgufTensorConstraint::required(
        name,
        shape,
        GgufTypeConstraint::Exact(encoding),
    ))
}

fn write_text(root: &Path, recipe: &str) -> Result<Fixture> {
    write_text_with_overrides(root, recipe, |_| None)
}

fn write_text_with_overrides(
    root: &Path,
    recipe: &str,
    override_values: impl Fn(&GgufTensorConstraint) -> Option<Vec<f32>>,
) -> Result<Fixture> {
    let layouts = layouts()?;
    let profile = layouts
        .profiles
        .get(recipe)
        .context("unknown Flash Next GGUF profile")?;
    let mut encodings = profile.tensors.clone();
    let mut tensors = profile
        .tensors
        .iter()
        .map(|(name, &encoding)| constraint(name, text_shape(name)?, encoding))
        .collect::<Result<Vec<_>>>()?;
    let mut compress = Vec::new();
    let mut recurrent = Vec::new();
    let mut lexical_layer = None;
    for (layer, &pattern) in profile.layers.iter().enumerate() {
        let slots = &layouts.layers[pattern];
        let is_recurrent = slots.contains_key("ssm_a");
        recurrent.push(is_recurrent);
        compress.push(if is_recurrent { 0 } else { 4 });
        if slots.contains_key("ple_key.weight") {
            anyhow::ensure!(lexical_layer.replace(layer as i32).is_none());
        }
        for (slot, &encoding) in slots {
            let name = format!("blk.{layer}.{slot}");
            tensors.push(constraint(&name, text_shape(slot)?, encoding)?);
            encodings.insert(name, encoding);
        }
    }
    let mut metadata = packed_profiles::text_gguf_metadata("qwen4exp", profile.file_type, "qwen2");
    let mut vocab = fixtures::vocabulary();
    for (token, text) in vocab[60..].iter_mut().zip([
        "<|image_pad|>",
        "<|video_pad|>",
        "<|vision_start|>",
        "<|vision_end|>",
    ]) {
        *token = text.into();
    }
    metadata.extend([
        (
            "general.name".into(),
            V::String("Qwen3.8-Flash-Next".into()),
        ),
        (
            "tokenizer.ggml.tokens".into(),
            V::Array(MetadataArray::String(vocab.into_iter().collect())),
        ),
        (
            "tokenizer.chat_template".into(),
            V::String("{{ messages[0].content }}".into()),
        ),
        (
            "qwen4exp.attention.compress_ratios".into(),
            V::Array(MetadataArray::Int32(compress.into())),
        ),
        (
            "qwen4exp.attention.recurrent_layers".into(),
            V::Array(MetadataArray::Bool(recurrent.into())),
        ),
        (
            "qwen4exp.rope.dimension_sections".into(),
            V::Array(MetadataArray::Int32([3, 3, 2, 0].into())),
        ),
        ("qwen4exp.rope.freq_base".into(), V::Float32(10_000_000.0)),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon".into(),
            V::Float32(1e-6),
        ),
        (
            "qwen4exp.ple.layers".into(),
            V::Array(MetadataArray::Int32(
                [lexical_layer.context("missing PLE layer")?].into(),
            )),
        ),
        (
            "qwen4exp.ple.layer_multipliers".into(),
            V::Array(MetadataArray::Int64(
                [0x35ef412191309, -0x57f123a46cf31, 0x25beed990124b].into(),
            )),
        ),
        (
            "qwen4exp.ple.head_offsets".into(),
            V::Array(MetadataArray::Int32([0, 17, 36, 59].into())),
        ),
        (
            "qwen4exp.ple.head_vocab_sizes".into(),
            V::Array(MetadataArray::Int32([17, 19, 23, 29].into())),
        ),
    ]);
    for (field, value) in [
        ("block_count", profile.layers.len()),
        ("context_length", 128),
        ("embedding_length", WIDTH),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", HEAD_WIDTH),
        ("attention.value_length", HEAD_WIDTH),
        ("attention.indexer.head_count", 4),
        ("attention.indexer.key_length", HEAD_WIDTH),
        ("attention.indexer.top_k", 4),
        ("expert_count", EXPERTS),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", WIDTH),
        ("expert_shared_feed_forward_length", WIDTH),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", HEAD_WIDTH),
        ("ssm.group_count", 2),
        ("ssm.time_step_rank", 4),
        ("ssm.inner_size", WIDTH),
        ("rope.dimension_count", 16),
        ("hyper_connection.count", 4),
        ("hyper_connection.low_rank", WIDTH),
        ("ple.ngram_size", 3),
        ("ple.heads_per_ngram", 2),
        ("ple.conv_kernel", 4),
        ("ple.eos_token_id", 2),
        ("ple.image_token_id", 60),
    ] {
        metadata.insert(format!("qwen4exp.{field}"), V::Uint32(value as u32));
    }
    let plan = GgufCheckpointPlan::new(
        "Flash Next generated GGUF",
        tensors,
        vec![],
        CatalogPolicy::strict(),
    )?;
    let first = root.join("flash-next-00001-of-00002.gguf");
    let second = root.join("flash-next-00002-of-00002.gguf");
    fixtures::write_schema_gguf_with_values(
        &first,
        Some(&second),
        &metadata,
        &plan,
        |tensor| GgmlType::from_code(encodings[&tensor.key]),
        |tensor| {
            if let Some(values) = override_values(tensor) {
                Some(values)
            } else if tensor.key.ends_with(".ssm_a") {
                Some(vec![-0.5; 4])
            } else if tensor.key == "per_layer_token_embd.scale" {
                Some(vec![0.375])
            } else if tensor.key.ends_with(".scale") || tensor.key.ends_with(".input_scale") {
                Some(vec![0.25, 0.375, 0.5, 0.625])
            } else {
                None
            }
        },
    )?;
    Ok(Fixture {
        checkpoint: first.clone(),
        reference_checkpoint: first,
        family: "qwen4_exp",
        format: ArtifactFormat::Gguf,
        encoding: Encoding::PublishedTextGguf(&profile.label),
        shards: 2,
        vocabulary: VOCABULARY,
    })
}

pub(super) fn text(root: &Path, recipe: &str) -> Result<Fixture> {
    write_text(root, recipe)
}

#[cfg(feature = "image")]
pub(super) fn projector(root: &Path, recipe: &str) -> Result<Encoding> {
    let (fixture, encoding) = with_projector(root, recipe)?;
    super::multimodal::compare_media(&fixture.checkpoint, fixture.family, true)?;
    Ok(encoding)
}

#[cfg(feature = "image")]
fn with_projector(root: &Path, recipe: &str) -> Result<(Fixture, Encoding)> {
    let backbone = if recipe.contains("-ggml-org-") {
        "flash-next-gguf-ggml-org-q8-0"
    } else {
        "flash-next-gguf-unsloth-bf16"
    };
    let fixture = write_text(root, backbone)?;
    Ok((fixture, write_projector(root, recipe)?))
}

#[cfg(feature = "image")]
fn write_projector(root: &Path, recipe: &str) -> Result<Encoding> {
    let layouts = layouts()?;
    let projector = layouts
        .projectors
        .get(recipe)
        .context("unknown Flash Next projector")?;
    // Keep at least one full Q8_0 block in each rank's row-parallel input.
    let vision_width =
        32 * crate::selected_ring_rank().map_or(1, |rank| rank.tensor_parallel_size());
    let vision_hidden = vision_width * 2;
    let merged_width = vision_width * 4;
    let vision_blocks = crate::selected_ring_rank().map_or(1, |rank| rank.pipeline_parallel_size());
    let mut metadata = BTreeMap::from([
        ("general.architecture".into(), V::String("clip".into())),
        ("general.type".into(), V::String("mmproj".into())),
        (
            "general.name".into(),
            V::String("Qwen3.8-Flash-Next".into()),
        ),
        ("general.file_type".into(), V::Uint32(projector.file_type)),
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
            V::Array(MetadataArray::Bool(vec![false; vision_blocks].into())),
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
        ("projection_dim", WIDTH as u32),
        ("image_size", 8),
        ("image_min_pixels", 16),
        ("image_max_pixels", 256),
        ("patch_size", 2),
        ("embedding_length", u32::try_from(vision_width)?),
        ("feed_forward_length", u32::try_from(vision_hidden)?),
        ("block_count", u32::try_from(vision_blocks)?),
        ("attention.head_count", 4),
        ("spatial_merge_size", 2),
    ] {
        metadata.insert(format!("clip.vision.{field}"), V::Uint32(value));
    }
    let mut tensors = Vec::new();
    let mut encodings = BTreeMap::new();
    for (name, &encoding) in &projector.tensors {
        let shape = match name.as_str() {
            "v.position_embd.weight" => vec![16, vision_width],
            "v.patch_embd.weight" | "v.patch_embd.weight.1" => vec![vision_width, 3, 2, 2],
            "v.blk.0.attn_qkv.weight" => vec![3 * vision_width, vision_width],
            "v.blk.0.attn_qkv.bias" => vec![3 * vision_width],
            "v.blk.0.attn_out.weight" => vec![vision_width, vision_width],
            "v.blk.0.ffn_up.weight" => vec![vision_hidden, vision_width],
            "v.blk.0.ffn_up.bias" => vec![vision_hidden],
            "v.blk.0.ffn_down.weight" => vec![vision_width, vision_hidden],
            "mm.0.weight" => vec![merged_width, merged_width],
            "mm.0.bias" => vec![merged_width],
            "mm.2.weight" => vec![WIDTH, merged_width],
            "mm.2.bias" => vec![WIDTH],
            "v.blk.0.ln1.weight"
            | "v.blk.0.ln2.weight"
            | "v.post_ln.weight"
            | "v.patch_embd.bias"
            | "v.blk.0.attn_out.bias"
            | "v.blk.0.ffn_down.bias"
            | "v.blk.0.ln1.bias"
            | "v.blk.0.ln2.bias"
            | "v.post_ln.bias" => vec![vision_width],
            _ => bail!("unknown Flash Next GGUF projector tensor {name}"),
        };
        if let Some(suffix) = name.strip_prefix("v.blk.0.") {
            for block in 0..vision_blocks {
                let key = format!("v.blk.{block}.{suffix}");
                tensors.push(constraint(&key, shape.clone(), encoding)?);
                encodings.insert(key, encoding);
            }
        } else {
            tensors.push(constraint(name, shape, encoding)?);
            encodings.insert(name.clone(), encoding);
        }
    }
    let plan = GgufCheckpointPlan::new(
        "Flash Next generated projector",
        tensors,
        vec![],
        CatalogPolicy::strict(),
    )?;
    fixtures::write_schema_gguf_shards(
        &root.join("mmproj-flash-next.gguf"),
        None,
        &metadata,
        &plan,
        |tensor| GgmlType::from_code(encodings[&tensor.key]),
    )?;
    Ok(Encoding::PublishedTextGguf(&projector.label))
}

#[cfg(any(feature = "image", all(feature = "mlx", feature = "distributed")))]
fn write_dflash_accepting_target(root: &Path) -> Result<Fixture> {
    write_text_with_overrides(root, "flash-next-gguf-ggml-org-q8-0", |tensor| {
        match tensor.key.as_str() {
            "token_embd.weight" => Some(vec![0.125; VOCABULARY * WIDTH]),
            "output.weight" => {
                // The target and DFlash2 share the vocabulary projection.
                // Give one non-stop row a wide margin to exercise commit.
                let mut values = vec![0.0; VOCABULARY * WIDTH];
                values[7 * WIDTH..8 * WIDTH].fill(0.125);
                Some(values)
            }
            _ => None,
        }
    })
}

pub(super) fn dflash2(root: &Path, encoding: GgmlType) -> Result<()> {
    let target = root.join("flash-next-00001-of-00002.gguf");
    let assistant = root.join("dflash-flash-next.gguf");
    #[cfg(all(feature = "mlx", feature = "distributed"))]
    crate::ring::prepare_shared(root, || write_dflash2(root, encoding, &assistant))?;
    #[cfg(not(all(feature = "mlx", feature = "distributed")))]
    write_dflash2(root, encoding, &assistant)?;

    super::speculative::compare_assistant_request(&target, &assistant, None)?;
    #[cfg(all(feature = "mlx", feature = "distributed"))]
    if encoding == GgmlType::Q8_0
        && crate::selected_ring_rank().is_some_and(|rank| {
            rank.tensor_parallel_size() == 2 && rank.pipeline_parallel_size() == 2
        })
    {
        let accept_root = root.join("accept");
        std::fs::create_dir_all(&accept_root)?;
        crate::ring::prepare_shared(&accept_root, || {
            write_dflash_accepting_target(&accept_root).map(|_| ())
        })?;
        let target = accept_root.join("flash-next-00001-of-00002.gguf");
        let (accepted, _) = super::speculative::compare_assistant_request(&target, &assistant, None)?;
        anyhow::ensure!(accepted > 0, "Ring fixture did not commit a draft token");
    }
    #[cfg(feature = "image")]
    if encoding == GgmlType::Q8_0 {
        let media_root = root.join("vision");
        std::fs::create_dir_all(&media_root)?;
        let generate = || -> Result<()> {
            with_projector(&media_root, "flash-next-projector-ggml-org-q8-0")?;
            std::fs::write(
                media_root.join("chat_template.jinja"),
                "{{ messages[0].content }}",
            )?;
            Ok(())
        };
        #[cfg(all(feature = "mlx", feature = "distributed"))]
        crate::ring::prepare_shared(&media_root, generate)?;
        #[cfg(not(all(feature = "mlx", feature = "distributed")))]
        generate()?;
        let target = media_root.join("flash-next-00001-of-00002.gguf");
        let mut requests = super::multimodal::vision_inputs(8, true)?.into_iter();
        let image = requests.next().context("missing Flash Next image fixture")?;
        let (accepted, drafted) =
            super::speculative::compare_assistant_request(&target, &assistant, Some(&image))?;
        if crate::selected_ring_rank().is_none() {
            anyhow::ensure!(accepted < drafted, "image fixture did not reject a draft token");
            let accept_root = root.join("accept-image");
            std::fs::create_dir_all(&accept_root)?;
            let fixture = write_dflash_accepting_target(&accept_root)?;
            write_projector(&accept_root, "flash-next-projector-ggml-org-q8-0")?;
            std::fs::write(
                accept_root.join("chat_template.jinja"),
                "{{ messages[0].content }}",
            )?;
            let (accepted, _) = super::speculative::compare_assistant_request(
                &fixture.checkpoint,
                &assistant,
                Some(&image),
            )?;
            anyhow::ensure!(accepted > 0, "image fixture did not commit a draft token");
        }
        for media in requests {
            super::speculative::compare_assistant_request(&target, &assistant, Some(&media))?;
        }
    }
    Ok(())
}

fn write_dflash2(root: &Path, encoding: GgmlType, assistant: &Path) -> Result<()> {
    use oi_kit_inference_architectures::muse::assistant::{
        integration::{MuseAssistantConfig, MuseAssistantParameterDefinition},
        spark::{SparkAssistantConfig, SparkAssistantLoadConfig},
    };
    use oi_kit_inference_gguf::{Checkpoint, MetadataStrings};

    write_text(root, "flash-next-gguf-ggml-org-q8-0")?;
    let file_type = match encoding {
        GgmlType::Bf16 => 32,
        GgmlType::Q4_0 => 2,
        GgmlType::Q8_0 => 7,
        _ => bail!("unsupported Flash Next DFlash2 encoding {encoding:?}"),
    };
    let mut metadata = BTreeMap::from([
        ("general.architecture".into(), V::String("dflash".into())),
        ("general.type".into(), V::String("model".into())),
        (
            "general.name".into(),
            V::String("Qwen3.8-Flash-Next".into()),
        ),
        ("general.file_type".into(), V::Uint32(file_type)),
        (
            "general.base_model.0.repo_url".into(),
            V::String("https://huggingface.co/Qwen/Qwen3.8-Flash-Next".into()),
        ),
        (
            "general.tags".into(),
            V::Array(MetadataArray::String(MetadataStrings::from_iter([
                "dflash2",
            ]))),
        ),
        ("dflash.attention.causal".into(), V::Bool(false)),
        ("dflash.rope.freq_base".into(), V::Float32(10000.0)),
        (
            "dflash.attention.layer_norm_rms_epsilon".into(),
            V::Float32(1e-6),
        ),
        (
            "dflash.target_layers".into(),
            V::Array(MetadataArray::Uint32(vec![1, 2, 3])),
        ),
        (
            "dflash.attention.sliding_window_pattern".into(),
            V::Array(MetadataArray::Bool(vec![true; 5])),
        ),
        (
            "dflash.rope.dimension_sections".into(),
            V::Array(MetadataArray::Uint32(vec![16, 0, 0, 0])),
        ),
        ("tokenizer.ggml.mask_token_id".into(), V::Uint32(59)),
    ]);
    for (field, value) in [
        ("block_count", 5),
        ("context_length", 128),
        ("embedding_length", WIDTH as u32),
        ("feed_forward_length", 256),
        ("attention.head_count", 8),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 32),
        ("attention.value_length", 32),
        ("attention.sliding_window", 32),
        ("block_size", 8),
        ("conv_kernel_size", 2),
        ("conv_group_size", 16),
        ("selector_rank", 32),
        ("selector_top_k", 16),
    ] {
        metadata.insert(format!("dflash.{field}"), V::Uint32(value));
    }
    let released = SparkAssistantConfig::from_flash_next_gguf(
        &metadata.clone().into_iter().collect(),
        VOCABULARY,
    )?;
    let config = MuseAssistantConfig::Spark(SparkAssistantLoadConfig::new(released));
    let schema = MuseAssistantParameterDefinition::new(&config)
        .and_then(|definition| definition.gguf_plan())
        .map_err(anyhow::Error::msg)?;
    fixtures::write_schema_gguf(assistant, &metadata, &schema, |tensor| {
        if tensor.shape.len() == 2 {
            encoding
        } else {
            GgmlType::F32
        }
    })?;
    let opened = Checkpoint::open(assistant)?;
    for key in [
        "fc.weight",
        "selector_predecessor.weight",
        "selector_successor.weight",
        "blk.0.attn_conv_proj.weight",
    ] {
        anyhow::ensure!(
            opened.tensors().any(|tensor| {
                let desc = tensor.descriptor();
                desc.name == key && desc.ggml_type == encoding
            }),
            "expected {encoding:?} at {key}"
        );
    }
    Ok(())
}

#[derive(Deserialize)]
struct MtpProfile {
    file_type: u32,
    shared: bool,
    ratio: i64,
    tensors: BTreeMap<String, u32>,
}

pub(super) fn mtp(root: &Path, label: &str) -> Result<()> {
    let profiles: BTreeMap<String, MtpProfile> =
        serde_json::from_str(include_str!("flash_next_gguf_mtp_layouts.json"))?;
    let profile = profiles
        .get(label)
        .context("unknown Flash Next MTP format")?;
    let target_recipe = if label.starts_with("ggml-org-") {
        "flash-next-gguf-ggml-org-q8-0"
    } else {
        "flash-next-gguf-unsloth-bf16"
    };
    let fixture = write_text(root, target_recipe)?;
    let target = oi_kit_inference_gguf::Checkpoint::open(&fixture.checkpoint)?;
    let mut metadata = target.metadata().clone();
    metadata.retain(|name, _| !name.starts_with("split.") && !name.starts_with("tokenizer."));
    let get = |key| format!("qwen4exp.{key}");
    let layers = metadata[&get("block_count")]
        .as_i64()
        .context("missing target layer count")? as usize;
    let mut ratios = metadata[&get("attention.compress_ratios")]
        .as_array()
        .and_then(MetadataArray::to_i64_vec)
        .context("missing target QSA schedule")?;
    ratios.push(profile.ratio);
    let recurrent_key = get("attention.recurrent_layers");
    if label.starts_with("ggml-org-") {
        let Some(V::Array(MetadataArray::Bool(recurrent))) = metadata.get_mut(&recurrent_key)
        else {
            bail!("GGML MTP fixture requires the target recurrent schedule");
        };
        recurrent.push(false);
    } else {
        metadata.remove(&recurrent_key);
    }
    metadata.insert(get("block_count"), V::Uint32(layers as u32 + 1));
    metadata.insert(get("nextn_predict_layers"), V::Uint32(1));
    if profile.shared {
        metadata.insert(get("nextn_shared_target_tensors"), V::Bool(true));
    }
    metadata.insert(
        get("attention.compress_ratios"),
        V::Array(MetadataArray::Int64(ratios.into())),
    );
    metadata.insert("general.file_type".into(), V::Uint32(profile.file_type));
    let prefix = format!("blk.{layers}.");
    let mut weights = Vec::new();
    for (name, &dtype) in &profile.tensors {
        let shape = match name.as_str() {
            "nextn.eh_proj.weight" => vec![WIDTH, 2 * WIDTH],
            "nextn.enorm.weight" => vec![WIDTH],
            "nextn.hnorm.weight" | "nextn.hc_head_norm.weight" => vec![RESIDUAL_WIDTH],
            "nextn.hc_head_down.weight" => vec![WIDTH, RESIDUAL_WIDTH],
            "nextn.hc_head_up.weight" => vec![RESIDUAL_WIDTH, WIDTH],
            "ffn_gate_inp_shexp.weight" => vec![1, WIDTH],
            other => text_shape(other)?,
        };
        let key = match name.as_str() {
            "token_embd.weight" | "output.weight" => name.clone(),
            _ => format!("{prefix}{name}"),
        };
        weights.push(constraint(&key, shape, dtype)?);
    }
    let schema = GgufCheckpointPlan::new(
        "Flash Next MTP fixture",
        weights,
        vec![],
        CatalogPolicy::strict(),
    )?;
    let path = root.join(format!("mtp-Qwen3.8-Flash-Next-{label}.gguf"));
    fixtures::write_schema_gguf(&path, &metadata, &schema, |slot| {
        GgmlType::from_code(profile.tensors[slot.key.strip_prefix(&prefix).unwrap_or(&slot.key)])
    })?;
    super::speculative::compare_prediction_source(&fixture.checkpoint, &path, 1)
}
