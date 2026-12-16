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
    let mut plan = hybrid::gguf_plan(&parsed.text).map_err(anyhow::Error::msg)?;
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
    multimodal::compare_media(&target, "qwen3_5", true)?;
    if !profile.tail.is_empty() {
        ensure!(!profile.moe && profile.tail.len() == 1 && profile.layers.len() == 4);
        let view = root.join("prediction-view");
        prediction_view(&target, &view)?;
        super::speculative::compare_embedded_view(&view, &target)?;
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

/// Native GGUF target admission leaves the published NextN block opaque.
/// Bind the compact dense layout (three linear blocks, one full block, one
/// prediction block) through the supported SafeTensors MTP reader. All five
/// blocks come from the encoded file. No reference scores or publisher
/// translations participate in constructing this view.
fn prediction_view(source: &Path, view: &Path) -> Result<()> {
    let checkpoint = oi_kit_inference_gguf::Checkpoint::open(source)?;
    let mut reader = checkpoint.materializer();
    let mut weights = Vec::new();
    let mut add = |name: String, shape: Vec<usize>, values: &[f32]| {
        weights.push(fixtures::SafeTensor {
            name,
            dtype: safetensors::Dtype::F32,
            shape,
            bytes: values.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    for tensor in checkpoint.tensors() {
        let d = tensor.descriptor();
        let name = d.name.as_str();
        let mut shape = d
            .row_major_shape()
            .into_iter()
            .map(usize::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let mut values = fixtures::decode_gguf_tensor(&mut reader, name)?;
        let (prefix, field) = match name.strip_prefix("blk.") {
            None => ("model.".to_owned(), name),
            Some(s) => {
                let (layer, field) = s.split_once('.').context("missing Qwen layer index")?;
                let prefix = match layer {
                    "0" | "1" | "2" | "3" => format!("model.layers.{layer}."),
                    "4" if field.starts_with("nextn.") => "mtp.".to_owned(),
                    "4" => "mtp.layers.0.".to_owned(),
                    _ => anyhow::bail!("unexpected Qwen layer {layer}"),
                };
                (prefix, field)
            }
        };
        // The dense target has equal SSM key/value head counts. There is
        // no value-head shuffle, only the two row-wise concatenations.
        let key = match field {
            "token_embd.weight" => "embed_tokens.weight",
            "output_norm.weight" | "nextn.shared_head_norm.weight" => "norm.weight",
            "attn_norm.weight" => "input_layernorm.weight",
            "post_attention_norm.weight" => "post_attention_layernorm.weight",
            "attn_q.weight" => "self_attn.q_proj.weight",
            "attn_k.weight" => "self_attn.k_proj.weight",
            "attn_v.weight" => "self_attn.v_proj.weight",
            "attn_q_norm.weight" => "self_attn.q_norm.weight",
            "attn_k_norm.weight" => "self_attn.k_norm.weight",
            "attn_output.weight" => "self_attn.o_proj.weight",
            "ffn_gate.weight" => "mlp.gate_proj.weight",
            "ffn_down.weight" => "mlp.down_proj.weight",
            "ffn_up.weight" => "mlp.up_proj.weight",
            "ssm_norm.weight" => "linear_attn.norm.weight",
            "ssm_out.weight" => "linear_attn.out_proj.weight",
            "ssm_dt.bias" => "linear_attn.dt_bias",
            "ssm_a" => {
                ensure!(values.iter().all(|v| *v < 0.0), "invalid decay");
                values.iter_mut().for_each(|v| *v = (-*v).ln());
                "linear_attn.A_log"
            }
            "ssm_conv1d.weight" => {
                shape.insert(1, 1);
                "linear_attn.conv1d.weight"
            }
            "attn_qkv_gate.weight" | "ssm_beta_alpha.weight" => {
                let (first, second, n) = if field == "attn_qkv_gate.weight" {
                    ("qkv", "z", 768)
                } else {
                    ("b", "a", 2)
                };
                let (lhs, rhs) = values.split_at(n * shape[1]);
                for (component, rows, data) in [(first, n, lhs), (second, shape[0] - n, rhs)] {
                    add(
                        format!("{prefix}linear_attn.in_proj_{component}.weight"),
                        vec![rows, shape[1]],
                        data,
                    );
                }
                continue;
            }
            "nextn.eh_proj.weight" => "fc.weight",
            "nextn.enorm.weight" => "pre_fc_norm_embedding.weight",
            "nextn.hnorm.weight" => "pre_fc_norm_hidden.weight",
            _ => anyhow::bail!("unmapped Qwen prediction view tensor {name}"),
        };
        if field != "ssm_norm.weight" && field.ends_with("norm.weight") {
            values.iter_mut().for_each(|v| *v -= 1.0);
        }
        add(prefix + key, shape, &values);
    }
    let config = serde_json::json!({
        "model_type":"qwen3_5_text", "vocab_size":64, "hidden_size":256, "intermediate_size":256,
        "num_hidden_layers":4, "num_attention_heads":4, "num_key_value_heads":2, "head_dim":64,
        "rms_norm_eps":1e-6, "max_position_embeddings":128, "tie_word_embeddings":true,
        "bos_token_id":1, "eos_token_id":2, "attn_output_gate":true,
        "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
        "linear_conv_kernel_dim":4, "linear_key_head_dim":128, "linear_value_head_dim":128,
        "linear_num_key_heads":2, "linear_num_value_heads":2, "mtp_num_hidden_layers":1,
        "rope_parameters":{"rope_type":"default", "rope_theta":10000000.0,
                            "partial_rotary_factor":0.25, "mrope_interleaved":true, "mrope_section":[6,5,5]}
    });
    fixtures::write_safetensors(view, &config, 1, false, &weights)
}
