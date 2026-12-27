use super::{
    fixtures::{dense_values, write_safetensors, SafeTensor},
    Encoding, Fixture,
};
use anyhow::{ensure, Context, Result};
use half::bf16;
use oi_kit_inference_architectures::configuration::{resolve_model_config, ModelKind};
use oi_kit_inference_checkpoint::StoredDtype;
use oi_kit_inference_core::ArtifactFormat;
use oi_kit_inference_gguf::{GgmlType, MetadataArray, MetadataValue as V};
use safetensors::Dtype;
use std::{collections::BTreeMap, path::Path};

pub(super) fn gpt_oss(root: &Path) -> Result<Fixture> {
    let path = root.join("gpt-oss");
    let config = serde_json::json!({
        "model_type": "gpt_oss", "architectures": ["GptOssForCausalLM"],
        "vocab_size": 64, "hidden_size": 64, "intermediate_size": 64,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 16, "rms_norm_eps": 1e-5, "sliding_window": 4,
        "max_position_embeddings": 128, "num_local_experts": 4, "num_experts_per_tok": 2,
        "layer_types": ["sliding_attention", "full_attention"],
        "quantization_config": {"quant_method": "mxfp4"}, "bos_token_id": 1, "eos_token_id": 2
    });
    let resolved = resolve_model_config(&config)?;
    let plan = resolved.architecture.checkpoint();
    ensure!(
        plan.layout_groups.is_empty(),
        "unexpected GPT-OSS layout alternatives"
    );
    let tensors = plan
        .common_tensors
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            let len = entry.shape.iter().product();
            let (dtype, bytes) = if entry.key.ends_with("_blocks") {
                ensure!(
                    entry.dtype.accepts(&StoredDtype::U8),
                    "invalid MXFP4 block storage"
                );
                let bytes = (0..len)
                    .map(|offset| {
                        let low = 1 + (offset * 13 + index) % 7;
                        let high = 9 + (offset * 7 + offset / 3 + index) % 7;
                        (low | (high << 4)) as u8
                    })
                    .collect();
                (Dtype::U8, bytes)
            } else if entry.key.ends_with("_scales") {
                ensure!(
                    entry.dtype.accepts(&StoredDtype::U8),
                    "invalid MXFP4 scale storage"
                );
                (
                    Dtype::U8,
                    (0..len)
                        .map(|offset| 119 + ((offset + index) % 3) as u8)
                        .collect(),
                )
            } else {
                ensure!(
                    entry.dtype.accepts(&StoredDtype::BF16),
                    "invalid dense GPT-OSS storage"
                );
                let bytes = dense_values(&entry.key, &entry.shape, 64, index)
                    .into_iter()
                    .flat_map(|value| bf16::from_f32(value).to_le_bytes())
                    .collect();
                (Dtype::BF16, bytes)
            };
            Ok(SafeTensor {
                name: entry.key.clone(),
                shape: entry.shape.clone(),
                dtype,
                bytes,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    write_safetensors(&path, &config, 2, true, &tensors)?;
    Ok(Fixture {
        checkpoint: path.clone(),
        reference_checkpoint: path,
        format: ArtifactFormat::SafeTensors,
        encoding: Encoding::MxFp4,
        family: "gpt_oss",
        vocabulary: 64,
        shards: 2,
    })
}

pub(super) fn gpt_oss_gguf(root: &Path) -> Result<Fixture> {
    use oi_kit_inference_architectures::gpt_oss;

    let mut metadata = text_gguf_metadata("gpt-oss", 38, "gpt-4o");
    for (field, value) in [
        ("embedding_length", 64),
        ("expert_feed_forward_length", 64),
        ("block_count", 2),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.sliding_window", 4),
        ("context_length", 128),
        ("vocab_size", 64),
        ("expert_count", 4),
        ("expert_used_count", 2),
    ] {
        metadata.insert(format!("gpt-oss.{field}"), V::Uint32(value));
    }
    metadata.insert(
        "gpt-oss.attention.layer_norm_rms_epsilon".into(),
        V::Float32(1e-5),
    );
    let args = gpt_oss::model_args_from_gguf_catalog(&metadata.clone().into_iter().collect())?;
    let declaration = gpt_oss::Declaration::new(args)?;
    let plan = gpt_oss::gguf_plan(&declaration).map_err(anyhow::Error::msg)?;
    let checkpoint = root.join("gpt-oss.gguf");
    super::fixtures::write_schema_gguf(&checkpoint, &metadata, &plan, |tensor| {
        let key = tensor.key.as_str();
        if key.ends_with("_exps.weight") {
            GgmlType::MxFp4
        } else if key == "token_embd.weight"
            || key == "output.weight"
            || [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
            ]
            .iter()
            .any(|suffix| key.ends_with(suffix))
        {
            GgmlType::Q8_0
        } else {
            GgmlType::F32
        }
    })?;
    Ok(Fixture {
        reference_checkpoint: checkpoint.clone(),
        checkpoint,
        format: ArtifactFormat::Gguf,
        encoding: Encoding::GptOssGguf,
        family: "gpt_oss",
        vocabulary: 64,
        shards: 1,
    })
}

pub(super) fn text_gguf_metadata(
    architecture: &str,
    file_type: u32,
    tokenizer: &str,
) -> BTreeMap<String, V> {
    BTreeMap::from([
        (
            "general.architecture".into(),
            V::String(architecture.into()),
        ),
        ("general.file_type".into(), V::Uint32(file_type)),
        ("tokenizer.ggml.model".into(), V::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), V::String(tokenizer.into())),
        (
            "tokenizer.ggml.tokens".into(),
            V::Array(MetadataArray::String(
                super::fixtures::vocabulary().into_iter().collect(),
            )),
        ),
        (
            "tokenizer.ggml.merges".into(),
            V::Array(MetadataArray::String([].into())),
        ),
        ("tokenizer.ggml.bos_token_id".into(), V::Uint32(1)),
        ("tokenizer.ggml.eos_token_id".into(), V::Uint32(2)),
    ])
}

#[derive(serde::Deserialize)]
struct TextGgufProfile {
    label: String,
    file_type: u32,
    globals: BTreeMap<String, u32>,
    layers: Vec<usize>,
    #[serde(default)]
    moe: bool,
    #[serde(default)]
    yarn: bool,
    #[serde(default)]
    dense_layers: usize,
    #[serde(default)]
    split: bool,
}

#[derive(serde::Deserialize)]
struct TextGgufLayouts {
    layers: Vec<BTreeMap<String, u32>>,
    profiles: BTreeMap<String, TextGgufProfile>,
}

static TEXT_GGUF_LAYOUTS: std::sync::LazyLock<Result<TextGgufLayouts, serde_json::Error>> =
    std::sync::LazyLock::new(|| serde_json::from_str(include_str!("text_gguf_layouts.json")));

static QWEN_GGUF_LAYOUTS: std::sync::LazyLock<Result<TextGgufLayouts, serde_json::Error>> =
    std::sync::LazyLock::new(|| serde_json::from_str(include_str!("qwen_gguf_layouts.json")));

static DEEPSEEK_V3_GGUF_LAYOUTS: std::sync::LazyLock<Result<TextGgufLayouts, serde_json::Error>> =
    std::sync::LazyLock::new(|| {
        serde_json::from_str(include_str!("deepseek_v3_gguf_layouts.json"))
    });

static MISTRAL_MOE_GGUF_LAYOUTS: std::sync::LazyLock<Result<TextGgufLayouts, serde_json::Error>> =
    std::sync::LazyLock::new(|| {
        serde_json::from_str(include_str!("mistral_moe_gguf_layouts.json"))
    });

static GLM_47_FLASH_GGUF_LAYOUTS: std::sync::LazyLock<Result<TextGgufLayouts, serde_json::Error>> =
    std::sync::LazyLock::new(|| {
        serde_json::from_str(include_str!("glm_47_flash_gguf_layouts.json"))
    });

static NEMOTRON_GGUF_LAYOUTS: std::sync::LazyLock<Result<TextGgufLayouts, serde_json::Error>> =
    std::sync::LazyLock::new(|| serde_json::from_str(include_str!("nemotron_gguf_layouts.json")));

fn published_encodings(
    layouts: &TextGgufLayouts,
    profile: &TextGgufProfile,
) -> Result<BTreeMap<String, u32>> {
    let mut encodings = profile.globals.clone();
    for (index, &layer) in profile.layers.iter().enumerate() {
        let tensors = layouts
            .layers
            .get(layer)
            .ok_or_else(|| anyhow::anyhow!("unknown published GGUF layer {layer}"))?;
        encodings.extend(
            tensors
                .iter()
                .map(|(key, ty)| (format!("blk.{index}.{key}"), *ty)),
        );
    }
    Ok(encodings)
}

pub(super) fn apply_published_encodings(
    recipe: &str,
    plan: &mut oi_kit_inference_checkpoint::schema::GgufCheckpointPlan,
    encodings: &BTreeMap<String, u32>,
) -> Result<()> {
    plan.common_tensors.retain(|tensor| {
        tensor.requirement == oi_kit_inference_checkpoint::schema::TensorRequirement::Required
            || encodings.contains_key(&tensor.key)
    });
    ensure!(
        plan.common_tensors.len() == encodings.len(),
        "published {recipe} tensor count differs from the fixture plan"
    );
    for tensor in &mut plan.common_tensors {
        let key = std::iter::once(&tensor.key)
            .chain(&tensor.aliases)
            .find(|key| encodings.contains_key(*key))
            .ok_or_else(|| anyhow::anyhow!("published {recipe} layout has no {}", tensor.key))?;
        let kind = GgmlType::from_code(encodings[key]);
        let (block, _) = kind.block_and_bytes()?;
        ensure!(
            tensor.encoding.accepts(kind)
                && (block == 1
                    || tensor
                        .shape
                        .last()
                        .is_some_and(|axis| axis.is_multiple_of(block as usize))),
            "published {recipe} tensor {} cannot retain {kind:?}",
            tensor.key
        );
        tensor.key = key.clone();
    }
    Ok(())
}

pub(super) struct QwenVlGgufProfile {
    pub(super) label: &'static str,
    pub(super) file_type: u32,
    pub(super) layer_count: usize,
    pub(super) encodings: BTreeMap<String, u32>,
}

pub(super) fn qwen_vl_gguf_profile(recipe: &str) -> Result<QwenVlGgufProfile> {
    let layouts = QWEN_GGUF_LAYOUTS
        .as_ref()
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let profile = layouts
        .profiles
        .get(recipe)
        .ok_or_else(|| anyhow::anyhow!("unknown Qwen VL GGUF profile {recipe}"))?;
    Ok(QwenVlGgufProfile {
        label: &profile.label,
        file_type: profile.file_type,
        layer_count: profile.layers.len(),
        encodings: published_encodings(layouts, profile)?,
    })
}

pub(super) fn published_text_gguf(root: &Path, recipe: &str) -> Result<Option<Fixture>> {
    use oi_kit_inference_architectures::{decoder::DecoderDeclaration, gpt_oss, llama, qwen};

    if [
        "deepseek-v3-gguf-",
        "glm-47-flash-gguf-",
        "mistral-small4-gguf-",
        "mistral-large3-gguf-",
    ]
    .iter()
    .any(|prefix| recipe.starts_with(prefix))
    {
        return mla_moe_published_gguf(root, recipe).map(Some);
    }
    if recipe.starts_with("nemotron-h-gguf-") {
        return nemotron_published_gguf(root, recipe).map(Some);
    }
    let qwen = recipe.starts_with("qwen3-unsloth-");
    let layouts = if qwen {
        &QWEN_GGUF_LAYOUTS
    } else if recipe.starts_with("gpt-oss-unsloth-gguf-")
        || recipe.starts_with("phi4-unsloth-gguf-")
    {
        &TEXT_GGUF_LAYOUTS
    } else {
        return Ok(None);
    }
    .as_ref()
    .map_err(|error| anyhow::anyhow!("{error}"))?;
    let Some(profile) = layouts.profiles.get(recipe) else {
        return Ok(None);
    };
    let gpt = recipe.starts_with("gpt-oss-");
    let (architecture, tokenizer, family) = if gpt {
        ("gpt-oss", "gpt-4o", "gpt_oss")
    } else if qwen {
        (
            if profile.moe { "qwen3moe" } else { "qwen3" },
            "qwen2",
            "qwen3",
        )
    } else {
        ("llama", "dbrx", "llama")
    };
    let mut metadata = text_gguf_metadata(architecture, profile.file_type, tokenizer);
    for (field, value) in [
        ("embedding_length", 256),
        ("feed_forward_length", 256),
        ("block_count", profile.layers.len() as u32),
        ("attention.head_count", if gpt { 8 } else { 4 }),
        ("attention.head_count_kv", if gpt { 2 } else { 1 }),
        ("attention.key_length", 64),
        ("context_length", 128),
        ("vocab_size", 64),
    ] {
        metadata.insert(format!("{architecture}.{field}"), V::Uint32(value));
    }
    metadata.insert(
        format!("{architecture}.attention.layer_norm_rms_epsilon"),
        V::Float32(1e-5),
    );
    let encodings = published_encodings(layouts, profile)?;
    let mut plan = if gpt {
        metadata.insert("gpt-oss.attention.sliding_window".into(), V::Uint32(4));
        metadata.insert("gpt-oss.expert_feed_forward_length".into(), V::Uint32(256));
        metadata.insert("gpt-oss.expert_count".into(), V::Uint32(4));
        metadata.insert("gpt-oss.expert_used_count".into(), V::Uint32(2));
        let args = gpt_oss::model_args_from_gguf_catalog(&metadata.clone().into_iter().collect())?;
        gpt_oss::gguf_plan(&gpt_oss::Declaration::new(args)?)
    } else if qwen {
        metadata.insert(
            format!("{architecture}.rope.freq_base"),
            V::Float32(1_000_000.0),
        );
        if profile.moe {
            metadata.insert("qwen3moe.expert_feed_forward_length".into(), V::Uint32(256));
            metadata.insert("qwen3moe.expert_count".into(), V::Uint32(4));
            metadata.insert("qwen3moe.expert_used_count".into(), V::Uint32(2));
        }
        if profile.yarn {
            metadata.insert(
                "qwen3moe.rope.scaling.type".into(),
                V::String("yarn".into()),
            );
            metadata.insert("qwen3moe.rope.scaling.factor".into(), V::Float32(4.0));
            metadata.insert(
                "qwen3moe.rope.scaling.original_context_length".into(),
                V::Uint32(32),
            );
        }
        let keys = encodings
            .keys()
            .cloned()
            .collect::<std::collections::BTreeSet<_>>();
        let args =
            qwen::model_args_from_gguf_catalog(&keys, &metadata.clone().into_iter().collect())?;
        qwen::gguf_plan(&qwen::Declaration::new(args)?)
    } else {
        // The GGUF architecture describes the split Llama storage layout.
        // Preserve the publisher identity for reconstructing the fused model.
        metadata.insert("general.basename".into(), V::String("Phi-4".into()));
        metadata.insert("llama.rope.freq_base".into(), V::Float32(250_000.0));
        metadata.insert("llama.rope.dimension_count".into(), V::Uint32(64));
        let keys = encodings
            .keys()
            .cloned()
            .collect::<std::collections::BTreeSet<_>>();
        let args =
            llama::model_args_from_gguf_catalog(&keys, &metadata.clone().into_iter().collect())?;
        llama::gguf_plan(&args, &DecoderDeclaration::new(&args)?)
    }
    .map_err(anyhow::Error::msg)?;
    apply_published_encodings(recipe, &mut plan, &encodings)?;
    let (checkpoint, second) = if profile.split {
        (
            root.join(format!("{recipe}-00001-of-00002.gguf")),
            Some(root.join(format!("{recipe}-00002-of-00002.gguf"))),
        )
    } else {
        (root.join(format!("{recipe}.gguf")), None)
    };
    super::fixtures::write_schema_gguf_shards(
        &checkpoint,
        second.as_deref(),
        &metadata,
        &plan,
        |tensor| GgmlType::from_code(encodings[&tensor.key]),
    )?;
    Ok(Some(Fixture {
        reference_checkpoint: checkpoint.clone(),
        checkpoint,
        format: ArtifactFormat::Gguf,
        encoding: Encoding::PublishedTextGguf(&profile.label),
        family,
        vocabulary: 64,
        shards: if second.is_some() { 2 } else { 1 },
    }))
}

fn mla_moe_published_gguf(root: &Path, recipe: &str) -> Result<Fixture> {
    use oi_kit_inference_architectures::{
        latent_moe::checkpoint::mla_moe_gguf_plan, parse_mla_moe_gguf,
    };

    let glm = recipe.starts_with("glm-47-flash-");
    let small = recipe.starts_with("mistral-small4-");
    let mistral = small || recipe.starts_with("mistral-large3-");
    let layouts = if mistral {
        &MISTRAL_MOE_GGUF_LAYOUTS
    } else if glm {
        &GLM_47_FLASH_GGUF_LAYOUTS
    } else {
        &DEEPSEEK_V3_GGUF_LAYOUTS
    }
    .as_ref()
    .map_err(|error| anyhow::anyhow!("{error}"))?;
    let profile = layouts
        .profiles
        .get(recipe)
        .ok_or_else(|| anyhow::anyhow!("unknown MLA MoE profile {recipe}"))?;
    let encodings = published_encodings(layouts, profile)?;
    let names = encodings
        .keys()
        .cloned()
        .collect::<std::collections::BTreeSet<_>>();
    let split_mla = names.contains("blk.0.attn_k_b.weight");
    let (family, tokenizer) = if mistral {
        ("mistral3", "tekken")
    } else if glm {
        ("glm4_moe_lite", "glm4")
    } else {
        ("deepseek_v3", "deepseek-v3")
    };
    let architecture = if small { "mistral4" } else { "deepseek2" };
    let mut metadata = text_gguf_metadata(architecture, profile.file_type, tokenizer);
    let rotary_width = if glm || mistral { 64 } else { 32 };
    let vocabulary = if mistral { 131072 } else { 64 };
    if mistral {
        let name = if small {
            "Mistral Small 4"
        } else {
            "Mistral Large 3"
        };
        metadata.insert("general.name".into(), V::String(name.into()));
        let mut tokens: Vec<String> = (0..vocabulary).map(|i| format!("t{i}")).collect();
        super::fixtures::mistral_controls(&mut tokens);
        metadata.insert(
            "tokenizer.ggml.tokens".into(),
            V::Array(MetadataArray::String(tokens.into_iter().collect())),
        );
    }
    let reap = recipe.contains("-reap-");
    if glm {
        let name = if reap {
            "GLM 4.7 Flash REAP 23B A3B"
        } else {
            "GLM 4.7 Flash"
        };
        metadata.insert("general.name".into(), V::String(name.into()));
        if !recipe.contains("-ggml-org-") {
            metadata.insert("general.basename".into(), V::String(name.into()));
        }
    }
    // Each tensor rank owns complete 256-value K blocks.
    let feed_forward = if mistral { 512 } else { 256 };
    let yarn_factor = if small {
        128
    } else if mistral {
        36
    } else {
        40
    };
    let original_context = 16;
    for (field, value) in [
        ("embedding_length", 256),
        ("vocab_size", vocabulary),
        ("feed_forward_length", feed_forward),
        ("block_count", profile.layers.len() as u32),
        (
            "leading_dense_block_count",
            if glm { 1 } else { profile.dense_layers as u32 },
        ),
        ("context_length", original_context * yarn_factor),
        ("attention.head_count", 2),
        ("attention.head_count_kv", if split_mla { 1 } else { 2 }),
        ("attention.q_lora_rank", 256),
        ("attention.kv_lora_rank", 512),
        (
            "attention.key_length",
            if split_mla { 512 } else { 256 } + rotary_width,
        ),
        ("attention.value_length", if split_mla { 512 } else { 256 }),
        ("rope.dimension_count", rotary_width),
        (
            "expert_count",
            if mistral || (glm && !reap) { 8 } else { 4 },
        ),
        ("expert_used_count", if glm || mistral { 4 } else { 2 }),
        ("expert_shared_count", 1),
        ("expert_feed_forward_length", feed_forward),
        ("expert_gating_func", if mistral { 1 } else { 2 }),
    ] {
        metadata.insert(format!("{architecture}.{field}"), V::Uint32(value));
    }
    if split_mla {
        metadata.insert(
            format!("{architecture}.attention.key_length_mla"),
            V::Uint32(256 + rotary_width),
        );
        metadata.insert(
            format!("{architecture}.attention.value_length_mla"),
            V::Uint32(256),
        );
    }
    metadata.insert(
        format!("{architecture}.attention.layer_norm_rms_epsilon"),
        V::Float32(if glm { 1e-5 } else { 1e-6 }),
    );
    metadata.insert(
        format!("{architecture}.rope.freq_base"),
        V::Float32(if glm { 1_000_000.0 } else { 10_000.0 }),
    );
    if !glm {
        metadata.insert(
            format!("{architecture}.rope.scaling.original_context_length"),
            V::Uint32(original_context),
        );
        metadata.insert(
            format!("{architecture}.rope.scaling.type"),
            V::String("yarn".into()),
        );
        metadata.insert(
            format!("{architecture}.rope.scaling.factor"),
            V::Float32(yarn_factor as f32),
        );
        metadata.insert(
            format!("{architecture}.rope.scaling.yarn_log_multiplier"),
            V::Float32(0.1),
        );
    }
    metadata.insert(
        format!("{architecture}.expert_weights_scale"),
        V::Float32(if mistral {
            1.0
        } else if glm {
            1.8
        } else {
            2.5
        }),
    );
    metadata.insert(format!("{architecture}.expert_weights_norm"), V::Bool(true));
    let args = parse_mla_moe_gguf(&names, &metadata.clone().into_iter().collect())?;
    let mut schema = mla_moe_gguf_plan(&args).map_err(anyhow::Error::msg)?;
    for group in std::mem::take(&mut schema.layout_groups) {
        let variant = group
            .variants
            .into_iter()
            .find(|v| v.id == if split_mla { "split" } else { "fused" })
            .context("missing generated MLA KV layout")?;
        schema.common_tensors.extend(variant.tensors);
    }
    apply_published_encodings(recipe, &mut schema, &encodings)?;
    let (checkpoint, second) = if !glm || profile.split {
        (
            root.join(format!("{recipe}-00001-of-00002.gguf")),
            Some(root.join(format!("{recipe}-00002-of-00002.gguf"))),
        )
    } else {
        (root.join(format!("{recipe}.gguf")), None)
    };
    super::fixtures::write_schema_gguf_shards(
        &checkpoint,
        second.as_deref(),
        &metadata,
        &schema,
        |tensor| GgmlType::from_code(encodings[&tensor.key]),
    )?;
    Ok(Fixture {
        reference_checkpoint: checkpoint.clone(),
        checkpoint,
        format: ArtifactFormat::Gguf,
        encoding: Encoding::PublishedTextGguf(&profile.label),
        family,
        vocabulary: vocabulary as usize,
        shards: if second.is_some() { 2 } else { 1 },
    })
}

pub(super) fn nemotron_mlx(root: &Path, recipe: &str) -> Result<Fixture> {
    use oi_kit_inference_checkpoint::AffineQuantization;
    use serde_json::json;

    let (bits, optiq, moe) = match recipe {
        "nemotron-h-mlx-affine4" => (4, false, false),
        "nemotron-h-mlx-affine6" => (6, false, false),
        "nemotron-h-mlx-affine8" => (8, false, false),
        "nemotron-h-mlx-optiq4" => (4, true, false),
        "nemotron-h-moe-mlx-optiq4" => (4, true, true),
        _ => anyhow::bail!("unknown Nemotron MLX recipe {recipe}"),
    };
    let mut quantization = json!({"group_size": 64, "bits": bits, "mode": "affine"});
    let pattern = if moe {
        "ME*E"
    } else if optiq {
        "M--***"
    } else {
        "M-*"
    };
    if optiq {
        // Include each physical bit-width pattern from the corresponding pinned release.
        let mamba = [
            ("mixer.in_proj", if moe { 8 } else { 4 }),
            ("mixer.out_proj", 8),
        ];
        let routed = [
            ("mixer.switch_mlp.fc1", 8),
            ("mixer.switch_mlp.fc2", 8),
            ("mixer.shared_experts.up_proj", 8),
            ("mixer.shared_experts.down_proj", 8),
        ];
        let narrow_experts = [
            ("mixer.switch_mlp.fc1", 4),
            ("mixer.switch_mlp.fc2", 4),
            ("mixer.shared_experts.up_proj", 8),
            ("mixer.shared_experts.down_proj", 8),
        ];
        let up = [("mixer.up_proj", 8), ("mixer.down_proj", 4)];
        let down = [("mixer.up_proj", 4), ("mixer.down_proj", 8)];
        let attention = |k, v, o| {
            [
                ("mixer.q_proj", 8),
                ("mixer.k_proj", k),
                ("mixer.v_proj", v),
                ("mixer.o_proj", o),
            ]
        };
        let all_attention = attention(8, 8, 8);
        let out_attention = attention(4, 4, 8);
        let value_attention = attention(4, 8, 4);
        let key_attention = attention(8, 4, 4);
        let layers: &[&[(&str, i32)]] = if moe {
            &[&mamba, &routed, &all_attention, &narrow_experts]
        } else {
            &[
                &mamba,
                &down,
                &up,
                &out_attention,
                &value_attention,
                &key_attention,
            ]
        };
        quantization["backbone.embeddings"] = json!({"group_size": 64, "bits": 8});
        quantization["lm_head"] = json!({"group_size": 64, "bits": if moe { 8 } else { 4 }});
        for (index, modules) in layers.iter().enumerate() {
            for (name, bits) in *modules {
                quantization[format!("backbone.layers.{index}.{name}")] =
                    json!({"group_size": 64, "bits": bits});
            }
        }
    }
    let config = json!({
        "model_type": "nemotron_h", "vocab_size": 64, "hidden_size": 64,
        "intermediate_size": 128, "num_hidden_layers": pattern.len(),
        "hybrid_override_pattern": pattern, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 16, "ssm_state_size": 4,
        "mamba_num_heads": 4, "mamba_head_dim": 32, "n_groups": 1,
        "conv_kernel": 4, "expand": 2, "chunk_size": 4, "use_conv_bias": true,
        "n_routed_experts": 4, "num_experts_per_tok": 2, "n_shared_experts": 1,
        "moe_intermediate_size": 64, "moe_shared_expert_intermediate_size": 64,
        "routed_scaling_factor": 2.5, "tie_word_embeddings": false, "torch_dtype": "bfloat16",
        "max_position_embeddings": 128, "bos_token_id": 1, "eos_token_id": 2,
        "quantization": quantization, "quantization_config": quantization
    });
    let resolved = resolve_model_config(&config)?;
    let plan = resolved.architecture.checkpoint();
    let mut inputs = plan.common_tensors.iter().collect::<Vec<_>>();
    for group in &plan.layout_groups {
        let variant = group
            .variants
            .iter()
            .find(|variant| variant.id == "mlx switch")
            .context("missing Nemotron MLX expert layout")?;
        inputs.extend(&variant.tensors);
    }
    let formats = inputs
        .iter()
        .filter_map(|input| {
            input
                .linear_format
                .and_then(|format| format.weight_quantization())
                .map(|format| (input.key.as_str(), format))
        })
        .collect::<BTreeMap<_, _>>();
    let weights = inputs
        .iter()
        .enumerate()
        .map(|(index, input)| {
            let format = input
                .linear_format
                .and_then(|format| format.weight_quantization())
                .or_else(|| {
                    [".scales", ".biases"].iter().find_map(|suffix| {
                        input.key.strip_suffix(suffix).and_then(|prefix| {
                            formats.get(format!("{prefix}.weight").as_str()).copied()
                        })
                    })
                })
                .unwrap_or(AffineQuantization::new(64, bits)?.into());
            let shape = input
                .alternate_shapes
                .first()
                .unwrap_or(&input.shape)
                .clone();
            let (dtype, bytes) = super::fixtures::mlx_fixture_bytes(input, format, index)
                .unwrap_or_else(|| {
                    let values = dense_values(&input.key, &shape, 64, index);
                    if moe
                        && (input.key.ends_with(".A_log")
                            || input.key.ends_with(".e_score_correction_bias"))
                    {
                        (
                            Dtype::F32,
                            values.into_iter().flat_map(f32::to_le_bytes).collect(),
                        )
                    } else {
                        (
                            Dtype::BF16,
                            values
                                .into_iter()
                                .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                                .collect(),
                        )
                    }
                });
            Ok(SafeTensor {
                name: input.key.clone(),
                shape,
                dtype,
                bytes,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let checkpoint = root.join(recipe);
    write_safetensors(&checkpoint, &config, 2, true, &weights)?;
    Ok(Fixture {
        reference_checkpoint: checkpoint.clone(),
        checkpoint,
        format: ArtifactFormat::SafeTensors,
        encoding: if optiq {
            Encoding::OptiQ4
        } else {
            Encoding::MlxAffine(bits)
        },
        family: "nemotron_h",
        vocabulary: 64,
        shards: 2,
    })
}

fn nemotron_published_gguf(root: &Path, recipe: &str) -> Result<Fixture> {
    use oi_kit_inference_architectures::nemotron_h;
    use std::collections::BTreeSet;

    let layouts = NEMOTRON_GGUF_LAYOUTS
        .as_ref()
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let profile = layouts
        .profiles
        .get(recipe)
        .context("unknown Nemotron GGUF recipe")?;
    let encodings = published_encodings(layouts, profile)?;
    let names = encodings.keys().cloned().collect::<BTreeSet<_>>();
    let architecture = if profile.moe {
        "nemotron_h_moe"
    } else {
        "nemotron_h"
    };
    let mut metadata = text_gguf_metadata(architecture, profile.file_type, "llama-bpe");
    let mut ff = Vec::new();
    let mut kv = Vec::new();
    for &layer in &profile.layers {
        let keys = &layouts.layers[layer];
        ff.push(
            if keys.contains_key("ffn_up_exps.weight") || keys.contains_key("ffn_up.weight") {
                256
            } else {
                0
            },
        );
        kv.push(if keys.contains_key("attn_q.weight") {
            2
        } else {
            0
        });
    }
    for (field, value) in [
        ("block_count", profile.layers.len() as u32),
        ("embedding_length", 256),
        ("context_length", 128),
        ("vocab_size", 64),
        ("attention.head_count", 4),
        ("attention.key_length", 64),
        ("attention.value_length", 64),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 16),
        ("ssm.group_count", 2),
        ("ssm.inner_size", 512),
        ("ssm.time_step_rank", 8),
    ] {
        metadata.insert(format!("{architecture}.{field}"), V::Uint32(value));
    }
    metadata.insert(
        format!("{architecture}.feed_forward_length"),
        V::Array(MetadataArray::Uint32(ff.into())),
    );
    metadata.insert(
        format!("{architecture}.attention.head_count_kv"),
        V::Array(MetadataArray::Uint32(kv.into())),
    );
    metadata.insert(
        format!("{architecture}.attention.layer_norm_rms_epsilon"),
        V::Float32(1e-5),
    );
    if profile.moe {
        for (field, value) in [
            ("expert_count", 4),
            ("expert_used_count", 2),
            ("expert_group_count", 1),
            ("expert_group_used_count", 1),
            ("expert_shared_count", 1),
            ("expert_feed_forward_length", 256),
            ("expert_shared_feed_forward_length", 256),
        ] {
            metadata.insert(format!("{architecture}.{field}"), V::Uint32(value));
        }
        metadata.insert(format!("{architecture}.expert_weights_norm"), V::Bool(true));
        metadata.insert(
            format!("{architecture}.expert_weights_scale"),
            V::Float32(2.5),
        );
    }
    let args =
        nemotron_h::model_args_from_gguf_catalog(&names, &metadata.clone().into_iter().collect())?;
    let mut plan = nemotron_h::Declaration::new(args)?
        .gguf_plan()
        .map_err(anyhow::Error::msg)?;
    for tensor in &mut plan.common_tensors {
        if let [published] = tensor.alternate_shapes.as_slice() {
            tensor.shape.clone_from(published);
        }
    }
    apply_published_encodings(recipe, &mut plan, &encodings)?;
    let (checkpoint, second) = if profile.split {
        (
            root.join(format!("{recipe}-00001-of-00002.gguf")),
            Some(root.join(format!("{recipe}-00002-of-00002.gguf"))),
        )
    } else {
        (root.join(format!("{recipe}.gguf")), None)
    };
    super::fixtures::write_schema_gguf_with_values(
        &checkpoint,
        second.as_deref(),
        &metadata,
        &plan,
        |tensor| GgmlType::from_code(encodings[&tensor.key]),
        |tensor| {
            tensor.key.ends_with(".ssm_a").then(|| {
                dense_values(&tensor.key, &tensor.shape, 256, 1)
                    .into_iter()
                    .map(|value| -value.abs() - 0.5)
                    .collect()
            })
        },
    )?;
    Ok(Fixture {
        reference_checkpoint: checkpoint.clone(),
        checkpoint,
        format: ArtifactFormat::Gguf,
        encoding: Encoding::PublishedTextGguf(&profile.label),
        family: "nemotron_h",
        vocabulary: 64,
        shards: if second.is_some() { 2 } else { 1 },
    })
}

pub(super) fn routed_gqa_gguf(root: &Path, family: ModelKind, encoding: Encoding) -> Result<Fixture> {
    use oi_kit_inference_architectures::gqa;
    let (arch, stem, width_field, experts) = match family {
        ModelKind::Mixtral => ("llama", "mixtral", "feed_forward_length", 8),
        ModelKind::Qwen3 => ("qwen3moe", "qwen3-moe", "expert_feed_forward_length", 4),
        _ => anyhow::bail!("unexpected routed decoder"),
    };

    const WIDTH: usize = 256;
    let (file_type, matrix) = match encoding {
        Encoding::GgufF16 => (1, GgmlType::F16),
        Encoding::Q8 => (7, GgmlType::Q8_0),
        Encoding::Q2K | Encoding::IndependentQ2 => (10, GgmlType::Q2K),
        Encoding::RoutedQ4 => (15, GgmlType::Q4K),
        _ => anyhow::bail!("unsupported routed decoder fixture encoding"),
    };
    let mut metadata = text_gguf_metadata(arch, file_type, "qwen2");
    for (field, value) in [
        ("embedding_length", WIDTH as u32),
        (width_field, WIDTH as u32),
        ("block_count", 2),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("context_length", 128),
        ("vocab_size", 64),
        ("expert_count", experts),
        ("expert_used_count", 2),
    ] {
        metadata.insert(format!("{arch}.{field}"), V::Uint32(value));
    }
    metadata.insert(
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        V::Float32(1e-5),
    );
    let mut outputs = std::collections::BTreeSet::from(["output.weight".into()]);
    if matches!(encoding, Encoding::IndependentQ2) {
        outputs.insert("blk.0.ffn_gate.0.weight".into());
    }
    let args =
        gqa::model_args_from_gguf_catalog(&outputs, &metadata.clone().into_iter().collect())?;
    let declaration = gqa::Declaration::new(args)?;
    let plan = gqa::gguf_plan(&declaration).map_err(anyhow::Error::msg)?;
    let (checkpoint, second) = if matches!(encoding, Encoding::GgufF16 | Encoding::Q2K) {
        (
            root.join(format!("{stem}-00001-of-00002.gguf")),
            Some(root.join(format!("{stem}-00002-of-00002.gguf"))),
        )
    } else {
        (root.join(format!("{stem}.gguf")), None)
    };
    super::fixtures::write_schema_gguf_shards(
        &checkpoint,
        second.as_deref(),
        &metadata,
        &plan,
        |tensor| {
            let key = tensor.key.as_str();
            if matrix == GgmlType::Q2K && key.ends_with("ffn_gate_inp.weight") {
                GgmlType::F16
            } else if matrix == GgmlType::Q2K && key.ends_with("ffn_down_exps.weight") {
                GgmlType::Q3K
            } else if matrix == GgmlType::Q2K && key.ends_with("attn_v.weight") {
                GgmlType::Q8_0
            } else if tensor.shape.len() == 1 || key.ends_with("ffn_gate_inp.weight") {
                GgmlType::F32
            } else if matrix == GgmlType::Q4K
                && matches!(
                    key,
                    "output.weight" | "blk.0.attn_v.weight" | "blk.0.ffn_down_exps.weight"
                )
            {
                GgmlType::Q6K
            } else {
                matrix
            }
        },
    )?;
    Ok(Fixture {
        reference_checkpoint: checkpoint.clone(),
        checkpoint,
        format: ArtifactFormat::Gguf,
        encoding,
        family: family.canonical_name(),
        vocabulary: 64,
        shards: if second.is_some() { 2 } else { 1 },
    })
}

pub(super) fn qwen3_moe_mlx(root: &Path, profile: &'static str) -> Result<Fixture> {
    use oi_kit_inference_checkpoint::{
        schema::matrix_for_packed_words, AffineQuantization, WeightQuantization,
    };
    use serde_json::json;

    let default_bits = match profile {
        "3bit" => 3,
        "6bit" => 6,
        "8bit" => 8,
        _ => 4,
    };
    let format = |bits| AffineQuantization::new(64, bits).map(WeightQuantization::from);
    let mut quantization = serde_json::to_value(format(default_bits)?)?;
    let mut config = json!({
        "model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLM"],
        "vocab_size": 64, "hidden_size": 64, "intermediate_size": 128,
        "moe_intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 16, "rms_norm_eps": 1e-6,
        "max_position_embeddings": 128, "rope_theta": 1000000.0,
        "num_experts": 4, "num_experts_per_tok": 2, "norm_topk_prob": true, "decoder_sparse_step": 1,
        "tie_word_embeddings": false, "bos_token_id": 1, "eos_token_id": 2
    });
    let architecture = resolve_model_config(&config)?;
    let plan = architecture.architecture.checkpoint();
    let mut entries = plan.common_tensors.iter().collect::<Vec<_>>();
    for group in &plan.layout_groups {
        let split = group
            .variants
            .iter()
            .find(|variant| variant.id == "separate-packed")
            .ok_or_else(|| anyhow::anyhow!("missing Qwen split expert layout"))?;
        entries.extend(&split.tensors);
    }
    let mut weights = Vec::new();
    for (index, tensor) in entries.into_iter().enumerate() {
        let name = tensor.aliases.first().unwrap_or(&tensor.key);
        if tensor.shape.len() < 2 {
            if matches!(profile, "3bit" | "mixed") {
                quantization[name.trim_end_matches(".weight")] = false.into();
            }
            weights.push(SafeTensor {
                name: name.clone(),
                shape: tensor.shape.clone(),
                dtype: Dtype::BF16,
                bytes: dense_values(name, &tensor.shape, 64, index)
                    .into_iter()
                    .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                    .collect(),
            });
            continue;
        }
        let bits = match profile {
            "odwq" if name.ends_with(".mlp.gate.weight") => 8,
            "mixed"
                if name.starts_with("model.")
                    && !(name.contains("layers.0.")
                        && (name.ends_with(".v_proj.weight")
                            || name.ends_with(".down_proj.weight"))) =>
            {
                3
            }
            _ => default_bits,
        };
        let encoding = format(bits)?;
        let module = name.trim_end_matches(".weight");
        if profile == "3bit" && name != "lm_head.weight" {
            quantization[module] = true.into();
        } else if bits != default_bits {
            quantization[module] = serde_json::to_value(encoding)?;
        }
        for source in matrix_for_packed_words(
            name,
            Vec::<String>::new(),
            tensor.shape.clone(),
            encoding,
            None,
        )? {
            let (dtype, bytes) = super::fixtures::mlx_fixture_bytes(&source, encoding, index)
                .ok_or_else(|| anyhow::anyhow!("missing encoded Qwen source {}", source.key))?;
            weights.push(SafeTensor {
                name: source.key,
                shape: source.shape,
                dtype,
                bytes,
            });
        }
    }
    config["quantization"] = quantization.clone();
    config["quantization_config"] = quantization;
    let checkpoint = root.join("qwen3-moe-mlx");
    write_safetensors(&checkpoint, &config, 2, true, &weights)?;
    Ok(Fixture {
        reference_checkpoint: checkpoint.clone(),
        checkpoint,
        format: ArtifactFormat::SafeTensors,
        encoding: Encoding::Qwen3MoeMlx(profile),
        family: "qwen3",
        vocabulary: 64,
        shards: 2,
    })
}

pub(super) fn lfm2_moe_mlx(root: &Path, bits: i32) -> Result<Fixture> {
    use oi_kit_inference_checkpoint::{AffineQuantization, WeightQuantization};
    use serde_json::json;

    let expert = WeightQuantization::from(AffineQuantization::new(64, bits)?);
    let router = WeightQuantization::from(AffineQuantization::new(64, 8)?);
    let mut quantization = serde_json::to_value(expert)?;
    for layer in [2, 3] {
        quantization[format!("model.layers.{layer}.feed_forward.gate")] =
            serde_json::to_value(router)?;
    }
    let config = json!({
        "model_type": "lfm2_moe", "hidden_size": 64, "intermediate_size": 128,
        "vocab_size": 64, "num_hidden_layers": 4, "layer_types": ["conv", "conv", "full_attention", "conv"],
        "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 160,
        "conv_L_cache": 3, "conv_bias": false, "num_dense_layers": 2, "num_experts": 4,
        "moe_intermediate_size": 64, "num_experts_per_tok": 2, "norm_topk_prob": true,
        "routed_scaling_factor": 1.0, "use_expert_bias": true, "tie_word_embeddings": true,
        "quantization": quantization
    });
    let resolved = resolve_model_config(&config)?;
    let plan = resolved.architecture.checkpoint();
    let mut required = plan.common_tensors.iter().collect::<Vec<_>>();
    for group in &plan.layout_groups {
        let variant = group
            .variants
            .iter()
            .find(|variant| variant.id == "separate packed")
            .ok_or_else(|| anyhow::anyhow!("missing split LFM2 bank at {}", group.id))?;
        required.extend(&variant.tensors);
    }
    let mut weights = Vec::new();
    for (index, tensor) in required.into_iter().enumerate() {
        let name = tensor.aliases.first().unwrap_or(&tensor.key);
        let mut shape = tensor.shape.clone();
        if name.ends_with(".conv.conv.weight") {
            shape = tensor.alternate_shapes[0].clone();
        }
        let format = if name.contains(".feed_forward.gate.") {
            router
        } else {
            expert
        };
        let (dtype, bytes) = match super::fixtures::mlx_fixture_bytes(tensor, format, index) {
            Some((Dtype::BF16, bytes)) => (
                Dtype::F32,
                bytes
                    .chunks_exact(2)
                    .flat_map(|half| {
                        bf16::from_le_bytes([half[0], half[1]])
                            .to_f32()
                            .to_le_bytes()
                    })
                    .collect(),
            ),
            Some(packed) => packed,
            None => (
                Dtype::F32,
                dense_values(name, &shape, 64, index)
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            ),
        };
        weights.push(SafeTensor {
            name: name.clone(),
            shape,
            dtype,
            bytes,
        });
    }
    let checkpoint = root.join("lfm2-moe-mlx");
    write_safetensors(&checkpoint, &config, 2, true, &weights)?;
    Ok(Fixture {
        reference_checkpoint: checkpoint.clone(),
        checkpoint,
        format: ArtifactFormat::SafeTensors,
        encoding: Encoding::Lfm2MoeMlx(bits),
        family: "lfm2",
        vocabulary: 64,
        shards: 2,
    })
}

pub(super) fn lfm3_optiq(root: &Path) -> Result<Fixture> {
    use oi_kit_inference_checkpoint::{AffineQuantization, WeightQuantization};

    let layouts: Vec<(String, Vec<String>)> =
        serde_json::from_str(include_str!("lfm3_optiq_layout.json"))?;
    let ordinary = WeightQuantization::from(AffineQuantization::new(64, 4)?);
    let wide = WeightQuantization::from(AffineQuantization::new(64, 8)?);
    let mut quantization = serde_json::to_value(ordinary)?;
    quantization["model.embed_tokens"] = serde_json::to_value(wide)?;
    for (layer, (_, modules)) in layouts.iter().enumerate() {
        for module in modules {
            quantization[format!("model.layers.{layer}.{module}")] = serde_json::to_value(wide)?;
        }
    }
    let mut config = super::fixtures::lfm3_text_config(64);
    config["layer_types"] =
        serde_json::to_value(layouts.iter().map(|(kind, _)| kind).collect::<Vec<_>>())?;
    config["num_hidden_layers"] = layouts.len().into();
    config["quantization"] = quantization.clone();
    let checkpoint = root.join("lfm3-optiq-4bit");
    write_affine_text_fixture(&checkpoint, &config, ordinary)?;
    Ok(Fixture {
        reference_checkpoint: checkpoint.clone(),
        checkpoint,
        format: ArtifactFormat::SafeTensors,
        encoding: Encoding::Lfm3OptiQ,
        family: "lfm3",
        vocabulary: 64,
        shards: 2,
    })
}

pub(super) fn k2_horizon_mlx(root: &Path, bits: i32) -> Result<Fixture> {
    use oi_kit_inference_checkpoint::{AffineQuantization, WeightQuantization};
    use serde_json::json;

    let affine = |group, bits| AffineQuantization::new(group, bits).map(WeightQuantization::from);
    let ordinary = affine(64, bits)?;
    let wide = serde_json::to_value(affine(64, 8)?)?;
    let mut quantization = serde_json::to_value(ordinary)?;
    let mlp = ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"];
    let attention = [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
    ];
    let layers = if bits == 6 { 3 } else { 2 };
    if bits == 4 {
        quantization["model.embed_tokens"] = wide.clone();
        quantization["lm_head"] = wide.clone();
        let grouped = serde_json::to_value(affine(32, 4)?)?;
        for layer in 0..layers {
            for name in mlp {
                quantization[format!("model.layers.{layer}.{name}")] = grouped.clone();
            }
            for name in attention {
                quantization[format!("model.layers.{layer}.{name}")] = wide.clone();
            }
        }
    } else if bits == 6 {
        for name in mlp.into_iter().chain(attention) {
            quantization[format!("model.layers.0.{name}")] = wide.clone();
            if !matches!(name, "mlp.up_proj" | "self_attn.q_proj") {
                quantization[format!("model.layers.2.{name}")] = wide.clone();
            }
        }
    }
    let config = json!({
        "model_type": "k2_horizon", "hidden_size": 64, "intermediate_size": 128,
        "num_hidden_layers": layers, "vocab_size": 64,
        "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 16,
        "max_position_embeddings": 128, "rope_head_dim": 16, "rms_norm_eps": 1e-6,
        "layernorm_num_groups": 4, "tie_word_embeddings": false, "num_experts": 0,
        "mlp_only_layers": (0..layers).collect::<Vec<_>>(),
        "mova_num_experts": 0, "use_sliding_window": false,
        "rope_parameters": {"rope_theta": 10000000.0, "rope_type": "default"},
        "quantization": quantization
    });
    let checkpoint = root.join("k2-horizon-mlx");
    write_affine_text_fixture(&checkpoint, &config, ordinary)?;
    Ok(Fixture {
        reference_checkpoint: checkpoint.clone(),
        checkpoint,
        format: ArtifactFormat::SafeTensors,
        encoding: Encoding::K2Mlx(bits),
        family: "k2_horizon",
        vocabulary: 64,
        shards: 2,
    })
}

pub(super) fn nanbeige_optiq(root: &Path) -> Result<Fixture> {
    use oi_kit_inference_checkpoint::{AffineQuantization, WeightQuantization};
    use serde_json::json;

    // One representative of each distinct published 8-bit override set.
    let layers: &[&[&str]] = &[
        &[
            "mlp.down_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "self_attn.k_proj",
            "self_attn.o_proj",
            "self_attn.q_proj",
            "self_attn.v_proj",
        ],
        &["mlp.down_proj", "self_attn.o_proj", "self_attn.v_proj"],
        &["self_attn.q_proj", "self_attn.v_proj"],
        &["mlp.gate_proj", "self_attn.q_proj", "self_attn.v_proj"],
        &["self_attn.k_proj", "self_attn.v_proj"],
        &["mlp.down_proj", "self_attn.q_proj", "self_attn.v_proj"],
        &["mlp.up_proj", "self_attn.q_proj", "self_attn.v_proj"],
        &["mlp.up_proj", "self_attn.k_proj", "self_attn.v_proj"],
    ];
    let ordinary = WeightQuantization::from(AffineQuantization::new(64, 4)?);
    let wide = serde_json::to_value(WeightQuantization::from(AffineQuantization::new(64, 8)?))?;
    let mut quantization = serde_json::to_value(ordinary)?;
    quantization["model.embed_tokens"] = wide.clone();
    quantization["lm_head"] = wide.clone();
    for (layer, modules) in layers.iter().enumerate() {
        for module in *modules {
            quantization[format!("model.layers.{layer}.{module}")] = wide.clone();
        }
    }
    let config = json!({
        "model_type": "nanbeige", "hidden_size": 192, "intermediate_size": 384,
        "num_hidden_layers": layers.len(), "num_attention_heads": 6, "num_key_value_heads": 1,
        "head_dim": 32, "vocab_size": 64, "max_position_embeddings": 128, "rms_norm_eps": 1e-5,
        "num_loops": 2, "skip_loop_final_norm": false, "rope_theta": 70000000.0,
        "tie_word_embeddings": false, "quantization": quantization
    });
    let checkpoint = root.join("nanbeige-optiq-4bit");
    write_affine_text_fixture(&checkpoint, &config, ordinary)?;
    Ok(Fixture {
        reference_checkpoint: checkpoint.clone(),
        checkpoint,
        format: ArtifactFormat::SafeTensors,
        encoding: Encoding::NanbeigeOptiQ,
        family: "nanbeige",
        vocabulary: 64,
        shards: 2,
    })
}

fn write_affine_text_fixture(
    checkpoint: &Path,
    config: &serde_json::Value,
    ordinary: oi_kit_inference_checkpoint::WeightQuantization,
) -> Result<()> {
    let resolved = resolve_model_config(config)?;
    let plan = resolved.architecture.checkpoint();
    let mut weights = Vec::new();
    for (index, tensor) in plan.common_tensors.iter().enumerate() {
        let name = &tensor.key;
        let module = name
            .strip_suffix(".weight")
            .or_else(|| name.strip_suffix(".scales"))
            .or_else(|| name.strip_suffix(".biases"))
            .unwrap_or(name);
        let format = config["quantization"]
            .get(module)
            .cloned()
            .map(serde_json::from_value)
            .transpose()?
            .unwrap_or(ordinary);
        let mut shape = tensor.shape.clone();
        if name.ends_with(".conv.conv.weight") {
            shape = tensor.alternate_shapes[0].clone();
        }
        let (dtype, bytes) = super::fixtures::mlx_fixture_bytes(tensor, format, index)
            .unwrap_or_else(|| {
                let values = dense_values(name, &shape, 64, index)
                    .into_iter()
                    .flat_map(|value| bf16::from_f32(value).to_le_bytes())
                    .collect();
                (Dtype::BF16, values)
            });
        weights.push(SafeTensor {
            name: name.clone(),
            shape,
            dtype,
            bytes,
        });
    }
    write_safetensors(checkpoint, config, 2, true, &weights)
}

fn deepseek_v3_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "deepseek_v3", "architectures": ["DeepseekV3ForCausalLM"],
        "vocab_size": 64, "hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 32,
        "num_hidden_layers": 2, "num_attention_heads": 4,
        "rms_norm_eps": 1e-6, "max_position_embeddings": 128, "rope_theta": 10000.0,
        "q_lora_rank": 16, "kv_lora_rank": 16, "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 8, "v_head_dim": 16, "first_k_dense_replace": 1,
        "n_routed_experts": 4, "n_shared_experts": 1, "num_experts_per_tok": 2,
        "n_group": 2, "topk_group": 1, "topk_method": "noaux_tc", "scoring_func": "sigmoid",
        "num_nextn_predict_layers": 1, "bos_token_id": 1, "eos_token_id": 2,
        "norm_topk_prob": true, "routed_scaling_factor": 1.0,
        "quantization_config": {
            "quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic",
            "weight_block_size": [128, 128]
        }
    })
}

pub(super) fn deepseek_v3(root: &Path, dense: bool) -> Result<Fixture> {
    let config = deepseek_v3_config();
    mla_moe_safetensors(root, config, dense)
}

fn glm_47_flash_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "glm4_moe_lite", "architectures": ["Glm4MoeLiteForCausalLM"],
        "hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128,
        "moe_intermediate_size": 32, "num_attention_heads": 4, "num_key_value_heads": 4,
        "q_lora_rank": 32, "kv_lora_rank": 32, "qk_nope_head_dim": 32, "qk_rope_head_dim": 32,
        "v_head_dim": 64, "num_nextn_predict_layers": 1, "first_k_dense_replace": 1,
        "n_routed_experts": 8, "n_shared_experts": 1, "num_experts_per_tok": 4,
        "n_group": 1, "topk_group": 1, "topk_method": "noaux_tc", "scoring_func": "sigmoid",
        "norm_topk_prob": true, "routed_scaling_factor": 1.8, "rms_norm_eps": 1e-5,
        "vocab_size": 64, "max_position_embeddings": 256, "tie_word_embeddings": false,
        "rope_interleave": true, "bos_token_id": 1, "eos_token_id": 2
    })
}

pub(super) fn glm_47_flash(root: &Path) -> Result<Fixture> {
    mla_moe_safetensors(root, glm_47_flash_config(), true)
}

pub(super) fn glm_47_flash_mlx(root: &Path, recipe: &str) -> Result<Fixture> {
    use oi_kit_inference_architectures::deepseek::{
        mla_moe_safetensors_plan, parse_mla_moe_config,
    };
    use oi_kit_inference_checkpoint::WeightQuantization;
    use serde_json::json;

    let (label, mode, bits, group_size) = match recipe {
        "glm-47-flash-mlx-bf16" => ("BF16", "", 0, 0),
        "glm-47-flash-mlx-affine4" => ("MLX-AFFINE4-G64", "affine", 4, 64),
        "glm-47-flash-mlx-affine5" => ("MLX-AFFINE5-G64", "affine", 5, 64),
        "glm-47-flash-mlx-affine6" => ("MLX-AFFINE6-G64", "affine", 6, 64),
        "glm-47-flash-mlx-affine8" => ("MLX-AFFINE8-G64", "affine", 8, 64),
        "glm-47-flash-mlx-affine8-g32" => ("MLX-AFFINE8-G32", "affine", 8, 32),
        "glm-47-flash-mlx-mxfp4" => ("MXFP4", "mxfp4", 4, 32),
        "glm-47-flash-mlx-mxfp8" => ("MXFP8", "mxfp8", 8, 32),
        _ => anyhow::bail!("unknown GLM MLX recipe {recipe}"),
    };
    let mut config = glm_47_flash_config();
    for key in [
        "q_lora_rank",
        "kv_lora_rank",
        "qk_nope_head_dim",
        "moe_intermediate_size",
    ] {
        config[key] = 64.into();
    }
    let storage = if bits != 0 {
        let quantization = json!({"mode": mode, "bits": bits, "group_size": group_size});
        config["quantization"] = quantization.clone();
        config["quantization_config"] = quantization.clone();
        Some(serde_json::from_value::<WeightQuantization>(quantization)?)
    } else {
        None
    };
    let target = parse_mla_moe_config(&config)?.glm_mlx_target()?;
    let plan = mla_moe_safetensors_plan(&target, true).map_err(anyhow::Error::msg)?;
    let tensors = mla_mlx_fixture_weights(&plan, storage);
    let checkpoint = root.join(recipe);
    write_safetensors(&checkpoint, &config, 2, true, &tensors)?;
    Ok(Fixture {
        reference_checkpoint: checkpoint.clone(),
        checkpoint,
        format: ArtifactFormat::SafeTensors,
        encoding: Encoding::GlmMlx(label),
        family: "glm4_moe_lite",
        vocabulary: 64,
        shards: 2,
    })
}

pub(super) fn glm_47_flash_compressed(root: &Path, nvfp4: bool) -> Result<Fixture> {
    use oi_kit_inference_architectures::deepseek::glm_compressed_safetensors_plan;
    use serde_json::json;

    let mut config = glm_47_flash_config();
    config["num_hidden_layers"] = 3.into();
    let float_targets = if nvfp4 {
        json!([
            r"re:.*self_attn\.(q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|o_proj)$",
            r"re:.*lm_head",
            r"re:.*layers\.1\.mlp\.(experts\.\d+\.|shared_experts\.)(gate|up|down)_proj$",
        ])
    } else {
        json!(["Linear"])
    };
    let mut groups = json!({
        "group_0": {
            "format": "float-quantized", "targets": float_targets,
            "weights": {
                "num_bits": 8, "type": "float", "dynamic": false,
                "symmetric": true, "strategy": "channel"
            },
            "input_activations": {
                "num_bits": 8, "type": "float", "dynamic": true,
                "symmetric": true, "strategy": "token"
            }
        }
    });
    if nvfp4 {
        groups["group_1"] = json!({
            "format": "nvfp4-pack-quantized",
            "targets": [r"re:.*mlp\.(experts\.\d+\.|shared_experts\.)?(gate|up|down)_proj$"],
            "weights": {
                "num_bits": 4, "type": "float", "dynamic": false, "symmetric": true,
                "strategy": "tensor_group", "group_size": 16, "scale_dtype": "torch.float8_e4m3fn"
            },
            "input_activations": {
                "num_bits": 4, "type": "float", "dynamic": "local", "symmetric": true,
                "strategy": "tensor_group", "group_size": 16, "scale_dtype": "torch.float8_e4m3fn"
            }
        });
    }
    config["quantization_config"] = json!({
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "format": if nvfp4 { "mixed-precision" } else { "float-quantized" },
        "config_groups": groups,
        "ignore": if nvfp4 {
            json!([r"re:^model.layers\.3\."])
        } else {
            json!(["lm_head", r"re:^model.layers\.1\."])
        }
    });
    let schema = glm_compressed_safetensors_plan(&config, nvfp4).map_err(anyhow::Error::msg)?;
    let tensors = schema
        .common_tensors
        .iter()
        .chain(
            schema
                .layout_groups
                .iter()
                .flat_map(|group| &group.variants[0].tensors),
        )
        .enumerate()
        .map(|(index, tensor)| {
            let count = tensor.shape.iter().product();
            let (dtype, bytes) = if tensor.key.ends_with(".weight_packed") {
                let values = (0..count)
                    .map(|i| (i as u8).wrapping_mul(13).wrapping_add(index as u8))
                    .collect();
                (Dtype::U8, values)
            } else if tensor.dtype.accepts(&StoredDtype::F8E4M3) {
                let values = if tensor.key.ends_with(".weight_scale") {
                    vec![0x28; count]
                } else {
                    (0..count)
                        .map(|i: usize| {
                            let magnitude = 0x19 + (i * 13 + i / 7 + index) % 18;
                            (magnitude | ((i + i / 11) % 2 * 128)) as u8
                        })
                        .collect()
                };
                (Dtype::F8_E4M3, values)
            } else if tensor.key.ends_with("_global_scale") {
                (Dtype::F32, 4.0f32.to_le_bytes().repeat(count))
            } else if tensor.key.ends_with(".weight_scale") {
                (
                    Dtype::BF16,
                    bf16::from_f32(0.125).to_le_bytes().repeat(count),
                )
            } else {
                let values = dense_values(&tensor.key, &tensor.shape, 64, index);
                if tensor.key.ends_with(".e_score_correction_bias") {
                    (
                        Dtype::F32,
                        values.into_iter().flat_map(f32::to_le_bytes).collect(),
                    )
                } else {
                    (
                        Dtype::BF16,
                        values
                            .into_iter()
                            .flat_map(|value| bf16::from_f32(value).to_le_bytes())
                            .collect(),
                    )
                }
            };
            SafeTensor {
                name: tensor.key.clone(),
                shape: tensor.shape.clone(),
                dtype,
                bytes,
            }
        })
        .collect::<Vec<_>>();
    let checkpoint = root.join("glm-47-flash-compressed");
    let mut shards = BTreeMap::<String, Vec<&SafeTensor>>::new();
    for tensor in &tensors {
        let name = if tensor.name.starts_with("model.layers.3.") {
            "model_mtp.safetensors"
        } else {
            "model.safetensors"
        };
        shards.entry(name.into()).or_default().push(tensor);
    }
    let shard_count = shards.len();
    super::fixtures::write_safetensors_groups(&checkpoint, &config, nvfp4, shards)?;
    Ok(Fixture {
        reference_checkpoint: checkpoint.clone(),
        checkpoint,
        format: ArtifactFormat::SafeTensors,
        encoding: Encoding::GlmCompressed(nvfp4),
        family: "glm4_moe_lite",
        vocabulary: 64,
        shards: shard_count,
    })
}

fn mla_mlx_fixture_weights(
    plan: &oi_kit_inference_checkpoint::schema::SafetensorsCheckpointPlan,
    format: Option<oi_kit_inference_checkpoint::WeightQuantization>,
) -> Vec<SafeTensor> {
    plan.common_tensors
        .iter()
        .chain(
            plan.layout_groups
                .iter()
                .flat_map(|group| &group.variants[0].tensors),
        )
        .enumerate()
        .map(|(index, tensor)| {
            let (dtype, bytes) = format
                .and_then(|format| super::fixtures::mlx_fixture_bytes(tensor, format, index))
                .unwrap_or_else(|| {
                    let values = dense_values(&tensor.key, &tensor.shape, 64, index);
                    if tensor.key.ends_with(".e_score_correction_bias") {
                        (
                            Dtype::F32,
                            values.into_iter().flat_map(f32::to_le_bytes).collect(),
                        )
                    } else {
                        (
                            Dtype::BF16,
                            values
                                .into_iter()
                                .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                                .collect(),
                        )
                    }
                });
            SafeTensor {
                name: tensor.key.clone(),
                shape: tensor.shape.clone(),
                dtype,
                bytes,
            }
        })
        .collect()
}

fn mla_moe_safetensors(root: &Path, config: serde_json::Value, dense: bool) -> Result<Fixture> {
    let mut weights = config.clone();
    if dense {
        weights
            .as_object_mut()
            .unwrap()
            .remove("quantization_config");
    }
    let resolved = resolve_model_config(&weights)?;
    let family = resolved.architecture.model_kind().canonical_name();
    let path = root.join(family);
    let plan = resolved.architecture.checkpoint();
    let mut sources: Vec<_> = plan.common_tensors.iter().collect();
    for group in &plan.layout_groups {
        let split = group
            .variants
            .iter()
            .find(|variant| variant.id == "split")
            .ok_or_else(|| anyhow::anyhow!("publisher split experts missing from {}", group.id))?;
        sources.extend(&split.tensors);
    }
    let tensors = sources
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            let (dtype, bytes) = if entry.dtype.accepts(&StoredDtype::F8E4M3) {
                let bytes = (0..entry.shape.iter().product())
                    .map(|offset: usize| {
                        let magnitude = 0x19 + (offset * 13 + offset / 7 + index) % 18;
                        (magnitude | ((offset + offset / 11) % 2 * 128)) as u8
                    })
                    .collect();
                (Dtype::F8_E4M3, bytes)
            } else if entry.key.ends_with(".weight_scale_inv")
                || !entry.dtype.accepts(&StoredDtype::BF16)
            {
                ensure!(
                    entry.dtype.accepts(&StoredDtype::F32),
                    "unsupported DeepSeek source {}",
                    entry.key
                );
                let bytes = if entry.key.ends_with(".weight_scale_inv") {
                    (0..entry.shape.iter().product())
                        .flat_map(|offset| ((1 + (offset + index) % 3) as f32 / 64.0).to_le_bytes())
                        .collect()
                } else {
                    dense_values(&entry.key, &entry.shape, 64, index)
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect()
                };
                (Dtype::F32, bytes)
            } else {
                let bytes = dense_values(&entry.key, &entry.shape, 64, index)
                    .into_iter()
                    .flat_map(|value| bf16::from_f32(value).to_le_bytes())
                    .collect();
                (Dtype::BF16, bytes)
            };
            Ok(SafeTensor {
                name: entry.key.clone(),
                shape: entry.shape.clone(),
                dtype,
                bytes,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    write_safetensors(&path, &config, 2, true, &tensors)?;
    Ok(Fixture {
        checkpoint: path.clone(),
        reference_checkpoint: path,
        format: ArtifactFormat::SafeTensors,
        encoding: if dense {
            Encoding::Bf16
        } else {
            Encoding::BlockFp8
        },
        family,
        vocabulary: 64,
        shards: 2,
    })
}

pub(super) fn deepseek_v3_mlx(root: &Path) -> Result<Fixture> {
    let mut config = deepseek_v3_config();
    let quantization = serde_json::json!({
        "bits": 5, "group_size": 64, "model.embed_tokens": true, "lm_head": true,
        "model.layers.1.mlp.gate": false, "model.layers.1.mlp.switch_mlp.gate_proj": true,
        "model.layers.1.mlp.switch_mlp.up_proj": true, "model.layers.1.mlp.switch_mlp.down_proj": true,
    });
    config["quantization"] = quantization.clone();
    config["quantization_config"] = quantization;
    for key in ["q_lora_rank", "kv_lora_rank", "moe_intermediate_size"] {
        config[key] = 64.into();
    }
    let mut target = config.clone();
    target["num_nextn_predict_layers"] = 0.into();
    let resolved = resolve_model_config(&target)?;
    let plan = resolved.architecture.checkpoint();
    let format = oi_kit_inference_checkpoint::AffineQuantization::new(64, 5)?.into();
    let weights = mla_mlx_fixture_weights(plan, Some(format));
    let checkpoint = root.join("deepseek-v3-mlx");
    write_safetensors(&checkpoint, &config, 2, true, &weights)?;
    Ok(Fixture {
        reference_checkpoint: checkpoint.clone(),
        checkpoint,
        format: ArtifactFormat::SafeTensors,
        encoding: Encoding::MlxAffine(5),
        family: "deepseek_v3",
        vocabulary: 64,
        shards: 2,
    })
}

pub(super) fn deepseek_v4(root: &Path, recipe: &str) -> Result<Fixture> {
    let path = root.join("deepseek-v4");
    let dspark = matches!(recipe, "deepseek-v4-flash-0731" | "deepseek-v4-pro-0813");
    let fp8_experts = matches!(recipe, "deepseek-v4-flash-base" | "deepseek-v4-pro-base");
    let mut config = deepseek_v4_config(dspark);
    config["num_hidden_layers"] = 4.into();
    config["num_hash_layers"] = 3.into();
    let mut ratios = vec![0, 0, 4, 128];
    if recipe.starts_with("deepseek-v4-pro") {
        config["routed_scaling_factor"] = 2.5.into();
        ratios = vec![128, 128, 4, 128];
    }
    if dspark {
        config["dspark_target_layer_ids"] = serde_json::json!([1, 2, 3]);
        ratios.extend([0, 0, 0]);
    } else {
        ratios.push(0);
    }
    config["compress_ratios"] = serde_json::json!(ratios);
    if fp8_experts {
        config["expert_dtype"] = "fp8".into();
    }
    let resolved = resolve_model_config(&config)?;
    let plan = resolved.architecture.checkpoint();
    let tensors = plan
        .common_tensors
        .iter()
        .enumerate()
        .map(|(index, source)| {
            let len = source.shape.iter().product();
            let mut shape = source.shape.clone();
            let floats = || dense_values(&source.key, &source.shape, 64, index);
            let (dtype, bytes) = if source.dtype.accepts(&StoredDtype::F8E4M3) {
                let bytes = (0..len)
                    .map(|offset| {
                        ((0x18 + (offset * 13 + offset / 7 + index) % 18)
                            | ((offset + offset / 11) % 2 * 128)) as u8
                    })
                    .collect();
                (Dtype::F8_E4M3, bytes)
            } else if source.dtype.accepts(&StoredDtype::F8E8M0) || source.key.ends_with(".scale") {
                (Dtype::F8_E8M0, vec![120; len])
            } else if source.dtype.accepts(&StoredDtype::I8) {
                // The upstream FP4 has two values per signed storage byte.
                *shape.last_mut().expect("expert matrix input axis") *= 4;
                let bytes = (0..len * 4)
                    .map(|offset| {
                        let low = 1 + (offset * 13 + index) % 7;
                        let high = 9 + (offset * 7 + offset / 3 + index) % 7;
                        (low | (high << 4)) as u8
                    })
                    .collect();
                (Dtype::I8, bytes)
            } else if source.key.ends_with(".tid2eid") {
                let bytes = (0..len)
                    .flat_map(|offset| ((offset % 4) as i64).to_le_bytes())
                    .collect();
                (Dtype::I64, bytes)
            } else if source.key.contains(".hc_") || source.key.starts_with("hc_") {
                (
                    Dtype::F32,
                    floats().into_iter().flat_map(f32::to_le_bytes).collect(),
                )
            } else {
                (
                    Dtype::BF16,
                    floats()
                        .into_iter()
                        .flat_map(|f| bf16::from_f32(f).to_le_bytes())
                        .collect(),
                )
            };
            let name = source
                .key
                .strip_suffix(".weight_scale_inv")
                .map_or_else(|| source.key.clone(), |prefix| format!("{prefix}.scale"));
            SafeTensor {
                name,
                shape,
                dtype,
                bytes,
            }
        })
        .collect::<Vec<_>>();
    if recipe == "deepseek-v4-pro-unsloth" {
        config
            .as_object_mut()
            .expect("DeepSeek config")
            .remove("expert_dtype");
    }
    write_safetensors(&path, &config, 2, true, &tensors)?;
    Ok(Fixture {
        checkpoint: path.clone(),
        reference_checkpoint: path,
        format: ArtifactFormat::SafeTensors,
        encoding: if fp8_experts {
            Encoding::V4Fp8
        } else {
            Encoding::V4Mixed
        },
        family: "deepseek_v4",
        vocabulary: 64,
        shards: 2,
    })
}

pub(super) fn deepseek_v4_config(dspark: bool) -> serde_json::Value {
    let mut config = serde_json::json!({
        "model_type": "deepseek_v4", "architectures": ["DeepseekV4ForCausalLM"],
        "vocab_size": 64, "hidden_size": 64, "moe_intermediate_size": 32,
        "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 1,
        "head_dim": 16, "qk_rope_head_dim": 8, "q_lora_rank": 32,
        "o_lora_rank": 32, "o_groups": 2, "index_n_heads": 4, "index_head_dim": 16,
        "index_topk": 2, "sliding_window": 16, "compress_ratios": [0, 4, 128, 0],
        "max_position_embeddings": 256, "rope_theta": 10000.0, "compress_rope_theta": 160000.0,
        "rope_scaling": {
            "type": "yarn", "factor": 16.0, "original_max_position_embeddings": 128,
            "beta_fast": 32.0, "beta_slow": 1.0
        },
        "hc_mult": 4, "hc_sinkhorn_iters": 20, "n_routed_experts": 4, "n_shared_experts": 1,
        "num_experts_per_tok": 2, "num_hash_layers": 1, "routed_scaling_factor": 1.5,
        "swiglu_limit": 10.0, "expert_dtype": "fp4", "num_nextn_predict_layers": 1,
        "quantization_config": {
            "quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic",
            "weight_block_size": [128,128], "scale_fmt": "ue8m0"
        },
        "bos_token_id": 1, "eos_token_id": 2
    });
    if dspark {
        config["dspark_block_size"] = 5.into();
        config["dspark_noise_token_id"] = 63.into();
        config["dspark_target_layer_ids"] = serde_json::json!([0, 1, 2]);
        config["dspark_markov_rank"] = 16.into();
    }
    config
}

pub(super) fn deepseek_v4_mlx(root: &Path, profile: &'static str) -> Result<Fixture> {
    use oi_kit_inference_checkpoint::{
        schema::matrix_for_packed_words, AffineQuantization, WeightQuantization,
    };
    use serde_json::json;

    let legacy = profile.starts_with("legacy-");
    let optiq = profile == "optiq-2bit";
    let mixed = profile == "mixed-2bit" || optiq;
    let pro = profile.starts_with("pro-");
    let dense = profile.ends_with("-bf16");
    let dynamic = profile.ends_with("-dq");
    let split_groups = profile == "flash-2bit-dq";
    let affine = |group, bits| -> Result<_> {
        Ok(WeightQuantization::Affine(AffineQuantization::new(
            group, bits,
        )?))
    };
    let default = match profile {
        "mxfp4" => WeightQuantization::MxFp4,
        "mxfp8" => WeightQuantization::MxFp8,
        "nvfp4" => WeightQuantization::NvFp4Block,
        "flash-4bit" | "pro-4bit" | "legacy-4bit" | "flash-2bit-dq" => affine(64, 4)?,
        "flash-5bit" => affine(64, 5)?,
        "flash-6bit" | "legacy-6bit" => affine(64, 6)?,
        "legacy-3bit" => affine(64, 3)?,
        "flash-bf16" | "pro-bf16" => WeightQuantization::MxFp4,
        _ if mixed => affine(128, 2)?,
        _ => affine(64, 8)?,
    };
    let mut config = deepseek_v4_config(mixed);
    config
        .as_object_mut()
        .expect("fixture config")
        .remove("quantization_config");
    config
        .as_object_mut()
        .expect("fixture config")
        .remove("expert_dtype");
    config["hidden_size"] = 128.into();
    config["q_lora_rank"] = 128.into();
    config["o_lora_rank"] = 64.into();
    config["head_dim"] = 64.into();
    config["moe_intermediate_size"] = 128.into();
    config["num_nextn_predict_layers"] = if mixed { 1 } else { 0 }.into();
    config["compress_ratios"] = if mixed {
        config["dspark_markov_rank"] = if optiq { 128 } else { 64 }.into();
        json!([0, 4, 128, 0, 0, 0])
    } else if pro {
        config["routed_scaling_factor"] = 2.5.into();
        json!([128, 4, 128])
    } else if split_groups {
        config["num_hidden_layers"] = 4.into();
        json!([0, 4, 128, 4])
    } else {
        json!([0, 4, 128])
    };
    let resolved = resolve_model_config(&config)?;
    let plan = resolved.architecture.checkpoint();
    let mut quantization = serde_json::to_value(default)?;
    if default == WeightQuantization::NvFp4Block {
        quantization["mode"] = "nvfp4".into();
    }
    let mut weights = Vec::new();
    for (index, tensor) in plan.common_tensors.iter().enumerate() {
        let name = &tensor.key;
        let mut shape = tensor.shape.clone();
        let mut raw = if legacy || name.starts_with("mtp.") {
            name.clone()
        } else if let Some(local) = name.strip_prefix("embed.") {
            format!("model.embed_tokens.{local}")
        } else if let Some(local) = name.strip_prefix("head.") {
            format!("lm_head.{local}")
        } else {
            format!("model.{name}")
        };
        if !legacy {
            for (canonical, stored) in [
                (".hc_head_", ".hc_head."),
                (".hc_attn_", ".attn_hc."),
                (".hc_ffn_", ".ffn_hc."),
                (".shared_experts.w1.", ".shared_experts.gate_proj."),
                (".shared_experts.w2.", ".shared_experts.down_proj."),
                (".shared_experts.w3.", ".shared_experts.up_proj."),
            ] {
                raw = raw.replace(canonical, stored);
            }
        }
        let expert = if let Some((prefix, suffix)) = raw.split_once(".ffn.experts.") {
            let (expert, terminal) = suffix.split_once('.').expect("independent expert");
            if expert != "0" {
                continue;
            }
            let slot = if legacy {
                terminal
            } else {
                match terminal {
                    "w1.weight" => "gate_proj.weight",
                    "w2.weight" => "down_proj.weight",
                    "w3.weight" => "up_proj.weight",
                    _ => anyhow::bail!("unexpected routed source {raw}"),
                }
            };
            let bank = if legacy { "experts" } else { "switch_mlp" };
            raw = format!("{prefix}.ffn.{bank}.{slot}");
            shape.insert(0, 4);
            true
        } else {
            false
        };

        let draft_extension = name.starts_with("mtp.")
            && (name.contains(".markov_head.")
                || name.contains(".confidence_head.")
                || name.ends_with(".main_proj.weight"));
        let packed = (!dense || expert)
            && tensor.linear_format.is_some()
            && !name.contains(".hc_")
            && !name.starts_with("hc_")
            && !name.ends_with(".ffn.gate.weight")
            && (!draft_extension || optiq)
            && shape.last().is_some_and(|width| width.is_multiple_of(32));
        if packed {
            let width = *shape.last().expect("matrix width");
            let format = if expert && dynamic {
                match (profile, name.ends_with(".w2.weight")) {
                    ("flash-2bit-dq", _) => affine(
                        if raw.ends_with(".gate_proj.weight") && !raw.starts_with("model.layers.3.")
                        {
                            32
                        } else {
                            64
                        },
                        2,
                    )?,
                    ("flash-2bit-m-dq", false) => affine(32, 2)?,
                    ("flash-2bit-m-dq", true) => affine(64, 2)?,
                    _ => affine(64, 3)?,
                }
            } else if expert && !mixed && !legacy {
                WeightQuantization::MxFp4
            } else if optiq && name.contains(".markov_head.") {
                affine(128, 3)?
            } else if mixed && name.ends_with(".wo_a.weight") {
                affine(128, 6)?
            } else if mixed && !expert {
                affine(
                    if width.is_multiple_of(64) { 64 } else { 32 },
                    if name.ends_with("wo_a.weight") { 6 } else { 8 },
                )?
            } else if !width.is_multiple_of(default.group_size() as usize) {
                affine(32, 8)?
            } else {
                default
            };
            let indexed = legacy && name.ends_with(".wo_a.weight");
            let stacked = !legacy && mixed && name.ends_with(".wo_a.weight");
            let storage = if indexed {
                shape[0] /= 2;
                vec![
                    raw.replace(".wo_a.", ".wo_a.0."),
                    raw.replace(".wo_a.", ".wo_a.1."),
                ]
            } else {
                if stacked {
                    shape[0] /= 2;
                    shape.insert(0, 2);
                }
                vec![raw]
            };
            for (group, raw) in storage.into_iter().enumerate() {
                let implicit_expert = expert && matches!(profile, "flash-8bit" | "pro-8bit");
                if (!implicit_expert && format != default)
                    || (expert
                        && (dense
                            || matches!(
                                profile,
                                "flash-4bit" | "flash-5bit" | "flash-6bit" | "pro-4bit"
                            )))
                {
                    let mut declaration = serde_json::to_value(format)?;
                    if format == WeightQuantization::NvFp4Block {
                        declaration["mode"] = "nvfp4".into();
                    }
                    quantization[raw.trim_end_matches(".weight")] = declaration;
                }
                for constraint in matrix_for_packed_words(
                    &raw,
                    std::iter::empty::<String>(),
                    shape.clone(),
                    format,
                    None,
                )? {
                    let (dtype, mut bytes) =
                        super::fixtures::mlx_fixture_bytes(&constraint, format, index + group)
                            .ok_or_else(|| {
                                anyhow::anyhow!("no encoded fixture for {}", constraint.key)
                            })?;
                    if split_groups && expert && dtype == Dtype::BF16 {
                        // Distinct group companions make the aligned-groups reference
                        // sensitive to the order in which the source groups repeat.
                        for (slot, item) in bytes.chunks_exact_mut(2).enumerate() {
                            let original = bf16::from_le_bytes([item[0], item[1]]).to_f32();
                            let value = original * (0.875 + (slot % 7) as f32 / 32.0);
                            item.copy_from_slice(&bf16::from_f32(value).to_le_bytes());
                        }
                    }
                    weights.push(SafeTensor {
                        name: constraint.key,
                        shape: constraint.shape,
                        dtype,
                        bytes,
                    });
                }
            }
        } else {
            let count = shape.iter().product::<usize>();
            let (dtype, bytes) = if name.ends_with(".tid2eid") {
                (
                    Dtype::I64,
                    (0..count)
                        .flat_map(|offset| ((offset % 4) as i64).to_le_bytes())
                        .collect(),
                )
            } else if name.contains(".hc_") || name.starts_with("hc_") {
                (
                    Dtype::F32,
                    dense_values(name, &shape, 128, index)
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect(),
                )
            } else {
                (
                    Dtype::BF16,
                    dense_values(name, &shape, 128, index)
                        .into_iter()
                        .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                        .collect(),
                )
            };
            weights.push(SafeTensor {
                name: raw,
                shape,
                dtype,
                bytes,
            });
        }
    }
    config["quantization"] = quantization.clone();
    config["quantization_config"] = quantization;
    let path = root.join(format!("deepseek-v4-mlx-{profile}"));
    write_safetensors(&path, &config, 2, true, &weights)?;
    let reference_checkpoint = if split_groups {
        let declaration = serde_json::to_value(affine(32, 2)?)?;
        for layer in 0..3 {
            let up = format!("model.layers.{layer}.ffn.switch_mlp.up_proj");
            config["quantization"][&up] = declaration.clone();
            for weight in &mut weights {
                if weight.name == format!("{up}.scales") || weight.name == format!("{up}.biases") {
                    let groups = weight.shape.last_mut().expect("affine group axis");
                    *groups *= 2;
                    let width = weight.dtype.bitsize() / 8;
                    weight.bytes = weight
                        .bytes
                        .chunks_exact(width)
                        .flat_map(|group| group.iter().chain(group).copied())
                        .collect();
                }
            }
        }
        config["quantization_config"] = config["quantization"].clone();
        let reference = root.join("deepseek-v4-mlx-aligned-groups");
        write_safetensors(&reference, &config, 2, true, &weights)?;
        reference
    } else {
        path.clone()
    };
    Ok(Fixture {
        checkpoint: path,
        reference_checkpoint,
        format: ArtifactFormat::SafeTensors,
        encoding: Encoding::V4Mlx(profile),
        family: "deepseek_v4",
        vocabulary: 64,
        shards: 2,
    })
}

pub(super) fn deepseek_v4_standalone_mlx_mtp(root: &Path) -> Result<Fixture> {
    use oi_kit_inference_checkpoint::{schema::matrix_for_packed_words, WeightQuantization};
    use serde_json::json;

    let mut target = deepseek_v4_mlx(root, "flash-bf16")?;
    let mut text: serde_json::Value =
        serde_json::from_slice(&std::fs::read(target.checkpoint.join("config.json"))?)?;
    let fields = text.as_object_mut().expect("DeepSeek fixture config");
    fields.remove("quantization");
    fields.remove("quantization_config");
    text["num_nextn_predict_layers"] = 1.into();
    text["compress_ratios"]
        .as_array_mut()
        .expect("DeepSeek layer schedule")
        .push(0.into());
    let declaration = resolve_model_config(&text)?;
    let mut quantization = json!({"group_size": 64, "bits": 8, "mode": "affine"});
    let mut weights = Vec::new();
    for (index, tensor) in declaration
        .architecture
        .checkpoint()
        .common_tensors
        .iter()
        .enumerate()
    {
        let Some(local) = tensor.key.strip_prefix("mtp.0.") else {
            continue;
        };
        let mut shape = tensor.shape.clone();
        let (mut name, format) = if let Some(tail) = local.strip_prefix("ffn.experts.") {
            let Some(projection) = tail.strip_prefix("0.") else {
                continue;
            };
            let slot = match projection {
                "w1.weight" => "gate_proj",
                "w3.weight" => "up_proj",
                "w2.weight" => "down_proj",
                _ => anyhow::bail!("unexpected V4 routed source {local}"),
            };
            shape.insert(0, 4);
            (
                format!("decoder.ffn.switch_mlp.{slot}.weight"),
                Some(WeightQuantization::MxFp4),
            )
        } else {
            let decoder = local.starts_with("attn.")
                || local.starts_with("ffn.")
                || local.starts_with("attn_norm.")
                || local.starts_with("ffn_norm.")
                || local.starts_with("hc_attn_")
                || local.starts_with("hc_ffn_");
            let name = if decoder {
                format!("decoder.{local}")
            } else {
                local.to_owned()
            };
            let format = (tensor.linear_format.is_some()
                && !local.contains("hc_")
                && local != "ffn.gate.weight")
                .then_some(WeightQuantization::MxFp8);
            (name, format)
        };
        for (canonical, physical) in [
            ("hc_head_", "hc_head."),
            (".hc_attn_", ".attn_hc."),
            (".hc_ffn_", ".ffn_hc."),
            (".shared_experts.w1.", ".shared_experts.gate_proj."),
            (".shared_experts.w2.", ".shared_experts.down_proj."),
            (".shared_experts.w3.", ".shared_experts.up_proj."),
            (".ffn.gate.bias", ".ffn.gate.e_score_correction_bias"),
        ] {
            name = name.replace(canonical, physical);
        }
        if let Some(format) = format {
            if name == "decoder.attn.wo_a.weight" {
                shape[0] /= 2;
                shape.insert(0, 2);
            }
            quantization[name.trim_end_matches(".weight")] = serde_json::to_value(format)?;
            for constraint in
                matrix_for_packed_words(&name, Vec::<String>::new(), shape, format, None)?
            {
                let (dtype, bytes) = super::fixtures::mlx_fixture_bytes(&constraint, format, index)
                    .ok_or_else(|| {
                        anyhow::anyhow!("no encoded MTP fixture for {}", constraint.key)
                    })?;
                weights.push(SafeTensor {
                    name: constraint.key,
                    shape: constraint.shape,
                    dtype,
                    bytes,
                });
            }
        } else {
            let values = dense_values(&name, &shape, 128, index);
            let (dtype, bytes) = if name.contains("_hc.")
                || name.starts_with("hc_head.")
                || name.ends_with("attn_sink")
                || name.ends_with("e_score_correction_bias")
            {
                (
                    Dtype::F32,
                    values.into_iter().flat_map(f32::to_le_bytes).collect(),
                )
            } else {
                (
                    Dtype::BF16,
                    values
                        .into_iter()
                        .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                        .collect(),
                )
            };
            weights.push(SafeTensor {
                name,
                shape,
                dtype,
                bytes,
            });
        }
    }
    let config = json!({
        "model_type": "deepseek_v4_mtp", "block_size": 2, "tie_word_embeddings": false,
        "text_config": text, "quantization": quantization
    });
    write_safetensors(
        &root.join("DeepSeek-V4-Flash-MTP-bf16"),
        &config,
        1,
        false,
        &weights,
    )?;
    target.encoding = Encoding::V4Mlx("flash-mtp");
    Ok(target)
}
