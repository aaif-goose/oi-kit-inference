use super::{
    fixtures::{dense_values, write_safetensors, write_safetensors_groups, SafeTensor},
    Encoding, Fixture,
};
use anyhow::{bail, Context, Result};
use half::bf16;
use oi_kit_inference_architectures::configuration::resolve_model_config;
use oi_kit_inference_checkpoint::{schema::StoredDtypeConstraint, StoredDtype};
use oi_kit_inference_core::ArtifactFormat;
use safetensors::Dtype;
use serde_json::json;
use std::{collections::BTreeMap, fs, path::Path};

pub(super) fn generate(root: &Path, fp8: bool) -> Result<Fixture> {
    generate_with_table(root, fp8, None, None)
}

pub(super) fn affine_table(root: &Path, bits: i32, flat_namespace: bool) -> Result<Fixture> {
    generate_with_table(root, false, Some((bits, flat_namespace)), None)
}

#[derive(Clone, Copy)]
pub(super) enum MlxEdition {
    Uniform4,
    OptiQ,
    Uniform4Mtp,
    Mixed4Mtp,
    Mixed6Mtp,
    Mixed8Mtp,
}

impl MlxEdition {
    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::Uniform4 => "MLX-AFFINE4",
            Self::OptiQ => "MLX-OPTIQ2",
            Self::Uniform4Mtp => "MLX-AFFINE4-MTP",
            Self::Mixed4Mtp => "MLX-OQ4-MTP",
            Self::Mixed6Mtp => "MLX-OQ6E-MTP",
            Self::Mixed8Mtp => "MLX-OQ8E-MTP",
        }
    }

    pub(super) const fn mtp(self) -> bool {
        !matches!(self, Self::Uniform4 | Self::OptiQ)
    }

    pub(super) const fn flat(self) -> bool {
        matches!(self, Self::OptiQ)
    }

    const fn retains_table_scale(self) -> bool {
        matches!(self, Self::Mixed4Mtp | Self::Mixed6Mtp | Self::Mixed8Mtp)
    }

    const fn default(self) -> (i32, i32) {
        match self {
            Self::Uniform4 | Self::Uniform4Mtp => (4, 32),
            Self::OptiQ | Self::Mixed4Mtp => (4, 64),
            Self::Mixed6Mtp => (6, 64),
            Self::Mixed8Mtp => (8, 64),
        }
    }

    fn affine(self, module: &str, width: usize) -> Option<(i32, i32)> {
        if module.starts_with("vision_tower.")
            || (module.ends_with(".mlp.gate") || module.ends_with(".mlp.shared_expert_gate"))
                && !matches!(self, Self::Uniform4 | Self::Uniform4Mtp)
            || matches!(self, Self::Uniform4Mtp)
                && matches!(module, "mtp.fc_embedding" | "mtp.fc_hidden")
        {
            return None;
        }
        let large_group = if width.is_multiple_of(128) { 128 } else { 64 };
        let format = match self {
            Self::Uniform4 | Self::Uniform4Mtp
                if module.ends_with(".mlp.gate") || module.ends_with(".mlp.shared_expert_gate") =>
            {
                (8, 64)
            }
            Self::OptiQ if module.ends_with(".linear_attn.in_proj_qkv") => (2, 64),
            Self::OptiQ if module.ends_with("lm_head") || module.ends_with(".embed_tokens") => {
                (8, 64)
            }
            Self::Mixed4Mtp if module.ends_with(".block_inject_weight") => (5, large_group),
            Self::Mixed4Mtp if module.ends_with(".linear_attn.in_proj_a") => (6, 64),
            Self::Mixed4Mtp | Self::Mixed6Mtp | Self::Mixed8Mtp
                if module.ends_with("lm_head") || module.ends_with(".embed_tokens") =>
            {
                (8, large_group)
            }
            _ => self.default(),
        };
        width.is_multiple_of(format.1 as usize).then_some(format)
    }
}

pub(super) fn mlx(root: &Path, edition: MlxEdition) -> Result<Fixture> {
    generate_with_table(
        root,
        false,
        Some((edition.default().0, edition.flat())),
        Some(edition),
    )
}

fn generate_with_table(
    root: &Path,
    fp8: bool,
    affine_table: Option<(i32, bool)>,
    mlx: Option<MlxEdition>,
) -> Result<Fixture> {
    let path = root.join("flash-next");
    let text = json!({
        "model_type": "qwen4_exp_text", "vocab_size": 64, "hidden_size": 64,
        "max_position_embeddings": 128, "eos_token_id": 2, "bos_token_id": 1,
        "num_hidden_layers": 2, "layer_types": ["linear_attention", "full_attention"],
        "rms_norm_eps": 1e-6, "hidden_act": "silu", "output_gate_type": "sigmoid",
        "hc_count": 4, "hc_lowrank": 16, "head_dim": 24,
        "rope_parameters": {
            "rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25,
            "mrope_interleaved": true, "mrope_section": [1, 1, 1]
        },
        "num_attention_heads": 4, "num_key_value_heads": 2, "indexer_n_heads": 4,
        "indexer_kv_heads": 1, "indexer_head_dim": 16, "indexer_budget": 4, "indexer_compress_ratio": 4,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
        "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "ple_layer_ids": [1], "ngram_size": 3, "heads_per_ngram": 2,
        "ngram_vocab_size_base": 16, "make_ngram_vocab_size_divisible_by": 8,
        "split_ngram_parts": 2, "ple_embed_dim": if affine_table.is_some() { 256 } else { 64 }, "ple_conv_kernel_size": 4,
        "mtp": {"hybrid": true, "num_hidden_layers": 1, "layer_types": ["full_attention"], "rope_theta": 10000000.0},
        "mtp_num_hidden_layers": 1, "tie_word_embeddings": false
    });
    let mut config = json!({
        "model_type": "qwen4_exp", "text_config": text, "bos_token_id": 1, "eos_token_id": 2,
        "image_token_id": 60, "video_token_id": 61, "vision_start_token_id": 62,
        "vision_end_token_id": 63,
        "vision_config": {
            "depth": 2, "hidden_size": 32, "intermediate_size": 64,
            "num_heads": 4, "num_position_embeddings": 16, "in_channels": 3,
            "patch_size": 2, "spatial_merge_size": 2, "temporal_patch_size": 2,
            "out_hidden_size": 64, "deepstack_visual_indexes": []
        }
    });
    if let Some(edition) = mlx {
        for key in [
            "hidden_size",
            "hc_lowrank",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
        ] {
            config["text_config"][key] = json!(128);
        }
        config["vision_config"]["out_hidden_size"] = json!(128);
        for key in [
            "head_dim",
            "indexer_head_dim",
            "linear_key_head_dim",
            "linear_value_head_dim",
        ] {
            config["text_config"][key] = json!(32);
        }
        config["text_config"]["rope_parameters"]["partial_rotary_factor"] = json!(0.1875);
        if !edition.mtp() {
            let text = config["text_config"]
                .as_object_mut()
                .context("missing text config")?;
            text.remove("mtp");
            text.insert("mtp_num_hidden_layers".into(), json!(0));
        }
    }
    if fp8 {
        // The released conversion packs the expert matrices independently,
        // keeps the other neural projections dense and encodes the lexical
        // table with its own single scale.
        let exclusions = [
            "lm_head",
            "model.visual",
            "model.embed_tokens",
            "model.hyper_connection_mixer",
            "model.layers.0.linear_attn",
            "model.layers.0.ple",
            "model.layers.1.self_attn",
            "mtp.fc_embedding",
            "mtp.fc_hidden",
            "mtp.hyper_connection_mixer",
            "mtp.layers.0.self_attn",
        ]
        .into_iter()
        .map(str::to_owned)
        .chain(
            ["model.layers.0", "model.layers.1", "mtp.layers.0"]
                .into_iter()
                .flat_map(|layer| {
                    [
                        "attn_hyper_connection",
                        "mlp_hyper_connection",
                        "mlp.gate",
                        "mlp.shared_expert",
                        "mlp.shared_expert_gate",
                    ]
                    .map(|slot| format!("{layer}.{slot}"))
                }),
        )
        .collect::<Vec<_>>();
        config["quantization_config"] = json!({
            "quant_method": "fp8", "activation_scheme": "dynamic", "weight_per_tensor": false,
            "act_per_tensor": false, "weight_block_size": [128,128],
            "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
            "modules_to_not_convert": exclusions,
        });
    }
    let table_namespace = match affine_table {
        Some((_, true)) => "model.layers.0.ple.ple_embedding",
        Some((_, false)) => "language_model.model.layers.0.ple.ple_embedding",
        None => "model.language_model.layers.0.ple.ple_embedding",
    };
    let resolved = resolve_model_config(&config)?;
    let plan = resolved.architecture.checkpoint();
    let mut sources = plan.common_tensors.iter().collect::<Vec<_>>();
    for group in plan.layout_groups.iter().filter(|group| group.required) {
        let layout = if fp8 { "separate" } else { "packed" };
        let variant = group
            .variants
            .iter()
            .find(|v| v.id == layout)
            .with_context(|| format!("no {layout} bank plan for {}", group.id))?;
        sources.extend(&variant.tensors);
    }

    let mut tensors = sources
        .into_iter()
        .enumerate()
        .map(|(index, source)| {
            let name = source
                .aliases
                .iter()
                .find(|name| name.starts_with("model.language_model."))
                .unwrap_or(&source.key);
            let floats = || dense_values(name, &source.shape, 64, index);
            let (dtype, bytes) = if source.dtype == StoredDtypeConstraint::Exact(StoredDtype::I64) {
                let values: &[i64] = match name.rsplit('.').next() {
                    Some("layer_multipliers") => {
                        &[0x35ef412191309, -0x57f123a46cf31, 0x25beed990124b]
                    }
                    Some("ngram_heads_vocab_sizes") => &[17, 19, 23, 29],
                    Some("ngram_heads_offsets") => &[0, 17, 36, 59],
                    _ => bail!("unknown lexical control {name}"),
                };
                (
                    Dtype::I64,
                    values.iter().flat_map(|x| x.to_le_bytes()).collect(),
                )
            } else if source.dtype == StoredDtypeConstraint::Exact(StoredDtype::F8E4M3) {
                (
                    Dtype::F8_E4M3,
                    fp8_values(source.shape.iter().product(), index),
                )
            } else if name.ends_with("_scale_inv") {
                let count = source.shape.iter().product();
                (
                    Dtype::F32,
                    (0..count).flat_map(|_| 0.125_f32.to_le_bytes()).collect(),
                )
            } else {
                (
                    Dtype::BF16,
                    floats()
                        .into_iter()
                        .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                        .collect(),
                )
            };
            let name = if name.contains(".ple.ple_embedding.") {
                format!(
                    "{table_namespace}.{}",
                    name.rsplit('.').next().expect("control name")
                )
            } else {
                name.clone()
            };
            Ok(SafeTensor {
                name,
                shape: source.shape.clone(),
                dtype,
                bytes,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let mut dense_reference = affine_table.map(|_| {
        tensors
            .iter()
            .map(|tensor| SafeTensor {
                name: tensor.name.clone(),
                shape: tensor.shape.clone(),
                dtype: tensor.dtype,
                bytes: tensor.bytes.clone(),
            })
            .collect::<Vec<_>>()
    });
    if let Some((_, flat_namespace)) = affine_table {
        for tensor in &mut tensors {
            if tensor.name.ends_with(".linear_attn.conv1d.weight")
                || tensor.name.ends_with(".ple.conv1d.weight")
            {
                tensor.shape.swap(1, 2);
            }
            if let Some(name) = tensor.name.strip_prefix("model.language_model.") {
                let root = if flat_namespace {
                    "model"
                } else {
                    "language_model.model"
                };
                tensor.name = format!("{root}.{name}");
            }
            if !flat_namespace && tensor.name.starts_with("lm_head.") {
                tensor.name = format!("language_model.{}", tensor.name);
            }
            let Some(name) = tensor.name.strip_prefix("model.visual.") else {
                continue;
            };
            if name == "patch_embed.proj.weight" {
                let [output, input, time, height, width] = tensor.shape.as_slice() else {
                    bail!("expected a rank-five patch kernel");
                };
                let volume = time * height * width;
                let canonical = std::mem::take(&mut tensor.bytes);
                for channel in 0..*output {
                    for position in 0..volume {
                        for component in 0..*input {
                            let offset = ((channel * input + component) * volume + position) * 2;
                            tensor
                                .bytes
                                .extend_from_slice(&canonical[offset..offset + 2]);
                        }
                    }
                }
                tensor.shape = vec![*output, *time, *height, *width, *input];
            }
            tensor.name = format!("vision_tower.{name}");
        }
    }
    let table = format!("{table_namespace}.ngram_embedding");
    let retains_table_scale = mlx.is_some_and(MlxEdition::retains_table_scale);
    let table_scale = if retains_table_scale { 0.125_f32 } else { 1.0 };
    for shard in 0..2 {
        let name = format!("{table}.shard_{shard}.weight");
        if let Some((bits, _)) = affine_table {
            use oi_kit_inference_checkpoint::{
                recipe::RecipeDtype, word_quantization, AffineQuantization, WeightQuantization,
            };
            let rows = 44;
            let width = 64;
            let shape = [rows, width];
            let quantization = WeightQuantization::Affine(AffineQuantization::new(32, bits)?);
            let geometry = quantization.packed_word_geometry(width)?;
            let max_code = (1usize << bits) - 1;
            let value = |index: usize| {
                let code = match index % 32 {
                    0 => 0,
                    31 => max_code,
                    _ => (index * 17 + shard * 13) & max_code,
                };
                (code as i32 - (max_code / 2) as i32) as f32 / 1024.0
            };
            dense_reference
                .as_mut()
                .expect("affine table has a reference")
                .push(SafeTensor {
                    name: name.clone(),
                    shape: shape.to_vec(),
                    dtype: Dtype::F32,
                    bytes: (0..rows * width)
                        .flat_map(|index| (value(index) * table_scale).to_le_bytes())
                        .collect(),
                });
            let packed =
                word_quantization::encode(rows, width, quantization, RecipeDtype::BF16, value)?;
            tensors.extend(
                [
                    ("weight", geometry.word_columns(), Dtype::U32),
                    ("scales", geometry.group_columns(), Dtype::BF16),
                    ("biases", geometry.group_columns(), Dtype::BF16),
                ]
                .into_iter()
                .zip(packed)
                .map(|((slot, columns, dtype), output)| SafeTensor {
                    name: format!("{table}.shards.{shard}.{slot}"),
                    shape: vec![rows, columns],
                    dtype,
                    bytes: output.bytes,
                }),
            );
            continue;
        }
        let shape = vec![44, 16];
        let (dtype, bytes) = if fp8 {
            (Dtype::F8_E4M3, fp8_values(shape.iter().product(), shard))
        } else {
            let bytes = dense_values(&name, &shape, 64, 800 + shard)
                .into_iter()
                .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                .collect();
            (Dtype::BF16, bytes)
        };
        tensors.push(SafeTensor {
            name,
            shape,
            dtype,
            bytes,
        });
    }
    if fp8 {
        tensors.push(SafeTensor {
            name: format!("{table}.weight_scale"),
            shape: vec![],
            dtype: Dtype::F32,
            bytes: 0.125_f32.to_le_bytes().to_vec(),
        });
    }
    if retains_table_scale {
        tensors.push(SafeTensor {
            name: format!("{table}.weight_scale"),
            shape: vec![1],
            dtype: Dtype::BF16,
            bytes: bf16::from_f32(table_scale).to_le_bytes().to_vec(),
        });
    }
    let mut output_config = config.clone();
    if let Some(edition) = mlx {
        let reference = dense_reference
            .as_mut()
            .context("MLX requires a dense reference")?;
        pack_mlx(&mut tensors, reference, edition, &mut output_config)?;
        if !edition.mtp() {
            output_config["text_config"]["mtp"] = json!({
                "hybrid": true, "num_hidden_layers": 1,
                "layer_types": ["full_attention"], "rope_theta": 10000000.0
            });
            output_config["text_config"]["mtp_num_hidden_layers"] = json!(1);
        }
    }
    let companion = match mlx {
        Some(MlxEdition::Uniform4Mtp) => Some(("model-mtp-00001-of-00001.safetensors", "mtp.")),
        Some(MlxEdition::OptiQ) => Some(("optiq/optiq_vision.safetensors", "vision_tower.")),
        _ => None,
    };
    if let Some((member, prefix)) = companion {
        let (companion, target): (Vec<_>, Vec<_>) = tensors
            .iter()
            .partition(|weight| weight.name.starts_with(prefix));
        write_safetensors_groups(
            &path,
            &output_config,
            true,
            BTreeMap::from([
                (member.into(), companion),
                ("model-00001-of-00001.safetensors".into(), target),
            ]),
        )?;
    } else {
        write_safetensors(&path, &output_config, 2, true, &tensors)?;
    }
    let processor = json!({
        "size": {"shortest_edge": 16, "longest_edge": 256}, "patch_size": 2,
        "temporal_patch_size": 2, "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        "fps": 2.0, "min_frames": 2, "max_frames": 4
    });
    for member in ["preprocessor_config.json", "video_preprocessor_config.json"] {
        fs::write(path.join(member), serde_json::to_vec(&processor)?)?;
    }
    let reference_checkpoint = if let Some(tensors) = dense_reference {
        let reference = root.join("flash-next-dense-table");
        write_safetensors(&reference, &config, 2, true, &tensors)?;
        for member in ["preprocessor_config.json", "video_preprocessor_config.json"] {
            fs::copy(path.join(member), reference.join(member))?;
        }
        reference
    } else {
        path.clone()
    };
    Ok(Fixture {
        checkpoint: path.clone(),
        reference_checkpoint,
        format: ArtifactFormat::SafeTensors,
        encoding: mlx.map_or_else(
            || {
                affine_table.map_or(
                    if fp8 {
                        Encoding::FlashNextFp8
                    } else {
                        Encoding::FlashNextBf16
                    },
                    |(bits, flat_namespace)| Encoding::FlashNextAffineTable(bits, flat_namespace),
                )
            },
            Encoding::FlashNextMlx,
        ),
        family: "qwen4_exp",
        vocabulary: 64,
        shards: 2,
    })
}

fn fp8_values(count: usize, salt: usize) -> Vec<u8> {
    (0..count)
        .map(|index| [0x24, 0x2d, 0xae, 0x30, 0xb5, 0x25, 0xb0][(index + salt) % 7])
        .collect()
}

fn pack_mlx(
    tensors: &mut Vec<SafeTensor>,
    reference: &mut [SafeTensor],
    edition: MlxEdition,
    config: &mut serde_json::Value,
) -> Result<()> {
    let (bits, group) = edition.default();
    let mut policy = json!({"mode": "affine", "bits": bits, "group_size": group});
    let affine_policy = |bits, group| json!({"mode": "affine", "bits": bits, "group_size": group});
    let originals = std::mem::take(tensors);
    // Dense-reference source keys precede the generated table shards in both lists.
    for (index, tensor) in originals.into_iter().enumerate() {
        let name = &tensor.name;
        if let Some((layer, slot)) = name.split_once(".mlp.experts.") {
            let [experts, output, input] = tensor.shape.as_slice() else {
                bail!("expected a generated packed expert bank");
            };
            let projections = match slot {
                "gate_up_proj" => vec![("gate_proj", output / 2), ("up_proj", output / 2)],
                "down_proj" => vec![("down_proj", *output)],
                _ => bail!("unexpected bank source {name}"),
            };
            let mut dense = Vec::new();
            for (projection, rows) in projections {
                let module = format!("{layer}.mlp.switch_mlp.{projection}");
                let (bits, group) = edition
                    .affine(&module, *input)
                    .context("packed expert format")?;
                let (packed, decoded) = mlx_matrix(
                    &module,
                    &[*experts, rows, *input],
                    bits,
                    group,
                    index + dense.len(),
                )?;
                tensors.extend(packed);
                policy[&module] = affine_policy(bits, group);
                dense.push(decoded);
            }
            reference[index].bytes.clear();
            for expert in 0..*experts {
                for projection in &dense {
                    let bytes = projection.len() / experts;
                    reference[index]
                        .bytes
                        .extend_from_slice(&projection[expert * bytes..(expert + 1) * bytes]);
                }
            }
        } else if name.contains(".ngram_embedding.shards.") {
            if let Some(module) = name.strip_suffix(".weight") {
                policy[module] = affine_policy(bits, 32);
            }
            tensors.push(tensor);
        } else if let Some((module, (bits, group))) = name
            .strip_suffix(".weight")
            .filter(|_| tensor.shape.len() == 2)
            .and_then(|module| {
                edition
                    .affine(module, tensor.shape[1])
                    .map(|format| (module, format))
            })
        {
            let (packed, decoded) = mlx_matrix(module, &tensor.shape, bits, group, index)?;
            reference[index].bytes = decoded;
            policy[module] = affine_policy(bits, group);
            tensors.extend(packed);
        } else {
            tensors.push(tensor);
        }
    }
    config["quantization"] = policy.clone();
    config["quantization_config"] = policy;
    Ok(())
}

fn mlx_matrix(
    module: &str,
    shape: &[usize],
    bits: i32,
    group: i32,
    salt: usize,
) -> Result<([SafeTensor; 3], Vec<u8>)> {
    use oi_kit_inference_checkpoint::{
        recipe::RecipeDtype, word_quantization, AffineQuantization, WeightQuantization,
    };
    let (&width, rows) = shape.split_last().context("missing MLX input width")?;
    let count = rows.iter().product::<usize>();
    let format = WeightQuantization::Affine(AffineQuantization::new(group, bits)?);
    let geometry = format.packed_word_geometry(width)?;
    let group = group as usize;
    let max_code = (1usize << bits) - 1;
    let step = 2.0_f32.powi(-bits - 4);
    let value = |index: usize| {
        let code = match index % group {
            0 => 0,
            end if end == group - 1 => max_code,
            _ => ((index * 37 + salt * 13) ^ (index / group * 7)) & max_code,
        };
        (code as i32 - (max_code / 2) as i32) as f32 * step
    };
    let encoded = word_quantization::encode(count, width, format, RecipeDtype::BF16, value)?;
    let encoded = [
        ("weight", geometry.word_columns(), Dtype::U32),
        ("scales", geometry.group_columns(), Dtype::BF16),
        ("biases", geometry.group_columns(), Dtype::BF16),
    ]
    .into_iter()
    .zip(encoded)
    .map(|((slot, columns, dtype), output)| {
        let mut shape = rows.to_vec();
        shape.push(columns);
        SafeTensor {
            name: format!("{module}.{slot}"),
            shape,
            dtype,
            bytes: output.bytes,
        }
    })
    .collect::<Vec<_>>()
    .try_into()
    .ok()
    .context("expected three affine operands")?;
    let dense = (0..count * width)
        .flat_map(|i| bf16::from_f32(value(i)).to_le_bytes())
        .collect();
    Ok((encoded, dense))
}
