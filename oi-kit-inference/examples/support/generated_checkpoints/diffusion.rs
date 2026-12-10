use super::{fixtures, ArtifactFormat, Encoding, Fixture};
use anyhow::{ensure, Context, Result};
use oi_kit_inference::api::{
    inspect_artifact, ArtifactSource, ChatInputRequest, ChatMessage, ChatPart, GenerationRequest,
    OutputMode, PreparedChatGenerationSettings, PreparedTextModel,
};
use super::backend;
use oi_kit_inference_core::{
    decoding::DecodingMode, ExecutionPlan, GenerationConfigOverrides,
};
use std::{fs, path::Path};

pub(super) fn generate_mlx(
    root: &Path,
    mut config: serde_json::Value,
    profile: &str,
) -> Result<Fixture> {
    use oi_kit_inference_architectures::diffusion_gemma::{self, FamilyConfig};
    use oi_kit_inference_checkpoint::schema::{
        AlternativeLayoutGroup, SafetensorsTensorConstraint,
    };
    use oi_kit_inference_checkpoint::{AffineQuantization, WeightQuantization};
    use serde_json::json;
    use std::collections::HashMap;

    let affine = |bits| AffineQuantization::new(64, bits).map(WeightQuantization::from);
    let optiq = profile == "optiq4";
    let (format, label) = match profile {
        "affine4" => (affine(4)?, "MLX-AFFINE4-G64"),
        "optiq4" => (affine(4)?, "MLX-OPTIQ4-G64"),
        "affine5" => (affine(5)?, "MLX-AFFINE5-G64"),
        "affine6" => (affine(6)?, "MLX-AFFINE6-G64"),
        "affine8" => (affine(8)?, "MLX-AFFINE8-G64"),
        "mxfp4" => (WeightQuantization::MxFp4, "MXFP4"),
        "mxfp8" => (WeightQuantization::MxFp8, "MXFP8"),
        "nvfp4" => (WeightQuantization::NvFp4Block, "NVFP4"),
        _ => anyhow::bail!("unknown DiffusionGemma MLX layout {profile}"),
    };
    let mut quantization = match format {
        WeightQuantization::MxFp4 => json!({"mode": "mxfp4", "group_size": 32, "bits": 4}),
        WeightQuantization::MxFp8 => json!({"mode": "mxfp8", "group_size": 32, "bits": 8}),
        WeightQuantization::NvFp4Block => json!({"mode": "nvfp4", "group_size": 16, "bits": 4}),
        WeightQuantization::Affine(bits) => {
            json!({"mode": "affine", "group_size": 64, "bits": bits.bits})
        }
        _ => unreachable!("MLX fixture format"),
    };
    let text = &mut config["text_config"];
    for (field, value) in [
        ("hidden_size", 64),
        ("intermediate_size", 64),
        ("moe_intermediate_size", 64),
        ("head_dim", 16),
        ("global_head_dim", 32),
    ] {
        text[field] = value.into();
    }
    if optiq {
        text["num_hidden_layers"] = 6.into();
        text["layer_types"] = json!([
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention"
        ]);
    }
    if config.get("vision_config").is_some() {
        config["vision_config"]["hidden_size"] = 64.into();
        config["vision_config"]["head_dim"] = 16.into();
    }
    let dense = FamilyConfig::from_hf_json(&serde_json::to_vec(&config)?)?;
    let plan = diffusion_gemma::safetensors_plan(&dense).map_err(anyhow::Error::msg)?;
    fn fused(
        group: &AlternativeLayoutGroup<SafetensorsTensorConstraint>,
    ) -> Result<&[SafetensorsTensorConstraint]> {
        group
            .variants
            .iter()
            .find(|variant| variant.id == "single fused gate and up")
            .map(|variant| variant.tensors.as_slice())
            .context("DiffusionGemma fused expert layout is missing")
    }
    let eight = affine(8)?;
    let mut formats = HashMap::new();
    for entry in plan.common_tensors.iter().chain(
        plan.layout_groups
            .iter()
            .map(fused)
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .flatten(),
    ) {
        let Some(module) = entry.key.strip_suffix(".weight") else {
            continue;
        };
        if !module.starts_with("model.decoder.")
            && module != "model.encoder.embed_vision.embedding_projection"
        {
            continue;
        }
        let selected = if optiq {
            if module.starts_with("model.encoder.") || entry.shape.len() < 2 {
                continue;
            }
            let narrow = module
                .strip_prefix("model.decoder.layers.")
                .and_then(|layer| layer.split_once('.'))
                .is_some_and(|(layer, projection)| match projection {
                    "experts.gate_up_proj" => layer != "0",
                    "experts.down_proj" => matches!(layer, "2" | "3" | "4"),
                    "self_attn.q_proj" => layer == "4",
                    _ => false,
                });
            let eligible = module == "model.decoder.embed_tokens"
                || [
                    "experts.gate_up_proj",
                    "experts.down_proj",
                    "router.proj",
                    "mlp.gate_proj",
                    "mlp.up_proj",
                    "mlp.down_proj",
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                    "self_conditioning.gate_proj",
                    "self_conditioning.up_proj",
                    "self_conditioning.down_proj",
                ]
                .iter()
                .any(|suffix| module.ends_with(suffix));
            if !eligible {
                continue;
            }
            if narrow {
                format
            } else {
                eight
            }
        } else if module.ends_with(".router.proj") || module.contains(".mlp.") {
            eight
        } else if module.contains(".self_attn.") || module == "model.decoder.embed_tokens" {
            if matches!(format, WeightQuantization::Affine(_)) {
                eight
            } else {
                format
            }
        } else if module.contains(".experts.")
            || module.contains(".self_conditioning.")
            || module == "model.encoder.embed_vision.embedding_projection"
        {
            format
        } else {
            continue;
        };
        if entry.shape.len() < 2 {
            continue;
        }
        if selected != format {
            quantization[module] = json!({"mode": "affine", "group_size": 64, "bits": 8});
        }
        formats.insert(entry.key.clone(), selected);
    }
    let admitted = dense.with_checkpoint_formats(
        formats
            .iter()
            .map(|(key, &fmt)| (diffusion_gemma::canonical_safetensors_target(key), fmt))
            .collect(),
    )?;
    let plan = diffusion_gemma::safetensors_plan(&admitted).map_err(anyhow::Error::msg)?;
    let mut weights = Vec::new();
    let expert_tensors = plan
        .layout_groups
        .iter()
        .map(fused)
        .collect::<Result<Vec<_>>>()?;
    for (index, tensor) in plan
        .common_tensors
        .iter()
        .chain(expert_tensors.into_iter().flatten())
        .enumerate()
    {
        let key = [".scales", ".biases"].iter().find_map(|suffix| {
            tensor
                .key
                .strip_suffix(suffix)
                .map(|name| format!("{name}.weight"))
        });
        let format = formats.get(key.as_deref().unwrap_or(&tensor.key));
        let (dtype, bytes) = if let Some(format) = format {
            fixtures::mlx_fixture_bytes(tensor, *format, index)
                .with_context(|| format!("unhandled MLX tensor {}", tensor.key))?
        } else {
            (
                safetensors::Dtype::BF16,
                fixtures::dense_values(&tensor.key, &tensor.shape, 64, index)
                    .into_iter()
                    .flat_map(|x| half::bf16::from_f32(x).to_le_bytes())
                    .collect(),
            )
        };
        weights.push(fixtures::SafeTensor {
            name: tensor.key.clone(),
            shape: tensor.shape.clone(),
            dtype,
            bytes,
        });
    }
    config["quantization"] = quantization.clone();
    config["quantization_config"] = quantization;
    // Generated weights may emit any row. Exercise both blocks independently of EOS.
    config
        .as_object_mut()
        .context("DiffusionGemma config must be an object")?
        .remove("eos_token_id");
    let path = root.join(format!("diffusion-gemma-mlx-{profile}"));
    let shards = if optiq {
        let (vision, text): (Vec<_>, Vec<_>) = weights.into_iter().partition(|weight| {
            weight.name.starts_with("model.encoder.vision_tower.")
                || weight.name.starts_with("model.encoder.embed_vision.")
        });
        fixtures::write_safetensors(&path, &config, 2, true, &text)?;
        let file = path.join("optiq/optiq_vision.safetensors");
        fs::create_dir(path.join("optiq"))?;
        let views = vision
            .iter()
            .map(|weight| {
                Ok((
                    weight
                        .name
                        .strip_prefix("model.")
                        .context("DiffusionGemma vision alias")?,
                    safetensors::tensor::TensorView::new(
                        weight.dtype,
                        weight.shape.clone(),
                        &weight.bytes,
                    )?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        safetensors::tensor::serialize_to_file(views, None, &file)?;
        fs::write(
            path.join("optiq_metadata.json"),
            serde_json::to_vec(&json!({
                "method": "optiq", "model_type": "diffusion", "vision_towers": "bf16"
            }))?,
        )?;
        compare_optiq_metadata_inspection(&path)?;
        3
    } else {
        fixtures::write_safetensors(&path, &config, 2, true, &weights)?;
        2
    };
    Ok(Fixture {
        checkpoint: path.clone(),
        reference_checkpoint: path,
        format: ArtifactFormat::SafeTensors,
        encoding: Encoding::DiffusionGemmaMlx(label),
        family: "diffusion_gemma",
        vocabulary: 64,
        shards,
    })
}

fn compare_optiq_metadata_inspection(path: &Path) -> Result<()> {
    use oi_kit_inference_architectures::configuration::MODEL_CONFIGURATIONS;
    use oi_kit_inference_core::artifact::{
        inspect_artifact_metadata, ArtifactMetadata, CheckpointMetadata, MetadataProvenance,
        SafetensorsHeader,
    };
    use std::{collections::BTreeMap, io::Read};

    let local = inspect_artifact(&ArtifactSource::new(path))?;
    let shards = local.safetensors_shards().context("missing OptiQ shards")?;
    let mut headers = Vec::new();
    for (member, path) in shards.logical_payload_paths() {
        let mut file = fs::File::open(path)?;
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix)?;
        let mut bytes = prefix.to_vec();
        file.take(u64::from_le_bytes(prefix)).read_to_end(&mut bytes)?;
        headers.push(SafetensorsHeader {
            member: member.clone(),
            bytes,
            file_len: fs::metadata(path)?.len(),
        });
    }
    let metadata = ArtifactMetadata {
        provenance: MetadataProvenance {
            source: "generated DiffusionGemma OptiQ".into(),
            revision: "fixture".into(),
        },
        checkpoint: CheckpointMetadata::SafeTensors {
            config: fs::read(path.join("config.json"))?,
            index: Some(fs::read(path.join("model.safetensors.index.json"))?),
            headers,
        },
        sidecars: BTreeMap::from([(
            "optiq_metadata.json".into(),
            fs::read(path.join("optiq_metadata.json"))?,
        )]),
    };
    let supplied = inspect_artifact_metadata(&metadata, &MODEL_CONFIGURATIONS)?;
    ensure!(
        supplied.tensors().len() == local.tensors().len()
            && supplied.tensors().descriptors().all(|supplied| {
                local.tensors().get(&supplied.name).is_some_and(|local| {
                    supplied.shape == local.shape
                        && supplied.dtype == local.dtype
                        && supplied.storage.as_ref().zip(local.storage.as_ref()).is_some_and(
                            |(supplied, local)| {
                                supplied.offset == local.offset && supplied.length == local.length
                            },
                        )
                })
            }),
        "supplied OptiQ headers disagree with local inspection"
    );
    Ok(())
}

pub(super) fn compare_generation(path: &Path, media: Option<ChatPart>) -> Result<()> {
    fs::write(
        if path.is_file() {
            path.parent().unwrap_or(path)
        } else {
            path
        }
        .join("chat_template.jinja"),
        "{{ messages[0].content }}",
    )?;
    let artifact = inspect_artifact(&ArtifactSource::new(path))?;
    let (device, factory) = backend::selection()?;
    let plan = ExecutionPlan::fully_resident(device);
    let mut session = PreparedTextModel::from_artifact(artifact, Default::default())?
        .select_execution_plan(&factory, &plan, Default::default())?
        .load()?;
    let input = || {
        let parts = [ChatPart::Text("A B C".into())]
            .into_iter()
            .chain(media.clone())
            .collect();
        ChatInputRequest {
            messages: vec![ChatMessage::User(parts)],
            ..Default::default()
        }
    };
    let settings = PreparedChatGenerationSettings {
        overrides: GenerationConfigOverrides {
            max_new_tokens: Some(8),
            ..Default::default()
        },
        decoding_mode: Some(DecodingMode::Diffusion { policy: None }),
        ..Default::default()
    };
    let prepared = session.model_mut().prepare_chat_input(input())?;
    if media.is_some() {
        let count = prepared.count();
        ensure!(
            count.media_positions > 0
                && count.model_positions == count.text_tokens + count.media_positions
        );
    }
    let (chat, payload) = prepared.into_parts();
    let ordinary = session.generate(GenerationRequest {
        input: payload.into_input(session.model(), &chat)?,
        output_mode: OutputMode::Text,
        settings,
        caller_stop_sequences: &[],
        cancellation: Default::default(),
        control_handle: None,
        on_event: |_| {},
    })?;
    let (chat, payload) = session
        .model_mut()
        .prepare_chat_input(input())?
        .into_parts();
    let controlled = session.with_controlled(
        GenerationRequest {
            input: payload.into_input(session.model(), &chat)?,
            output_mode: OutputMode::Text,
            settings,
            caller_stop_sequences: &[],
            cancellation: Default::default(),
            control_handle: None,
            on_event: |_| {},
        },
        Default::default(),
        |advance| {
            advance.step()?;
            advance.run()
        },
    )?;
    ensure!(
        ordinary.token_ids.len() > 4
            && ordinary.token_ids == controlled.token_ids
            && ordinary.finish_reason == controlled.finish_reason,
        "expected matching output across two diffusion blocks, got ordinary {:?} ({:?}) and controlled {:?} ({:?})",
        ordinary.token_ids,
        ordinary.finish_reason,
        controlled.token_ids,
        controlled.finish_reason
    );
    println!("compared diffusion token IDs {:?}", ordinary.token_ids);
    Ok(())
}
