use super::backend;
use super::fixtures::{
    dense_values, mlx_fixture_bytes, write_safetensors, write_safetensors_groups, SafeTensor,
    GEMMA4_MEDIA_CONTEXT,
};
use anyhow::{ensure, Context, Result};
use half::bf16;
use oi_kit_inference::api::{
    inspect_artifact, ArtifactSource, ChatInputRequest, ChatMessage, ChatPart, GenerationRequest,
    OutputMode, PreparedChatGenerationSettings, PreparedTextModel,
};
use oi_kit_inference_architectures::configuration::resolve_model_config;
use oi_kit_inference_checkpoint::{
    schema::{StoredDtypeConstraint, TensorRequirement},
    AffineQuantization, StoredDtype, WeightQuantization,
};
use oi_kit_inference_core::{
    ExecutionPlan, FinishReason, GenerationConfigOverrides, MediaCompanionSources, RgbImage, Video,
    VideoSampling,
};
use safetensors::Dtype;
use serde_json::json;
use std::{fs, path::Path};

#[derive(Clone, Copy)]
pub(super) enum QwenMlx {
    Uniform(i32),
    OptiQ,
    RoutedOptiQ,
}

impl QwenMlx {
    pub(super) const fn encoding(self) -> super::Encoding {
        match self {
            Self::Uniform(bits) => super::Encoding::MlxAffine(bits),
            Self::OptiQ | Self::RoutedOptiQ => super::Encoding::OptiQ4,
        }
    }

    const fn bits(self) -> i32 {
        match self {
            Self::Uniform(bits) => bits,
            Self::OptiQ | Self::RoutedOptiQ => 4,
        }
    }
}

fn qwen35_mlx_fixture_config(config: &mut serde_json::Value, mlx: QwenMlx) {
    let mut quantization = json!({"mode": "affine", "group_size": 64, "bits": mlx.bits()});
    if matches!(mlx, QwenMlx::OptiQ | QwenMlx::RoutedOptiQ) {
        let wide = json!({"bits": 8, "group_size": 64});
        quantization["language_model.model.embed_tokens"] = wide.clone();
        // Each distinct bit-width pattern in the pinned dense release, in first-use order.
        let dense_patterns: &[(bool, &[&str])] = &[
            (
                true,
                &[
                    "linear_attn.in_proj_qkv",
                    "linear_attn.in_proj_z",
                    "linear_attn.out_proj",
                ],
            ),
            (true, &["linear_attn.in_proj_qkv", "linear_attn.out_proj"]),
            (
                false,
                &["mlp.down_proj", "self_attn.o_proj", "self_attn.q_proj"],
            ),
            (
                true,
                &[
                    "linear_attn.in_proj_qkv",
                    "linear_attn.out_proj",
                    "mlp.up_proj",
                ],
            ),
            (false, &["self_attn.o_proj", "self_attn.v_proj"]),
            (
                true,
                &[
                    "linear_attn.in_proj_qkv",
                    "linear_attn.out_proj",
                    "mlp.down_proj",
                ],
            ),
            (
                false,
                &["mlp.up_proj", "self_attn.o_proj", "self_attn.v_proj"],
            ),
        ];
        let routed_patterns: &[(bool, &[&str])] = &[
            (
                true,
                &[
                    "linear_attn.in_proj_qkv",
                    "mlp.switch_mlp.gate_proj",
                    "mlp.switch_mlp.up_proj",
                    "mlp.switch_mlp.down_proj",
                ],
            ),
            (
                true,
                &[
                    "linear_attn.in_proj_qkv",
                    "mlp.switch_mlp.up_proj",
                    "mlp.switch_mlp.down_proj",
                ],
            ),
            (false, &["self_attn.q_proj", "mlp.switch_mlp.gate_proj"]),
            (true, &["linear_attn.in_proj_qkv"]),
            (false, &["self_attn.q_proj"]),
            (false, &[]),
            (true, &[]),
            (
                false,
                &[
                    "self_attn.q_proj",
                    "mlp.switch_mlp.gate_proj",
                    "mlp.switch_mlp.up_proj",
                    "mlp.switch_mlp.down_proj",
                ],
            ),
        ];
        let routed = matches!(mlx, QwenMlx::RoutedOptiQ);
        let patterns = if routed {
            routed_patterns
        } else {
            dense_patterns
        };
        if routed {
            quantization["language_model.lm_head"] = wide.clone();
            config["text_config"]["moe_intermediate_size"] = 64.into();
            config["text_config"]["shared_expert_intermediate_size"] = 64.into();
        }
        let schedule = patterns
            .iter()
            .map(|(recurrent, _)| {
                if *recurrent {
                    "linear_attention"
                } else {
                    "full_attention"
                }
            })
            .collect::<Vec<_>>();
        config["text_config"]["layer_types"] = json!(schedule);
        config["text_config"]["num_hidden_layers"] = patterns.len().into();
        for (layer, (recurrent, wide_modules)) in patterns.iter().enumerate() {
            if routed {
                for module in [
                    "mlp.gate",
                    "mlp.shared_expert_gate",
                    "mlp.shared_expert.gate_proj",
                    "mlp.shared_expert.up_proj",
                    "mlp.shared_expert.down_proj",
                ]
                .into_iter()
                .chain(
                    if *recurrent {
                        [
                            "linear_attn.in_proj_a",
                            "linear_attn.in_proj_b",
                            "linear_attn.in_proj_z",
                            "linear_attn.out_proj",
                        ]
                        .as_slice()
                    } else {
                        ["self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"].as_slice()
                    }
                    .iter()
                    .copied(),
                ) {
                    quantization[format!("language_model.model.layers.{layer}.{module}")] =
                        wide.clone();
                }
            }
            for module in *wide_modules {
                quantization[format!("language_model.model.layers.{layer}.{module}")] =
                    wide.clone();
            }
        }
    }
    config["quantization"] = quantization.clone();
    config["quantization_config"] = quantization;
}

pub(super) fn qwen(root: &Path, model_type: &str, fp8: bool, mlx: Option<QwenMlx>) -> Result<()> {
    let hybrid = matches!(model_type, "qwen3_5" | "qwen3_5_moe");
    let (path, _, _) = write_qwen(root, model_type, fp8, mlx)?;
    let family = if hybrid { "qwen3_5" } else { model_type };
    compare_media(&path, family, true)?;
    if hybrid && mlx.is_none() {
        super::speculative::compare_embedded(&path, 1)?;
    }
    Ok(())
}

/// Writes a Qwen vision-language release layout and returns its directory,
/// tensors and configuration.
fn write_qwen(
    root: &Path,
    model_type: &str,
    fp8: bool,
    mlx: Option<QwenMlx>,
) -> Result<(std::path::PathBuf, Vec<SafeTensor>, serde_json::Value)> {
    let path = root.join("qwen-vision");
    let moe = matches!(model_type, "qwen3_vl_moe" | "qwen3_5_moe");
    let hybrid = matches!(model_type, "qwen3_5" | "qwen3_5_moe");
    let text_type = match model_type {
        "qwen3_vl_moe" => "qwen3_vl_moe_text",
        "qwen3_5" => "qwen3_5_text",
        "qwen3_5_moe" => "qwen3_5_moe_text",
        _ => "qwen3_vl_text",
    };
    let mut config = json!({
        "model_type": model_type,
        "image_token_id": 60, "video_token_id": 61,
        "vision_start_token_id": 62, "vision_end_token_id": 63,
        "text_config": {
            "model_type": text_type, "vocab_size": 64, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 16, "rms_norm_eps": 1e-6, "max_position_embeddings": 128,
            "tie_word_embeddings": !moe, "rope_theta": 1000000.0, "bos_token_id": 1, "eos_token_id": 2,
            "rope_scaling": {"mrope_section": [4, 2, 2]},
        },
        "vision_config": {
            "depth": 2, "hidden_size": 32, "intermediate_size": 64,
            "num_heads": 4, "num_position_embeddings": 16, "in_channels": 3,
            "patch_size": 2, "spatial_merge_size": 2, "temporal_patch_size": 2,
            "out_hidden_size": 64, "deepstack_visual_indexes": [0],
        },
    });
    if moe {
        config["text_config"]["num_experts"] = 4.into();
        config["text_config"]["num_experts_per_tok"] = 2.into();
        config["text_config"]["moe_intermediate_size"] = 24.into();
        config["text_config"]["norm_topk_prob"] = true.into();
    }
    if hybrid {
        let hybrid_text = json!({
            "layer_types": ["linear_attention", "full_attention"],
            "linear_key_head_dim": 16, "linear_value_head_dim": 16,
            "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_conv_kernel_dim": 4, "mtp_num_hidden_layers": 1,
            "attn_output_gate": true,
            "rope_parameters": {
                "rope_type": "default", "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25, "mrope_interleaved": true, "mrope_section": [1, 1, 0]
            }
        });
        let text = config["text_config"].as_object_mut().expect("text config");
        text.remove("rope_scaling");
        text.extend(hybrid_text.as_object().expect("hybrid text config").clone());
        config["vision_config"]["deepstack_visual_indexes"] = json!([]);
        if moe {
            config["text_config"]["shared_expert_intermediate_size"] = 24.into();
        }
    }
    if fp8 {
        config["text_config"]["hidden_size"] = 128.into();
        config["text_config"]["linear_key_head_dim"] = 64.into();
        config["text_config"]["linear_value_head_dim"] = 64.into();
        config["vision_config"]["out_hidden_size"] = 128.into();
        config["quantization_config"] = json!({
            "quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic",
            "weight_block_size": [128, 128], "modules_to_not_convert": [
                "lm_head", "mtp.fc", "model.visual", "model.language_model.embed_tokens",
                "model.language_model.layers.0.linear_attn.in_proj_a",
                "model.language_model.layers.0.linear_attn.in_proj_b",
            ],
        });
    }
    let mut source_config = config.clone();
    if let Some(mlx) = mlx {
        qwen35_mlx_fixture_config(&mut config, mlx);
        source_config = config.clone();
        source_config["text_config"]["mtp_num_hidden_layers"] = 0.into();
    }
    let resolved = resolve_model_config(&source_config)?;
    let plan = resolved.architecture.checkpoint();
    let mut sources: Vec<_> = plan.common_tensors.iter().collect();
    for group in plan.layout_groups.iter().filter(|group| group.required) {
        let expected = if hybrid && group.id.ends_with(".experts storage") {
            if matches!(mlx, Some(QwenMlx::RoutedOptiQ)) {
                "mlx switch"
            } else if fp8 || group.id.starts_with("mtp.") {
                "independent"
            } else {
                "packed"
            }
        } else {
            "split"
        };
        let variant = match group.variants.as_slice() {
            [only] => Some(only),
            variants => variants.iter().find(|variant| variant.id == expected),
        };
        sources.extend(
            &variant
                .with_context(|| format!("no fixture layout for {}", group.id))?
                .tensors,
        );
    }
    let affine_formats = sources
        .iter()
        .filter_map(|tensor| {
            tensor
                .linear_format
                .and_then(|format| format.weight_quantization())
                .map(|format| (tensor.key.as_str(), format))
        })
        .collect::<std::collections::BTreeMap<_, _>>();
    let tensors = sources
        .iter()
        .copied()
        .filter(|entry| entry.requirement == TensorRequirement::Required)
        .enumerate()
        .map(|(index, entry)| {
            if let Some(mlx) = mlx {
                let (name, shape) = if let Some(key) = entry.key.strip_prefix("model.visual.") {
                    let mut shape = entry.shape.clone();
                    if key == "patch_embed.proj.weight" {
                        shape = vec![shape[0], shape[2], shape[3], shape[4], shape[1]];
                    }
                    (format!("vision_tower.{key}"), shape)
                } else {
                    let mut shape = entry.shape.clone();
                    if entry.key.ends_with(".linear_attn.conv1d.weight") {
                        shape.swap(1, 2);
                    }
                    (format!("language_model.{}", entry.key), shape)
                };
                let bit_width = entry
                    .linear_companion
                    .as_ref()
                    .and_then(|binding| affine_formats.get(binding.primary.as_str()))
                    .copied()
                    .or_else(|| affine_formats.get(entry.key.as_str()).copied())
                    .or_else(|| {
                        [".scales", ".biases"].iter().find_map(|suffix| {
                            entry.key.strip_suffix(suffix).and_then(|prefix| {
                                affine_formats
                                    .get(format!("{prefix}.weight").as_str())
                                    .copied()
                            })
                        })
                    })
                    .map_or(mlx.bits(), WeightQuantization::bits);
                let format = AffineQuantization::new(64, bit_width)?.into();
                let (dtype, bytes) = mlx_fixture_bytes(entry, format, index).unwrap_or_else(|| {
                    let values = dense_values(&entry.key, &shape, 64, index);
                    if entry.key.ends_with(".linear_attn.A_log") {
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
                return Ok(SafeTensor {
                    name,
                    shape,
                    dtype,
                    bytes,
                });
            }
            let full_precision = hybrid
                && !fp8
                && (entry.key.ends_with(".linear_attn.A_log")
                    || entry.key.ends_with(".linear_attn.norm.weight"));
            let stored = if fp8 && entry.dtype.accepts(&StoredDtype::F8E4M3) {
                StoredDtype::F8E4M3
            } else if full_precision {
                StoredDtype::F32
            } else {
                StoredDtype::BF16
            };
            ensure!(
                entry.dtype.accepts(&stored),
                "unexpected source dtype for {}",
                entry.key
            );
            let values = || dense_values(&entry.key, &entry.shape, 64, index);
            let (dtype, bytes) = if stored == StoredDtype::F8E4M3 {
                (
                    Dtype::F8_E4M3,
                    (0..entry.shape.iter().product())
                        .map(|offset: usize| {
                            let magnitude = 0x19 + (offset * 13 + offset / 7 + index) % 18;
                            (magnitude | ((offset + offset / 11) % 2 * 128)) as u8
                        })
                        .collect(),
                )
            } else if entry.key.ends_with(".weight_scale_inv") {
                (
                    Dtype::BF16,
                    (0..entry.shape.iter().product())
                        .flat_map(|offset| {
                            bf16::from_f32((1 + (offset + index) % 3) as f32 / 64.0).to_le_bytes()
                        })
                        .collect(),
                )
            } else if full_precision {
                (
                    Dtype::F32,
                    values().into_iter().flat_map(f32::to_le_bytes).collect(),
                )
            } else {
                (
                    Dtype::BF16,
                    values()
                        .into_iter()
                        .flat_map(|value| bf16::from_f32(value).to_le_bytes())
                        .collect(),
                )
            };
            let physical = if hybrid && entry.key.starts_with("model.") {
                entry
                    .aliases
                    .iter()
                    .find(|name| name.starts_with("model.language_model."))
                    .unwrap_or(&entry.key)
            } else {
                &entry.key
            };
            Ok(SafeTensor {
                name: physical.clone(),
                shape: entry.shape.clone(),
                dtype,
                bytes,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    if fp8 {
        let mut groups = std::collections::BTreeMap::<String, Vec<_>>::new();
        for tensor in &tensors {
            let member = if tensor.name.starts_with("mtp.") {
                "mtp.safetensors".to_owned()
            } else if let Some((layer, _)) = tensor
                .name
                .strip_prefix("model.language_model.layers.")
                .and_then(|name| name.split_once('.'))
            {
                format!("layers-{layer}.safetensors")
            } else {
                "model.safetensors".to_owned()
            };
            groups.entry(member).or_default().push(tensor);
        }
        ensure!(
            groups.contains_key("mtp.safetensors"),
            "missing indexed MTP shard"
        );
        write_safetensors_groups(&path, &config, true, groups)?;
    } else {
        let shards = if moe { 2 } else { 1 };
        write_safetensors(&path, &config, shards, moe || hybrid, &tensors)?;
    }
    let processor = json!({
        "size": {"shortest_edge": 16, "longest_edge": 256},
        "patch_size": 2, "temporal_patch_size": 2, "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        "fps": 2.0, "min_frames": 2, "max_frames": 4
    });
    for member in ["preprocessor_config.json", "video_preprocessor_config.json"] {
        fs::write(path.join(member), serde_json::to_vec(&processor)?)?;
    }
    Ok((path, tensors, config))
}

/// Compares the text view of a composite Qwen3.5 release layout with the
/// same text weights published alone.
///
/// Expectations follow the selected backend's media facts: the default keeps
/// the vision tower only where image tensors can be prepared.
pub(super) fn qwen_text_view(root: &Path, model_type: &str, fp8: bool) -> Result<()> {
    use oi_kit_inference_core::{InspectionReadiness, InputModality};
    use oi_kit_inference_runtime::{
        DraftingLoadRequest, MediaExecutionPolicy, MediaLoadRequest, NormalizedLoadRequest,
        PreparationMechanismProvider, ProcessorSelectionRequest,
    };
    let (path, tensors, config) = write_qwen(root, model_type, fp8, None)?;
    let index: serde_json::Value =
        serde_json::from_slice(&fs::read(path.join("model.safetensors.index.json"))?)?;
    let members = index["weight_map"]
        .as_object()
        .context("composite weight map")?;
    let mut shards = std::collections::BTreeMap::<&str, (bool, bool)>::new();
    for (name, member) in members {
        let entry = shards
            .entry(member.as_str().context("weight map member")?)
            .or_default();
        if name.starts_with("model.visual.") {
            entry.0 = true;
        } else {
            entry.1 = true;
        }
    }
    ensure!(
        shards.values().any(|&(visual, text)| visual && text),
        "no composite shard holds both text and vision tensors"
    );

    // The same encoded text tensors under a promoted text configuration.
    let mut text_config = config["text_config"].clone();
    if let Some(quantization) = config.get("quantization_config") {
        text_config["quantization_config"] = quantization.clone();
    }
    let text_plan = resolve_model_config(&text_config)?;
    let text_names = {
        let plan = text_plan.architecture.checkpoint();
        plan.common_tensors
            .iter()
            .chain(
                plan.layout_groups
                    .iter()
                    .flat_map(|group| &group.variants)
                    .flat_map(|variant| &variant.tensors),
            )
            .flat_map(|tensor| std::iter::once(&tensor.key).chain(&tensor.aliases))
            .cloned()
            .collect::<std::collections::BTreeSet<_>>()
    };
    let text_tensors = tensors
        .iter()
        .filter(|tensor| text_names.contains(&tensor.name))
        .collect::<Vec<_>>();
    let media = tensors
        .iter()
        .filter(|tensor| tensor.name.starts_with("model.visual."))
        .count();
    ensure!(
        media > 0 && text_tensors.len() + media == tensors.len(),
        "the text configuration claims {} of {} non-vision tensors",
        text_tensors.len(),
        tensors.len() - media
    );
    let reference_path = root.join("qwen-text");
    super::fixtures::write_safetensors_groups(
        &reference_path,
        &text_config,
        true,
        std::collections::BTreeMap::from([("model.safetensors".to_owned(), text_tensors)]),
    )?;
    let encoding = if fp8 {
        super::Encoding::BlockFp8
    } else {
        super::Encoding::Bf16
    };
    let fixture = |checkpoint: &Path, shards: usize| super::Fixture {
        checkpoint: checkpoint.to_owned(),
        reference_checkpoint: checkpoint.to_owned(),
        format: oi_kit_inference_core::ArtifactFormat::SafeTensors,
        encoding,
        family: "qwen3_5",
        vocabulary: 64,
        shards,
    };
    let composite = fixture(&path, shards.len());
    let reference = fixture(&reference_path, 1);

    let (device, factory) = backend::selection()?;
    let mechanisms = oi_kit_inference_core::preparation::PlanMechanismFacts::preparation_mechanisms(
        &factory,
        Some(&device),
    );
    let media_features =
        oi_kit_inference_core::preparation::PlanMechanismFacts::media_features(&factory);
    let media_kept = PreparationMechanismProvider::processor_capabilities(&mechanisms)
        .prepared_modalities()
        .contains(&InputModality::Image);
    let disabled = NormalizedLoadRequest::default()
        .with_media_execution(MediaLoadRequest::Disabled)
        .with_drafting(DraftingLoadRequest::Disabled);
    let inspect = |checkpoint: &Path, request: &NormalizedLoadRequest| {
        oi_kit_inference_architectures::inspect_model(
            checkpoint,
            request,
            &mechanisms,
            media_features,
        )
    };
    let materialized = |outcome: &oi_kit_inference_architectures::ModelInspectionOutcome| {
        outcome
            .report()
            .resources
            .materialized_parameter_bytes
            .value()
            .copied()
            .context("selected parameter bytes")
    };
    super::conformance("optional_media", "text", || {
        let plan = ExecutionPlan::fully_resident(device.clone());
        let default = oi_kit_inference::api::inspect_execution(&factory, &path, &plan, None)?;
        let selected = default
            .selected()
            .with_context(|| format!("default selection: {:?}", default.report().issues))?;
        let processor = selected.preparation().execution().processor().is_some();
        ensure!(
            processor == media_kept,
            "default load kept a processor: {processor}, image preparation reported: {media_kept}"
        );
        if !media_kept {
            ensure!(
                default.report().multimodal == InspectionReadiness::Unsupported,
                "text fallback reports {:?}",
                default.report().multimodal
            );
        }
        let view = inspect(&path, &disabled);
        let selected = view
            .selected()
            .with_context(|| format!("disabled media: {:?}", view.report().issues))?;
        ensure!(
            selected.preparation().execution().processor().is_none(),
            "disabled media selected a processor"
        );
        let required = NormalizedLoadRequest::default().with_media_execution(
            MediaLoadRequest::Required(MediaExecutionPolicy::new(
                ProcessorSelectionRequest::new([InputModality::Image]),
            )?),
        );
        ensure!(
            inspect(&path, &required).selected().is_none(),
            "required image execution was admitted as text"
        );
        let text = inspect(&reference_path, &disabled);
        ensure!(
            materialized(&view)? == materialized(&text)?,
            "text view materializes {} bytes, the text weights alone {}",
            materialized(&view)?,
            materialized(&text)?
        );
        if media_kept {
            ensure!(
                materialized(&view)? < materialized(&default)?,
                "the text view does not exclude the vision tower"
            );
        }
        Ok(())
    })?;

    let prefix = [1, 17, 7, 4, 17];
    let continuation = [21, 12, 31, 4];
    let rows = |runtime: &mut backend::Runtime| -> Result<Vec<Vec<f32>>> {
        let scores = super::prefill(runtime, &prefix)?;
        let rows = super::cached_rows(runtime, scores, &continuation)?;
        super::prefill::with_earlier_rows(runtime, &prefix, rows)
    };
    let direct = |request: NormalizedLoadRequest| -> Result<Option<backend::Runtime>> {
        backend::direct_runtime(inspect_artifact(&ArtifactSource::new(&path))?, request)
    };
    let expected = rows(&mut super::load(&reference_path, &reference, false)?)?;
    // Without a direct load the view itself never executes here, so the
    // default plan load stands in and the view-only checks are not recorded.
    let (view_rows, direct_view) = match direct(disabled.clone())? {
        Some(mut runtime) => (rows(&mut runtime)?, true),
        None => (rows(&mut super::load(&path, &composite, false)?)?, false),
    };
    super::check("storage_equivalence", "text", || {
        let label = if direct_view {
            "text view"
        } else {
            "default plan load"
        };
        compare_text_rows(label, &view_rows, &expected)?;
        if !media_kept {
            let fallback = rows(&mut super::load(&path, &composite, false)?)?;
            compare_text_rows("automatic text fallback", &fallback, &expected)?;
        }
        Ok(())
    });
    super::check("publisher_fp32", "text", || {
        super::publisher(&path, "qwen3_5", &prefix, &continuation, &view_rows, "text")
    });
    if !direct_view {
        println!("text view: no direct load on this backend; bounded_residency and controlled_session not run");
        return Ok(());
    }
    super::conformance("bounded_residency", "text", || {
        use oi_kit_inference_runtime::{
            DenseDiskStreamLoadOptions, LayerWeightResidency, WeightResidency,
        };
        for (label, layers) in [
            (
                "host layerwise",
                LayerWeightResidency::LayerwiseHost(Default::default()),
            ),
            (
                "dense disk stream",
                LayerWeightResidency::DenseDiskStream(DenseDiskStreamLoadOptions::new(
                    1 << 20,
                    1 << 20,
                    2,
                    1,
                )?),
            ),
        ] {
            let request = disabled
                .clone()
                .with_weight_residency(WeightResidency::with_layers(layers));
            let mut runtime = direct(request)?.context("no direct bounded text view load")?;
            compare_text_rows(label, &rows(&mut runtime)?, &view_rows)?;
        }
        Ok(())
    })?;
    super::conformance("controlled_session", "text", || {
        let prepared = PreparedTextModel::from_artifact(
            inspect_artifact(&ArtifactSource::new(&path))?,
            Default::default(),
        )?;
        let mut model = backend::direct_model(prepared, disabled.clone())?
            .context("no direct text view model")?;
        controlled_text_parity(&mut model)
    })
}

/// Exact greedy IDs and row agreement of a text view with its reference.
fn compare_text_rows(check: &str, actual: &[Vec<f32>], expected: &[Vec<f32>]) -> Result<()> {
    ensure!(
        actual.len() == expected.len() && !actual.is_empty(),
        "{check}: {} rows, reference {}",
        actual.len(),
        expected.len()
    );
    let mut maximum = 0_f32;
    for (step, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let (id, expected_id) = (super::greedy(actual), super::greedy(expected));
        ensure!(
            id == expected_id,
            "{check}: greedy {id} versus {expected_id} at step {step}"
        );
        maximum = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .fold(maximum, f32::max);
        super::compare_row(check, step, actual, expected.clone())?;
    }
    println!("{check}: maximum absolute row difference {maximum:e}");
    Ok(())
}

/// Controlled advancement and uninterrupted generation emit the same IDs.
fn controlled_text_parity<B, I>(
    model: &mut oi_kit_inference::api::LoadedModel<B, I>,
) -> Result<()>
where
    B: oi_kit_inference_core::TextGenerationBackend,
    I: oi_kit_inference_core::TextExecutionSession<B>
        + oi_kit_inference_core::ModelCapabilitySession<B>
        + oi_kit_inference_core::AutomaticPromptCacheSession<B>
        + oi_kit_inference_core::MultimodalPreparationSession<B>,
{
    let input = || ChatInputRequest {
        messages: vec![ChatMessage::User(vec![ChatPart::Text(
            "ABCDEFGHIJKLM".into(),
        )])],
        ..Default::default()
    };
    let settings = PreparedChatGenerationSettings {
        overrides: GenerationConfigOverrides {
            max_new_tokens: Some(6),
            temperature: Some(0.0),
            ..Default::default()
        },
        ..Default::default()
    };
    // The chat only supplies the output contract for these fixture IDs.
    model.set_chat_template(Some(
        "{% for message in messages %}{{ message.content }}{% endfor %}"
            .to_owned()
            .into(),
    ));
    let mut outputs = Vec::new();
    for controlled in [false, true] {
        let (chat, payload) = model.prepare_chat_input(input())?.into_parts();
        let request = GenerationRequest {
            input: payload.into_input(model, &chat)?,
            output_mode: OutputMode::Text,
            settings: settings.clone(),
            caller_stop_sequences: &[],
            cancellation: Default::default(),
            control_handle: None,
            on_event: |_| {},
        };
        let mut session = model.session();
        let output = if controlled {
            session.with_controlled(request, Default::default(), |advance| advance.run())?
        } else {
            session.generate(request)?
        };
        outputs.push((output.token_ids, output.finish_reason));
    }
    ensure!(!outputs[0].0.is_empty(), "text generation emitted no IDs");
    ensure!(
        outputs[0] == outputs[1],
        "controlled text output differs from uninterrupted generation"
    );
    println!("controlled text view token IDs {:?}", outputs[0].0);
    Ok(())
}

pub(super) fn qwen3_vl_gguf(
    root: &Path,
    moe: bool,
    publication: Option<super::packed_profiles::QwenVlGgufProfile>,
    projector_encoding: oi_kit_inference_gguf::GgmlType,
) -> Result<()> {
    use oi_kit_inference_architectures::qwen::{self, TextConfigContext};
    use oi_kit_inference_gguf::{GgmlType, MetadataArray, MetadataValue as V};
    use std::collections::{BTreeMap, BTreeSet};

    let (architecture, family, context) = if moe {
        ("qwen3vlmoe", "qwen3_vl_moe", TextConfigContext::Qwen3VlMoe)
    } else {
        ("qwen3vl", "qwen3_vl", TextConfigContext::Qwen3Vl)
    };
    let path = root.join("qwen3-vl.gguf");
    let projector = root.join("mmproj-qwen3-vl.gguf");
    let width = if publication.is_some() { 256 } else { 64 };
    let head_dim = if publication.is_some() { 64 } else { 32 };
    let layers = publication.as_ref().map_or(3, |p| p.layer_count as u32);
    let mut metadata = super::packed_profiles::text_gguf_metadata(
        architecture,
        publication.as_ref().map_or(7, |p| p.file_type),
        "qwen2",
    );
    let mut tokens = super::fixtures::vocabulary();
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
    for (field, value) in [
        ("embedding_length", width),
        ("feed_forward_length", width * 2),
        ("block_count", layers),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", head_dim),
        ("attention.value_length", head_dim),
        ("context_length", 128),
        ("vocab_size", 64),
        ("n_deepstack_layers", 3),
    ] {
        metadata.insert(format!("{architecture}.{field}"), V::Uint32(value));
    }
    if moe {
        for (field, value) in [
            ("expert_count", 4),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", 64),
        ] {
            metadata.insert(format!("{architecture}.{field}"), V::Uint32(value));
        }
    }
    metadata.insert(
        format!("{architecture}.attention.layer_norm_rms_epsilon"),
        V::Float32(1e-6),
    );
    metadata.insert(
        format!("{architecture}.rope.freq_base"),
        V::Float32(5_000_000.0),
    );
    metadata.insert(
        format!("{architecture}.rope.dimension_sections"),
        V::Array(MetadataArray::Int32(
            if publication.is_some() {
                [12, 10, 10, 0]
            } else {
                [6, 5, 5, 0]
            }
            .into(),
        )),
    );

    let output: BTreeSet<String> = publication.as_ref().map_or_else(
        || moe.then(|| "output.weight".into()).into_iter().collect(),
        |p| p.encodings.keys().cloned().collect(),
    );
    let text = qwen::model_args_from_gguf_catalog_with_context(
        &output,
        &metadata.clone().into_iter().collect(),
        context,
    )?;
    let mut text_plan =
        qwen::gguf_plan(&qwen::Declaration::new(text.clone())?).map_err(anyhow::Error::msg)?;
    if let Some(p) = &publication {
        super::packed_profiles::apply_published_encodings(p.label, &mut text_plan, &p.encodings)?;
    }
    super::fixtures::write_schema_gguf_shards(&path, None, &metadata, &text_plan, |tensor| {
        if let Some(p) = &publication {
            GgmlType::from_code(p.encodings[&tensor.key])
        } else if tensor.shape.len() == 1 || tensor.key.ends_with("ffn_gate_inp.weight") {
            GgmlType::F32
        } else {
            GgmlType::Q8_0
        }
    })?;

    let projector_file_type = match projector_encoding {
        GgmlType::Bf16 => 32,
        GgmlType::F16 => 1,
        GgmlType::F32 => 0,
        _ => 7,
    };
    let mut vision_metadata = BTreeMap::from([
        ("general.architecture".into(), V::String("clip".into())),
        ("general.type".into(), V::String("mmproj".into())),
        ("general.file_type".into(), V::Uint32(projector_file_type)),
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
            V::Array(MetadataArray::Bool([true, true, true].into())),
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
        ("projection_dim", width),
        ("image_size", 8),
        ("image_min_pixels", 16),
        ("image_max_pixels", 256),
        ("patch_size", 2),
        ("embedding_length", 32),
        ("feed_forward_length", if moe { 80 } else { 64 }),
        ("block_count", 3),
        ("attention.head_count", 4),
        ("spatial_merge_size", 2),
    ] {
        vision_metadata.insert(format!("clip.vision.{field}"), V::Uint32(value));
    }
    struct ProjectorGeometry;
    impl qwen::vision::VisionGgufCatalog for ProjectorGeometry {
        fn shape(&self, name: &str) -> Option<Vec<usize>> {
            (name == "v.position_embd.weight").then(|| vec![16, 32])
        }
    }
    let vision = qwen::vl::vision_config_from_gguf_catalog(
        &ProjectorGeometry,
        &vision_metadata.clone().into_iter().collect(),
    )?;
    let media =
        qwen::vl::model_args_from_gguf_parts(text, &metadata.into_iter().collect(), vision)?
            .with_media_token_ids(60, 61)?;
    let vision_plan = qwen::vl::projector_gguf_plan(&qwen::vl::Declaration::new(media)?)
        .map_err(anyhow::Error::msg)?;
    super::fixtures::write_schema_gguf_shards(
        &projector,
        None,
        &vision_metadata,
        &vision_plan,
        |tensor| {
            use oi_kit_inference_checkpoint::schema::{GgufTypeConstraint, TensorOperation};
            let moe_down = moe && tensor.key.starts_with("v.blk.") && tensor.key.ends_with(".ffn_down.weight");
            let f16_patch = projector_encoding == GgmlType::F16
                && tensor.key.starts_with("v.patch_embd.weight");
            if moe_down || f16_patch {
                GgmlType::F16
            } else if tensor.encoding == GgufTypeConstraint::OperationClass(TensorOperation::Matrix)
                && tensor.key != "v.position_embd.weight"
            {
                projector_encoding
            } else {
                GgmlType::F32
            }
        },
    )?;
    compare_media(&path, family, true)
}

pub(super) fn lfm3(root: &Path, backbone: Option<super::Encoding>) -> Result<()> {
    let path = root.join("lfm3-vision");
    let mut config = json!({
        "model_type": "lfm3_vl", "architectures": ["Lfm3VlForConditionalGeneration"],
        "tie_word_embeddings": true, "bos_token_id": 1, "eos_token_id": 2,
        "image_token_id": 60, "video_token_id": 61,
        "vision_start_token_id": 62, "vision_end_token_id": 63,
        "downsample_factor": 2, "projector_hidden_size": 64,
        "projector_bias": true, "projector_hidden_act": "gelu", "projector_layer_norm_eps": 1e-6,
        "text_config": {
            "model_type": "lfm3", "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 8, "norm_eps": 1e-5, "max_position_embeddings": 128,
            "tie_word_embeddings": true, "bos_token_id": 1, "eos_token_id": 2,
            "conv_L_cache": 7, "conv_bias": false, "use_sandwich_norm": true,
            "sliding_window": 4, "layer_types": ["conv", "sliding_attention", "full_attention"],
            "rope_parameters": {
                "full_attention": {"rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 0.5},
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}
            }
        },
        "vision_config": {
            "model_type": "lfm3_vl_vision", "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "layer_types": ["conv", "full_attention"], "in_channels": 3,
            "patch_size": 2, "spatial_merge_size": 2, "temporal_patch_size": 2,
            "conv_kernel_size": 3, "norm_eps": 1e-5,
            "rope_parameters": {"rope_type": "axial", "rope_theta": 1000000.0}
        }
    });
    let main_file = if matches!(backbone, Some(super::Encoding::Lfm3OptiQ)) {
        config["text_config"] = super::fixtures::lfm3_text_config(64);
        lfm3_optiq_safetensors(&path, &mut config)?;
        path.clone()
    } else if let Some(encoding) = backbone {
        let projector = match encoding {
            super::Encoding::GgufF16 | super::Encoding::GgufBf16 => encoding,
            _ => super::Encoding::Q8,
        };
        config["text_config"] =
            super::fixtures::lfm3_text_config(super::fixtures::lfm3_width(encoding));
        fs::create_dir(&path)?;
        let fixture = super::fixtures::lfm3_backbone_gguf(&path, encoding, true)?;
        super::fixtures::lfm3_projector_gguf(
            &path.join(format!("mmproj-LFM3-VL-{}.gguf", projector.label())),
            &config,
            projector,
        )?;
        fs::write(path.join("config.json"), serde_json::to_vec(&config)?)?;
        fixture.checkpoint
    } else {
        let resolved = resolve_model_config(&config)?;
        let plan = resolved.architecture.checkpoint();
        ensure!(
            plan.layout_groups.is_empty(),
            "unexpected LFM3 VL layout alternatives"
        );
        let tensors = plan
            .common_tensors
            .iter()
            .filter(|entry| entry.requirement == TensorRequirement::Required)
            .enumerate()
            .map(|(index, entry)| {
                ensure!(
                    entry.dtype.accepts(&StoredDtype::BF16),
                    "unexpected dtype for {}",
                    entry.key
                );
                Ok(SafeTensor {
                    name: entry.key.clone(),
                    shape: entry.shape.clone(),
                    dtype: Dtype::BF16,
                    bytes: dense_values(&entry.key, &entry.shape, 32, index)
                        .into_iter()
                        .flat_map(|value| bf16::from_f32(value).to_le_bytes())
                        .collect(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        write_safetensors(&path, &config, 1, false, &tensors)?;
        path.clone()
    };
    let image = json!({
        "size": {"shortest_edge": 16, "longest_edge": 256}, "patch_size": 2,
        "merge_size": 2, "temporal_patch_size": 2, "rescale_factor": 1.0 / 255.0,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]
    });
    let mut video = image.clone();
    video["fps"] = 2.0.into();
    video["min_frames"] = 2.into();
    video["max_frames"] = 4.into();
    video["max_video_tokens"] = 8.into();
    video["cap_pixels_per_frame"] = false.into();
    fs::write(
        path.join("processor_config.json"),
        serde_json::to_vec(&json!({"image_processor": image, "video_processor": video}))?,
    )?;
    compare_media(&main_file, "lfm3_vl", true)
}

fn lfm3_optiq_safetensors(path: &Path, config: &mut serde_json::Value) -> Result<()> {
    let narrow = WeightQuantization::from(AffineQuantization::new(64, 4)?);
    let wide = WeightQuantization::from(AffineQuantization::new(64, 8)?);
    let mut quantization = serde_json::to_value(narrow)?;
    let dense = resolve_model_config(config)?;
    for tensor in &dense.architecture.checkpoint().common_tensors {
        let Some(module) = tensor
            .key
            .strip_prefix("model.language_model.")
            .and_then(|key| key.strip_suffix(".weight"))
            .filter(|_| tensor.shape.len() == 2)
        else {
            continue;
        };
        let narrow_module = module.contains("layers.1.feed_forward.")
            || module.ends_with("layers.2.feed_forward.w1");
        quantization[format!("language_model.model.{module}")] =
            serde_json::to_value(if narrow_module { narrow } else { wide })?;
    }
    config["optiq_vision"] = json!({"sidecar": "optiq_vision.safetensors", "dtype": "bfloat16"});
    config["quantization"] = quantization;
    config["quantization_config"] = config["quantization"].clone();
    let resolved = resolve_model_config(config)?;
    let mut weights = Vec::new();
    for (index, tensor) in resolved
        .architecture
        .checkpoint()
        .common_tensors
        .iter()
        .enumerate()
    {
        let name = &tensor.key;
        let module = name
            .strip_suffix(".weight")
            .or_else(|| name.strip_suffix(".scales"))
            .or_else(|| name.strip_suffix(".biases"))
            .unwrap_or(name);
        let packed = config["quantization"]
            .get(module)
            .map(|format| serde_json::from_value(format.clone()))
            .transpose()?
            .and_then(|format| mlx_fixture_bytes(tensor, format, index));
        let (dtype, bytes) = packed.unwrap_or_else(|| {
            let bytes = dense_values(name, &tensor.shape, 64, index)
                .into_iter()
                .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                .collect();
            (Dtype::BF16, bytes)
        });
        ensure!(
            tensor.dtype.accepts(&match dtype {
                Dtype::U32 => StoredDtype::U32,
                Dtype::BF16 => StoredDtype::BF16,
                other => anyhow::bail!("unexpected OptiQ fixture dtype {other:?}"),
            }),
            "unexpected OptiQ encoding for {name}"
        );
        weights.push(SafeTensor {
            name: name.clone(),
            shape: tensor.shape.clone(),
            dtype,
            bytes,
        });
    }
    let (decoder, vision) = weights
        .iter()
        .partition(|weight| weight.name.starts_with("language_model."));
    write_safetensors_groups(
        path,
        config,
        true,
        [
            ("model.safetensors".into(), decoder),
            ("optiq_vision.safetensors".into(), vision),
        ]
        .into(),
    )
}

#[derive(Clone, Copy)]
pub(super) enum Gemma4MediaProfile {
    E2b,
    E4b,
    Dense,
    Moe,
    Unified,
    UnifiedMlx {
        storage: Option<WeightQuantization>,
        base: bool,
    },
    DenseMlx {
        storage: Option<WeightQuantization>,
    },
    MoeMlx {
        storage: Option<WeightQuantization>,
        base: bool,
    },
    SmallMlx {
        storage: Option<WeightQuantization>,
        e4b: bool,
        base: bool,
    },
}

#[derive(Clone, Copy)]
pub(super) enum Gemma4MediaConversion {
    Standard,
    MixedFp8NvFp4,
    Qat,
    OptiQ,
    Unsloth8,
    UnslothUd(i32),
}

pub(super) fn gemma4_safetensors(
    root: &Path,
    profile: Gemma4MediaProfile,
    conversion: Gemma4MediaConversion,
) -> Result<()> {
    let qat = matches!(conversion, Gemma4MediaConversion::Qat);
    let compressed = matches!(conversion, Gemma4MediaConversion::MixedFp8NvFp4);
    let optiq = matches!(conversion, Gemma4MediaConversion::OptiQ);
    let ud = match conversion {
        Gemma4MediaConversion::UnslothUd(bits) => Some(bits),
        _ => None,
    };
    let dense_projectors = ud.is_some() || matches!(conversion, Gemma4MediaConversion::Unsloth8);
    let path = root.join("gemma4-media");
    let mut config = json!({
        "model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"],
        "bos_token_id": 1, "eos_token_id": 2, "tie_word_embeddings": true,
        "image_token_id": 60, "boi_token_id": 61, "eoi_token_id": 62, "video_token_id": 56,
        "vision_soft_tokens_per_image": 70,
        "text_config": {
            "model_type": "gemma4_text", "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 16, "global_head_dim": 32, "vocab_size": 64,
            "max_position_embeddings": GEMMA4_MEDIA_CONTEXT, "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true, "num_kv_shared_layers": 2,
            "hidden_size_per_layer_input": 32, "vocab_size_per_layer_input": 64,
            "attention_k_eq_v": false, "sliding_window": 5,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"]
        },
        "vision_config": {
            "model_type": "gemma4_vision", "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 4,
            "head_dim": 8, "patch_size": 4, "pooling_kernel_size": 3,
            "position_embedding_size": 32, "rms_norm_eps": 1e-6, "use_clipped_linears": true
        }
    });
    let mlx = matches!(
        profile,
        Gemma4MediaProfile::UnifiedMlx { .. }
            | Gemma4MediaProfile::DenseMlx { .. }
            | Gemma4MediaProfile::MoeMlx { .. }
            | Gemma4MediaProfile::SmallMlx { .. }
    );
    let moe = matches!(
        profile,
        Gemma4MediaProfile::Moe | Gemma4MediaProfile::MoeMlx { .. }
    );
    let unified = matches!(
        profile,
        Gemma4MediaProfile::Unified | Gemma4MediaProfile::UnifiedMlx { .. }
    );
    let small_mlx = matches!(profile, Gemma4MediaProfile::SmallMlx { .. });
    let small_base = matches!(profile, Gemma4MediaProfile::SmallMlx { base: true, .. });
    let has_audio = matches!(profile, Gemma4MediaProfile::E2b | Gemma4MediaProfile::E4b)
        || unified
        || small_mlx;
    if matches!(
        profile,
        Gemma4MediaProfile::E4b | Gemma4MediaProfile::SmallMlx { e4b: true, .. }
    ) {
        config["text_config"] = super::dense_profiles::gemma4_e4b_text();
    }
    if !has_audio {
        config["text_config"] = super::dense_profiles::gemma4_large_text(moe);
        config["text_config"]["use_bidirectional_attention"] = "vision".into();
        config["vision_config"]["standardize"] = true.into();
        config["vision_config"]["use_clipped_linears"] = false.into();
    }
    if compressed {
        config["text_config"]["moe_intermediate_size"] = 32.into();
        config["text_config"]["max_position_embeddings"] = 512.into();
        config["vision_config"]["patch_size"] = 16.into();
        config["video_token_id"] = 59.into();
        config["audio_config"] = serde_json::Value::Null;
        config["audio_token_id"] = 57.into();
        config["quantization_config"] = json!({
            "quant_method": "compressed-tensors",
            "format": "mixed-precision",
            "quantization_status": "compressed",
            "kv_cache_scheme": {"type": "float", "num_bits": 8, "strategy": "tensor",
                                "dynamic": false, "symmetric": true},
            "config_groups": {
                "group_0": {
                    "format": "float-quantized",
                    "targets": [r"re:.*self_attn\.(q|k|v|o)_proj$"],
                    "weights": {"type": "float", "num_bits": 8, "strategy": "channel",
                                "dynamic": false, "symmetric": true},
                    "input_activations": {"type": "float", "num_bits": 8, "strategy": "token",
                                          "dynamic": true, "symmetric": true}
                },
                "group_1": {
                    "format": "nvfp4-pack-quantized",
                    "targets": [r"re:.*\.experts\.\d+\.(gate|up|down)_proj$",
                                r"re:.*language_model.*\.mlp\.(gate|up|down)_proj$"],
                    "weights": {"type": "float", "num_bits": 4, "strategy": "tensor_group",
                                "dynamic": false, "symmetric": true, "group_size": 16,
                                "scale_dtype": "torch.float8_e4m3fn"},
                    "input_activations": {"type": "float", "num_bits": 4, "strategy": "tensor_group",
                                          "dynamic": "local", "symmetric": true, "group_size": 16,
                                          "scale_dtype": "torch.float8_e4m3fn"}
                }
            }
        });
    }
    if has_audio && cfg!(feature = "audio") {
        config["audio_token_id"] = 57.into();
        config["boa_token_id"] = 58.into();
        config["eoa_token_id"] = 59.into();
        config["audio_config"] = json!({
            "model_type": "gemma4_audio", "hidden_size": 32, "num_hidden_layers": 1,
            "num_attention_heads": 4, "output_proj_dims": 32, "conv_kernel_size": 3,
            "attention_chunk_size": 12, "attention_context_left": 13,
            "attention_context_right": 0, "attention_invalid_logits_value": -1e9,
            "attention_logit_cap": 50.0, "residual_weight": 0.5,
            "rms_norm_eps": 1e-6, "subsampling_conv_channels": [128, 8]
        });
    }
    if unified {
        config["model_type"] = "gemma4_unified".into();
        config["architectures"] = json!(["Gemma4UnifiedForConditionalGeneration"]);
        config["text_config"] = super::dense_profiles::gemma4_large_text(false);
        config["text_config"]["model_type"] = "gemma4_unified_text".into();
        config["text_config"]["use_bidirectional_attention"] = "vision".into();
        config["vision_config"] = json!({
            "model_type": "gemma4_unified_vision", "model_patch_size": 12,
            "patch_size": 4, "pooling_kernel_size": 3,
            "mm_embed_dim": 32, "output_proj_dims": 32,
            "mm_posemb_size": 80, "rms_norm_eps": 1e-6
        });
        if cfg!(feature = "audio") {
            config["audio_config"] = json!({
                "model_type": "gemma4_unified_audio", "audio_samples_per_token": 640,
                "audio_embed_dim": 640, "hidden_size": 640, "output_proj_dims": 640,
                "rms_norm_eps": 1e-6
            });
        }
    }
    if unified && mlx {
        config["vision_config"]["model_patch_size"] = 48.into();
        config["vision_config"]["patch_size"] = 16.into();
    }
    if config["text_config"]["max_position_embeddings"]
        .as_u64()
        .unwrap_or(0)
        < u64::from(GEMMA4_MEDIA_CONTEXT)
    {
        config["text_config"]["max_position_embeddings"] = GEMMA4_MEDIA_CONTEXT.into();
    }
    let (storage, base) = match profile {
        Gemma4MediaProfile::UnifiedMlx { storage, base }
        | Gemma4MediaProfile::MoeMlx { storage, base }
        | Gemma4MediaProfile::SmallMlx { storage, base, .. } => (storage, base),
        Gemma4MediaProfile::DenseMlx { storage } => (storage, false),
        _ => (None, false),
    };
    let g32 = storage.is_some_and(|format| format.has_biases() && format.group_size() == 32);
    // The pinned base checkpoints have one EOS token. Instruction and QAT
    // checkpoints also stop on two additional tokens in the compact vocabulary.
    if mlx && (unified || moe) && (base || (qat && !g32) || (unified && storage.is_none())) {
        config["eos_token_id"] = if base { json!(2) } else { json!([2, 55, 50]) };
    }
    if unified && mlx && (base || qat || storage.is_none()) {
        config["text_config"]["vocab_size_per_layer_input"] = if qat { 0 } else { 64 }.into();
        if qat {
            config["vision_config"]
                .as_object_mut()
                .unwrap()
                .remove("model_patch_size");
            if let Some(audio) = config
                .get_mut("audio_config")
                .and_then(serde_json::Value::as_object_mut)
            {
                for key in ["audio_samples_per_token", "hidden_size", "output_proj_dims"] {
                    audio.remove(key);
                }
            }
        }
    }
    // Keep each published attention and MLP precision pair. The small variants
    // also include a shared K/V consumer for each attention mode.
    let ud_layers = ud.map(|bits| {
        if small_mlx {
            let e4b = matches!(profile, Gemma4MediaProfile::SmallMlx { e4b: true, .. });
            let (second, fifth) = if e4b { (6, 5) } else { (5, 6) };
            vec![
                (false, 4),
                (false, second),
                (true, 4),
                (true, 5),
                (false, fifth),
                (true, 6),
                (false, 4),
                (true, 4),
            ]
        } else if moe {
            vec![
                (false, bits),
                (false, bits + 1),
                (true, bits),
                (true, bits + 1),
                (true, bits + 2),
            ]
        } else {
            vec![
                (false, bits),
                (false, bits + 1),
                (true, bits),
                (true, bits + 2),
            ]
        }
    });
    if let Some(layers) = &ud_layers {
        config["text_config"]["num_hidden_layers"] = layers.len().into();
        config["text_config"]["layer_types"] = json!(layers
            .iter()
            .map(|(full, _)| {
                if *full {
                    "full_attention"
                } else {
                    "sliding_attention"
                }
            })
            .collect::<Vec<_>>());
    }
    let affine_mlp = (qat && !g32)
        || (base
            && (!small_mlx
                || storage == Some(WeightQuantization::MxFp4)
                || storage == Some(WeightQuantization::NvFp4Block)));
    let affine_router = moe && (ud.is_some() || !g32);
    let mut overrides = std::collections::BTreeMap::new();
    let affine8 = WeightQuantization::Affine(AffineQuantization::new(64, 8)?);
    if let Some(storage) = storage {
        let mut quantization = serde_json::to_value(storage)?;
        if storage == WeightQuantization::NvFp4Block {
            quantization["mode"] = "nvfp4".into();
        }
        let layers = config["text_config"]["num_hidden_layers"].as_u64().unwrap();
        let mut override_projection = |name: String, bits| -> Result<()> {
            quantization[format!("language_model.model.{name}")] =
                json!({"group_size": 64, "bits": bits});
            overrides.insert(
                format!("model.language_model.{name}.weight"),
                WeightQuantization::Affine(AffineQuantization::new(64, bits)?),
            );
            Ok(())
        };
        for layer in 0..layers {
            if let Some(layers) = &ud_layers {
                let (full, bits) = layers[layer as usize];
                for projection in ["gate_proj", "up_proj", "down_proj"] {
                    override_projection(format!("layers.{layer}.mlp.{projection}"), bits)?;
                }
                for projection in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                    if projection != "v_proj" || !full || small_mlx {
                        override_projection(format!("layers.{layer}.self_attn.{projection}"), 8)?;
                    }
                }
                if moe {
                    override_projection(format!("layers.{layer}.router.proj"), ud.unwrap())?;
                }
                if small_mlx {
                    for projection in ["per_layer_input_gate", "per_layer_projection"] {
                        override_projection(format!("layers.{layer}.{projection}"), 8)?;
                    }
                }
                continue;
            }
            if affine_mlp || (optiq && layer % 2 == 0) {
                for projection in ["gate_proj", "up_proj", "down_proj"] {
                    override_projection(format!("layers.{layer}.mlp.{projection}"), 8)?;
                }
            }
            if affine_router {
                override_projection(format!("layers.{layer}.router.proj"), 8)?;
            }
            if optiq {
                override_projection(format!("layers.{layer}.self_attn.o_proj"), 8)?;
                if layer % 2 == 0 {
                    override_projection(format!("layers.{layer}.self_attn.q_proj"), 8)?;
                    if moe {
                        for projection in ["gate_proj", "up_proj", "down_proj"] {
                            override_projection(
                                format!("layers.{layer}.experts.switch_glu.{projection}"),
                                8,
                            )?;
                        }
                    }
                }
            }
        }
        if optiq {
            override_projection("embed_tokens".to_owned(), 8)?;
        }
        if ud.is_some() {
            override_projection("embed_tokens".to_owned(), 6)?;
            if small_mlx {
                override_projection("embed_tokens_per_layer".to_owned(), 6)?;
            }
        }
        config["quantization"] = quantization;
        config["text_config"]["hidden_size"] = 64.into();
        config["text_config"]["head_dim"] = 16.into();
        config["text_config"]["global_head_dim"] = 32.into();
        if moe {
            config["text_config"]["moe_intermediate_size"] = 64.into();
        }
        if small_mlx {
            config["text_config"]["hidden_size_per_layer_input"] = 64.into();
            if cfg!(feature = "audio") {
                config["audio_config"]["output_proj_dims"] = 64.into();
            }
        }
        if unified {
            config["vision_config"]["mm_embed_dim"] = 64.into();
            config["vision_config"]["output_proj_dims"] = 64.into();
        } else {
            config["vision_config"]["hidden_size"] = 64.into();
            config["vision_config"]["head_dim"] = 16.into();
        }
    }
    let resolved = resolve_model_config(&config)?;
    let plan = resolved.architecture.checkpoint();
    let mut tensors = plan.common_tensors.iter().collect::<Vec<_>>();
    for group in plan.layout_groups.iter().filter(|group| group.required) {
        let variant = group
            .variants
            .iter()
            .find(|variant| {
                variant.id
                    == if mlx {
                        "separate gate and up"
                    } else {
                        "single fused gate and up"
                    }
            })
            .with_context(|| format!("no matching expert storage in {}", group.id))?;
        tensors.extend(&variant.tensors);
    }
    let google_audio = has_audio && !unified && !mlx;
    let audio_bias = "model.audio_tower.output_proj.bias";
    if google_audio {
        // Keep the optional bias independent of the seeds of all required tensors.
        tensors.sort_by_key(|tensor| tensor.key == audio_bias);
    }
    let mut weights = tensors
        .into_iter()
        .filter(|tensor| {
            let dense_companion = dense_projectors
                && tensor.linear_companion.as_ref().is_some_and(|c| {
                    matches!(
                        c.primary.as_str(),
                        "model.embed_vision.embedding_projection.weight"
                            | "model.embed_audio.embedding_projection.weight"
                    )
                });
            (tensor.requirement == TensorRequirement::Required
                || ((small_mlx || google_audio) && tensor.key == audio_bias))
                && !dense_companion
                && !(small_base
                    && (tensor.key.ends_with(".per_layer_model_projection.scales")
                        || tensor.key.ends_with(".per_layer_model_projection.biases")))
        })
        .enumerate()
        .map(|(index, tensor)| {
            let count = tensor.shape.iter().product();
            // The logical kernel is OHWI (or OKI). Google stores OIHW and
            // OIK, while MLX Community publishes the channels-last layout.
            let channel_first = google_audio
                && tensor.key.starts_with("model.audio_tower.")
                && (tensor.key.ends_with(".conv.weight")
                    || tensor.key.ends_with(".depthwise_conv1d.weight"));
            let mut shape = tensor.shape.clone();
            if channel_first {
                shape[1..].rotate_right(1);
            }
            let values = || {
                if tensor.key.ends_with("_min") {
                    vec![-4.0; count]
                } else if tensor.key.ends_with("_max") {
                    vec![4.0; count]
                } else if channel_first {
                    let channels = shape[1];
                    let kernel = shape[2..].iter().product::<usize>();
                    let logical = dense_values(&tensor.key, &tensor.shape, 64, index);
                    let mut physical = Vec::with_capacity(count);
                    for block in logical.chunks_exact(channels * kernel) {
                        for i in 0..channels {
                            physical.extend(block.iter().skip(i).step_by(channels).copied());
                        }
                    }
                    physical
                } else {
                    dense_values(&tensor.key, &tensor.shape, 64, index)
                }
            };
            let packed = storage.and_then(|storage| {
                let primary = tensor
                    .linear_companion
                    .as_ref()
                    .map_or(tensor.key.as_str(), |companion| companion.primary.as_str());
                let format = overrides.get(primary).copied().unwrap_or(storage);
                mlx_fixture_bytes(tensor, format, index)
            });
            let dense_shape = match tensor.key.as_str() {
                "model.embed_vision.embedding_projection.weight" if dense_projectors => {
                    config["vision_config"]["hidden_size"].as_u64()
                }
                "model.embed_audio.embedding_projection.weight" if dense_projectors => {
                    config["audio_config"]["output_proj_dims"].as_u64()
                }
                key if small_base && key.ends_with(".per_layer_model_projection.weight") => {
                    config["text_config"]["hidden_size"].as_u64()
                }
                _ => None,
            };
            let compressed_bytes = compressed
                .then(|| match tensor.dtype {
                    StoredDtypeConstraint::Exact(StoredDtype::F8E4M3) => {
                        let codes: &[u8] = if tensor.key.ends_with(".weight_scale") {
                            &[0x30, 0x34, 0x38, 0x3c]
                        } else {
                            &[0x21, 0xa5, 0x28, 0xad, 0x2a, 0x25, 0xa4]
                        };
                        Some((
                            Dtype::F8_E4M3,
                            (0..count)
                                .map(|column| codes[(column + index) % codes.len()])
                                .collect(),
                        ))
                    }
                    StoredDtypeConstraint::Exact(StoredDtype::U8) => Some((
                        Dtype::U8,
                        (0..count)
                            .map(|column| [0x19, 0x2a, 0x93, 0xa1, 0x22][(column + index) % 5])
                            .collect(),
                    )),
                    StoredDtypeConstraint::Exact(StoredDtype::F32)
                        if tensor.key.ends_with("_global_scale") =>
                    {
                        Some((
                            Dtype::F32,
                            (16.0 + (index % 17) as f32).to_le_bytes().to_vec(),
                        ))
                    }
                    StoredDtypeConstraint::Exact(StoredDtype::BF16)
                        if tensor.key.ends_with("_scale") =>
                    {
                        Some((
                            Dtype::BF16,
                            (0..count)
                                .flat_map(|row| {
                                    bf16::from_f32(0.25 + 0.125 * (row % 3) as f32).to_le_bytes()
                                })
                                .collect(),
                        ))
                    }
                    _ => None,
                })
                .flatten();
            let (dtype, bytes) = if let Some(bytes) = compressed_bytes {
                bytes
            } else if let Some(width) = dense_shape {
                shape[1] = width as usize;
                let bytes = dense_values(&tensor.key, &shape, 64, index)
                    .into_iter()
                    .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                    .collect();
                (Dtype::BF16, bytes)
            } else if let Some(packed) = packed {
                packed
            } else if tensor.dtype.accepts(&StoredDtype::BF16) {
                (
                    Dtype::BF16,
                    values()
                        .into_iter()
                        .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                        .collect(),
                )
            } else {
                ensure!(
                    tensor.dtype.accepts(&StoredDtype::F32),
                    "unsupported Gemma 4 source {}",
                    tensor.key
                );
                (
                    Dtype::F32,
                    values().into_iter().flat_map(f32::to_le_bytes).collect(),
                )
            };
            let name = tensor
                .aliases
                .iter()
                .find(|name| {
                    name.starts_with("model.language_model.layers.")
                        && (name.ends_with(".experts.gate_up_proj")
                            || name.ends_with(".experts.down_proj"))
                })
                .unwrap_or(&tensor.key);
            let physical = if mlx {
                tensor
                    .aliases
                    .iter()
                    .find(|alias| {
                        !alias.starts_with("model.")
                            && (!tensor.key.contains(".experts.switch_glu.")
                                || (alias.contains(".experts.switch_glu.")
                                    && (!tensor.key.ends_with(".weight")
                                        || alias.ends_with(".weight"))))
                    })
                    .with_context(|| format!("no MLX source name for {}", tensor.key))?
                    .clone()
            } else {
                name.clone()
            };
            Ok(SafeTensor {
                name: physical,
                shape,
                dtype,
                bytes,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    if small_base {
        let text = &config["text_config"];
        let schedule = text["layer_types"]
            .as_array()
            .context("missing Gemma 4 layer schedule")?;
        let publishers = schedule.len() - text["num_kv_shared_layers"].as_u64().unwrap() as usize;
        let mut unused = Vec::new();
        for layer in publishers..schedule.len() {
            let publisher = schedule[..publishers]
                .iter()
                .position(|policy| policy == &schedule[layer])
                .context("shared Gemma 4 attention has no publisher")?;
            let source = format!("language_model.model.layers.{publisher}.self_attn.");
            let retained = format!("language_model.model.layers.{layer}.self_attn.");
            for weight in &weights {
                if let Some(name) = weight.name.strip_prefix(&source) {
                    if name.starts_with("k_proj.")
                        || name.starts_with("v_proj.")
                        || name == "k_norm.weight"
                    {
                        unused.push(SafeTensor {
                            name: format!("{retained}{name}"),
                            dtype: weight.dtype,
                            shape: weight.shape.clone(),
                            bytes: weight.bytes.clone(),
                        });
                    }
                }
            }
        }
        weights.extend(unused);
    }
    if let Some(storage) = storage {
        let affine6 = WeightQuantization::Affine(AffineQuantization::new(64, 6)?);
        let first_mlp = ud.map(|bits| {
            WeightQuantization::Affine(AffineQuantization::new(64, bits).expect("UD precision"))
        });
        for (prefix, columns, format) in [
            (
                "language_model.model.embed_tokens",
                64,
                if optiq {
                    affine8
                } else if ud.is_some() {
                    affine6
                } else {
                    storage
                },
            ),
            (
                "language_model.model.layers.0.self_attn.q_proj",
                64,
                if optiq || ud.is_some() {
                    affine8
                } else {
                    storage
                },
            ),
            (
                "language_model.model.layers.0.mlp.down_proj",
                config["text_config"]["intermediate_size"].as_u64().unwrap() as usize,
                if let Some(format) = first_mlp {
                    format
                } else if affine_mlp || optiq {
                    affine8
                } else {
                    storage
                },
            ),
        ]
        .into_iter()
        .chain((!dense_projectors).then_some(("embed_vision.embedding_projection", 64, storage)))
        .chain(affine_router.then_some((
            "language_model.model.layers.0.router.proj",
            64,
            first_mlp.unwrap_or(affine8),
        )))
        .chain(moe.then_some((
            "language_model.model.layers.0.experts.switch_glu.gate_proj",
            64,
            if optiq { affine8 } else { storage },
        )))
        .chain(unified.then_some(("vision_embedder.patch_dense", 48 * 48 * 3, storage)))
        .chain((small_mlx && !small_base).then_some((
            "language_model.model.per_layer_model_projection",
            64,
            storage,
        )))
        .chain(
            (!dense_projectors && has_audio && cfg!(feature = "audio")).then_some((
                "embed_audio.embedding_projection",
                if unified { 640 } else { 64 },
                storage,
            )),
        ) {
            let geometry = format.packed_word_geometry(columns)?;
            let scales = if format.has_byte_scales() {
                Dtype::U8
            } else {
                Dtype::BF16
            };
            for (suffix, dtype, columns) in [
                ("weight", Dtype::U32, geometry.word_columns()),
                ("scales", scales, geometry.group_columns()),
            ]
            .into_iter()
            .chain(format.has_biases().then_some((
                "biases",
                Dtype::BF16,
                geometry.group_columns(),
            ))) {
                let name = format!("{prefix}.{suffix}");
                ensure!(
                    weights.iter().any(|tensor| {
                        tensor.name == name
                            && tensor.dtype == dtype
                            && tensor.shape.last() == Some(&columns)
                    }),
                    "missing exact packed Gemma 4 MLX tensor {name}"
                );
            }
        }
    }
    write_safetensors(&path, &config, if mlx { 2 } else { 1 }, mlx, &weights)?;
    write_gemma_video_processor(&path, &config)?;
    compare_media_positions(
        &path,
        "gemma4",
        true,
        has_audio,
        Default::default(),
        unified.then_some(7),
    )?;
    if compressed {
        super::causal(super::Fixture {
            checkpoint: path.clone(),
            reference_checkpoint: path,
            family: "gemma4",
            format: oi_kit_inference_core::ArtifactFormat::SafeTensors,
            encoding: super::Encoding::Gemma4MixedFp8NvFp4,
            shards: 1,
            vocabulary: 64,
        })?;
    }
    Ok(())
}

pub(super) fn write_chat_template(path: &Path) -> Result<()> {
    fs::write(
        if path.is_file() {
            path.parent().context("missing GGUF directory")?
        } else {
            path
        }
        .join("chat_template.jinja"),
        "{{ messages[0].content }}",
    )?;
    Ok(())
}

pub(super) fn compare_media(path: &Path, family: &str, include_video: bool) -> Result<()> {
    compare_media_with_companions(path, family, include_video, Default::default())
}

pub(super) fn compare_media_with_companions(
    path: &Path,
    family: &str,
    include_video: bool,
    companions: MediaCompanionSources,
) -> Result<()> {
    compare_media_parts(
        path,
        family,
        include_video,
        matches!(family, "gemma4" | "inkling" | "muse_spark"),
        companions,
    )
}

pub(super) fn compare_media_parts(
    path: &Path,
    family: &str,
    include_video: bool,
    include_audio: bool,
    companions: MediaCompanionSources,
) -> Result<()> {
    compare_media_positions(path, family, include_video, include_audio, companions, None)
}

pub(super) fn compare_media_positions(
    path: &Path,
    family: &str,
    include_video: bool,
    include_audio: bool,
    companions: MediaCompanionSources,
    expected_audio_positions: Option<u64>,
) -> Result<()> {
    media_outputs(
        path,
        family,
        include_video,
        include_audio,
        companions,
        expected_audio_positions,
        true,
    )?;
    Ok(())
}

pub(super) fn compare_media_layouts(path: &Path, reference: &Path, family: &str) -> Result<()> {
    let primary = path;
    let run = |path| {
        media_outputs(
            path,
            family,
            true,
            false,
            Default::default(),
            None,
            path == primary,
        )
    };
    let actual = run(path)?;
    super::check("storage_equivalence", "image", || {
        ensure!(
            actual == run(reference)?,
            "media output differs from the canonical layout"
        );
        Ok(())
    });
    Ok(())
}

pub(super) fn write_gemma_video_processor(path: &Path, config: &serde_json::Value) -> Result<()> {
    fs::write(
        path.join("video_preprocessor_config.json"),
        serde_json::to_vec(&json!({
            "patch_size": config["vision_config"]["patch_size"],
            "pooling_kernel_size": config["vision_config"]["pooling_kernel_size"],
            "max_soft_tokens": config["vision_soft_tokens_per_image"],
            "num_frames": 2
        }))?,
    )?;
    Ok(())
}

fn patterned_image(side: u32, salt: usize) -> Result<RgbImage> {
    let pixels = (0..side as usize * side as usize * 3)
        .map(|offset| ((offset * 13 + salt * 31) % 256) as u8)
        .collect();
    Ok(RgbImage::new(pixels, side, side)?)
}

pub(super) fn vision_inputs(side: u32, include_video: bool) -> Result<Vec<ChatPart>> {
    let image = |salt| patterned_image(side, salt);
    let mut media = vec![ChatPart::Image(image(0)?)];
    if include_video {
        media.push(ChatPart::Video(Video::new(
            vec![image(3)?, image(4)?],
            Some(2.0),
            VideoSampling::FrameCount(2),
        )?));
    }
    Ok(media)
}

fn media_outputs(
    path: &Path,
    family: &str,
    include_video: bool,
    include_audio: bool,
    companions: MediaCompanionSources,
    expected_audio_positions: Option<u64>,
    probe: bool,
) -> Result<Vec<(Vec<u32>, FinishReason)>> {
    write_chat_template(path)?;
    let artifact = inspect_artifact(&ArtifactSource::new(path))?;
    ensure!(
        artifact.configuration().family() == family,
        "unexpected multimodal family"
    );
    let pooled_video = family == "muse_glimmer"
        && artifact
            .configuration()
            .json()
            .and_then(|v| v.pointer("/vision_config/video_compression_ratio"))
            .and_then(serde_json::Value::as_u64)
            == Some(4);
    let (device, factory) = backend::selection()?;
    let mut plan = ExecutionPlan::fully_resident(device).with_media_companions(companions.clone());
    let rank = crate::selected_ring_rank();
    if let Some(rank) = rank {
        plan = plan.with_topology(rank.topology());
    }
    let mut session = PreparedTextModel::from_artifact(artifact, Default::default())?
        .select_execution_plan(&factory, &plan, super::parallel_request(rank)?)?
        .load()?;
    let side: u32 = match family {
        "gemma4" => 84,
        "mistral3" => 7,
        _ => 8,
    };
    let mut media = vision_inputs(side, include_video)?;
    // Keep modality, token IDs, geometry and position count identical.
    // Replacing only the pixel content must invalidate the first draft.
    media.insert(
        1,
        ChatPart::Image(RgbImage::new(
            vec![173; side as usize * side as usize * 3],
            side,
            side,
        )?),
    );
    #[cfg(feature = "audio")]
    if include_audio {
        use oi_kit_inference_core::Audio;
        let (samples, rate) = if family == "muse_spark" {
            (3841, 24_000)
        } else {
            (4096, 16_000)
        };
        let samples = (0..samples).map(super::audio_sample).collect();
        media.push(ChatPart::Audio(Audio::new(samples, rate)?));
    }
    let ordinary = media.len();
    #[cfg(feature = "audio")]
    if probe
        && include_audio
        && matches!(family, "inkling" | "gemma4")
        && crate::selected_ring_rank().is_none()
    {
        // Cross a 128-sample padding boundary. Inkling also exercises
        // dMel quantization in the low-power part of the spectrum.
        let gain = if family == "inkling" {
            1.0 / 4096.0
        } else {
            1.0
        };
        let samples = (0..4097).map(|i| super::audio_sample(i) * gain).collect();
        media.push(ChatPart::Audio(oi_kit_inference_core::Audio::new(
            samples, 16_000,
        )?));
    }
    if probe && include_video && crate::selected_ring_rank().is_none() {
        // Four requested frames from six distinguish interval sampling,
        // nearest-index selection and truncated linspace selection.
        let frames = (0..6)
            .map(|i| patterned_image(side, i + 3))
            .collect::<Result<Vec<_>>>()?;
        media.push(ChatPart::Video(Video::new(
            frames,
            Some(1.5),
            VideoSampling::FrameCount(4),
        )?));
    }
    let mut previous_media = None;
    let mut outputs = Vec::with_capacity(media.len());
    for (index, part) in media.into_iter().enumerate() {
        // The second image exercises attachment replacement with the same geometry.
        if probe && index != 1 && crate::selected_ring_rank().is_none() {
            use oi_kit_inference_core::{
                Media, ModelCapabilitySession, MultimodalPreparationSession, MultimodalRequest,
                MultimodalSegment as Segment,
            };
            let (input, media, source) = match &part {
                ChatPart::Image(image) => {
                    ("image", Media::Image(image.clone()), companions.vision())
                }
                ChatPart::Video(video) => (
                    if index < ordinary {
                        "video"
                    } else {
                        "video-sampled"
                    },
                    Media::Video(video.clone()),
                    companions.vision(),
                ),
                #[cfg(feature = "audio")]
                ChatPart::Audio(audio) => (
                    if index >= ordinary {
                        "audio-tail"
                    } else {
                        "audio"
                    },
                    Media::Audio(audio.clone()),
                    companions.audio(),
                ),
                _ => anyhow::bail!("expected a media input"),
            };
            super::check("publisher_fp32", input, || {
                let request = MultimodalRequest::new(vec![
                    Segment::TokenIds(vec![3]),
                    Segment::Media(media),
                    Segment::TokenIds(vec![4]),
                ])?;
                let mut video_text = String::new();
                let mut encode = |text: &str| {
                    video_text.push_str(text);
                    session.model().encode(text, false)
                };
                let tokenized = request.tokenize(&mut encode)?;
                let inspected = inspect_artifact(&ArtifactSource::new(path))?;
                let prepared = PreparedTextModel::from_artifact(inspected, Default::default())?;
                let selected = oi_kit_inference_core::select_execution_plan_target(
                    &factory,
                    &plan,
                    prepared.artifact().clone(),
                    None,
                )?;
                let mut runtime = oi_kit_inference_core::realize_execution_plan_target(
                    &factory, &plan, selected,
                )?
                .install::<super::TextDriver>()?;
                let prompt = <super::TextDriver as MultimodalPreparationSession<
                    super::backend::TextBackend,
                >>::prepare_multimodal_input(
                    runtime.session(), &tokenized, &mut encode
                )
                .map_err(|error| anyhow::anyhow!("{error:?}"))?;
                let ids = super::TextDriver::prepared_input_token_ids(&runtime, &prompt)?;
                let mut observation = observe_media(&runtime, &prompt, &part, family)?;
                if matches!(part, ChatPart::Video(_)) {
                    observation.video_text(&video_text)?;
                }
                let continuation = [21, 12, 31, 4];
                let scores = backend::logits(runtime.prefill(prompt.clone())?.wait()?)
                    .context("missing media prefill scores")?;
                let ordinary = super::cached_rows(&mut runtime, scores, &continuation)?;
                let rows =
                    super::prefill::with_prepared_rows(&mut runtime, prompt, ids.len(), ordinary)?;
                super::reference::publisher_media(
                    path,
                    family,
                    input,
                    &rows,
                    json!({
                        "prompt": ids,
                        "prefill_positions": (0..ids.len()).collect::<Vec<_>>(),
                        "continuation": continuation,
                        "companion": source,
                    }),
                    observation,
                )
            });
        }
        if index >= ordinary {
            continue;
        }
        let mut run = || -> Result<()> {
            let input = || ChatInputRequest {
                messages: vec![ChatMessage::User(vec![
                    ChatPart::Text("A".into()),
                    part.clone(),
                    ChatPart::Text("B".into()),
                ])],
                ..Default::default()
            };
            let settings = PreparedChatGenerationSettings {
                overrides: GenerationConfigOverrides {
                    temperature: Some(0.0),
                    max_new_tokens: Some(4),
                    ..Default::default()
                },
                ..Default::default()
            };
            let prepared = session.model_mut().prepare_chat_input(input())?;
            let count = prepared.count();
            let media_positions = match &part {
                ChatPart::Audio(_) if family == "muse_spark" => Some(3),
                ChatPart::Audio(_) => expected_audio_positions,
                ChatPart::Video(_) if pooled_video => Some(1),
                ChatPart::Video(_) if family == "gemma4" => Some(128),
                _ if matches!(family, "muse_spark" | "muse_glimmer") && path.is_file() => Some(1),
                _ if family == "gemma4" => Some(if path.is_file() { 49 } else { 64 }),
                _ if family == "mistral3" => Some(6),
                _ if family == "inkling" => Some(1),
                _ => Some(4),
            };
            ensure!(
                media_positions.map_or(count.media_positions > 0, |expected| count.media_positions
                    == expected)
                    && count.model_positions == count.text_tokens + count.media_positions,
                "unexpected accounting for the media fixture: {count:?}"
            );
            let (chat, payload) = prepared.into_parts();
            let request = GenerationRequest {
                input: payload.into_input(session.model(), &chat)?,
                output_mode: OutputMode::Text,
                settings,
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                control_handle: None,
                on_event: |_| {},
            };
            let ordinary = session.generate(request)?;
            {
                use oi_kit_inference::api::{DraftPrefillLimits, DraftStatus};
                let mut draft = session.model().begin_managed_draft(2.try_into()?);
                let limits = DraftPrefillLimits {
                    retained_bytes: 64 << 20,
                    chunk: 2.try_into()?,
                    tail: 1.try_into()?,
                };
                if outputs.is_empty() {
                    // A media-capable execution can also receive plain token IDs.
                    // Successive renders append tokens and then replace the tail.
                    let mut text = session.model().begin_managed_draft(limits.chunk);
                    let request = |ids| GenerationRequest {
                        input: oi_kit_inference::api::PreparedChatInput::token_ids(&chat, ids),
                        output_mode: OutputMode::Text,
                        settings,
                        caller_stop_sequences: &[],
                        cancellation: Default::default(),
                        control_handle: None,
                        on_event: |_| {},
                    };
                    // Distributed sessions can prefill a draft prefix as one complete
                    // invocation even when they cannot chunk a generation request.
                    let chunkable = session.model().prefill_chunking_support().is_ok();
                    let split = chunkable || rank.is_some();
                    for length in [3, 5, 7] {
                        let step = session.advance_draft(
                            &mut text,
                            request(vec![4; length]).input,
                            settings,
                            limits,
                            &Default::default(),
                        )?;
                        if !split {
                            ensure!(
                                step.status == DraftStatus::Unavailable && text.positions() == 0,
                                "indivisible execution retained a partial prefix: {step:?}"
                            );
                            continue;
                        }
                        ensure!(
                            (step.reused, step.computed) == (length - 3, 2),
                            "plain text stopped advancing: {step:?}"
                        );
                    }
                    let ids = vec![4, 4, 4, 4, 5, 5, 5];
                    let expected = session.generate(request(ids.clone()))?;
                    if split {
                        // Exercise both the first and subsequent suffix spans after
                        // restoring four positions from a longer draft.
                        let branch = session
                            .model()
                            .fork_draft(&text, limits.retained_bytes)?
                            .context("plain text draft fork")?;
                        let mut bounded = request(ids.clone());
                        if chunkable {
                            bounded.settings.prefill =
                                oi_kit_inference::api::PrefillChunkPolicy::Bounded(limits.chunk);
                        }
                        let controlled = session.with_controlled_with_draft(
                            bounded,
                            branch,
                            Default::default(),
                            |control| control.run(),
                        )?;
                        ensure!(
                            controlled.stats().draft_prefix_tokens == 4
                                && controlled.token_ids() == expected.token_ids()
                                && controlled.finish_reason() == expected.finish_reason(),
                            "controlled text continuation differs from ordinary generation"
                        );
                    }
                    let positions = ids.len() + expected.token_ids().len() - 1;
                    let (resumed, handoff) = session.generate_retaining_draft(
                        request(ids),
                        text,
                        limits.retained_bytes,
                    )?;
                    ensure!(
                        handoff.positions() == if split { positions } else { 0 },
                        "plain text handoff retained {} positions with status {:?}",
                        handoff.positions(),
                        handoff.status()
                    );
                    ensure!(
                        resumed.stats().draft_prefix_tokens == if split { 4 } else { 0 }
                            && resumed.token_ids() == expected.token_ids()
                            && resumed.finish_reason() == expected.finish_reason(),
                        "plain text rewind differs from ordinary generation"
                    );
                }
                // One sample leaves the complete media prompt settled. Extend
                // only its literal trailing text, then compare with full prefill.
                use oi_kit_inference::api::PreparedChatInput;
                use oi_kit_inference_core::{
                    Media, MultimodalRequest, MultimodalSegment as Segment,
                };
                let media = match &part {
                    ChatPart::Image(image) => Media::Image(image.clone()),
                    ChatPart::Video(video) => Media::Video(video.clone()),
                    ChatPart::Audio(audio) => Media::Audio(audio.clone()),
                    ChatPart::Text(_) => unreachable!(),
                };
                // Explicit IDs also work with the single-word fixture tokenizer.
                let prompt = |n| {
                    MultimodalRequest::new(vec![
                        Segment::TokenIds(vec![3]),
                        Segment::Media(media.clone()),
                        Segment::TokenIds(vec![4; n]),
                    ])
                };
                let request = |prompt, settings| GenerationRequest {
                    input: PreparedChatInput::prepared_input(&chat, prompt),
                    settings,
                    output_mode: OutputMode::Text,
                    control_handle: None,
                    cancellation: Default::default(),
                    caller_stop_sequences: &[],
                    on_event: |_| {},
                };
                let mut first = settings;
                first.overrides.max_new_tokens = Some(1);
                let full = session.model().prepare_multimodal_input(&prompt(7)?)?;
                // Match per-row arithmetic across the full prompt and shorter
                // suffixes when the backend can scope it on this thread.
                let rows = session.model().count_prepared_input(&full)?.model_positions;
                let projections = backend::scope_thread_projections(rows.try_into()?);
                let expected = session.generate(request(full, settings))?;
                for controlled in [false, true] {
                    let initial = session.model().prepare_multimodal_input(&prompt(1)?)?;
                    let positions = session
                        .model()
                        .count_prepared_input(&initial)?
                        .model_positions;
                    let empty = session.model().begin_draft();
                    let (_, saved) = if controlled {
                        session.with_controlled_retaining_draft(
                            request(initial, first),
                            empty,
                            limits.retained_bytes,
                            Default::default(),
                            |advance| advance.run(),
                        )?
                    } else {
                        session.generate_retaining_draft(
                            request(initial, first),
                            empty,
                            limits.retained_bytes,
                        )?
                    };
                    ensure!(
                        saved.positions() as u64 == positions,
                        "incomplete terminal media draft {:?} at {} of {positions}",
                        saved.status(),
                        saved.positions()
                    );
                    let mut saved = saved.into_draft();
                    let extended = session.model().prepare_multimodal_input(&prompt(7)?)?;
                    let step = session.advance_draft(
                        &mut saved,
                        PreparedChatInput::prepared_input(&chat, extended),
                        settings,
                        limits,
                        &Default::default(),
                    )?;
                    ensure!(
                        step.reused as u64 == positions && step.computed == 2,
                        "expected an incremental text suffix after media, got {step:?}"
                    );
                    let resumed = saved.positions();
                    let full = session.model().prepare_multimodal_input(&prompt(7)?)?;
                    let reply = if controlled {
                        session.with_controlled_with_draft(
                            request(full, settings),
                            saved,
                            Default::default(),
                            |advance| advance.run(),
                        )?
                    } else {
                        session.generate_with_draft(request(full, settings), saved)?
                    };
                    ensure!(
                    reply.stats().draft_prefix_tokens == resumed,
                    "media extension reused {} of {resumed} positions (controlled={controlled})",
                    reply.stats().draft_prefix_tokens,
                );
                    ensure!(
                    reply.token_ids == expected.token_ids
                        && reply.finish_reason == expected.finish_reason,
                    "media extension differs from full prefill (controlled={controlled}): got {:?} ({:?}), expected {:?} ({:?})",
                    reply.token_ids,
                    reply.finish_reason,
                    expected.token_ids,
                    expected.finish_reason,
                );
                }
                drop(projections);

                if rank.is_some() {
                    // Collective drafts extend a settled media prefix with literal
                    // text. Seed it through a complete image pass on all ranks.
                    let initial = session.model().prepare_multimodal_input(&prompt(1)?)?;
                    let (_, retained) = session.generate_retaining_draft(
                        request(initial, first),
                        draft,
                        limits.retained_bytes,
                    )?;
                    draft = retained.into_draft();
                } else {
                    for _ in 0..count.model_positions + 8 {
                        let (chat, payload) = session
                            .model_mut()
                            .prepare_chat_input(input())?
                            .into_parts();
                        let input = payload.into_input(session.model(), &chat)?;
                        let progress = if matches!(
                            family,
                            "lfm3_vl" | "muse_spark" | "muse_glimmer" | "qwen4_exp"
                        ) {
                            session.advance_draft(
                                &mut draft,
                                input,
                                settings,
                                limits,
                                &Default::default(),
                            )?
                        } else {
                            session.model_mut().prefill_exact_draft(
                                &mut draft,
                                input,
                                settings,
                                usize::try_from(count.model_positions)?.try_into()?,
                                limits.retained_bytes,
                                &Default::default(),
                            )?
                        };
                        if progress.status == DraftStatus::Ready {
                            break;
                        }
                        ensure!(
                            progress.status == DraftStatus::Pending,
                            "media draft did not advance: {progress:?}"
                        );
                    }
                }
                let positions = draft.positions();
                ensure!(positions > 0, "media draft did not retain any positions");
                let sibling = session
                    .model()
                    .fork_draft(&draft, limits.retained_bytes)?
                    .context("draft fork")?;
                let stale = previous_media.replace(
                    session
                        .model()
                        .fork_draft(&draft, limits.retained_bytes)?
                        .context("media draft for replacement check")?,
                );
                let cases = [(draft, false, positions), (sibling, true, positions)]
                    .into_iter()
                    .chain(stale.map(|old| (old, false, 0)));
                for (branch, controlled, expected_reuse) in cases {
                    let prepared;
                    let (input, baseline) = if rank.is_some() {
                        let full = session.model().prepare_multimodal_input(&prompt(7)?)?;
                        (PreparedChatInput::prepared_input(&chat, full), &expected)
                    } else {
                        let (rendered, payload) = session
                            .model_mut()
                            .prepare_chat_input(input())?
                            .into_parts();
                        prepared = rendered;
                        (payload.into_input(session.model(), &prepared)?, &ordinary)
                    };
                    let request = GenerationRequest {
                        input,
                        settings,
                        output_mode: OutputMode::Text,
                        control_handle: None,
                        cancellation: Default::default(),
                        caller_stop_sequences: &[],
                        on_event: |_| {},
                    };
                    let output = if controlled {
                        session.with_controlled_with_draft(
                            request,
                            branch,
                            Default::default(),
                            |advance| advance.run(),
                        )?
                    } else {
                        session.generate_with_draft(request, branch)?
                    };
                    ensure!(
                        output.stats().draft_prefix_tokens == expected_reuse
                            && output.token_ids == baseline.token_ids
                            && output.finish_reason == baseline.finish_reason,
                        "media draft handoff differs from ordinary generation"
                    );
                }
            }
            let prepared = session.model_mut().prepare_chat_input(input())?;
            ensure!(
                prepared.count() == count,
                "controlled media position count differs"
            );
            let (chat, payload) = prepared.into_parts();
            let request = GenerationRequest {
                input: payload.into_input(session.model(), &chat)?,
                output_mode: OutputMode::Text,
                settings,
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                control_handle: None,
                on_event: |_| {},
            };
            let controlled =
                session.with_controlled(request, Default::default(), |advance| advance.run())?;
            ensure!(
                !ordinary.token_ids.is_empty(),
                "multimodal generation emitted no IDs"
            );
            ensure!(
                ordinary.token_ids == controlled.token_ids
                    && ordinary.finish_reason == controlled.finish_reason,
                "multimodal controlled output differs from uninterrupted generation"
            );
            println!(
                "{} media positions, token IDs {:?}",
                count.media_positions, ordinary.token_ids
            );
            outputs.push((ordinary.token_ids, ordinary.finish_reason));
            Ok(())
        };
        if probe {
            let input = match &part {
                ChatPart::Image(_) if index == 1 => "image-replacement",
                ChatPart::Image(_) => "image",
                ChatPart::Video(_) => "video",
                ChatPart::Audio(_) => "audio",
                _ => anyhow::bail!("expected a media input"),
            };
            super::conformance("controlled_session", input, run)?;
        } else {
            run()?;
        }
    }
    Ok(outputs)
}

/// Replay only the original pixels and sampling request. The publisher
/// independently selects frames and constructs its model inputs.
pub(super) fn raw_vision(part: &ChatPart) -> Result<serde_json::Value> {
    let (frames, sampling) = match part {
        ChatPart::Image(image) => (std::slice::from_ref(image), None),
        ChatPart::Video(video) => {
            let VideoSampling::FrameCount(count) = video.sampling() else {
                anyhow::bail!("expected an explicit video frame count")
            };
            (
                video.frames(),
                Some(json!({
                    "count": count,
                    "fps": video.source_fps().context("missing video frame rate")?,
                })),
            )
        }
        _ => anyhow::bail!("expected an RGB image or video"),
    };
    let first = frames.first().context("empty video")?;
    Ok(json!({
        "height":first.height(), "width":first.width(), "sampling":sampling,
        "frames":frames.iter().map(RgbImage::pixels).collect::<Vec<_>>(),
    }))
}

/// Read the native model inputs before prefill. Keep observations on this
/// side of the process boundary, including the actual unpadded extents.
pub(super) fn observe_media(
    runtime: &backend::Runtime,
    prompt: &super::PreparedTextPrompt<backend::DeviceTensor>,
    source: &ChatPart,
    family: &str,
) -> Result<super::reference::MediaObservation> {
    use oi_kit_inference_core::{InputExtent, InputMetadataKey, PreparedInputPayload};
    use oi_kit_inference_nn::{Tensor, TensorElementType};

    fn export(
        runtime: &backend::Runtime,
        x: &(impl Clone + Into<backend::NativeTensor>),
    ) -> Result<(Vec<usize>, Vec<f32>)> {
        let tensor: backend::NativeTensor = x.clone().into();
        let shape = tensor
            .shape()
            .iter()
            .map(|&n| usize::try_from(n))
            .collect::<Result<Vec<_>, _>>()?;
        let values = if tensor.element_type() == Some(TensorElementType::I32) {
            tensor
                .to_i32_vec(backend::context(runtime))?
                .into_iter()
                .map(|v| v as f32)
                .collect()
        } else {
            backend::scores(runtime, tensor)?
        };
        Ok((shape, values))
    }
    let (raw, payload) = match source {
        #[cfg(feature = "audio")]
        ChatPart::Audio(audio) => (
            json!({"samples": audio.samples(), "sampling_rate": audio.sample_rate()}),
            match family {
                "inkling" => "codes",
                "muse_spark" => "waveform",
                _ => "features",
            },
        ),
        _ => (raw_vision(source)?, "pixels"),
    };
    let mut observation = super::reference::MediaObservation::new(raw);
    prompt.with_borrowed(|view| {
        for part in view.parts {
            let (shape, values) = match part.payload() {
                PreparedInputPayload::TokenIds(_) => continue,
                PreparedInputPayload::Embeddings(_) => {
                    anyhow::bail!("publisher requires unprojected inputs")
                }
                PreparedInputPayload::Tensor(tensor) => export(runtime, tensor)?,
            };
            if payload == "waveform" {
                let [InputExtent::AudioValidSamples(samples)] = part.extents() else {
                    anyhow::bail!("missing valid waveform length")
                };
                ensure!(
                    shape.len() == 2 && shape[0] == 1 && *samples <= shape[1],
                    "invalid waveform extent"
                );
                let mask = (0..shape[1]).map(|i| f32::from(i < *samples)).collect();
                observation.append("mask", shape.clone(), mask)?;
            }
            observation.append(payload, shape, values)?;
            for (key, tensor) in part.metadata() {
                let name = match key {
                    InputMetadataKey::AudioMask => "mask",
                    InputMetadataKey::PatchGrid => "grid",
                    InputMetadataKey::PatchPositions => "positions",
                    _ => anyhow::bail!("unexpected processor metadata {key:?}"),
                };
                let (shape, values) = export(runtime, tensor)?;
                observation.append(name, shape, values)?;
            }
            for extent in part.extents() {
                if let InputExtent::PatchGrid {
                    time,
                    height,
                    width,
                } = extent
                {
                    // Inkling 2 conveys the patch grid as a host extent alone.
                    let name = if part.metadata().contains_key(&InputMetadataKey::PatchGrid) {
                        "extent"
                    } else {
                        "grid"
                    };
                    observation.append(
                        name,
                        vec![1, 3],
                        vec![*time as f32, *height as f32, *width as f32],
                    )?;
                }
            }
        }
        Ok(observation)
    })
}
