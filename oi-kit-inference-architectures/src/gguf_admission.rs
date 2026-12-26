//! Complete backend-neutral GGUF family admission.

use std::collections::{BTreeSet, HashMap};

use oi_kit_inference_checkpoint::schema::{
    GgufCheckpointPlan, GgufTensorConstraint, GgufTypeConstraint, LinearCompanionConstraint,
    LinearCompanionKind, TensorRole,
};
use oi_kit_inference_core::artifact::ArtifactError;
use oi_kit_inference_gguf::GgmlType;

use oi_kit_inference_checkpoint::validation::{validate_gguf_plan, CheckpointValidation};
use oi_kit_inference_gguf::{Checkpoint, MetadataValue};

use crate::{
    configuration::{GgufArchitecturePlan, GgufModelConfig},
    GgufArchitecture,
};

/// Selects logical floating rows for the split matrices consumed by gate/up fusion.
fn prepare_split_expert_rows(
    checkpoint: &oi_kit_inference_gguf::Checkpoint,
    shared: bool,
) -> Result<Option<oi_kit_inference_gguf::Checkpoint>, String> {
    use oi_kit_inference_gguf::QuantizedTensorRepresentation;
    let split = checkpoint
        .tensors()
        .map(|tensor| tensor.descriptor())
        .filter(|tensor| {
            let projection = tensor
                .name
                .strip_suffix(".weight")
                .and_then(|name| name.rsplit('.').next());
            (matches!(projection, Some("ffn_gate_exps" | "ffn_up_exps"))
                || (shared && matches!(projection, Some("ffn_gate_shexp" | "ffn_up_shexp"))))
                && tensor
                    .ggml_type
                    .block_and_bytes()
                    .is_ok_and(|(values, _)| values > 1)
        })
        .map(|tensor| tensor.name.clone())
        .collect::<Vec<_>>();
    if split.is_empty() {
        return Ok(None);
    }
    checkpoint
        .clone()
        .into_tensor_representation(split, QuantizedTensorRepresentation::DecodedF32)
        .map(Some)
        .map_err(|error| error.to_string())
}

pub(crate) fn resolve(
    architecture: GgufArchitecture,
    checkpoint: &Checkpoint,
) -> Result<(GgufArchitecturePlan, CheckpointValidation), ArtifactError> {
    let architecture = if crate::mistral_moe::is_gguf(checkpoint) {
        GgufArchitecture::Mistral4
    } else {
        architecture
    };
    let prepared = match architecture {
        GgufArchitecture::Mistral4 | GgufArchitecture::DeepSeek2 => {
            crate::latent_moe::checkpoint::prepare_mla_gguf_recipes(checkpoint)?
        }
        GgufArchitecture::DeepSeek4 => {
            crate::deepseek::checkpoint::prepare_v4_gguf_values(checkpoint)?
        }
        GgufArchitecture::Lfm2Moe
        | GgufArchitecture::Inkling
        | GgufArchitecture::MuseGlimmer
        | GgufArchitecture::MuseSpark => {
            prepare_split_expert_rows(checkpoint, true).map_err(ArtifactError::InvalidArtifact)?
        }
        GgufArchitecture::Qwen35Moe | GgufArchitecture::Qwen3Next => {
            prepare_split_expert_rows(checkpoint, false).map_err(ArtifactError::InvalidArtifact)?
        }
        _ => None,
    };
    let checkpoint = prepared.as_ref().unwrap_or(checkpoint);
    let (model, mut plan, validation, lfm2, lfm3, kimi, nemotron, dense, gpt_oss, qwen, k2) =
        resolve_family(architecture, checkpoint).map_err(ArtifactError::InvalidArtifact)?;
    if dense.is_some()
        || matches!(&model, GgufModelConfig::QwenHybrid(args) if !args.text.is_moe())
        || (matches!(&model, GgufModelConfig::Lfm3(_))
            && !crate::lfm3::vision::gguf::is_released_backbone(checkpoint))
    {
        admit_dense_nvfp4(checkpoint, &mut plan)?;
    }
    let tensor_mapping = canonical_tensor_mapping(checkpoint, &model, &plan)
        .map_err(ArtifactError::InvalidArtifact)?;
    let validation = validation.unwrap_or_else(|| validate_gguf_plan(checkpoint, &plan));
    Ok((
        GgufArchitecturePlan::new(
            architecture,
            model,
            plan,
            tensor_mapping,
            lfm2,
            lfm3,
            kimi,
            nemotron,
            dense,
            gpt_oss,
            qwen,
            k2,
        )
        .with_prepared_checkpoint(prepared),
        validation,
    ))
}

/// GGML's NVFP4 matrix dot applies a separately stored weight multiplier.
fn admit_dense_nvfp4(
    checkpoint: &Checkpoint,
    plan: &mut GgufCheckpointPlan,
) -> Result<(), ArtifactError> {
    if !checkpoint
        .tensors()
        .any(|tensor| tensor.descriptor().ggml_type == GgmlType::NvFp4)
    {
        return Ok(());
    }
    let tensors = checkpoint
        .tensors()
        .map(|tensor| (tensor.descriptor().name.as_str(), tensor.descriptor()))
        .collect::<HashMap<_, _>>();
    for constraints in std::iter::once(&mut plan.common_tensors).chain(
        plan.layout_groups
            .iter_mut()
            .flat_map(|group| &mut group.variants)
            .map(|variant| &mut variant.tensors),
    ) {
        let mut companions = Vec::new();
        for matrix in constraints
            .iter()
            .filter(|constraint| constraint.encoding.accepts(GgmlType::NvFp4))
        {
            let Some(weight) = std::iter::once(&matrix.key)
                .chain(&matrix.aliases)
                .find_map(|name| tensors.get(name.as_str()).copied())
            else {
                continue;
            };
            if weight.ggml_type != GgmlType::NvFp4 || weight.dimensions.len() != 2 {
                continue;
            }
            if matrix.key == "token_embd.weight" {
                // GGML GET_ROWS reads the block values directly. Its lookup table
                // cannot use the scaled matrix projection contract below.
                return Err(ArtifactError::UnsupportedGgufLookup {
                    tensor: weight.name.clone(),
                    encoding: weight.ggml_type,
                });
            }
            let Some(prefix) = weight.name.strip_suffix(".weight") else {
                continue;
            };
            for (suffix, required) in [("scale", true), ("input_scale", false)] {
                let name = format!("{prefix}.{suffix}");
                let actual = tensors.get(name.as_str());
                if !required && actual.is_none() {
                    continue;
                }
                let scalar = actual.filter(|tensor| {
                    tensor.ggml_type == GgmlType::F32
                        && tensor.dimensions.iter().all(|&axis| axis == 1)
                });
                let Some(scalar) = scalar else {
                    if required
                        && actual.is_some_and(|tensor| {
                            tensor.ggml_type == GgmlType::F32
                                && tensor.dimensions.first() == Some(&weight.dimensions[1])
                                && tensor.dimensions[1..].iter().all(|&axis| axis == 1)
                        })
                    {
                        return Err(ArtifactError::UnsupportedGgufRowScale {
                            weight: weight.name.clone(),
                            encoding: weight.ggml_type,
                            scale: name,
                            rows: weight.dimensions[1],
                        });
                    }
                    return Err(ArtifactError::GgufMatrixScale {
                        weight: weight.name.clone(),
                        encoding: weight.ggml_type,
                        scale: name,
                        actual: actual.map(|t| (t.ggml_type, t.dimensions.clone())),
                    });
                };
                let mut constraint = GgufTensorConstraint::required(
                    name,
                    vec![1; scalar.dimensions.len()],
                    GgufTypeConstraint::Exact(GgmlType::F32),
                );
                if required {
                    constraint.role = TensorRole::Companion;
                    constraint.linear_companion = Some(LinearCompanionConstraint {
                        primary: weight.name.clone(),
                        kind: LinearCompanionKind::GlobalScale,
                    });
                } else {
                    // Floating-input GGML block dots use their dynamic Q8 activation scale.
                    constraint.role = TensorRole::ArtifactMetadata;
                }
                companions.push(constraint);
            }
        }
        constraints.extend(companions);
    }
    Ok(())
}

fn canonical_tensor_mapping(
    checkpoint: &Checkpoint,
    model: &GgufModelConfig,
    plan: &oi_kit_inference_checkpoint::schema::GgufCheckpointPlan,
) -> Result<Vec<oi_kit_inference_gguf::TranslatedTensorLayout>, String> {
    let mapping = match model {
        GgufModelConfig::NemotronLabsDiffusion(plan) => return Ok(plan.mapping().to_vec()),
        GgufModelConfig::Qwen4Exp(plan) => return Ok(plan.text_plan().mapping().to_vec()),
        GgufModelConfig::VoiceChat(_) => checkpoint.translated_outputs(str::to_owned),
        GgufModelConfig::Inkling2Loop(config) => config
            .prepared_checkpoint()
            .translated_outputs(str::to_owned),
        GgufModelConfig::MlaMoe(_) => checkpoint
            .translated_outputs(crate::latent_moe::checkpoint::translate_mla_moe_gguf_weight_name),
        GgufModelConfig::DeepSeekV4(_) => {
            checkpoint.translated_outputs(crate::deepseek::translate_v4_gguf_weight_name)
        }
        GgufModelConfig::DiffusionGemma(config) => {
            let names = crate::diffusion_gemma::GgufNames::new(config)?;
            checkpoint.translated_outputs(|name| names.translate(name))
        }
        GgufModelConfig::Gemma4(config) => {
            let names = crate::gemma4::TextGgufNames::new(
                &config.text,
                config.pinned(),
                config.blocks(),
                config.dense_scopes(),
                config.attention_scopes(),
                config.routed_scopes(),
            )?;
            checkpoint.translated_outputs(|name| names.translate_family(name))
        }
        GgufModelConfig::GptOss(_) => {
            checkpoint.translated_outputs(crate::gpt_oss::translate_gguf_weight_name)
        }
        GgufModelConfig::Inkling(args) => checkpoint.translated_outputs(|name| {
            crate::inkling::translate_gguf_weight_name_for_model(name, args)
        }),
        GgufModelConfig::K2Horizon(_) => {
            checkpoint.translated_outputs(crate::k2_horizon::translate_gguf_weight_name)
        }
        GgufModelConfig::KimiLinear(_) => {
            checkpoint.translated_outputs(crate::kimi_linear::translate_gguf_weight_name)
        }
        GgufModelConfig::Lfm2(args) => checkpoint.translated_outputs(|name| {
            crate::lfm2::translate_gguf_weight_name(name, args.has_sparse_moe_layers())
        }),
        GgufModelConfig::Lfm3(_) => {
            checkpoint.translated_outputs(crate::lfm3::translate_gguf_weight_name)
        }
        GgufModelConfig::Gemma2(_) => {
            checkpoint.translated_outputs(crate::gemma2::translate_gguf_weight_name)
        }
        GgufModelConfig::Llama(args) => checkpoint.translated_outputs(|name| {
            crate::llama::translate_gguf_weight_name_for_model(name, args)
        }),
        GgufModelConfig::Nanbeige(_) => {
            checkpoint.translated_outputs(crate::llama::translate_gguf_weight_name)
        }
        GgufModelConfig::Muse(args) => {
            let names = crate::muse::TextGgufNames::new(args)?;
            checkpoint.translated_outputs(|name| names.translate(name))
        }
        GgufModelConfig::NemotronH(_) => {
            checkpoint.translated_outputs(crate::nemotron_h::translate_gguf_weight_name)
        }
        GgufModelConfig::Qwen(args) => checkpoint.translated_outputs(|name| {
            crate::qwen::translate_gguf_weight_name(name, args.is_moe())
        }),
        GgufModelConfig::QwenHybrid(args) => {
            return crate::qwen::hybrid::gguf_tensor_mapping(checkpoint, plan, &args.text);
        }
    };
    mapping.map_err(|error| error.to_string())
}

fn checkpoint_linear_formats(
    checkpoint: &Checkpoint,
    translate: impl Fn(&str) -> String,
) -> Result<HashMap<String, oi_kit_inference_checkpoint::WeightQuantization>, String> {
    let mut formats = HashMap::new();
    for shard in checkpoint.shards() {
        for tensor in shard
            .tensors()
            .iter()
            .filter(|tensor| tensor.descriptor().dimensions.len() >= 2)
        {
            if let Some(format) = crate::linear_format::gguf_tensor_format(tensor, shard.endian())?
                .weight_quantization()
            {
                let name = translate(&tensor.descriptor().name);
                if formats.insert(name.clone(), format).is_some() {
                    return Err(format!("duplicate GGUF matrix format {name:?}"));
                }
            }
        }
    }
    Ok(formats)
}

/// Parse the latent-attention decoder declared by a GGUF tensor catalog.
/// Some Mistral releases use the same architecture key as DeepSeek and GLM.
pub fn parse_mla_moe_gguf(
    catalog: &impl crate::GgufTensorCatalog,
    metadata: &HashMap<String, MetadataValue>,
) -> Result<crate::latent_moe::MlaMoeArgs, crate::latent_moe::config::ConfigError> {
    if crate::mistral_moe::recognizes_gguf(metadata) {
        crate::mistral_moe::parse_gguf(catalog, metadata)
    } else {
        crate::deepseek::parse_mla_moe_gguf(catalog, metadata)
    }
}

// Keep the selected representation and companions for direct expert matrices.
// Split projections with a common encoding pass their format to the fused owner.
fn direct_expert_formats(
    checkpoint: &Checkpoint,
    translate: impl Fn(&str) -> String,
) -> Result<HashMap<String, oi_kit_inference_checkpoint::WeightQuantization>, String> {
    Ok(checkpoint_linear_formats(checkpoint, translate)?
        .into_iter()
        .filter_map(|(mut name, format)| {
            if name.ends_with(".weight") {
                name.truncate(name.len() - ".weight".len());
            }
            (name.ends_with(".experts.down_proj")
                || name.ends_with(".experts.gate_up_proj")
                || name.ends_with(".experts.gate_proj")
                || name.ends_with(".experts.up_proj"))
            .then_some((name, format))
        })
        .collect())
}

// Derived expert banks and embeddings need their exact physical format before
// cold recipes and parameter topology are constructed, including composite roots.
fn qwen_checkpoint_formats(
    args: &crate::qwen::ModelArgs,
    checkpoint: &Checkpoint,
) -> Result<crate::qwen::ModelArgs, String> {
    let mut formats = HashMap::new();
    for shard in checkpoint.shards() {
        for tensor in shard.tensors() {
            if tensor.descriptor().dimensions.len() < 2 {
                continue;
            }
            if let Some(format) = crate::linear_format::gguf_tensor_format(tensor, shard.endian())?
                .weight_quantization()
            {
                let name = crate::qwen::translate_gguf_weight_name(
                    &tensor.descriptor().name,
                    args.is_moe(),
                );
                let name = name.strip_prefix("model.").map_or_else(
                    || name.clone(),
                    |local| format!("{}.{local}", args.parameter_root),
                );
                if formats.insert(name.clone(), format).is_some() {
                    return Err(format!("duplicate Qwen GGUF parameter format {name:?}"));
                }
            }
        }
    }
    crate::qwen::with_checkpoint_formats(args, formats)
}

fn resolve_family(
    architecture: GgufArchitecture,
    checkpoint: &Checkpoint,
) -> Result<
    (
        GgufModelConfig,
        oi_kit_inference_checkpoint::schema::GgufCheckpointPlan,
        Option<CheckpointValidation>,
        Option<std::sync::Arc<crate::lfm2::Declaration>>,
        Option<std::sync::Arc<crate::lfm3::Declaration>>,
        Option<std::sync::Arc<crate::kimi_linear::Declaration>>,
        Option<std::sync::Arc<crate::nemotron_h::Declaration>>,
        Option<std::sync::Arc<crate::decoder::DecoderDeclaration>>,
        Option<std::sync::Arc<crate::gpt_oss::Declaration>>,
        Option<std::sync::Arc<crate::qwen::Declaration>>,
        Option<std::sync::Arc<crate::k2_horizon::Declaration>>,
    ),
    String,
> {
    let mut metadata = checkpoint
        .metadata()
        .iter()
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect::<HashMap<String, MetadataValue>>();
    crate::gguf_catalog::supply_embedding_vocabulary(
        &mut metadata,
        format!("{}.vocab_size", architecture.metadata_name()),
        checkpoint,
    );
    let mut lfm2 = None;
    let mut lfm3 = None;
    let mut kimi = None;
    let mut nemotron = None;
    let mut dense = None;
    let mut gpt_oss = None;
    let mut qwen = None;
    let mut k2 = None;
    let result = match architecture {
        GgufArchitecture::NemotronLabsDiffusion => {
            let admitted =
                crate::nemotron_labs_diffusion::gguf::TextGgufPlan::from_checkpoint(checkpoint)
                    .map_err(|error| error.to_string())?;
            let plan = admitted.checkpoint().clone();
            Ok((GgufModelConfig::NemotronLabsDiffusion(admitted), plan, None))
        }

        GgufArchitecture::VoiceChat => {
            use crate::voicechat::checkpoint::{
                config_from_gguf_metadata, gguf_plan, validate_gguf_metadata, GgufLayout,
            };
            let config = config_from_gguf_metadata(checkpoint.metadata())?;
            validate_gguf_metadata(&config, GgufLayout::Complete, checkpoint.metadata())?;
            let plan = gguf_plan(&config, GgufLayout::Complete)?;
            Ok((GgufModelConfig::VoiceChat(config), plan, None))
        }
        GgufArchitecture::Qwen4Exp => {
            let header = crate::qwen4_exp::prepared::GgufTargetPlan::prepare(checkpoint)
                .map_err(|error| error.to_string())?;
            let plan = header.text_plan().checkpoint_plan().clone();
            Ok((
                GgufModelConfig::Qwen4Exp(std::sync::Arc::new(header)),
                plan,
                Some(CheckpointValidation::Exact),
            ))
        }
        GgufArchitecture::Mistral4 | GgufArchitecture::DeepSeek2 => {
            let args =
                parse_mla_moe_gguf(checkpoint, &metadata).map_err(|error| error.to_string())?;
            let mut formats = direct_expert_formats(
                checkpoint,
                crate::latent_moe::checkpoint::translate_mla_moe_gguf_weight_name,
            )?;
            for (layer, policy) in args.layer_schedule.iter().enumerate() {
                if !args.fused_gate_up && *policy == crate::latent_moe::LayerPolicy::SparseMoe {
                    let bank = crate::latent_moe::mla_moe::expert_bank_spec(&args, layer)
                        .map_err(|e| e.to_string())?;
                    let params = bank.packed_parameters().map_err(|e| e.to_string())?;
                    let root = format!("model.layers.{layer}.mlp.experts");
                    crate::format_references::rehome_split_matrix_format(
                        &mut formats,
                        &params.gate_up().parameter.id,
                        [format!("{root}.gate_proj"), format!("{root}.up_proj")],
                    )?;
                }
            }
            let args = crate::latent_moe::checkpoint::mla_moe_with_checkpoint_formats(
                &args,
                formats
                    .into_iter()
                    .map(|(name, format)| (name, format.into()))
                    .collect(),
            )?;
            let plan = crate::latent_moe::checkpoint::mla_moe_gguf_plan(&args)?;
            Ok((GgufModelConfig::MlaMoe(args), plan, None))
        }
        GgufArchitecture::DeepSeek4 => {
            let args =
                crate::deepseek::parse_v4_gguf(&metadata).map_err(|error| error.to_string())?;
            let plan = crate::deepseek::v4_gguf_plan(&args)?;
            let args = crate::deepseek::checkpoint::v4_gguf_expert_formats(checkpoint, &args)?;
            Ok((GgufModelConfig::DeepSeekV4(args), plan, None))
        }
        GgufArchitecture::DiffusionGemma => {
            let config =
                crate::diffusion_gemma::FamilyConfig::from_gguf_metadata(checkpoint, &metadata)
                    .map_err(|error| error.to_string())?;
            let names = crate::diffusion_gemma::GgufNames::new(&config)?;
            let formats = checkpoint_linear_formats(checkpoint, |name| names.translate(name))?;
            let config = config
                .with_checkpoint_formats(formats)
                .map_err(|e| e.to_string())?;
            let plan = crate::diffusion_gemma::gguf_plan(&config)?;
            Ok((GgufModelConfig::DiffusionGemma(config), plan, None))
        }
        GgufArchitecture::Gemma4 => {
            let names = checkpoint
                .logical_outputs()
                .map(|output| output.name.clone())
                .collect::<BTreeSet<_>>();
            let text = crate::gemma4::ModelArgs::from_gguf_metadata(&names, &metadata)
                .map_err(|error| error.to_string())?;
            let family = crate::gemma4::family_from_gguf_metadata(text, &metadata, None)
                .map_err(|error| error.to_string())?;
            let family = crate::gemma4::checkpoint::with_gguf_routed_formats(&family, checkpoint)?;
            let plan = crate::gemma4::gguf_plan(&family)?;
            Ok((GgufModelConfig::Gemma4(family), plan, None))
        }
        GgufArchitecture::GptOss => {
            let args = crate::gpt_oss::model_args_from_gguf_catalog(&metadata)
                .map_err(|error| error.to_string())?;
            let declaration = std::sync::Arc::new(
                crate::gpt_oss::Declaration::new(args.clone()).map_err(|e| e.to_string())?,
            );
            let plan = crate::gpt_oss::gguf_plan(&declaration)?;
            let validation = crate::gpt_oss::validate_gguf(checkpoint, &declaration);
            gpt_oss = Some(declaration);
            Ok((GgufModelConfig::GptOss(args), plan, Some(validation)))
        }
        GgufArchitecture::Inkling2Loop => {
            let metadata = checkpoint.metadata();
            let config = crate::inkling2_loop::GgufDecoderConfig::from_checkpoint(checkpoint)
                .map_err(|e| e.to_string())?;
            let plan = config.checkpoint(metadata).map_err(|e| e.to_string())?;
            Ok((GgufModelConfig::Inkling2Loop(config), plan, None))
        }
        GgufArchitecture::Inkling => {
            let args = crate::inkling::ModelArgs::from_gguf_metadata(&metadata)
                .map_err(|error| error.to_string())?;
            let plan = crate::inkling::gguf_plan(&args)?;
            Ok((GgufModelConfig::Inkling(args), plan, None))
        }
        GgufArchitecture::KimiLinear => {
            let args = crate::kimi_linear::model_args_from_gguf_catalog(checkpoint, &metadata)
                .map_err(|error| error.to_string())?;
            let declaration = std::sync::Arc::new(
                crate::kimi_linear::Declaration::new(args.clone()).map_err(|e| e.to_string())?,
            );
            let plan = crate::kimi_linear::gguf_plan(&declaration)?;
            kimi = Some(declaration);
            Ok((GgufModelConfig::KimiLinear(args), plan, None))
        }
        GgufArchitecture::Lfm2 | GgufArchitecture::Lfm2Moe => {
            let args = crate::lfm2::model_args_from_gguf_catalog(checkpoint, &metadata)
                .map_err(|error| error.to_string())?;
            let args = if args.has_sparse_moe_layers() {
                let formats = direct_expert_formats(checkpoint, |name| {
                    crate::lfm2::translate_gguf_weight_name(name, true)
                })?;
                crate::lfm2::with_checkpoint_formats(&args, formats)?
            } else {
                args
            };
            let declaration = std::sync::Arc::new(
                crate::lfm2::Declaration::new(args.clone()).map_err(|e| e.to_string())?,
            );
            let plan = crate::lfm2::gguf_plan(&declaration)?;
            lfm2 = Some(declaration);
            Ok((GgufModelConfig::Lfm2(args), plan, None))
        }
        GgufArchitecture::Lfm3 => {
            let args = crate::lfm3::model_args_from_gguf_catalog(checkpoint, &metadata)
                .map_err(|error| error.to_string())?;
            crate::lfm3::checkpoint::validate_gguf_rope(checkpoint, &args)?;
            let declaration = std::sync::Arc::new(
                crate::lfm3::Declaration::new(args.clone()).map_err(|e| e.to_string())?,
            );
            let plan = if crate::lfm3::vision::gguf::is_released_backbone(checkpoint) {
                crate::lfm3::vision::gguf::vl_backbone_plan(checkpoint, &declaration)?
            } else {
                crate::lfm3::gguf_plan(&declaration)?
            };
            lfm3 = Some(declaration);
            Ok((GgufModelConfig::Lfm3(args), plan, None))
        }
        GgufArchitecture::Gemma2 => {
            let args = crate::gemma2::model_args_from_gguf_catalog(checkpoint, &metadata)
                .map_err(|e| e.to_string())?;
            let declaration = std::sync::Arc::new(
                crate::decoder::DecoderDeclaration::new(&args)
                    .map_err(|e| e.to_string())?
                    .with_gguf_lookup(),
            );
            let plan = crate::gemma2::gguf_plan(&args, &declaration)?;
            dense = Some(declaration);
            Ok((GgufModelConfig::Gemma2(args), plan, None))
        }
        GgufArchitecture::Nanbeige => {
            let args = crate::nanbeige::model_args_from_gguf_catalog(checkpoint, &metadata)
                .map_err(|e| e.to_string())?;
            let declaration = std::sync::Arc::new(
                crate::decoder::DecoderDeclaration::new(&args)
                    .map_err(|e| e.to_string())?
                    .with_gguf_lookup(),
            );
            let plan = crate::nanbeige::gguf_plan(&args, &declaration)?;
            dense = Some(declaration);
            Ok((GgufModelConfig::Nanbeige(args), plan, None))
        }
        GgufArchitecture::Llama | GgufArchitecture::Mistral | GgufArchitecture::Phi3 => {
            let mut args = crate::llama::model_args_from_gguf_catalog(checkpoint, &metadata)
                .map_err(|error| error.to_string())?;
            crate::llama::checkpoint::retain_rotary_factors(checkpoint, &mut args)?;
            if args.num_hidden_layers as usize > checkpoint.physical_tensor_count() {
                return Err(format!(
                    "configured layer count {} exceeds the entire {}-tensor GGUF catalog",
                    args.num_hidden_layers,
                    checkpoint.physical_tensor_count()
                ));
            }
            let declaration = std::sync::Arc::new(
                crate::decoder::DecoderDeclaration::new(&args)
                    .map_err(|e| e.to_string())?
                    .with_gguf_lookup(),
            );
            let plan = crate::llama::gguf_plan(&args, &declaration)?;
            dense = Some(declaration);
            Ok((GgufModelConfig::Llama(args), plan, None))
        }
        GgufArchitecture::MuseGlimmer | GgufArchitecture::MuseSpark => {
            let args = crate::muse::DecoderConfig::from_gguf_catalog(checkpoint, &metadata)
                .map_err(|error| error.to_string())?;
            let args = if args.is_moe() {
                let names = crate::muse::TextGgufNames::new(&args)?;
                let formats = direct_expert_formats(checkpoint, |name| names.translate(name))?;
                crate::muse::with_checkpoint_formats(&args, formats)?
            } else {
                args
            };
            let plan = crate::muse::gguf_plan(&args)?;
            Ok((GgufModelConfig::Muse(args), plan, None))
        }
        GgufArchitecture::NemotronH | GgufArchitecture::NemotronHMoe => {
            let args = crate::nemotron_h::model_args_from_gguf_catalog(checkpoint, &metadata)
                .map_err(|error| error.to_string())?;
            let declaration = std::sync::Arc::new(
                crate::nemotron_h::Declaration::new(args.clone()).map_err(|e| e.to_string())?,
            );
            let plan = declaration.gguf_plan()?;
            nemotron = Some(declaration);
            Ok((GgufModelConfig::NemotronH(args), plan, None))
        }
        GgufArchitecture::K2Horizon => {
            let mut args = crate::k2_horizon::model_args_from_gguf_catalog(checkpoint, &metadata)
                .map_err(|e| e.to_string())?;
            crate::k2_horizon::normalize_gguf_formats(&mut args, checkpoint)?;
            let declaration = std::sync::Arc::new(
                crate::k2_horizon::Declaration::new(args.clone())
                    .map_err(|e| e.to_string())?
                    .with_gguf_lookup(),
            );
            let plan = crate::k2_horizon::gguf_plan(&declaration)?;
            dense = (!args.is_moe()).then(|| declaration.common().clone());
            k2 = Some(declaration);
            Ok((GgufModelConfig::K2Horizon(args), plan, None))
        }
        GgufArchitecture::Qwen2 | GgufArchitecture::Qwen3 | GgufArchitecture::Qwen3Moe => {
            let args = crate::qwen::model_args_from_gguf_catalog(checkpoint, &metadata)
                .map_err(|error| error.to_string())?;
            let args = qwen_checkpoint_formats(&args, checkpoint)?;
            let declaration = std::sync::Arc::new(
                crate::qwen::Declaration::new(args.clone())
                    .map_err(|e| e.to_string())?
                    .with_gguf_lookup(),
            );
            let plan = crate::qwen::gguf_plan(&declaration)?;
            dense = (!args.is_moe()).then(|| declaration.common().clone());
            qwen = Some(declaration);
            Ok((GgufModelConfig::Qwen(args), plan, None))
        }
        GgufArchitecture::Qwen3Vl | GgufArchitecture::Qwen3VlMoe => {
            let is_moe = architecture == GgufArchitecture::Qwen3VlMoe;
            let context = if is_moe {
                crate::qwen::TextConfigContext::Qwen3VlMoe
            } else {
                crate::qwen::TextConfigContext::Qwen3Vl
            };
            let args = crate::qwen::model_args_from_gguf_catalog_with_context(
                checkpoint, &metadata, context,
            )
            .map_err(|error| error.to_string())?;
            if args.is_moe() != is_moe {
                return Err("Qwen3-VL GGUF architecture and expert geometry disagree".into());
            }
            let args = qwen_checkpoint_formats(&args, checkpoint)?;
            let declaration = std::sync::Arc::new(
                crate::qwen::Declaration::new(args.clone())
                    .map_err(|e| e.to_string())?
                    .with_gguf_lookup(),
            );
            let plan = crate::qwen::gguf_plan(&declaration)?;
            dense = (!args.is_moe()).then(|| declaration.common().clone());
            qwen = Some(declaration);
            Ok((GgufModelConfig::Qwen(args), plan, None))
        }
        GgufArchitecture::Qwen35 | GgufArchitecture::Qwen35Moe | GgufArchitecture::Qwen3Next => {
            let (parsed, opaque_blocks) =
                crate::qwen::hybrid::gguf_config_and_prediction_blocks(checkpoint, &metadata)
                    .map_err(|error| error.to_string())?;
            let mut plan = crate::qwen::hybrid::gguf_plan(&parsed.text)?;
            // Admitted NextN blocks have required tensors in the primary schema.
            for tensor in checkpoint.tensors() {
                let name = &tensor.descriptor().name;
                let block = name
                    .strip_prefix("blk.")
                    .and_then(|s| s.split_once('.'))
                    .and_then(|(i, _)| i.parse().ok());
                if block.is_some_and(|i| opaque_blocks.contains(&i)) {
                    plan.catalog_policy
                        .explicitly_allowed_keys
                        .insert(name.clone());
                }
            }
            Ok((GgufModelConfig::QwenHybrid(parsed), plan, None))
        }
    };
    result.map(|(model, plan, validation)| {
        (
            model, plan, validation, lfm2, lfm3, kimi, nemotron, dense, gpt_oss, qwen, k2,
        )
    })
}
