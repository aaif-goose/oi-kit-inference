//! Header-only admission for separately supplied embedded prediction weights:
//! a SafeTensors checkpoint or a head-only qwen4exp GGUF file.

use std::{collections::BTreeMap, path::Path};

use oi_kit_inference_core::{
    artifact::{ArtifactError, ArtifactFile},
    checkpoint::TensorCatalog,
    ArtifactFormat, ArtifactInspection, GgufCompanionRequirement, ModelConfiguration,
    ModelConfigurationResolver, ResolvedModelConfiguration, ValidatedGguf,
};

use crate::{
    configuration::{PortableSafetensorsCatalog, SafetensorsModelConfig, MODEL_CONFIGURATIONS},
    qwen4_exp::{
        checkpoint::schema::SafetensorsEncoding, prepared::PredictionHeaderPlan, Declaration,
    },
};

#[derive(Debug, Clone)]
pub(crate) struct InspectedPredictionSource {
    source: Source,
    files: Vec<ArtifactFile>,
}

#[derive(Debug, Clone)]
enum Source {
    Safetensors(ArtifactInspection<PredictionHeaderPlan>),
    /// Prediction head of a GGUF file; its plan is formed against the target.
    Gguf {
        checkpoint: oi_kit_inference_gguf::Checkpoint,
        plan: Option<PredictionHeaderPlan>,
    },
}

impl InspectedPredictionSource {
    pub(crate) fn inspect(path: &Path) -> Result<Self, ArtifactError> {
        let inspection =
            oi_kit_inference_core::artifact::inspect_artifact(path, &PredictionResolver)?;
        match inspection.architecture_plan() {
            PredictionPlan::Admitted(header) => {
                let header = header.clone();
                let shards = inspection.safetensors_shards().ok_or_else(|| {
                    invalid("prediction companion has no retained SafeTensors shards")
                })?;
                let mut files = shards
                    .logical_payload_paths()
                    .iter()
                    .map(|(role, path)| ArtifactFile::new(format!("prediction/{role}"), path))
                    .collect::<Vec<_>>();
                files.push(ArtifactFile::new(
                    "prediction/config.json",
                    inspection.path().join("config.json"),
                ));
                Ok(Self {
                    source: Source::Safetensors(inspection.map_architecture_plan(|_| header)),
                    files,
                })
            }
            PredictionPlan::Gguf => {
                let checkpoint = inspection
                    .validated_gguf()
                    .ok_or_else(|| invalid("prediction companion has no validated GGUF headers"))?
                    .checkpoint()
                    .clone();
                let files = checkpoint
                    .shards()
                    .iter()
                    .map(|shard| {
                        ArtifactFile::new(
                            format!("prediction/split/{:05}", shard.split_no()),
                            shard.path(),
                        )
                    })
                    .collect();
                Ok(Self {
                    source: Source::Gguf {
                        checkpoint,
                        plan: None,
                    },
                    files,
                })
            }
            PredictionPlan::Unadmitted(..) => {
                Err(invalid("prediction companion header was not admitted"))
            }
        }
    }

    /// The head embedded in an admitted GGUF target file. Its files are the
    /// primary artifact's and are not listed again.
    pub(crate) fn embedded(
        checkpoint: &oi_kit_inference_gguf::Checkpoint,
        target: &crate::qwen4_exp::config::Config,
    ) -> Result<Self, ArtifactError> {
        Self {
            source: Source::Gguf {
                checkpoint: checkpoint.clone(),
                plan: None,
            },
            files: Vec::new(),
        }
        .for_target(target)
    }

    /// Forms a GGUF head's plan against the admitted target; a SafeTensors
    /// source is already complete and is matched when it is attached.
    pub(crate) fn for_target(
        self,
        target: &crate::qwen4_exp::config::Config,
    ) -> Result<Self, ArtifactError> {
        match self.source {
            Source::Gguf { checkpoint, .. } => {
                let plan = PredictionHeaderPlan::gguf(&checkpoint, target)
                    .map_err(|error| invalid(error.to_string()))?;
                Ok(Self {
                    source: Source::Gguf {
                        checkpoint,
                        plan: Some(plan),
                    },
                    files: self.files,
                })
            }
            source => Ok(Self {
                source,
                files: self.files,
            }),
        }
    }

    pub(crate) fn for_gguf_target(
        self,
        target: &crate::qwen4_exp::checkpoint::gguf_text::GgufTextPlan,
    ) -> Result<Self, ArtifactError> {
        let Source::Gguf { checkpoint, .. } = &self.source else {
            return Ok(self);
        };
        let target_identity = target.checkpoint().metadata();
        let flash_layout = ["general.name", "general.basename"]
            .into_iter()
            .filter_map(|key| target_identity.get(key)?.as_str())
            .any(|name| {
                name.to_ascii_lowercase()
                    .replace([' ', '_'], "-")
                    .contains("flash-next")
            })
            || checkpoint
                .metadata()
                .contains_key("qwen4exp.nextn_shared_target_tensors");
        if !flash_layout {
            if let Ok(source) = self.clone().for_target(target.config()) {
                return Ok(source);
            }
        }
        let plan =
            crate::qwen4_exp::prepared::prepare_flash_gguf_prediction(checkpoint.clone(), target)
                .map_err(|error| invalid(error.to_string()))?;
        Ok(Self {
            source: Source::Gguf {
                checkpoint: checkpoint.clone(),
                plan: Some(plan),
            },
            files: self.files,
        })
    }

    pub(crate) fn header_plan(&self) -> &PredictionHeaderPlan {
        match &self.source {
            Source::Safetensors(inspection) => inspection.architecture_plan(),
            Source::Gguf { plan, .. } => plan
                .as_ref()
                .expect("GGUF prediction sources are formed against their target"),
        }
    }

    pub(crate) fn artifact_declaration(
        &self,
    ) -> Result<crate::artifact_preparation::PhysicalArtifactPreparation, ArtifactError> {
        match &self.source {
            Source::Safetensors(inspection) => {
                let shards = inspection.safetensors_shards().ok_or_else(|| {
                    invalid("prediction companion has no retained SafeTensors shards")
                })?;
                Ok(
                    crate::artifact_preparation::PhysicalArtifactPreparation::Safetensors {
                        catalog: oi_kit_inference_core::artifact::prepared_safetensors_metadata(
                            inspection.tensors(),
                        )?,
                        shards: shards.clone(),
                        resolution: self.header_plan().resolution().clone(),
                        namespace: None,
                    },
                )
            }
            Source::Gguf { .. } => {
                let plan = self.header_plan();
                let (checkpoint, mapping) = plan
                    .gguf_source()
                    .ok_or_else(|| invalid("GGUF prediction plan has no GGUF source"))?;
                Ok(
                    crate::artifact_preparation::PhysicalArtifactPreparation::Gguf {
                        checkpoint: checkpoint.clone(),
                        mapping: mapping.to_vec(),
                        resolution: plan.resolution().clone(),
                    },
                )
            }
        }
    }

    /// Keys of the opened prediction source.
    pub(crate) fn source_keys(&self) -> std::collections::BTreeSet<String> {
        self.header_plan().source_keys()
    }

    pub(crate) fn files(&self) -> Vec<ArtifactFile> {
        self.files.clone()
    }
}

#[derive(Debug, Clone)]
enum PredictionPlan {
    Unadmitted(std::sync::Arc<Declaration>, SafetensorsEncoding),
    Admitted(PredictionHeaderPlan),
    /// A head-only qwen4exp GGUF file, admitted by its header.
    Gguf,
}

struct PredictionResolver;

impl ModelConfigurationResolver for PredictionResolver {
    type ArtifactPlan = PredictionPlan;

    fn resolve_safetensors(
        &self,
        json: &serde_json::Value,
    ) -> Result<ResolvedModelConfiguration<Self::ArtifactPlan>, ArtifactError> {
        let (configuration, plan) = MODEL_CONFIGURATIONS.resolve_safetensors(json)?.into_parts();
        let Some(architecture) = plan.safetensors_architecture() else {
            return Err(invalid(
                "prediction companion requires a SafeTensors configuration",
            ));
        };
        let SafetensorsModelConfig::Qwen4Exp(config, encoding) = architecture.model() else {
            return Err(invalid(
                "this prediction companion requires a Qwen4Exp configuration",
            ));
        };
        Ok(ResolvedModelConfiguration::new(
            configuration,
            PredictionPlan::Unadmitted(config.clone(), encoding.clone()),
        ))
    }

    fn resolve_gguf(
        &self,
        architecture: &str,
        checkpoint: &oi_kit_inference_gguf::Checkpoint,
    ) -> Result<ResolvedModelConfiguration<Self::ArtifactPlan>, ArtifactError> {
        if architecture != "qwen4exp" {
            return Err(invalid(
                "a GGUF prediction companion requires a qwen4exp file",
            ));
        }
        let declares_head = checkpoint
            .metadata()
            .get("qwen4exp.nextn_predict_layers")
            .and_then(oi_kit_inference_gguf::MetadataValue::as_i64)
            .is_some_and(|layers| layers > 0);
        if !declares_head
            || checkpoint
                .tensors()
                .any(|t| t.descriptor().name.starts_with("blk.0."))
        {
            return Err(invalid(
                "a GGUF prediction companion must be a head-only qwen4exp file",
            ));
        }
        Ok(ResolvedModelConfiguration::new(
            ModelConfiguration::new(
                architecture,
                architecture,
                "qwen4_exp",
                oi_kit_inference_core::LoadingProtocol::Model,
                None,
            )?,
            PredictionPlan::Gguf,
        ))
    }

    fn gguf_companion_requirements(
        &self,
        _architecture: &str,
        _checkpoint: &oi_kit_inference_gguf::Checkpoint,
    ) -> Result<Vec<GgufCompanionRequirement>, ArtifactError> {
        Ok(Vec::new())
    }

    fn artifact_plan(
        &self,
        _sidecars: &BTreeMap<String, Vec<u8>>,
        format: ArtifactFormat,
        _configuration: &ModelConfiguration,
        tensors: &TensorCatalog,
        _validated_gguf: Option<&ValidatedGguf>,
        resolved_plan: Self::ArtifactPlan,
    ) -> Result<Self::ArtifactPlan, ArtifactError> {
        let (config, encoding) = match resolved_plan {
            PredictionPlan::Unadmitted(config, encoding) => (config, encoding),
            PredictionPlan::Gguf if format == ArtifactFormat::Gguf => {
                return Ok(PredictionPlan::Gguf)
            }
            _ => return Err(invalid("prediction companion header is already admitted")),
        };
        if format != ArtifactFormat::SafeTensors {
            return Err(invalid(
                "SafeTensors prediction configuration requires SafeTensors weights",
            ));
        }
        let physical = tensors
            .descriptors()
            .filter(|tensor| tensor.name.starts_with("mtp."))
            .map(|tensor| {
                let storage = tensor.storage.as_ref().ok_or_else(|| {
                    invalid(format!(
                        "prediction tensor {:?} has no storage provenance",
                        tensor.name
                    ))
                })?;
                let dtype = crate::replicated_text::stored_dtype(&tensor.dtype)
                    .map_err(|error| invalid(error.to_string()))?;
                let source = oi_kit_inference_runtime::ReplicatedTextPhysicalSource::new(
                    &tensor.name,
                    &tensor.name,
                    std::path::PathBuf::from(&storage.member),
                    &tensor.name,
                    oi_kit_inference_checkpoint::SourceTensorEncoding::Safetensors(dtype),
                    storage.length,
                )
                .map_err(|error| invalid(error.to_string()))?;
                Ok((tensor.name.clone(), source))
            })
            .collect::<Result<BTreeMap<_, _>, ArtifactError>>()?;
        PredictionHeaderPlan::prepare(
            &PortableSafetensorsCatalog(tensors),
            config,
            encoding,
            physical,
        )
        .map(PredictionPlan::Admitted)
        .map_err(|error| invalid(error.to_string()))
    }
}

fn invalid(message: impl Into<String>) -> ArtifactError {
    ArtifactError::InvalidArchitecturePlan(message.into())
}
