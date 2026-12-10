//! Admission and exact source recipes for standalone DeepSeek V4 MLX MTP.

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use oi_kit_inference_checkpoint::{
    recipe::{ArtifactCatalog, DerivedWeightRecipe},
    safetensors::SafetensorsMetadataCatalog,
    schema::CatalogPolicy,
    store::TensorSelection,
    validation::resolve_safetensors_plan,
};
use oi_kit_inference_core::artifact::{
    safetensors_tensor_catalog, ArtifactError, ArtifactFile, CompanionSelection,
};
use serde_json::Value;

use crate::{
    artifact_preparation::PhysicalArtifactPreparation, configuration::PortableSafetensorsCatalog,
};

use super::{
    checkpoint::{append_v4_draft_specs, v4_mlx, v4_unit_recipes},
    V4Args,
};

pub(crate) const NAMESPACE: &str = "deepseek-v4-mlx-mtp/";

pub(crate) fn discover(
    primary: &Path,
    selection: CompanionSelection,
) -> Result<Option<PathBuf>, ArtifactError> {
    match selection {
        CompanionSelection::Disabled => Ok(None),
        CompanionSelection::Explicit(path) => Ok(Some(path)),
        CompanionSelection::Discover => {
            const NAME: &str = "DeepSeek-V4-Flash-MTP-bf16";
            let child = primary.join(NAME);
            let sibling = primary.parent().map(|parent| parent.join(NAME));
            match (
                child.is_dir(),
                sibling.filter(|path| path.is_dir() && path != primary),
            ) {
                (true, Some(_)) => Err(ArtifactError::InvalidArtifact(
                    "multiple DeepSeek V4 MLX draft directories found; select one explicitly"
                        .into(),
                )),
                (true, None) => Ok(Some(child)),
                (false, sibling) => Ok(sibling),
            }
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct AdmittedMlxDraft {
    args: V4Args,
    source: PhysicalArtifactPreparation,
    files: Vec<ArtifactFile>,
    config_path: PathBuf,
    config_bytes: Arc<[u8]>,
}

impl AdmittedMlxDraft {
    pub(crate) fn admit(
        path: &Path,
        target: &V4Args,
        target_config: &Value,
    ) -> Result<Self, ArtifactError> {
        let invalid = ArtifactError::InvalidArchitecturePlan;
        let config_path = path.join("config.json");
        let config_bytes = std::fs::read(&config_path)?;
        let config: Value = serde_json::from_slice(&config_bytes)?;
        if config["model_type"].as_str() != Some("deepseek_v4_mtp")
            || config["block_size"].as_i64() != Some(2)
        {
            return Err(invalid(
                "expected a standalone DeepSeek V4 MTP decoder with block size two".into(),
            ));
        }
        let source = &config["text_config"];
        let draft = super::parse_v4_config(source).map_err(|error| invalid(error.to_string()))?;
        if draft.num_nextn_predict_layers != 1
            || draft.dspark.is_some()
            || draft.model_type != target.model_type
            || draft.num_hidden_layers != target.num_hidden_layers
            || draft.vocab_size != target.vocab_size
            || draft.hidden_size != target.hidden_size
            || draft.hc_mult != target.hc_mult
            || ["bos_token_id", "eos_token_id"].iter().any(|key| {
                source
                    .get(*key)
                    .zip(target_config.get(*key))
                    .is_some_and(|(left, right)| left != right)
            })
        {
            return Err(invalid("standalone DeepSeek V4 MTP configuration differs from the target capture or vocabulary contract".into()));
        }
        let draft = draft
            .prediction_target()
            .and_then(|draft| draft.with_split_prediction(1, None, false))
            .map_err(|error| invalid(error.to_string()))?;
        let catalog = SafetensorsMetadataCatalog::discover(path)?;
        let tensors =
            safetensors_tensor_catalog(catalog.tensors(), |key| catalog.tensor_offset(key))?;
        let mut args = v4_mlx::resolve_layout(&draft, &config, &tensors, true)
            .map_err(invalid)?
            .ok_or_else(|| {
                invalid("standalone DeepSeek V4 MTP requires MLX format metadata".into())
            })?;
        let mut specs = Vec::new();
        append_v4_draft_specs(&mut specs, &args).map_err(invalid)?;
        let layout = Arc::make_mut(args.mlx_layout.as_mut().expect("retained MLX layout"));
        let mut checkpoint = layout.plan(&draft, specs).map_err(invalid)?;
        checkpoint.catalog_policy = CatalogPolicy::strict();
        let resolution =
            resolve_safetensors_plan(&PortableSafetensorsCatalog(&tensors), &checkpoint)
                .map_err(|error| invalid(format!("standalone DeepSeek V4 MTP: {error:?}")))?;
        layout.prefix_sources(NAMESPACE);
        let shards = catalog.admitted_shards();
        let mut files = shards
            .logical_payload_paths()
            .iter()
            .map(|(role, path)| ArtifactFile::new(format!("{NAMESPACE}{role}"), path))
            .collect::<Vec<_>>();
        files.push(ArtifactFile::new(
            format!("{NAMESPACE}config.json"),
            &config_path,
        ));
        Ok(Self {
            args,
            source: PhysicalArtifactPreparation::Safetensors {
                catalog: catalog.shared_tensors(),
                shards,
                resolution,
                namespace: Some(NAMESPACE),
            },
            files,
            config_path,
            config_bytes: config_bytes.into(),
        })
    }

    pub(crate) fn args(&self) -> &V4Args {
        &self.args
    }

    pub(crate) fn source(&self) -> &PhysicalArtifactPreparation {
        &self.source
    }

    pub(crate) fn files(&self) -> &[ArtifactFile] {
        &self.files
    }

    pub(crate) fn verify_configuration(&self) -> Result<(), ArtifactError> {
        if std::fs::read(&self.config_path)?.as_slice() != self.config_bytes.as_ref() {
            return Err(ArtifactError::InvalidArtifact(
                "DeepSeek V4 MTP configuration changed after inspection".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn recipes<C: ArtifactCatalog>(
        &self,
        catalog: &C,
    ) -> Result<std::collections::BTreeMap<String, DerivedWeightRecipe>, String> {
        v4_unit_recipes(catalog, &self.args, self.args.num_hidden_layers as usize)
    }

    pub(crate) fn source_recipe(&self, name: &str) -> DerivedWeightRecipe {
        let key = self
            .args
            .mlx_layout
            .as_ref()
            .expect("retained MLX layout")
            .physical(name);
        DerivedWeightRecipe::source(key, TensorSelection::Full)
    }
}
