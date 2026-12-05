//! Prediction head of a qwen4exp GGUF file, embedded after the target's
//! blocks or alone in a head-only file. The head block uses the target's
//! block tensors; `blk.N.nextn.{enorm,hnorm,eh_proj}` hold the fusion and
//! `blk.N.nextn.hc_head_*` the head's own readout mixer. `eh_proj` stores
//! the embedding and hidden projections side by side along its input.
//! Preparation is header-only; the vocabulary matrices stay with the target.
use super::gguf_text::{
    bank_recipes, block_entries, concat_indexer, entry_constraints, entry_outputs, link_formats,
    mixed_pairs, residual_entries, role_recipes, squeeze_shared_gates, use_merged_rows, Entry,
};
use super::recipes::ParameterScope;
use crate::qwen4_exp::{
    config::Config,
    mtp::declarations::PredictionParameters,
    prepared::PreparationError,
    target::declarations::{MixerParameters, UnitParameters},
};
use oi_kit_inference_checkpoint::{
    gguf_store::GgufCatalog,
    recipe::DerivedWeightRecipe as Recipe,
    schema::{CatalogPolicy, GgufCheckpointPlan},
    validation::{resolve_gguf_plan, ResolvedCheckpointPlan},
    LinearFormat,
};
use oi_kit_inference_gguf::{Checkpoint, QuantizedTensorRepresentation};
use oi_kit_inference_nn::DeclareLogicalParameters;
use std::collections::BTreeMap;

/// Header-derived prediction role of one GGUF file.
pub(in crate::qwen4_exp) struct GgufPredictionRole {
    pub(in crate::qwen4_exp) config: Config,
    pub(in crate::qwen4_exp) parameters: PredictionParameters,
    pub(in crate::qwen4_exp) checkpoint: Checkpoint,
    pub(in crate::qwen4_exp) mapping: Vec<oi_kit_inference_gguf::TranslatedTensorLayout>,
    pub(in crate::qwen4_exp) resolution: ResolvedCheckpointPlan,
    pub(in crate::qwen4_exp) catalog: GgufCatalog,
    pub(in crate::qwen4_exp) formats: BTreeMap<String, LinearFormat>,
    pub(in crate::qwen4_exp) shared_recipes: BTreeMap<String, Recipe>,
    pub(in crate::qwen4_exp) unit_recipes: Vec<BTreeMap<String, Recipe>>,
    /// Complete expert-bank recipes per bank root, keyed relative to it.
    pub(in crate::qwen4_exp) banks: BTreeMap<String, BTreeMap<String, Recipe>>,
}

impl GgufPredictionRole {
    /// Admits the head of `checkpoint` for the independently admitted target.
    pub(in crate::qwen4_exp) fn prepare(
        checkpoint: &Checkpoint,
        target: &Config,
    ) -> Result<Self, PreparationError> {
        let fail = |e: String| PreparationError::Contract(e);
        let config =
            Config::from_gguf_prediction(checkpoint, target).map_err(|e| fail(e.to_string()))?;
        let parameters = super::schema::prediction_parameters(&config).map_err(fail)?;
        let first = target.layers.len();
        let mut entries = Vec::new();
        let fusion = &parameters.shared.fusion;
        let nextn = format!("blk.{first}.nextn");
        let hidden = fusion.geometry.hidden_size() as usize;
        for (norm, physical) in [
            (&fusion.embedding_norm, "enorm"),
            (&fusion.hidden_norm, "hnorm"),
        ] {
            for parameter in norm.logical_parameters()? {
                entries.push(
                    Entry::new(
                        format!("{nextn}.{physical}.weight"),
                        parameter.parameter.id.to_string(),
                        parameter.shape,
                        ParameterScope::Static,
                    )
                    .offset(),
                );
            }
        }
        // The converter writes [fc_embedding | fc_hidden] along the input.
        for (projection, start) in [
            (&fusion.embedding_projection, 0),
            (&fusion.hidden_projection, hidden),
        ] {
            for parameter in projection.logical_parameters()? {
                entries.push(
                    Entry::new(
                        format!("{nextn}.eh_proj.weight"),
                        parameter.parameter.id.to_string(),
                        parameter.shape,
                        ParameterScope::Static,
                    )
                    .with_columns(start, start + hidden),
                );
            }
        }
        residual_entries(
            &mut entries,
            &format!("{nextn}.hc_head"),
            &parameters.shared.readout,
            ParameterScope::Static,
        )
        .map_err(fail)?;
        let mut blocks = Vec::new();
        for unit in &parameters.units {
            let UnitParameters::Decoder {
                layer,
                mixer,
                feed_forward,
            } = unit
            else {
                return Err(fail("prediction cannot own lexical parameters".into()));
            };
            let prefix = format!("blk.{}", first + layer);
            block_entries(
                &mut entries,
                &prefix,
                mixer,
                feed_forward,
                ParameterScope::Prediction(*layer),
            )
            .map_err(fail)?;
            blocks.push(prefix);
        }
        use_merged_rows(&mut entries, checkpoint).map_err(fail)?;
        squeeze_shared_gates(&mut entries, checkpoint);
        // Input columns are read as whole encoded blocks of each row.
        for entry in entries.iter().filter(|e| e.columns.is_some()) {
            let descriptor = checkpoint
                .tensors()
                .find(|t| t.descriptor().name == entry.physical)
                .map(|t| t.descriptor().clone())
                .ok_or_else(|| fail(format!("missing GGUF tensor {}", entry.physical)))?;
            let (block, _) = descriptor
                .ggml_type
                .block_and_bytes()
                .map_err(|e| fail(e.to_string()))?;
            if !(hidden as u64).is_multiple_of(block) {
                return Err(fail(format!(
                    "{} input halves are not whole {block}-value GGUF blocks",
                    entry.physical
                )));
            }
        }
        let decoded = mixed_pairs(checkpoint, blocks)?;
        let checkpoint = checkpoint
            .clone()
            .into_tensor_representation(decoded, QuantizedTensorRepresentation::DecodedF32)
            .map_err(|e| fail(e.to_string()))?;
        let plan = GgufCheckpointPlan::new(
            "qwen4_exp prediction weights",
            entry_constraints(&entries)?,
            vec![],
            CatalogPolicy::non_strict(),
        )
        .map_err(|e| fail(e.to_string()))?;
        let (mapped, mut formats) = entry_outputs(&entries, &checkpoint)?;
        link_formats(&mut formats, &parameters.units)?;
        let mapping = checkpoint
            .translated_outputs(|name| mapped.get(name).cloned().unwrap_or_else(|| name.into()))
            .map_err(|e| fail(e.to_string()))?;
        let resolution = resolve_gguf_plan(&checkpoint, &plan)
            .map_err(|e| fail(format!("GGUF prediction contract did not resolve: {e:?}")))?;
        let catalog = GgufCatalog::from_resolved_checkpoint(&checkpoint, &resolution, &mapping)?;
        let no_recurrent = |_| {
            Err(PreparationError::Contract(
                "prediction blocks have no recurrent mixer".into(),
            ))
        };
        let shared_recipes =
            role_recipes(&entries, &catalog, ParameterScope::Static, no_recurrent)?;
        let mut unit_recipes = Vec::new();
        let mut banks = BTreeMap::new();
        for unit in &parameters.units {
            let UnitParameters::Decoder {
                layer,
                mixer,
                feed_forward,
            } = unit
            else {
                continue;
            };
            let mut recipes = role_recipes(
                &entries,
                &catalog,
                ParameterScope::Prediction(*layer),
                no_recurrent,
            )?;
            if let MixerParameters::Indexed { parameters, .. } = mixer {
                concat_indexer(&mut recipes, parameters, &catalog)?;
            }
            unit_recipes.push(recipes);
            let experts = &feed_forward.feed_forward.parameters.routed.experts;
            let root = super::experts::source_root(&experts.packed_parameters()?)
                .map_err(fail)?
                .to_owned();
            let prefix = format!("{root}.");
            let recipes = bank_recipes(&catalog, experts)?
                .into_iter()
                .map(|(name, recipe)| {
                    let relative = name.strip_prefix(&prefix).ok_or_else(|| {
                        fail(format!("expert recipe {name} has no declared bank owner"))
                    })?;
                    Ok((relative.to_owned(), recipe))
                })
                .collect::<Result<_, PreparationError>>()?;
            banks.insert(root, recipes);
        }
        for recipe in shared_recipes
            .values()
            .chain(unit_recipes.iter().flat_map(|r| r.values()))
        {
            recipe.infer(&catalog).map_err(|e| fail(e.to_string()))?;
        }
        Ok(Self {
            config,
            parameters,
            checkpoint,
            mapping,
            resolution,
            catalog,
            formats,
            shared_recipes,
            unit_recipes,
            banks,
        })
    }
}
