//! Source recipes for split DeepSeek-V4 GGUF prediction weights.

use std::{collections::BTreeMap, sync::Arc};

use oi_kit_inference_checkpoint::{
    recipe::{DerivedWeightRecipe, RecipeDtype},
    store::{SharedCheckpointSource, TensorSelection},
};
use oi_kit_inference_gguf::{Checkpoint, QuantizedTensorRepresentation};

use super::{
    checkpoint::{resolve_v4_gguf_draft, V4GgufDraftPrecision},
    translate_v4_gguf_weight_name, V4Args,
};

/// An admitted companion whose physical buffers and exact weight recipes are
/// independent of the target checkpoint's storage.
pub struct PreparedGgufDraft {
    source: SharedCheckpointSource,
    recipes: GgufDraftRecipes,
}

impl PreparedGgufDraft {
    /// Opens a bounded source view after strict layout and compatibility admission.
    /// Decoding and geometry transforms happen through normal checkpoint recipes.
    fn new(
        checkpoint: &Checkpoint,
        args: &V4Args,
        precision: V4GgufDraftPrecision,
        max_cached_readers: usize,
    ) -> Result<Self, String> {
        let (checkpoint, mapping, resolution) = source_projection(checkpoint, args, precision)?;
        let recipes = GgufDraftRecipes::new(&checkpoint);
        let source = oi_kit_inference_checkpoint::gguf_store::GgufWeightStore::builder()
            .max_cached_readers(max_cached_readers)
            .and_then(|builder| builder.add_resolved_checkpoint(checkpoint, &resolution, &mapping))
            .and_then(|builder| builder.build())
            .map_err(|error| error.to_string())?;
        Ok(Self {
            source: Arc::new(source),
            recipes,
        })
    }

    /// The exact companion source for the returned recipes.
    pub fn source(&self) -> &SharedCheckpointSource {
        &self.source
    }

    /// Resolves a canonical draft block weight.
    pub fn unit_recipe(
        &self,
        args: &V4Args,
        depth: usize,
        name: &str,
    ) -> Result<DerivedWeightRecipe, String> {
        self.recipes
            .unit_recipe(args, depth, name, self.source.as_ref())
    }

    /// Resolves a canonical draft-owned pinned weight.
    pub fn static_recipe(&self, args: &V4Args, name: &str) -> Result<DerivedWeightRecipe, String> {
        self.recipes.static_recipe(args, name, self.source.as_ref())
    }
}

pub(crate) struct GgufDraftRecipes {
    physical_names: BTreeMap<String, String>,
}

impl GgufDraftRecipes {
    pub(crate) fn new(checkpoint: &Checkpoint) -> Self {
        Self {
            physical_names: checkpoint
                .tensors()
                .map(|tensor| {
                    let physical = &tensor.descriptor().name;
                    (translate_v4_gguf_weight_name(physical), physical.clone())
                })
                .collect(),
        }
    }

    /// Resolves one canonical parameter in a draft block to its physical inputs.
    pub(crate) fn unit_recipe(
        &self,
        args: &V4Args,
        depth: usize,
        name: &str,
        catalog: &(impl oi_kit_inference_checkpoint::recipe::RecipeCatalog + ?Sized),
    ) -> Result<DerivedWeightRecipe, String> {
        let target_layers =
            usize::try_from(args.num_hidden_layers).map_err(|error| error.to_string())?;
        let physical_layer = if args.dspark.is_some() {
            depth
        } else {
            target_layers
                .checked_add(depth)
                .ok_or("MTP block index overflows")?
        };
        let namespace = format!("mtp.{depth}.");
        let local = name
            .strip_prefix(&namespace)
            .ok_or_else(|| format!("parameter {name:?} is outside its declared V4 draft block"))?;
        let block = format!("blk.{physical_layer}");
        let read =
            |key: String| DerivedWeightRecipe::source(source_key(&key), TensorSelection::Full);
        let block_read = |slot: &str| read(format!("{block}.{slot}"));
        let recipe = match local {
            "draft_embed.weight" => read("token_embd.weight".to_owned()),
            "draft_head.weight" => read("output.weight".to_owned()),
            "e_proj.weight" | "h_proj.weight" => {
                let width = usize::try_from(args.hidden_size).map_err(|error| error.to_string())?;
                let start = if local == "e_proj.weight" { 0 } else { width };
                DerivedWeightRecipe::Select {
                    input: Box::new(block_read("nextn.eh_proj.weight")),
                    selection: TensorSelection::Range {
                        axis: 1,
                        start,
                        end: start
                            .checked_add(width)
                            .ok_or("MTP projection width overflows")?,
                    },
                }
            }
            "enorm.weight" => block_read("nextn.enorm.weight"),
            "hnorm.weight" => block_read("nextn.hnorm.weight"),
            "norm.weight" => block_read("nextn.shared_head_norm.weight"),
            "hc_head_fn" => read("output_hc_fn.weight".to_owned()),
            "hc_head_base" => read("output_hc_base.weight".to_owned()),
            "hc_head_scale" => read("output_hc_scale.weight".to_owned()),
            "ffn.switch_mlp.gate_up_proj" | "ffn.switch_mlp.gate_up_proj.weight" => {
                return Ok(DerivedWeightRecipe::Concatenate {
                    axis: 1,
                    inputs: vec![
                        block_read("ffn_gate_exps.weight"),
                        block_read("ffn_up_exps.weight"),
                    ],
                });
            }
            "ffn.switch_mlp.gate_up_proj_scales" => {
                return Ok(DerivedWeightRecipe::Concatenate {
                    axis: 1,
                    inputs: vec![
                        block_read("ffn_gate_exps.scales"),
                        block_read("ffn_up_exps.scales"),
                    ],
                });
            }
            "ffn.switch_mlp.down_proj" | "ffn.switch_mlp.down_proj.weight" => {
                return Ok(block_read("ffn_down_exps.weight"));
            }
            "ffn.switch_mlp.down_proj_scales" => {
                return Ok(block_read("ffn_down_exps.scales"));
            }
            local => {
                let logical = format!("layers.{physical_layer}.{local}");
                let physical = self
                    .physical_names
                    .get(&logical)
                    .ok_or_else(|| format!("no physical GGUF slot for {logical}"))?;
                read(physical.clone())
            }
        };
        Self::float_recipe(recipe, catalog)
    }

    /// Resolves a draft-owned pinned parameter. DSpark vocabulary I/O remains
    /// part of the target source; the MTP companion supplies its own weights.
    pub(crate) fn static_recipe(
        &self,
        args: &V4Args,
        name: &str,
        catalog: &(impl oi_kit_inference_checkpoint::recipe::RecipeCatalog + ?Sized),
    ) -> Result<DerivedWeightRecipe, String> {
        let physical = match name {
            "embed.weight" if args.dspark.is_none() => "token_embd.weight",
            "head.weight" if args.dspark.is_none() => "output.weight",
            "norm.weight" if args.dspark.is_none() => "output_norm.weight",
            "hc_head_fn" if args.dspark.is_none() => "output_hc_fn.weight",
            "hc_head_base" if args.dspark.is_none() => "output_hc_base.weight",
            "hc_head_scale" if args.dspark.is_none() => "output_hc_scale.weight",
            "mtp.0.main_proj.weight" => "fc.weight",
            "mtp.0.main_norm.weight" => "enc.output_norm.weight",
            other if other.starts_with("mtp.") => match other.splitn(3, '.').last() {
                Some("norm.weight") => "output_norm.weight",
                Some("hc_head_fn") => "output_hc_fn.weight",
                Some("hc_head_base") => "output_hc_base.weight",
                Some("hc_head_scale") => "output_hc_scale.weight",
                Some("markov_head.markov_w1.weight") => "markov_w1.weight",
                Some("markov_head.markov_w2.weight") => "markov_w2.weight",
                Some("confidence_head.proj.weight") => "conf_proj.weight",
                _ => return Err(format!("unknown V4 draft static {other:?}")),
            },
            other => return Err(format!("unexpected V4 draft static {other:?}")),
        };
        let mut recipe = DerivedWeightRecipe::source(source_key(physical), TensorSelection::Full);
        if physical == "conf_proj.weight" {
            let metadata = recipe.infer(catalog).map_err(|error| error.to_string())?;
            if let [width] = metadata.shape() {
                recipe = DerivedWeightRecipe::Reshape {
                    input: Box::new(recipe),
                    shape: vec![1, *width],
                };
            }
        }
        Self::float_recipe(recipe, catalog)
    }

    fn float_recipe(
        recipe: DerivedWeightRecipe,
        catalog: &(impl oi_kit_inference_checkpoint::recipe::RecipeCatalog + ?Sized),
    ) -> Result<DerivedWeightRecipe, String> {
        let metadata = recipe.infer(catalog).map_err(|error| error.to_string())?;
        if metadata.dtype == RecipeDtype::F32 {
            return Ok(recipe);
        }
        Ok(DerivedWeightRecipe::Cast {
            input: Box::new(recipe),
            dtype: RecipeDtype::F32,
        })
    }
}

fn source_key(physical: &str) -> String {
    format!("deepseek-v4-draft/{physical}")
}

fn source_projection(
    checkpoint: &Checkpoint,
    args: &V4Args,
    precision: V4GgufDraftPrecision,
) -> Result<
    (
        Checkpoint,
        Vec<oi_kit_inference_gguf::TranslatedTensorLayout>,
        oi_kit_inference_checkpoint::validation::ResolvedCheckpointPlan,
    ),
    String,
> {
    let resolution = resolve_v4_gguf_draft(checkpoint, args, precision)?;
    let packed = checkpoint.tensors().filter_map(|tensor| {
        let descriptor = tensor.descriptor();
        let (block, _) = descriptor.ggml_type.block_and_bytes().ok()?;
        (block > 1 && descriptor.ggml_type != oi_kit_inference_gguf::GgmlType::MxFp4)
            .then(|| descriptor.name.clone())
    });
    let checkpoint = checkpoint
        .clone()
        .into_tensor_representation(packed, QuantizedTensorRepresentation::DecodedF32)
        .map_err(|error| error.to_string())?;
    let mapping = checkpoint
        .translated_outputs(source_key)
        .map_err(|error| error.to_string())?;
    Ok((checkpoint, mapping, resolution))
}

/// Portable role for an independently stored DeepSeek-V4 predictor.
pub fn artifact_role() -> oi_kit_inference_core::ArtifactCompanionRole {
    oi_kit_inference_core::ArtifactCompanionRole::Named("deepseek-v4-draft".into())
}

/// Candidate names scoped to the publisher's matching target profile.
/// Selecting an exact path disambiguates directories containing both encodings.
pub(crate) fn discovery(
    target: &Checkpoint,
) -> Result<
    Option<oi_kit_inference_core::GgufCompanionRequirement>,
    oi_kit_inference_core::artifact::ArtifactError,
> {
    use oi_kit_inference_core::{GgufCompanionEncoding, GgufCompanionRequirement};
    use oi_kit_inference_gguf::MetadataValue;
    let prefix = match target
        .metadata()
        .get("general.name")
        .and_then(MetadataValue::as_str)
    {
        Some("DeepSeek-V4-Flash") => "mtp-DeepSeek-V4-Flash-",
        Some("DeepSeek-V4-Flash-0731") => "dspark-DeepSeek-V4-Flash-0731-",
        _ => return Ok(None),
    };
    GgufCompanionRequirement::new(
        artifact_role(),
        false,
        prefix,
        0,
        GgufCompanionEncoding::DensePreferred,
    )
    .map(Some)
}

/// Retained structural admission of one split GGUF prediction artifact.
#[derive(Debug, Clone)]
pub struct AdmittedGgufDraft {
    checkpoint: Checkpoint,
    args: V4Args,
    precision: V4GgufDraftPrecision,
}

impl AdmittedGgufDraft {
    pub(crate) fn admit(
        target: &Checkpoint,
        args: &V4Args,
        checkpoint: &Checkpoint,
    ) -> Result<Self, String> {
        use oi_kit_inference_gguf::{GgmlType, MetadataValue};
        let metadata = checkpoint.metadata();
        let name = |checkpoint: &Checkpoint| {
            checkpoint
                .metadata()
                .get("general.name")
                .and_then(MetadataValue::as_str)
                .map(str::to_owned)
        };
        let target_name = name(target).ok_or("DeepSeek GGUF target has no publisher model name")?;
        if name(checkpoint).as_deref() != Some(&target_name) {
            return Err("DeepSeek GGUF companion model name differs from the target".into());
        }
        let namespace = match target_name.as_str() {
            "DeepSeek-V4-Flash" => "deepseek4",
            "DeepSeek-V4-Flash-0731" => "dflash",
            _ => {
                return Err(format!(
                    "unknown split V4 prediction profile {target_name:?}"
                ))
            }
        };
        let integer = |key| -> Result<i32, String> {
            metadata
                .get(key)
                .and_then(MetadataValue::as_i64)
                .and_then(|value| i32::try_from(value).ok())
                .ok_or_else(|| format!("missing or invalid V4 draft metadata {key:?}"))
        };
        let dspark = if namespace == "dflash" {
            let layers = metadata
                .get("dflash.target_layers")
                .and_then(MetadataValue::to_i64_vec)
                .ok_or("missing DSpark target layers")?;
            let layers = layers
                .into_iter()
                .map(|one_based| {
                    usize::try_from(one_based)
                        .ok()
                        .and_then(|n| n.checked_sub(1))
                        .ok_or("DSpark hidden-boundary indices must be positive")
                })
                .collect::<Result<Vec<_>, _>>()?;
            let capture = super::config::V4TargetCapturePolicy::new(
                layers,
                usize::try_from(args.num_hidden_layers).map_err(|error| error.to_string())?,
            )
            .map_err(|error| error.to_string())?;
            let rank = checkpoint
                .tensors()
                .find(|tensor| tensor.descriptor().name == "markov_w1.weight")
                .and_then(|tensor| tensor.descriptor().dimensions.first())
                .and_then(|&rank| i32::try_from(rank).ok())
                .ok_or("DSpark companion has no Markov embedding rank")?;
            let noise_token_id = if metadata.contains_key("dflash.noise_token_id") {
                integer("dflash.noise_token_id")?
            } else if metadata.contains_key("tokenizer.ggml.mask_token_id") {
                integer("tokenizer.ggml.mask_token_id")?
            } else if args.vocab_size == 129_280 {
                // The published Flash-0731 GGUF omits this field.
                128_799
            } else {
                return Err("DSpark companion does not specify its noise token".into());
            };
            Some((
                super::DsparkConfig {
                    block_size: integer("dflash.block_size")?,
                    markov_rank: rank,
                    noise_token_id,
                },
                capture,
            ))
        } else {
            None
        };
        let (depth_key, published_depth) = if dspark.is_some() {
            ("dflash.block_count", 3)
        } else {
            ("deepseek4.nextn_predict_layers", 1)
        };
        let depth = integer(depth_key)?;
        if depth != published_depth {
            return Err(format!("unsupported V4 draft depth {depth} in {depth_key}"));
        }
        let args = args
            .with_split_prediction(depth, dspark, true)
            .map_err(|error| error.to_string())?;
        let dtype = |name| {
            checkpoint
                .tensors()
                .find(|tensor| tensor.descriptor().name == name)
                .map(|tensor| tensor.descriptor().ggml_type)
        };
        let precision = match dtype("output_hc_fn.weight") {
            Some(GgmlType::F32)
                if args.dspark.is_some() && dtype("fc.weight") == Some(GgmlType::Bf16) =>
            {
                V4GgufDraftPrecision::Bf16Matrices
            }
            Some(GgmlType::F32) => V4GgufDraftPrecision::Bf16,
            Some(GgmlType::Q8_0) => V4GgufDraftPrecision::MxFp4,
            _ => return Err("unsupported GGUF draft hyper projection encoding".into()),
        };
        resolve_v4_gguf_draft(checkpoint, &args, precision)?;
        Ok(Self {
            checkpoint: checkpoint.clone(),
            args,
            precision,
        })
    }

    /// The admitted checkpoint header and source identity.
    pub fn checkpoint(&self) -> &Checkpoint {
        &self.checkpoint
    }

    /// Normalized prediction geometry owned by this companion.
    pub fn args(&self) -> &V4Args {
        &self.args
    }

    /// Publisher precision profile proven by its physical tensor encodings.
    pub fn precision(&self) -> V4GgufDraftPrecision {
        self.precision
    }

    pub(crate) fn source_declaration(
        &self,
    ) -> Result<crate::artifact_preparation::PhysicalArtifactPreparation, String> {
        let (checkpoint, mapping, resolution) =
            source_projection(&self.checkpoint, &self.args, self.precision)?;
        Ok(
            crate::artifact_preparation::PhysicalArtifactPreparation::Gguf {
                checkpoint,
                mapping,
                resolution,
            },
        )
    }

    /// Opens a lazy source view and supplies the canonical companion recipes.
    pub fn prepare(&self, max_cached_readers: usize) -> Result<PreparedGgufDraft, String> {
        PreparedGgufDraft::new(
            &self.checkpoint,
            &self.args,
            self.precision,
            max_cached_readers,
        )
    }
}
