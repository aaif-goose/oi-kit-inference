//! Separate GGUF MTP blocks with either shared or companion-owned vocabulary weights.
use super::{prediction_source::PredictionSourcePlan, safetensors_target::HeaderCatalog, *};
use crate::artifact_preparation::PhysicalArtifactPreparation;
use crate::qwen4_exp::{
    checkpoint::gguf_text::{indexer_sources, prediction_block_entries, use_merged_rows},
    config::{LayerKind, PredictionGeometry},
    target::declarations::{MixerParameters, UnitParameters},
};
use oi_kit_inference_checkpoint::{
    gguf_store::GgufCatalog,
    recipe::{DerivedWeightRecipe as Recipe, RecipeDtype},
    schema::{
        CatalogPolicy, GgufCheckpointPlan, GgufTensorConstraint, GgufTypeConstraint,
        TensorOperation,
    },
    store::TensorSelection,
    validation::resolve_gguf_plan,
};
use oi_kit_inference_core::LayerSchedule;
use oi_kit_inference_gguf::{
    Checkpoint, GgmlType, MetadataArray, MetadataValue, QuantizedTensorRepresentation,
};
use oi_kit_inference_runtime::ReplicatedTextPhysicalSource;

fn fail(error: impl ToString) -> PreparationError {
    PreparationError::Contract(error.to_string())
}

pub(crate) fn prepare_gguf_prediction(
    checkpoint: Checkpoint,
    target: &checkpoint::gguf_text::GgufTextPlan,
) -> Result<(PredictionSourcePlan, PhysicalArtifactPreparation), PreparationError> {
    let source = checkpoint.metadata();
    let target_metadata = target.checkpoint().metadata();
    let metadata = |key: &str| source.get(&format!("qwen4exp.{key}"));
    let integer = |key: &str| metadata(key).and_then(MetadataValue::as_i64);
    if source
        .get("general.architecture")
        .and_then(MetadataValue::as_str)
        != Some("qwen4exp")
        || integer("nextn_predict_layers") != Some(1)
    {
        return Err(fail("expected a single-block Qwen4Exp GGUF MTP companion"));
    }
    let shares_vocabulary = metadata("nextn_shared_target_tensors")
        .map(|value| {
            value
                .as_bool()
                .ok_or_else(|| fail("invalid MTP vocabulary sharing flag"))
        })
        .transpose()?
        .unwrap_or(false);
    let mut config = target.config().clone();
    let depth = config.layers.len();
    if integer("block_count") != Some(depth as i64 + 1) {
        return Err(fail("GGUF MTP block ordinal differs from the target"));
    }
    for key in [
        "embedding_length",
        "context_length",
        "attention.head_count",
        "attention.head_count_kv",
        "attention.key_length",
        "attention.layer_norm_rms_epsilon",
        "attention.indexer.head_count",
        "attention.indexer.key_length",
        "attention.indexer.top_k",
        "rope.dimension_count",
        "rope.dimension_sections",
        "rope.freq_base",
        "hyper_connection.count",
        "hyper_connection.low_rank",
        "expert_count",
        "expert_used_count",
        "expert_feed_forward_length",
        "expert_shared_feed_forward_length",
    ] {
        let field = format!("qwen4exp.{key}");
        if source.get(&field).is_none() || source.get(&field) != target_metadata.get(&field) {
            return Err(fail(format!(
                "GGUF MTP metadata differs from target in {field}"
            )));
        }
    }
    let ratios = |value: Option<&MetadataValue>| {
        value
            .and_then(MetadataValue::as_array)
            .and_then(MetadataArray::to_i64_vec)
    };
    let draft_ratios = ratios(metadata("attention.compress_ratios"));
    let target_ratios = ratios(target_metadata.get("qwen4exp.attention.compress_ratios"));
    if !matches!((draft_ratios.as_deref(), target_ratios.as_deref()),
        (Some(draft), Some(target))
            if draft.split_last().is_some_and(|(&ratio, trunk)|
                trunk == target && (ratio == 0 || ratio == i64::from(config.attention.ratio))))
    {
        return Err(fail(
            "GGUF MTP attention schedule does not extend the target",
        ));
    }
    if let Some(recurrent) = metadata("attention.recurrent_layers") {
        let expected = config
            .layers
            .iter()
            .map(|&kind| kind == LayerKind::Recurrent)
            .chain(std::iter::once(false));
        if !matches!(recurrent, MetadataValue::Array(MetadataArray::Bool(layers))
            if layers.iter().copied().eq(expected))
        {
            return Err(fail(
                "GGUF MTP recurrent schedule does not extend the target",
            ));
        }
    }
    let rope_theta = metadata("rope.freq_base")
        .and_then(MetadataValue::as_f32)
        .filter(|value| value.is_finite() && *value > 0.)
        .ok_or_else(|| fail("invalid GGUF MTP rotary base"))?;
    config.prediction = Some(PredictionGeometry {
        layers: LayerSchedule::new(1, vec![LayerKind::Indexed]).map_err(fail)?,
        rope_theta,
    });
    use oi_kit_inference_nn::{DeclareLogicalParameters, EmbeddingSpec, LinearSpec, ParameterSpec};
    let mut parameters = checkpoint::schema::prediction_parameters(&config).map_err(fail)?;
    if !shares_vocabulary {
        let parameter = |name| ParameterSpec::trainable(name).map_err(fail);
        parameters.shared.vocabulary = Some((
            EmbeddingSpec {
                f32_lookup: false,
                vocabulary: config.vocabulary,
                dimensions: config.hidden_size,
                weight: parameter("mtp.embed_tokens.weight")?,
                format: LinearFormatSpec::unscaled(LinearFormat::Dense)?,
            },
            LinearSpec {
                input: config.hidden_size,
                output: config.vocabulary,
                weight: parameter("mtp.lm_head.weight")?,
                bias: None,
                format: LinearFormatSpec::unscaled(LinearFormat::Dense)?,
            },
        ));
    }
    let parameters = Arc::new(parameters);
    let mut entries = prediction_block_entries(&config, &parameters.units).map_err(fail)?;
    let prefix = format!("blk.{depth}");
    let next = format!("{prefix}.nextn");
    let physical = |name| format!("{next}.{name}");
    let mut tensor_shapes = BTreeMap::<String, Vec<usize>>::new();
    let mut shared_recipes = BTreeMap::new();
    let mut unit = BTreeMap::new();
    let read = |key: &str| Recipe::source(key, TensorSelection::Full);
    for block in &mut entries {
        let suffix = block
            .physical
            .strip_prefix("blk.0.")
            .ok_or_else(|| fail("invalid MTP block name"))?;
        block.physical = format!("{prefix}.{suffix}");
    }
    use_merged_rows(&mut entries, &checkpoint).map_err(fail)?;
    for block in entries {
        let selection = if let Some((start, end)) = block.rows {
            let shape = tensor_shapes
                .entry(block.physical.clone())
                .or_insert_with(|| vec![0, block.shape[1]]);
            if shape[1] != block.shape[1] {
                return Err(fail("merged MTP projections differ in input width"));
            }
            shape[0] = shape[0].max(end);
            TensorSelection::Range {
                axis: 0,
                start,
                end,
            }
        } else {
            tensor_shapes.insert(block.physical.clone(), block.shape);
            TensorSelection::Full
        };
        if !block.expert {
            let input = Recipe::source(block.physical, selection);
            let recipe = if block.transform.offset {
                Recipe::SubtractOne {
                    input: Box::new(input),
                }
            } else {
                input
            };
            unit.insert(block.canonical, recipe);
        }
    }
    let mut require = |name: &str, shape| {
        tensor_shapes.insert(name.to_owned(), shape);
    };
    let vocabulary_width = config.hidden_size as usize;
    let combined = physical("eh_proj.weight");
    require(&combined, vec![vocabulary_width, 2 * vocabulary_width]);
    let fusion = &parameters.shared.fusion;
    for (projection, start) in [
        (&fusion.embedding_projection, 0),
        (&fusion.hidden_projection, vocabulary_width),
    ] {
        shared_recipes.insert(
            projection.weight.id.to_string(),
            Recipe::source(
                &combined,
                TensorSelection::Range {
                    axis: 1,
                    start,
                    end: start + vocabulary_width,
                },
            ),
        );
    }
    for (name, spec) in [
        ("enorm.weight", &fusion.embedding_norm),
        ("hnorm.weight", &fusion.hidden_norm),
        (
            "hc_head_norm.weight",
            &parameters.shared.readout.normalization,
        ),
    ] {
        let key = physical(name);
        let slots = spec.logical_parameters()?;
        let slot = &slots[0];
        require(&key, slot.shape.clone());
        shared_recipes.insert(
            slot.parameter.id.to_string(),
            Recipe::SubtractOne {
                input: Box::new(read(&key)),
            },
        );
    }
    for (name, spec) in [
        ("hc_head_down.weight", &parameters.shared.readout.down),
        ("hc_head_up.weight", &parameters.shared.readout.up),
    ] {
        let key = physical(name);
        let slots = spec.logical_parameters()?;
        let slot = &slots[0];
        require(&key, slot.shape.clone());
        shared_recipes.insert(slot.parameter.id.to_string(), read(&key));
    }
    if let Some((embedding, head)) = &parameters.shared.vocabulary {
        for (physical, slot) in [
            ("token_embd.weight", &embedding.weight),
            ("output.weight", &head.weight),
        ] {
            require(physical, vec![config.vocabulary as usize, vocabulary_width]);
            shared_recipes.insert(slot.id.to_string(), read(physical));
        }
    }
    let constraints = tensor_shapes
        .into_iter()
        .map(|(name, shape)| {
            let operation = if shape.len() == 1 {
                TensorOperation::Dense
            } else {
                TensorOperation::Matrix
            };
            GgufTensorConstraint::required(
                name,
                shape,
                GgufTypeConstraint::OperationClass(operation),
            )
        })
        .collect();
    let plan = GgufCheckpointPlan::new(
        "Flash Next GGUF MTP",
        constraints,
        vec![],
        CatalogPolicy::strict(),
    )
    .map_err(fail)?;
    let resolution =
        resolve_gguf_plan(&checkpoint, &plan).map_err(|detail| fail(format!("{detail:?}")))?;
    let packed = checkpoint
        .tensors()
        .filter_map(|tensor| {
            let d = tensor.descriptor();
            (!matches!(d.ggml_type, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16))
                .then(|| d.name.clone())
        })
        .collect::<Vec<_>>();
    let checkpoint = checkpoint
        .into_tensor_representation(packed, QuantizedTensorRepresentation::DecodedF32)
        .map_err(fail)?;
    let mapping = checkpoint.translated_outputs(str::to_owned).map_err(fail)?;
    let catalog = GgufCatalog::from_resolved_checkpoint(&checkpoint, &resolution, &mapping)?;
    let cast = |recipe: Recipe| Recipe::Cast {
        dtype: RecipeDtype::F32,
        input: Box::new(recipe),
    };
    let [UnitParameters::Decoder {
        mixer: MixerParameters::Indexed {
            parameters: indexed,
            ..
        },
        feed_forward,
        ..
    }] = parameters.units.as_slice()
    else {
        return Err(fail("expected one indexed GGUF MTP block"));
    };
    let [q, k] = indexer_sources(indexed).map_err(fail)?;
    let query = unit
        .remove(&q.canonical)
        .ok_or_else(|| fail("missing MTP index query projection"))?;
    let key = unit
        .remove(&k.canonical)
        .ok_or_else(|| fail("missing MTP index key projection"))?;
    unit.insert(
        q.logical.to_string(),
        Recipe::Concatenate {
            axis: 0,
            inputs: vec![cast(query), cast(key)],
        },
    );
    let bank = &feed_forward.feed_forward.parameters.routed.experts;
    let bank_spec = bank.packed_parameters()?;
    let root = checkpoint::experts::source_root(&bank_spec)
        .map_err(fail)?
        .to_owned();
    let bank = ParameterBankRecipes::new(
        &catalog,
        BTreeMap::from([
            (
                "gate_up_proj".into(),
                Recipe::Concatenate {
                    axis: 1,
                    inputs: ["gate", "up"]
                        .map(|slot| cast(read(&format!("{prefix}.ffn_{slot}_exps.weight"))))
                        .into(),
                },
            ),
            (
                "down_proj".into(),
                cast(read(&format!("{prefix}.ffn_down_exps.weight"))),
            ),
        ]),
        bank_spec.group_count(),
    )?;
    let mut formats = shared_recipes
        .keys()
        .chain(unit.keys())
        .map(|name| (name.clone(), LinearFormat::Dense))
        .collect::<BTreeMap<_, _>>();
    for parameter in feed_forward
        .feed_forward
        .parameters
        .routed
        .experts
        .logical_parameters()?
    {
        formats.insert(parameter.parameter.id.to_string(), LinearFormat::Dense);
    }
    let physical = catalog
        .keys()
        .into_iter()
        .map(|key| {
            let origin = catalog.source_provenance(&key)?;
            let metadata = catalog.metadata(&key)?;
            let path = origin
                .backing_shard
                .ok_or_else(|| fail("unbacked GGUF MTP source"))?;
            let source = ReplicatedTextPhysicalSource::new(
                origin.catalog_key,
                origin.physical_tensor,
                path,
                origin.output,
                origin.source_encoding,
                metadata.encoded_byte_len,
            )
            .map_err(fail)?;
            Ok::<_, PreparationError>((key, source))
        })
        .collect::<Result<_, _>>()?;
    Ok((
        PredictionSourcePlan {
            config,
            parameters,
            formats: ParameterFormats(formats, BTreeMap::new()),
            banks: BTreeMap::from([(root, Arc::new(bank))]),
            shared_recipes,
            unit_recipes: vec![unit],
            catalog: HeaderCatalog(BTreeMap::new()),
            gguf: Some(catalog),
            resolution: resolution.clone(),
            physical,
        },
        PhysicalArtifactPreparation::Gguf {
            checkpoint,
            mapping,
            resolution,
        },
    ))
}
