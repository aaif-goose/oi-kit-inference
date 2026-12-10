//! Separately prepared prediction parameters and retained source authority.
use super::mlx_safetensors::MlxSources;
use super::safetensors_target::HeaderCatalog;
use super::*;
use crate::qwen4_exp::mtp::{PredictionLimits, PredictionSpec};
use oi_kit_inference_checkpoint::{
    recipe::RecipeCatalog,
    validation::{ResolvedCheckpointPlan, SafetensorsCatalog},
};
use oi_kit_inference_runtime::ReplicatedTextPhysicalSource;

/// Header metadata of the prediction role in its source container.
#[derive(Clone)]
pub(super) enum PredictionCatalog {
    Safetensors(HeaderCatalog),
    Gguf {
        catalog: oi_kit_inference_checkpoint::gguf_store::GgufCatalog,
        checkpoint: oi_kit_inference_gguf::Checkpoint,
        mapping: Vec<oi_kit_inference_gguf::TranslatedTensorLayout>,
    },
}
impl std::fmt::Debug for PredictionCatalog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Safetensors(catalog) => f.debug_tuple("Safetensors").field(catalog).finish(),
            Self::Gguf { catalog, .. } => f
                .debug_struct("Gguf")
                .field("keys", &catalog.keys())
                .finish_non_exhaustive(),
        }
    }
}
impl RecipeCatalog for PredictionCatalog {
    fn tensor_metadata(
        &self,
        key: &str,
    ) -> Result<oi_kit_inference_checkpoint::store::TensorMetadata, StoreError> {
        match self {
            Self::Safetensors(catalog) => catalog.tensor_metadata(key),
            Self::Gguf { catalog, .. } => catalog.metadata(key),
        }
    }
}

/// Immutable prediction-only headers and physical provenance, from SafeTensors
/// or from the head of a GGUF file. A full checkpoint is accepted, but target,
/// vision and table tensors are not retained.
#[derive(Debug, Clone)]
pub struct PredictionHeaderPlan {
    pub(super) config: Config,
    pub(super) parameters: Arc<crate::qwen4_exp::mtp::declarations::PredictionParameters>,
    pub(super) formats: ParameterFormats,
    pub(super) banks: BTreeMap<String, Arc<ParameterBankRecipes>>,
    pub(super) shared_recipes: BTreeMap<String, DerivedWeightRecipe>,
    pub(super) unit_recipes: Vec<BTreeMap<String, DerivedWeightRecipe>>,
    pub(super) catalog: PredictionCatalog,
    pub(super) resolution: ResolvedCheckpointPlan,
    pub(super) physical: BTreeMap<String, ReplicatedTextPhysicalSource>,
}
impl PredictionHeaderPlan {
    /// Resolves prediction aliases and companions without reading any payload.
    pub fn prepare<C: SafetensorsCatalog + ?Sized>(
        catalog: &C,
        declaration: Arc<crate::qwen4_exp::Declaration>,
        encoding: SafetensorsEncoding,
        physical: BTreeMap<String, ReplicatedTextPhysicalSource>,
    ) -> Result<Self, PreparationError> {
        let parameters = declaration
            .prediction_parameters
            .clone()
            .ok_or(PreparationError::MissingPrediction)?;
        Self::prepare_from_parameters(
            catalog,
            declaration.configuration().clone(),
            encoding,
            parameters,
        )?
        .with_physical(physical)
    }

    pub(super) fn with_physical(
        mut self,
        physical: BTreeMap<String, ReplicatedTextPhysicalSource>,
    ) -> Result<Self, PreparationError> {
        let PredictionCatalog::Safetensors(catalog) = &self.catalog else {
            return Err(PreparationError::Contract(
                "GGUF prediction provenance comes from its own headers".into(),
            ));
        };
        self.physical = self
            .resolution
            .source_keys()
            .iter()
            .map(|key| {
                let entry = physical.get(key).ok_or_else(|| {
                    PreparationError::Contract(format!(
                        "missing prediction physical declaration {key}"
                    ))
                })?;
                let header = &catalog.0[key];
                if entry.catalog_key() != key
                    || entry.source_encoding()
                        != &oi_kit_inference_checkpoint::SourceTensorEncoding::Safetensors(
                            header.stored_dtype.clone(),
                        )
                    || Some(entry.encoded_byte_len()) != HeaderCatalog::tensor_bytes(header)
                {
                    return Err(PreparationError::Contract(format!(
                        "physical declaration differs from header {key}"
                    )));
                }
                Ok((key.clone(), entry.clone()))
            })
            .collect::<Result<_, PreparationError>>()?;
        Ok(self)
    }

    // Already retained in-memory or generated sources need exact tensor metadata,
    // but have no file identity. Public cold plans additionally pin physical files.
    pub(super) fn prepare_metadata<C: SafetensorsCatalog + ?Sized>(
        catalog: &C,
        config: Config,
        encoding: SafetensorsEncoding,
    ) -> Result<Self, PreparationError> {
        let parameters = checkpoint::schema::prediction_parameters(&config)
            .map_err(PreparationError::Contract)?;
        Self::prepare_from_parameters(catalog, config, encoding, Arc::new(parameters))
    }

    pub(super) fn prepare_from_parameters<C: SafetensorsCatalog + ?Sized>(
        catalog: &C,
        config: Config,
        encoding: SafetensorsEncoding,
        parameters: Arc<crate::qwen4_exp::mtp::declarations::PredictionParameters>,
    ) -> Result<Self, PreparationError> {
        if config.prediction.is_none() {
            return Err(PreparationError::MissingPrediction);
        }
        let mut headers = BTreeMap::new();
        for key in catalog
            .keys()
            .into_iter()
            .filter(|key| key.starts_with("mtp."))
        {
            let metadata = catalog.metadata(&key).map_err(PreparationError::Contract)?;
            if headers.insert(key.clone(), metadata).is_some() {
                return Err(PreparationError::Contract(format!(
                    "duplicate header {key}"
                )));
            }
        }
        let catalog = HeaderCatalog(headers);
        let checkpoint = checkpoint::schema::prediction_safetensors_plan(&parameters, &encoding)
            .map_err(PreparationError::Contract)?;
        let (checkpoint, mlx) = match &encoding.affine {
            Some(policy) => {
                let (checkpoint, sources) = MlxSources::admit(
                    checkpoint,
                    &catalog,
                    policy,
                    parameters
                        .units
                        .iter()
                        .filter_map(|unit| unit.expert_bank()),
                )?;
                (checkpoint, Some(sources))
            }
            None => (checkpoint, None),
        };
        let resolution = resolve_safetensors_plan(&catalog, &checkpoint)
            .map_err(|error| PreparationError::Contract(format!("{error:?}")))?;
        let keys = resolution.source_keys().iter().cloned().collect::<Vec<_>>();
        let depth = parameters.units.len();
        let (formats, banks) = if let Some(mlx) = &mlx {
            (mlx.formats.clone(), mlx.banks.clone())
        } else {
            safetensors_formats_and_banks(
                &catalog,
                &keys,
                &encoding,
                parameters
                    .units
                    .iter()
                    .filter_map(|unit| unit.expert_bank()),
            )?
        };
        let parameters = Arc::new(prediction_parameters_from_formats(&parameters, &formats)?);
        let scope = |scope| {
            if let Some(mlx) = &mlx {
                mlx.scope(&config, scope)
            } else {
                recipes::parameter_recipes(keys.clone(), &config, scope)
                    .map_err(PreparationError::Contract)
            }
        };
        let mut shared_recipes = scope(ParameterScope::Static)?;
        shared_recipes.retain(|name, _| name.starts_with("mtp."));
        let unit_recipes = (0..depth)
            .map(|d| scope(ParameterScope::Prediction(d)))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            parameters,
            config,
            formats,
            banks,
            shared_recipes,
            unit_recipes,
            catalog: PredictionCatalog::Safetensors(catalog),
            resolution,
            physical: BTreeMap::new(),
        })
    }

    /// Admits the prediction head of a GGUF file, embedded after the target's
    /// blocks or alone in a head-only file, for the independently admitted
    /// target. Only headers are read.
    pub fn gguf(
        checkpoint: &oi_kit_inference_gguf::Checkpoint,
        target: &Config,
    ) -> Result<Self, PreparationError> {
        let role = checkpoint::gguf_prediction::GgufPredictionRole::prepare(checkpoint, target)?;
        let formats = ParameterFormats(role.formats, BTreeMap::new());
        let parameters = Arc::new(prediction_parameters_from_formats(
            &role.parameters,
            &formats,
        )?);
        let mut banks = BTreeMap::new();
        for unit in &role.parameters.units {
            let Some(experts) = unit.expert_bank() else {
                continue;
            };
            let packed = experts.packed_parameters()?;
            let root = checkpoint::experts::source_root(&packed)
                .map_err(PreparationError::Contract)?
                .to_owned();
            let recipes = role.banks.get(&root).cloned().ok_or_else(|| {
                PreparationError::Contract(format!("missing prediction bank {root}"))
            })?;
            banks.insert(
                root,
                Arc::new(ParameterBankRecipes::new(
                    &role.catalog,
                    recipes,
                    packed.group_count(),
                )?),
            );
        }
        let physical = role
            .catalog
            .keys()
            .into_iter()
            .map(|key| {
                let metadata = role.catalog.metadata(&key)?;
                let p = role.catalog.source_provenance(&key)?;
                let shard = p.backing_shard.ok_or_else(|| {
                    PreparationError::Contract(format!("GGUF header lacks backing shard for {key}"))
                })?;
                Ok((
                    key,
                    ReplicatedTextPhysicalSource::new(
                        p.catalog_key,
                        p.physical_tensor,
                        shard,
                        p.output,
                        p.source_encoding,
                        metadata.encoded_byte_len,
                    )
                    .map_err(|e| PreparationError::Contract(e.to_string()))?,
                ))
            })
            .collect::<Result<_, PreparationError>>()?;
        Ok(Self {
            config: role.config,
            parameters,
            formats,
            banks,
            shared_recipes: role.shared_recipes,
            unit_recipes: role.unit_recipes,
            catalog: PredictionCatalog::Gguf {
                catalog: role.catalog,
                checkpoint: role.checkpoint,
                mapping: role.mapping,
            },
            resolution: role.resolution,
            physical,
        })
    }

    /// Keys the opened prediction source exposes: physical keys for
    /// SafeTensors, canonical outputs (and merged physical tensors) for GGUF.
    pub fn source_keys(&self) -> BTreeSet<String> {
        match &self.catalog {
            PredictionCatalog::Safetensors(_) => self.resolution.source_keys().clone(),
            PredictionCatalog::Gguf { catalog, .. } => catalog.keys().into_iter().collect(),
        }
    }

    /// The GGUF checkpoint and canonical output mapping that open this role.
    pub fn gguf_source(
        &self,
    ) -> Option<(
        &oi_kit_inference_gguf::Checkpoint,
        &[oi_kit_inference_gguf::TranslatedTensorLayout],
    )> {
        match &self.catalog {
            PredictionCatalog::Gguf {
                checkpoint,
                mapping,
                ..
            } => Some((checkpoint, mapping)),
            PredictionCatalog::Safetensors(_) => None,
        }
    }

    pub(super) fn recipes(
        &self,
    ) -> (
        BTreeMap<String, DerivedWeightRecipe>,
        Vec<BTreeMap<String, DerivedWeightRecipe>>,
    ) {
        (self.shared_recipes.clone(), self.unit_recipes.clone())
    }
    /// Exact family geometry supplied with the prediction artifact.
    pub fn configuration(&self) -> &Config {
        &self.config
    }
    /// Admitted aliases and physical source keys for the prediction role.
    pub fn resolution(&self) -> &ResolvedCheckpointPlan {
        &self.resolution
    }
    /// Original physical provenance, retained across joint selection.
    pub fn physical_sources(&self) -> &BTreeMap<String, ReplicatedTextPhysicalSource> {
        &self.physical
    }
    /// Checks normalized equations against the independently admitted target.
    pub fn validate_target(&self, target: &Config) -> Result<(), PreparationError> {
        match_target(target, &self.config)
    }
    /// Header-derived predictor geometry without materialization.
    pub fn prediction_spec(
        &self,
        limits: PredictionLimits,
    ) -> Result<PredictionSpec, PreparationError> {
        self.parts(limits).map(|(spec, _, _)| spec)
    }
    pub(super) fn parts(
        &self,
        limits: PredictionLimits,
    ) -> Result<
        (
            PredictionSpec,
            ParameterFormats,
            BTreeMap<String, Arc<ParameterBankRecipes>>,
        ),
        PreparationError,
    > {
        let bank = oi_kit_inference_runtime::RoutedBankId::new(
            u32::try_from(self.config.ngram.layers.len() + 1).map_err(|_| {
                PreparationError::Contract("prediction bank identity exceeds u32".into())
            })?,
        );
        let spec = PredictionSpec::from_parameters(
            &self.config,
            limits,
            bank,
            self.parameters.as_ref().clone(),
        )?;
        Ok((spec, self.formats.clone(), self.banks.clone()))
    }

    /// Pins the exact admitted prediction headers and provenance. Target payloads
    /// of a complete companion checkpoint are excluded from the retained source.
    pub fn bind(
        self,
        source: SharedCheckpointSource,
    ) -> Result<PreparedPredictionSource, PreparationError> {
        let keys: BTreeSet<_> = match &self.catalog {
            PredictionCatalog::Safetensors(_) => source
                .source_keys()
                .into_iter()
                .filter(|key| key.starts_with("mtp."))
                .collect(),
            PredictionCatalog::Gguf { .. } => source.source_keys().into_iter().collect(),
        };
        let admitted: BTreeSet<String> = match &self.catalog {
            PredictionCatalog::Safetensors(catalog) => catalog.0.keys().cloned().collect(),
            PredictionCatalog::Gguf { catalog, .. } => catalog.keys().into_iter().collect(),
        };
        let retained = match &self.catalog {
            PredictionCatalog::Safetensors(_) => self.resolution.source_keys().clone(),
            PredictionCatalog::Gguf { .. } => admitted.clone(),
        };
        if keys != retained && keys != admitted {
            return Err(PreparationError::Contract(
                "prediction source set differs from admitted headers".into(),
            ));
        }
        let artifact: SharedCheckpointSource = Arc::new(PreparedCheckpointSource::retain(
            source,
            "qwen4_exp prepared owner",
            retained.clone(),
        )?);
        for key in &retained {
            let metadata = artifact.source_metadata(key)?;
            let admitted = self.catalog.tensor_metadata(key)?;
            if metadata.logical_shape != admitted.logical_shape
                || metadata.physical_shape != admitted.physical_shape
                || metadata.stored_dtype != admitted.stored_dtype
                || metadata.encoded_byte_len != admitted.encoded_byte_len
            {
                return Err(PreparationError::Contract(format!(
                    "prediction source changed for {key}"
                )));
            }
            if let Some(expected) = self.physical.get(key) {
                let actual = crate::replicated_text::exact_physical_source(artifact.as_ref(), key)
                    .map_err(|error| PreparationError::Contract(error.to_string()))?;
                if &actual != expected {
                    return Err(PreparationError::Contract(format!(
                        "prediction physical source changed for {key}"
                    )));
                }
            }
        }
        Ok(PreparedPredictionSource {
            parameters: self.parameters,
            config: self.config,
            artifact,
            formats: self.formats,
            expert_banks: self.banks,
            recipes: (self.shared_recipes, self.unit_recipes),
        })
    }
}
impl RecipeCatalog for PredictionHeaderPlan {
    fn tensor_metadata(
        &self,
        key: &str,
    ) -> Result<oi_kit_inference_checkpoint::store::TensorMetadata, StoreError> {
        self.catalog.tensor_metadata(key)
    }
}

/// Validated MTP-only source, including exact physical formats and bounded experts.
/// Geometry matching cannot authenticate training lineage; callers must pair the
/// intended checkpoint revisions. Physical source provenance is retained unchanged.
#[derive(Clone)]
pub struct PreparedPredictionSource {
    parameters: Arc<crate::qwen4_exp::mtp::declarations::PredictionParameters>,
    config: Config,
    artifact: SharedCheckpointSource,
    formats: ParameterFormats,
    expert_banks: BTreeMap<String, Arc<ParameterBankRecipes>>,
    recipes: (
        BTreeMap<String, DerivedWeightRecipe>,
        Vec<BTreeMap<String, DerivedWeightRecipe>>,
    ),
}
impl PreparedPredictionSource {
    /// Prepares either a standalone MTP checkpoint or only the prediction role of
    /// a complete SafeTensors checkpoint. No vocabulary, target, vision or table
    /// payload is acquired. Unknown or malformed prediction tensors are rejected.
    pub fn safetensors(
        source: SharedCheckpointSource,
        config: Config,
        encoding: SafetensorsEncoding,
    ) -> Result<Self, PreparationError> {
        PredictionHeaderPlan::prepare_metadata(source.as_ref(), config, encoding)?.bind(source)
    }

    /// Exact prediction-only source, retaining original physical provenance.
    pub fn artifact(&self) -> &SharedCheckpointSource {
        &self.artifact
    }
}

impl PreparedTarget {
    /// Attaches independently prepared prediction weights before cold selection.
    /// Existing prediction authority cannot be replaced. A shared-vocabulary
    /// source reuses the already admitted target embedding and readout.
    pub fn with_prediction_source(
        mut self,
        source: PreparedPredictionSource,
    ) -> Result<Self, PreparationError> {
        if self.spec.config.prediction.is_some() {
            return Err(PreparationError::PredictionAlreadyPresent);
        }
        match_target(&self.spec.config, &source.config)?;
        self.artifact = Arc::new(
            oi_kit_inference_checkpoint::store::CompositeCheckpointSource::new([
                self.artifact,
                source.artifact,
            ])?,
        );
        self.formats.0.extend(source.formats.0);
        self.formats.1.extend(source.formats.1);
        self.expert_banks.extend(source.expert_banks);
        self.prediction_recipes = Some(source.recipes);
        self.prediction_parameters = Some(source.parameters);
        self.spec.config.prediction = source.config.prediction;
        Ok(self)
    }
}

fn match_target(target: &Config, prediction: &Config) -> Result<(), PreparationError> {
    macro_rules! same {
        ($($field:ident),+ $(,)?) => { $(
            if target.$field != prediction.$field {
                return Err(PreparationError::PredictionMismatch { field: stringify!($field) });
            }
        )+ };
    }
    same!(
        vocabulary,
        hidden_size,
        max_positions,
        norm_epsilon,
        tied_embeddings,
        layers,
        residual,
        recurrent,
        experts
    );
    // Compare normalized rotary equations, not source-container spelling/defaults.
    let (a, b) = (&target.attention, &prediction.attention);
    if (
        a.heads,
        a.kv_heads,
        a.head_dim,
        a.rotary_dim,
        a.index_heads,
        a.index_kv_heads,
        a.index_head_dim,
        a.budget,
        a.ratio,
        a.bias,
    ) != (
        b.heads,
        b.kv_heads,
        b.head_dim,
        b.rotary_dim,
        b.index_heads,
        b.index_kv_heads,
        b.index_head_dim,
        b.budget,
        b.ratio,
        b.bias,
    ) || a.rotary != b.rotary
    {
        return Err(PreparationError::PredictionMismatch { field: "attention" });
    }
    let (a, b) = (&target.ngram, &prediction.ngram);
    if (&a.layers, a.order, a.heads, a.embedding_dim, a.kernel)
        != (&b.layers, b.order, b.heads, b.embedding_dim, b.kernel)
        || target.eos.first() != prediction.eos.first()
    {
        return Err(PreparationError::PredictionMismatch { field: "ngram" });
    }
    Ok(())
}

pub(super) fn prediction_parameters_from_formats(
    source: &crate::qwen4_exp::mtp::declarations::PredictionParameters,
    formats: &ParameterFormats,
) -> Result<crate::qwen4_exp::mtp::declarations::PredictionParameters, Error> {
    source.with_formats(
        |weight, _| formats.ordinary(weight.id.as_str()),
        |_, bank| super::execution::packed_bank_from_formats(bank, formats),
    )
}
