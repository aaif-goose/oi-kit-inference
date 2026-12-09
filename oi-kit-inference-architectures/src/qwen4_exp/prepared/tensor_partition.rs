//! Tensor-rank source authority derived from already admitted canonical owners.
use super::*;
use crate::qwen4_exp::target::TargetTensorPartition;

/// Local target parameters and geometry over the original admitted source.
/// Preparation reads no parameter/table payload and does not reopen artifacts.
/// Vocabulary, residual mixers and lexical parameters retain their replicated owners.
#[derive(Clone)]
pub struct PreparedTensorTarget {
    source: PreparedTarget,
    source_bound: BoundTargetSpec,
    bound: BoundTargetSpec,
    partition: TargetTensorPartition,
    static_parameters: PreparedParameterRecipes,
    units: Vec<PreparedParameterRecipes>,
    expert_banks: BTreeMap<String, Arc<ParameterBankRecipes>>,
}
impl PreparedTarget {
    /// Binds one tensor rank to exact canonical source recipes and integer controls.
    /// Selections apply after container-authored layout transformations; they use
    /// the admitted output representation, including packed bytes and companions.
    /// A GGUF rank whose columns cut stored recurrent output blocks reads those
    /// projections decoded to F32 instead, as when the rank is known before binding.
    pub fn tensor_partition(
        &self,
        rank: usize,
        ranks: usize,
    ) -> Result<PreparedTensorTarget, PreparationError> {
        let projected = self.for_tensor_rank(rank, ranks)?;
        let target = projected.as_ref().unwrap_or(self);
        let partition = target.spec.tensor_partition(rank, ranks)?;
        target.bind_tensor_partition(partition)
    }

    /// This target with the representations of its GGUF header for one tensor
    /// rank, or `None` when the rank keeps the bound ones. The bound source
    /// cannot serve a decoded view of a packed tensor, so the decoded projections
    /// are read through an ordinary source over the same admitted headers; every
    /// other tensor keeps the bound source.
    fn for_tensor_rank(&self, rank: usize, ranks: usize) -> Result<Option<Self>, PreparationError> {
        let Some(text) = &self.gguf_source else {
            return Ok(None);
        };
        // An invalid rank is reported by the partition itself.
        let Some(topology) = oi_kit_inference_core::ParallelTopology::new(ranks, 1, 1, 1)
            .ok()
            .and_then(|topology| {
                oi_kit_inference_core::ParallelRankTopology::new(topology, rank).ok()
            })
        else {
            return Ok(None);
        };
        let Some(header) = GgufTargetPlan::tensor_rank_declaration(text, topology)? else {
            return Ok(None);
        };
        let text = header
            .gguf_source
            .as_ref()
            .ok_or_else(|| PreparationError::Contract("GGUF rank header lost".into()))?;
        let decoded: SharedCheckpointSource = Arc::new(
            oi_kit_inference_checkpoint::gguf_store::GgufWeightStore::builder()
                .add_resolved_checkpoint(
                    text.checkpoint().clone(),
                    text.resolution(),
                    text.mapping(),
                )?
                .build()?,
        );
        let mut kept = BTreeSet::new();
        let mut cut = BTreeSet::new();
        for key in &header.binding_keys {
            if self.artifact.source_metadata(key)? == decoded.source_metadata(key)? {
                kept.insert(key.clone());
            } else {
                cut.insert(key.clone());
            }
        }
        let source = oi_kit_inference_checkpoint::store::CompositeCheckpointSource::new([
            Arc::new(PreparedCheckpointSource::retain(
                self.artifact.clone(),
                "qwen4_exp prepared owner",
                kept,
            )?) as SharedCheckpointSource,
            Arc::new(PreparedCheckpointSource::retain(
                decoded,
                "qwen4_exp decoded recurrent output",
                cut,
            )?),
        ])?;
        let bound = header.bind(Arc::new(source), self.spec.limits)?;
        // An attached prediction role keeps its own formats, banks and source.
        let mut formats = self.formats.clone();
        formats.0.extend(bound.formats.0);
        formats.1.extend(bound.formats.1);
        let mut spec = bound.spec;
        spec.config.prediction = self.spec.config.prediction.clone();
        Ok(Some(Self {
            parameters: bound.parameters,
            formats,
            spec,
            static_parameters: bound.static_parameters,
            units: bound.units,
            gguf_source: bound.gguf_source,
            ..self.clone()
        }))
    }

    pub(super) fn bind_tensor_partition(
        &self,
        partition: TargetTensorPartition,
    ) -> Result<PreparedTensorTarget, PreparationError> {
        let source_bound = self.bound_spec()?;
        let bound = source_bound.tensor_partition(&partition)?;
        let partition_owner = |owner: &PreparedParameterRecipes| {
            owner
                .clone()
                .map_recipes("qwen4_exp prepared owner", |name, recipe, source| {
                    oi_kit_inference_runtime::select_parameter_recipe(
                        source,
                        name,
                        recipe,
                        partition.parameter_selections(name),
                    )
                    .map_err(PreparationError::from)
                })
        };
        let static_parameters = partition_owner(&self.static_parameters)?;
        let units = self
            .units
            .iter()
            .map(partition_owner)
            .collect::<Result<_, _>>()?;
        let expert_banks = self
            .expert_banks
            .iter()
            .map(|(root, bank)| {
                let bank = bank.map_recipes(self.artifact.as_ref(), |name, recipe| {
                    let canonical = format!("{root}.{name}");
                    oi_kit_inference_runtime::select_parameter_recipe(
                        self.artifact.as_ref(),
                        &canonical,
                        recipe,
                        partition.parameter_selections(&canonical),
                    )
                    .map_err(PreparationError::from)
                })?;
                Ok((root.clone(), Arc::new(bank)))
            })
            .collect::<Result<_, PreparationError>>()?;
        Ok(PreparedTensorTarget {
            source: self.clone(),
            source_bound,
            bound,
            partition,
            static_parameters,
            units,
            expert_banks,
        })
    }
}
impl PreparedTensorTarget {
    /// Exact rank and physical selections retained by this source binding.
    pub fn partition(&self) -> &TargetTensorPartition {
        &self.partition
    }
    /// Global source geometry and controls used to validate the retained rank plan.
    pub fn source_bound_spec(&self) -> &BoundTargetSpec {
        &self.source_bound
    }
    /// Local geometry with the original controls and rank-specific state identity.
    pub fn bound_spec(&self) -> &BoundTargetSpec {
        &self.bound
    }
    /// Rank-local unit and state geometry; request vocabulary/policy remain global.
    pub fn spec(&self) -> &TargetSpec {
        self.bound.geometry()
    }
    /// Replicated vocabulary and final residual collapse parameters.
    pub fn static_parameters(&self) -> &PreparedParameterRecipes {
        &self.static_parameters
    }
    /// Exact rank-local ordinary recipes for one execution ordinal.
    pub fn unit(&self, ordinal: usize) -> Result<&PreparedParameterRecipes, PreparationError> {
        self.units.get(ordinal).ok_or_else(|| {
            PreparationError::Contract("execution owner is outside tensor target".into())
        })
    }
    /// One independently acquired expert, preserving its singleton group axis.
    pub fn expert(
        &self,
        ordinal: usize,
        expert: usize,
    ) -> Result<PreparedParameterRecipes, PreparationError> {
        let Some(UnitSpec::Decoder { layer, .. }) = self.spec().units.get(ordinal) else {
            return Err(PreparationError::Contract(
                "expert owner is not a decoder".into(),
            ));
        };
        let root = format!("model.layers.{layer}.mlp.experts");
        let recipes = select_expert(&self.expert_banks, &root, expert)?;
        PreparedParameterRecipes::new(
            "qwen4_exp prepared owner",
            self.source.artifact.clone(),
            recipes
                .into_iter()
                .map(|(name, recipe)| (format!("{root}.{name}"), recipe))
                .collect(),
        )
        .map_err(PreparationError::from)
    }
    /// Original compact tables and exact hash controls; no row storage is replicated here.
    pub fn tables(&self) -> &BTreeMap<usize, PreparedNGramTable> {
        self.source.tables()
    }
    /// Retains original table authority for the generic owner-only row provider.
    pub fn row_lookups(
        &self,
        limits: RowLookupLimits,
        policy: ResidencyPolicy,
    ) -> Result<oi_kit_inference_runtime::PreparedRowLookups, PreparationError> {
        self.source.row_lookups(limits, policy)
    }
    /// Retains one original table and its scalar companion without payload acquisition.
    pub fn row_lookup(
        &self,
        layer: usize,
        limits: RowLookupLimits,
        policy: ResidencyPolicy,
    ) -> Result<PreparedRowLookup, PreparationError> {
        self.source.row_lookup(layer, limits, policy)
    }
}
