//! Inkling 2 equations for the shared conditioned-assistant executor.

use std::{collections::HashMap, sync::Arc};

use oi_kit_inference_checkpoint::WeightQuantization;
use oi_kit_inference_nn::{
    DistributedNeuralBackend, Error, GroupedNeuralBackend, ParameterVisitor, ParameterVisitorMut,
    Parameterized, Tensor,
};
use oi_kit_inference_runtime::{
    speculative::{
        ConditionedAssistant, ExternalAssistantCacheCheckpoint, ExternalAssistantConstruction,
        ExternalAssistantExecutionMechanisms, ExternalAssistantModel, ExternalAssistantTarget,
        ExternalAssistantTensorPlacement, ExternalAssistantTransfer,
        ExternalPredictionCaptureRequest, ExternalPredictionTargetCapture,
        ExternalPredictionTargetOperation, InstalledAssistantFor,
        EXTERNAL_ASSISTANT_PROPOSAL_LOGITS_OBSERVATION_PATH,
    },
    ExecutionGraph, ExecutionGroupSpec, ExecutionUnitLayout, ReplicatedTextParameterOwner,
};

use super::{
    dspark::{DsparkUnit, TARGET_HEAD},
    Config, Draft, Dspark, DsparkCommitted, DsparkProposal,
};

use crate::external_assistant::{
    AssistantParameterDeclarations, ExternalAssistantArchitecture, ExternalAssistantTargetProfile,
    PreparedAssistantModule,
};

/// The conditioned assistant for the official Inkling 2 DSpark sidecar.
#[derive(Debug, Clone, Copy)]
pub struct Inkling2DsparkAssistant;

/// Exact admitted DSpark geometry and its ordered weight units.
#[derive(Clone, Debug)]
pub struct DsparkAssistantGeometry {
    pub(super) draft: Draft,
    decoder: super::Text,
    pub(super) vocabulary: usize,
    pub(super) softcap: f32,
    pub(super) layout: ExecutionUnitLayout,
    pub(crate) mainline: bool,
    affine_readout: Option<oi_kit_inference_checkpoint::AffineQuantization>,
    shapes: Arc<[ParameterSlot]>,
}

impl DsparkAssistantGeometry {
    pub(super) fn derived_parameter_bytes(&self) -> Option<u64> {
        if self.mainline {
            return Some(0);
        }
        let columns = u64::try_from(self.draft.markov_rank).ok()?.checked_add(1)?;
        u64::try_from(self.vocabulary)
            .ok()?
            .checked_mul(columns)?
            .checked_mul(2)
    }
}

#[derive(Clone, Debug)]
struct ParameterSlot {
    key: String,
    shape: Vec<i32>,
    ordinal: usize,
}

/// Retained target geometry for a publisher DSpark sidecar.
#[derive(Clone, Debug)]
pub struct DsparkTargetProfile {
    pub(crate) text: super::Text,
    pub(super) draft: Option<Draft>,
}

impl DsparkTargetProfile {
    pub(crate) fn publisher(config: &Config) -> Option<Self> {
        Some(Self {
            text: config.text().clone(),
            draft: Some(config.mtp_config.clone()?),
        })
    }

    pub(crate) fn converted(text: &super::Text) -> Self {
        Self {
            text: text.clone(),
            draft: None,
        }
    }

    pub(crate) fn maximum_sequence(&self) -> Option<usize> {
        self.draft
            .as_ref()
            .map(|draft| draft.max_position_embeddings)
            .or_else(|| usize::try_from(self.text.model_max_length?).ok())
    }
}

/// Unloaded DSpark parameter slots for checkpoint preflight.
#[derive(Clone)]
pub struct DsparkAssistantModule<T: Tensor> {
    geometry: DsparkAssistantGeometry,
    parameters: DsparkUnit<T>,
}

impl<T: Tensor> Parameterized<T> for DsparkAssistantModule<T> {
    fn visit_parameters<'a, V: ParameterVisitor<'a, T>>(&'a self, visitor: &mut V) {
        self.parameters.visit_parameters(visitor);
    }

    fn visit_parameters_mut<'a, V: ParameterVisitorMut<'a, T>>(&'a mut self, visitor: &mut V) {
        self.parameters.visit_parameters_mut(visitor);
    }

    fn set_trainable(&mut self, trainable: bool) {
        self.parameters.set_trainable(trainable);
    }
}

const DSPARK_BODY: &str = "inkling2.dspark.body";
const DSPARK_READOUT: &str = "inkling2.dspark.readout";
const DSPARK_VOCABULARY: &str = "inkling2.dspark.vocabulary";

impl DsparkAssistantGeometry {
    pub(crate) fn from_config(config: &Config) -> Result<Self, Error> {
        let plan = super::draft_plan(config)
            .map_err(Error::other_source)?
            .ok_or_else(|| Error::backend("Inkling 2 has no DSpark sidecar declaration"))?;
        let draft = config
            .mtp_config
            .clone()
            .expect("draft plan requires configuration");
        Self::from_plan(config.text(), draft, plan, false)
    }

    pub(super) fn from_plan(
        text: &super::Text,
        draft: Draft,
        plan: oi_kit_inference_checkpoint::schema::SafetensorsCheckpointPlan,
        mainline: bool,
    ) -> Result<Self, Error> {
        let layers = draft.num_hidden_layers;
        let graph = ExecutionGraph::new(
            vec![
                ExecutionGroupSpec::root(DSPARK_BODY),
                ExecutionGroupSpec::with_dependencies(DSPARK_READOUT, [DSPARK_BODY]),
                ExecutionGroupSpec::with_dependencies(DSPARK_VOCABULARY, [DSPARK_READOUT]),
            ],
            DSPARK_VOCABULARY,
        )
        .map_err(Error::invalid_input_source)?;
        let layout = ExecutionUnitLayout::new(&graph, [layers + 1, 1, 1])
            .map_err(Error::invalid_input_source)?;
        let shapes = plan
            .common_tensors
            .into_iter()
            .map(|tensor| (tensor.key, tensor.shape))
            .chain(std::iter::once((
                TARGET_HEAD.to_owned(),
                vec![text.vocab_size, text.hidden_size],
            )))
            .map(|(key, shape)| {
                let shape = shape
                    .into_iter()
                    .map(i32::try_from)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(Error::from)?;
                let ordinal = match key.as_str() {
                    "mask_embed" | "fuse_weight" | "token_embd_norm.weight" => 0,
                    TARGET_HEAD => layers + 2,
                    "norm.weight" => layers + 1,
                    name if name.starts_with("markov_head.") => layers + 1,
                    name => name
                        .strip_prefix("layers.")
                        .and_then(|suffix| suffix.split_once('.'))
                        .and_then(|(ordinal, _)| ordinal.parse::<usize>().ok())
                        .filter(|&ordinal| ordinal < layers)
                        .map(|ordinal| ordinal + 1)
                        .ok_or_else(|| Error::backend(format!("no DSpark unit owns {name}")))?,
                };
                Ok(ParameterSlot {
                    key,
                    shape,
                    ordinal,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(Self {
            draft,
            layout,
            mainline,
            affine_readout: None,
            decoder: text.clone(),
            vocabulary: text.unpadded_vocab_size,
            softcap: text.final_logit_softcapping,
            shapes: shapes.into(),
        })
    }

    pub(super) fn build<B: oi_kit_inference_nn::NeuralBackend>(
        &self,
        ordinal: Option<usize>,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<DsparkUnit<B::Tensor>, Error> {
        let slots = self
            .shapes
            .iter()
            .filter(|slot| ordinal.is_none_or(|ordinal| slot.ordinal == ordinal))
            .map(|slot| (slot.key.as_str(), slot.shape.as_slice()));
        DsparkUnit::new(slots, context)
    }

    pub(crate) fn readout_plan(
        mut self,
        config: &serde_json::Value,
        catalog: &oi_kit_inference_checkpoint::safetensors::SafetensorsMetadataCatalog,
    ) -> Result<
        (
            Self,
            oi_kit_inference_checkpoint::schema::SafetensorsCheckpointPlan,
        ),
        Error,
    > {
        use oi_kit_inference_checkpoint::{
            schema::{
                CatalogPolicy, SafetensorsCheckpointPlan, SafetensorsTensorConstraint,
                StoredDtypeConstraint, TensorRole,
            },
            AffineQuantization, StoredDtype,
        };
        let head_shape = self.head_shape();
        let members = catalog.tensors();
        let constraints = if members.contains_key(TARGET_HEAD) {
            if MLX_READOUT_KEYS
                .iter()
                .any(|key| members.contains_key(*key))
            {
                return Err(Error::backend("ambiguous Inkling 2 target readout"));
            }
            vec![SafetensorsTensorConstraint::required(
                TARGET_HEAD,
                head_shape,
                StoredDtypeConstraint::Exact(StoredDtype::BF16),
            )]
        } else {
            let quantization = config
                .get("quantization")
                .or_else(|| config.get("quantization_config"))
                .ok_or_else(|| {
                    Error::backend("packed Inkling 2 readout requires MLX quantization")
                })?;
            let format: AffineQuantization =
                serde_json::from_value(quantization.get("lm_head").unwrap_or(quantization).clone())
                    .map_err(Error::other_source)?;
            let packed = WeightQuantization::Affine(format)
                .packed_word_geometry(head_shape[1])
                .map_err(Error::other_source)?;
            self.affine_readout = Some(format);
            let [weight, scales, biases] = MLX_READOUT_KEYS;
            [
                (weight, packed.word_columns(), StoredDtype::U32),
                (scales, packed.group_columns(), StoredDtype::BF16),
                (biases, packed.group_columns(), StoredDtype::BF16),
            ]
            .into_iter()
            .map(|(key, columns, dtype)| {
                let mut constraint = SafetensorsTensorConstraint::required(
                    key,
                    [head_shape[0], columns],
                    StoredDtypeConstraint::Exact(dtype),
                );
                constraint.role = TensorRole::RecipeInput;
                constraint
            })
            .collect()
        };
        let plan = SafetensorsCheckpointPlan::new(
            "inkling2_loop.dspark.shared_target_readout",
            constraints,
            Vec::new(),
            CatalogPolicy::non_strict(),
        )
        .map_err(Error::other_source)?;
        Ok((self, plan))
    }

    pub(crate) fn hidden_size(&self) -> usize {
        self.draft.hidden_size
    }

    pub(crate) fn head_shape(&self) -> Vec<usize> {
        self.shapes
            .iter()
            .find(|slot| slot.key == TARGET_HEAD)
            .expect("DSpark declaration includes target head")
            .shape
            .iter()
            .map(|&dim| dim as usize)
            .collect()
    }

    pub(crate) fn capacity(&self) -> usize {
        self.draft.block_size - 1
    }

    pub(crate) fn capture_request(
        &self,
        target: &DsparkTargetProfile,
    ) -> Result<ExternalPredictionCaptureRequest, Error> {
        let source = &self.decoder;
        let text = &target.text;
        let source_schedule = source.schedule().map_err(Error::other_source)?;
        let schedule = text.schedule().map_err(Error::other_source)?;
        if target
            .draft
            .as_ref()
            .is_some_and(|draft| draft != &self.draft)
            || source.hidden_size != text.hidden_size
            || self.vocabulary != text.unpadded_vocab_size
            || self.softcap.to_bits() != text.final_logit_softcapping.to_bits()
            || source.local_layer_ids != text.local_layer_ids
            || source.sliding_window_size != text.sliding_window_size
            || source.num_attention_heads != text.num_attention_heads
            || source.num_key_value_heads != text.num_key_value_heads
            || source.head_dim != text.head_dim
            || source.swa_num_attention_heads != text.swa_num_attention_heads
            || source.swa_num_key_value_heads != text.swa_num_key_value_heads
            || source.swa_head_dim != text.swa_head_dim
            || !source_schedule.visits().eq(schedule.visits())
        {
            return Err(Error::backend(
                "DSpark geometry differs from the admitted Mini target",
            ));
        }
        let visits = schedule.logical_count();
        let taps = self
            .draft
            .target_layer_ids
            .iter()
            .map(
                |&layer| oi_kit_inference_runtime::speculative::TargetActivationTap {
                    layer,
                    path: if layer == visits {
                        FINAL_NORMALIZED_CAPTURE.to_owned()
                    } else {
                        decoder_input_capture(layer)
                    },
                },
            )
            .collect();
        Ok(ExternalPredictionCaptureRequest {
            taps,
            sources: Box::default(),
        })
    }
}

pub(crate) const FINAL_NORMALIZED_CAPTURE: &str = "decoder.final_normalized";

pub(crate) fn decoder_input_capture(visit: usize) -> String {
    format!("decoder.{visit}.active_input")
}

impl ExternalAssistantModel for Inkling2DsparkAssistant {
    type Config = DsparkAssistantGeometry;
    type Unit<B>
        = DsparkUnit<B::Tensor>
    where
        B: GroupedNeuralBackend + DistributedNeuralBackend + Clone;
    type Execution<B, P>
        = Dspark<B, P>
    where
        B: GroupedNeuralBackend + DistributedNeuralBackend + Clone;

    fn retained_derived_parameter_bytes<B, P>(execution: &Self::Execution<B, P>) -> u64
    where
        B: GroupedNeuralBackend + DistributedNeuralBackend + Clone,
    {
        execution.retained_derived_parameter_bytes()
    }

    fn parameter_policy<B, P>(execution: &Self::Execution<B, P>) -> Option<&P>
    where
        B: GroupedNeuralBackend + DistributedNeuralBackend + Clone,
    {
        Some(execution.policy())
    }
}

impl ExternalAssistantConstruction for Inkling2DsparkAssistant {
    type Geometry = PreparedAssistantModule<Self>;
    type Module<B>
        = DsparkAssistantModule<B::Tensor>
    where
        B: GroupedNeuralBackend + DistributedNeuralBackend + Clone;

    fn derived_parameter_bytes(geometry: &Self::Geometry) -> Option<u64> {
        geometry.config().derived_parameter_bytes()
    }

    fn module<B>(
        geometry: Self::Geometry,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self::Module<B>, Error>
    where
        B: GroupedNeuralBackend + DistributedNeuralBackend + Clone,
    {
        let geometry = geometry.config().clone();
        let parameters = geometry.build::<B>(None, context)?;
        Ok(DsparkAssistantModule {
            geometry,
            parameters,
        })
    }

    fn build_execution_unit<B>(
        geometry: &Self::Geometry,
        ordinal: usize,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self::Unit<B>, Error>
    where
        B: GroupedNeuralBackend + DistributedNeuralBackend + Clone,
    {
        geometry.config().build::<B>(Some(ordinal), context)
    }

    fn into_execution<B, P>(
        module: Self::Module<B>,
        policy: impl FnOnce(Vec<Self::Unit<B>>) -> P,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<Self::Execution<B, P>, Error>
    where
        B: GroupedNeuralBackend + DistributedNeuralBackend + Clone,
    {
        Dspark::new(module.geometry, policy(Vec::new()), context)
    }
}

impl crate::external_assistant::sealed::Sealed for Inkling2DsparkAssistant {}

/// Retained DSpark parameter declarations and the target readout's source format.
#[derive(Debug, Clone)]
pub struct DsparkAssistantDefinition {
    declarations: AssistantParameterDeclarations,
    affine_readout: Option<oi_kit_inference_checkpoint::AffineQuantization>,
}

const MLX_READOUT_KEYS: [&str; 3] = ["lm_head.weight", "lm_head.scales", "lm_head.biases"];

pub(crate) fn is_readout_member(name: &str) -> bool {
    name == TARGET_HEAD || MLX_READOUT_KEYS.contains(&name)
}

impl ExternalAssistantArchitecture for Inkling2DsparkAssistant {
    type ParameterDefinition = DsparkAssistantDefinition;
    type ModuleConfig = DsparkAssistantGeometry;

    fn memory_topology(
        config: &Self::ModuleConfig,
    ) -> Result<
        Option<oi_kit_inference_runtime::memory_forecast::ConditionedPredictionTopology>,
        Error,
    > {
        use oi_kit_inference_runtime::memory_forecast::{
            ConditionedContextStorage, ConditionedPredictionBody, ConditionedPredictionScoring,
            ConditionedPredictionTopology,
        };

        let draft = &config.draft;
        let key_value_width = draft
            .num_key_value_heads
            .checked_mul(draft.head_dim)
            .ok_or_else(|| Error::backend("DSpark K/V width overflowed"))?;
        let full_layers = (0..draft.num_hidden_layers)
            .filter(|index| !draft.local_layer_ids.contains(index))
            .count();
        let topology = ConditionedPredictionTopology {
            body: ConditionedPredictionBody {
                hidden: draft.hidden_size as u64,
                captures: draft.target_layer_ids.len() as u64,
                layers: draft.num_hidden_layers as u64,
                query_heads: draft.num_attention_heads as u64,
                head_width: draft.head_dim as u64,
                key_value_width: key_value_width as u64,
                intermediate: draft.intermediate_size as u64,
                context_window: draft.sliding_window_size as u64,
                context_storage: ConditionedContextStorage::LayerKvAndAnchor {
                    full_layers: full_layers as u64,
                    pending_rows: (CONTEXT_BLOCK - 1) as u64,
                    scalar_bytes: std::num::NonZeroU8::new(2).expect("BF16 occupies two bytes"),
                },
                block_positions: draft.block_size as u64,
                convolution: None,
            },
            scoring: ConditionedPredictionScoring::RecurrentVocabulary {
                vocabulary: config.vocabulary as u64,
                rank: draft.markov_rank as u64,
            },
        };
        topology.validate().map_err(Error::backend)?;
        Ok(Some(topology))
    }

    fn module_config(
        config: &Self::Config,
        _: &Self::ParameterDefinition,
        _: Option<&ExternalAssistantTargetProfile>,
    ) -> Result<Self::ModuleConfig, String> {
        Ok(config.clone())
    }

    fn execution_unit_layout(
        config: &Self::ModuleConfig,
    ) -> Result<Option<oi_kit_inference_runtime::ExecutionUnitLayout>, Error> {
        Ok(Some(config.layout.clone()))
    }

    fn tokenizer_source(_: &Self::Config) -> crate::external_draft::ExternalDraftTokenizerSource {
        crate::external_draft::ExternalDraftTokenizerSource::Artifact {
            model_type: "inkling2_loop",
        }
    }

    fn tokenizer_model_type(_: &Self::Config) -> &'static str {
        "inkling2_loop"
    }

    fn configuration_model_type(_: &Self::Config) -> &str {
        "inkling2_dspark"
    }

    fn quantization(_: &Self::Config) -> Option<WeightQuantization> {
        None
    }

    fn load_time_quantization(
        _: &Self::Config,
        _: &Self::ParameterDefinition,
        _: WeightQuantization,
    ) -> Result<Self::Config, String> {
        Err("Inkling 2 DSpark uses the admitted dense BF16 weights".into())
    }

    fn with_checkpoint_formats(
        config: &Self::Config,
        _: &Self::ParameterDefinition,
        formats: HashMap<String, WeightQuantization>,
    ) -> Result<Self::Config, String> {
        if !formats.is_empty() {
            return Err("Inkling 2 DSpark requires dense prepared projections".into());
        }
        Ok(config.clone())
    }

    fn parameter_definition(config: &Self::Config) -> Result<Self::ParameterDefinition, String> {
        use oi_kit_inference_nn::LogicalParameterRole;
        let mut definition = AssistantParameterDeclarations::new();
        for slot in config.shapes.iter() {
            let key = &slot.key;
            let shape = &slot.shape;
            let address = config
                .layout
                .address(slot.ordinal)
                .expect("declared DSpark unit");
            let group = config
                .layout
                .group_id(address.group())
                .expect("declared DSpark group");
            let owner = ReplicatedTextParameterOwner::ExecutionUnit {
                group: group.as_str().into(),
                unit: address.index(),
            };
            let role = if key == "mask_embed" {
                LogicalParameterRole::ConditioningEmbedding
            } else if key == "fuse_weight" {
                LogicalParameterRole::ResidualMixWeight
            } else if shape.len() == 2 {
                LogicalParameterRole::LinearWeight
            } else if key.ends_with(".bias") {
                LogicalParameterRole::LinearBias
            } else {
                LogicalParameterRole::Normalization
            };
            definition
                .insert_dense(
                    key,
                    shape.iter().map(|&dim| dim as usize).collect(),
                    role,
                    owner,
                )
                .map_err(|error| error.to_string())?;
        }
        Ok(DsparkAssistantDefinition {
            declarations: definition,
            affine_readout: config.affine_readout,
        })
    }

    fn selected_parameter_definition(
        source: &Self::ParameterDefinition,
        _: &Self::Config,
    ) -> Result<Self::ParameterDefinition, String> {
        Ok(source.clone())
    }

    fn parameter_declarations(
        definition: &Self::ParameterDefinition,
    ) -> &AssistantParameterDeclarations {
        &definition.declarations
    }

    fn source_recipes(
        definition: &Self::ParameterDefinition,
        _catalog: &dyn oi_kit_inference_checkpoint::recipe::RecipeCatalog,
    ) -> Result<
        std::collections::BTreeMap<
            String,
            oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
        >,
        String,
    > {
        use oi_kit_inference_checkpoint::{
            recipe::{DerivedWeightRecipe as Recipe, RecipeDtype},
            store::TensorSelection,
        };
        let Some(format) = definition.affine_readout else {
            return Ok(Default::default());
        };
        let decode = Recipe::DecodeAffine {
            format,
            operands: Box::new(
                MLX_READOUT_KEYS.map(|name| Recipe::source(name, TensorSelection::Full)),
            ),
        };
        Ok(std::collections::BTreeMap::from([(
            TARGET_HEAD.into(),
            Recipe::Cast {
                dtype: RecipeDtype::BF16,
                input: Box::new(decode),
            },
        )]))
    }
}

// Project consecutive proposal-free steps together. A draft flushes the suffix first.
const CONTEXT_BLOCK: usize = 8;

/// Context retained only from committed ordinary target positions.
#[derive(Clone)]
pub struct DsparkTargetState<T> {
    committed: DsparkCommitted<T>,
    pending: Vec<Vec<T>>,
}

impl<T> DsparkTargetState<T> {
    fn metadata_bytes(&self) -> Option<u64> {
        let rows = self
            .pending
            .capacity()
            .checked_mul(std::mem::size_of::<Vec<T>>())?;
        let bytes = self.pending.iter().try_fold(rows, |sum, row| {
            sum.checked_add(row.capacity().checked_mul(std::mem::size_of::<T>())?)
        })?;
        bytes
            .checked_add(std::mem::size_of::<Self>())?
            .try_into()
            .ok()
    }

    fn end(&self) -> i32 {
        self.committed.end() + self.pending.len() as i32
    }
}

fn flush_context<M: ExternalAssistantExecutionMechanisms>(
    assistant: &mut InstalledAssistantFor<M, Inkling2DsparkAssistant>,
    state: &mut DsparkTargetState<M::Tensor>,
    context: M::Context<'_>,
) -> Result<(), M::Error> {
    let Some(first) = state.pending.first() else {
        return Ok(());
    };
    let neural = M::neural_context(context, ExternalAssistantTensorPlacement::Draft);
    let taps = (0..first.len())
        .map(|layer| {
            let rows = state
                .pending
                .iter()
                .map(|row| row[layer].clone())
                .collect::<Vec<_>>();
            M::Tensor::concatenate(&rows, 1, neural)
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(M::neural_error)?;
    state.committed = assistant
        .module
        .append_ordered(Some(&state.committed), taps, neural)
        .map_err(M::neural_error)?;
    state.pending.clear();
    Ok(())
}

/// Isolated proposal recurrence and its seed frontier.
#[derive(Clone)]
pub struct DsparkDraftState<T> {
    proposal: Option<DsparkProposal<T>>,
    seed: DsparkTargetState<T>,
}

impl<M: ExternalAssistantExecutionMechanisms> ConditionedAssistant<M> for Inkling2DsparkAssistant {
    type PreparedParameters = Vec<M::Tensor>;
    fn prepare_proposal_parameters(
        assistant: &mut InstalledAssistantFor<M, Self>,
        context: M::Context<'_>,
    ) -> Result<
        Option<oi_kit_inference_core::Submission<Self::PreparedParameters, M::Completion>>,
        M::Error,
    > {
        let neural = M::neural_context(context, ExternalAssistantTensorPlacement::Draft);
        let Some(tiles) = assistant
            .module
            .resident_head_tiles(neural)
            .map_err(M::neural_error)?
        else {
            return Ok(None);
        };
        let completion = M::submit_completion(&tiles)?;
        Ok(Some(oi_kit_inference_core::Submission {
            output: tiles,
            completion,
        }))
    }

    fn install_proposal_parameters(
        assistant: &mut InstalledAssistantFor<M, Self>,
        tiles: Vec<M::Tensor>,
        context: M::Context<'_>,
    ) -> Result<(), M::Error> {
        let neural = M::neural_context(context, ExternalAssistantTensorPlacement::Draft);
        assistant
            .module
            .install_head_tiles(&tiles, neural)
            .map_err(M::neural_error)
    }

    type TargetCapture = Vec<M::Tensor>;
    type TargetState = DsparkTargetState<M::Tensor>;
    const PREFIX_CAPTURE: bool = true;
    type DraftState = DsparkDraftState<M::Tensor>;

    fn max_proposals(assistant: &InstalledAssistantFor<M, Self>) -> usize {
        assistant.module.proposal_capacity()
    }

    fn empty_input() -> M::Error {
        M::error("Inkling 2 DSpark requires a nonempty prompt".into())
    }

    fn capture(
        assistant: &mut InstalledAssistantFor<M, Self>,
        capture: ExternalPredictionTargetCapture<M::Tensor>,
        paths: &[&str],
        _: M::Context<'_>,
    ) -> Result<Self::TargetCapture, M::Error> {
        let target_states = capture.target_states;
        if target_states.len() != assistant.module.tap_count() || target_states.len() != paths.len()
        {
            return Err(M::error(
                "Inkling 2 DSpark capture has the wrong tap count".into(),
            ));
        }
        paths
            .iter()
            .zip(target_states)
            .map(|(path, value)| assistant.observers.observe_tensor(path, &value))
            .collect()
    }

    fn capture_tensors(capture: &Self::TargetCapture) -> impl Iterator<Item = &M::Tensor> {
        capture.iter()
    }

    fn validate_output(
        capture: &Self::TargetCapture,
        expected: usize,
        logits: usize,
    ) -> Result<(), M::Error> {
        if logits != expected {
            return Err(M::error(
                "Inkling 2 DSpark logits have the wrong sequence extent".into(),
            ));
        }
        for tap in capture {
            if M::sequence_len(tap)? != expected {
                return Err(M::error(
                    "Inkling 2 DSpark tap has the wrong sequence extent".into(),
                ));
            }
        }
        Ok(())
    }

    fn verification_tensors<'a>(
        capture: &'a Self::TargetCapture,
        logits: &'a M::Tensor,
        inputs: &'a M::Tensor,
    ) -> impl Iterator<Item = &'a M::Tensor> {
        std::iter::once(logits)
            .chain(capture)
            .chain(std::iter::once(inputs))
    }

    fn validate_commit(
        draft: &Self::DraftState,
        checkpoint: &ExternalAssistantCacheCheckpoint<M::NativeCacheCheckpoint>,
        accepted: usize,
        available: usize,
    ) -> Result<(), M::Error> {
        if accepted > available || draft.seed.end() != checkpoint.frontier().map_err(M::error)? {
            return Err(M::error(
                "Inkling 2 DSpark verification and seed frontiers differ".into(),
            ));
        }
        Ok(())
    }

    fn committed_state(
        assistant: &mut InstalledAssistantFor<M, Self>,
        retained: Option<(&Self::TargetCapture, usize)>,
        draft: Option<Self::DraftState>,
        frontier: i32,
        _traffic: &mut oi_kit_inference_core::speculative::AttentionReadTraffic,
        context: M::Context<'_>,
    ) -> Result<Self::TargetState, M::Error> {
        let proposal_free = draft.as_ref().is_some_and(|draft| draft.proposal.is_none());
        let prior = draft.map(|draft| draft.seed);
        let committed = if let Some((capture, last)) = retained {
            let neural = M::neural_context(context, ExternalAssistantTensorPlacement::Draft);
            let taps = capture
                .iter()
                .map(|tap| {
                    let count = i32::try_from(last + 1).map_err(|e| M::error(e.to_string()))?;
                    let prefix;
                    let tap = if count < tap.dim(1) {
                        prefix = tap
                            .index(
                                &[
                                    oi_kit_inference_nn::Index::Full,
                                    oi_kit_inference_nn::Index::Range(0, count),
                                ],
                                M::neural_context(
                                    context,
                                    ExternalAssistantTensorPlacement::Target,
                                ),
                            )
                            .map_err(M::neural_error)?;
                        &prefix
                    } else {
                        tap
                    };
                    M::transfer(tap, ExternalAssistantTransfer::TargetToDraft, context)?
                        .cast_float(oi_kit_inference_nn::TensorElementType::Bf16, neural)
                        .map_err(M::neural_error)
                })
                .collect::<Result<Vec<_>, _>>()?;
            if proposal_free && last == 0 && capture.iter().all(|tap| tap.dim(1) == 1) {
                if !usize::try_from(frontier)
                    .is_ok_and(|end| end <= assistant.config.draft.max_position_embeddings)
                {
                    return Err(M::error(
                        "DSpark positions exceed the admitted range".into(),
                    ));
                }
                let mut state = prior.expect("proposal-free step retains its seed");
                state.pending.push(taps);
                if state.pending.len() == CONTEXT_BLOCK {
                    flush_context::<M>(assistant, &mut state, context)?;
                }
                state
            } else {
                let mut prior = prior;
                if let Some(state) = prior.as_mut() {
                    flush_context::<M>(assistant, state, context)?;
                }
                DsparkTargetState {
                    committed: assistant
                        .module
                        .append_ordered(prior.as_ref().map(|state| &state.committed), taps, neural)
                        .map_err(M::neural_error)?,
                    pending: Vec::new(),
                }
            }
        } else {
            prior.ok_or_else(|| M::error("Inkling 2 DSpark requires a committed seed".into()))?
        };
        if committed.end() != frontier {
            return Err(M::error(
                "Inkling 2 DSpark committed context and cache frontiers differ".into(),
            ));
        }
        Ok(committed)
    }

    fn begin_proposal(
        target: &mut ExternalAssistantTarget<M>,
        assistant: &mut InstalledAssistantFor<M, Self>,
        state: &Self::TargetState,
        anchor: u32,
        capacity: usize,
        _placement: oi_kit_inference_runtime::SelectedSpeculativePlacement,
        _traffic: &mut oi_kit_inference_core::speculative::AttentionReadTraffic,
        context: M::Context<'_>,
    ) -> Result<Self::DraftState, M::Error> {
        let mut seed = state.clone();
        let proposal = if capacity == 0 {
            None
        } else {
            flush_context::<M>(assistant, &mut seed, context)?;
            let ids = M::target_tokens(&[anchor], context)?;
            let operation = if assistant.config.mainline {
                ExternalPredictionTargetOperation::RawTokenEmbeddings(&ids)
            } else {
                ExternalPredictionTargetOperation::TokenEmbeddings(&ids)
            };
            let embedding = M::target_operation(target, operation, context)?;
            let embedding = M::transfer(
                &embedding,
                ExternalAssistantTransfer::TargetToDraft,
                context,
            )?;
            let neural = M::neural_context(context, ExternalAssistantTensorPlacement::Draft);
            let embedding = if assistant.config.mainline {
                embedding
            } else {
                embedding
                    .cast_float(oi_kit_inference_nn::TensorElementType::Bf16, neural)
                    .map_err(M::neural_error)?
            };
            Some(
                assistant
                    .module
                    .begin_proposal(&seed.committed, &embedding, capacity, neural)
                    .map_err(M::neural_error)?,
            )
        };
        Ok(DsparkDraftState { proposal, seed })
    }

    fn proposal_logits(
        _: &mut ExternalAssistantTarget<M>,
        assistant: &mut InstalledAssistantFor<M, Self>,
        draft: &mut Self::DraftState,
        predecessor: u32,
        context: M::Context<'_>,
    ) -> Result<M::Logits, M::Error> {
        let proposal = draft
            .proposal
            .as_mut()
            .ok_or_else(|| M::error("Inkling 2 DSpark proposal is empty".into()))?;
        let neural = M::neural_context(context, ExternalAssistantTensorPlacement::Draft);
        let token = i32::try_from(predecessor).map_err(|error| M::error(error.to_string()))?;
        let ids = M::Tensor::from_i32_slice(&[token], &[1], neural).map_err(M::neural_error)?;
        let mut candidate = proposal.clone();
        let logits = assistant
            .module
            .proposal_scores(&mut candidate, &ids, neural)
            .map(M::into_logits)
            .map_err(M::neural_error)?;
        let logits = assistant
            .observers
            .observe_logits(EXTERNAL_ASSISTANT_PROPOSAL_LOGITS_OBSERVATION_PATH, &logits)?;
        *proposal = candidate;
        Ok(logits)
    }

    fn committed_context(
        state: &Self::TargetState,
    ) -> Option<oi_kit_inference_runtime::speculative::ConditionedContextObservation<'_, M::Tensor>>
    {
        Some(
            oi_kit_inference_runtime::speculative::ConditionedContextObservation {
                publication_backing: Vec::new(),
                positions: u64::try_from(state.end()).ok()?,
                projected: state
                    .committed
                    .tensors()
                    .chain(state.pending.iter().flatten())
                    .collect(),
                pending: Vec::new(),
                metadata_bytes: state.metadata_bytes(),
            },
        )
    }

    fn snapshot_bytes(state: &Self::TargetState) -> Option<u64> {
        state
            .committed
            .tensors()
            .chain(state.pending.iter().flatten())
            .try_fold(state.metadata_bytes()?, |bytes, tensor| {
                bytes.checked_add(M::control_tensor_bytes(tensor)?)
            })
    }

    fn snapshot_state(
        state: &Self::TargetState,
        context: M::Context<'_>,
    ) -> Result<Self::TargetState, M::Error> {
        Ok(DsparkTargetState {
            pending: state
                .pending
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|tensor| {
                            M::control_copy_tensor(
                                tensor,
                                ExternalAssistantTensorPlacement::Draft,
                                context,
                            )
                        })
                        .collect()
                })
                .collect::<Result<_, _>>()?,
            committed: state.committed.map(|tensor| {
                M::control_copy_tensor(tensor, ExternalAssistantTensorPlacement::Draft, context)
            })?,
        })
    }
}
