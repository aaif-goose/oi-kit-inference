//! Retained portable artifact, text, and execution admission.

use std::path::Path;

use oi_kit_inference_core::{
    ExecutionPlanBackendFactory, ModelInspectionReport, ModelLoadingBackend, TextGenerationBackend,
};
use oi_kit_inference_text::tokenizer::Tokenizer;

use super::{
    LoadedModel, LoadedModelLoadError, LoadedTextModelConfig, PlannedModel, PlannedModelLoadError,
    TextInspectionOptions, TextModelOptions,
};

pub use oi_kit_inference_architectures::configuration::{
    inspect_dense_artifact, DenseActivationPrecision,
};
pub use oi_kit_inference_checkpoint::safetensors::{
    SafetensorsMetadataCatalog as SafetensorsSnapshot, SafetensorsShardError,
};
pub use oi_kit_inference_core::artifact::{
    ArtifactCompanionRole, ArtifactError, ArtifactSource, CompanionSelection,
    QuantizedTensorRepresentation,
};

/// Admitted local artifact and architecture facts, without native resources.
pub type ArtifactInspection = oi_kit_inference_core::ArtifactInspection<
    oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
>;

/// Admits a local artifact and its explicitly selected or discovered companions.
/// No tensor payloads, native devices, or execution streams are created.
pub fn inspect_artifact(source: &ArtifactSource) -> Result<ArtifactInspection, ArtifactError> {
    crate::runtime::model_loading::inspect(source)
}

/// Checks complete SafeTensors headers and exact index membership without MLX.
/// This establishes structural completeness, not payload checksum integrity,
/// architecture support, tokenizer readiness, or backend availability.
pub fn inspect_safetensors_snapshot(
    path: impl AsRef<Path>,
) -> Result<SafetensorsSnapshot, SafetensorsShardError> {
    SafetensorsSnapshot::discover(path)
}

/// Exact admitted artifact with resolved tokenizer, template and generation policy.
/// This value contains no native device, tensor, or stream. Loading consumes the
/// same text state that inspection probes, without reopening text sidecars.
pub struct PreparedTextModel {
    pub(super) artifact: ArtifactInspection,
    pub(super) tokenizer: Tokenizer,
    pub(super) config: LoadedTextModelConfig,
}

impl PreparedTextModel {
    /// Resolves text policy once from an admitted local artifact.
    /// Metadata-only inspections cannot grant local payload-loading authority.
    pub fn from_artifact(
        mut artifact: ArtifactInspection,
        options: TextModelOptions,
    ) -> Result<Self, LoadedModelLoadError> {
        if artifact.metadata_provenance().is_some() {
            return Err(ArtifactError::MetadataOnly.into());
        }
        let (tokenizer, config) = super::loaded::loaded_text_artifact(&artifact, options)?;
        crate::runtime::model_loading::bind_gguf_special_token_ids(&mut artifact, &tokenizer)?;
        Ok(Self {
            artifact,
            tokenizer,
            config,
        })
    }

    /// Prepares a chat using the admitted tokenizer and template, without loading
    /// weights or creating a native device. Uses the ordinary request validator.
    pub fn prepare_chat(
        &mut self,
        request: crate::runtime::chat::ChatTemplateRequest,
    ) -> Result<crate::runtime::chat::PreparedChat, super::TextModelError> {
        let template = self
            .config
            .chat_template
            .clone()
            .ok_or(super::TextModelError::MissingChatTemplate)?;
        let compiler = crate::runtime::chat::constraints::ConstraintCompiler::from_tokenizer(
            &self.tokenizer,
            &self.config.eos_token_ids,
        );
        super::request::prepare_chat_from_parts(
            &mut self.tokenizer,
            template,
            &self.config.model_id,
            &self.config.eos_token_ids,
            Some(&compiler),
            request,
        )
    }

    /// Exact retained artifact, including the selected projector and shard set.
    pub fn artifact(&self) -> &ArtifactInspection {
        &self.artifact
    }

    /// Resolved text policy used by inspection and eventual loading.
    pub fn text_config(&self) -> &LoadedTextModelConfig {
        &self.config
    }

    /// Validates the execution plan and per-rank options without opening native resources.
    /// The resulting value retains the factory, plan, target selection and
    /// drafting selection; loading accepts no replacement options.
    pub fn select_execution_plan<'a, F>(
        self,
        factory: &'a F,
        plan: &oi_kit_inference_core::ExecutionPlan,
        parallel: F::TargetOptions,
    ) -> Result<SelectedTextModel<'a, F>, PlannedModelLoadError>
    where
        F: ExecutionPlanBackendFactory<
            oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
            DraftFacts: oi_kit_inference_core::ExecutionPlanDraftAdmission<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                F::Backend,
                Inspection = oi_kit_inference_architectures::ExternalDraftPreparation,
            >,
        >,
        F::Backend: TextGenerationBackend,
    {
        let Self {
            artifact,
            tokenizer,
            config,
        } = self;
        let (target, drafting) = crate::runtime::model_loading::select_text(
            factory, plan, artifact, &tokenizer, parallel,
        )?;
        Ok(SelectedTextModel {
            factory,
            target,
            drafting,
            tokenizer,
            config,
        })
    }

    /// Loads the retained artifact and text state on an already created backend.
    /// Backend construction and placement are owned by the caller on this path.
    pub fn load_on<B, A>(
        self,
        backend: B,
        options: oi_kit_inference_core::ModelLoadOptions<A::Request, B::LoadPlacement>,
    ) -> Result<LoadedModel<B, B::Installed>, LoadedModelLoadError>
    where
        B: ModelLoadingBackend + super::TextSessionComposition,
        A: oi_kit_inference_core::backend::DirectLoadFacts<Mechanisms = B::LoadMechanisms>
            + oi_kit_inference_core::ModelLoadAdmission<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                SourcePreparation: oi_kit_inference_core::ModelSourcePreparation<
                    oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                    Prepared: oi_kit_inference_core::BindModelSources<B, Model = B::Model>,
                >,
            >,
    {
        let runtime =
            crate::runtime::model_loading::load_on::<B, A>(backend, self.artifact, options)?;
        Ok(LoadedModel::from_runtime(
            runtime,
            self.tokenizer,
            self.config,
        ))
    }
}

/// Complete cold execution admission with the exact text state and factory.
/// Native realization consumes this value and cannot substitute another plan.
pub struct SelectedTextModel<
    'a,
    F: ExecutionPlanBackendFactory<
        oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
    >,
> where
    F::Backend: TextGenerationBackend,
{
    factory: &'a F,
    target: oi_kit_inference_core::SelectedExecutionPlanTargetFor<
        F,
        oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
    >,
    drafting: oi_kit_inference_core::SelectedExecutionPlanDrafting<
        oi_kit_inference_core::DraftSelectionFor<
            F,
            oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
        >,
    >,
    tokenizer: Tokenizer,
    config: LoadedTextModelConfig,
}

impl<
        F: ExecutionPlanBackendFactory<
            oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
        >,
    > SelectedTextModel<'_, F>
where
    F::Backend: TextGenerationBackend,
{
    /// Exact execution plan whose target and drafting admission are retained.
    pub fn execution_plan(&self) -> &oi_kit_inference_core::ExecutionPlan {
        self.target.execution_plan()
    }

    /// Immutable parameter bytes for the admitted conditioned assistant.
    pub fn assistant_parameter_bytes(&self) -> Option<u64> {
        self.drafting
            .assistant_parameter_bytes::<_, F::Backend, F::DraftFacts>()
    }

    /// Exact artifact retained by execution admission.
    pub fn artifact(&self) -> &ArtifactInspection {
        self.target.inspection()
    }

    /// Reports the retained target selection with probes of its actual text state.
    /// Optional chat probes describe the supplied request, not every future chat.
    pub fn inspect(&mut self, options: TextInspectionOptions) -> ModelInspectionReport {
        super::inspection::enrich_text_inspection(
            self.target.report().clone(),
            &mut self.tokenizer,
            &self.config,
            options,
        )
    }

    /// Realizes the already selected target and drafting mode without discovery,
    /// text-sidecar reads, policy normalization, or another cold selection.
    pub fn load(
        self,
    ) -> Result<
        PlannedModel<
            F::Backend,
            <F::Backend as super::TextSessionComposition>::Installed,
            oi_kit_inference_core::RealizedDrafting<F::Drafter>,
        >,
        PlannedModelLoadError,
    >
    where
        F::Backend: super::TextSessionComposition<
            Model = crate::runtime::model_loading::PreparedTextProduct<
                F::Backend,
                F::SourcePreparation,
            >,
        >,
    {
        crate::runtime::model_loading::realize_text(
            self.factory,
            self.target,
            self.drafting,
            self.tokenizer,
            self.config,
        )
    }
}

impl<F> SelectedTextModel<'_, F>
where
    F: super::BackendInspection
        + ExecutionPlanBackendFactory<
            oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
            SourcePreparation = oi_kit_inference_architectures::SelectedPreparation,
            DraftFacts: oi_kit_inference_core::ExecutionPlanDraftAdmission<
                oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
                F::Backend,
                Selection = oi_kit_inference_architectures::external_draft::PreparedExternalDraft,
            >,
        >,
    F::Backend: TextGenerationBackend,
{
    /// Bounds loading and idle residency for the selected target and any
    /// external assistant, without realizing native resources. The load peak
    /// includes the already resident target while the assistant is loading.
    pub fn forecast_residency_for_admission(
        &self,
        capacity: &super::MemoryAdmissionCapacity,
    ) -> Result<Vec<super::ModelResidencyAdmission>, super::GenerationForecastError> {
        use super::memory_estimation::admission::{
            idle_memory_options, project_conditioned_assistant_residency, project_model_residency,
        };
        use oi_kit_inference_architectures::cold_memory::{
            prepared_draft_generation_memory_request, selected_target_generation_memory_request,
        };
        use oi_kit_inference_architectures::external_draft::PreparedExternalDraft;
        use oi_kit_inference_core::{CapabilityError, DraftingPlan, InputTokenCount};

        let options = |device| {
            let mut options = super::GenerationMemoryOptions::for_backend_device(
                self.factory,
                InputTokenCount::text(1),
                device,
            )?;
            if let Some(overhead) = capacity.backend_overhead_override() {
                options.backend_overhead = overhead;
            }
            Ok::<_, super::GenerationForecastError>(idle_memory_options(options))
        };
        let plan = self.execution_plan();
        let target = project_model_residency(selected_target_generation_memory_request(
            self.artifact(),
            self.target.selected_preparation().as_ref(),
            &self.target.report().resources,
            &options(plan.device())?,
        )?)?;
        let DraftingPlan::External { placement, .. } = plan.drafting() else {
            return Ok(target);
        };
        let draft = self.drafting.external_selection().ok_or_else(|| {
            CapabilityError::Observation("selected plan omitted its external assistant".into())
        })?;
        let device = placement.execution_device(plan.device());
        let options = options(device)?;
        let draft = match draft {
            PreparedExternalDraft::Autoregressive(draft) => {
                project_model_residency(prepared_draft_generation_memory_request(draft, &options)?)?
            }
            PreparedExternalDraft::Assistant(assistant) => {
                let mechanisms = self
                    .factory
                    .draft_preparation_mechanisms(device)
                    .map_err(|error| CapabilityError::Observation(error.to_string()))?;
                let (loading, idle) = assistant.residency_forecast(&mechanisms)?;
                project_conditioned_assistant_residency(loading, idle, &options)?
            }
        };
        Ok(capacity.with_draft(target, draft)?)
    }
}
