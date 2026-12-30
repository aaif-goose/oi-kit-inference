//! Optional media and default drafting resolved from backend capability facts.
//!
//! Composite Qwen3.5 SafeTensors, dense and routed, are compared with the same
//! text weights published alone. Text and vision tensors alternate across
//! shards, and text tensors use the conditional release names.
use super::{safetensors_fixture_with_names, Mechanisms, MEDIA};
use oi_kit_inference::api::*;
use oi_kit_inference_architectures::PreparationMechanismProvider;
use oi_kit_inference_core::communication::CommunicationCapabilities;
use oi_kit_inference_core::{InputModality, PreparationMechanismCapabilities};
use oi_kit_inference_runtime::*;

/// The cold facts of `Mechanisms` plus image and video preparation and every
/// speculative mechanism.
struct MediaMechanisms;
impl ReplicatedTextMechanismSupport for MediaMechanisms {
    fn facts(&self, placement: StateComponentPlacement) -> BackendMechanismFacts {
        Mechanisms.facts(placement)
    }
    fn supports_direct(&self, descriptor: &WeightLoweringDescriptor) -> bool {
        Mechanisms.supports_direct(descriptor)
    }
    fn supports_transform(&self, descriptor: &WeightLoweringDescriptor) -> bool {
        Mechanisms.supports_transform(descriptor)
    }
    fn floating_state_dtype(
        &self,
        source: &oi_kit_inference_core::checkpoint::TensorDtype,
    ) -> Option<StateStorageDtype> {
        ReplicatedTextMechanismSupport::floating_state_dtype(&Mechanisms, source)
    }
    fn supports_state_component(
        &self,
        dimensions: &[oi_kit_inference_core::cache::StateTensorDimension],
        dtype: StateStorageDtype,
        placement: StateComponentPlacement,
    ) -> bool {
        Mechanisms.supports_state_component(dimensions, dtype, placement)
    }
}
impl PreparationMechanismProvider for MediaMechanisms {
    fn preparation_capabilities(&self) -> PreparationMechanismCapabilities {
        Mechanisms.preparation_capabilities().with_input_modalities(
            oi_kit_inference_core::InputModalities {
                text: true,
                image: true,
                audio: false,
                video: true,
            },
        )
    }
    fn supports_grouped_operation(&self, requirement: GroupedOperationRequirement) -> bool {
        Mechanisms.supports_grouped_operation(requirement)
    }
    fn replicated_text_capabilities(
        &self,
        r: &ReplicatedTextRequirements,
        q: &ReplicatedTextSelectionRequest,
    ) -> BackendMechanismCapabilities {
        synthesize_replicated_text_capabilities(r, q, self)
    }
    fn processor_capabilities(&self) -> MediaPrimitiveCapabilities {
        let media = [InputModality::Image, InputModality::Video];
        let prepared = [
            InputModality::Text,
            InputModality::Image,
            InputModality::Video,
        ];
        MediaPrimitiveCapabilities::new(
            media,
            prepared,
            prepared,
            [
                ProcessorPrimitive::TensorU32,
                ProcessorPrimitive::TensorF32,
                ProcessorPrimitive::TensorI32,
                ProcessorPrimitive::MetadataInspection,
                ProcessorPrimitive::RgbResizeBicubic,
                ProcessorPrimitive::RgbResizeLanczos3,
                ProcessorPrimitive::RgbNormalize,
                ProcessorPrimitive::VideoSampling,
            ],
            u64::MAX,
        )
    }
    fn speculative_capabilities(&self) -> SpeculativeMechanismCapabilities {
        use oi_kit_inference_core::speculative::SpeculativeMechanism as M;
        SpeculativeMechanismCapabilities::new([
            M::TensorOperations,
            M::NeuralOperations,
            M::GroupedNeuralOperations,
            M::HyperNeuralOperations,
            M::PayloadMaterialization,
            M::LogitsProcessing,
            M::Sampling,
            M::Randomness,
            M::StateStorage,
            M::StorageResidency,
            M::ExactCompletion,
            M::Observation,
            M::Timing,
            M::QueueBinding,
            M::Communication,
            M::Agreement,
            M::Publication,
            M::SameDeviceHandoff,
            M::CrossDeviceTransfer,
        ])
    }
    fn communication_capabilities(&self) -> CommunicationCapabilities {
        Mechanisms.communication_capabilities()
    }
    fn recipe_materialization_workspace<
        C: oi_kit_inference_checkpoint::recipe::RecipeCatalog + ?Sized,
    >(
        &self,
        recipe: &oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
        source: &C,
    ) -> Result<u64, String> {
        Mechanisms.recipe_materialization_workspace(recipe, source)
    }
}

/// Text and image requirements, the image declaring prepared tensors or not,
/// with the processor request ordinary loading builds for them.
fn image_requirements(
    prepared: bool,
) -> (ProcessorExecutionRequirements, ProcessorSelectionRequest) {
    use InputModality::{Image, Text};
    let requirements = ProcessorExecutionRequirements::new([
        ModalityProcessorRequirements::new(Text, [], true, true, 4096).unwrap(),
        ModalityProcessorRequirements::new(
            Image,
            [ProcessorPrimitive::RgbNormalize],
            prepared,
            true,
            1024,
        )
        .unwrap(),
    ])
    .unwrap();
    let request = ProcessorSelectionRequest::new([Text, Image])
        .with_prepared_tensors(true)
        .with_projected_modalities([Text, Image])
        .with_available_raw_media(true);
    (requirements, request)
}

fn text_facts() -> MediaPrimitiveCapabilities {
    let text = [InputModality::Text];
    MediaPrimitiveCapabilities::new([], text, text, [], u64::MAX)
}

/// A default request the architecture itself cannot satisfy is never
/// answered with text, even where the backend also lacks media facts.
#[test]
fn optional_media_default_keeps_architecture_issues() {
    let select = |prepared, facts: &MediaPrimitiveCapabilities| {
        let (requirements, request) = image_requirements(prepared);
        select_optional_media(
            &MediaLoadRequest::ArchitectureDefault,
            &requirements,
            &request,
            facts,
        )
    };
    assert_eq!(
        select(true, &text_facts()),
        OptionalMediaSelection::TextOnly(TextOnlyReason::MediaUnsupported)
    );
    assert_eq!(
        select(true, &MediaMechanisms.processor_capabilities()),
        OptionalMediaSelection::Media
    );
    // Undeclared prepared image tensors plus missing image facts.
    assert_eq!(select(false, &text_facts()), OptionalMediaSelection::Media);
    assert_eq!(
        select(false, &MediaMechanisms.processor_capabilities()),
        OptionalMediaSelection::Media
    );
}

/// Required media always selects media, so strict selection reports its own
/// error.
#[test]
fn optional_media_required_never_selects_text() {
    let (requirements, request) = image_requirements(true);
    let required = MediaLoadRequest::Required(
        MediaExecutionPolicy::new(ProcessorSelectionRequest::new([InputModality::Image])).unwrap(),
    );
    for facts in [
        text_facts(),
        Mechanisms.processor_capabilities(),
        MediaMechanisms.processor_capabilities(),
    ] {
        assert_eq!(
            select_optional_media(&required, &requirements, &request, &facts),
            OptionalMediaSelection::Media
        );
    }
}

#[derive(Clone, Copy, Debug)]
enum Layout {
    Composite,
    Text,
}

/// Geometry of the generated composite Qwen3.5 checkpoints.
fn qwen35_config(layout: Layout, routed: bool, mtp: usize) -> serde_json::Value {
    let mut text = serde_json::json!({
        "model_type": if routed { "qwen3_5_moe_text" } else { "qwen3_5_text" },
        "vocab_size": 64, "hidden_size": 64, "intermediate_size": 128,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 16, "rms_norm_eps": 1e-6, "max_position_embeddings": 128,
        "tie_word_embeddings": !routed, "bos_token_id": 1, "eos_token_id": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "linear_key_head_dim": 16, "linear_value_head_dim": 16,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "linear_conv_kernel_dim": 4, "mtp_num_hidden_layers": mtp,
        "attn_output_gate": true,
        "rope_parameters": {
            "rope_type": "default", "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25, "mrope_interleaved": true, "mrope_section": [1, 1, 0]
        }
    });
    if routed {
        let fields = text.as_object_mut().unwrap();
        fields.insert("num_experts".into(), 4.into());
        fields.insert("num_experts_per_tok".into(), 2.into());
        fields.insert("moe_intermediate_size".into(), 24.into());
        fields.insert("shared_expert_intermediate_size".into(), 24.into());
        fields.insert("norm_topk_prob".into(), true.into());
    }
    match layout {
        Layout::Text => text,
        Layout::Composite => serde_json::json!({
            "model_type": if routed { "qwen3_5_moe" } else { "qwen3_5" },
            "image_token_id": 60, "video_token_id": 61,
            "vision_start_token_id": 62, "vision_end_token_id": 63,
            "text_config": text,
            "vision_config": {
                "depth": 2, "hidden_size": 32, "intermediate_size": 64,
                "num_heads": 4, "num_position_embeddings": 16, "in_channels": 3,
                "patch_size": 2, "spatial_merge_size": 2, "temporal_patch_size": 2,
                "out_hidden_size": 64, "deepstack_visual_indexes": [],
            },
        }),
    }
}

fn fixture(layout: Layout, routed: bool, mtp: usize) -> tempfile::TempDir {
    let config = qwen35_config(layout, routed, mtp);
    safetensors_fixture_with_names(true, config, |tensor| {
        tensor
            .aliases
            .iter()
            .find(|name| name.starts_with("model.language_model."))
            .unwrap_or(&tensor.key)
            .clone()
    })
    .0
}

fn inspect(
    root: &tempfile::TempDir,
    request: &NormalizedLoadRequest,
    mechanisms: &impl PreparationMechanismProvider,
) -> ModelInspectionOutcome {
    oi_kit_inference_architectures::inspect_model(root.path(), request, mechanisms, MEDIA)
}

fn issues(outcome: &ModelInspectionOutcome) -> String {
    format!("{:?}", outcome.report().issues)
}

fn drafted(outcome: &ModelInspectionOutcome) -> bool {
    let preparation = outcome
        .selected()
        .expect("loadable selection")
        .preparation();
    assert_eq!(
        preparation.prediction_realization().is_some(),
        preparation.prediction_extension().is_some()
    );
    preparation.prediction_realization().is_some()
}

fn materialized(outcome: &ModelInspectionOutcome) -> u64 {
    *outcome
        .report()
        .resources
        .materialized_parameter_bytes
        .value()
        .expect("selected parameter bytes")
}

fn embedded(request: NormalizedLoadRequest) -> NormalizedLoadRequest {
    request.with_drafting(DraftingLoadRequest::embedded(1).unwrap())
}

/// A default embedded head is installed only where speculation is available.
#[test]
fn default_drafting_resolves_the_embedded_head_against_speculative_facts() {
    for routed in [false, true] {
        let plain = inspect(
            &fixture(Layout::Text, routed, 0),
            &NormalizedLoadRequest::default(),
            &Mechanisms,
        );
        let headed = fixture(Layout::Text, routed, 1);
        let outcome = inspect(&headed, &NormalizedLoadRequest::default(), &Mechanisms);
        assert!(outcome.report().is_loadable(), "{}", issues(&outcome));
        assert!(!drafted(&outcome));
        assert_eq!(materialized(&outcome), materialized(&plain));
        for layout in [Layout::Text, Layout::Composite] {
            let headed = fixture(layout, routed, 1);
            // Explicit drafting is honoured or refused, never dropped.
            let explicit = inspect(
                &headed,
                &embedded(NormalizedLoadRequest::default()),
                &Mechanisms,
            );
            assert!(!explicit.report().is_loadable());
            assert!(
                issues(&explicit).contains("speculative"),
                "{}",
                issues(&explicit)
            );
        }
        let headed = fixture(Layout::Text, routed, 1);
        let capable = inspect(&headed, &NormalizedLoadRequest::default(), &MediaMechanisms);
        assert!(capable.report().is_loadable(), "{}", issues(&capable));
        assert!(drafted(&capable));
    }
}
