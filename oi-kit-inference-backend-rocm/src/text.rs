//! Text generation types and side-effect-free mechanism facts of a ROCm
//! placement.

use oi_kit_inference_core::{
    backend::TokenOutput,
    preparation::{ReplicatedTextMechanismSupport, StateComponentPlacement},
    BackendFailure, BackendFailureKind, TextGenerationBackend,
};

use crate::{RocmContext, RocmNeuralBackend, RocmPlacement, RocmSessionCompletion, RocmTensor};

/// A committed token produced by local execution. Host sampling selects it,
/// so its id is known on the host without a device read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RocmToken(pub(crate) u32);

impl TokenOutput for RocmToken {
    type Error = BackendFailure;

    fn token_id(&self) -> Result<u32, BackendFailure> {
        Ok(self.0)
    }
}

impl TextGenerationBackend for RocmContext {
    type InputTensor = RocmTensor;
    type Token = RocmToken;
    type TextCompletion = RocmSessionCompletion;
}

/// Side-effect-free mechanism facts for an exact ROCm placement.
#[derive(Clone, Copy, Debug)]
pub struct RocmPreparation(RocmPlacement);

impl RocmPreparation {
    pub(crate) fn new(placement: RocmPlacement) -> Self {
        Self(placement)
    }

    /// The placement these facts describe.
    pub fn placement(&self) -> RocmPlacement {
        self.0
    }

    fn supports_state_placement(placement: StateComponentPlacement) -> bool {
        matches!(
            placement,
            StateComponentPlacement::Device | StateComponentPlacement::Paged
        )
    }

    fn supports_state_dtype(dtype: oi_kit_inference_core::preparation::StateStorageDtype) -> bool {
        use oi_kit_inference_core::preparation::StateStorageDtype as D;
        matches!(dtype, D::F16 | D::Bf16 | D::F32 | D::I32 | D::U32)
    }

    /// Whether activations of a model whose floating weights are stored as
    /// `encoding` (a GGML block format by its canonical name) run in F32:
    /// true for the block formats this backend keeps packed and executes.
    fn decodes_encoding(encoding: &str) -> bool {
        use oi_kit_inference_checkpoint::{Endian, GgmlType};
        const BLOCK_FORMATS: [GgmlType; 21] = [
            GgmlType::Q4_0,
            GgmlType::Q4_1,
            GgmlType::Q5_0,
            GgmlType::Q5_1,
            GgmlType::Q8_0,
            GgmlType::Q2K,
            GgmlType::Q3K,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::IQ2XXS,
            GgmlType::IQ2XS,
            GgmlType::IQ3XXS,
            GgmlType::IQ1S,
            GgmlType::IQ4NL,
            GgmlType::IQ3S,
            GgmlType::IQ2S,
            GgmlType::IQ4XS,
            GgmlType::IQ1M,
            GgmlType::MxFp4,
            GgmlType::NvFp4,
        ];
        BLOCK_FORMATS.into_iter().any(|format| {
            crate::quantized::decodes(format, Endian::Little) && encoding == format!("{format:?}")
        })
    }
}

impl ReplicatedTextMechanismSupport for RocmPreparation {
    fn facts(
        &self,
        placement: StateComponentPlacement,
    ) -> oi_kit_inference_core::preparation::BackendMechanismFacts {
        use oi_kit_inference_core::preparation::{
            BackendMechanismFacts, StateLifecycleCapabilities, WeightResidencyMechanism,
        };
        use oi_kit_inference_nn::NeuralBackend;
        let local = Self::supports_state_placement(placement);
        let residency = [
            WeightResidencyMechanism::Resident,
            WeightResidencyMechanism::Windowed,
            WeightResidencyMechanism::DiskStreamed,
        ];
        BackendMechanismFacts::new(
            RocmNeuralBackend::OPERATOR_CAPABILITIES,
            residency,
            StateLifecycleCapabilities::new()
                .with_transactions(local, local)
                .with_reset(local)
                .with_prompt_cache(local)
                .with_observation_retention(local),
        )
        .with_grouped_operations(RocmNeuralBackend::grouped_operations().iter().copied())
        .with_session(oi_kit_inference_core::SessionCapabilities::new(
            false, true, true,
        ))
        .with_exact_completion(true)
        .with_indexed_movement(false)
        .with_addressable_storage(None)
        .with_prompt_cache(local)
        .with_chunked_prefill(true)
    }

    fn supports_gated_delta_key_width(&self, width: u64) -> bool {
        use saferocm::array::GatedDeltaKernel;
        let Ok(keys) = usize::try_from(width) else {
            return false;
        };
        // Both supported wavefronts can run the wave32 widths. Only wider
        // heads need the configured card's static properties, never a stream.
        GatedDeltaKernel::for_shape(32, keys, false).is_ok()
            || (GatedDeltaKernel::for_shape(64, keys, false).is_ok()
                && saferocm::device_info(self.placement().ordinal())
                    .is_ok_and(|info| info.warp_size == 64))
    }

    fn supports_direct(
        &self,
        descriptor: &oi_kit_inference_checkpoint::lowering::WeightLoweringDescriptor,
    ) -> bool {
        RocmNeuralBackend::supports_direct_lowering(descriptor)
    }

    /// GGUF blocks and block-FP8 matrices are kept in their encoding, so
    /// the runtime never converts them first: loading stores the packed
    /// formats as they are. Formats without a device kernel are not
    /// supported directly, so this is false for them.
    fn prefers_original_encoding(
        &self,
        descriptor: &oi_kit_inference_checkpoint::lowering::WeightLoweringDescriptor,
    ) -> bool {
        matches!(
            descriptor.executable(),
            oi_kit_inference_checkpoint::LinearFormat::GgufIQuant { .. }
                | oi_kit_inference_checkpoint::LinearFormat::E4M3BlockFp8(_)
        ) && self.supports_direct(descriptor)
    }

    /// ROCm has no bounded quantizer, so no source is converted.
    fn supports_transform(
        &self,
        _: &oi_kit_inference_checkpoint::lowering::WeightLoweringDescriptor,
    ) -> bool {
        false
    }

    fn floating_state_dtype(
        &self,
        source: &oi_kit_inference_core::checkpoint::TensorDtype,
    ) -> Option<oi_kit_inference_core::preparation::StateStorageDtype> {
        use oi_kit_inference_core::{checkpoint::TensorDtype, preparation::StateStorageDtype};
        StateStorageDtype::from_floating_source(source, |packed| match packed {
            TensorDtype::Encoded(encoding) => Self::decodes_encoding(encoding),
            _ => false,
        })
        .filter(|&dtype| Self::supports_state_dtype(dtype))
    }

    fn supports_state_component(
        &self,
        shape: &[oi_kit_inference_core::cache::StateTensorDimension],
        dtype: oi_kit_inference_core::preparation::StateStorageDtype,
        placement: StateComponentPlacement,
    ) -> bool {
        use oi_kit_inference_core::cache::StateTensorDimension;
        Self::supports_state_placement(placement)
            && Self::supports_state_dtype(dtype)
            && shape.iter().all(|dimension| match dimension {
                StateTensorDimension::Fixed(size) => i32::try_from(size.get()).is_ok(),
                _ => true,
            })
    }
}

impl oi_kit_inference_core::ModelLoadingBackend for RocmContext {
    type LoadPlacement = std::convert::Infallible;
    type Binding = RocmPlacement;
    type LoadMechanisms = RocmPreparation;

    fn load_mechanisms(&self) -> RocmPreparation {
        RocmPreparation::new(self.placement())
    }

    fn bind_load_placement(
        &self,
        rank: Option<oi_kit_inference_core::ParallelRankTopology>,
        _: Option<Self::LoadPlacement>,
    ) -> Result<RocmPlacement, BackendFailure> {
        if rank.is_some() {
            return Err(BackendFailure::new(
                BackendFailureKind::Unsupported,
                std::io::Error::other("ROCm does not realize distributed placement"),
            ));
        }
        self.check_healthy()?;
        Ok(self.placement())
    }
}

impl oi_kit_inference_core::preparation::NativePreparation for RocmPreparation {
    /// Recipes run through the portable recipe executor, and no node this
    /// backend executes allocates more than the portable bound counts.
    fn recipe_materialization_workspace<
        C: oi_kit_inference_checkpoint::recipe::RecipeCatalog + ?Sized,
    >(
        &self,
        recipe: &oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
        source: &C,
    ) -> Result<u64, String> {
        oi_kit_inference_core::checkpoint_mechanisms::recipe_execution::conservative_workspace_bytes(
            recipe, source,
        )
    }

    fn input_score_attention_workspace(
        &self,
    ) -> Option<oi_kit_inference_core::attention::InputScoreAttentionMechanism> {
        Some(crate::attention::INPUT_SCORE_WORKSPACE)
    }

    /// Operations run eagerly on the session's stream, and a dropped
    /// temporary is reused by later allocations on that stream, so one
    /// layer's temporaries are released before the next layer's.
    fn preparation_capabilities(&self) -> oi_kit_inference_core::PreparationMechanismCapabilities {
        let mut facts = oi_kit_inference_core::PreparationMechanismCapabilities::new(true, true)
            .with_safetensors_quantization(false, false)
            .with_gguf_quantized_loading(true)
            .with_input_modalities(oi_kit_inference_core::InputModalities::TEXT)
            .with_replicated_text_facts(&self.facts(StateComponentPlacement::Device));
        facts.eager_layer_workspace = true;
        facts.gated_delta_scan = Some(
            oi_kit_inference_core::recurrent::GatedDeltaScanWorkspace::Chunked(
                crate::recurrent::SCAN,
            ),
        );
        facts
    }

    fn row_lookup_support(
        &self,
    ) -> Option<&dyn oi_kit_inference_core::preparation::rows::NativeRowLookupSupport> {
        Some(&crate::rows::RocmRowLookupSupport)
    }

    fn supports_grouped_operation(
        &self,
        requirement: oi_kit_inference_nn::GroupedOperationRequirement,
    ) -> bool {
        RocmNeuralBackend::grouped_operations().contains(&requirement)
    }

    fn replicated_text_support(
        &self,
    ) -> Option<&dyn oi_kit_inference_core::preparation::ReplicatedTextMechanismSupport> {
        Some(self)
    }

    /// Activation capture runs on the device; routing capture needs grouped
    /// selection, which ROCm types as unavailable.
    fn observation_mechanisms(&self) -> oi_kit_inference_core::ObservationMechanisms {
        oi_kit_inference_core::ObservationMechanisms {
            activation_tensors: true,
            routing_tensors: false,
            routed_unit_tensors: true,
            floating_to_f32: true,
        }
    }

    fn capture_capabilities(&self) -> oi_kit_inference_core::capture::CaptureCapabilities {
        crate::capture::capabilities()
    }

    fn processor_capabilities(&self) -> oi_kit_inference_core::media::MediaPrimitiveCapabilities {
        oi_kit_inference_core::media::MediaPrimitiveCapabilities::new([], [], [], [], 0)
    }

    /// Speculative execution on ROCm is not validated yet, so no mechanism
    /// is reported and the runtime does not route drafting here.
    fn speculative_capabilities(
        &self,
    ) -> oi_kit_inference_core::speculative::SpeculativeMechanismCapabilities {
        oi_kit_inference_core::speculative::SpeculativeMechanismCapabilities::new([])
    }

    fn communication_capabilities(
        &self,
    ) -> oi_kit_inference_core::communication::CommunicationCapabilities {
        oi_kit_inference_core::communication::CommunicationCapabilities::new([])
            .expect("empty communication capabilities")
    }
}
