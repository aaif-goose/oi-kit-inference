use super::*;
use oi_kit_inference_core::cache::StateTensorDimension;
use oi_kit_inference_core::preparation::StateComponentPlacement;
use oi_kit_inference_core::preparation::{
    BackendMechanismFacts, ReplicatedTextMechanismSupport, StateLifecycleCapabilities,
    StateStorageDtype,
};

pub(crate) const GROUPED_OPERATION_CAPABILITIES: [GroupedOperationRequirement; 5] = [
    GroupedOperationRequirement::Linear,
    GroupedOperationRequirement::GatedProduct,
    GroupedOperationRequirement::GatedProductTensorParallelPartial,
    GroupedOperationRequirement::Relu2,
    GroupedOperationRequirement::Relu2TensorParallelPartial,
];

/// Exact, side-effect-free MLX mechanism facts.
#[derive(Default)]
pub(crate) struct MlxReplicatedTextSupport {
    pub(crate) metal: bool,
}

impl ReplicatedTextMechanismSupport for MlxReplicatedTextSupport {
    fn facts(&self, _: StateComponentPlacement) -> BackendMechanismFacts {
        BackendMechanismFacts::new(
            MlxNeuralBackend::OPERATOR_CAPABILITIES,
            [
                WeightResidencyMechanism::Resident,
                WeightResidencyMechanism::Windowed,
                WeightResidencyMechanism::DiskStreamed,
            ],
            StateLifecycleCapabilities::new()
                .with_transactions(true, true)
                .with_reset(true)
                .with_prompt_cache(true)
                .with_observation_retention(true),
        )
        .with_session(oi_kit_inference_core::SessionCapabilities::new(
            true, true, true,
        ))
        .with_grouped_operations(GROUPED_OPERATION_CAPABILITIES)
        .with_indexed_movement(true)
        .with_addressable_storage(
            oi_kit_inference_core::preparation::rows::NativeRowLookupSupport::row_storage(
                &crate::backend::runtime::residency::parameter_bank::MlxRowLookupSupport,
            ),
        )
        .with_prompt_cache(true)
        .with_exact_completion(true)
        .with_chunked_prefill(true)
    }

    fn supports_direct(&self, descriptor: &WeightLoweringDescriptor) -> bool {
        supports_direct(descriptor)
    }

    fn prefers_original_encoding(&self, descriptor: &WeightLoweringDescriptor) -> bool {
        use oi_kit_inference_checkpoint::{BlockFp8Format, BlockFp8ScaleEncoding, LinearFormat};
        if matches!(
            descriptor.executable(),
            LinearFormat::NvFp4
                | LinearFormat::E4M3BlockFp8(BlockFp8Format {
                    block_rows: 1,
                    block_columns: 32,
                    scale_encoding: BlockFp8ScaleEncoding::FloatingPoint
                })
        ) {
            return cfg!(all(feature = "metal", not(feature = "cuda")))
                && self.metal
                && descriptor.has_valid_direct_geometry()
                && matches!(descriptor.logical_shape(), [_, rows, columns]
                    if rows.is_multiple_of(4) && columns.is_multiple_of(32));
        }
        let packed_matrix_or_bank = matches!(descriptor.logical_shape(), [_, _] | [_, _, _]);
        !cfg!(feature = "cuda")
            && packed_matrix_or_bank
            && matches!(
                descriptor.executable(),
                oi_kit_inference_checkpoint::LinearFormat::GgufIQuant {
                    ggml_type,
                    endian: oi_kit_inference_gguf::Endian::Little,
                } if matches!(ggml_type,
                    oi_kit_inference_gguf::GgmlType::Q2K
                    | oi_kit_inference_gguf::GgmlType::Q3K
                    | oi_kit_inference_gguf::GgmlType::Q4_0
                    | oi_kit_inference_gguf::GgmlType::Q4_1
                    | oi_kit_inference_gguf::GgmlType::Q5_0)
                    || (descriptor.logical_shape().len() == 2
                        && ggml_type != oi_kit_inference_gguf::GgmlType::NvFp4
                        && crate::native_quantization::uses_packed_dot(ggml_type))
            )
    }

    fn supports_transform(&self, descriptor: &WeightLoweringDescriptor) -> bool {
        cfg!(target_endian = "little") && descriptor.supports_word_transform()
    }

    fn floating_state_dtype(
        &self,
        source: &oi_kit_inference_core::checkpoint::TensorDtype,
    ) -> Option<StateStorageDtype> {
        StateStorageDtype::from_floating_source(source, |_| true)
    }

    fn supports_state_component(
        &self,
        _shape: &[StateTensorDimension],
        _storage_dtype: StateStorageDtype,
        placement: StateComponentPlacement,
    ) -> bool {
        matches!(
            placement,
            StateComponentPlacement::Device | StateComponentPlacement::Paged
        )
    }
}
