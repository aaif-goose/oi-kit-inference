//! Native resources supplied to the portable model binding route.

use oi_kit_inference_core::{
    backend::local_text::NoTextTransport,
    checkpoint_mechanisms::{
        CheckpointEncodingMaterializer, ModelBindingResources, TextBindingContext,
        TextBindingResources,
    },
    preparation::{
        rows::{NativeRoutedStorage, NativeRowLookupSupport, RowDecodeBinding},
        NativePreparation, ReplicatedTextMechanismSupport,
    },
    BackendFailure, ObservationMechanisms,
};
use oi_kit_inference_nn::{tensor_movement::IndexedMovement, TensorElementType};

use crate::{
    prediction::RocmPredictionMaterializer,
    rows::{RocmRowDecoder, RocmRowLookupSupport},
    text::RocmPreparation,
    RocmCacheStorage, RocmContext, RocmNeuralBackend, RocmPlacement, RocmTensor, RocmTextValues,
    RocmWeightResidency,
};

impl ModelBindingResources for RocmContext {
    type Placement = RocmPlacement;
    type CommunicationSetup<'a> = NoTextTransport;
    type Communication = NoTextTransport;
    type TextValues = RocmTextValues;
    type Target = Self;
    type BindingError = BackendFailure;

    fn has_native_rank(_: &RocmPlacement) -> bool {
        false
    }

    fn open_communication_setup(
        &self,
        _: &RocmPlacement,
    ) -> Result<NoTextTransport, BackendFailure> {
        Err(BackendFailure::unsupported(
            "local text placement has no communication setup",
        ))
    }

    fn realize_model_communication(
        &self,
        _: oi_kit_inference_core::communication::WorldCommunicationBinding<NoTextTransport>,
    ) -> Result<NoTextTransport, BackendFailure> {
        Err(BackendFailure::unsupported(
            "local text placement has no communication world",
        ))
    }

    fn bound_communication_manifest(
        value: &NoTextTransport,
    ) -> &oi_kit_inference_core::communication::CommunicationManifest {
        match *value {}
    }

    fn reclaim_retired_bindings(&self) {
        crate::retirement::reclaim();
        self.device().poll_retired();
    }

    fn open_binding_target(
        &self,
        placement: &RocmPlacement,
        _: Option<&NoTextTransport>,
    ) -> Result<Self, BackendFailure> {
        if self.placement() != *placement {
            return Err(BackendFailure::invalid_input(
                "ROCm context differs from the selected placement",
            ));
        }
        self.check_healthy()?;
        Ok(self.clone())
    }

    fn floating_state_element(
        &self,
        source: &oi_kit_inference_core::checkpoint::TensorDtype,
    ) -> Option<TensorElementType> {
        ReplicatedTextMechanismSupport::floating_state_dtype(
            &RocmPreparation::new(self.placement()),
            source,
        )
        .map(oi_kit_inference_core::preparation::StateStorageDtype::element_type)
    }

    fn observation_mechanisms(&self) -> ObservationMechanisms {
        RocmPreparation::new(self.placement()).observation_mechanisms()
    }

    fn capture_capabilities(&self) -> oi_kit_inference_core::capture::CaptureCapabilities {
        RocmPreparation::new(self.placement()).capture_capabilities()
    }

    /// Waits for the binding's work (the contract settles it).
    fn finish_binding(&self) -> Result<(), BackendFailure> {
        self.submit(std::iter::empty()).and_then(|completion| {
            oi_kit_inference_core::Completion::wait(&completion).map_err(crate::into_failure)
        })
    }
}

impl TextBindingResources for RocmContext {
    type Neural = RocmNeuralBackend;
    type CacheStorage = RocmCacheStorage;
    type PredictionMaterializer = RocmPredictionMaterializer;
    type RankPlacement = oi_kit_inference_core::checkpoint_mechanisms::LocalTextPlacement;
}

impl<'a> TextBindingContext<'a> for RocmContext {
    type TextResources = Self;

    fn text_execution(&'a self) -> &'a Self {
        self
    }

    fn text_weights(&'a self) -> &'a Self {
        self
    }

    fn text_resources(&'a self) -> Self {
        self.clone()
    }
}

impl CheckpointEncodingMaterializer for RocmContext {
    type Parameters = RocmNeuralBackend;

    fn lower_mxfp4(
        &self,
        recipe: oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
        source: &dyn oi_kit_inference_checkpoint::store::CheckpointSource,
    ) -> Result<oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe, BackendFailure> {
        use oi_kit_inference_core::checkpoint_mechanisms::ExactParameterMaterializer;
        RocmNeuralBackend::lower_mxfp4(recipe, source)
    }

    fn weights_quantizer(
        &self,
    ) -> Result<
        Box<
            dyn oi_kit_inference_core::checkpoint_mechanisms::bounded_quantization::BoundedQuantizationBackend
                + '_,
        >,
        BackendFailure,
    >{
        use oi_kit_inference_core::checkpoint_mechanisms::ExactParameterMaterializer;
        RocmNeuralBackend::quantizer(self)
    }
}

impl RowDecodeBinding<RocmNeuralBackend, RocmWeightResidency, RocmRowDecoder> for RocmContext {
    type ParameterReads = Self;

    fn support(&self) -> impl NativeRowLookupSupport {
        RocmRowLookupSupport
    }

    fn parameter_reads(&self) -> Self {
        self.clone()
    }

    fn decoder(
        &self,
        scale: Option<(oi_kit_inference_checkpoint::recipe::RecipeDtype, RocmTensor)>,
    ) -> Result<RocmRowDecoder, BackendFailure> {
        RocmRowDecoder::new(scale)
    }
}

/// Grouped index movement. Grouped operators are typed unavailable on ROCm,
/// so every operation refuses.
#[derive(Debug)]
pub struct RocmIndexedMovement;

fn grouped_unavailable() -> BackendFailure {
    BackendFailure::unsupported("ROCm grouped operators are not available yet")
}

impl IndexedMovement<RocmNeuralBackend> for RocmIndexedMovement {
    type Error = BackendFailure;

    fn index_demands(
        &mut self,
        _: &RocmTensor,
        _: usize,
        _: &RocmContext,
    ) -> Result<Vec<(usize, u64)>, BackendFailure> {
        Err(grouped_unavailable())
    }

    fn remap_indices(
        &mut self,
        _: &RocmTensor,
        _: &[(usize, usize)],
        _: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        Err(grouped_unavailable())
    }

    fn select_rows(
        &mut self,
        _: &RocmTensor,
        _: usize,
        _: usize,
        _: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        Err(grouped_unavailable())
    }

    fn concatenate_rows(
        &mut self,
        _: &[RocmTensor],
        _: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        Err(grouped_unavailable())
    }
}

impl NativeRoutedStorage<RocmNeuralBackend> for RocmContext {
    type Movement = RocmIndexedMovement;
    type Decoder = RocmRowDecoder;
    type RowBinding = Self;
    type StorageError = BackendFailure;
    type BankParameters = RocmNeuralBackend;
    type BankMechanisms = RocmWeightResidency;

    fn row_lookup_support(&self) -> impl NativeRowLookupSupport {
        RocmRowLookupSupport
    }

    fn bank_residency_context(&self) -> Self {
        self.clone()
    }

    fn bank_materializer(
        &self,
    ) -> impl CheckpointEncodingMaterializer<Parameters = RocmNeuralBackend> {
        self.clone()
    }

    fn indexed_movement(&self) -> RocmIndexedMovement {
        RocmIndexedMovement
    }

    fn row_binding(&self) -> Self {
        self.clone()
    }
}
