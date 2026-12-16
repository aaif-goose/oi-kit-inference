use super::*;

/// Native rank and world placement retained during cold loading.
#[derive(Debug, Clone, Copy)]
pub struct MlxModelPlacement {
    pub(crate) rank_context: Option<crate::backend::MlxRankContext>,
    pub(crate) world_backend: Option<safemlx::distributed::Backend>,
}

impl MlxModelPlacement {
    pub(crate) const fn direct(rank_context: Option<crate::backend::MlxRankContext>) -> Self {
        Self {
            rank_context,
            world_backend: None,
        }
    }
}

/// Validates the exact rank assignment without inspecting the model request.
pub(crate) fn direct_rank(
    topology: Option<oi_kit_inference_core::ParallelRankTopology>,
    device: Option<crate::backend::DeviceAssignment>,
) -> Result<Option<crate::backend::MlxRankContext>, Error> {
    if !cfg!(feature = "distributed") && topology.is_some() {
        return Err(Error::DistributedModelExecutionDisabled);
    }
    match (topology, device) {
        (Some(topology), Some(device)) => crate::backend::MlxRankContext::new(
            topology.world_size(),
            topology.global_rank(),
            device,
        )
        .map(Some),
        (None, None) => Ok(None),
        (Some(_), None) => Err(Error::Parallel(
            "parallel execution has no MLX device assignment".into(),
        )),
        (None, Some(_)) => Err(Error::Parallel(
            "MLX device assignment requires a parallel topology".into(),
        )),
    }
}

/// Side-effect-free MLX facts for portable preparation selection.
#[derive(Default)]
pub struct MlxPreparationMechanisms {
    text: super::super::replicated_text::MlxReplicatedTextSupport,
}

impl MlxPreparationMechanisms {
    pub(crate) fn for_metal(metal: bool) -> Self {
        Self {
            text: super::super::replicated_text::MlxReplicatedTextSupport { metal },
        }
    }
}

impl oi_kit_inference_core::preparation::NativePreparation for MlxPreparationMechanisms {
    fn row_lookup_support(
        &self,
    ) -> Option<&dyn oi_kit_inference_core::preparation::rows::NativeRowLookupSupport> {
        Some(&crate::backend::runtime::residency::parameter_bank::MlxRowLookupSupport)
    }

    fn input_score_attention_workspace(
        &self,
    ) -> Option<oi_kit_inference_core::attention::InputScoreAttentionMechanism> {
        Some(crate::backend::nn::attention::input_score_workspace(
            self.text.metal,
        ))
    }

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

    fn resident_recipe_staging<C: oi_kit_inference_checkpoint::recipe::RecipeCatalog + ?Sized>(
        &self,
        recipe: &oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
        source: &C,
    ) -> Result<u64, String> {
        // A whole, unmodified file input fills an MLX array directly or
        // transfers ownership of a GGUF host buffer. The destination is
        // already charged. CUDA and derived inputs retain the general bound.
        if !cfg!(feature = "cuda")
            && matches!(
                recipe,
                oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe::Source {
                    selection: oi_kit_inference_checkpoint::store::TensorSelection::Full,
                    ..
                }
            )
        {
            return Ok(recipe
                .infer(source)
                .map_err(|error| error.to_string())?
                .byte_len());
        }
        self.recipe_materialization_workspace(recipe, source)
    }

    /// Additional serial checkpoint preparation scratch (e.g. tiled layout conversion).
    fn checkpoint_tile_workspace(&self) -> u64 {
        crate::backend::runtime::checkpoint::recipe::TRANSPOSE_WORKSPACE_BYTES
    }

    fn observation_mechanisms(&self) -> oi_kit_inference_core::ObservationMechanisms {
        oi_kit_inference_core::ObservationMechanisms {
            activation_tensors: cfg!(feature = "tensor-capture"),
            routing_tensors: cfg!(feature = "tensor-capture"),
            routed_unit_tensors: cfg!(feature = "tensor-capture"),
            floating_to_f32: cfg!(feature = "tensor-capture"),
        }
    }

    fn capture_capabilities(&self) -> oi_kit_inference_core::capture::CaptureCapabilities {
        super::super::session::capture_capabilities()
    }

    fn preparation_capabilities(&self) -> oi_kit_inference_core::PreparationMechanismCapabilities {
        let mut facts = super::super::structural::preparation_mechanism_capabilities();
        // Gathered fallback rows complete individually. The fused prefill kernel
        // reads indexed history directly without materializing gathered rows.
        facts.serial_indexed_rows = true;
        facts.shares_affine_gather_companions = true;
        facts.preserves_attention_operand_precision =
            self.text.metal && cfg!(all(feature = "metal", not(feature = "cuda")));
        if self.text.metal && cfg!(all(feature = "metal", not(feature = "cuda"))) {
            facts.bf16_expert_panel = Some(crate::backend::nn::matrix::BF16_EXPERT_PANEL);
            facts.indexed_expert_reduction =
                Some(crate::backend::nn::grouped::INDEXED_EXPERT_REDUCTION);
        }
        use oi_kit_inference_core::recurrent::GatedDeltaScanWorkspace;
        facts.gated_delta_scan = Some(if self.text.metal && !cfg!(feature = "cuda") {
            GatedDeltaScanWorkspace::Chunked(crate::backend::nn::gated_delta::CHUNKED_SCAN)
        } else {
            GatedDeltaScanWorkspace::LazySteps
        });
        facts
    }

    fn supports_grouped_operation(
        &self,
        requirement: oi_kit_inference_nn::GroupedOperationRequirement,
    ) -> bool {
        super::super::replicated_text::GROUPED_OPERATION_CAPABILITIES.contains(&requirement)
    }

    fn replicated_text_support(
        &self,
    ) -> Option<&dyn oi_kit_inference_core::preparation::ReplicatedTextMechanismSupport> {
        Some(&self.text)
    }

    fn processor_capabilities(&self) -> oi_kit_inference_core::media::MediaPrimitiveCapabilities {
        super::super::processor::capabilities()
    }

    fn speculative_capabilities(
        &self,
    ) -> oi_kit_inference_core::speculative::SpeculativeMechanismCapabilities {
        super::super::speculative::speculative_mechanism_capabilities()
    }

    fn communication_capabilities(
        &self,
    ) -> oi_kit_inference_core::communication::CommunicationCapabilities {
        crate::backend::runtime::distributed::topology::mlx_communication_capabilities()
    }

    fn sampled_token_exchange_requirements(
        &self,
        members: usize,
    ) -> Result<
        Vec<oi_kit_inference_core::communication::CommunicationOperationRequirement>,
        oi_kit_inference_core::communication::CommunicationManifestError,
    > {
        Ok(vec![
            oi_kit_inference_core::backend::sampled_token_exchange_requirement(members)?,
        ])
    }
}
