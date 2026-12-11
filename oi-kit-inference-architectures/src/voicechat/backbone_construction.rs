//! Exact retained binding plans for the ordinary Nemotron runtime.

use oi_kit_inference_core::residency::ParameterConversionRetentionEligibility;
use oi_kit_inference_core::ParallelRankTopology;
use oi_kit_inference_nn::{AttentionCache, DistributedNeuralBackend, GroupedNeuralBackend, Tensor};
use oi_kit_inference_runtime::{
    ComponentDefinition, LayerRuntimeState, LayerWeightResidency, LocalComponentPolicy,
    PreparedComponent, PreparedLocalComponent, RuntimeStateComponents,
};

use super::*;

/// A construction failure returns no partially loaded runtime.
#[derive(Debug, thiserror::Error)]
pub enum BackboneConstructionError {
    /// Retained preparation does not describe the requested target.
    #[error(transparent)]
    Preparation(#[from] BackbonePreparationError),
    /// Ordinary Nemotron module or runtime construction failed.
    #[error(transparent)]
    Architecture(#[from] oi_kit_inference_nn::Error),
}

impl PreparedBackboneParameters {
    /// Prepares exact target resources from the source-free Nemotron declaration.
    /// No native module, tensor, device or checkpoint payload is required.
    pub fn prepare_bindings(
        &self,
    ) -> Result<PreparedComponent<Arc<ComponentDefinition>>, BackbonePreparationError> {
        PreparedComponent::prepare(
            "voicechat/backbone/target",
            Arc::clone(self.declaration.definition()),
            self.source.clone(),
            |member| {
                self.parameters
                    .get(member.target())
                    .map(|parameter| parameter.recipe.clone())
                    .ok_or_else(|| {
                        BackbonePreparationError::Configuration(format!(
                            "missing backbone parameter {}",
                            member.target()
                        ))
                    })
            },
        )
    }

    /// Constructs the local backbone from retained resources and the admitted residency.
    pub fn prepare_local<B, S>(
        &self,
        residency: LayerWeightResidency,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<PreparedLocalComponent<nemotron_h::LayeredModel<B>>, BackboneConstructionError>
    where
        B: GroupedNeuralBackend + DistributedNeuralBackend,
        S: LayerRuntimeState<B>,
        S::LayerState: AttentionCache<B::Tensor> + RuntimeStateComponents<B>,
    {
        let prepared = self.prepare_bindings()?;
        let model = nemotron_h::CompleteNemotronKernel::<B>::from_declaration(
            Arc::clone(&self.declaration),
            context,
        )?;
        finish_preparation::<B, S>(model, prepared, residency, context)
    }

    /// Selects exact tensor-rank sources and recurrent state before native allocation.
    pub(crate) fn tensor_parallel_bindings(
        &self,
        rank: ParallelRankTopology,
    ) -> Result<
        (
            PreparedComponent<Arc<ComponentDefinition>>,
            nemotron_h::LocalGeometry,
        ),
        BackbonePreparationError,
    > {
        let prepared = self.prepare_bindings()?;
        let layout = prepared.tensor_parallel_layout(rank)?;
        let geometry = nemotron_h::local_geometry(&self.declaration, &layout)
            .map_err(|error| BackbonePreparationError::Configuration(error.to_string()))?;
        let prepared = prepared
            .select(&layout)?
            .select_state_layout(geometry.state_layout())
            .map_err(|error| BackbonePreparationError::Configuration(error.to_string()))?;
        Ok((prepared, geometry))
    }

    /// Constructs the rank-local Nemotron backbone used by the shared collective traversal.
    pub fn prepare_tensor_parallel<B, S>(
        &self,
        rank: ParallelRankTopology,
        residency: LayerWeightResidency,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<PreparedLocalComponent<nemotron_h::LayeredModel<B>>, BackboneConstructionError>
    where
        B: GroupedNeuralBackend + DistributedNeuralBackend,
        S: LayerRuntimeState<B>,
        S::LayerState: AttentionCache<B::Tensor> + RuntimeStateComponents<B>,
    {
        let (prepared, geometry) = self.tensor_parallel_bindings(rank)?;
        let model = nemotron_h::CompleteNemotronKernel::<B>::from_selected_declaration(
            Arc::clone(&self.declaration),
            Arc::clone(prepared.declaration()),
            Some(geometry),
            context,
        )?;
        finish_preparation::<B, S>(model, prepared, residency, context)
    }
}

fn finish_preparation<B, S>(
    model: nemotron_h::LayeredModel<B>,
    prepared: PreparedComponent<Arc<ComponentDefinition>>,
    residency: LayerWeightResidency,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<PreparedLocalComponent<nemotron_h::LayeredModel<B>>, BackboneConstructionError>
where
    B: GroupedNeuralBackend + DistributedNeuralBackend,
    S: LayerRuntimeState<B>,
    S::LayerState: AttentionCache<B::Tensor> + RuntimeStateComponents<B>,
{
    let prepared = prepared.with_storage_preferences::<B, S, _>(&model, context)?;
    Ok(PreparedLocalComponent::new(
        model,
        prepared,
        LocalComponentPolicy {
            residency,
            state: None,
            conversion_retention: None,
            conversion_eligibility: ParameterConversionRetentionEligibility::Eligible,
        },
    )?)
}
