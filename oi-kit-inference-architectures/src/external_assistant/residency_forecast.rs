use super::*;
use oi_kit_inference_core::residency::{
    ParameterConversionRetentionEligibility, ParameterConversionRetentionPolicy,
    ParameterConversionRetentionPolicyReport,
};
use oi_kit_inference_core::CapabilityError;
use oi_kit_inference_runtime::memory_estimation::{MemoryBytes, MemoryPlacementBytes};
use oi_kit_inference_runtime::{LayerWeightResidency, PreparationMechanismProvider};

impl PreparedCompatibleExternalAssistant {
    pub(super) fn residency_forecast(
        &self,
        mechanisms: &impl PreparationMechanismProvider,
        parameter_bytes: u64,
    ) -> Result<(MemoryPlacementBytes, MemoryPlacementBytes), CapabilityError> {
        match &self.preparation {
            DispatchedPreparedExternalAssistant::Gemma4(source) => {
                source.residency_forecast(mechanisms, parameter_bytes)
            }
            DispatchedPreparedExternalAssistant::Muse(source) => {
                source.residency_forecast(mechanisms, parameter_bytes)
            }
            DispatchedPreparedExternalAssistant::Inkling2(source) => {
                source.residency_forecast(mechanisms, parameter_bytes)
            }
        }
    }
}

impl<A: ExternalAssistantArchitecture> PreparedExternalAssistantSource<A> {
    fn residency_forecast(
        &self,
        mechanisms: &impl PreparationMechanismProvider,
        parameter_bytes: u64,
    ) -> Result<(MemoryPlacementBytes, MemoryPlacementBytes), CapabilityError> {
        let source = self.source.as_ref();
        let encoded = source.source_keys().iter().try_fold(0u64, |total, key| {
            let metadata = source
                .source_metadata(key)
                .map_err(|error| CapabilityError::Observation(error.to_string()))?;
            checked_add(total, metadata.encoded_byte_len)
        })?;
        let source_payload = match source.retained_payload_bytes_upper_bound() {
            Some(bytes) => MemoryBytes::estimated(0, bytes, "assistant checkpoint-source cache"),
            None => MemoryBytes::unknown("assistant checkpoint-source cache has no bound"),
        };
        let offload = self
            .residency
            .offload()
            .map_err(|error| CapabilityError::Observation(error.to_string()))?;
        let parameter_bytes = if self.residency.is_fully_resident() {
            MemoryBytes::exact(parameter_bytes)
        } else {
            let derived = A::derived_parameter_bytes(&self.module_config).ok_or(
                CapabilityError::ArithmeticOverflow {
                    operation: "assistant derived parameter payload",
                },
            )?;
            let full_payload = self
                .parameter_units
                .iter()
                .try_fold(derived, |total, unit| {
                    checked_add(total, unit.parameter_bytes())
                })?;
            MemoryBytes::estimated(
                parameter_bytes,
                offload
                    .device_budget_bytes()
                    .map_or(full_payload, |budget| budget.min(full_payload))
                    .max(parameter_bytes),
                "assistant parameter acquisition window and device cache",
            )
        };
        let host_cache = match self.residency {
            LayerWeightResidency::FullyResident => MemoryBytes::exact(0),
            LayerWeightResidency::LayerwiseHost(_) | LayerWeightResidency::DenseDiskStream(_) =>
                match offload.host_budget_bytes() {
                    Some(bytes) => MemoryBytes::estimated(0, bytes, "assistant offloaded parameter backing"),
                    None => MemoryBytes::unknown("assistant host cache has no configured ceiling or cold native capacity bound"),
                },
            _ => MemoryBytes::unknown("assistant host parameter placement has no cold bound"),
        };
        let conversions = if self.execution_layout.is_some() && self.residency.is_fully_resident() {
            let policy = ParameterConversionRetentionPolicyReport::resolve(
                self.conversion_retention,
                ParameterConversionRetentionEligibility::Eligible,
            );
            match policy.effective {
                ParameterConversionRetentionPolicy::Disabled => MemoryBytes::exact(0),
                ParameterConversionRetentionPolicy::Bounded { max_bytes }
                | ParameterConversionRetentionPolicy::PrecomputeLayouts { max_bytes } => {
                    MemoryBytes::estimated(0, max_bytes, "assistant parameter conversion retention")
                }
                ParameterConversionRetentionPolicy::Unlimited => {
                    MemoryBytes::unknown("assistant parameter conversion retention is unlimited")
                }
            }
        } else {
            MemoryBytes::exact(0)
        };
        let idle = MemoryPlacementBytes {
            host: source_payload.add(&host_cache)?,
            execution: parameter_bytes.add(&conversions)?,
            shared_allowance: MemoryBytes::exact(0),
        };
        let mut loading = idle.clone();
        loading.host = loading.host.add(&MemoryBytes::estimated(
            0,
            encoded,
            "assistant encoded checkpoint payload touched during loading",
        ))?;
        // The bind can retain several outputs at once, including source and
        // destination representations during a transformation. Sum the exact
        // task recipe bounds to cover both resident and grouped acquisition.
        loading.shared_allowance = match self.recipe_workspace(mechanisms) {
            Ok(bytes) => MemoryBytes::estimated(
                0,
                bytes,
                "assistant native recipe and transformation buffers",
            ),
            Err(error) => MemoryBytes::unknown(error),
        };
        Ok((loading, idle))
    }

    fn recipe_workspace(
        &self,
        mechanisms: &impl PreparationMechanismProvider,
    ) -> Result<u64, String> {
        let source = self.source.as_ref();
        self.tasks
            .iter()
            .flat_map(|task| {
                std::iter::once(task).chain(
                    task.output_companions()
                        .iter()
                        .filter_map(|companion| companion.materialization_task()),
                )
            })
            .try_fold(source.preparation_working_set_bytes(), |total, task| {
                let recipe = oi_kit_inference_runtime::placed_source_recipe(
                    &task.source_recipe().map_err(|error| error.to_string())?,
                    task.name(),
                    source,
                    self.parameter_layout.as_ref(),
                    false,
                )?;
                let workspace = mechanisms.recipe_materialization_workspace(&recipe, source)?;
                let output = if task.lowering().transforms_payload() {
                    recipe
                        .infer(source)
                        .map_err(|error| error.to_string())?
                        .byte_len()
                } else {
                    0
                };
                checked_add(total, workspace)
                    .and_then(|total| checked_add(total, output))
                    .map_err(|error| error.to_string())
            })
    }
}

fn checked_add(left: u64, right: u64) -> Result<u64, CapabilityError> {
    left.checked_add(right)
        .ok_or(CapabilityError::ArithmeticOverflow {
            operation: "assistant cold residency forecast",
        })
}
