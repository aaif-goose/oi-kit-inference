//! Request memory projection shared by automatic loading and cold forecasts.
use crate::ModelInspectionOutcome;
use oi_kit_inference_core::{
    CapabilityError, DevicePlan, HardwareMemorySemantics, HardwareProfile, InputTokenCount,
    Observed,
};
use oi_kit_inference_runtime::{
    memory_estimation::*,
    memory_forecast::{ForecastCalibration, GenerationForecastError},
    BackendInspection, LayerWeightResidency,
};

/// Physical capacities used by the selected backend.
#[derive(Debug, Clone)]
pub enum GenerationMemoryPlacement {
    /// Host and device allocations consume one shared physical capacity.
    Unified,
    /// Execution is entirely in host memory.
    Host,
    /// Physical capacity relationship is unavailable; fit remains indeterminate.
    Unknown,
    /// Host and the named execution device have distinct capacities.
    Separate {
        /// Stable device label.
        device: String,
    },
}

/// Request geometry and explicitly supplied backend estimation assumptions.
#[derive(Debug, Clone)]
pub struct GenerationMemoryOptions {
    /// Exact text and prepared-media position count.
    pub input: InputTokenCount,
    /// Output allowance; `None` uses a labeled forecast horizon.
    pub max_output_tokens: Option<u64>,
    /// Horizon used only when output length is unspecified.
    pub forecast_output_tokens: u64,
    /// Concurrent sequences in this request.
    pub batch_size: u64,
    /// Maximum positions submitted by one prefill invocation.
    pub prefill_chunk_tokens: u64,
    /// Legacy hint, ignored: cold selection now determines prefix support.
    #[deprecated(
        note = "cold prefix support is derived from SelectedPreparation::prefill_chunking_support"
    )]
    pub chunked_prefill_supported: bool,
    /// Physical backing relationship reported by the backend.
    pub placement: GenerationMemoryPlacement,
    /// Selected attention mechanism or an explicit conservative assumption.
    pub attention: AttentionWorkspace,
    /// Simultaneously retained activation workspaces, including lazy graph overlap.
    pub workspace_overlap: WorkspaceOverlap,
    /// Cache-update mechanism or an explicit conservative assumption.
    pub cache_update: CacheUpdateWorkspace,
    /// Actual prefill output contract.
    pub logits: LogitsWorkspace,
    /// Native allocator, graph and driver overhead allowance.
    pub backend_overhead: MemoryBytes,
    /// Execution-domain capacity and uncertainty reserve.
    pub budget: MemoryBudget,
    /// Host capacity, used only for separate host/device memory.
    pub host_budget: MemoryBudget,
    /// Already-resident bytes included in this forecast's execution-domain costs.
    /// Leave zero for a model that has not been loaded. On unified memory count
    /// host/device parameter backing once: host + device - known shared bytes,
    /// or `max(host, device)` when overlap is unknown. Use
    /// [`static_parameter_placement`]'s lower end, not RSS or global allocator
    /// counters. For separate host/device domains this field applies only to
    /// the device; use explicit domain plans or a loaded-model forecast for
    /// independently resident host bytes. This reduces additional-memory demand
    /// against observed availability, never the total application-budget demand.
    pub already_resident_bytes: u64,
    /// Additional retained prepared input, excluding token IDs counted below.
    pub retained_input: MemoryBytes,
}

impl GenerationMemoryOptions {
    /// Derives physical placement and point-in-time availability from an exact
    /// backend/device observation. This pure constructor performs no discovery.
    ///
    /// `host_execution` is a backend-supplied fact about the selected device;
    /// opaque device identifiers and family names are not interpreted here.
    /// Missing capacity stays unknown, including when installed capacity is
    /// known. Application limits/reserves remain unset and overhead remains
    /// unknown. An absent or unavailable backend/device is a typed error.
    pub fn for_hardware_device(
        input: InputTokenCount,
        hardware: &HardwareProfile,
        device: &DevicePlan,
        host_execution: bool,
    ) -> Result<Self, CapabilityError> {
        let backend = hardware
            .backends
            .iter()
            .find(|backend| &backend.backend == device.backend() && backend.available)
            .ok_or_else(|| CapabilityError::InvalidConfiguration {
                field: "hardware.backend",
                detail: format!(
                    "selected backend {} is absent or unavailable",
                    device.backend()
                ),
            })?;
        let selected = backend
            .devices
            .iter()
            .find(|candidate| candidate.id == device.device())
            .ok_or_else(|| CapabilityError::InvalidConfiguration {
                field: "hardware.device",
                detail: format!(
                    "device {} was not discovered for backend {}",
                    device.device(),
                    device.backend()
                ),
            })?;
        let placement = if host_execution {
            GenerationMemoryPlacement::Host
        } else {
            match hardware.physical_memory_semantics {
                HardwareMemorySemantics::Unified => GenerationMemoryPlacement::Unified,
                HardwareMemorySemantics::SeparateTiers => GenerationMemoryPlacement::Separate {
                    device: selected.id.clone(),
                },
                HardwareMemorySemantics::Unknown => GenerationMemoryPlacement::Unknown,
            }
        };
        let available = match placement {
            GenerationMemoryPlacement::Host | GenerationMemoryPlacement::Unified => {
                hardware.available_memory_bytes.value().copied()
            }
            GenerationMemoryPlacement::Separate { .. } => {
                selected.available_memory_bytes.value().copied()
            }
            GenerationMemoryPlacement::Unknown => None,
        };
        let mut options = Self::new(input, placement);
        options.budget.available_bytes = available;
        options.host_budget.available_bytes = hardware.available_memory_bytes.value().copied();
        Ok(options)
    }

    /// Creates an estimate with explicit unknown backend mechanisms and overhead.
    /// `Self::for_hardware_device` derives placement and available capacities
    /// from supplied observations. `Self::for_backend_device` also observes
    /// the selected backend and samples allocator overhead.
    #[allow(deprecated)]
    pub fn new(input: InputTokenCount, placement: GenerationMemoryPlacement) -> Self {
        Self {
            input,
            max_output_tokens: None,
            forecast_output_tokens: 256,
            batch_size: 1,
            prefill_chunk_tokens: 512,
            chunked_prefill_supported: false,
            placement,
            attention: AttentionWorkspace::Unknown,
            workspace_overlap: WorkspaceOverlap {
                upper_live_copies: None,
                live_layer_scratch_percent: None,
                detail: "backend lazy activation overlap has not been calibrated".into(),
            },
            cache_update: CacheUpdateWorkspace::Unknown,
            logits: LogitsWorkspace::EveryPosition,
            backend_overhead: MemoryBytes::unknown(
                "backend allocator and graph overhead has not been calibrated",
            ),
            budget: MemoryBudget::default(),
            host_budget: MemoryBudget::default(),
            already_resident_bytes: 0,
            retained_input: MemoryBytes::exact(0),
        }
    }
}

fn add(a: u64, b: u64) -> Result<u64, CapabilityError> {
    a.checked_add(b).ok_or(CapabilityError::ArithmeticOverflow {
        operation: "cold memory projection",
    })
}
fn mul(a: u64, b: u64) -> Result<u64, CapabilityError> {
    a.checked_mul(b).ok_or(CapabilityError::ArithmeticOverflow {
        operation: "cold memory projection",
    })
}
fn observed_bytes(value: &Observed<u64>) -> MemoryBytes {
    match value {
        Observed::Available { value, .. } => MemoryBytes::exact(*value),
        Observed::Unavailable { reason } | Observed::Unsupported { reason } => {
            MemoryBytes::unknown(reason)
        }
    }
}

impl GenerationMemoryPlacement {
    pub(crate) fn execution_domain(&self) -> MemoryDomain {
        match self {
            GenerationMemoryPlacement::Separate { device } => MemoryDomain::Device(device.clone()),
            GenerationMemoryPlacement::Host => MemoryDomain::Host,
            _ => MemoryDomain::Unified,
        }
    }
}

/// Physical parameter destinations and loading buffers, independent of generation geometry.
pub(crate) struct ColdParameterMemory {
    host_parameters: MemoryBytes,
    resident_parameters: MemoryBytes,
    loading: MemoryPlacementBytes,
    independent_cache_unmodeled: bool,
}

impl ColdParameterMemory {
    pub(crate) fn loading_peak(
        &self,
        domain: &MemoryDomain,
        executes: bool,
    ) -> Result<MemoryBytes, CapabilityError> {
        let mut bytes = self.loading.pool(domain, executes)?;
        if !matches!(domain, MemoryDomain::Device(_)) {
            // Host destinations can share execution backing on one physical pool.
            bytes.lower_bytes = bytes.lower_bytes.max(self.host_parameters.lower_bytes);
        }
        Ok(bytes)
    }

    pub(crate) fn from_inspection(
        inspection: &ModelInspectionOutcome,
    ) -> Result<Self, CapabilityError> {
        let selected = selected_for_memory(inspection)?;
        Self::from_selection(selected.preparation(), &inspection.report().resources)
    }

    fn from_selection(
        selected: &crate::SelectedPreparation,
        resources: &oi_kit_inference_core::ModelResourceProfile,
    ) -> Result<Self, CapabilityError> {
        let execution = selected.execution();
        let text = execution.text_realization();
        let partitioned = execution.parallel_topology().is_some();
        let total = if partitioned {
            resources
                .selected_rank
                .value()
                .map(|rank| rank.materialized_parameter_bytes)
        } else {
            resources.materialized_parameter_bytes.value().copied()
        };
        let independent =
            execution
                .routed_realization()
                .and_then(|routed| match routed.bank_residency() {
                    oi_kit_inference_runtime::ParameterBankResidency::IndependentCache(cache)
                        if !partitioned =>
                    {
                        Some((routed, cache))
                    }
                    _ => None,
                });
        let cache = independent.map(|(_, cache)| cache);
        let cached_experts = independent
            .map(|(routed, _)| {
                routed
                    .banks()
                    .values()
                    .flat_map(|bank| bank.addressable_members())
                    .try_fold(0, |bytes, member| add(bytes, member.selected_bytes()))
            })
            .transpose()?;
        let ordinary_total = match (total, cached_experts) {
            (Some(total), Some(experts)) => total.checked_sub(experts),
            (total, None) => total,
            _ => None,
        };
        let pinned = resources.pinned_parameter_bytes.value().copied();
        let group = resources.largest_execution_group_bytes.value().copied();
        let mut host_parameters = MemoryBytes::exact(0);
        let mut resident_parameters = if partitioned || cache.is_some() {
            ordinary_total.map_or_else(
                || {
                    MemoryBytes::unknown(
                        "selected ordinary materialized parameters are unavailable",
                    )
                },
                MemoryBytes::exact,
            )
        } else {
            observed_bytes(&resources.materialized_parameter_bytes)
        };
        match (text.residency(), ordinary_total, pinned, group) {
            (LayerWeightResidency::FullyResident, _, _, _) => {}
            (LayerWeightResidency::LayerwiseHost(load), Some(total), Some(pinned), Some(group))
                if !partitioned =>
            {
                let backing = total.saturating_sub(pinned);
                host_parameters = MemoryBytes::exact(backing);
                let window = mul(
                    group,
                    u64::try_from(load.offload().prefetch_depth()).map_err(|_| {
                        CapabilityError::ArithmeticOverflow {
                            operation: "prefetch depth",
                        }
                    })?,
                )?;
                let upper = add(pinned, window.min(backing))?;
                resident_parameters = MemoryBytes::estimated(
                    pinned,
                    upper,
                    "selected host-backed layer window; physical host/device copies may overlap",
                );
            }
            (LayerWeightResidency::DenseDiskStream(load), Some(total), Some(pinned), _)
                if !partitioned =>
            {
                host_parameters = MemoryBytes::estimated(
                    0,
                    load.host_budget_bytes().min(total.saturating_sub(pinned)),
                    "bounded host parameter cache",
                );
                resident_parameters = MemoryBytes::estimated(
                    pinned,
                    total.min(load.device_budget_bytes()).max(pinned),
                    "selected bounded device parameter cache",
                );
            }
            _ => {
                host_parameters = MemoryBytes::unknown("selected host backing is unavailable");
                resident_parameters = MemoryBytes::unknown(
                    "selected bounded rank residency has no resource projection",
                )
            }
        }
        let independent_cache_unmodeled =
            cache.is_none() && !execution.bounded_residency_exclusions().is_empty();
        // The resident driver initializes ordinary units synchronously.
        // Independent entries start on disk and are admitted only on demand.
        let bounded = execution.resident_with_expert_cache();
        // A shared on-demand pool is part of generation staging in both cold
        // and loaded forecasts. Other residency policies can overlap loading.
        if let (Some(cache), Some(experts)) = (cache.filter(|_| !bounded), cached_experts) {
            let device_maximum = cache
                .offload()
                .device_budget_bytes()
                .unwrap_or(experts)
                .min(experts);
            let host_maximum = cache
                .offload()
                .host_budget_bytes()
                .unwrap_or(experts)
                .min(experts);
            host_parameters = host_parameters.add(&MemoryBytes::estimated(
                0,
                host_maximum,
                "bounded host expert cache",
            ))?;
            resident_parameters.upper_bytes = resident_parameters
                .upper_bytes
                .map(|bytes| add(bytes, device_maximum))
                .transpose()?;
            resident_parameters.kind = oi_kit_inference_core::ObservationKind::Conservative;
            resident_parameters.detail.push_str(
                "; includes independently cached expert capacity on the execution device",
            );
        } else if independent_cache_unmodeled {
            host_parameters = total.map_or_else(
                || MemoryBytes::unknown("host expert placement unavailable"),
                |bytes| MemoryBytes::estimated(0, bytes, "host expert placement capacity"),
            );
            resident_parameters = total.map_or_else(
                || MemoryBytes::unknown("independent expert cache placement unavailable"),
                |total| {
                    MemoryBytes::estimated(
                    0,
                    total,
                    "independently cached expert parameters; exact live bank occupancy unavailable",
                )
                },
            );
        }
        // A file-backed SafeTensors store owns shard handles and weak read
        // entries. Direct reads fill the destination; ordinary encoded leases
        // belong to the outstanding recipe group. Count the host backing
        // separately on paths that may publish a converted or cached source.
        let lease_only = resources.artifact_format
            == oi_kit_inference_core::ArtifactFormat::SafeTensors
            && text.residency().is_fully_resident()
            && cache.is_none()
            && !partitioned
            && !independent_cache_unmodeled
            && execution
                .materialization_workspace
                .value()
                .is_some_and(|workspace| workspace.conversion_workspace_bytes == 0);
        // Standard file-backed stores retain handles and weak entries. GGUF
        // conversion and prepared-file publication use bounded tiles. Neither
        // the shard length nor disk cache capacity is a live allocation.
        let sources = if lease_only || bounded {
            MemoryBytes::exact(0)
        } else {
            // A selected text view never reads the media sources of its artifact.
            match (
                &resources.stored_tensor_bytes,
                selected
                    .omitted_media()
                    .and_then(|omitted| omitted.source_bytes),
            ) {
                (Observed::Available { value, .. }, Some(unread)) => {
                    MemoryBytes::exact(value.saturating_sub(unread))
                }
                (stored, _) => observed_bytes(stored),
            }
        };
        let scratch = match &execution.materialization_workspace {
            Observed::Available { value, .. } if bounded => MemoryBytes::estimated(
                0,
                value
                    .ordinary_native_peak_bytes
                    .max(value.ordinary_recipe_peak_bytes)
                    .max(value.conversion_workspace_bytes),
                "ordinary resident reads, materialization and conversion",
            ),
            Observed::Available { value, .. } => MemoryBytes::estimated(
                0,
                value
                    .concurrent_workspace_bytes()?
                    .max(value.conversion_workspace_bytes)
                    .max(value.ordinary_recipe_peak_bytes)
                    .max(value.expert_member_recipe_peak_bytes),
                "concurrent recipe, transfer and conversion buffers",
            ),
            Observed::Unsupported { reason } | Observed::Unavailable { reason } => {
                MemoryBytes::unknown(reason)
            }
        };
        let mut loading = MemoryPlacementBytes {
            // Mapped pages and offloaded backing may alias destinations on a shared pool.
            host: MemoryBytes {
                lower_bytes: 0,
                ..host_parameters.clone()
            }
            .add(&MemoryBytes {
                lower_bytes: 0,
                ..sources
            })?,
            execution: resident_parameters.clone(),
            shared_allowance: scratch,
        };
        if let Some(rows) = execution.routed_realization().and_then(|r| r.row_lookups()) {
            let req = rows.requirements();
            loading.execution = loading
                .execution
                .add(&MemoryBytes::exact(req.rows.scalar_bytes))?;
            loading.shared_allowance = loading.shared_allowance.add(&MemoryBytes::estimated(
                0,
                req.scalar_preparation_bytes,
                "row scalar preparation workspace",
            ))?;
        }
        Ok(Self {
            host_parameters,
            resident_parameters,
            loading,
            independent_cache_unmodeled,
        })
    }
}

/// Builds a reusable request so applications can recompute supported chunk candidates.
pub fn inspected_generation_memory_request(
    inspection: &ModelInspectionOutcome,
    options: &GenerationMemoryOptions,
) -> Result<GenerationMemoryRequest, CapabilityError> {
    inspected_generation_memory_request_for_target(inspection, options, false)
}

/// Projects the target request, with optional embedded-prediction geometry.
pub fn inspected_generation_memory_request_for_target(
    inspection: &ModelInspectionOutcome,
    options: &GenerationMemoryOptions,
    embedded_target: bool,
) -> Result<GenerationMemoryRequest, CapabilityError> {
    let parameters = ColdParameterMemory::from_inspection(inspection)?;
    generation_request_with_parameters(inspection, options, embedded_target, parameters)
}

fn selected_for_memory(
    inspection: &ModelInspectionOutcome,
) -> Result<&crate::model_inspection::SelectedModelInspection, CapabilityError> {
    inspection.selected().ok_or_else(|| {
        let detail = inspection
            .report()
            .issues
            .iter()
            .find(|issue| issue.severity == oi_kit_inference_core::InspectionSeverity::Error)
            .map_or("cold execution selection is unavailable", |issue| {
                issue.detail.as_str()
            });
        CapabilityError::Observation(format!("memory estimation failed because {detail}"))
    })
}

pub(crate) fn generation_request_with_parameters(
    inspection: &ModelInspectionOutcome,
    options: &GenerationMemoryOptions,
    embedded_target: bool,
    parameters: ColdParameterMemory,
) -> Result<GenerationMemoryRequest, CapabilityError> {
    let selected = selected_for_memory(inspection)?;
    generation_request_for_selection(
        selected.inspection(),
        selected.preparation(),
        options,
        embedded_target,
        parameters,
    )
}

/// Projects the exact independently prepared draft without reopening the artifact.
pub fn prepared_draft_generation_memory_request(
    draft: &crate::external_draft::PreparedAutoregressiveDraft,
    options: &GenerationMemoryOptions,
) -> Result<GenerationMemoryRequest, CapabilityError> {
    let sources = draft.sources();
    let inspection = sources.graph().inspection();
    let selected = sources.selected();
    let mut report = oi_kit_inference_core::ModelInspectionReport::unverified(
        inspection.path(),
        inspection.format(),
    );
    report.record_artifact_inspection(inspection);
    crate::model_inspection::record_parameter_resources(
        &mut report.resources,
        selected.execution(),
    );
    crate::model_inspection::record_rank_resources(
        &mut report.resources,
        inspection,
        selected.execution(),
    );
    let parameters = ColdParameterMemory::from_selection(selected, &report.resources)?;
    generation_request_for_selection(inspection, selected, options, false, parameters)
}

/// Projects the ordinary or embedded target retained by execution-plan selection.
pub fn selected_target_generation_memory_request(
    inspection: &oi_kit_inference_core::ArtifactInspection<
        crate::processor_plan::ArtifactArchitecturePlan,
    >,
    selected: &crate::SelectedPreparation,
    resources: &oi_kit_inference_core::ModelResourceProfile,
    options: &GenerationMemoryOptions,
) -> Result<GenerationMemoryRequest, CapabilityError> {
    let parameters = ColdParameterMemory::from_selection(selected, resources)?;
    generation_request_for_selection(
        inspection,
        selected,
        options,
        selected.prediction_realization().is_some(),
        parameters,
    )
}

fn generation_request_for_selection(
    inspection: &oi_kit_inference_core::ArtifactInspection<
        crate::processor_plan::ArtifactArchitecturePlan,
    >,
    selected: &crate::SelectedPreparation,
    options: &GenerationMemoryOptions,
    embedded_target: bool,
    parameters: ColdParameterMemory,
) -> Result<GenerationMemoryRequest, CapabilityError> {
    let execution = selected.execution();
    let text = execution.text_realization();
    let geometry = crate::memory_estimation::selected_generation_memory_geometry(
        selected
            .retained_architecture()
            .unwrap_or_else(|| inspection.architecture_plan()),
        selected,
    )?;
    let scalar_bytes = geometry.scalar_bytes;
    let partitioned = execution.parallel_topology().is_some();
    let mut workspace = geometry.workspace;
    let mut execution_topology = geometry.execution_topology;
    let state_layout = geometry.state_layout;
    if selected.prediction_realization().is_some() && !embedded_target {
        workspace = None;
        execution_topology = None;
    }
    let execution_domain = options.placement.execution_domain();
    let loading_peak = parameters.loading_peak(&execution_domain, true)?;
    let host_loading = parameters.loading_peak(&MemoryDomain::Host, false)?;
    let ColdParameterMemory {
        host_parameters,
        resident_parameters,
        independent_cache_unmodeled,
        ..
    } = parameters;
    if independent_cache_unmodeled {
        workspace = None;
        execution_topology = None;
    }
    let chunkable = selected.prefill_chunking_support().is_ok()
        && (options.input.model_positions == options.input.text_tokens
            || text.requirements().prefill_input_retention()
                == oi_kit_inference_runtime::memory_forecast::PrefillInputRetention::PreparedProducts);
    let prefill_invocation_limit = geometry.prefill_invocation_limit.filter(|_| chunkable);
    let chunk_tokens = if chunkable {
        prefill_invocation_limit.map_or(options.prefill_chunk_tokens, |limit| {
            options.prefill_chunk_tokens.min(limit.get() as u64)
        })
    } else {
        options.input.model_positions.max(1)
    };
    let token_bytes = mul(mul(options.input.text_tokens, options.batch_size)?, 4)?;
    let mut retained_input = options.retained_input.clone();
    // Input geometry alone cannot infer arbitrary image/audio buffers.
    if options.input.model_positions != options.input.text_tokens
        || text.requirements().prefill_input_retention()
            == oi_kit_inference_runtime::memory_forecast::PrefillInputRetention::PreparedProducts
    {
        retained_input = MemoryBytes::unknown(
            "prepared input retention requires actual host/tensor buffer sizes and backing precision",
        );
    }
    let execution_plan = ExecutionMemoryPlan {
        state_layout,
        workspace,
        execution_topology,
        input_score_attention_mechanism: geometry.input_score_attention_mechanism,
        attention: options.attention.clone(),
        workspace_overlap: if execution.resident_with_expert_cache() {
            WorkspaceOverlap::single_layer()
        } else {
            options.workspace_overlap.clone()
        },
        cache_update: options.cache_update,
        logits: options.logits,
    };
    let mut domain = DomainMemoryPlan {
        pinned_host_bytes: 0,
        staging: geometry.generation_staging.pool(&execution_domain, true)?,
        loading_peak,
        domain: execution_domain,
        resident_parameters,
        already_resident_bytes: options.already_resident_bytes,
        retained_input,
        backend_overhead: options.backend_overhead.clone(),
        executions: vec![execution_plan],
        budget: options.budget.clone(),
    };

    let domains = match &options.placement {
        GenerationMemoryPlacement::Unified
        | GenerationMemoryPlacement::Host
        | GenerationMemoryPlacement::Unknown => {
            if matches!(options.placement, GenerationMemoryPlacement::Host) {
                domain.domain = MemoryDomain::Host;
            }
            if matches!(options.placement, GenerationMemoryPlacement::Unknown) {
                domain.backend_overhead =
                    MemoryBytes::unknown("physical host/device memory relationship unavailable");
            }
            // Host parameter backing and retained token IDs share this capacity.
            if host_parameters.upper_bytes != Some(0) {
                let lower = domain
                    .resident_parameters
                    .lower_bytes
                    .max(host_parameters.lower_bytes);
                domain.resident_parameters = domain.resident_parameters.add(&host_parameters)?;
                domain.resident_parameters.lower_bytes = lower;
                domain.resident_parameters.detail =
                    "shared backing possible for host and execution parameter destinations".into();
            }
            domain.retained_input = sum_bytes(domain.retained_input, token_bytes)?;
            vec![domain]
        }
        GenerationMemoryPlacement::Separate { .. } => {
            let host = DomainMemoryPlan {
                pinned_host_bytes: 0,
                domain: MemoryDomain::Host,
                resident_parameters: host_parameters,
                already_resident_bytes: 0,
                retained_input: MemoryBytes::exact(token_bytes),
                staging: geometry
                    .generation_staging
                    .pool(&MemoryDomain::Host, false)?,
                backend_overhead: MemoryBytes::exact(0),
                loading_peak: host_loading,
                executions: Vec::new(),
                budget: options.host_budget.clone(),
            };
            vec![host, domain]
        }
    };
    use oi_kit_inference_core::residency::{
        ParameterConversionRetentionEligibility as Eligibility, ParameterConversionRetentionGroup,
        ParameterConversionRetentionPolicyReport, ParameterConversionRetentionReport,
        ParameterConversionRetentionUsage,
    };
    let eligibility = match text.residency() {
        LayerWeightResidency::FullyResident => Some(Eligibility::Eligible),
        LayerWeightResidency::LayerwiseHost(load)
            if load.offload().device_budget_bytes().is_some() =>
        {
            Some(Eligibility::DeviceResidencyLimit)
        }
        LayerWeightResidency::LayerwiseHost(_) => Some(Eligibility::HostLayerwise),
        LayerWeightResidency::DenseDiskStream(_) => Some(Eligibility::DeviceResidencyLimit),
        _ => None,
    };
    let policy = if partitioned && matches!(eligibility, Some(Eligibility::Eligible)) {
        oi_kit_inference_core::Observed::unavailable(
            "cold selection has no cross-rank conversion retention authority fact",
        )
    } else if let Some(eligibility) = eligibility {
        oi_kit_inference_core::Observed::exact(
            ParameterConversionRetentionPolicyReport::resolve(
                text.parameter_conversion_retention(),
                eligibility,
            ),
            "retained cold execution policy",
        )
    } else {
        oi_kit_inference_core::Observed::unavailable(
            "selected residency has no conversion retention policy projection",
        )
    };
    let report = ParameterConversionRetentionReport {
        group: ParameterConversionRetentionGroup(
            oi_kit_inference_core::resources::ResourceIdentity {
                scope: "cold_selected_execution".into(),
                key: "parameter_conversions".into(),
            },
        ),
        policy,
        usage: oi_kit_inference_core::Observed::exact(
            ParameterConversionRetentionUsage {
                retained_claims: 0,
                retained_payload_bytes: 0,
                reserved_payload_bytes: 0,
                retained_backing_capacity_bytes: oi_kit_inference_core::Observed::exact(
                    0,
                    "before loading",
                ),
            },
            "before loading; plan-local scope, not a native allocation identity",
        ),
    };
    let parameter_conversion_retention = Some(
        oi_kit_inference_runtime::memory_forecast::ConversionRetentionMemoryPlan::observe(
            &[report],
            Some(Vec::new()),
            &domains
                .iter()
                .flat_map(|d| &d.executions)
                .filter_map(|e| e.execution_topology.as_ref())
                .collect::<Vec<_>>(),
        )?,
    );
    Ok(GenerationMemoryRequest {
        prefill_invocation_limit,
        parameter_conversion_retention,
        input: options.input,
        max_output_tokens: options.max_output_tokens,
        forecast_output_tokens: options.forecast_output_tokens,
        batch_size: options.batch_size,
        prefill_chunk_tokens: chunk_tokens,
        scalar_bytes,
        domains,
    })
}

fn sum_bytes(bytes: MemoryBytes, extra: u64) -> Result<MemoryBytes, CapabilityError> {
    Ok(MemoryBytes {
        lower_bytes: add(bytes.lower_bytes, extra)?,
        upper_bytes: bytes
            .upper_bytes
            .map(|upper| add(upper, extra))
            .transpose()?,
        kind: bytes.kind,
        detail: format!("{}; includes retained token IDs", bytes.detail),
    })
}

impl GenerationMemoryOptions {
    /// Observes the selected backend and derives memory options for a device.
    /// Availability is a point-in-time observation. Allocation policy is unchanged.
    pub fn for_backend_device(
        backend: &impl BackendInspection,
        input: InputTokenCount,
        device: &DevicePlan,
    ) -> Result<Self, GenerationForecastError> {
        let host_execution = backend.device_uses_host_memory(device).map_err(|error| {
            oi_kit_inference_core::CapabilityError::InvalidConfiguration {
                field: "device",
                detail: error.to_string(),
            }
        })?;
        let hardware = backend.discover_hardware().map_err(|error| {
            oi_kit_inference_core::CapabilityError::InvalidConfiguration {
                field: "hardware",
                detail: error.to_string(),
            }
        })?;
        let mut options = Self::for_hardware_device(input, &hardware, device, host_execution)?;
        options.backend_overhead = observed_allocator_overhead(backend);
        Ok(options)
    }

    /// Uses explicit placement and observes the selected backend's allocator overhead.
    pub fn for_backend(
        backend: &impl BackendInspection,
        input: InputTokenCount,
        placement: GenerationMemoryPlacement,
    ) -> Self {
        let mut options = Self::new(input, placement);
        options.backend_overhead = observed_allocator_overhead(backend);
        options
    }
}

fn observed_allocator_overhead(backend: &impl BackendInspection) -> MemoryBytes {
    let observation = match backend.allocator_observation() {
        Ok(value) => value,
        Err(error) => {
            return MemoryBytes::unknown(format!("allocator-cache observation failed: {error}"))
        }
    };
    ForecastCalibration::default().allocator_overhead_from_observation(observation)
}
