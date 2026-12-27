//! Cold projections reuse ordinary selected state and module-construction contracts.

use crate::{
    configuration::{GgufModelConfig, SafetensorsModelConfig},
    processor_plan::ArtifactArchitecturePlan,
};
use oi_kit_inference_core::{CapabilityError, StateMemoryLayout};
use oi_kit_inference_runtime::execution_topology::*;

/// Retains exact selected topology and physical parameter formats without allocation.
pub fn selected_generation_memory_geometry(
    plan: &ArtifactArchitecturePlan,
    preparation: &crate::SelectedPreparation,
) -> Result<oi_kit_inference_runtime::memory_forecast::LoadedMemoryGeometry, CapabilityError> {
    let execution = preparation.execution();
    let text = execution.text_realization();
    let mut execution_topology = text.requirements().execution_topology().cloned();
    let mut workspace = plan
        .inkling2_decoder_geometry()
        .map(|(text, _)| text.workspace_geometry())
        .transpose()?;
    if let Some(routing) = workspace.as_mut().and_then(|g| g.relative_routing.as_mut()) {
        routing.eager_layer_workspace = execution.resident_with_expert_cache();
    }
    let state = text.state().layout();
    let capability = match preparation.qwen4_construction() {
        Some(target) => std::borrow::Cow::Borrowed(target.capability_estimate()),
        None => std::borrow::Cow::Owned(architecture_capability(plan)?),
    };
    let layout = capability.state_layout();
    let state_layout = StateMemoryLayout::new(
        state.layers().clone(),
        state.layer_prefix_offsets(),
        layout.hidden_size,
        layout.allocation_granularity,
        layout.completeness,
    )?;
    if let Some(topology) = execution_topology.as_mut() {
        // Materialization selection, not source file/config defaults, determines
        // actual projection encoding (including requested load-time quantization).
        let formats = text
            .parameters()
            .iter()
            .map(|p| (p.name(), p.executable()))
            .collect::<std::collections::BTreeMap<_, _>>();
        let mut gather_companions = std::collections::BTreeMap::new();
        if preparation
            .admission()
            .mechanisms()
            .shares_affine_gather_companions
            && execution.parallel_topology().is_none()
            && !execution.materializes_during_generation()
        {
            use oi_kit_inference_checkpoint::LinearFormat;
            for task in text.materialization_tasks() {
                if task.logical_shape().len() == 3
                    && matches!(task.executable(), LinearFormat::Affine(q) if q.group_size > 16)
                {
                    gather_companions.insert(task.name(), promotable_affine_companions(task));
                }
            }
        }
        let update = |projection: &mut ProjectionTopology| {
            if let Some(format) = formats.get(projection.parameter.as_str()) {
                projection.format = *format;
            }
            projection.shared_affine_gather_companions = gather_companions
                .get(projection.parameter.as_str())
                .copied()
                .unwrap_or(0);
        };
        topology.visit_projections_mut(update);
        apply_workspace_mechanisms(topology, preparation.admission().mechanisms());
        topology.eager_layer_workspace |= execution.resident_with_expert_cache();
        if let Some(flow) = &mut topology.token_attention {
            flow.element = if preparation
                .admission()
                .mechanisms()
                .preserves_attention_operand_precision
                && execution.parallel_topology().is_none()
                && matches!(
                    text.state().policy(),
                    oi_kit_inference_runtime::CacheResidencyPolicy::Device
                ) {
                selected_token_attention_dtype(text, &flow.embedding)
            } else {
                None
            };
            flow.indexed_expert_reduction = if flow.ordered_token_experts
                && flow.element.is_some()
                && !execution.materializes_during_generation()
            {
                preparation
                    .admission()
                    .mechanisms()
                    .indexed_expert_reduction
            } else {
                None
            };
        }
        let nominal = text.state().floating_dtype().map(|d| d.bytes().get());
        let wider = text.materialization_tasks().iter().any(|task| {
            matches!(
                materialization_dtype(task),
                Some(oi_kit_inference_checkpoint::recipe::RecipeDtype::F32)
            )
        });
        if nominal.is_some_and(|width| width < 4) && wider {
            let (independent, compact) = compact_promotions(execution)?;
            let bytes = text
                .materialization_tasks()
                .iter()
                .filter(|task| !independent.contains(task.name()))
                .try_fold(compact, |total, task| {
                    let cast = task.logical_shape().iter().try_fold(4u64, |bytes, &dim| {
                        bytes
                            .checked_mul(dim as u64)
                            .ok_or(CapabilityError::ArithmeticOverflow {
                                operation: "mixed-precision parameter promotion",
                            })
                    })?;
                    topology
                        .selected_parameter_promotion_payloads
                        .insert(task.name().to_owned(), cast);
                    total
                        .checked_add(cast)
                        .ok_or(CapabilityError::ArithmeticOverflow {
                            operation: "mixed-precision parameter promotion",
                        })
                })?;
            topology.selected_parameter_promotion_bytes = Some(bytes);
        }
    }
    Ok(
        oi_kit_inference_runtime::memory_forecast::LoadedMemoryGeometry {
            prefill_invocation_limit: match execution.partitioned_invocation_limits() {
                Some((_, tokens)) => Some(crate::capability::partition_prefill_limit(
                    capability.capabilities(),
                    tokens,
                )?),
                None => capability.capabilities().prefill_invocation_limit,
            },
            state_layout,
            workspace,
            execution_topology,
            input_score_attention_mechanism: execution.input_score_attention_workspace(),
            scalar_bytes: text
                .state()
                .floating_dtype()
                .ok_or_else(|| {
                    CapabilityError::Observation("selected floating state dtype unavailable".into())
                })?
                .bytes(),
            generation_staging: generation_staging(execution)?,
            fully_resident: matches!(
                text.residency(),
                oi_kit_inference_runtime::LayerWeightResidency::FullyResident
            ),
            assumptions: selected_memory_assumptions(plan, preparation),
        },
    )
}

/// Promotions of independently acquired parameters apply to compact members
/// only. They are transient and cannot receive resident conversion credits.
fn compact_promotions(
    execution: &crate::SelectedExecution,
) -> Result<(std::collections::BTreeSet<&str>, u64), CapabilityError> {
    let mut names = std::collections::BTreeSet::new();
    if !execution.resident_with_expert_cache() {
        return Ok((names, 0));
    }
    let routed = execution
        .routed_realization()
        .expect("independent selection");
    let oi_kit_inference_runtime::ParameterBankResidency::IndependentCache(options) =
        routed.bank_residency()
    else {
        unreachable!()
    };
    let overflow = || CapabilityError::ArithmeticOverflow {
        operation: "compact parameter promotions",
    };
    let mut maximum = 0;
    for bank in routed.banks().values() {
        let mut units = std::collections::BTreeMap::<_, Vec<_>>::new();
        for member in bank.addressable_members() {
            units.entry(member.key().unit()).or_default().push(member);
        }
        for (unit, members) in units {
            let routes = bank.routes_by_unit()[&unit];
            let largest = members
                .iter()
                .map(|m| m.selected_bytes())
                .max()
                .unwrap_or(0);
            let limit = crate::routed_text::acquisition_rows(
                options.acquisition_target_bytes(),
                largest,
                routes,
            )
            .checked_mul(routes)
            .ok_or_else(overflow)?;
            let mut casts = Vec::new();
            for member in &members {
                let mut bytes = 0u64;
                for parameter in member.parameters() {
                    let task = parameter.task();
                    names.insert(task.name());
                    // A stacked projection has one leading expert axis. Keep
                    // the full logical shape when the axis is not established.
                    let shape = match task.logical_shape() {
                        [count, rest @ ..] if *count == members.len() && rest.len() >= 2 => rest,
                        shape => shape,
                    };
                    let fp32 = shape
                        .iter()
                        .try_fold(4u64, |n, &d| n.checked_mul(d as u64))
                        .ok_or_else(overflow)?;
                    bytes = bytes.checked_add(fp32).ok_or_else(overflow)?;
                }
                casts.push(bytes);
            }
            casts.sort_unstable_by(|a, b| b.cmp(a));
            let peak = casts
                .into_iter()
                .take(limit)
                .try_fold(0u64, u64::checked_add)
                .ok_or_else(overflow)?;
            maximum = maximum.max(peak);
        }
    }
    Ok((names, maximum))
}

/// A stored F32 companion already has the widest supported arithmetic type.
/// Generated companions or incomplete dtype provenance retain the F32 allowance.
fn promotable_affine_companions(
    task: &oi_kit_inference_runtime::ReplicatedTextMaterializationTask,
) -> u8 {
    use oi_kit_inference_checkpoint::recipe::RecipeDtype;
    use oi_kit_inference_nn::LinearCompanionRole::{AffineBias, Scale};
    [Scale, AffineBias]
        .into_iter()
        .filter(|role| {
            let dtype = task
                .output_companions()
                .iter()
                .find(|c| c.role() == *role)
                .and_then(|c| {
                    c.derived_output().map(|o| o.dtype().clone()).or_else(|| {
                        c.catalog_source()?
                            .source_encoding()
                            .scalar_dtype()
                            .map(Into::into)
                    })
                });
            dtype != Some(RecipeDtype::F32)
        })
        .count() as u8
}

fn materialization_dtype(
    task: &oi_kit_inference_runtime::ReplicatedTextMaterializationTask,
) -> Option<oi_kit_inference_checkpoint::recipe::RecipeDtype> {
    task.derived_output()
        .map(|output| output.dtype().clone())
        .or_else(|| task.source_encoding().scalar_dtype().map(Into::into))
}

/// Resolve an architecture-declared token-to-Q/K/V path from actual selected
/// tasks. The embedding determines the residual dtype. Wider or transformed
/// parameters can change a normalized projection's dtype before the residual
/// is restored. Require a compatible binding throughout the stack.
fn selected_token_attention_dtype(
    text: &oi_kit_inference_runtime::SelectedReplicatedTextRealization,
    embedding: &str,
) -> Option<oi_kit_inference_core::checkpoint::TensorDtype> {
    use oi_kit_inference_checkpoint::{recipe::RecipeDtype, LinearFormat};
    use oi_kit_inference_core::{checkpoint::TensorDtype, preparation::StateStorageDtype};
    let tasks = text.materialization_tasks();
    let lookup = tasks.iter().find(|task| task.name() == embedding)?;
    let element = match (
        lookup.executable(),
        materialization_dtype(lookup)?,
        text.state().floating_dtype()?,
    ) {
        (LinearFormat::Affine(_), RecipeDtype::U32, StateStorageDtype::F32)
        | (LinearFormat::Dense, RecipeDtype::F32, StateStorageDtype::F32) => TensorDtype::F32,
        (LinearFormat::Dense, RecipeDtype::BF16, StateStorageDtype::Bf16) => TensorDtype::Bf16,
        _ => return None,
    };
    let compatible = |task: &oi_kit_inference_runtime::ReplicatedTextMaterializationTask| {
        !task.lowering().transforms_payload()
            && match (task.executable(), materialization_dtype(task)) {
                (LinearFormat::Dense, Some(RecipeDtype::BF16)) => true,
                (LinearFormat::Dense, Some(RecipeDtype::F16 | RecipeDtype::F32))
                | (LinearFormat::Affine(_), Some(RecipeDtype::U32)) => element == TensorDtype::F32,
                _ => false,
            }
    };
    tasks.iter().all(compatible).then_some(element)
}

/// Assumptions accompanying the retained state and invocation geometry.
pub fn selected_memory_assumptions(
    plan: &ArtifactArchitecturePlan,
    preparation: &crate::SelectedPreparation,
) -> Vec<String> {
    let execution = preparation.execution();
    let text = execution.text_realization();
    let mut assumptions = Vec::new();
    if text.requirements().execution_topology().is_none()
        && plan.inkling2_decoder_geometry().is_none()
    {
        assumptions.push("ordinary module invocation topology is unavailable; persistent state remains described".into());
    }
    if execution.parallel_topology().is_some() {
        assumptions.push(
            "the selected state and parameter residency are rank-local; invocation workspace can include unpartitioned module dimensions".into(),
        );
    }
    if execution.resident_with_expert_cache() {
        assumptions.push("Resident ordinary parameters, a shared on-demand expert and row pool, and one completed unit at a time. The pool allowance includes possible growth from cold or partially populated storage.".into());
    }
    if !matches!(
        text.state().policy(),
        oi_kit_inference_runtime::CacheResidencyPolicy::Device
    ) {
        assumptions.push(
            "logical cache payload excludes mechanism-specific offload staging and transport"
                .into(),
        );
    }
    assumptions
}

/// Projects ordinary capabilities and construction topology before backend selection.
fn architecture_capability(
    plan: &ArtifactArchitecturePlan,
) -> Result<crate::capability::CapabilityEstimate, CapabilityError> {
    let capability = match (
        plan.safetensors_architecture().map(|p| p.model()),
        plan.gguf_plan().map(|p| p.model()),
    ) {
        (None, Some(GgufModelConfig::NemotronLabsDiffusion(plan))) => {
            crate::capability::nemotron_labs_diffusion(plan.text_config(), false)?
        }

        (Some(SafetensorsModelConfig::NemotronLabsDiffusion(args)), None) => {
            crate::capability::nemotron_labs_diffusion(args, args.vision.is_some())?
        }
        (Some(SafetensorsModelConfig::Llama(args)), None)
        | (None, Some(GgufModelConfig::Llama(args))) => crate::capability::llama(
            args,
            plan.dense_declaration()
                .ok_or_else(|| CapabilityError::InvalidConfiguration {
                    field: "dense_declaration",
                    detail: "missing admitted dense scopes".into(),
                })?,
        )?,
        (
            Some(SafetensorsModelConfig::Qwen(args) | SafetensorsModelConfig::Mixtral(args)),
            None,
        )
        | (None, Some(GgufModelConfig::Qwen(args) | GgufModelConfig::Mixtral(args))) => {
            crate::capability::gqa(
                plan.gqa_declaration(args)
                    .map_err(|detail| CapabilityError::InvalidConfiguration {
                        field: "gqa_declaration",
                        detail,
                    })?
                    .as_ref(),
            )?
        }
        (Some(SafetensorsModelConfig::Nanbeige(args)), None)
        | (None, Some(GgufModelConfig::Nanbeige(args))) => crate::capability::nanbeige(
            args,
            plan.dense_declaration()
                .ok_or_else(|| CapabilityError::InvalidConfiguration {
                    field: "dense_declaration",
                    detail: "missing admitted dense scopes".into(),
                })?,
        )?,
        (Some(SafetensorsModelConfig::MlaMoe(args)), None)
        | (None, Some(GgufModelConfig::MlaMoe(args))) => crate::capability::mla_moe(args)?,
        (Some(SafetensorsModelConfig::DeepSeekV4(args)), None)
        | (None, Some(GgufModelConfig::DeepSeekV4(args))) => crate::capability::deepseek_v4(args)?,
        (Some(SafetensorsModelConfig::DiffusionGemma(args)), None)
        | (None, Some(GgufModelConfig::DiffusionGemma(args))) => {
            crate::capability::diffusion_gemma(args)?
        }
        (Some(SafetensorsModelConfig::Gemma4(args)), None)
        | (None, Some(GgufModelConfig::Gemma4(args))) => crate::capability::gemma4(args)?,
        (Some(SafetensorsModelConfig::Gemma2(args)), None)
        | (None, Some(GgufModelConfig::Gemma2(args))) => crate::capability::gemma2(
            args,
            plan.dense_declaration()
                .ok_or_else(|| CapabilityError::InvalidConfiguration {
                    field: "dense_declaration",
                    detail: "missing admitted dense scopes".into(),
                })?,
        )?,
        (Some(SafetensorsModelConfig::GptOss(args)), None)
        | (None, Some(GgufModelConfig::GptOss(args))) => crate::capability::gpt_oss(
            plan.gpt_oss_declaration(args)
                .map_err(|detail| CapabilityError::InvalidConfiguration {
                    field: "gpt_oss_declaration",
                    detail,
                })?
                .as_ref(),
        )?,
        (Some(SafetensorsModelConfig::Inkling(args)), None)
        | (None, Some(GgufModelConfig::Inkling(args))) => crate::capability::inkling(args)?,
        (Some(SafetensorsModelConfig::Inkling2Loop(_)), None)
        | (None, Some(GgufModelConfig::Inkling2Loop(_))) => {
            let (text, _) = plan.inkling2_decoder_geometry().ok_or_else(|| {
                CapabilityError::Observation("missing Inkling 2 decoder geometry".into())
            })?;
            crate::capability::inkling2_loop_with_modalities(
                text,
                oi_kit_inference_core::InputModalities {
                    image: plan.has_processor(),
                    ..oi_kit_inference_core::InputModalities::TEXT
                },
            )?
        }

        (Some(SafetensorsModelConfig::K2Horizon(args)), None)
        | (None, Some(GgufModelConfig::K2Horizon(args))) => crate::capability::k2_horizon(
            plan.k2_declaration(args)
                .map_err(|detail| CapabilityError::InvalidConfiguration {
                    field: "k2_declaration",
                    detail,
                })?
                .as_ref(),
        )?,
        (Some(SafetensorsModelConfig::KimiLinear(args)), None)
        | (None, Some(GgufModelConfig::KimiLinear(args))) => crate::capability::kimi_linear(
            plan.kimi_declaration(args)
                .map_err(|detail| CapabilityError::InvalidConfiguration {
                    field: "kimi_declaration",
                    detail,
                })?
                .as_ref(),
        )?,
        (Some(SafetensorsModelConfig::Muse(args)), None)
        | (None, Some(GgufModelConfig::Muse(args))) => crate::capability::muse(args)?,
        (Some(SafetensorsModelConfig::Lfm2(args)), None)
        | (None, Some(GgufModelConfig::Lfm2(args))) => crate::capability::lfm2(
            plan.lfm2_declaration(args)
                .map_err(|detail| CapabilityError::InvalidConfiguration {
                    field: "lfm2_declaration",
                    detail,
                })?
                .as_ref(),
        )?,
        (Some(SafetensorsModelConfig::Lfm3(args)), None)
        | (None, Some(GgufModelConfig::Lfm3(args))) => crate::capability::lfm3(
            plan.lfm3_declaration(args)
                .map_err(|detail| CapabilityError::InvalidConfiguration {
                    field: "lfm3_declaration",
                    detail,
                })?
                .as_ref(),
        )?,
        (Some(SafetensorsModelConfig::Lfm3Vl(declaration)), None) => {
            crate::capability::lfm3(&declaration.language)?
        }
        (Some(SafetensorsModelConfig::NemotronH(args)), None)
        | (None, Some(GgufModelConfig::NemotronH(args))) => crate::capability::nemotron_h(
            plan.nemotron_declaration(args)
                .map_err(|detail| CapabilityError::InvalidConfiguration {
                    field: "nemotron_declaration",
                    detail,
                })?
                .as_ref(),
        )?,
        (Some(SafetensorsModelConfig::QwenHybrid(args)), None)
        | (None, Some(GgufModelConfig::QwenHybrid(args))) => crate::capability::qwen_hybrid(args)?,
        (Some(SafetensorsModelConfig::QwenVl(args)), None) => crate::capability::qwen_vl(
            plan.vl_declaration(args)
                .map_err(|detail| CapabilityError::InvalidConfiguration {
                    field: "vl_declaration",
                    detail,
                })?
                .as_ref(),
        )?,
        _ => {
            return Err(CapabilityError::Observation(
                "generation state geometry is unavailable for this architecture".into(),
            ))
        }
    };
    Ok(capability)
}

/// State payload follows the workload frontier. Stream scratch/catalogs and
/// selected row cache pools have independent backing and lifetimes.
fn generation_staging(
    execution: &crate::SelectedExecution,
) -> Result<oi_kit_inference_runtime::memory_estimation::MemoryPlacementBytes, CapabilityError> {
    use oi_kit_inference_core::Observed;
    use oi_kit_inference_runtime::memory_estimation::{MemoryBytes, MemoryPlacementBytes};
    let text = execution.text_realization();
    let append = text.state().append_stream_allowances();
    let mut result = MemoryPlacementBytes {
        host: MemoryBytes::estimated(0, append.catalog_bytes, "append stream catalogs"),
        execution: MemoryBytes::estimated(
            0,
            append.scratch_bytes,
            "append stream read and tail scratch",
        ),
        shared_allowance: MemoryBytes::exact(0),
    };
    let bounded = execution.resident_with_expert_cache();
    if bounded {
        let routed = execution
            .routed_realization()
            .expect("independent routed selection");
        let oi_kit_inference_runtime::ParameterBankResidency::IndependentCache(options) =
            routed.bank_residency()
        else {
            unreachable!()
        };
        // One pool serves all independently addressable members and lookup
        // rows. A warm session can still grow up to the configured limits.
        let row_bytes = routed
            .row_lookups()
            .map_or(0, |r| r.requirements().rows.source_bytes);
        let payload = routed
            .banks()
            .values()
            .flat_map(|b| b.addressable_members())
            .try_fold(row_bytes, |total, member| {
                total.checked_add(member.selected_bytes())
            })
            .ok_or(CapabilityError::ArithmeticOverflow {
                operation: "addressable pool payload",
            })?;
        let pool = options.offload();
        result.execution = result.execution.add(&MemoryBytes::estimated(
            0,
            pool.device_budget_bytes().unwrap_or(payload).min(payload),
            "shared device expert and row pool",
        ))?;
        result.host = result.host.add(&match pool.host_budget_bytes() {
            Some(bytes) => MemoryBytes::estimated(0, bytes, "shared host expert and row pool"),
            None => MemoryBytes::unknown("unlimited host pool has no physical capacity bound"),
        })?;
        if let oi_kit_inference_runtime::CacheResidencyPolicy::Paged(options) =
            text.state().policy()
        {
            // Logical state and the append copy remain in the workload model.
            // Sealed blocks can coexist with both, including retained history.
            result.host = result.host.add(&MemoryBytes::estimated(
                0,
                options.host_budget_bytes(),
                "paged state host storage",
            ))?;
            result.execution = result.execution.add(&MemoryBytes::estimated(
                0,
                options.device_budget_bytes(),
                "paged state device storage",
            ))?;
        }
    }
    if execution.materializes_during_generation() {
        result.shared_allowance = match &execution.materialization_workspace {
            Observed::Available { value, .. } => MemoryBytes::estimated(
                0,
                if bounded {
                    value.expert_workspace_bytes()?
                } else {
                    value.concurrent_workspace_bytes()?
                },
                "overlapping materialization and transfer buffers",
            ),
            Observed::Unavailable { reason } | Observed::Unsupported { reason } => {
                MemoryBytes::unknown(reason)
            }
        };
    }
    if let Some(rows) = execution.routed_realization().and_then(|r| r.row_lookups()) {
        let req = rows.requirements();
        let cache = rows.options().offload();
        let capacity = |budget: Option<u64>| {
            // The resident independent forecast already charges the single
            // pool shared by grouped banks and row lookups.
            if bounded {
                return 0;
            }
            budget
                .unwrap_or(req.rows.source_bytes)
                .min(req.rows.source_bytes)
        };
        result.host = result.host.add(&MemoryBytes::estimated(
            0,
            capacity(cache.host_budget_bytes()),
            "encoded host row cache",
        ))?;
        result.execution = result
            .execution
            .add(&MemoryBytes::estimated(
                0,
                capacity(cache.device_budget_bytes()),
                "encoded device row cache",
            ))?
            .add(&MemoryBytes::exact(req.rows.scalar_bytes))?;
        result.shared_allowance = result.shared_allowance.add(&MemoryBytes::estimated(
            0,
            req.invocation_bytes,
            "row planning, acquisition decode and reordered outputs",
        ))?;
    }
    Ok(result)
}

pub(crate) fn apply_workspace_mechanisms(
    topology: &mut TextExecutionTopology,
    facts: oi_kit_inference_core::PreparationMechanismCapabilities,
) {
    topology.eager_layer_workspace = facts.eager_layer_workspace;
    topology.bf16_expert_panel = facts.bf16_expert_panel;
    for layer in &mut topology.layers {
        if let TokenMixerTopology::IndexedAttention { serial_rows, .. } = &mut layer.mixer {
            *serial_rows = facts.serial_indexed_rows;
        }
        if let TokenMixerTopology::GatedDelta { scan, .. } = &mut layer.mixer {
            *scan = facts.gated_delta_scan;
        }
    }
}
