//! Calibrated, family-independent workspace planning over ordinary module topology.
//!
//! This is a planning envelope, not an exact native allocation inventory. Logical
//! invocation geometry determines reusable mechanism extents; explicitly labeled
//! calibration supplies scratch and lazy-retention envelopes. Opaque native facts
//! are never silently reclassified as exact observations.

mod legacy;

use std::collections::{BTreeMap, BTreeSet};

use oi_kit_inference_core::{resources::*, CapabilityError, ObservationKind, Observed};
use oi_kit_inference_nn::{
    mechanism_memory::{element_bytes, LogicalValueKind, MechanismInvocation},
    AttentionArithmetic, TensorElementType,
};

use crate::{execution_topology::*, memory_estimation::*, resource_lifetimes::*};

fn invalid(detail: impl Into<String>) -> CapabilityError {
    CapabilityError::InvalidConfiguration {
        field: "execution_topology",
        detail: detail.into(),
    }
}
fn add(a: u64, b: u64) -> Result<u64, CapabilityError> {
    a.checked_add(b).ok_or(CapabilityError::ArithmeticOverflow {
        operation: "mechanism workspace sum",
    })
}
fn mul(a: u64, b: u64) -> Result<u64, CapabilityError> {
    a.checked_mul(b).ok_or(CapabilityError::ArithmeticOverflow {
        operation: "mechanism workspace product",
    })
}
fn product(values: &[u64]) -> Result<u64, CapabilityError> {
    values.iter().try_fold(1, |a, b| mul(a, *b))
}
fn id(key: impl Into<String>) -> ResourceIdentity {
    ResourceIdentity {
        scope: "target-workspace".into(),
        key: key.into(),
    }
}
fn element(bytes: u8) -> Result<TensorElementType, CapabilityError> {
    match bytes {
        1 => Ok(TensorElementType::U8),
        2 => Ok(TensorElementType::Bf16),
        4 => Ok(TensorElementType::F32),
        8 => Ok(TensorElementType::F64),
        _ => Err(invalid("unsupported activation scalar width")),
    }
}
fn output_bytes(invocation: &MechanismInvocation) -> Result<u64, CapabilityError> {
    invocation
        .logical_values()
        .map_err(|e| invalid(e.to_string()))?
        .iter()
        .filter(|value| value.kind == LogicalValueKind::Output)
        .try_fold(0, |total, value| {
            add(
                total,
                value.logical_bytes().map_err(|e| invalid(e.to_string()))?,
            )
        })
}
/// Counts the projection windows that each write an independent token-row result.
/// A singleton tail takes the general slot-restoring reduction, so the whole
/// invocation keeps its fallback envelope when any window has just one row.
fn indexed_reduction_windows(
    topology: &TextExecutionTopology,
    operand: Option<TensorElementType>,
    projections: &[ProjectionTopology],
    rows: u64,
    slots: u64,
    middle: u64,
) -> Option<u64> {
    use oi_kit_inference_checkpoint::LinearFormat;
    use oi_kit_inference_core::admission::IndexedExpertReduction;
    let flow = topology.token_attention.as_ref()?;
    let policy = flow.indexed_expert_reduction?;
    let [gate, down] = projections else {
        return None;
    };
    if !flow.ordered_token_experts
        || rows < 2
        || gate.bias
        || down.bias
        || gate.output != middle.checked_mul(2)?
        || down.input != middle
        || !IndexedExpertReduction::supports_shape(slots, down.output)
    {
        return None;
    }
    let window = match (operand?, gate.format, down.format) {
        (TensorElementType::Bf16, LinearFormat::Dense, LinearFormat::Dense) => {
            policy.dense_window(gate.input, middle, slots)
        }
        (TensorElementType::F32, LinearFormat::Affine(a), LinearFormat::Affine(b))
            if a.group_size > 16 && b.group_size > 16 =>
        {
            u64::from(policy.minimum_window.get())
        }
        _ => return None,
    };
    if rows <= window.max(u64::from(policy.unsplit_tokens)) {
        Some(1)
    } else if window > 1 && rows % window != 1 {
        Some(rows.div_ceil(window))
    } else {
        None
    }
}

fn projection(p: &ProjectionTopology, rows: u64, scalar: TensorElementType) -> MechanismInvocation {
    MechanismInvocation::Projection {
        rows,
        input: p.input,
        output: p.output,
        format: p.format,
        arithmetic: p.arithmetic,
        element: scalar,
        weight_element: None,
        bias: p.bias,
        bias_element: None,
    }
}

struct Schedule {
    plan: ResourceLifetimePlan,
    next: u64,
}
impl Schedule {
    fn new(missing: Vec<String>) -> Self {
        Self {
            plan: ResourceLifetimePlan {
                coverage: if missing.is_empty() {
                    ResourceCoverage::Complete
                } else {
                    ResourceCoverage::Partial { reasons: missing }
                },
                events: vec![],
            },
            next: 0,
        }
    }
    // Global conversion/cache/calibration allowances overlap every phase of the
    // lazy schedule, including peaks preceding a synchronous attention boundary.
    fn global_allocation(
        &mut self,
        name: &str,
        bytes: MemoryBytes,
        hold: ResourceLifetime,
    ) -> Result<(), CapabilityError> {
        self.allocation(name, bytes, hold)?;
        let event = self.plan.events.pop().expect("allocation appends an event");
        self.plan.events.insert(0, event);
        Ok(())
    }
    // Both scan and attention evaluation finish their upstream transient dependencies.
    fn finish_invocation(&mut self, invocation: ResourceIdentity, pending: &mut BTreeSet<usize>) {
        self.plan
            .events
            .push(ResourceLifetimeEvent::Evaluate(invocation));
        for layer in std::mem::take(pending) {
            self.plan
                .events
                .push(ResourceLifetimeEvent::Evaluate(id(format!(
                    "transient-layer-{layer}"
                ))));
        }
    }
    fn allocation(
        &mut self,
        name: &str,
        bytes: MemoryBytes,
        hold: ResourceLifetime,
    ) -> Result<(), CapabilityError> {
        bytes.validate()?;
        let identity = id(format!("{}:{name}", self.next));
        self.next += 1;
        let bounds = ResourceByteBounds {
            lower_bytes: bytes.lower_bytes,
            upper_bytes: bytes.upper_bytes,
            kind: ObservationKind::Estimated,
            detail: bytes.detail,
        };
        let extent = ResourceExtent {
            payload: bounds.clone(),
            capacity: bounds,
        };
        self.plan.events.push(ResourceLifetimeEvent::Acquire(
            ResourceLifetimeDescription {
                resources: ResourceDescription {
                    schema_version: RESOURCE_DESCRIPTION_SCHEMA_VERSION,
                    scope: identity.clone(),
                    context: ResourceContext::default(),
                    horizon: ResourceContext::default(),
                    coverage: ResourceCoverage::Complete,
                    allocations: vec![ResourceAllocation {
                        identity: identity.clone(),
                        uses: vec![ResourceUse {
                            owner: identity.clone(),
                            role: ResourceRole::Workspace,
                        }],
                        placement: Observed::Available {
                            value: id("execution-pool"),
                            kind: ObservationKind::Exact,
                            source: "one execution's already selected physical domain".into(),
                        },
                        size: ResourceSize::Fixed { extent },
                    }],
                },
                lifetimes: BTreeMap::from([(identity, vec![hold])]),
                // A layer's internal buffers do not all coexist. Only an individual
                // output is a defensible minimum; graph retention is an upper envelope.
                live_at_acquire: false,
            },
        ));
        Ok(())
    }
}

/// Describe the decode envelope, including any trained iterative canvas.
///
/// Use [`describe_text_workspace_for_phase`] for a specific forecast phase.
pub fn describe_text_workspace(
    execution: &ExecutionMemoryPlan,
    request: &GenerationMemoryRequest,
    positions: u64,
    query: u64,
    persistent: u64,
) -> Result<ResourceLifetimePlan, CapabilityError> {
    describe_text_workspace_for_phase(
        MemoryPhase::Decode,
        execution,
        request,
        positions,
        query,
        persistent..=persistent,
    )
}

/// Describe a selected text invocation's calibrated workspace lifetimes.
///
/// Ordinary topology is authoritative. Aggregate-only reports are lowered
/// through a compatibility envelope preserving their declared bounds without
/// inferring missing module identities, formats or invocation order.
///
/// Parameters and installed state are owned by separate resource producers. Cache
/// replacement and uncached conversions are additional allocations here. No native
/// tensor, stream, state transition or observation budget is touched.
///
/// The returned identities are local to this one execution and synthetic pool.
/// Compose it independently; callers combining multiple returned plans must first
/// rebind their identities and placements to authoritative execution namespaces.
/// `positions` is the phase frontier. Explicit refinement already includes
/// its canvas. The persistent range covers state payloads through that frontier.
pub fn describe_text_workspace_for_phase(
    phase: MemoryPhase,
    execution: &ExecutionMemoryPlan,
    request: &GenerationMemoryRequest,
    positions: u64,
    query: u64,
    persistent: std::ops::RangeInclusive<u64>,
) -> Result<ResourceLifetimePlan, CapabilityError> {
    if persistent.is_empty() {
        return Err(invalid("persistent workspace range is reversed"));
    }
    // A settled continuation start observes installed state only. It has no
    // invocation, so it allocates neither logits nor cache-update workspace.
    if query == 0 {
        return Ok(ResourceLifetimePlan {
            coverage: ResourceCoverage::Complete,
            events: vec![],
        });
    }
    match &execution.execution_topology {
        Some(topology) => describe_topology_workspace(
            phase,
            topology,
            execution,
            request,
            positions,
            query,
            *persistent.end(),
        ),
        None => legacy::describe(execution, request, positions, query, persistent),
    }
}

// A specialized refinement phase already reports the tentative keys in its
// frontier. Ordinary decode reports only the causal prefix.
fn additional_canvas_keys(phase: MemoryPhase, canvas: u64) -> u64 {
    if phase == MemoryPhase::Refinement {
        0
    } else {
        canvas
    }
}

fn describe_topology_workspace(
    phase: MemoryPhase,
    topology: &TextExecutionTopology,
    execution: &ExecutionMemoryPlan,
    request: &GenerationMemoryRequest,
    positions: u64,
    query: u64,
    persistent: u64,
) -> Result<ResourceLifetimePlan, CapabilityError> {
    // Context appends encode exactly the supplied rows. The decode envelope
    // also covers a whole canvas when the commitment horizon is shorter.
    let iteration = topology
        .iterative
        .as_ref()
        .filter(|_| !phase.encodes_context());
    // The prefill planner visits tile transitions for each actual chunk.
    // Other phase envelopes can include segmented cache reads or a range of
    // calls without established contiguous operand and mask provenance.
    let mut tile_facts = execution.input_score_attention_mechanism;
    if phase != MemoryPhase::Prefill {
        if let Some(full) = tile_facts.as_mut().and_then(|f| f.full_key_tiles.as_mut()) {
            full.selection = None;
        }
    }
    let canvas = iteration.map_or(0, |iteration| iteration.query_rows);
    let query = query.max(canvas);
    let positions = add(positions, additional_canvas_keys(phase, canvas))?;
    if topology.hidden_size == 0
        || topology.vocabulary_size == 0
        || topology.output_invocations == 0
        || topology.layers.is_empty()
        || request.batch_size == 0
        || positions < query
    {
        return Err(invalid(
            "positive module dimensions and a key frontier covering the queries are required",
        ));
    }
    if topology.output.input != topology.hidden_size
        || topology.output.output != topology.vocabulary_size
    {
        return Err(invalid(
            "output projection disagrees with selected residual/vocabulary geometry",
        ));
    }
    validate_topology(topology)?;
    let copies = if topology.eager_layer_workspace {
        Some(1)
    } else {
        execution.workspace_overlap.upper_live_copies
    };
    if copies == Some(0) {
        return Err(invalid("workspace live copies must be positive"));
    }
    let layers = topology.layers.len() as u64;
    let scalar = element(request.scalar_bytes.get())?;
    let scalar_bytes = u64::from(request.scalar_bytes.get());
    let widened = topology.selected_parameter_promotion_bytes.is_some()
        || topology.layers.iter().any(|layer| {
            matches!(
                layer.mixer,
                TokenMixerTopology::GatedConvolution { .. }
                    | TokenMixerTopology::GatedDelta { .. }
                    | TokenMixerTopology::Attention {
                        input_scores: true,
                        ..
                    }
                    | TokenMixerTopology::Attention { softcap: true, .. }
                    | TokenMixerTopology::Attention {
                        float32_attention: true,
                        ..
                    }
            )
        });
    let upper_scalar = if widened {
        scalar_bytes.max(4)
    } else {
        scalar_bytes
    };
    let token_operand = if phase == MemoryPhase::Prefill
        && request.input.model_positions == request.input.text_tokens
        && request.input.media_positions == 0
    {
        use oi_kit_inference_core::checkpoint::TensorDtype;
        match topology
            .token_attention
            .as_ref()
            .and_then(|flow| flow.element.as_ref())
        {
            Some(TensorDtype::F32) => Some(TensorElementType::F32),
            Some(TensorDtype::Bf16) => Some(TensorElementType::Bf16),
            _ => None,
        }
    } else {
        None
    };
    let rows = mul(request.batch_size, query)?;
    let mut schedule = Schedule::new(topology.missing.clone());
    let global = ResourceLifetime::Evaluation(id("request-evaluation"));
    let operand_bytes = token_operand.map(element_bytes);
    let embedding = product(&[
        rows,
        topology.hidden_size,
        operand_bytes.unwrap_or(scalar_bytes),
    ])?;
    let embedding_upper = product(&[
        rows,
        topology.hidden_size,
        operand_bytes.unwrap_or(upper_scalar),
    ])?;
    schedule.allocation(
        "embedding-output",
        MemoryBytes::estimated(
            embedding,
            embedding_upper,
            "selected token embedding output before the first residual block",
        ),
        global.clone(),
    )?;
    schedule.allocation(
        "embedding-transform",
        MemoryBytes::estimated(
            0,
            embedding_upper,
            "one optional embedding scaling or representation-transform output",
        ),
        global.clone(),
    )?;
    if let Some(iteration) = iteration {
        if iteration.query_rows == 0
            || iteration.intermediate_size == 0
            || iteration.score_buffer_copies == 0
        {
            return Err(invalid("iterative invocation dimensions must be positive"));
        }
        schedule.allocation("iterative-scores", MemoryBytes::estimated(0,
            product(&[request.batch_size, iteration.query_rows, topology.vocabulary_size, iteration.score_bytes_per_entry()?])?,
            "whole-canvas feedback, processed scores and categorical-noise buffers; declared FP32 copies plus three conservative copies for fixed-position masks and one-hot feedback"), global.clone())?;
        for projection_topology in &iteration.conditioning {
            schedule.allocation(
                "feedback-projection",
                MemoryBytes::estimated(
                    0,
                    product(&[rows, projection_topology.output, upper_scalar])?,
                    "feedback projection output before the shared stack",
                ),
                global.clone(),
            )?;
        }
        schedule.allocation(
            "feedback-transform",
            MemoryBytes::estimated(
                0,
                add(
                    product(&[rows, iteration.intermediate_size, upper_scalar, 2])?,
                    product(&[rows, topology.hidden_size, upper_scalar, 4])?,
                )?,
                "soft embedding, feedback normalization and gated-product intermediates",
            ),
            global.clone(),
        )?;
    }
    let live_scratch = execution
        .workspace_overlap
        .live_layer_scratch_percent
        .filter(|_| !topology.eager_layer_workspace && copies.is_some());
    let mut max_layer = 0u64;
    let mut attention_scratch = MemoryBytes::exact(0);
    let mut transient_pending = BTreeSet::new();
    for (index, layer) in topology.layers.iter().enumerate() {
        let hold = ResourceLifetime::Evaluation(id(format!("layer-{index}")));
        let transient = ResourceLifetime::Evaluation(id(format!("transient-layer-{index}")));
        if let Some(copies) = copies {
            if index as u64 >= copies {
                schedule
                    .plan
                    .events
                    .push(ResourceLifetimeEvent::Evaluate(id(format!(
                        "layer-{}",
                        index as u64 - copies
                    ))));
            }
        }
        if let Some(copies) = copies {
            if index as u64 >= copies && transient_pending.remove(&(index - copies as usize)) {
                schedule
                    .plan
                    .events
                    .push(ResourceLifetimeEvent::Evaluate(id(format!(
                        "transient-layer-{}",
                        index as u64 - copies
                    ))));
            }
        }
        let layer_start = schedule.plan.events.len();
        let mut completed_scratch = 0;
        let charge = |schedule: &mut Schedule,
                      name: &str,
                      lower: u64,
                      upper: u64|
         -> Result<(), CapabilityError> {
            schedule.allocation(name, MemoryBytes::estimated(lower, upper, "reusable module outputs and calibrated native intermediates; lazy graph retention envelope"), hold.clone())
        };
        // Norm and residual outputs come from the construction's actual invocation
        // count, not a family-specific aggregate hidden-width formula.
        let hidden_outputs = add(layer.normalization_count, 2)?;
        charge(
            &mut schedule,
            "normalization-and-residual",
            0,
            product(&[rows, topology.hidden_size, hidden_outputs, upper_scalar])?,
        )?;
        if layer.auxiliary_row_elements > 0 {
            charge(
                &mut schedule,
                "auxiliary-row-activations",
                0,
                product(&[rows, layer.auxiliary_row_elements, upper_scalar.max(4)])?,
            )?;
        }
        for projection_spec in layer
            .input_projections
            .iter()
            .chain(&layer.auxiliary_projections)
        {
            charge(
                &mut schedule,
                "input-fusion-projection",
                output_bytes(&projection(projection_spec, rows, scalar))?,
                product(&[
                    rows,
                    add(projection_spec.input, projection_spec.output)?,
                    upper_scalar,
                ])?,
            )?;
        }
        let charge_projection =
            |schedule: &mut Schedule,
             p: &ProjectionTopology,
             lifetime: &ResourceLifetime,
             output_element: Option<TensorElementType>| {
                schedule.allocation(
                    "mixer-projection",
                    MemoryBytes::estimated(
                        output_bytes(&projection(p, rows, output_element.unwrap_or(scalar)))?,
                        product(&[
                            rows,
                            p.output,
                            output_element.map(element_bytes).unwrap_or(upper_scalar),
                        ])?,
                        "selected mixer projection output",
                    ),
                    lifetime.clone(),
                )
            };
        match &layer.mixer {
            TokenMixerTopology::IndexedAttention { projections, .. }
            | TokenMixerTopology::ProjectedConvolution { projections, .. }
            | TokenMixerTopology::LatentAttention { projections, .. }
            | TokenMixerTopology::GatedDelta { projections, .. }
            | TokenMixerTopology::GatedConvolution { projections, .. } => {
                for p in projections {
                    charge_projection(&mut schedule, p, &hold, None)?;
                }
            }
            TokenMixerTopology::Attention { .. } | TokenMixerTopology::Unknown { .. } => {}
        }
        match &layer.mixer {
            TokenMixerTopology::Unknown { reason } => {
                schedule.allocation("token-mixer", MemoryBytes::unknown(reason), hold.clone())?;
            }
            TokenMixerTopology::Attention {
                query_heads,
                kv_heads,
                key_width,
                value_width,
                input_scores,
                float32_attention,
                softcap,
                sinks,
                query_key_normalization,
                rotary,
                output_gate,
                projections,
            } => {
                // A cropped resident cache still owns its backing. Only the
                // kernel's key length shrinks. Keep the absolute mask backing
                // alive separately when the kernel receives a suffix view.
                let window = topology
                    .iterative
                    .as_ref()
                    .filter(|t| t.uses_retained_layer_windows)
                    .and_then(|_| execution.state_layout.layer_layout().get(index))
                    .and_then(|layer| layer.attention())
                    .and_then(|attention| attention.window());
                let absolute_positions = positions;
                let positions = if let Some(window) = window {
                    let keys = positions.min(add(u64::from(window.get() - 1), query)?);
                    if keys < positions {
                        charge(
                            &mut schedule,
                            "absolute-mask-backing",
                            0,
                            product(&[request.batch_size, query, positions, upper_scalar.max(4)])?,
                        )?;
                    }
                    keys
                } else {
                    positions
                };
                if *output_gate {
                    charge(
                        &mut schedule,
                        "attention-output-gate",
                        0,
                        product(&[rows, *query_heads, *value_width, upper_scalar, 2])?,
                    )?;
                }
                let arithmetic = if *float32_attention {
                    AttentionArithmetic::Float32
                } else if *input_scores {
                    AttentionArithmetic::InputScores
                } else {
                    AttentionArithmetic::Fused
                };
                // The selected plain-token flow establishes Q/K/V representation.
                // InputScores returns its value product in that type. Internal
                // score arithmetic and unrelated feed-forward operators have
                // independent workspace allowances.
                let input_score_type =
                    token_operand.filter(|_| arithmetic == AttentionArithmetic::InputScores);
                let independent_join = input_score_type.is_some()
                    && tile_facts.is_some_and(|facts| {
                        query.saturating_mul(positions) > facts.score_tile_elements
                            && facts.full_key_tiles.is_some_and(|full| {
                                full.independent_output_above_rows
                                    .is_some_and(|limit| query > u64::from(limit.get()))
                                    && (positions <= full.max_key_positions
                                        || full.key_blocks.is_some())
                            })
                    });
                let private_query = independent_join
                    && topology
                        .token_attention
                        .as_ref()
                        .is_some_and(|flow| flow.private_query_path);
                for (ordinal, p) in projections.iter().enumerate() {
                    let lifetime = if ordinal == 0 && private_query {
                        &transient
                    } else {
                        &hold
                    };
                    // This flow proves the Q/K/V representation. A fused gate
                    // or the final output projection can have other arithmetic.
                    let projected_operand = input_score_type.filter(|_| {
                        ordinal + 1 < projections.len()
                            && !*output_gate
                            && p.arithmetic == oi_kit_inference_nn::LinearArithmetic::Native
                    });
                    charge_projection(&mut schedule, p, lifetime, projected_operand)?;
                }
                let invocation = MechanismInvocation::Attention {
                    batch: request.batch_size,
                    query_heads: *query_heads,
                    kv_heads: *kv_heads,
                    queries: query,
                    keys: positions,
                    key_width: *key_width,
                    value_width: *value_width,
                    element: input_score_type.unwrap_or(scalar),
                    arithmetic,
                    softcap: *softcap,
                    sinks: *sinks,
                };
                let payload = output_bytes(&invocation)?;
                charge(
                    &mut schedule,
                    "attention-output",
                    payload,
                    product(&[
                        rows,
                        *query_heads,
                        *value_width,
                        input_score_type.map(element_bytes).unwrap_or(upper_scalar),
                    ])?,
                )?;
                let transform_bytes = |heads| {
                    product(&[
                        rows,
                        heads,
                        *key_width,
                        operand_bytes.unwrap_or(upper_scalar),
                    ])
                };
                for (enabled, name) in [
                    (*query_key_normalization, "query-key-normalization"),
                    (*rotary, "rotary-outputs"),
                ] {
                    if enabled {
                        // State or published views can retain transformed keys.
                        let retained_heads = if private_query {
                            schedule.allocation(
                                name,
                                MemoryBytes::estimated(
                                    0,
                                    transform_bytes(*query_heads)?,
                                    "private query transform",
                                ),
                                transient.clone(),
                            )?;
                            *kv_heads
                        } else {
                            add(*query_heads, *kv_heads)?
                        };
                        charge(&mut schedule, name, 0, transform_bytes(retained_heads)?)?;
                    }
                }
                if *float32_attention && scalar_bytes < 4 {
                    let query_width = mul(*query_heads, add(*key_width, *value_width)?)?;
                    let kv_width = mul(*kv_heads, add(*key_width, *value_width)?)?;
                    let kv_rows = mul(request.batch_size, positions)?;
                    charge(
                        &mut schedule,
                        "attention-fp32-operands",
                        0,
                        mul(add(mul(rows, query_width)?, mul(kv_rows, kv_width)?)?, 4)?,
                    )?;
                }
                if *input_scores || *float32_attention || *softcap {
                    // Native selected score kernels borrow broadcast visibility.
                    // A cropped shared-head suffix already has a separately
                    // charged absolute backing through the layer lifetime.
                    let mask_heads = if topology
                        .token_attention
                        .as_ref()
                        .is_some_and(|flow| flow.shared_head_visibility)
                    {
                        u64::from(positions == absolute_positions)
                    } else {
                        *query_heads
                    };
                    let bytes = explicit_attention(
                        tile_facts,
                        ExplicitAttentionGeometry {
                            batch: request.batch_size,
                            heads: *query_heads,
                            expanded_width: mul(*query_heads, (*key_width).max(*value_width))?,
                            mask_heads,
                            key_width: Some(*key_width),
                            operand_type: token_operand,
                            plain_scores: !*softcap && !*sinks,
                            physical_kv_width: Some(mul(
                                *kv_heads,
                                (*key_width).max(*value_width),
                            )?),
                            queries: query,
                            keys: positions,
                            arithmetic,
                        },
                        if let Some(dtype) = input_score_type {
                            element_bytes(dtype)
                        } else if topology.selected_parameter_promotion_bytes.is_some()
                            || !*input_scores
                        {
                            upper_scalar
                        } else {
                            scalar_bytes
                        },
                    )?;
                    let bytes = if arithmetic == AttentionArithmetic::InputScores {
                        bytes.excluding_charged_output(payload)
                    } else {
                        bytes
                    };
                    if let (Some(upper), Some(retained)) =
                        (bytes.total.upper_bytes, bytes.retained_outputs)
                    {
                        // The join is still lazy when the final tile batch settles.
                        // Its inputs expire only at a subsequent downstream evaluation.
                        schedule.allocation(
                            "completed-attention-outputs",
                            MemoryBytes::estimated(
                                0,
                                retained,
                                "completed tile backing and reductions beyond the charged output",
                            ),
                            if independent_join {
                                transient.clone()
                            } else {
                                hold.clone()
                            },
                        )?;
                        // Short full-key calls can stay lazy until the next
                        // synchronous layer consumes their output.
                        let scratch = MemoryBytes {
                            upper_bytes: Some(upper - retained),
                            ..bytes.total
                        };
                        if bytes.evaluates_inputs {
                            completed_scratch = upper - retained;
                            let invocation = id(format!("attention-evaluation-{index}"));
                            schedule.allocation(
                                "explicit-attention",
                                scratch,
                                ResourceLifetime::Evaluation(invocation.clone()),
                            )?;
                            schedule.finish_invocation(invocation, &mut transient_pending);
                            if independent_join {
                                transient_pending.insert(index);
                            }
                        } else {
                            schedule.allocation(
                                "explicit-attention",
                                scratch,
                                transient.clone(),
                            )?;
                            transient_pending.insert(index);
                        }
                    } else {
                        schedule.allocation("explicit-attention", bytes.total, hold.clone())?;
                    }
                } else {
                    let scratch = attention_scratch_bytes(
                        execution,
                        request.batch_size,
                        *query_heads,
                        query,
                        positions,
                        *value_width,
                    )?;
                    attention_scratch = attention_scratch.maximum(&scratch);
                }
            }
            TokenMixerTopology::LatentAttention {
                heads,
                query_rank,
                latent,
                non_rotary,
                rotary,
                value,
                absorbed,
                input_scores,
                ..
            } => {
                let key_channels = if *absorbed { *latent } else { *non_rotary };
                let attended_channels = if *absorbed { *latent } else { *value };
                let keys = mul(request.batch_size, positions)?;
                let q_width = mul(*heads, add(key_channels, *rotary)?)?;
                let values = mul(*heads, attended_channels)?;
                // Normalized latent, rotary results, joined queries and attended head outputs.
                let current = add(
                    add(
                        add(*latent, query_rank.unwrap_or(0))?,
                        mul(add(*heads, 1)?, *rotary)?,
                    )?,
                    add(q_width, values)?,
                )?;
                charge(
                    &mut schedule,
                    "latent-attention-query-and-output",
                    0,
                    product(&[rows, current, upper_scalar])?,
                )?;
                let frontier = if *absorbed {
                    // Both packed bank projections see one input row per head. The
                    // ordinary projection accounting above already includes one row.
                    let additional =
                        product(&[rows, heads - 1, *heads, add(*latent, *value)?, upper_scalar])?;
                    charge(&mut schedule, "group-diagonal-projections", 0, additional)?;
                    add(*latent, *rotary)?
                } else {
                    // A decode call reconstructs historical keys and values as well.
                    let reconstructed = mul(*heads, add(*non_rotary, *value)?)?;
                    charge(
                        &mut schedule,
                        "cached-latent-reconstruction",
                        0,
                        product(&[keys - rows, reconstructed, upper_scalar])?,
                    )?;
                    // Expanded rotary keys are joined to the non-rotary keys.
                    mul(*heads, add(*non_rotary, mul(2, *rotary)?)?)?
                };
                charge(
                    &mut schedule,
                    "latent-attention-keys",
                    0,
                    product(&[keys, frontier, upper_scalar])?,
                )?;
                if *input_scores {
                    let bytes = explicit_attention(
                        tile_facts,
                        ExplicitAttentionGeometry {
                            batch: request.batch_size,
                            heads: *heads,
                            mask_heads: *heads,
                            key_width: None,
                            operand_type: None,
                            plain_scores: true,
                            physical_kv_width: None,
                            expanded_width: mul(
                                *heads,
                                add(key_channels, *rotary)?.max(attended_channels),
                            )?,
                            queries: query,
                            keys: positions,
                            arithmetic: AttentionArithmetic::InputScores,
                        },
                        if topology.selected_parameter_promotion_bytes.is_some() {
                            upper_scalar
                        } else {
                            scalar_bytes
                        },
                    )?;
                    let bytes =
                        bytes.excluding_charged_output(product(&[rows, values, scalar_bytes])?);
                    schedule.allocation("explicit-attention", bytes.total, hold.clone())?;
                } else {
                    let scratch = attention_scratch_bytes(
                        execution,
                        request.batch_size,
                        *heads,
                        query,
                        positions,
                        attended_channels,
                    )?;
                    attention_scratch = attention_scratch.maximum(&scratch);
                }
            }
            TokenMixerTopology::IndexedAttention {
                query_heads,
                kv_heads,
                head_width,
                max_slots,
                selection_workspace_bytes,
                serial_rows,
                ..
            } => {
                // Invalid positions still occupy padded gather, score and mask slots.
                let slots = *max_slots;
                // Gather, reorder and mask both K/V banks; allow expanded FP32 Q-head
                // operands and scores. Completed row outputs survive concatenation.
                let gather = product(&[slots, *kv_heads, *head_width, 4, 8])?;
                let attention = product(&[slots, *query_heads, add(*head_width, 2)?, 4, 4])?;
                let simultaneous = if *serial_rows {
                    request.batch_size
                } else {
                    rows
                };
                let scratch = mul(simultaneous, add(gather, attention)?)?;
                charge(
                    &mut schedule,
                    "indexed-selection",
                    0,
                    *selection_workspace_bytes,
                )?;
                charge(&mut schedule, "indexed-attention", 0, scratch)?;
                charge(
                    &mut schedule,
                    "indexed-outputs",
                    0,
                    product(&[rows, *query_heads, *head_width, 4, 4])?,
                )?;
            }
            TokenMixerTopology::ProjectedConvolution {
                channels,
                kernel,
                dilation,
                ..
            } => {
                charge(
                    &mut schedule,
                    "lexical-convolution",
                    0,
                    convolution_intermediates(
                        request.batch_size,
                        query,
                        *channels,
                        *kernel,
                        *dilation,
                        upper_scalar.max(4),
                    )?,
                )?;
            }
            TokenMixerTopology::GatedDelta {
                scan,
                value_heads,
                key_width,
                value_width,
                convolution_channels,
                kernel,
                ..
            } => {
                charge(
                    &mut schedule,
                    "recurrent-convolution-output",
                    product(&[rows, *convolution_channels, scalar_bytes])?,
                    convolution_intermediates(
                        request.batch_size,
                        query,
                        *convolution_channels,
                        *kernel,
                        1,
                        upper_scalar,
                    )?,
                )?;
                charge(
                    &mut schedule,
                    "recurrent-normalized-query-key",
                    0,
                    product(&[rows, *value_heads, *key_width, 4, 2])?,
                )?;
                let output = product(&[rows, *value_heads, *value_width, 4])?;
                // The returned sequence and optional dtype cast can remain live
                // after the scan completes. Installed matrix state is separate.
                charge(&mut schedule, "gated-delta-output", output, mul(output, 2)?)?;
                let scratch = match scan {
                    Some(scan) => {
                        let upper = scan
                            .scratch_upper_bytes(
                                request.batch_size,
                                query,
                                *value_heads,
                                *key_width,
                                *value_width,
                            )
                            .ok_or(CapabilityError::ArithmeticOverflow {
                                operation: "gated-delta scan workspace",
                            })?;
                        MemoryBytes::estimated(0, upper,
                            "FP32 scan operands, layout copies, sequence assembly and intermediate state versions")
                    }
                    None => MemoryBytes::unknown(
                        "selected gated-delta scan scratch and retention unavailable",
                    ),
                };
                use oi_kit_inference_core::recurrent::GatedDeltaScanWorkspace;
                if matches!(scan, Some(GatedDeltaScanWorkspace::Packed)) {
                    // A narrowed matrix view retains the previous launch's FP32 sequence
                    // until this layer replaces its state. This backing outlives layer scratch.
                    let previous_tokens = positions
                        .saturating_sub(query)
                        .min(request.input.model_positions.max(1));
                    schedule.global_allocation(
                        "sequence-backed-scan-state",
                        MemoryBytes::estimated(
                            0,
                            product(&[
                                request.batch_size,
                                previous_tokens,
                                *value_heads,
                                *value_width,
                                4,
                            ])?,
                            "sequence sharing incoming recurrent state backing",
                        ),
                        global.clone(),
                    )?;
                }
                if matches!(
                    scan,
                    Some(GatedDeltaScanWorkspace::Chunked(_) | GatedDeltaScanWorkspace::Eager)
                ) && query > 1
                {
                    completed_scratch = scratch.upper_bytes.unwrap_or(0);
                    let invocation = id(format!("scan-evaluation-{index}"));
                    schedule.allocation(
                        "gated-delta-scratch",
                        scratch,
                        ResourceLifetime::Evaluation(invocation.clone()),
                    )?;
                    schedule.finish_invocation(invocation, &mut transient_pending);
                } else {
                    schedule.allocation("gated-delta-scratch", scratch, hold.clone())?;
                }
            }
            TokenMixerTopology::GatedConvolution {
                channels,
                kernel,
                dilation,
                ..
            } => {
                let invocation = MechanismInvocation::Convolution {
                    arithmetic: oi_kit_inference_nn::ConvolutionArithmetic::Native,
                    bias: false,
                    batch: request.batch_size,
                    tokens: query,
                    channels: *channels,
                    kernel: *kernel,
                    dilation: *dilation,
                    element: scalar,
                };
                let payload = output_bytes(&invocation)?;
                charge(
                    &mut schedule,
                    "convolution-output",
                    payload,
                    product(&[rows, *channels, upper_scalar])?,
                )?;
                // Gated inputs and padded/contiguous backing may be retained by
                // history views. Keep those owners; only unfolded convolution
                // scratch and the contiguous kernel use the transient frontier.
                let intermediates = convolution_intermediates(
                    request.batch_size,
                    query,
                    *channels,
                    *kernel,
                    *dilation,
                    upper_scalar,
                )?;
                let scratch = product(&[
                    request.batch_size,
                    *channels,
                    add(mul(query, *kernel)?, *kernel)?,
                    upper_scalar,
                ])?;
                charge(
                    &mut schedule,
                    "convolution-retained-inputs",
                    0,
                    intermediates - scratch,
                )?;
                schedule.allocation(
                    "convolution-scratch",
                    MemoryBytes::estimated(
                        0,
                        scratch,
                        "unfolded convolution and contiguous kernel scratch",
                    ),
                    transient.clone(),
                )?;
                transient_pending.insert(index);
            }
        }
        for branch in layer.feed_forward.components() {
            match branch {
                FeedForwardTopology::Gated {
                    intermediate_size,
                    projections,
                } => {
                    transient_pending.insert(index);
                    for (projection_index, p) in projections.iter().enumerate() {
                        schedule.allocation(
                            "feed-forward-projection",
                            MemoryBytes::estimated(
                                output_bytes(&projection(p, rows, scalar))?,
                                product(&[rows, p.output, upper_scalar])?,
                                "gated feed-forward projection; final output remains owner-held",
                            ),
                            if projection_index + 1 == projections.len() {
                                hold.clone()
                            } else {
                                transient.clone()
                            },
                        )?;
                    }
                    schedule.allocation(
                    "gated-product",
                    MemoryBytes::estimated(
                        0,
                        product(&[rows, *intermediate_size, upper_scalar])?,
                        "gated feed-forward intermediate consumed before a later input evaluation",
                    ),
                    transient.clone(),
                )?;
                }
                FeedForwardTopology::Routed {
                    experts,
                    selected,
                    intermediate_size,
                    router,
                    projections,
                } => {
                    let indexed_windows = indexed_reduction_windows(
                        topology,
                        token_operand,
                        projections,
                        rows,
                        *selected,
                        *intermediate_size,
                    );
                    // The F32 fused GELU emits contiguous rows directly usable
                    // by the affine down projection.
                    let fused_gelu_windows = indexed_windows.filter(|_| {
                        token_operand == Some(TensorElementType::F32)
                            && rows
                                .checked_mul(*selected)
                                .and_then(|n| n.checked_mul(*intermediate_size))
                                .is_some_and(|n| i32::try_from(n).is_ok())
                    });
                    let borrows_gate_up = fused_gelu_windows.is_some()
                        && topology
                            .token_attention
                            .as_ref()
                            .and_then(|flow| flow.indexed_expert_reduction)
                            .is_some_and(|policy| policy.strided_affine_gelu);
                    let routing_lifetime = if indexed_windows.is_some() {
                        &transient
                    } else {
                        &hold
                    };
                    schedule.allocation(
                        "router-projection",
                        MemoryBytes::estimated(
                            output_bytes(&projection(router, rows, scalar))?,
                            product(&[rows, *experts, upper_scalar])?,
                            "router projection before scoring and selection",
                        ),
                        routing_lifetime.clone(),
                    )?;
                    schedule.allocation(
                        "expert-routing",
                        MemoryBytes::estimated(
                            0,
                            add(
                                product(&[rows, *experts, 8])?,
                                product(&[rows, *selected, 16])?,
                            )?,
                            "router scores, probabilities and sorted routes",
                        ),
                        routing_lifetime.clone(),
                    )?;
                    transient_pending.insert(index);
                    // Selected indexed banks preserve the gathered token dtype in
                    // the gate/up projection and round the down projection to it.
                    // GELU arithmetic and native layouts have independent allowances.
                    let bank_element = token_operand.filter(|_| indexed_windows.is_some());
                    let output_width = bank_element.map(element_bytes).unwrap_or(upper_scalar);
                    for (ordinal, p) in projections.iter().enumerate() {
                        if p.shared_affine_gather_companions > 0 {
                            let oi_kit_inference_checkpoint::LinearFormat::Affine(q) = p.format
                            else {
                                return Err(invalid(
                                    "shared affine gather requires an affine projection",
                                ));
                            };
                            let group = u64::try_from(q.group_size)
                                .map_err(|_| invalid("invalid affine group size"))?;
                            if group <= 16
                                || !p.input.is_multiple_of(group)
                                || p.shared_affine_gather_companions > 2
                            {
                                return Err(invalid("invalid shared affine gather geometry"));
                            }
                            let cast_bytes = product(&[
                                *experts,
                                p.output,
                                p.input / group,
                                4,
                                u64::from(p.shared_affine_gather_companions),
                            ])?;
                            schedule.allocation(
                                "expert-companion-casts",
                                MemoryBytes::estimated(
                                    0,
                                    cast_bytes,
                                    "one FP32 destination per promotable companion across all projection windows",
                                ),
                                transient.clone(),
                            )?;
                        }
                        let invocation = MechanismInvocation::ExpertDispatch {
                            rows,
                            experts: *experts,
                            selected: *selected,
                            input: p.input,
                            output: p.output,
                            format: p.format,
                            element: bank_element.unwrap_or(scalar),
                        };
                        let output = output_bytes(&invocation)?;
                        let final_bank = ordinal + 1 == projections.len();
                        let compact = indexed_windows.filter(|_| final_bank);
                        let projected = product(&[rows, *selected, p.output, output_width])?;
                        let layout = match compact {
                            Some(windows) => {
                                // Only the independently allocated result survives evaluation.
                                // A concatenation can overlap all of its window results.
                                let token_rows = product(&[rows, p.output, output_width])?;
                                schedule.allocation(
                                    "expert-token-output",
                                    MemoryBytes::estimated(
                                        output,
                                        token_rows,
                                        "combined token-row result",
                                    ),
                                    hold.clone(),
                                )?;
                                add(
                                    if windows > 1 { token_rows } else { 0 },
                                    product(&[rows, *selected, 32])?,
                                )?
                            }
                            None if ordinal == 0 && borrows_gate_up => 0,
                            None => product(&[rows, *selected, p.output, upper_scalar])?,
                        };
                        // Without an independent token-row result the published slots or
                        // their views can keep the final bank backing alive.
                        let lifetime = if final_bank && compact.is_none() {
                            &hold
                        } else {
                            &transient
                        };
                        let prepared_input = if final_bank && fused_gelu_windows.is_some() {
                            0
                        } else {
                            use oi_kit_inference_checkpoint::LinearFormat;
                            let slots = mul(rows, *selected)?;
                            let mut row_bytes = mul(p.input, upper_scalar)?;
                            // A route window can only have fewer selections than the
                            // complete invocation. Unproven dtype paths may use BF16.
                            if let Some(panel) = topology.bf16_expert_panel.filter(|panel| {
                                bank_element != Some(TensorElementType::F32)
                                    && (p.format == LinearFormat::Dense
                                        || p.format.requires_global_scale())
                                    && panel.supports_shape(*experts, slots, p.input, p.output)
                            }) {
                                let block = u64::from(panel.block_width.get());
                                let packed = mul(p.input.div_ceil(block), block)?;
                                row_bytes = row_bytes.max(mul(add(p.input, packed)?, 2)?);
                            }
                            mul(slots, row_bytes)?
                        };
                        schedule.allocation(
                            "expert-projection",
                            MemoryBytes::estimated(
                                if compact.is_some() { 0 } else { output },
                                add(prepared_input, add(projected, layout)?)?,
                                "selected rows, bank projection output and layout workspace",
                            ),
                            lifetime.clone(),
                        )?;
                    }
                    schedule.allocation(
                        "expert-gated-product",
                        MemoryBytes::estimated(
                            0,
                            match fused_gelu_windows {
                                Some(windows) => add(
                                    product(&[rows, *selected, *intermediate_size, 4])?,
                                    product(&[windows, 5, 4])?, // scalar kernel arguments
                                )?,
                                None => product(&[
                                    rows,
                                    *selected,
                                    *intermediate_size,
                                    upper_scalar,
                                    2,
                                ])?,
                            },
                            "expanded expert activations consumed by the output projection",
                        ),
                        transient.clone(),
                    )?;
                }
                FeedForwardTopology::None => {}
                FeedForwardTopology::Additive { .. } => unreachable!("components returns leaves"),
                FeedForwardTopology::Unknown { reason } => schedule.allocation(
                    "feed-forward",
                    MemoryBytes::unknown(reason),
                    hold.clone(),
                )?,
            }
        }
        if let FeedForwardTopology::Additive { branches } = &layer.feed_forward {
            let _ = branches;
            charge(
                &mut schedule,
                "feed-forward-addition",
                0,
                product(&[
                    rows,
                    topology.hidden_size,
                    upper_scalar,
                    layer.feed_forward.components().len() as u64 - 1,
                ])?,
            )?;
        }
        let events = &mut schedule.plan.events[layer_start..];
        if let Some(percent) = live_scratch {
            reserve_live_layer_scratch(events, &hold, &transient, percent)?;
        } else if copies.is_some_and(|count| count > layers) {
            let mut layer_upper = 0u64;
            for event in events {
                if let ResourceLifetimeEvent::Acquire(description) = event {
                    for allocation in &description.resources.allocations {
                        if let ResourceSize::Fixed { extent } = &allocation.size {
                            layer_upper =
                                add(layer_upper, extent.capacity.upper_bytes.unwrap_or(0))?;
                        }
                    }
                }
            }
            // Synchronously evaluated scratch cannot occupy extra layer sets.
            max_layer = max_layer.max(layer_upper - completed_scratch);
        }
    }
    // Extra equivalent layer sets are explicit calibration, not invented copies
    // of parameter/state storage. Missing graph retention remains unbounded.
    if live_scratch.is_none() && copies.is_none_or(|copies| copies > layers) {
        schedule.global_allocation(
            "additional-lazy-overlap",
            MemoryBytes {
                lower_bytes: 0,
                upper_bytes: copies
                    .map(|copies| mul(max_layer, copies - layers))
                    .transpose()?,
                kind: ObservationKind::Estimated,
                detail: execution.workspace_overlap.detail.clone(),
            },
            global.clone(),
        )?;
    }
    schedule.global_allocation("attention-scratch", attention_scratch, global.clone())?;
    let hidden_state_output = phase.encodes_context()
        && topology
            .iterative
            .as_ref()
            .is_some_and(|t| t.context_returns_hidden_states);
    let logits_rows = if hidden_state_output {
        0
    } else {
        mul(
            mul(request.batch_size, topology.output_invocations)?,
            if topology.iterative.is_some() || execution.logits == LogitsWorkspace::EveryPosition {
                query
            } else {
                1
            },
        )?
    };
    let normalized_rows = if hidden_state_output {
        rows
    } else {
        logits_rows
    };
    schedule.allocation(
        "final-normalization",
        MemoryBytes::estimated(
            product(&[normalized_rows, topology.hidden_size, scalar_bytes])?,
            product(&[normalized_rows, topology.hidden_size, upper_scalar])?,
            "normalization of the returned hidden states or selected readout rows",
        ),
        global.clone(),
    )?;
    if logits_rows > 0 {
        let logits = output_bytes(&projection(&topology.output, logits_rows, scalar))?;
        schedule.allocation(
            "logits-projection",
            MemoryBytes::estimated(
                logits,
                product(&[logits_rows, topology.output.output, upper_scalar])?,
                "selected vocabulary projection rows and possible arithmetic promotion",
            ),
            global.clone(),
        )?;
        if topology.output_softcap {
            schedule.allocation(
                "output-softcap",
                MemoryBytes::estimated(
                    0,
                    product(&[logits_rows, topology.vocabulary_size, upper_scalar, 3])?,
                    "output softcap divide, tanh and multiply invocation envelope",
                ),
                global.clone(),
            )?;
        }
        schedule.allocation("sampling", MemoryBytes::estimated(0, product(&[logits_rows, topology.vocabulary_size, 4])?, "legacy portable float32 probability allowance; native sampling scratch is covered by backend overhead calibration"), global.clone())?;
    }
    let (credit, projection_scratch, projection_details) =
        crate::projection_memory::refine(topology, phase, rows, logits_rows)?;
    if !projection_details.is_empty() {
        schedule.global_allocation(
            "covered-projection-workspace",
            MemoryBytes {
                lower_bytes: 0,
                upper_bytes: copies
                    .map(|copies| {
                        add(
                            projection_scratch,
                            mul(projection_scratch, copies.saturating_sub(layers))?
                                .div_ceil(layers),
                        )
                    })
                    .transpose()?,
                kind: ObservationKind::Estimated,
                detail: format!(
                    "{}; summed native payload plus existing concurrent-layer workspace calibration",
                    projection_details.join("; ")
                ),
            },
            global.clone(),
        )?;
    }
    if let Some(parameters) = topology.selected_parameter_promotion_bytes {
        let parameters = parameters
            .checked_sub(credit)
            .ok_or_else(|| invalid("projection promotion credit exceeds selected task payload"))?;
        schedule.global_allocation(
            "uncached-parameter-conversions",
            parameter_conversions(parameters, layers, copies, persistent)?,
            global.clone(),
        )?;
    }
    schedule.global_allocation(
        "cache-update",
        cache_replacement(&execution.cache_update, persistent),
        global,
    )?;
    Ok(schedule.plan)
}

/// Attach opaque native scratch capacity to the same lifetime as the activation
/// that requires it. Request-global reservations and completed kernel workspace
/// already have separate allowances. Logical tensor payloads stay exact.
fn reserve_live_layer_scratch(
    events: &mut [ResourceLifetimeEvent],
    retained: &ResourceLifetime,
    pending: &ResourceLifetime,
    percent: std::num::NonZeroU8,
) -> Result<(), CapabilityError> {
    for event in events {
        let ResourceLifetimeEvent::Acquire(description) = event else {
            continue;
        };
        for allocation in &mut description.resources.allocations {
            let holds = &description.lifetimes[&allocation.identity];
            if !(holds.contains(retained) || holds.contains(pending)) {
                continue;
            }
            let ResourceSize::Fixed { extent } = &mut allocation.size else {
                continue;
            };
            let capacity = &mut extent.capacity;
            if let Some(bytes) = capacity.upper_bytes {
                let extra = (u128::from(bytes) * u128::from(percent.get())).div_ceil(100);
                capacity.upper_bytes =
                    Some(u64::try_from(u128::from(bytes) + extra).map_err(|_| {
                        CapabilityError::ArithmeticOverflow {
                            operation: "live layer scratch capacity",
                        }
                    })?);
                capacity.detail = format!("{} plus {percent}% live layer scratch", capacity.detail);
            }
        }
    }
    Ok(())
}

pub(crate) fn workspace(
    phase: MemoryPhase,
    execution: &ExecutionMemoryPlan,
    request: &GenerationMemoryRequest,
    positions: u64,
    query: u64,
    persistent: std::ops::RangeInclusive<u64>,
) -> Result<MemoryBytes, CapabilityError> {
    let peak_at = |frontier| {
        let plan = describe_text_workspace_for_phase(
            phase,
            execution,
            request,
            frontier,
            query,
            persistent.clone(),
        )?;
        workspace_peak(&plan)
    };
    let mut peak = peak_at(positions)?;
    // Prefill already visits each relevant full-chunk frontier. The other
    // phases bound a horizon, whose earlier tile batches may stay lazy.
    if query == 0 || phase == MemoryPhase::Prefill {
        return Ok(peak);
    }
    let canvas = execution
        .execution_topology
        .as_ref()
        .and_then(|topology| topology.iterative.as_ref())
        .filter(|_| !phase.encodes_context())
        .map_or(0, |iteration| iteration.query_rows);
    let extra = additional_canvas_keys(phase, canvas);
    let last = add(positions, extra)?;
    let rows = query.max(canvas);
    // Explicit refinement already includes the tentative rows in its frontier.
    // The commitment schedule may advance by less than a whole canvas.
    let first = request
        .input
        .model_positions
        .saturating_add(if phase == MemoryPhase::Refinement {
            rows
        } else {
            extra
        })
        .max(rows)
        .max(1)
        .min(last);
    if first < last {
        for &keys in
            full_key_frontiers(std::slice::from_ref(execution), first, last, 1, rows)?.range(..last)
        {
            let at = peak_at(keys - extra)?;
            peak.upper_bytes = peak.maximum(&at).upper_bytes;
        }
    }
    Ok(peak)
}

fn workspace_peak(plan: &ResourceLifetimePlan) -> Result<MemoryBytes, CapabilityError> {
    let report = compose_resource_peaks(plan).map_err(|e| invalid(e.to_string()))?;
    if report.pools.is_empty() && report.missing.is_empty() {
        return Ok(MemoryBytes::exact(0));
    }
    let mut missing = report.missing.clone();
    for event in &plan.events {
        if let ResourceLifetimeEvent::Acquire(description) = event {
            for allocation in &description.resources.allocations {
                if let ResourceSize::Fixed { extent } = &allocation.size {
                    if extent.capacity.upper_bytes.is_none() {
                        missing.push(extent.capacity.detail.clone());
                    }
                }
            }
        }
    }
    missing.sort();
    missing.dedup();
    let peak = report
        .pools
        .first()
        .ok_or_else(|| invalid("workspace resource plan has no execution pool"))?;
    Ok(MemoryBytes {
        lower_bytes: peak.peak.capacity.lower_bytes,
        upper_bytes: peak.peak.capacity.upper_bytes,
        kind: ObservationKind::Estimated,
        detail: if missing.is_empty() {
            "generic mechanism calibration composed with explicit lazy-evaluation lifetimes".into()
        } else {
            missing.join("; ")
        },
    })
}

/// Shared calibration for materialized or fused score arithmetic. Selection
/// determines whether the score matrix is a real payload or only an upper bound.
fn attention_scratch_bytes(
    execution: &ExecutionMemoryPlan,
    batch: u64,
    heads: u64,
    queries: u64,
    keys: u64,
    value_width: u64,
) -> Result<MemoryBytes, CapabilityError> {
    let selected = &execution.attention;
    let fused = execution
        .input_score_attention_mechanism
        .and_then(|m| m.fused);
    Ok(match (selected, fused) {
        (AttentionWorkspace::ScoreMatrixUpperBound, Some(facts)) => {
            let scores = product(&[queries, keys, facts.score_bytes])?;
            let partitions = keys.div_ceil(u64::from(facts.keys_per_partition.get()));
            let partial = add(
                facts.partition_bytes,
                mul(value_width, facts.value_element_bytes)?,
            )?;
            let per_head = add(scores, mul(partitions, partial)?)?;
            MemoryBytes::estimated(
                0,
                product(&[batch, heads, per_head])?,
                "native fused attention scores and partition reductions",
            )
        }
        (AttentionWorkspace::Materialized | AttentionWorkspace::ScoreMatrixUpperBound, _) => {
            let upper = product(&[batch, heads, queries, keys, 8])?;
            MemoryBytes::estimated(
                if matches!(selected, AttentionWorkspace::Materialized) {
                    upper
                } else {
                    0
                },
                upper,
                "calibrated float32 score/probability upper envelope for selected attention",
            )
        }
        (AttentionWorkspace::Fused { scratch }, _) => scratch.clone(),
        (AttentionWorkspace::Unknown, _) => {
            MemoryBytes::unknown("attention kernel workspace unavailable")
        }
    })
}

/// Gates, padded input and its contiguous copy, unfolded native convolution and
/// contiguous kernel. Input projection and convolution output are separate.
fn convolution_intermediates(
    batch: u64,
    queries: u64,
    channels: u64,
    kernel: u64,
    dilation: u64,
    scalar: u64,
) -> Result<u64, CapabilityError> {
    if kernel == 0 || dilation == 0 {
        return Err(invalid("convolution kernel and dilation must be positive"));
    }
    let padded = add(queries, mul(kernel - 1, dilation)?)?;
    let rows = add(
        add(mul(queries, 2)?, mul(padded, 2)?)?,
        add(mul(queries, kernel)?, kernel)?,
    )?;
    product(&[batch, channels, rows, scalar])
}

fn parameter_conversions(
    parameters: u64,
    layers: u64,
    copies: Option<u64>,
    persistent: u64,
) -> Result<MemoryBytes, CapabilityError> {
    let layers = layers.max(1);
    let upper = copies
        .map(|copies| {
            add(
                add(
                    parameters,
                    mul(parameters, copies.saturating_sub(layers))?.div_ceil(layers),
                )?,
                mul(persistent, 2)?,
            )
        })
        .transpose()?;
    Ok(MemoryBytes {
        lower_bytes: 0,
        upper_bytes: upper,
        kind: ObservationKind::Estimated,
        detail: "selected-task F32 conversion payload plus promoted state/replacement calibration"
            .into(),
    })
}

fn cache_replacement(selected: &CacheUpdateWorkspace, persistent: u64) -> MemoryBytes {
    match selected {
        CacheUpdateWorkspace::InPlace => MemoryBytes::exact(0),
        CacheUpdateWorkspace::CopyState => MemoryBytes::estimated(
            0,
            persistent,
            "one additional state allocation may overlap the installed cache",
        ),
        CacheUpdateWorkspace::Unknown => MemoryBytes::unknown("cache update overlap unavailable"),
    }
}

/// Only dimensions consumed by the native calibration; aggregate legacy records
/// need not invent KV heads, parameter encodings or other module identities.
struct ExplicitAttentionGeometry {
    batch: u64,
    heads: u64,
    expanded_width: u64,
    physical_kv_width: Option<u64>,
    /// Physical heads of visibility beyond any independently charged backing.
    mask_heads: u64,
    key_width: Option<u64>,
    operand_type: Option<TensorElementType>,
    plain_scores: bool,
    queries: u64,
    keys: u64,
    arithmetic: AttentionArithmetic,
}

struct ExplicitAttentionWorkspace {
    total: MemoryBytes,
    /// Portion of the upper bound that can survive evaluation of the output.
    /// Without this fact the scheduler keeps the entire allowance.
    retained_outputs: Option<u64>,
    /// An evaluation within this invocation also completes its input dependencies.
    evaluates_inputs: bool,
}

impl ExplicitAttentionWorkspace {
    /// InputScores returns the joined tile output. When its logical payload has
    /// a separate charge, exclude those bytes from both the total and its
    /// retained portion. The synchronous scratch allowance stays intact.
    fn excluding_charged_output(mut self, bytes: u64) -> Self {
        if let (Some(total), Some(retained)) =
            (&mut self.total.upper_bytes, &mut self.retained_outputs)
        {
            let shared = bytes.min(*retained);
            *retained -= shared;
            *total -= shared;
        }
        self
    }
}

/// Maximum simultaneous query rows and tiles in a full-key evaluation batch.
struct QueryBatch {
    rows: u64,
    tiles: u64,
    evaluates_inputs: bool,
}

/// An unknown operand can require the laziest of the admissible schedules.
fn full_key_batch(
    facts: InputScoreAttentionMechanism,
    full: FullKeyAttentionTiles,
    geometry: &ExplicitAttentionGeometry,
) -> Result<QueryBatch, CapabilityError> {
    use oi_kit_inference_core::attention::QueryTileMode;
    let query = geometry.queries;
    let keys = geometry.keys;
    if geometry.arithmetic == AttentionArithmetic::Fused
        || mul(query, keys)? <= facts.score_tile_elements
    {
        return Ok(QueryBatch {
            rows: query,
            tiles: 1,
            evaluates_inputs: false,
        });
    }
    let schedule = |mode: QueryTileMode| {
        let (rows, tiles) = mode.geometry(facts, keys, full.max_live_query_tiles);
        // Cap before multiplying so an unused, very large native limit is harmless.
        let evaluates = query.div_ceil(rows) > tiles;
        QueryBatch {
            rows: if evaluates { rows * tiles } else { query },
            tiles: tiles.min(query.div_ceil(rows)),
            evaluates_inputs: evaluates && full.evaluates_input_dependencies,
        }
    };
    let Some(selection) = full.selection else {
        let mut batch = schedule(QueryTileMode::Wide);
        batch.evaluates_inputs &= geometry.arithmetic == AttentionArithmetic::InputScores;
        return Ok(batch);
    };
    let selected = match geometry.arithmetic {
        AttentionArithmetic::Float32 | AttentionArithmetic::BatchedFloat32 => {
            Some(TensorElementType::F32)
        }
        _ => geometry.operand_type,
    };
    let mode = |ordered, bf16| selection.mode(keys, ordered, bf16 && geometry.plain_scores);
    if let Some(dtype) = selected {
        return Ok(schedule(mode(
            dtype == TensorElementType::F32,
            dtype == TensorElementType::Bf16,
        )));
    }
    let ordinary = schedule(QueryTileMode::Ordinary);
    let bf16 = schedule(mode(false, true));
    let ordered = schedule(mode(true, false));
    Ok(QueryBatch {
        rows: ordinary.rows.max(bf16.rows).max(ordered.rows),
        tiles: ordinary.tiles.max(bf16.tiles).max(ordered.tiles),
        evaluates_inputs: ordinary.evaluates_inputs
            && bf16.evaluates_inputs
            && ordered.evaluates_inputs,
    })
}

fn explicit_attention(
    facts: Option<InputScoreAttentionMechanism>,
    geometry: ExplicitAttentionGeometry,
    scalar: u64,
) -> Result<ExplicitAttentionWorkspace, CapabilityError> {
    let ExplicitAttentionGeometry {
        batch,
        heads,
        expanded_width,
        physical_kv_width,
        queries: query,
        keys: positions,
        arithmetic,
        ..
    } = geometry;
    let Some(facts) = facts else {
        return Ok(ExplicitAttentionWorkspace {
            total: MemoryBytes::unknown(
                "input-score attention native tile/retention calibration unavailable",
            ),
            retained_outputs: None,
            evaluates_inputs: false,
        });
    };
    if [
        facts.score_tile_elements,
        facts.max_query_rows,
        facts.key_value_copies,
        facts.score_bytes,
    ]
    .contains(&0)
        || facts.full_key_tiles.is_some_and(|full| {
            [
                full.max_key_positions,
                full.shared_key_value_copies,
                full.max_live_query_tiles,
                full.retained_output_copies,
            ]
            .contains(&0)
                || full.key_blocks.is_some_and(|blocks| {
                    blocks.max_live_row_keys == 0 || blocks.retained_output_bytes_per_element == 0
                })
        })
    {
        return Err(invalid(
            "input-score native tile/retention limits must be positive",
        ));
    }
    if let Some(blocks) = facts
        .full_key_tiles
        .filter(|full| {
            positions > full.max_key_positions && arithmetic != AttentionArithmetic::Fused
        })
        .and_then(|full| full.key_blocks)
    {
        let group = blocks.max_live_row_keys.min(mul(query, positions)?);
        let work_scalar = scalar.max(4);
        // The views keep the full input backing alive. Head expansion inside
        // a native block does not enlarge the backing of the entire prefix.
        // Installed cache capacity and a cropped mask's parent have own charges.
        let (input_width, mask_heads) = if blocks.borrows_input_heads
            && geometry.operand_type.is_some()
            && arithmetic == AttentionArithmetic::InputScores
        {
            (
                physical_kv_width.unwrap_or(expanded_width),
                geometry.mask_heads,
            )
        } else {
            (expanded_width, heads)
        };
        let inputs = product(&[batch, input_width, positions, work_scalar, 2])?;
        let mask = product(&[batch, mask_heads, query, positions, work_scalar])?;
        let layouts = product(&[
            batch,
            expanded_width,
            group,
            work_scalar,
            facts.key_value_copies,
        ])?;
        let scores = product(&[batch, heads, group, facts.score_bytes])?;
        let retained = product(&[
            batch,
            expanded_width,
            query,
            blocks
                .retained_output_bytes_per_element
                .max(mul(2, scalar)?),
        ])?;
        let bytes = add(add(inputs, mask)?, add(layouts, add(scores, retained)?)?)?;
        return Ok(ExplicitAttentionWorkspace {
            total: MemoryBytes::estimated(
                0,
                bytes,
                "full input backing, one key-block group and retained output accumulators",
            ),
            retained_outputs: Some(retained),
            evaluates_inputs: true,
        });
    }
    // Native softcap with Fused arithmetic promotes scores to F32 and uses
    // a full matrix. InputScores and its promoted FP32 path use query/key tiling.
    let tile = if arithmetic == AttentionArithmetic::Fused
        || mul(query, positions)? <= facts.score_tile_elements
    {
        query.max(1)
    } else {
        (facts.query_tile_score_bound(positions) / positions.max(1)).clamp(1, facts.max_query_rows)
    };
    let tiles = query.div_ceil(tile);
    let (copies, query_batch, output_copies, score_positions) = match facts
        .full_key_tiles
        .filter(|full| positions <= full.max_key_positions)
    {
        Some(full) => (
            full.shared_key_value_copies,
            full_key_batch(facts, full, &geometry)?,
            full.retained_output_copies,
            add(positions, 1)?,
        ),
        None => (
            mul(facts.key_value_copies, tiles)?,
            QueryBatch {
                rows: query,
                tiles,
                evaluates_inputs: false,
            },
            0,
            positions,
        ),
    };
    // Score rows and joined tile outputs still span every query head. Only
    // the shared RHS preparations can use the physical grouped-query width.
    let layout_width = if arithmetic != AttentionArithmetic::Fused
        && facts.full_key_tiles.is_some_and(|full| {
            full.preserves_key_value_heads && positions <= full.max_key_positions
        }) {
        physical_kv_width.unwrap_or(expanded_width)
    } else {
        expanded_width
    };
    let layouts = product(&[batch, layout_width, positions, scalar, copies])?;
    let score_kernel = facts
        .full_key_tiles
        .filter(|full| positions <= full.max_key_positions)
        .and_then(|full| full.selection)
        .filter(|_| {
            query > 1 && geometry.plain_scores && arithmetic == AttentionArithmetic::InputScores
        })
        .and_then(|selection| match geometry.operand_type {
            Some(TensorElementType::F32) => selection.ordered_f32_prefill,
            Some(TensorElementType::Bf16) => selection.bf16_prefill,
            _ => None,
        })
        .filter(|kernel| {
            (kernel.min_keys..=kernel.max_keys).contains(&positions)
                && kernel.key_width_multiple.is_none_or(|multiple| {
                    geometry
                        .key_width
                        .is_some_and(|width| width.is_multiple_of(multiple.get()))
                })
        });
    let live_rows = query_batch.rows;
    let scores = if let Some(kernel) = score_kernel {
        let row_count = product(&[batch, heads, live_rows])?;
        let score_rows = mul(
            row_count,
            add(mul(positions, kernel.score_bytes)?, kernel.row_bytes)?,
        )?;
        // A strided tile can need a contiguous query. Its mask can be a
        // broadcast or slice of the entire invocation's boolean visibility;
        // keep space for that backing and its mask construction graph.
        let query_layout = product(&[batch, live_rows, expanded_width, scalar])?;
        let mask = product(&[batch, geometry.mask_heads, query, positions, 4])?;
        let arguments = mul(query_batch.tiles, kernel.tile_bytes)?;
        add(add(score_rows, arguments)?, add(query_layout, mask)?)?
    } else {
        product(&[batch, heads, live_rows, score_positions, facts.score_bytes])?
    };
    let outputs = product(&[batch, expanded_width, query, scalar, output_copies])?;
    Ok(ExplicitAttentionWorkspace {
        total: MemoryBytes::estimated(
            0,
            add(add(layouts, scores)?, outputs)?,
            "calibrated K/V layouts, live score tiles and completed outputs",
        ),
        retained_outputs: (arithmetic != AttentionArithmetic::Fused && output_copies > 0)
            .then_some(outputs),
        evaluates_inputs: query_batch.evaluates_inputs,
    })
}

fn validate_topology(topology: &TextExecutionTopology) -> Result<(), CapabilityError> {
    fn validate_branches(branch: &FeedForwardTopology) -> Result<(), CapabilityError> {
        if let FeedForwardTopology::Additive { branches } = branch {
            if branches.len() < 2 {
                return Err(invalid("additive feed-forward requires multiple branches"));
            }
            for branch in branches {
                validate_branches(branch)?;
            }
        }
        Ok(())
    }

    let check_projections = |projections: &[ProjectionTopology],
                             input: u64,
                             output: u64|
     -> Result<(), CapabilityError> {
        if projections.is_empty()
            || projections
                .iter()
                .any(|p| p.input == 0 || p.output == 0 || p.parameter.trim().is_empty())
            || projections.first().is_some_and(|p| p.input != input)
            || projections.last().is_some_and(|p| p.output != output)
        {
            return Err(invalid(
                "projection invocation sequence disagrees with module input/output geometry",
            ));
        }
        Ok(())
    };
    for layer in &topology.layers {
        for p in &layer.input_projections {
            if p.input == 0 || p.output != topology.hidden_size || p.parameter.trim().is_empty() {
                return Err(invalid(
                    "input fusion projection disagrees with residual stream geometry",
                ));
            }
        }
        match &layer.mixer {
            TokenMixerTopology::Unknown { reason } if reason.trim().is_empty() => {
                return Err(invalid("missing token mixer mechanism requires a reason"));
            }
            TokenMixerTopology::IndexedAttention {
                query_heads,
                kv_heads,
                head_width,
                max_slots,
                projections,
                ..
            } => {
                if [*query_heads, *kv_heads, *head_width, *max_slots].contains(&0)
                    || !query_heads.is_multiple_of(*kv_heads)
                {
                    return Err(invalid("invalid indexed attention geometry"));
                }
                check_projections(projections, topology.hidden_size, topology.hidden_size)?;
            }
            TokenMixerTopology::ProjectedConvolution {
                channels,
                kernel,
                dilation,
                projections,
            } => {
                if [*channels, *kernel, *dilation].contains(&0) || projections.is_empty() {
                    return Err(invalid(
                        "invalid lexical projection or convolution geometry",
                    ));
                }
            }
            TokenMixerTopology::Unknown { .. } => {}
            TokenMixerTopology::Attention {
                query_heads,
                kv_heads,
                key_width,
                value_width,
                projections,
                ..
            } => {
                if *query_heads == 0
                    || *kv_heads == 0
                    || *key_width == 0
                    || *value_width == 0
                    || !query_heads.is_multiple_of(*kv_heads)
                {
                    return Err(invalid(
                        "attention heads and dimensions must be positive and compatible",
                    ));
                }
                check_projections(projections, topology.hidden_size, topology.hidden_size)?;
                let output_width = mul(*query_heads, *value_width)?;
                if projections.last().is_some_and(|p| p.input != output_width) {
                    return Err(invalid(
                        "attention output projection disagrees with value heads",
                    ));
                }
            }
            TokenMixerTopology::LatentAttention {
                heads,
                query_rank,
                latent,
                non_rotary,
                rotary,
                value,
                projections,
                ..
            } => {
                if *query_rank == Some(0)
                    || [*heads, *latent, *non_rotary, *rotary, *value].contains(&0)
                {
                    return Err(invalid("latent attention dimensions must be positive"));
                }
                check_projections(projections, topology.hidden_size, topology.hidden_size)?;
                if projections
                    .last()
                    .is_some_and(|p| p.input != heads.saturating_mul(*value))
                {
                    return Err(invalid(
                        "latent attention readout disagrees with value width",
                    ));
                }
            }
            TokenMixerTopology::GatedDelta {
                value_heads,
                key_width,
                value_width,
                convolution_channels,
                kernel,
                projections,
                ..
            } => {
                if [
                    value_heads,
                    key_width,
                    value_width,
                    convolution_channels,
                    kernel,
                ]
                .into_iter()
                .any(|n| *n == 0)
                {
                    return Err(invalid("gated-delta dimensions must be positive"));
                }
                check_projections(projections, topology.hidden_size, topology.hidden_size)?;
            }
            TokenMixerTopology::GatedConvolution {
                channels,
                kernel,
                dilation,
                projections,
            } => {
                if *channels == 0 || *kernel == 0 || *dilation == 0 {
                    return Err(invalid(
                        "convolution channels, kernel and dilation must be positive",
                    ));
                }
                check_projections(projections, topology.hidden_size, topology.hidden_size)?;
            }
        }
        validate_branches(&layer.feed_forward)?;
        for branch in layer.feed_forward.components() {
            match branch {
                FeedForwardTopology::Gated {
                    intermediate_size,
                    projections,
                } => {
                    if *intermediate_size == 0 {
                        return Err(invalid("gated intermediate width must be positive"));
                    }
                    check_projections(projections, topology.hidden_size, topology.hidden_size)?;
                    if projections
                        .last()
                        .is_some_and(|p| p.input != *intermediate_size)
                    {
                        return Err(invalid(
                            "gated output projection disagrees with intermediate width",
                        ));
                    }
                }
                FeedForwardTopology::Routed {
                    experts,
                    selected,
                    intermediate_size,
                    router,
                    projections,
                } => {
                    if *experts == 0
                        || *selected == 0
                        || selected > experts
                        || *intermediate_size == 0
                        || router.input != topology.hidden_size
                        || router.output != *experts
                    {
                        return Err(invalid("expert selection and router geometry disagree"));
                    }
                    check_projections(projections, topology.hidden_size, topology.hidden_size)?;
                }
                FeedForwardTopology::None => {}
                FeedForwardTopology::Additive { .. } => unreachable!("components returns leaves"),
                FeedForwardTopology::Unknown { reason } if reason.trim().is_empty() => {
                    return Err(invalid("missing mechanism coverage requires a reason"))
                }
                FeedForwardTopology::Unknown { .. } => {}
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod convolution_workspace_tests {
    use super::*;

    #[test]
    fn dilation_charges_retained_padding_without_expanding_kernel_taps() {
        // Two batches, five tokens, three channels, four taps and f32 storage.
        // Dilation three retains nine history tokens rather than three. Both
        // padded input owners grow, while the four-tap kernel is unchanged.
        assert_eq!(convolution_intermediates(2, 5, 3, 4, 1, 4).unwrap(), 1200);
        assert_eq!(convolution_intermediates(2, 5, 3, 4, 3, 4).unwrap(), 1488);
        assert_eq!(convolution_intermediates(2, 5, 3, 1, 7, 4).unwrap(), 624);
        assert!(convolution_intermediates(2, 5, 3, 4, 0, 4).is_err());
        assert!(convolution_intermediates(2, 5, 3, u64::MAX, 2, 4).is_err());
    }
}
