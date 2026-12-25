//! Semantic parallel placement for target and prediction units.

use std::ops::Range;

use oi_kit_inference_nn::{DeclareLogicalParameters, VocabularyParallelRange};
use oi_kit_inference_runtime::{
    ArchitectureParameterDescription, ArchitecturePartition, LocalModelLayout, MemberSharding,
    ParallelPlanError, ParameterGroupSpec, ParameterRole, PartitionOwnership, StateLayout,
};

use super::{v4, v4_architecture_fingerprint, V4Args};
pub use crate::latent_moe::parallel::*;
/// Planner-derived construction and mutable-state geometry for DeepSeek V4.
#[derive(Debug, Clone)]
pub struct V4LocalGeometry {
    args: V4Args,
    embedding_range: VocabularyParallelRange,
    output_range: VocabularyParallelRange,
    state_layout: StateLayout,
    routed_expert_intermediate_range: Option<Range<usize>>,
    shared_expert_intermediate_range: Option<Range<usize>>,
    parameters: std::sync::Arc<ArchitectureParameterDescription>,
    architecture_fingerprint: String,
}

impl V4LocalGeometry {
    /// Returns the rank-local arguments used to build target and draft units.
    pub const fn args(&self) -> &V4Args {
        &self.args
    }

    /// Returns input-embedding vocabulary ownership.
    pub const fn embedding_range(&self) -> &VocabularyParallelRange {
        &self.embedding_range
    }

    /// Returns output-head vocabulary ownership.
    pub const fn output_range(&self) -> &VocabularyParallelRange {
        &self.output_range
    }

    /// Returns the authoritative rank-local state layout.
    pub const fn state_layout(&self) -> &StateLayout {
        &self.state_layout
    }

    /// Returns the exact checkpoint-global TP channel range for every routed bank.
    pub fn routed_expert_intermediate_range(&self) -> Option<Range<usize>> {
        self.routed_expert_intermediate_range.clone()
    }

    /// Returns the exact checkpoint-global TP channel range for shared experts.
    pub fn shared_expert_intermediate_range(&self) -> Option<Range<usize>> {
        self.shared_expert_intermediate_range.clone()
    }

    pub(super) fn validate_for(&self, args: &V4Args) -> Result<(), ParallelPlanError> {
        let parameters = v4_parameters(args)?;
        if self.parameters.as_ref() != &parameters
            || self.architecture_fingerprint != v4_architecture_fingerprint(args)
        {
            return Err(invalid(
                "rank-local V4 geometry belongs to a different model configuration",
            ));
        }
        self.embedding_range
            .validate_global_rows(args.vocab_size)
            .map_err(|error| invalid(error.to_string()))?;
        self.output_range
            .validate_global_rows(args.vocab_size)
            .map_err(|error| invalid(error.to_string()))?;
        let expected = v4::state_layout(&self.args)
            .map_err(|error| invalid(format!("invalid local V4 state geometry: {error}")))?;
        if expected != self.state_layout {
            return Err(invalid(
                "rank-local V4 state layout drifted from unit geometry",
            ));
        }
        let local_expert = usize::try_from(self.args.moe_intermediate_size)
            .map_err(|_| invalid("local V4 expert width exceeds usize"))?;
        let local_shared = local_expert
            .checked_mul(
                usize::try_from(args.n_shared_experts)
                    .map_err(|_| invalid("V4 shared expert count exceeds usize"))?,
            )
            .ok_or_else(|| invalid("local V4 shared expert width overflowed usize"))?;
        match (
            &self.routed_expert_intermediate_range,
            &self.shared_expert_intermediate_range,
        ) {
            (Some(routed), Some(shared))
                if routed.len() == local_expert && shared.len() == local_shared => {}
            (None, None) => {}
            _ => {
                return Err(invalid(
                    "rank-local V4 routed/shared expert channel ranges drifted",
                ));
            }
        }
        Ok(())
    }
}

/// Derives complete V4 rank-local geometry exclusively from a resolved plan.
pub fn v4_local_geometry(
    args: &V4Args,
    layout: &LocalModelLayout,
) -> Result<V4LocalGeometry, ParallelPlanError> {
    args.validate()
        .map_err(|error| invalid(error.to_string()))?;
    let total = usize::try_from(args.num_hidden_layers + args.num_nextn_predict_layers)
        .map_err(|_| invalid("V4 total layer count exceeds usize"))?;
    let roots = (0..total)
        .map(|layer| {
            if layer < args.num_hidden_layers as usize {
                format!("layers.{layer}")
            } else {
                format!("mtp.{}", layer - args.num_hidden_layers as usize)
            }
        })
        .collect::<Vec<_>>();
    let attention = roots
        .iter()
        .enumerate()
        .map(|(layer, root)| {
            super::v4_specs::attention_spec(args, layer, &format!("{root}.attn"))
                .map_err(nn_invalid)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let routed = roots
        .iter()
        .enumerate()
        .map(|(layer, root)| {
            super::v4_specs::moe_spec(args, layer, &format!("{root}.ffn"), None).map_err(nn_invalid)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let query_width = same_local_axis(
        layout,
        attention
            .iter()
            .map(|spec| spec.query.second.weight.id.as_str().to_owned()),
        0,
        "V4",
        "attention heads",
    )?;
    let head_dim = usize::try_from(attention[0].geometry.key_dimensions())
        .map_err(|_| invalid("V4 attention head width exceeds usize"))?;
    if query_width % head_dim != 0 {
        return Err(invalid(
            "local V4 query width does not contain complete heads",
        ));
    }
    let output_width = same_local_axis(
        layout,
        attention
            .iter()
            .map(|spec| spec.output_a.weight.id.as_str().to_owned()),
        0,
        "V4",
        "attention output groups",
    )?;
    let output_rank = usize::try_from(attention[0].output_rank())
        .map_err(|_| invalid("V4 output rank exceeds usize"))?;
    if output_width % output_rank != 0 {
        return Err(invalid(
            "local V4 output projection does not contain complete groups",
        ));
    }
    let fused = same_local_axis(
        layout,
        routed.iter().map(|spec| {
            let oi_kit_inference_nn::GatedProductGroupLayout::Packed { gate_up, .. } =
                spec.routed.parameters.experts.layout()
            else {
                unreachable!("V4 declares packed experts")
            };
            gate_up.weight().id.as_str().to_owned()
        }),
        1,
        "V4",
        "expert intermediate",
    )?;
    if fused % 2 != 0 {
        return Err(invalid("local V4 packed expert width is not even"));
    }
    let heads = i32::try_from(query_width / head_dim)
        .map_err(|_| invalid("local V4 attention head count exceeds i32"))?;
    let groups = i32::try_from(output_width / output_rank)
        .map_err(|_| invalid("local V4 output group count exceeds i32"))?;
    let routed_width =
        i32::try_from(fused / 2).map_err(|_| invalid("local V4 expert width exceeds i32"))?;
    let global_routed = dim(routed[0]
        .routed
        .parameters
        .experts
        .intermediate_dimensions())?;
    let routed_expert_intermediate_range = same_logical_range(
        layout,
        routed.iter().map(|spec| {
            let oi_kit_inference_nn::GatedProductGroupLayout::Packed { gate_up, .. } =
                spec.routed.parameters.experts.layout()
            else {
                unreachable!("V4 declares packed experts")
            };
            gate_up.weight().id.as_str().to_owned()
        }),
        global_routed,
        "V4",
        "routed expert intermediate",
    )?;
    let global_shared = global_routed
        .checked_mul(dim(args.n_shared_experts)?)
        .ok_or_else(|| invalid("V4 shared expert width overflowed usize"))?;
    let shared_expert_intermediate_range = same_logical_range(
        layout,
        roots
            .iter()
            .map(|root| format!("{root}.ffn.shared_experts.w1.weight")),
        global_shared,
        "V4",
        "shared expert intermediate",
    )?;
    let local = args
        .with_local_geometry(heads, groups, routed_width)
        .map_err(|e| invalid(e.to_string()))?;
    local
        .validate()
        .map_err(|error| invalid(error.to_string()))?;
    let global_vocabulary = usize::try_from(args.vocab_size)
        .map_err(|_| invalid("V4 vocabulary size exceeds usize"))?;
    let geometry = V4LocalGeometry {
        state_layout: v4::state_layout(&local)
            .map_err(|error| invalid(format!("invalid local V4 state layout: {error}")))?,
        embedding_range: vocabulary_range(
            layout,
            "embed",
            "embed.weight",
            global_vocabulary,
            "V4",
        )?,
        output_range: vocabulary_range(layout, "head", "head.weight", global_vocabulary, "V4")?,
        routed_expert_intermediate_range,
        shared_expert_intermediate_range,
        parameters: std::sync::Arc::new(v4_parameters(args)?),
        architecture_fingerprint: v4_architecture_fingerprint(args),
        args: local,
    };
    geometry.validate_for(args)?;
    Ok(geometry)
}

/// Exact prediction-free V4 geometry owned by one TP×PP×EP rank.
#[derive(Debug, Clone)]
pub struct V4PartitionLocalGeometry {
    target_units: Range<usize>,
    local: V4LocalGeometry,
    static_roles: Vec<String>,
    expert_realization: crate::ExpertRealizationPlan<oi_kit_inference_nn::GroupedGatedProductSpec>,
    expert_banks: Vec<PartitionExpertBankOwnership>,
}

partition_local_geometry_accessors!(V4PartitionLocalGeometry, V4LocalGeometry);

/// Validated architecture-owned V4 partition handoff.
#[derive(Debug, Clone)]
pub struct V4PartitionLocalFoundation {
    geometry: V4PartitionLocalGeometry,
    resident_parameter_targets: Vec<String>,
    routed_parameter_targets: Vec<String>,
}

partition_local_foundation_accessors!(V4PartitionLocalFoundation, V4PartitionLocalGeometry);

fn require_prediction_free_v4(args: &V4Args) -> Result<(), ParallelPlanError> {
    if args.num_nextn_predict_layers != 0 || args.dspark.is_some() {
        return Err(invalid(
            "partition-local DeepSeek-V4 does not admit embedded prediction units",
        ));
    }
    Ok(())
}

/// Derives exact prediction-free V4 TP×PP×EP geometry from routed-expert authority.
pub fn v4_partition_local_geometry(
    args: &V4Args,
    layout: &LocalModelLayout,
    group_ranges: impl IntoIterator<Item = (impl AsRef<str>, Range<usize>)>,
    ownership: &PartitionOwnership,
    topology: oi_kit_inference_core::ParallelRankTopology,
    realization: &crate::ExpertRealizationPlan<oi_kit_inference_nn::GroupedGatedProductSpec>,
) -> Result<V4PartitionLocalGeometry, ParallelPlanError> {
    require_prediction_free_v4(args)?;
    let target_count = usize::try_from(args.num_hidden_layers)
        .map_err(|_| invalid("V4 target count exceeds usize"))?;
    let target_units = target_range(group_ranges, target_count)?;
    let local = v4_local_geometry(args, layout)?;
    let banks = v4::expert_bank_specs(args).map_err(nn_invalid)?;
    let global_experts = banks
        .values()
        .next()
        .ok_or_else(|| invalid("V4 routed target has no declared expert banks"))?
        .group_count() as usize;
    let global_experts = validate_expert_topology(global_experts, topology, realization)?;
    if realization.unit_specs().len() != banks.len() {
        return Err(invalid("selected V4 expert unit schedule drifted"));
    }
    let local_expert_count = i32::try_from(global_experts.len())
        .map_err(|_| invalid("V4 local expert count exceeds i32"))?;
    for (&unit, bank) in &banks {
        let expected = bank
            .clone()
            .with_group_geometry(local_expert_count, local.args().moe_intermediate_size)
            .map_err(|error| invalid(error.to_string()))?;
        if realization.unit_spec(crate::decoder::TARGET_EXECUTION_GROUP, unit) != Some(&expected) {
            return Err(invalid(format!(
                "selected V4 expert bank geometry drifted at target unit {unit}"
            )));
        }
    }
    let intermediate_range = local
        .routed_expert_intermediate_range()
        .ok_or_else(|| invalid("V4 routed target has no exact TP expert range"))?;
    let static_roles = expected_static_roles(
        &target_units,
        target_count,
        ownership,
        &["norm", "output", "hyper_head"],
    )?;
    let expert_banks = compact_banks(
        target_units.clone(),
        |_| true,
        &global_experts,
        intermediate_range,
    );
    Ok(V4PartitionLocalGeometry {
        target_units,
        local,
        static_roles,
        expert_realization: realization.clone(),
        expert_banks,
    })
}

impl V4PartitionLocalFoundation {
    /// Validates V4 groups, pooled/compressed state, boundary roles, and compact banks.
    pub fn from_partition(
        args: &V4Args,
        partition: &ArchitecturePartition<V4PartitionLocalGeometry, v4::TargetBoundarySchema>,
    ) -> Result<Self, ParallelPlanError> {
        require_prediction_free_v4(args)?;
        let geometry = partition.local_geometry();
        geometry.local.validate_for(args)?;
        let target_count = usize::try_from(args.num_hidden_layers)
            .map_err(|_| invalid("V4 target count exceeds usize"))?;
        if geometry.target_units.is_empty() || geometry.target_units.end > target_count {
            return Err(invalid("V4 partition-local target range drifted"));
        }
        let expected_groups = [(
            crate::decoder::TARGET_EXECUTION_GROUP,
            geometry.target_units(),
        )];
        let boundary = v4::TargetBoundarySchema::from_args(args)
            .map_err(|error| invalid(error.to_string()))?;
        validate_partition_common(
            partition,
            &expected_groups,
            &geometry.local_state_layout()?,
            boundary,
        )?;
        let (resident_parameter_targets, routed_parameter_targets) =
            split_parameter_targets(partition, |target| {
                target.contains(".ffn.switch_mlp.gate_up_proj")
                    || target.contains(".ffn.switch_mlp.down_proj")
            });
        for unit in geometry.target_units() {
            let root = format!("layers.{unit}.ffn");
            if !routed_parameter_targets
                .iter()
                .any(|target| target.starts_with(&root))
                || !resident_parameter_targets
                    .iter()
                    .any(|target| target.starts_with(&format!("{root}.shared_experts")))
                || !resident_parameter_targets
                    .iter()
                    .any(|target| target.starts_with(&format!("{root}.gate")))
            {
                return Err(invalid(format!(
                    "V4 target unit {unit} does not own routed, shared, and router parameters"
                )));
            }
        }
        Ok(Self {
            geometry: geometry.clone(),
            resident_parameter_targets,
            routed_parameter_targets,
        })
    }
}

/// Declares pinned V4 vocabulary, target hyper-head, and final norm groups.
pub fn v4_static_parameter_groups(
    args: &V4Args,
) -> Result<Vec<ParameterGroupSpec>, ParallelPlanError> {
    Ok(v4_pinned_parameter_groups(args)?
        .into_iter()
        .map(|(_, group)| group)
        .collect())
}

fn v4_pinned_parameter_groups(
    args: &V4Args,
) -> Result<Vec<(&'static str, ParameterGroupSpec)>, ParallelPlanError> {
    let mut groups = args.parameters().statics.pinned_parameter_groups(
        crate::decoder::ParameterEncoding::Stored,
        "embed",
        "norm",
        "head",
    )?;
    groups.push((
        "hyper_head",
        replicated_group(
            "hyper_head",
            &super::v4_specs::hyper_head_spec(args, "hc_head").map_err(nn_invalid)?,
        )?,
    ));
    if args.dspark.is_some() {
        groups.push((
            "mtp",
            replicated_group(
                "dspark",
                &super::v4_specs::dspark_spec(args).map_err(nn_invalid)?,
            )?,
        ));
    }
    Ok(groups)
}

/// Describes every V4 target/prediction parameter with explicit graph ownership.
pub fn v4_parameter_description(
    args: &V4Args,
) -> Result<ArchitectureParameterDescription, oi_kit_inference_nn::Error> {
    args.validate()
        .map_err(oi_kit_inference_nn::Error::invalid_input_source)?;
    v4_parameters(args).map_err(oi_kit_inference_nn::Error::invalid_input_source)
}

pub(super) fn v4_parameters(
    args: &V4Args,
) -> Result<ArchitectureParameterDescription, ParallelPlanError> {
    parameter_description(
        usize::try_from(args.num_hidden_layers)
            .map_err(|_| invalid("V4 target layer count exceeds usize"))?,
        usize::try_from(args.num_nextn_predict_layers)
            .map_err(|_| invalid("V4 prediction count exceeds usize"))?,
        true,
        v4_pinned_parameter_groups(args)?,
        |flat| v4_layer_parameter_groups(args, flat),
    )
}

/// Declares one V4 target, MTP, or DSpark block's low-rank, index-head,
/// hyper-stream, and expert placement.
pub fn v4_layer_parameter_groups(
    args: &V4Args,
    layer: usize,
) -> Result<Vec<ParameterGroupSpec>, ParallelPlanError> {
    let target = usize::try_from(args.num_hidden_layers)
        .map_err(|_| invalid("V4 target layer count exceeds usize"))?;
    let total = usize::try_from(args.num_hidden_layers + args.num_nextn_predict_layers)
        .map_err(|_| invalid("V4 total layer count exceeds usize"))?;
    if layer >= total {
        return Err(invalid(format!(
            "V4 layer {layer} is outside {total} units"
        )));
    }
    let root = if layer < target {
        format!("layers.{layer}")
    } else {
        format!("mtp.{}", layer - target)
    };
    let attention = super::v4_specs::attention_spec(args, layer, &format!("{root}.attn"))
        .map_err(nn_invalid)?;
    let mut output = Vec::new();
    for projection in [
        &attention.query.second,
        &attention.output_a,
        &attention.output_b,
    ] {
        output.extend(projection.logical_parameters().map_err(nn_invalid)?);
    }
    let declarations = attention.logical_parameters().map_err(nn_invalid)?;
    let sink = declarations
        .iter()
        .find(|p| p.role == oi_kit_inference_nn::LogicalParameterRole::AttentionSink)
        .expect("V4 attention declares its sink");
    output.push(sink.clone());
    let mut groups = vec![oi_kit_inference_runtime::logical_parameter_group(
        format!("{root}.attn.output_groups"),
        ParameterRole::AttentionHeads,
        Some(dim(attention.groups)?),
        &output,
        |p| {
            if p.parameter.id == attention.output_b.weight.id {
                MemberSharding::Partitioned { axis: 1 }
            } else {
                MemberSharding::Partitioned { axis: 0 }
            }
        },
    )?];
    let mut shared = Vec::new();
    if let Some(first) = &attention.query.first {
        shared.extend(first.logical_parameters().map_err(nn_invalid)?);
    }
    shared.extend(
        attention
            .query
            .normalization
            .logical_parameters()
            .map_err(nn_invalid)?,
    );
    shared.extend(attention.kv.logical_parameters().map_err(nn_invalid)?);
    shared.extend(attention.kv_norm.logical_parameters().map_err(nn_invalid)?);
    let norms = super::v4_specs::block_normalizations(args, &root).map_err(nn_invalid)?;
    for norm in &norms {
        shared.extend(norm.logical_parameters().map_err(nn_invalid)?);
    }
    groups.push(replicated_group(
        format!("{root}.attention_shared"),
        &shared,
    )?);
    let hyper = super::v4_specs::hyper_block_spec(args, &root).map_err(nn_invalid)?;
    groups.push(replicated_group(format!("{root}.hyper_streams"), &hyper)?);
    if let Some(indexer) = &attention.indexer {
        let mut parameters = indexer.query.logical_parameters().map_err(nn_invalid)?;
        parameters.extend(indexer.weights.logical_parameters().map_err(nn_invalid)?);
        groups.push(replicated_group(
            format!("{root}.attn.index_heads"),
            &parameters,
        )?);
    }
    if let Some(compressor) = &attention.compressor {
        groups.push(replicated_group(
            format!("{root}.attn.compressor"),
            compressor,
        )?);
    }
    if let Some(indexer) = &attention.indexer {
        groups.push(replicated_group(
            format!("{root}.attn.indexer.compressor"),
            &indexer.compressor,
        )?);
    }
    if layer >= target && args.dspark.is_none() {
        let prediction = super::v4_specs::prediction_spec(args, &root).map_err(nn_invalid)?;
        groups.push(replicated_group(format!("{root}.prediction"), &prediction)?);
    }
    let moe =
        super::v4_specs::moe_spec(args, layer, &format!("{root}.ffn"), None).map_err(nn_invalid)?;
    groups.push(packed_expert_group(
        format!("{root}.ffn.routed_expert_intermediate"),
        &moe.routed.parameters.experts,
    )?);
    groups.push(gated_projection_group(
        format!("{root}.ffn.shared_expert_intermediate"),
        ParameterRole::ExpertIntermediate,
        &moe.routed.shared,
    )?);
    let mut router = moe
        .routed
        .parameters
        .selector
        .logical_parameters()
        .map_err(nn_invalid)?;
    if let Some(table) = &moe.token_table {
        router.extend(table.logical_parameters().map_err(nn_invalid)?);
    }
    groups.push(replicated_group(format!("{root}.ffn.router"), &router)?);
    Ok(groups)
}
