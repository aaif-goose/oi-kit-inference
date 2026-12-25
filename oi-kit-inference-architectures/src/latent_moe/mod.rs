//! Latent-attention decoder components shared by independent model families.
pub mod attention;
pub(crate) mod banks;
pub mod block;
pub mod config;
pub mod moe;
pub(crate) mod parameters;
mod scales;
pub(crate) mod specs;
pub use config::{LayerPolicy, MlaMoeArgs};
pub mod checkpoint;
pub(crate) mod component;
pub(crate) mod encoded_expert_residency;
pub mod gguf;
pub mod mla_moe;
pub mod mtp;
pub mod parallel;
pub use config::mla_moe_architecture_fingerprint;
/// Stable segment identity for target decoder state.
pub const TARGET_STATE_SEGMENT: &str = "target";
/// Stable segment identity for checkpoint-embedded prediction state.
pub const PREDICTION_STATE_SEGMENT: &str = "prediction";

/// Derives complete MLA/MoE expert ownership from declarations and optional admitted local geometry.
pub fn mla_moe_expert_realization_plan(
    args: &MlaMoeArgs,
    geometry: Option<&parallel::MlaMoeLocalGeometry>,
    topology: oi_kit_inference_core::ParallelRankTopology,
) -> Result<
    Option<crate::ExpertRealizationPlan<oi_kit_inference_nn::GroupedGatedProductSpec>>,
    oi_kit_inference_nn::Error,
> {
    args.validate()
        .map_err(oi_kit_inference_nn::Error::invalid_input_source)?;
    if let Some(geometry) = geometry {
        geometry
            .validate_for(args)
            .map_err(oi_kit_inference_nn::Error::invalid_input_source)?;
    }
    let banks = mla_moe::expert_bank_specs(args)?;
    if banks.is_empty() {
        return Ok(None);
    }
    let (_, layout) = parallel::execution_layout(
        usize::try_from(args.num_hidden_layers).map_err(oi_kit_inference_nn::Error::backend)?,
        usize::try_from(args.num_nextn_predict_layers)
            .map_err(oi_kit_inference_nn::Error::backend)?,
    )
    .map_err(oi_kit_inference_nn::Error::invalid_input_source)?;
    declared_expert_realization(
        banks,
        &layout,
        geometry.map(|geometry| geometry.args().moe_intermediate_size),
        topology,
    )
    .map(Some)
}

/// Maps a storage-layer identity to its independent execution invocation.
pub(crate) fn expert_unit_owner(
    layout: &oi_kit_inference_runtime::ExecutionUnitLayout,
    layer: usize,
) -> Result<(oi_kit_inference_runtime::ExecutionGroupId, usize), oi_kit_inference_nn::Error> {
    let address = layout
        .address(layer)
        .ok_or_else(|| oi_kit_inference_nn::Error::backend("unresolved expert invocation"))?;
    let owner = layout
        .group_id(address.group())
        .ok_or_else(|| oi_kit_inference_nn::Error::backend("unresolved expert owner"))?;
    Ok((owner.clone(), address.index()))
}

/// Localizes construction-owned banks while retaining identities, formats and invocation owners.
pub(crate) fn declared_expert_realization(
    banks: std::collections::BTreeMap<usize, oi_kit_inference_nn::GroupedGatedProductSpec>,
    layout: &oi_kit_inference_runtime::ExecutionUnitLayout,
    intermediate: Option<i32>,
    topology: oi_kit_inference_core::ParallelRankTopology,
) -> Result<
    crate::ExpertRealizationPlan<oi_kit_inference_nn::GroupedGatedProductSpec>,
    oi_kit_inference_nn::Error,
> {
    let global_experts = banks
        .values()
        .next()
        .ok_or_else(|| oi_kit_inference_nn::Error::backend("no declared routed expert banks"))?
        .group_count();
    if banks
        .values()
        .any(|bank| bank.group_count() != global_experts)
    {
        return Err(oi_kit_inference_nn::Error::backend(
            "routed expert banks have incompatible group counts",
        ));
    }
    let global_experts =
        usize::try_from(global_experts).map_err(oi_kit_inference_nn::Error::backend)?;
    let local_experts = i32::try_from(
        oi_kit_inference_core::balanced_contiguous_range(
            global_experts,
            topology.expert_parallel_size(),
            topology.expert_parallel_rank(),
            false,
        )
        .map_err(oi_kit_inference_nn::Error::backend)?
        .len(),
    )
    .map_err(oi_kit_inference_nn::Error::backend)?;
    let specs = banks
        .into_iter()
        .map(|(layer, bank)| {
            let owner = expert_unit_owner(layout, layer)?;
            let width = intermediate.unwrap_or(bank.intermediate_dimensions());
            Ok((owner, bank.with_group_geometry(local_experts, width)?))
        })
        .collect::<Result<_, oi_kit_inference_nn::Error>>()?;
    crate::ExpertRealizationPlan::balanced(global_experts, topology, specs)
        .map_err(oi_kit_inference_nn::Error::backend)
}
