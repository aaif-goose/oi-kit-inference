//! Pixtral projection placement.
use oi_kit_inference_runtime::{
    MemberSharding, ParallelPlanError, ParameterGroupSpec, ParameterRole,
};
/// Exact Pixtral head/channel transforms. Both branch norms remain replicated
/// because each normalizes the complete residual width before projection.
pub fn vision_layer_groups(
    config: &super::PixtralConfig,
    index: usize,
) -> Result<Vec<ParameterGroupSpec>, ParallelPlanError> {
    config
        .tower()
        .layer(index)
        .map_err(|e| ParallelPlanError::InvalidGroup(e.to_string()))?
        .parameter_groups()
}

/// Proves aligned head/channel selections before any native layer is declared.
pub(crate) fn vision_local_widths(
    config: &super::PixtralConfig,
    index: usize,
    layout: &oi_kit_inference_runtime::LocalModelLayout,
) -> Result<(i32, i32), ParallelPlanError> {
    use oi_kit_inference_runtime::TensorPlacement;
    let invalid = |message: &str| ParallelPlanError::InvalidGroup(message.into());
    let mut heads = None;
    let mut channels = None;
    for group in vision_layer_groups(config, index)? {
        let mut selected = None;
        for member in group.members() {
            let tensor = layout
                .tensor(member.target())
                .ok_or_else(|| invalid("missing selected Pixtral parameter"))?;
            if tensor.global_shape() != member.global_shape()
                || !tensor.additional_placements().is_empty()
            {
                return Err(invalid(
                    "Pixtral placement differs from admitted tensor geometry",
                ));
            }
            let MemberSharding::Partitioned { axis } = member.sharding() else {
                if tensor.local_shape() != member.global_shape()
                    || *tensor.placement() != TensorPlacement::Replicated
                {
                    return Err(invalid(
                        "Pixtral RMS scale requires the complete residual width",
                    ));
                }
                continue;
            };
            let extent = member.global_shape()[*axis];
            let range = match tensor.placement() {
                TensorPlacement::Replicated => 0..extent,
                TensorPlacement::Range {
                    axis: placed,
                    start,
                    end,
                } if placed == axis && start < end && *end <= extent => *start..*end,
                TensorPlacement::Shard {
                    axis: placed,
                    index,
                    parts,
                } if placed == axis && *parts > 0 && index < parts && extent % parts == 0 => {
                    index * (extent / parts)..(index + 1) * (extent / parts)
                }
                _ => {
                    return Err(invalid(
                        "Pixtral projection has no exact uniform axis selection",
                    ));
                }
            };
            let mut expected = member.global_shape().to_vec();
            expected[*axis] = range.len();
            if tensor.local_shape() != expected {
                return Err(invalid(
                    "Pixtral projection local shape differs from its selected range",
                ));
            }
            if let Some(previous) = &selected {
                if previous != &range {
                    return Err(invalid(
                        "Pixtral branch projections select different head or channel ranges",
                    ));
                }
            } else {
                selected = Some(range);
            }
        }
        if let Some(range) = selected {
            match group.role() {
                ParameterRole::AttentionHeads => {
                    if range.start % config.head_dim as usize != 0
                        || range.end % config.head_dim as usize != 0
                    {
                        return Err(invalid("Pixtral selection splits a rotary attention head"));
                    }
                    heads = Some(
                        i32::try_from(range.len() / config.head_dim as usize)
                            .map_err(|_| invalid("Pixtral local head count exceeds i32"))?,
                    );
                }
                ParameterRole::FeedForwardIntermediate => {
                    channels = Some(
                        i32::try_from(range.len())
                            .map_err(|_| invalid("Pixtral intermediate width exceeds i32"))?,
                    )
                }
                _ => return Err(invalid("invalid Pixtral partition domain")),
            }
        }
    }
    Ok((
        heads.ok_or_else(|| invalid("missing Pixtral attention selection"))?,
        channels.ok_or_else(|| invalid("missing Pixtral intermediate selection"))?,
    ))
}

use oi_kit_inference_runtime::{
    ArchitectureParameterDescription, OwnedParameterGroupSpec, ParameterGroupOwner,
    ParameterMemberSpec,
};
/// Optional Pixtral traversal precedes the same canonical text group.
pub fn composite_graph(
    vision: &super::PixtralConfig,
    layers: usize,
    text: &str,
) -> Result<
    (
        oi_kit_inference_runtime::ExecutionGraph,
        oi_kit_inference_runtime::ExecutionUnitLayout,
    ),
    ParallelPlanError,
> {
    let graph = oi_kit_inference_runtime::ExecutionGraph::new(
        vec![
            oi_kit_inference_runtime::ExecutionGroupSpec::root("vision"),
            oi_kit_inference_runtime::ExecutionGroupSpec::with_dependencies(
                "vision_projection",
                ["vision"],
            ),
            oi_kit_inference_runtime::ExecutionGroupSpec::with_dependencies(
                text,
                ["vision_projection"],
            ),
        ],
        text,
    )
    .map_err(|e| ParallelPlanError::InvalidGroup(e.to_string()))?;
    let layout = oi_kit_inference_runtime::ExecutionUnitLayout::new(
        &graph,
        [vision.num_hidden_layers as usize, 1, layers],
    )
    .map_err(|e| ParallelPlanError::InvalidGroup(e.to_string()))?;
    Ok((graph, layout))
}

/// Source-free transport and static ownership shared by admission and construction.
pub fn group_transport(group: usize) -> oi_kit_inference_runtime::ArchitectureGroupTransport {
    if group == 2 {
        let mut transport = crate::transport::decoder();
        transport.placement =
            oi_kit_inference_runtime::ArchitectureGroupPlacement::PipelineSequence;
        return transport;
    }
    oi_kit_inference_runtime::ArchitectureGroupTransport {
        placement: oi_kit_inference_runtime::ArchitectureGroupPlacement::PipelineSequence,
        kind: if group == 0 {
            oi_kit_inference_runtime::ArchitectureGroupKind::VisionEncoder
        } else {
            oi_kit_inference_runtime::ArchitectureGroupKind::Projector
        },
        first_owner_static_roles: if group == 0 {
            vec!["vision_embedding".into()]
        } else {
            vec![]
        },
        last_owner_static_roles: vec![],
        merge_destination: oi_kit_inference_runtime::ArchitectureMergeDestination::LastOwner,
        parallel_subgroup: (group == 0)
            .then_some(oi_kit_inference_runtime::ArchitectureParallelSubgroup::TensorSharded),
        request_optional: group == 0,
    }
}

/// Complete cold catalog, with independently owned image ingress, projector,
/// and head/channel-sharded tower layers. Text storage identities are unchanged.
pub fn composite_parameter_description(
    config: &impl super::ImageConfiguration,
    base: ArchitectureParameterDescription,
    text: &str,
) -> Result<ArchitectureParameterDescription, ParallelPlanError> {
    let image = config
        .image_config()
        .map_err(|e| ParallelPlanError::InvalidGroup(e.to_string()))?;
    let (graph, layout) = composite_graph(&image.vision, base.unit_layout().len(), text)?;
    use oi_kit_inference_nn::DeclareLogicalParameters;
    let declaration = super::vision::specs::VisionSpec::new(config)
        .map_err(|e| ParallelPlanError::InvalidGroup(e.to_string()))?;
    let mut owned = base.groups().to_vec();
    for (spec, owner) in [
        (
            &declaration.embedding as &dyn DeclareLogicalParameters,
            ParameterGroupOwner::static_role("vision_embedding"),
        ),
        (
            &declaration.projector as &dyn DeclareLogicalParameters,
            ParameterGroupOwner::execution_unit(layout.group_id(1).unwrap().clone(), 0),
        ),
    ] {
        for parameter in spec
            .logical_parameters()
            .map_err(|e| ParallelPlanError::InvalidGroup(e.to_string()))?
        {
            owned.push(OwnedParameterGroupSpec::new(
                owner.clone(),
                ParameterGroupSpec::new(
                    parameter
                        .parameter
                        .group
                        .as_ref()
                        .expect("declared image parameter owner"),
                    ParameterRole::Replicated,
                    [ParameterMemberSpec::from_logical_declaration(
                        &parameter,
                        MemberSharding::Replicated,
                    )],
                )?,
            ));
        }
    }
    for (index, layer) in declaration.layers.iter().enumerate() {
        for group in layer.parameter_groups()? {
            owned.push(OwnedParameterGroupSpec::new(
                ParameterGroupOwner::execution_unit(layout.group_id(0).unwrap().clone(), index),
                group,
            ));
        }
    }
    ArchitectureParameterDescription::from_owned(&graph, &layout, owned)
        .map_err(|e| ParallelPlanError::InvalidGroup(e.to_string()))
}
