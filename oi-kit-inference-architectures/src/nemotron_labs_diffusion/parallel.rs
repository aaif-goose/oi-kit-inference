//! Backend-free ownership and transforms for a shared base and separate draft LoRA.
use super::FamilyConfig;
use crate::decoder::{self, Config};
use oi_kit_inference_runtime::{
    ArchitectureParameterDescription, MemberSharding, OwnedParameterGroupSpec, ParallelPlanError,
    ParameterGroupOwner, ParameterGroupSpec, ParameterMemberSpec, ParameterRole,
};

/// Optional Pixtral traversal precedes the same canonical text group.
pub fn composite_graph(
    config: &FamilyConfig,
) -> Result<
    (
        oi_kit_inference_runtime::ExecutionGraph,
        oi_kit_inference_runtime::ExecutionUnitLayout,
    ),
    ParallelPlanError,
> {
    config
        .validate_config()
        .map_err(|e| ParallelPlanError::InvalidGroup(e.to_string()))?;
    let vision = config.vision.as_ref().ok_or_else(|| {
        ParallelPlanError::InvalidGroup("composite graph requires Pixtral".into())
    })?;
    crate::pixtral::parallel::composite_graph(
        vision,
        config.num_hidden_layers() as usize,
        decoder::TEXT_DECODER_EXECUTION_GROUP,
    )
}
pub use crate::pixtral::parallel::group_transport;

/// Attaches the tower to the dense decoder.
pub fn composite_parameter_description(
    config: &FamilyConfig,
) -> Result<ArchitectureParameterDescription, ParallelPlanError> {
    crate::pixtral::parallel::composite_parameter_description(
        config,
        parameter_description(config)?,
        decoder::TEXT_DECODER_EXECUTION_GROUP,
    )
}
/// Decoder parameters without the optional tower.
pub fn parameter_description(
    config: &FamilyConfig,
) -> Result<ArchitectureParameterDescription, ParallelPlanError> {
    let base = config
        .text_declaration()
        .parameter_description(config, decoder::ParameterEncoding::Stored)?;
    config.extend_common_parameters(base)
}

pub(super) fn with_fp8_scales(
    base: ArchitectureParameterDescription,
    layers: usize,
) -> Result<ArchitectureParameterDescription, ParallelPlanError> {
    let mut owned = base.groups().to_vec();
    let group = base
        .unit_layout()
        .group_id(0)
        .expect("validated text graph")
        .clone();
    for index in 0..layers {
        let members = super::model::scale_names(index)
            .into_iter()
            .flatten()
            .map(|name| ParameterMemberSpec::new(name, vec![1], MemberSharding::Replicated));
        owned.push(OwnedParameterGroupSpec::new(
            ParameterGroupOwner::execution_unit(group.clone(), index),
            ParameterGroupSpec::new(
                format!("model.layers.{index}.fp8_scales"),
                ParameterRole::Replicated,
                members,
            )?,
        ));
    }
    ArchitectureParameterDescription::from_owned(base.graph(), base.unit_layout(), owned)
        .map_err(|e| ParallelPlanError::InvalidGroup(e.to_string()))
}

pub(crate) fn with_draft_parameters(
    base: ArchitectureParameterDescription,
    adapter: Option<&super::adapter::DraftAdapterDeclaration>,
) -> Result<ArchitectureParameterDescription, ParallelPlanError> {
    let Some(adapter) = adapter else {
        return Ok(base);
    };
    let mut owned = base.groups().to_vec();
    let group = base
        .unit_layout()
        .group_id(0)
        .expect("validated text graph")
        .clone();
    for (index, layer) in adapter.layers().iter().enumerate() {
        let parameters = layer.parameter_group()?;
        owned.push(OwnedParameterGroupSpec::new(
            ParameterGroupOwner::execution_unit(group.clone(), index),
            parameters,
        ));
    }
    ArchitectureParameterDescription::from_owned(base.graph(), base.unit_layout(), owned)
        .map_err(|e| ParallelPlanError::InvalidGroup(e.to_string()))
}

pub use crate::pixtral::parallel::vision_layer_groups;
pub(crate) use crate::pixtral::parallel::vision_local_widths;
/// Selects independently addressable text layers, static ownership, exact local
/// cache geometry and request-semantic transport before backend construction.
pub fn partition(
    config: &FamilyConfig,
    definition: &oi_kit_inference_runtime::ComponentDefinition,
    layout: &oi_kit_inference_runtime::LocalModelLayout,
    units: std::ops::Range<usize>,
    ownership: oi_kit_inference_runtime::PartitionOwnership,
) -> Result<
    oi_kit_inference_runtime::ArchitecturePartition<
        decoder::PartitionLocalGeometry<FamilyConfig>,
        super::partitioned::TextBoundarySchema,
    >,
    ParallelPlanError,
> {
    super::definition::validate_text_identity(definition)
        .map_err(|error| ParallelPlanError::InvalidGroup(error.to_string()))?;
    definition
        .validate_parameter_topology(&parameter_description(config)?)
        .map_err(|error| ParallelPlanError::InvalidGroup(error.to_string()))?;
    let parameters = definition.parameters();
    let geometry = decoder::partition_local_geometry(
        config,
        config.text_declaration().as_ref(),
        parameters.invocations(),
        layout,
        units.clone(),
    )?;
    let definition = definition
        .clone()
        .with_state_layout(geometry.complete_state_layout().clone())
        .map_err(|error| ParallelPlanError::InvalidGroup(error.to_string()))?;
    oi_kit_inference_runtime::ArchitecturePartition::from_description(
        parameters,
        [(decoder::TEXT_DECODER_EXECUTION_GROUP, units)],
        ownership,
        definition.state_layout(),
        definition.state_partition_plan(),
        geometry.clone(),
        super::partitioned::TextBoundarySchema::new(config.hidden_size()),
    )
    .map_err(|e| ParallelPlanError::InvalidGroup(e.to_string()))
}
