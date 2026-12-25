//! Dense MLA partitions consume the direct selection and ordinary parameter tasks.
use super::*;

pub(super) fn prepare<B, S, V>(
    args: &crate::latent_moe::MlaMoeArgs,
    selected: SelectedPartitionedAdmission<
        oi_kit_inference_runtime::SelectedReplicatedTextRealization,
        oi_kit_inference_runtime::ReplicatedTextRequirements,
    >,
    store: oi_kit_inference_checkpoint::store::SharedCheckpointSource,
    context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    visitor: V,
) -> Result<V::Output, PreparedExecutionError>
where
    B: oi_kit_inference_nn::TensorParallelGroupedNeuralBackend
        + oi_kit_inference_nn::DistributedNeuralBackend
        + oi_kit_inference_nn::BlockwiseAttentionBackend,
    S: oi_kit_inference_runtime::LayerRuntimeState<B>,
    S::LayerState: oi_kit_inference_nn::CompressedAttentionCache<B::Tensor>
        + oi_kit_inference_runtime::RuntimeStateComponents<B>,
    V: PartitionedArchitectureVisitor<B, S>,
{
    if args.has_sparse_moe_layers() || args.num_nextn_predict_layers != 0 {
        return Err(PreparedExecutionError::architecture(
            "direct MLA/MoE partition requires a dense prediction-free schedule",
        ));
    }
    let selected_args = crate::replicated_text::selected_mla_moe_args(args, selected.base())
        .map_err(PreparedExecutionError::architecture)?;
    let retained = selected
        .base()
        .requirements()
        .shared_component_definition()
        .ok_or_else(|| {
            PreparedExecutionError::architecture("MLA/MoE selection has no retained definition")
        })?;
    let definition = crate::replicated_text::executable_component(selected.base())
        .map_err(PreparedExecutionError::architecture)?;
    let parameters = definition.parameters().clone();
    let rank = selected.requirements().topology();
    let layout = derive_partitioned_local_layout(&parameters, rank)
        .map_err(PreparedExecutionError::architecture)?;
    let [owned] = selected.requirements().groups() else {
        return Err(PreparedExecutionError::architecture(
            "dense MLA/MoE partition must own one target group",
        ));
    };
    if owned.group().as_str() != crate::decoder::TARGET_EXECUTION_GROUP {
        return Err(PreparedExecutionError::architecture(
            "dense MLA/MoE admission names another execution group",
        ));
    }
    let geometry = crate::latent_moe::parallel::mla_moe_local_geometry(&selected_args, &layout)
        .map_err(PreparedExecutionError::architecture)?;
    let complete_state = geometry.state_layout().clone();
    let state_plan = crate::transport::pipeline_state(0, &complete_state);
    let partition = selected
        .requirements()
        .construct_partition(
            &parameters,
            &complete_state,
            &state_plan,
            geometry.clone(),
            crate::latent_moe::mla_moe::TargetBoundarySchema::from_args(&selected_args),
        )
        .map_err(PreparedExecutionError::architecture)?;
    let tasks = oi_kit_inference_runtime::partition_selected_replicated_text_materialization_tasks(
        selected.materialization_tasks(),
        &parameters,
        &partition,
    )
    .map_err(PreparedExecutionError::architecture)?;
    let source_architecture = if selected.base().uses_weight_transform() {
        let source_args = crate::replicated_text::source_mla_moe_args(args, selected.base())
            .map_err(PreparedExecutionError::architecture)?;
        let source_definition =
            crate::latent_moe::mla_moe::project_parameters(&source_args, &retained)
                .map_err(PreparedExecutionError::architecture)?;
        let source_parameters = source_definition.parameters().clone();
        let source_layout =
            derive_partitioned_transform_source_layout(&source_parameters, &parameters, rank)
                .map_err(PreparedExecutionError::architecture)?;
        let source_geometry =
            crate::latent_moe::parallel::mla_moe_local_geometry(&source_args, &source_layout)
                .map_err(PreparedExecutionError::architecture)?;
        if source_geometry.state_layout() != &complete_state {
            return Err(PreparedExecutionError::architecture(
                "dense MLA/MoE transform source changed local state geometry",
            ));
        }
        let source_partition = selected
            .requirements()
            .construct_partition(
                &source_parameters,
                &complete_state,
                &state_plan,
                source_geometry.clone(),
                crate::latent_moe::mla_moe::TargetBoundarySchema::from_args(&source_args),
            )
            .map_err(PreparedExecutionError::architecture)?;
        let model = crate::latent_moe::mla_moe::MlaMoeKernel::<B>::from_partition_definition(
            source_args,
            source_definition,
            source_geometry,
            &source_partition,
            context,
        )
        .map_err(PreparedExecutionError::mechanism)?;
        Some((model, source_layout))
    } else {
        None
    };
    let capability_estimate =
        crate::capability::mla_moe(&selected_args).map_err(PreparedExecutionError::architecture)?;
    let effective_model_type = selected_args.model_type.clone();
    let model = crate::latent_moe::mla_moe::MlaMoeKernel::<B>::from_partition_definition(
        selected_args,
        definition,
        geometry,
        &partition,
        context,
    )
    .map_err(PreparedExecutionError::mechanism)?;
    let prepared = prepare_partitioned::<B, S, _, _, _, _, _>(model, selected, partition)
        .map_err(PreparedExecutionError::architecture)?;
    visitor
        .visit(
            prepare_dense_partition_binding(
                prepared,
                source_architecture,
                layout,
                tasks,
                capability_estimate,
                effective_model_type,
            ),
            store,
        )
        .map_err(Into::into)
}
