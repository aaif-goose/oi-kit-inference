//! Shared iterative partitions consume exact cold selection and prepared tasks.
use super::*;

pub(super) fn prepare_routed<B, S, V>(
    args: &crate::diffusion_gemma::FamilyConfig,
    selected: SelectedPartitionedAdmission<SelectedRoutedTextRealization, RoutedTextRequirements>,
    store: oi_kit_inference_checkpoint::store::SharedCheckpointSource,
    context: &<B::Tensor as oi_kit_inference_nn::Tensor>::Context,
    visitor: V,
) -> Result<V::Output, PreparedExecutionError>
where
    B: oi_kit_inference_nn::TensorParallelGroupedNeuralBackend
        + oi_kit_inference_nn::DistributedNeuralBackend
        + oi_kit_inference_nn::BlockwiseAttentionBackend,
    S: oi_kit_inference_runtime::LayerRuntimeState<B>,
    S::LayerState: oi_kit_inference_nn::ReadOnlyAttentionCache<B::Tensor>,
    V: FamilyRoutedPartitionVisitor<B, S, crate::diffusion_gemma::model::TextModel<B>>,
{
    let selected_args = args
        .with_text_formats(selected.base().text().quantized_formats())
        .map_err(PreparedExecutionError::architecture)?;
    let retained = selected
        .base()
        .text()
        .requirements()
        .shared_component_definition()
        .ok_or_else(|| {
            PreparedExecutionError::architecture(
                "shared iterative selection has no retained definition",
            )
        })?;
    let definition = crate::replicated_text::executable_component(selected.base().text())
        .map_err(PreparedExecutionError::architecture)?;
    let parameters = definition.parameters().clone();
    let rank = selected.requirements().topology();
    let layout = derive_partitioned_local_layout(&parameters, rank)
        .map_err(PreparedExecutionError::architecture)?;
    let [owned] = selected.requirements().groups() else {
        return Err(PreparedExecutionError::architecture(
            "shared iterative partition must own one target group",
        ));
    };
    if owned.group().as_str() != crate::diffusion_gemma::model::TEXT_EXECUTION_GROUP {
        return Err(PreparedExecutionError::architecture(
            "shared iterative admission names another execution group",
        ));
    }
    let geometry =
        crate::diffusion_gemma::parallel::local_geometry(&selected_args, &layout, owned.units())
            .map_err(PreparedExecutionError::architecture)?;
    let plan = crate::diffusion_gemma::model::expert_realization_plan(
        &selected_args,
        Some(&geometry),
        rank,
    )
    .map_err(PreparedExecutionError::architecture)?
    .ok_or_else(|| {
        PreparedExecutionError::architecture("selected shared stack has no routed bank")
    })?;
    let complete_state = geometry.state_layout().cloned().ok_or_else(|| {
        PreparedExecutionError::architecture("shared iterative partition has no context slots")
    })?;
    let partition = crate::diffusion_gemma::parallel::partition(
        &selected_args,
        definition.clone(),
        &layout,
        owned.units(),
        selected.requirements().ownership().clone(),
    )
    .map_err(PreparedExecutionError::architecture)?;
    let source_architecture = if selected.base().text().uses_weight_transform() {
        let source_parameters = retained.parameters();
        let source_layout =
            derive_partitioned_transform_source_layout(source_parameters, &parameters, rank)
                .map_err(PreparedExecutionError::architecture)?;
        let source_geometry =
            crate::diffusion_gemma::parallel::local_geometry(args, &source_layout, owned.units())
                .map_err(PreparedExecutionError::architecture)?;
        if source_geometry.state_layout() != Some(&complete_state) {
            return Err(PreparedExecutionError::architecture(
                "shared iterative transform source changed state geometry",
            ));
        }
        let source_plan = crate::diffusion_gemma::model::expert_realization_plan(
            args,
            Some(&source_geometry),
            rank,
        )
        .map_err(PreparedExecutionError::architecture)?
        .ok_or_else(|| {
            PreparedExecutionError::architecture("source shared stack has no routed bank")
        })?;
        let source_partition = crate::diffusion_gemma::parallel::partition(
            args,
            retained.clone(),
            &source_layout,
            owned.units(),
            selected.requirements().ownership().clone(),
        )
        .map_err(PreparedExecutionError::architecture)?;
        selected
            .requirements()
            .validate_binding(&source_partition)
            .map_err(PreparedExecutionError::architecture)?;
        let mut model = crate::diffusion_gemma::model::TextKernel::<B>::from_partition(
            args.clone(),
            retained.clone(),
            &source_partition,
            context,
        )
        .map_err(PreparedExecutionError::mechanism)?;
        model
            .kernel_mut()
            .set_expert_realization(source_plan)
            .map_err(PreparedExecutionError::architecture)?;
        Some((model, source_layout))
    } else {
        None
    };
    let capability_estimate = crate::capability::diffusion_gemma(&selected_args)
        .map_err(PreparedExecutionError::architecture)?;
    let effective_model_type = "diffusion_gemma".to_owned();
    let mut model = crate::diffusion_gemma::model::TextKernel::<B>::from_partition(
        selected_args,
        definition,
        &partition,
        context,
    )
    .map_err(PreparedExecutionError::mechanism)?;
    model
        .kernel_mut()
        .set_expert_realization(plan.clone())
        .map_err(PreparedExecutionError::architecture)?;
    prepare_family_routed_partition::<B, S, _, _, _, _>(
        model,
        source_architecture,
        selected,
        partition,
        parameters,
        layout,
        None,
        plan,
        store,
        visitor,
        capability_estimate,
        effective_model_type,
    )
}

pub(super) fn prepare_dense<B, S, V>(
    args: &crate::diffusion_gemma::FamilyConfig,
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
    S::LayerState: oi_kit_inference_nn::ReadOnlyAttentionCache<B::Tensor>,
    V: PartitionedArchitectureVisitor<B, S>,
{
    let selected_args = args
        .with_text_formats(selected.base().quantized_formats())
        .map_err(PreparedExecutionError::architecture)?;
    let retained = selected
        .base()
        .requirements()
        .shared_component_definition()
        .ok_or_else(|| {
            PreparedExecutionError::architecture(
                "shared iterative selection has no retained definition",
            )
        })?;
    let definition = crate::replicated_text::executable_component(selected.base())
        .map_err(PreparedExecutionError::architecture)?;
    let parameters = definition.parameters().clone();
    let rank = selected.requirements().topology();
    let layout = derive_partitioned_local_layout(&parameters, rank)
        .map_err(PreparedExecutionError::architecture)?;
    let [owned] = selected.requirements().groups() else {
        return Err(PreparedExecutionError::architecture(
            "shared iterative partition must own one target group",
        ));
    };
    if owned.group().as_str() != crate::diffusion_gemma::model::TEXT_EXECUTION_GROUP {
        return Err(PreparedExecutionError::architecture(
            "shared iterative admission names another execution group",
        ));
    }
    let geometry =
        crate::diffusion_gemma::parallel::local_geometry(&selected_args, &layout, owned.units())
            .map_err(PreparedExecutionError::architecture)?;
    let complete_state = geometry.state_layout().cloned().ok_or_else(|| {
        PreparedExecutionError::architecture("shared iterative partition has no context slots")
    })?;
    let partition = crate::diffusion_gemma::parallel::partition(
        &selected_args,
        definition.clone(),
        &layout,
        owned.units(),
        selected.requirements().ownership().clone(),
    )
    .map_err(PreparedExecutionError::architecture)?;
    let source_architecture = if selected.base().uses_weight_transform() {
        let source_parameters = retained.parameters();
        let source_layout =
            derive_partitioned_transform_source_layout(source_parameters, &parameters, rank)
                .map_err(PreparedExecutionError::architecture)?;
        let source_geometry =
            crate::diffusion_gemma::parallel::local_geometry(args, &source_layout, owned.units())
                .map_err(PreparedExecutionError::architecture)?;
        if source_geometry.state_layout() != Some(&complete_state) {
            return Err(PreparedExecutionError::architecture(
                "shared iterative transform source changed state geometry",
            ));
        }
        let source_partition = crate::diffusion_gemma::parallel::partition(
            args,
            retained.clone(),
            &source_layout,
            owned.units(),
            selected.requirements().ownership().clone(),
        )
        .map_err(PreparedExecutionError::architecture)?;
        selected
            .requirements()
            .validate_binding(&source_partition)
            .map_err(PreparedExecutionError::architecture)?;
        let model = crate::diffusion_gemma::model::TextKernel::<B>::from_partition(
            args.clone(),
            retained.clone(),
            &source_partition,
            context,
        )
        .map_err(PreparedExecutionError::mechanism)?;
        Some((model, source_layout))
    } else {
        None
    };
    let capability_estimate = crate::capability::diffusion_gemma(&selected_args)
        .map_err(PreparedExecutionError::architecture)?;
    let effective_model_type = "diffusion_gemma".to_owned();
    let model = crate::diffusion_gemma::model::TextKernel::<B>::from_partition(
        selected_args,
        definition,
        &partition,
        context,
    )
    .map_err(PreparedExecutionError::mechanism)?;
    selected
        .requirements()
        .validate_binding(&partition)
        .map_err(PreparedExecutionError::architecture)?;
    let tasks = oi_kit_inference_runtime::partition_selected_replicated_text_materialization_tasks(
        selected.materialization_tasks(),
        &parameters,
        &partition,
    )
    .map_err(PreparedExecutionError::architecture)?;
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
