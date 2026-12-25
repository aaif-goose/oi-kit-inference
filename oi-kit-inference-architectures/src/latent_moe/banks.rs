//! Shared routed bank, selector and static resource declarations.
use super::{moe::RoutedSpec, LayerPolicy, MlaMoeArgs};
use crate::decoder::StaticModuleSpec;
use oi_kit_inference_nn::Error;
pub(super) fn declare_static_spec(args: &MlaMoeArgs) -> StaticModuleSpec {
    StaticModuleSpec {
        normalization_groups: None,
        embedding_weight: "model.embed_tokens.weight".into(),
        normalization_weight: "model.norm.weight".into(),
        head_weight: "lm_head.weight".into(),
        vocabulary: args.vocab_size,
        hidden_size: args.hidden_size,
        normalization_epsilon: args.rms_norm_eps,
        normalization_offset: 0.0,
        embedding_format: args.linear_format_for("model.embed_tokens.weight"),
        // Published V3/R1 checkpoints keep the output head dense, including
        // otherwise block-FP8 models. An explicit selected format also covers
        // GGUF storage and admitted load-time transformations of the head.
        head_format: args
            .linear_formats
            .get("lm_head.weight")
            .copied()
            .unwrap_or(oi_kit_inference_checkpoint::LinearFormat::Dense),
        tied_head: false,
    }
}

/// Returns the provider-owned bank projected from the complete routed declaration.
pub fn expert_bank_spec(
    args: &MlaMoeArgs,
    layer: usize,
) -> Result<oi_kit_inference_nn::GroupedGatedProductSpec, Error> {
    Ok(routed_spec(args, layer, None)?.parameters.experts)
}

/// Traverses the validated target and prediction schedule into construction-owned banks.
pub(crate) fn expert_bank_specs(
    args: &MlaMoeArgs,
) -> Result<std::collections::BTreeMap<usize, oi_kit_inference_nn::GroupedGatedProductSpec>, Error>
{
    args.validate().map_err(Error::backend)?;
    let target = usize::try_from(args.num_hidden_layers).map_err(Error::backend)?;
    let prediction = usize::try_from(args.num_nextn_predict_layers).map_err(Error::backend)?;
    let total = target
        .checked_add(prediction)
        .ok_or_else(|| Error::backend("expert layer count overflowed"))?;
    (0..total)
        .filter(|layer| {
            *layer >= target || args.layer_schedule.get(*layer) == Some(&LayerPolicy::SparseMoe)
        })
        .map(|layer| expert_bank_spec(args, layer).map(|bank| (layer, bank)))
        .collect()
}

/// Declares one sparse target or prediction invocation and its complete parameter scope.
pub(super) fn declare_routed_spec(args: &MlaMoeArgs, layer: usize) -> Result<RoutedSpec, Error> {
    use oi_kit_inference_nn::{
        DeclareLogicalParameters, GatedProductPolicy, GroupScoring, LinearSpec, ParameterSpec,
        TopKGroupSelectionSpec, TopKGroupSelectorSpec,
    };
    let target = usize::try_from(args.num_hidden_layers).map_err(Error::backend)?;
    let end = usize::try_from(
        args.num_hidden_layers
            .checked_add(args.num_nextn_predict_layers)
            .ok_or_else(|| Error::backend("MLA/MoE total layer count overflowed"))?,
    )
    .map_err(Error::backend)?;
    if layer < target {
        if args.layer_schedule.get(layer) != Some(&LayerPolicy::SparseMoe) {
            return Err(Error::backend(format!(
                "MLA/MoE layer {layer} is not sparse"
            )));
        }
    } else if layer >= end {
        return Err(Error::backend(format!(
            "MLA/MoE prediction layer {layer} is outside {target}..{end}"
        )));
    }
    let root = format!("model.layers.{layer}.mlp");
    let parameter = |name: String| ParameterSpec::trainable(name).map_err(Error::backend);
    let router_name = format!("{root}.gate.weight");
    let router_format = args
        .linear_formats
        .get(&router_name)
        .copied()
        .unwrap_or(oi_kit_inference_checkpoint::LinearFormat::Dense);
    let selector = TopKGroupSelectorSpec::new(
        args.hidden_size,
        parameter(router_name.clone())?,
        crate::linear_format::standard_linear_format(&router_name, router_format)?,
        TopKGroupSelectionSpec::new(
            args.n_routed_experts,
            args.num_experts_per_tok,
            match args.routing {
                super::config::Routing::Softmax => GroupScoring::Softmax,
                super::config::Routing::CorrectedSigmoid => GroupScoring::Sigmoid,
            },
            args.norm_topk_prob,
        )?
        .with_groups(args.n_group, args.topk_group)?
        .with_weight_policy(1e-20, args.routed_scaling_factor)?
        .with_order(if args.static_fp8 {
            oi_kit_inference_nn::GroupSelectionOrder::Partition
        } else {
            oi_kit_inference_nn::GroupSelectionOrder::Ranked
        }),
    )?;
    let selector = match args.routing {
        super::config::Routing::Softmax if args.static_fp8 => {
            selector.with_arithmetic(oi_kit_inference_nn::RoutingArithmetic::uniform(
                oi_kit_inference_nn::RoutingPrecision::Float32,
            ))
        }
        super::config::Routing::Softmax => selector,
        super::config::Routing::CorrectedSigmoid => selector
            .with_correction_bias(parameter(format!("{root}.gate.e_score_correction_bias"))?)?,
    };
    let experts = {
        let projection = |field: &str, row_layout| {
            let name = format!("{root}.experts.{field}");
            crate::linear_format::standard_expert_projection(
                &name,
                None,
                args.linear_format_for(&name),
                row_layout,
            )
        };
        oi_kit_inference_nn::GroupedGatedProductSpec::new(
            args.n_routed_experts,
            args.hidden_size,
            args.moe_intermediate_size,
            args.hidden_size,
            GatedProductPolicy::ordinary_silu(),
            oi_kit_inference_nn::GatedProductGroupLayout::Packed {
                gate_up: projection(
                    "gate_up_proj",
                    oi_kit_inference_nn::LinearRowLayout::equal_partitions(2)?,
                )?,
                down: projection(
                    "down_proj",
                    oi_kit_inference_nn::LinearRowLayout::Contiguous,
                )?,
            },
        )?
    };
    let experts = if args.static_fp8 || args.layout == super::config::MlaLayout::GlmSafeTensors {
        experts.with_reduction(oi_kit_inference_nn::GroupReduction::SequentialGroupOrder)
    } else {
        experts
    };
    let width = args
        .moe_intermediate_size
        .checked_mul(args.n_shared_experts)
        .ok_or_else(|| Error::backend("MLA/MoE shared expert width overflowed"))?;
    let linear = |field: &str, input, output| {
        let name = format!("{root}.shared_experts.{field}.weight");
        Ok::<_, Error>(LinearSpec {
            input,
            output,
            format: super::specs::projection_format(args, &name)?,
            weight: parameter(name)?,
            bias: None,
        })
    };
    let spec = RoutedSpec {
        parameters: oi_kit_inference_nn::RoutedGatedProductSpec { selector, experts },
        shared: oi_kit_inference_nn::SplitGatedProductSpec::new(
            linear("gate_proj", args.hidden_size, width)?,
            linear("up_proj", args.hidden_size, width)?,
            linear("down_proj", width, args.hidden_size)?,
            GatedProductPolicy::ordinary_silu(),
        )?,
    };
    spec.logical_parameters()?;
    Ok(spec)
}

/// Retained routed ownership with an explicitly selected provider bank.
pub(crate) fn routed_spec(
    args: &MlaMoeArgs,
    layer: usize,
    experts: Option<oi_kit_inference_nn::GroupedGatedProductSpec>,
) -> Result<RoutedSpec, Error> {
    let mut spec = args
        .parameters()
        .block(&format!("model.layers.{layer}"))?
        .routed
        .clone()
        .ok_or_else(|| Error::backend("MLA/MoE invocation has no routed scope"))?;
    if let Some(experts) = experts {
        spec.parameters.experts = experts;
    }
    oi_kit_inference_nn::DeclareLogicalParameters::logical_parameters(&spec)?;
    Ok(spec)
}
