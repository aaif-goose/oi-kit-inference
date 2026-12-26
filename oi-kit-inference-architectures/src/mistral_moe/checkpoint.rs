//! Project the common decoder and tower declarations onto published storage.
use crate::{
    latent_moe::{checkpoint::mla_moe_safetensors_plan, LayerPolicy, MlaMoeArgs},
    pixtral::{names::consolidated_name, vision::specs::VisionSpec},
};
use oi_kit_inference_checkpoint::{
    schema::{
        SafetensorsCheckpointPlan, SafetensorsTensorConstraint as Constraint,
        StoredDtypeConstraint as Dtype, TensorRole,
    },
    StoredDtype,
};
use oi_kit_inference_nn::DeclareLogicalParameters;

pub(super) fn native_name(key: &str) -> Result<String, String> {
    let mut name =
        consolidated_name(key, false).ok_or_else(|| format!("unknown Mistral tensor {key}"))?;
    for component in ["experts", "shared_experts", "gate"] {
        name = name.replace(
            &format!(".feed_forward.{component}."),
            &format!(".{component}."),
        );
    }
    Ok(name)
}
pub(super) fn hf_name(key: &str) -> Result<String, String> {
    if key.starts_with("model.vision_tower.") || key.starts_with("model.multi_modal_projector.") {
        Ok(key["model.".len()..].to_string())
    } else {
        Ok(format!("language_model.{key}"))
    }
}
pub(super) fn mlx_name(key: &str) -> Result<String, String> {
    Ok(hf_name(key)?.replacen("vision_tower.", "vision_tower.vision_model.", 1))
}

fn projection(tensors: &mut Vec<Constraint>, key: String, shape: Vec<usize>, static_fp8: bool) {
    let dtype = Dtype::OneOf(vec![StoredDtype::BF16, StoredDtype::F32, StoredDtype::F16]);
    if !static_fp8 {
        tensors.push(Constraint::required(key, shape, dtype));
        return;
    }
    let count = shape[0];
    let packed = shape.len() == 3;
    let stem = key.strip_suffix(".weight").unwrap_or(&key);
    for (field, shape) in if packed {
        [
            ("_activation_scale", vec![count]),
            ("_scale_inv", vec![count, 1, 1]),
        ]
    } else {
        [(".activation_scale", vec![]), (".weight_scale_inv", vec![])]
    } {
        let calibration = if packed || stem.contains(".mlp.experts.") {
            Dtype::Exact(StoredDtype::BF16)
        } else {
            dtype.clone()
        };
        let mut scale = Constraint::required(format!("{stem}{field}"), shape, calibration);
        scale.role = TensorRole::RecipeInput;
        tensors.push(scale);
    }
    tensors.push(Constraint::required(
        key,
        shape,
        Dtype::Exact(StoredDtype::F8E4M3),
    ));
}

pub(crate) fn plan(args: &MlaMoeArgs) -> Result<SafetensorsCheckpointPlan, String> {
    let base = mla_moe_safetensors_plan(args, false)?;
    let mut tensors = Vec::new();
    for t in base.common_tensors {
        if args.static_fp8
            && t.shape.len() == 2
            && t.key.starts_with("model.layers.")
            && !t.key.ends_with(".gate.weight")
        {
            projection(&mut tensors, t.key, t.shape, true);
        } else {
            tensors.push(t)
        }
    }
    if args.mlx_switch_mlp {
        for group in base.layout_groups {
            let mut variants = group.variants.into_iter();
            let switch = variants
                .next()
                .filter(|v| v.id == "mlx switch" && variants.len() == 0)
                .ok_or("missing MLX switch declarations")?;
            tensors.extend(switch.tensors);
        }
    } else if args.independent_experts {
        for group in base.layout_groups {
            let split = group
                .variants
                .into_iter()
                .find(|v| v.id == "split")
                .ok_or("missing independent expert declarations")?;
            for t in split.tensors {
                if args.static_fp8 {
                    projection(&mut tensors, t.key, t.shape, true);
                    tensors.last_mut().expect("static expert projection").role =
                        TensorRole::RecipeInput;
                } else {
                    tensors.push(t)
                }
            }
        }
    } else {
        for (i, p) in args.layer_schedule.iter().enumerate() {
            if *p != LayerPolicy::SparseMoe {
                continue;
            }
            let experts = args.n_routed_experts as usize;
            let width = args.moe_intermediate_size as usize;
            let hidden = args.hidden_size as usize;
            for (field, shape) in [
                ("gate_up_proj", vec![experts, width * 2, hidden]),
                ("down_proj", vec![experts, hidden, width]),
            ] {
                projection(
                    &mut tensors,
                    format!("model.layers.{i}.mlp.experts.{field}"),
                    shape,
                    args.static_fp8,
                );
            }
        }
    }
    if let Some(image) = &args.image {
        let tower = VisionSpec::new(image).map_err(|e| e.to_string())?;
        for p in tower.logical_parameters().map_err(|e| e.to_string())? {
            tensors.extend(crate::pixtral::checkpoint::image_constraints(
                p.parameter.id.as_str(),
                p.shape,
                args.mlx_affine(),
                false,
            )?);
        }
    }
    for t in &mut tensors {
        let mut key = args.source_name.ok_or("missing SafeTensors namespace")?(&t.key)?;
        if !args.static_fp8 && args.independent_experts {
            key = key.replace(".qscale_weight", ".weight_scale");
        }
        t.aliases = vec![key];
    }
    SafetensorsCheckpointPlan::new(
        "Mistral MLA SafeTensors",
        tensors,
        vec![],
        base.catalog_policy,
    )
    .map_err(|e| e.to_string())
}
