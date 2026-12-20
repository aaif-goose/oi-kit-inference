//! Published Glimmer block layouts. Physical companions belong to the matrix
//! recipe, while calibrated activation scales are independent layer parameters.
use super::*;
use oi_kit_inference_checkpoint::{
    recipe::BlockEncoding as Encoding, schema::TensorRole, StoredDtype as D,
};
use serde_json::Value;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Package {
    Fractional,
    ModelOpt,
}

impl Package {
    pub(crate) fn parse(q: &Value, draft: bool) -> Result<Self, String> {
        if q["quant_method"] == "fractional_q4"
            && q["format"] == "packed"
            && q["bits"] == 4
            && q["group_size"] == 256
        {
            Ok(Self::Fractional)
        } else if q["quant_method"] == "modelopt"
            && q["kv_cache_quant_algo"].is_null()
            && (if draft {
                q["quant_algo"] == "W4A16_NVFP4" && q["group_size"] == 16
            } else {
                q["quant_algo"] == "MIXED_PRECISION"
            })
        {
            Ok(Self::ModelOpt)
        } else {
            Err("invalid Glimmer packed quantization declaration".into())
        }
    }

    fn encoding(self, base: &str) -> Option<Encoding> {
        if base.starts_with("model.vision_tower.layers.")
            && (base.contains(".attn.") || base.contains(".mlp."))
        {
            return Some(match self {
                Self::Fractional if base.ends_with(".v_proj") || base.ends_with(".fc2") => {
                    Encoding::Symmetric8
                }
                Self::Fractional => Encoding::Affine4,
                Self::ModelOpt if base.ends_with(".fc1") => Encoding::NvFp4,
                Self::ModelOpt => Encoding::MxFp8,
            });
        }
        if matches!(base, "model.language_model.embed_tokens" | "lm_head" | "fc")
            || ((base.starts_with("model.language_model.layers.") || base.starts_with("layers."))
                && base.ends_with("_proj")
                && (base.contains(".self_attn.") || base.contains(".mlp.")))
        {
            return Some(match self {
                Self::Fractional => Encoding::Fractional4,
                Self::ModelOpt => Encoding::NvFp4,
            });
        }
        None
    }

    pub(super) fn validate_layers(self, args: &DecoderConfig, q: &Value) -> Result<(), String> {
        if self != Self::ModelOpt {
            return Ok(());
        }
        let map = q["quantized_layers"]
            .as_object()
            .ok_or("missing ModelOpt quantized_layers")?;
        let mut count = 0;
        for tensor in safetensors_plan(args)?.common_tensors {
            let Some(base) = tensor
                .key
                .strip_suffix(".weight_scale")
                .or_else(|| tensor.key.strip_suffix(".weight_scale_inv"))
            else {
                continue;
            };
            let (algo, group) = match self.encoding(base) {
                Some(Encoding::MxFp8) => ("MXFP8", 32),
                Some(Encoding::NvFp4) if calibrated(base) => ("NVFP4", 16),
                Some(Encoding::NvFp4) => ("W4A16_NVFP4", 16),
                _ => return Err(format!("unknown ModelOpt layer {base}")),
            };
            let entry = map
                .get(base)
                .ok_or_else(|| format!("missing ModelOpt layer {base}"))?;
            if entry["quant_algo"] != algo || entry["group_size"] != group {
                return Err(format!("wrong ModelOpt format for {base}"));
            }
            count += 1;
        }
        if count != map.len() {
            return Err("unexpected ModelOpt layer".into());
        }
        Ok(())
    }

    pub(crate) fn expand(
        self,
        tensors: &mut Vec<SafetensorsTensorConstraint>,
    ) -> Result<(), String> {
        for tensor in std::mem::take(tensors) {
            let base = tensor.key.strip_suffix(".weight");
            let Some((base, encoding)) = base.and_then(|b| self.encoding(b).map(|e| (b, e))) else {
                let mut tensor = tensor;
                tensor.dtype =
                    StoredDtypeConstraint::Exact(if tensor.key.ends_with(".input_scale") {
                        D::F32
                    } else {
                        D::BF16
                    });
                tensors.push(tensor);
                continue;
            };
            let &[rows, columns] = tensor.shape.as_slice() else {
                return Err(format!("expected matrix {base}"));
            };
            let (weight, divisor, group, scale) = match encoding {
                Encoding::Fractional4 => (D::U8, 2, 256, D::F16),
                Encoding::Affine4 => (D::U8, 2, 32, D::F16),
                Encoding::Symmetric8 => (D::I8, 1, 32, D::F16),
                Encoding::NvFp4 => (D::U8, 2, 16, D::F8E4M3),
                Encoding::MxFp8 => (D::F8E4M3, 1, 32, D::U8),
            };
            if !columns.is_multiple_of(group) {
                return Err(format!("incomplete packed group in {base}"));
            }
            for (i, suffix) in operands(encoding).iter().enumerate() {
                let (dtype, shape) = match i {
                    0 => (weight.clone(), vec![rows, columns / divisor]),
                    2 if encoding == Encoding::NvFp4 => (
                        D::F32,
                        if calibrated(base) || base == "fc" || base.starts_with("layers.") {
                            vec![]
                        } else {
                            vec![1]
                        },
                    ),
                    _ => (scale.clone(), vec![rows, columns / group]),
                };
                let mut input = SafetensorsTensorConstraint::required(
                    format!("{base}.{suffix}"),
                    shape,
                    StoredDtypeConstraint::Exact(dtype),
                );
                input.role = TensorRole::RecipeInput;
                tensors.push(input);
            }
        }
        Ok(())
    }

    pub(crate) fn recipes(
        self,
        plan: &SafetensorsCheckpointPlan,
    ) -> BTreeMap<String, DerivedWeightRecipe> {
        plan.common_tensors
            .iter()
            .filter(|t| t.role == TensorRole::RecipeInput)
            .filter_map(|t| {
                let base = t
                    .key
                    .strip_suffix(".weight_scale")
                    .or_else(|| t.key.strip_suffix(".weight_scale_inv"))?;
                let format = self.encoding(base)?;
                let inputs = operands(format)
                    .iter()
                    .map(|suffix| {
                        DerivedWeightRecipe::source(
                            format!("{base}.{suffix}"),
                            TensorSelection::Full,
                        )
                    })
                    .collect();
                Some((
                    canonical_safetensors_target(&format!("{base}.weight")),
                    DerivedWeightRecipe::DecodeBlocks { format, inputs },
                ))
            })
            .collect()
    }
}
fn calibrated(base: &str) -> bool {
    base.starts_with("model.language_model.layers.") && base.contains(".mlp.")
}
fn operands(format: Encoding) -> &'static [&'static str] {
    match format {
        Encoding::Fractional4 => &["weight_packed", "weight_scale", "weight_offset"],
        Encoding::Affine4 => &["weight_packed", "weight_scale", "weight_min"],
        Encoding::Symmetric8 => &["weight", "weight_scale"],
        Encoding::NvFp4 => &["weight", "weight_scale", "weight_scale_2"],
        Encoding::MxFp8 => &["weight", "weight_scale_inv"],
    }
}
