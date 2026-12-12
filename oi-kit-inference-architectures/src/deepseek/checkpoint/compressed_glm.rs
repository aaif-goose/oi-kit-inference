//! Compressed-tensors layouts for GLM's fused MLA and independent expert sources.

use super::{mla_moe_source_linear_shapes, DerivedWeightRecipe, MlaMoeArgs, TensorSelection};
use oi_kit_inference_checkpoint::{
    recipe::RecipeDtype,
    schema::{
        matrix_for_linear_format, MatrixScaleNames, SafetensorsTensorConstraint,
        StoredDtypeConstraint, TensorRole,
    },
    BlockFp8Format, BlockFp8ScaleEncoding, LinearFormat, StoredDtype,
};
use oi_kit_inference_core::checkpoint::TensorCatalog;
use oi_kit_inference_nn::{DeclareLogicalParameters, LogicalParameterRole};
use serde_json::Value;
use std::collections::BTreeMap;

pub(crate) fn is_declared(source: &Value) -> bool {
    source["quantization_config"]["quant_method"] == "compressed-tensors"
}

enum Target {
    Linear,
    Exact(String),
    Pattern(regex::Regex),
}

impl Target {
    fn parse(value: &Value, allow_linear: bool) -> Result<Self, String> {
        let name = value
            .as_str()
            .ok_or("compressed-tensors target is not a string")?;
        if name == "Linear" && allow_linear {
            return Ok(Self::Linear);
        }
        if let Some(pattern) = name.strip_prefix("re:") {
            return regex::Regex::new(pattern)
                .map(Self::Pattern)
                .map_err(|error| error.to_string());
        }
        Ok(Self::Exact(name.to_owned()))
    }

    fn matches(&self, module: &str) -> bool {
        match self {
            Self::Linear => true,
            Self::Exact(name) => name == module,
            Self::Pattern(pattern) => pattern.is_match(module),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Encoding {
    ChannelFp8,
    NvFp4,
}

struct Plan {
    groups: Vec<(Encoding, Vec<Target>)>,
    ignored: Vec<Target>,
}

fn policy(source: &Value) -> Result<Plan, String> {
    let q = &source["quantization_config"];
    let invalid = || "unsupported GLM compressed-tensors policy".to_string();
    let groups = q["config_groups"].as_object().ok_or_else(invalid)?;
    if source["model_type"] != "glm4_moe_lite"
        || q["quantization_status"] != "compressed"
        || !q["kv_cache_scheme"].is_null()
    {
        return Err(invalid());
    }
    let mut bindings = Vec::new();
    for group in groups.values() {
        let weight = &group["weights"];
        let input = &group["input_activations"];
        let (encoding, bits, strategy) = match group["format"].as_str() {
            Some("float-quantized") if input["strategy"] == "token" && input["dynamic"] == true => {
                (Encoding::ChannelFp8, 8, "channel")
            }
            Some("nvfp4-pack-quantized")
                if weight["group_size"] == 16
                    && weight["scale_dtype"] == "torch.float8_e4m3fn"
                    && input["strategy"] == "tensor_group"
                    && input["dynamic"] == "local"
                    && input["group_size"] == 16
                    && input["scale_dtype"] == "torch.float8_e4m3fn" =>
            {
                (Encoding::NvFp4, 4, "tensor_group")
            }
            _ => return Err(invalid()),
        };
        if weight["num_bits"] != bits
            || weight["type"] != "float"
            || weight["dynamic"] != false
            || weight["symmetric"] != true
            || weight["strategy"] != strategy
            || input["num_bits"] != bits
            || input["type"] != "float"
            || input["symmetric"] != true
            || !group["output_activations"].is_null()
        {
            return Err(invalid());
        }
        let targets = group["targets"].as_array().ok_or_else(invalid)?;
        if targets.is_empty() {
            return Err(invalid());
        }
        bindings.push((
            encoding,
            targets
                .iter()
                .map(|target| Target::parse(target, encoding == Encoding::ChannelFp8))
                .collect::<Result<Vec<_>, _>>()?,
        ));
    }
    if !matches!(
        (q["format"].as_str(), bindings.as_slice()),
        (Some("float-quantized"), [(Encoding::ChannelFp8, _)])
            | (
                Some("mixed-precision"),
                [(Encoding::ChannelFp8, _), (Encoding::NvFp4, _)]
            )
    ) {
        return Err(invalid());
    }
    let ignored = q["ignore"]
        .as_array()
        .ok_or_else(invalid)?
        .iter()
        .map(|target| Target::parse(target, false))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Plan {
        groups: bindings,
        ignored,
    })
}

pub(crate) fn validate(source: &Value) -> Result<(), String> {
    policy(source).map(|_| ())
}

pub(crate) fn resolve(
    args: &MlaMoeArgs,
    source: &Value,
    catalog: &TensorCatalog,
) -> Result<MlaMoeArgs, String> {
    let prediction_root = format!("model.layers.{}.", args.num_hidden_layers);
    let selected = if args.num_nextn_predict_layers > 0
        && !catalog
            .descriptors()
            .any(|entry| entry.name.starts_with(&prediction_root))
    {
        args.prediction_target()
            .map_err(|error| error.to_string())?
    } else {
        args.clone()
    };
    with_policy(selected, source)
}

pub(super) fn with_policy(mut selected: MlaMoeArgs, source: &Value) -> Result<MlaMoeArgs, String> {
    let policy = policy(source)?;
    let mut formats = BTreeMap::new();
    let mut banks = BTreeMap::new();
    for (name, shape) in mla_moe_source_linear_shapes(&selected)? {
        let module = stem(&name)?;
        // The GLM router uses a standalone, uncompressed parameter and correction bias.
        if module.ends_with(".mlp.gate")
            || policy.ignored.iter().any(|target| target.matches(module))
        {
            continue;
        }
        let Some((encoding, _)) = policy
            .groups
            .iter()
            .find(|(_, targets)| targets.iter().any(|target| target.matches(module)))
        else {
            continue;
        };
        let format = match encoding {
            Encoding::ChannelFp8 => {
                let columns = i32::try_from(shape[1]).map_err(|error| error.to_string())?;
                LinearFormat::E4M3BlockFp8(
                    BlockFp8Format::new(1, columns, BlockFp8ScaleEncoding::FloatingPoint)
                        .map_err(|error| error.to_string())?,
                )
            }
            Encoding::NvFp4 => LinearFormat::NvFp4,
        };
        if let Some((root, member)) = module.split_once(".experts.") {
            let (_, projection) = member.split_once('.').ok_or("invalid GLM expert source")?;
            let projection = if projection == "down_proj" {
                "down_proj"
            } else {
                "gate_up_proj"
            };
            let bank = format!("{root}.experts.{projection}");
            if banks
                .insert(bank.clone(), format)
                .is_some_and(|prior| prior != format)
            {
                return Err(format!("GLM expert bank {bank} has mixed source encodings"));
            }
        } else {
            formats.insert(name, format);
        }
    }
    formats.extend(banks);
    selected.set_glm_compressed_formats(formats)?;
    Ok(selected)
}

pub(super) fn stem(name: &str) -> Result<&str, String> {
    name.strip_suffix(".weight")
        .ok_or_else(|| format!("invalid compressed GLM matrix name {name}"))
}

pub(super) fn fp8_constraints(
    name: &str,
    shape: Vec<usize>,
    format: LinearFormat,
) -> Result<Vec<SafetensorsTensorConstraint>, String> {
    let mut slots = matrix_for_linear_format(
        name,
        std::iter::empty::<String>(),
        shape,
        format,
        Some(MatrixScaleNames {
            key: format!("{}.weight_scale", stem(name)?),
            aliases: Vec::new(),
        }),
    )
    .map_err(|error| error.to_string())?;
    slots[1].dtype = StoredDtypeConstraint::Exact(StoredDtype::BF16);
    slots[1].role = TensorRole::RecipeInput;
    slots[1].linear_companion = None;
    Ok(slots)
}

pub(super) fn projection_recipes(
    outputs: &mut BTreeMap<String, DerivedWeightRecipe>,
    spec: &impl DeclareLogicalParameters,
) -> Result<(), String> {
    for parameter in spec
        .logical_parameters()
        .map_err(|error| error.to_string())?
    {
        if parameter.role != LogicalParameterRole::LinearWeight {
            continue;
        }
        let name = parameter.parameter.id.as_str();
        match parameter.linear_format.map(|format| format.encoding()) {
            Some(LinearFormat::E4M3BlockFp8(_)) => {
                let module = stem(name)?;
                outputs.insert(
                    format!("{module}.weight_scale_inv"),
                    DerivedWeightRecipe::source(
                        format!("{module}.weight_scale"),
                        TensorSelection::Full,
                    ),
                );
            }
            Some(LinearFormat::NvFp4) => nvfp4_recipes(outputs, name, &parameter.shape)?,
            _ => {}
        }
    }
    Ok(())
}

pub(super) fn nvfp4_constraints(
    module: &str,
    shape: &[usize],
) -> Result<Vec<SafetensorsTensorConstraint>, String> {
    let &[rows, columns] = shape else {
        return Err(format!(
            "compressed GLM projection {module} is not a matrix"
        ));
    };
    let layout = oi_kit_inference_checkpoint::nvfp4::NvFp4MatrixFormat::new(rows, columns, 1)
        .map_err(|error| error.to_string())?;
    let exact = |suffix, shape: Vec<_>, dtype, role| {
        let mut slot = SafetensorsTensorConstraint::required(
            format!("{module}.{suffix}"),
            shape,
            StoredDtypeConstraint::Exact(dtype),
        );
        slot.role = role;
        slot
    };
    Ok(vec![
        exact(
            "weight_packed",
            layout.packed_shape().to_vec(),
            StoredDtype::U8,
            TensorRole::RecipeInput,
        ),
        exact(
            "weight_scale",
            layout.block_scale_shape().to_vec(),
            StoredDtype::F8E4M3,
            TensorRole::RecipeInput,
        ),
        exact(
            "weight_global_scale",
            vec![1],
            StoredDtype::F32,
            TensorRole::RecipeInput,
        ),
        exact(
            "input_global_scale",
            vec![1],
            StoredDtype::F32,
            TensorRole::ArtifactMetadata,
        ),
    ])
}

pub(super) fn nvfp4_recipes(
    outputs: &mut BTreeMap<String, DerivedWeightRecipe>,
    name: &str,
    shape: &[usize],
) -> Result<(), String> {
    let module = stem(name)?;
    let &[rows, columns] = shape else {
        return Err(format!(
            "compressed GLM projection {module} is not a matrix"
        ));
    };
    let source = |suffix| {
        Box::new(DerivedWeightRecipe::source(
            format!("{module}.{suffix}"),
            TensorSelection::Full,
        ))
    };
    outputs.extend([
        (
            name.to_owned(),
            DerivedWeightRecipe::View {
                input: source("weight_packed"),
                dtype: RecipeDtype::U32,
                shape: vec![rows, columns / 8],
            },
        ),
        (
            format!("{module}.scales"),
            DerivedWeightRecipe::View {
                input: source("weight_scale"),
                dtype: RecipeDtype::U8,
                shape: vec![rows, columns / 16],
            },
        ),
        (
            format!("{module}.global_scale"),
            DerivedWeightRecipe::ReciprocalF32Scale {
                input: Box::new(DerivedWeightRecipe::Reshape {
                    input: source("weight_global_scale"),
                    shape: vec![],
                }),
            },
        ),
    ]);
    Ok(())
}
