//! Compressed-tensors admission and parameter policy for GLM.
use crate::latent_moe::{
    checkpoint::{compressed::stem, mla_moe_source_linear_shapes},
    MlaMoeArgs,
};
use oi_kit_inference_checkpoint::{BlockFp8Format, BlockFp8ScaleEncoding, LinearFormat};
use oi_kit_inference_core::checkpoint::TensorCatalog;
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

pub(crate) fn with_policy(mut selected: MlaMoeArgs, source: &Value) -> Result<MlaMoeArgs, String> {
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
    selected.set_compressed_formats(formats)?;
    Ok(selected)
}
