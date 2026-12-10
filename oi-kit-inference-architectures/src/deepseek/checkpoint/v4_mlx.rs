//! SafeTensors layouts published by the DeepSeek V4 MLX conversions.

use super::*;
use oi_kit_inference_checkpoint::schema::TensorRole;
use oi_kit_inference_core::checkpoint::{TensorCatalog, TensorDtype};
use serde_json::Value;

#[derive(Clone, Copy, Debug)]
enum GroupedOutput {
    Stacked,
    Indexed,
}

#[derive(Clone, Debug)]
pub(crate) struct CatalogLayout {
    aliases: BTreeMap<String, String>,
    grouped: BTreeMap<String, GroupedOutput>,
    up_group_expansion: BTreeMap<String, usize>,
}

pub(crate) fn quantization(config: &Value) -> Option<&Value> {
    config
        .get("quantization")
        .or_else(|| config.get("quantization_config"))
        .filter(|value| value.get("bits").is_some() && value.get("group_size").is_some())
}

fn canonical_key(source: &str) -> String {
    let source = source.strip_prefix("model.").unwrap_or(source);
    let mut name = if let Some(suffix) = source.strip_prefix("embed_tokens.") {
        format!("embed.{suffix}")
    } else if let Some(suffix) = source.strip_prefix("lm_head.") {
        format!("head.{suffix}")
    } else {
        source.to_owned()
    };
    for (stored, canonical) in [
        (".attn_hc.", ".hc_attn_"),
        (".ffn_hc.", ".hc_ffn_"),
        (".hc_attn.", ".hc_attn_"),
        (".hc_ffn.", ".hc_ffn_"),
        ("hc_head.", "hc_head_"),
        (".ffn.switch_mlp.gate_proj.", ".ffn.expert_banks.w1."),
        (".ffn.switch_mlp.up_proj.", ".ffn.expert_banks.w3."),
        (".ffn.switch_mlp.down_proj.", ".ffn.expert_banks.w2."),
        (".ffn.experts.w1.", ".ffn.expert_banks.w1."),
        (".ffn.experts.w3.", ".ffn.expert_banks.w3."),
        (".ffn.experts.w2.", ".ffn.expert_banks.w2."),
        (".ffn.shared_experts.gate_proj.", ".ffn.shared_experts.w1."),
        (".ffn.shared_experts.up_proj.", ".ffn.shared_experts.w3."),
        (".ffn.shared_experts.down_proj.", ".ffn.shared_experts.w2."),
    ] {
        if name.contains(stored) {
            name = name.replace(stored, canonical);
        }
    }
    name
}

pub(crate) fn resolve(
    args: &V4Args,
    source: &Value,
    catalog: &TensorCatalog,
) -> Result<Option<V4Args>, String> {
    resolve_layout(args, source, catalog, false)
}

pub(crate) fn resolve_layout(
    args: &V4Args,
    source: &Value,
    catalog: &TensorCatalog,
    standalone_draft: bool,
) -> Result<Option<V4Args>, String> {
    let Some(quantization) = quantization(source) else {
        return Ok(None);
    };
    let mut selected = if standalone_draft
        || catalog
            .descriptors()
            .any(|tensor| tensor.name.starts_with("mtp."))
    {
        args.clone()
    } else {
        args.prediction_target()
            .map_err(|error| error.to_string())?
    };
    let mut layout = CatalogLayout {
        aliases: BTreeMap::new(),
        grouped: BTreeMap::new(),
        up_group_expansion: BTreeMap::new(),
    };
    let mut formats = BTreeMap::new();
    for tensor in catalog.descriptors() {
        let canonical = if standalone_draft {
            let local = tensor.name.strip_prefix("decoder.").unwrap_or(&tensor.name);
            canonical_key(&format!("mtp.0.{local}"))
                .replace(".ffn.gate.e_score_correction_bias", ".ffn.gate.bias")
        } else {
            canonical_key(&tensor.name)
        };
        if layout
            .aliases
            .insert(canonical.clone(), tensor.name.clone())
            .is_some()
        {
            return Err(format!(
                "DeepSeek V4 MLX tensor aliases collide at {canonical}"
            ));
        }
        let Some(raw) = tensor.name.strip_suffix(".weight") else {
            continue;
        };
        let Some(scales) = catalog.get(&format!("{raw}.scales")) else {
            continue;
        };
        if tensor.dtype != TensorDtype::U32 {
            return Err(format!(
                "DeepSeek V4 MLX packed matrix {} must contain U32 words",
                tensor.name
            ));
        }
        let mut metadata = quantization
            .get(raw)
            .cloned()
            .unwrap_or_else(|| quantization.clone());
        if metadata.get("mode").and_then(Value::as_str) == Some("nvfp4")
            && catalog.get(&format!("{raw}.global_scale")).is_none()
        {
            metadata["mode"] = "nvfp4-block".into();
        }
        let mut format: WeightQuantization = serde_json::from_value(metadata)
            .map_err(|error| format!("DeepSeek V4 matrix {}: {error}", tensor.name))?;
        if format.has_biases()
            && scales.dtype == TensorDtype::U8
            && catalog.get(&format!("{raw}.biases")).is_none()
            && canonical.contains(".ffn.expert_banks.")
        {
            // The uniform affine metadata also describes releases retaining MXFP4 expert banks.
            format = WeightQuantization::MxFp4;
        }
        let target = if let Some((root, index)) = canonical
            .strip_suffix(".weight")
            .and_then(|module| module.rsplit_once(".wo_a."))
        {
            if index.parse::<usize>().is_err() {
                return Err(format!("invalid DeepSeek V4 grouped output index {index}"));
            }
            let target = format!("{root}.wo_a.weight");
            layout
                .grouped
                .insert(target.clone(), GroupedOutput::Indexed);
            target
        } else {
            if canonical.ends_with(".wo_a.weight") && tensor.shape.len() == 3 {
                layout
                    .grouped
                    .insert(canonical.clone(), GroupedOutput::Stacked);
            }
            canonical
        };
        let format = LinearFormat::from(format);
        if formats
            .insert(target.clone(), format)
            .is_some_and(|other| other != format)
        {
            return Err(format!(
                "DeepSeek V4 grouped output formats disagree at {target}"
            ));
        }
    }
    for (name, format) in &formats {
        if let Some(root) = name.strip_suffix(".expert_banks.w1.weight") {
            let up_key = format!("{root}.expert_banks.w3.weight");
            let up = formats.get(&up_key);
            if up == Some(format) {
                continue;
            }
            let (LinearFormat::Affine(gate), Some(LinearFormat::Affine(up))) = (format, up) else {
                return Err(format!(
                    "DeepSeek V4 split gate and up formats disagree at {root}"
                ));
            };
            if gate.bits != up.bits || up.group_size % gate.group_size != 0 {
                return Err(format!(
                    "DeepSeek V4 split gate and up formats disagree at {root}"
                ));
            }
            layout.up_group_expansion.insert(
                layout.physical(&up_key).to_owned(),
                (up.group_size / gate.group_size) as usize,
            );
        }
    }
    normalize_v4_weight_formats(&selected, &mut formats);
    let raw_layout = standalone_draft.then(|| layout.clone());
    if standalone_draft {
        layout.prefix_sources(crate::deepseek::draft_safetensors::NAMESPACE);
    }
    selected.mlx_layout = Some(std::sync::Arc::new(layout));
    let mut resolved = selected
        .with_formats(LinearFormat::Dense, formats)
        .map_err(|error| error.to_string())?;
    if let Some(raw_layout) = raw_layout {
        resolved.mlx_layout = Some(std::sync::Arc::new(raw_layout));
    }
    Ok(Some(resolved))
}

impl CatalogLayout {
    pub(crate) fn prefix_sources(&mut self, prefix: &str) {
        for value in self.aliases.values_mut() {
            value.insert_str(0, prefix);
        }
        self.up_group_expansion = std::mem::take(&mut self.up_group_expansion)
            .into_iter()
            .map(|(key, group)| (format!("{prefix}{key}"), group))
            .collect();
    }

    pub(crate) fn physical<'a>(&'a self, key: &'a str) -> &'a str {
        self.aliases.get(key).map_or(key, String::as_str)
    }

    pub(super) fn expanded_expert_recipes<C: RecipeCatalog + ?Sized>(
        &self,
        catalog: &C,
        bank: &GatedProductExpertRecipes,
    ) -> Result<Option<BTreeMap<String, DerivedWeightRecipe>>, String> {
        let DerivedWeightRecipe::Concatenate { axis: 1, inputs } = &bank.gate_up else {
            return Ok(None);
        };
        let [DerivedWeightRecipe::Source {
            key: gate,
            selection: TensorSelection::Full,
        }, DerivedWeightRecipe::Source {
            key: up,
            selection: TensorSelection::Full,
        }] = inputs.as_slice()
        else {
            return Ok(None);
        };
        let Some(&repetitions) = self.up_group_expansion.get(up) else {
            return Ok(None);
        };
        let DerivedWeightRecipe::Source {
            key: down,
            selection: TensorSelection::Full,
        } = &bank.down
        else {
            return Err("DeepSeek V4 MLX affine bank is missing its down projection".into());
        };
        let source = |key: &str, suffix: &str| {
            let module = key.strip_suffix(".weight").unwrap_or(key);
            DerivedWeightRecipe::source(format!("{module}.{suffix}"), TensorSelection::Full)
        };
        let mut recipes = BTreeMap::from([
            (bank.target_gate_up.clone(), bank.gate_up.clone()),
            (bank.target_down.clone(), bank.down.clone()),
        ]);
        for suffix in ["scales", "biases"] {
            let up = source(up, suffix);
            let metadata = up.infer(catalog).map_err(|error| error.to_string())?;
            let [experts, rows, groups] = metadata.shape.as_slice() else {
                return Err(format!("DeepSeek V4 MLX up {suffix} must have rank three"));
            };
            let columns = groups
                .checked_mul(repetitions)
                .ok_or("DeepSeek V4 MLX group count overflow")?;
            // Repeat affine companions within each original group. Packed bits
            // stay untouched and keep their original dequantized values.
            let expanded = DerivedWeightRecipe::Reshape {
                input: Box::new(DerivedWeightRecipe::Stack {
                    axis: 3,
                    inputs: vec![up; repetitions],
                }),
                shape: vec![*experts, *rows, columns],
            };
            let fused = DerivedWeightRecipe::Concatenate {
                axis: 1,
                inputs: vec![source(gate, suffix), expanded],
            };
            fused.infer(catalog).map_err(|error| error.to_string())?;
            let down = source(down, suffix);
            down.infer(catalog).map_err(|error| error.to_string())?;
            recipes.insert(format!("{}_{suffix}", bank.target_gate_up), fused);
            recipes.insert(format!("{}_{suffix}", bank.target_down), down);
        }
        Ok(Some(recipes))
    }

    pub(crate) fn plan(
        &self,
        args: &V4Args,
        specs: Vec<V4TensorSpec>,
    ) -> Result<SafetensorsCheckpointPlan, String> {
        let mut tensors = Vec::new();
        for spec in specs {
            if self.grouped.contains_key(&spec.name) {
                tensors.extend(self.grouped_constraints(args, spec)?);
                continue;
            }
            let source = self.physical(&spec.name);
            let aliases = (source != spec.name).then_some(source.to_owned());
            match spec.operation {
                TensorOperation::Matrix | TensorOperation::MxFp4Matrix => {
                    let mut matrix = matrix_for_linear_format(
                        &spec.name,
                        aliases,
                        spec.shape,
                        spec.format,
                        None,
                    )
                    .map_err(|error| error.to_string())?;
                    if spec.name.contains(".expert_banks.") {
                        for tensor in &mut matrix {
                            tensor.role = TensorRole::RecipeInput;
                            tensor.linear_companion = None;
                        }
                    }
                    tensors.extend(matrix);
                }
                TensorOperation::I32 => tensors.push(
                    SafetensorsTensorConstraint::required(
                        spec.name,
                        spec.shape,
                        StoredDtypeConstraint::OneOf(vec![StoredDtype::I32, StoredDtype::I64]),
                    )
                    .with_aliases(aliases),
                ),
                TensorOperation::Vector | TensorOperation::Dense => tensors.push(
                    SafetensorsTensorConstraint::required(
                        spec.name,
                        spec.shape,
                        StoredDtypeConstraint::Floating,
                    )
                    .with_aliases(aliases),
                ),
            }
        }
        SafetensorsCheckpointPlan::new(
            "DeepSeek V4 MLX SafeTensors",
            tensors,
            Vec::new(),
            CatalogPolicy::non_strict(),
        )
        .map_err(|error| error.to_string())
    }

    fn grouped_constraints(
        &self,
        args: &V4Args,
        spec: V4TensorSpec,
    ) -> Result<Vec<SafetensorsTensorConstraint>, String> {
        let mut tensors = Vec::new();
        let groups = args.o_groups as usize;
        let format = spec.format;
        for mut tensor in matrix_for_linear_format(
            &spec.name,
            std::iter::empty::<String>(),
            spec.shape,
            format,
            None,
        )
        .map_err(|error| error.to_string())?
        {
            let suffix = tensor
                .key
                .strip_prefix(spec.name.trim_end_matches(".weight"))
                .ok_or("DeepSeek V4 grouped output companion lacks its projection root")?;
            if !tensor.shape[0].is_multiple_of(groups) {
                return Err("DeepSeek V4 grouped output rows do not divide its groups".into());
            }
            tensor.shape[0] /= groups;
            tensor.role = TensorRole::RecipeInput;
            tensor.linear_companion = None;
            tensor.linear_format = None;
            match self.grouped[&spec.name] {
                GroupedOutput::Stacked => {
                    tensor.key = self.physical(&tensor.key).to_owned();
                    tensor.shape.insert(0, groups);
                    tensors.push(tensor);
                }
                GroupedOutput::Indexed => {
                    let prefix = spec.name.trim_end_matches(".weight");
                    for index in 0..groups {
                        let mut tensor = tensor.clone();
                        tensor.key = self
                            .physical(&format!("{prefix}.{index}{suffix}"))
                            .to_owned();
                        tensors.push(tensor);
                    }
                }
            }
        }
        Ok(tensors)
    }

    pub(super) fn grouped_output_recipes<C: RecipeCatalog + ?Sized>(
        &self,
        args: &V4Args,
        catalog: &C,
        layer: usize,
    ) -> Result<BTreeMap<String, DerivedWeightRecipe>, String> {
        let root = if layer < args.num_hidden_layers as usize {
            format!("layers.{layer}.attn.wo_a")
        } else {
            format!("mtp.{}.attn.wo_a", layer - args.num_hidden_layers as usize)
        };
        let weight = format!("{root}.weight");
        let Some(layout) = self.grouped.get(&weight) else {
            return Ok(BTreeMap::new());
        };
        let quantization = args.linear_format_for(&weight).weight_quantization();
        let mut recipes = BTreeMap::new();
        for suffix in ["weight", "scales", "biases"]
            .into_iter()
            .take(quantization.map_or(1, |format| if format.has_biases() { 3 } else { 2 }))
        {
            let target = format!("{root}.{suffix}");
            let recipe = match layout {
                GroupedOutput::Stacked => {
                    let source = self.physical(&target);
                    let metadata = catalog
                        .tensor_metadata(source)
                        .map_err(|error| error.to_string())?;
                    let [groups, rows, columns] = metadata.logical_shape.as_slice() else {
                        return Err(format!(
                            "DeepSeek V4 grouped output {source} has invalid rank"
                        ));
                    };
                    DerivedWeightRecipe::Reshape {
                        input: Box::new(DerivedWeightRecipe::source(source, TensorSelection::Full)),
                        shape: vec![groups * rows, *columns],
                    }
                }
                GroupedOutput::Indexed => DerivedWeightRecipe::Concatenate {
                    axis: 0,
                    inputs: (0..args.o_groups)
                        .map(|index| {
                            let source = format!("{root}.{index}.{suffix}");
                            DerivedWeightRecipe::source(
                                self.physical(&source),
                                TensorSelection::Full,
                            )
                        })
                        .collect(),
                },
            };
            recipes.insert(target, recipe);
        }
        Ok(recipes)
    }
}
