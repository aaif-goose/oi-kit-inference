//! Published fused text and vision projections in the MLX conversion.

use super::*;
use oi_kit_inference_checkpoint::schema::TensorRole;

struct FusedProjection {
    source: String,
    target_root: String,
    fields: &'static [&'static str],
    widths: Vec<usize>,
    head_width: usize,
    suffixes: &'static [&'static str],
}

fn fused_projections(args: &DecoderConfig) -> Result<Vec<FusedProjection>, String> {
    let mut projections = Vec::new();
    for layer in 0..args.num_hidden_layers as usize {
        let prefix = format!("model.layers.{layer}.self_attn");
        let heads = args
            .attention(layer)
            .map_err(|error| error.to_string())?
            .parameters
            .projection
            .geometry;
        let format = args.linear_format_for(&format!("{prefix}.q_proj.weight"));
        let suffixes: &[_] = match format {
            oi_kit_inference_checkpoint::LinearFormat::Dense => &["weight"],
            oi_kit_inference_checkpoint::LinearFormat::Affine(_) => &["weight", "scales", "biases"],
            _ => {
                return Err(format!(
                    "unsupported fused Muse Spark attention format {format:?}"
                ))
            }
        };
        projections.push(FusedProjection {
            source: format!("model.language_model.layers.{layer}.self_attn.qkvg_proj"),
            target_root: prefix,
            fields: &["q_proj", "k_proj", "v_proj", "gate_proj"],
            widths: vec![
                heads.query_width() as usize,
                heads.key_width() as usize,
                heads.value_width() as usize,
                heads.attended_width() as usize,
            ],
            head_width: heads.key_dimensions() as usize,
            suffixes,
        });
    }
    if let Some(vision) = &args.vision_config {
        let width = vision.hidden_size as usize;
        for layer in 0..vision.layer_count() {
            let prefix = format!("model.vision_tower.layers.{layer}.attn");
            projections.push(FusedProjection {
                source: format!("{prefix}.qkv_proj"),
                target_root: prefix,
                fields: &["q_proj", "k_proj", "v_proj"],
                widths: vec![width; 3],
                head_width: width / vision.num_heads as usize,
                suffixes: &["weight", "bias"],
            });
        }
    }
    Ok(projections)
}

pub(super) fn project_constraints(
    args: &DecoderConfig,
    common: &mut Vec<SafetensorsTensorConstraint>,
) -> Result<(), String> {
    let mut split = BTreeSet::new();
    let mut fused = Vec::new();
    let constraints = common
        .iter()
        .map(|tensor| (canonical_safetensors_target(&tensor.key), tensor))
        .collect::<BTreeMap<_, _>>();
    for projection in fused_projections(args)? {
        for suffix in projection.suffixes {
            let mut rows = 0;
            let mut input = None;
            for (field, width) in projection.fields.iter().zip(&projection.widths) {
                let key = format!("{}.{field}.{suffix}", projection.target_root);
                let tensor = constraints.get(&key).ok_or_else(|| {
                    format!("Muse Spark fused projection has no destination {key}")
                })?;
                let (leading, trailing) = tensor
                    .shape
                    .split_first()
                    .ok_or_else(|| format!("Muse Spark projection {key} is scalar"))?;
                if leading != width {
                    return Err(format!("Muse Spark projection {key} has incompatible rows"));
                }
                if let Some((shape, dtype)) = input {
                    if trailing != shape || &tensor.dtype != dtype {
                        return Err(format!(
                            "Muse Spark projection {key} has incompatible storage"
                        ));
                    }
                }
                input = Some((trailing, &tensor.dtype));
                rows += width;
                split.insert(tensor.key.clone());
            }
            let (shape, dtype) = input.expect("fused projection has destinations");
            let mut tensor = SafetensorsTensorConstraint::required(
                format!("{}.{suffix}", projection.source),
                std::iter::once(rows)
                    .chain(shape.iter().copied())
                    .collect::<Vec<_>>(),
                dtype.clone(),
            );
            tensor.role = TensorRole::RecipeInput;
            fused.push(tensor);
        }
    }
    common.retain(|tensor| !split.contains(&tensor.key));
    for tensor in common.iter_mut() {
        for (target, stored) in [
            ("post_attention_residual_gate", "add_attn"),
            ("post_feedforward_residual_gate", "add_ffn"),
        ] {
            for coefficient in ["alpha", "beta"] {
                if let Some(root) = tensor.key.strip_suffix(&format!("{target}.{coefficient}")) {
                    tensor.aliases = vec![format!("{root}{stored}_{coefficient}")];
                }
            }
        }
    }
    common.extend(fused);
    Ok(())
}

pub(super) fn project_recipes<C: RecipeCatalog + ?Sized>(
    args: &DecoderConfig,
    catalog: &C,
    recipes: &mut BTreeMap<String, DerivedWeightRecipe>,
) -> Result<(), String> {
    for projection in fused_projections(args)? {
        for suffix in projection.suffixes {
            let source = format!("{}.{suffix}", projection.source);
            if catalog.tensor_metadata(&source).is_err() {
                continue;
            }
            let mut start = 0;
            for (index, (field, &width)) in
                projection.fields.iter().zip(&projection.widths).enumerate()
            {
                let selection = if index < 2 {
                    let head = projection.head_width;
                    if head % 2 != 0 || width % head != 0 {
                        return Err(format!("invalid interleaved rows in {source}"));
                    }
                    // Restore rotate-half pairs from the adjacent pairs stored by the converter.
                    TensorSelection::Indices {
                        axis: 0,
                        indices: (0..width)
                            .map(|row| {
                                let local = row % head;
                                start
                                    + (row / head) * head
                                    + 2 * (local % (head / 2))
                                    + local / (head / 2)
                            })
                            .collect(),
                    }
                } else {
                    TensorSelection::Range {
                        axis: 0,
                        start,
                        end: start + width,
                    }
                };
                recipes.insert(
                    format!("{}.{field}.{suffix}", projection.target_root),
                    DerivedWeightRecipe::source(source.clone(), selection),
                );
                start += width;
            }
        }
    }
    for (name, recipe) in recipes {
        if name.starts_with("model.layers.")
            && [
                ".input_layernorm.weight",
                ".pre_feedforward_layernorm.weight",
                ".post_feedforward_layernorm.weight",
                ".mlp.pre_expert_norm.weight",
                ".mlp.experts.post_expert_norm.weight",
            ]
            .iter()
            .any(|suffix| name.ends_with(suffix))
        {
            *recipe = DerivedWeightRecipe::SubtractOne {
                input: Box::new(recipe.clone()),
            };
        }
    }
    Ok(())
}
