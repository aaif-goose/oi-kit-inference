//! Pixtral tensor geometry, MLX image storage and interleaved rotary pairs.
use oi_kit_inference_checkpoint::{
    recipe::{ArtifactCatalog, DerivedWeightRecipe as Recipe, RecipeDtype},
    schema::{SafetensorsTensorConstraint, StoredDtypeConstraint},
    store::TensorSelection,
    AffineQuantization, StoredDtype,
};

pub(crate) fn image_constraints(
    name: &str,
    mut shape: Vec<usize>,
    affine: Option<AffineQuantization>,
    dense_projector: bool,
) -> Result<Vec<SafetensorsTensorConstraint>, String> {
    if let Some(format) = affine {
        if !dense_projector && name.starts_with("model.multi_modal_projector.") && shape.len() == 2
        {
            let mut inputs = oi_kit_inference_checkpoint::schema::matrix_for_packed_words(
                name,
                std::iter::empty::<String>(),
                shape,
                oi_kit_inference_checkpoint::WeightQuantization::Affine(format),
                None,
            )
            .map_err(|e| e.to_string())?;
            for tensor in &mut inputs {
                // Only the decoded matrix is a bound projector parameter.
                tensor.role = oi_kit_inference_checkpoint::schema::TensorRole::RecipeInput;
                tensor.linear_companion = None;
                tensor.linear_format = None;
            }
            return Ok(inputs);
        }
        if name == "model.vision_tower.patch_conv.weight" {
            shape[1..].rotate_left(1);
        }
    }
    Ok(vec![SafetensorsTensorConstraint::required(
        name,
        shape,
        StoredDtypeConstraint::OneOf(vec![StoredDtype::F32, StoredDtype::F16, StoredDtype::BF16]),
    )])
}

/// MLX stores the patch kernel in OHWI order and can encode the projector
/// as packed affine rows. The tower itself uses ordinary floating tensors.
pub(crate) fn mlx_image_recipe(
    canonical: &str,
    key: &str,
    format: AffineQuantization,
    dense_projector: bool,
) -> Option<Recipe> {
    if canonical == "model.vision_tower.patch_conv.weight" {
        return Some(Recipe::Transpose {
            input: Box::new(Recipe::source(key, TensorSelection::Full)),
            axes: vec![0, 3, 1, 2],
        });
    }
    if !dense_projector
        && canonical.starts_with("model.multi_modal_projector.")
        && !canonical.ends_with(".norm.weight")
    {
        let prefix = key.strip_suffix(".weight")?;
        return Some(Recipe::DecodeAffine {
            format,
            operands: Box::new(
                ["weight", "scales", "biases"].map(|field| {
                    Recipe::source(format!("{prefix}.{field}"), TensorSelection::Full)
                }),
            ),
        });
    }
    None
}

pub(crate) fn split_rotary_pairs(
    input: oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
    head_dim: usize,
    shape: &[usize],
) -> Result<oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe, String> {
    use oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe as Recipe;
    let &[rows, columns] = shape else {
        return Err("rotary projection must be a matrix".into());
    };
    if head_dim == 0 || !head_dim.is_multiple_of(2) || !rows.is_multiple_of(head_dim) {
        return Err("rotary projection must contain complete paired heads".into());
    }
    Ok(Recipe::Reshape {
        input: Box::new(Recipe::Transpose {
            input: Box::new(Recipe::Reshape {
                input: Box::new(input),
                shape: vec![rows / head_dim, head_dim / 2, 2, columns],
            }),
            axes: vec![0, 2, 1, 3],
        }),
        shape: shape.to_vec(),
    })
}

pub(crate) fn rotary_recipe(
    vision: &super::PixtralConfig,
    canonical: &str,
    key: &str,
    source: &(impl ArtifactCatalog + ?Sized),
) -> Result<Recipe, String> {
    use oi_kit_inference_nn::DeclareLogicalParameters;
    let (index, field) =
        super::gguf::vision_pair(canonical).ok_or("unresolved Pixtral projection reference")?;
    let index = index.parse::<usize>().map_err(|error| error.to_string())?;
    if index >= vision.num_hidden_layers as usize {
        return Err(format!(
            "Pixtral projection {canonical} is outside the declared tower"
        ));
    }
    let layer = vision
        .tower()
        .layer(index)
        .map_err(|error| error.to_string())?;
    let projection = match field {
        "q_proj" => &layer.attention.query,
        "k_proj" => &layer.attention.key,
        _ => return Err("unresolved Pixtral projection".into()),
    };
    let parameter = projection
        .logical_parameters()
        .map_err(|error| error.to_string())?
        .into_iter()
        .find(|p| p.parameter.id.as_str() == canonical)
        .ok_or("Pixtral source does not reference a declared projection")?;
    let metadata = source.source_metadata(key).map_err(|e| e.to_string())?;
    if !matches!(
        metadata.stored_dtype,
        StoredDtype::F16 | StoredDtype::BF16 | StoredDtype::F32
    ) || metadata.logical_shape != parameter.shape
    {
        return Err("Pixtral Q/K differs from admitted half-head conversion geometry".into());
    }
    let recipe = split_rotary_pairs(
        Recipe::Cast {
            input: Box::new(Recipe::source(
                key,
                oi_kit_inference_checkpoint::store::TensorSelection::Full,
            )),
            dtype: RecipeDtype::F32,
        },
        layer.attention.geometry.key_dimensions() as usize,
        &parameter.shape,
    )?;
    recipe.infer(source).map_err(|e| e.to_string())?;
    Ok(recipe)
}

pub(crate) fn image_recipes(
    image: &super::ImageConfig,
    source: &(impl ArtifactCatalog + ?Sized),
    physical: Option<fn(&str) -> Result<String, String>>,
    native: bool,
    affine: Option<AffineQuantization>,
) -> Result<std::collections::BTreeMap<String, Recipe>, String> {
    use oi_kit_inference_nn::DeclareLogicalParameters;
    let mut recipes = std::collections::BTreeMap::new();
    let spec = super::vision::specs::VisionSpec::new(image).map_err(|e| e.to_string())?;
    for parameter in spec.logical_parameters().map_err(|e| e.to_string())? {
        let name = parameter.parameter.id.as_str();
        let pair = super::gguf::vision_pair(name);
        let key = match (physical, pair) {
            (Some(map), _) => map(name)?,
            (None, Some((index, field))) => {
                format!("nemotron.gguf.pixtral.layers.{index}.{field}.weight")
            }
            (None, None) => name.to_string(),
        };
        if pair.is_some() && (native || physical.is_none()) {
            recipes.insert(
                name.to_owned(),
                rotary_recipe(&image.vision, name, &key, source)?,
            );
            continue;
        }
        let converted = affine.and_then(|format| mlx_image_recipe(name, &key, format, false));
        let recipe = if image.vision.tower.arithmetic.is_some()
            || name == "model.vision_tower.patch_conv.weight"
        {
            Recipe::Cast {
                input: Box::new(
                    converted.unwrap_or_else(|| Recipe::source(key, TensorSelection::Full)),
                ),
                dtype: RecipeDtype::F32,
            }
        } else if let Some(recipe) = converted {
            recipe
        } else {
            continue;
        };
        recipe.infer(source).map_err(|e| e.to_string())?;
        recipes.insert(name.to_owned(), recipe);
    }
    Ok(recipes)
}
