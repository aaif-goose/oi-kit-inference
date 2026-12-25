//! Layout conversions for interleaved Pixtral rotary pairs.
use oi_kit_inference_checkpoint::{
    recipe::{ArtifactCatalog, DerivedWeightRecipe as Recipe, RecipeDtype},
    StoredDtype,
};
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
) -> Result<std::collections::BTreeMap<String, Recipe>, String> {
    use oi_kit_inference_checkpoint::store::TensorSelection;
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
        } else if image.vision.tower.arithmetic.is_some()
            || name == "model.vision_tower.patch_conv.weight"
        {
            let recipe = Recipe::Cast {
                input: Box::new(Recipe::source(key, TensorSelection::Full)),
                dtype: RecipeDtype::F32,
            };
            recipe.infer(source).map_err(|e| e.to_string())?;
            recipes.insert(name.to_owned(), recipe);
        }
    }
    Ok(recipes)
}
