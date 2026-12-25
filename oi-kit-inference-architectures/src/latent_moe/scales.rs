//! Static E4M3 preserves the byte rows and declares the two scalar inputs separately.
use super::MlaMoeArgs;
use oi_kit_inference_checkpoint::{
    recipe::{DerivedWeightRecipe as Recipe, RecipeCatalog, RecipeDtype},
    store::TensorSelection,
};
use std::collections::BTreeMap;

pub(super) fn names(layer: usize) -> [[String; 2]; 8] {
    [
        "self_attn.q_a_proj",
        "self_attn.q_b_proj",
        "self_attn.kv_a_proj_with_mqa",
        "self_attn.kv_b_proj",
        "self_attn.o_proj",
        "mlp.shared_experts.gate_proj",
        "mlp.shared_experts.up_proj",
        "mlp.shared_experts.down_proj",
    ]
    .map(|field| {
        ["activation_scale", "weight_scale_inv"]
            .map(|scale| format!("model.layers.{layer}.{field}.{scale}"))
    })
}

pub(super) fn projections<C: RecipeCatalog + ?Sized>(
    outputs: &mut BTreeMap<String, Recipe>,
    args: &MlaMoeArgs,
    catalog: &C,
    layer: usize,
) -> Result<(), String> {
    let source = args.source_name.ok_or("missing static E4M3 namespace")?;
    for pair in names(layer) {
        let key = format!(
            "{}.weight",
            pair[0].strip_suffix(".activation_scale").unwrap()
        );
        let physical = source(&key)?;
        let shape = catalog
            .tensor_metadata(&physical)
            .map_err(|e| e.to_string())?
            .logical_shape;
        outputs.insert(
            key,
            Recipe::View {
                input: Box::new(Recipe::source(physical, TensorSelection::Full)),
                dtype: RecipeDtype::U8,
                shape,
            },
        );
        for key in pair {
            let input = Recipe::source(source(&key)?, TensorSelection::Full);
            outputs.insert(
                key,
                Recipe::Reshape {
                    input: Box::new(Recipe::Cast {
                        input: Box::new(input),
                        dtype: RecipeDtype::F32,
                    }),
                    shape: vec![1],
                },
            );
        }
    }
    Ok(())
}

pub(super) fn expert_recipes<C: RecipeCatalog + ?Sized>(
    args: &MlaMoeArgs,
    layer: usize,
    catalog: &C,
    bank: &oi_kit_inference_checkpoint::expert::GatedProductExpertRecipes,
) -> Result<BTreeMap<String, Recipe>, String> {
    if !args.static_fp8 {
        return oi_kit_inference_checkpoint::expert::gated_product_materialization_recipes(
            catalog, bank,
        );
    }
    let source = args.source_name.ok_or("missing static expert namespace")?;
    let count = args.n_routed_experts as usize;
    let root = format!("model.layers.{layer}.mlp.experts");
    let mut recipes = BTreeMap::new();
    for (key, weight, parts) in [
        (&bank.target_gate_up, &bank.gate_up, 2),
        (&bank.target_down, &bank.down, 1),
    ] {
        let scale = |activation: String, weight: String, n: usize| -> Result<Recipe, String> {
            let inputs = [activation, weight]
                .into_iter()
                .map(|name| {
                    let key = source(&name)?;
                    let tensor = catalog.tensor_metadata(&key).map_err(|e| e.to_string())?;
                    if tensor.stored_dtype != oi_kit_inference_checkpoint::StoredDtype::BF16 {
                        return Err(format!("expected BF16 scalar inputs for {key}"));
                    }
                    Ok(Recipe::Reshape {
                        input: Box::new(Recipe::source(key, TensorSelection::Full)),
                        shape: vec![n],
                    })
                })
                .collect::<Result<Vec<_>, String>>()?;
            Ok(Recipe::View {
                input: Box::new(Recipe::Stack { axis: 1, inputs }),
                dtype: RecipeDtype::U32,
                shape: vec![n, 1],
            })
        };
        let scales = if args.independent_experts {
            let fields = if parts == 2 {
                &["gate_proj", "up_proj"][..]
            } else {
                &["down_proj"][..]
            };
            let mut rows = Vec::with_capacity(count);
            for expert in 0..count {
                let mut inputs = Vec::new();
                for field in fields {
                    let stem = format!("{root}.{expert}.{field}");
                    inputs.push(scale(
                        format!("{stem}.activation_scale"),
                        format!("{stem}.weight_scale_inv"),
                        1,
                    )?);
                }
                rows.push(Recipe::Concatenate { axis: 0, inputs });
            }
            Recipe::Stack {
                axis: 0,
                inputs: rows,
            }
        } else {
            let pair = scale(
                format!("{key}_activation_scale"),
                format!("{key}_scale_inv"),
                count,
            )?;
            Recipe::Stack {
                axis: 1,
                inputs: vec![pair; parts],
            }
        };
        recipes.insert(key.clone(), weight.clone());
        recipes.insert(format!("{key}_scales"), scales);
    }
    Ok(recipes)
}
