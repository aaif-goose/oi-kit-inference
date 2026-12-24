use oi_kit_inference_checkpoint::schema::{
    CatalogPolicy, SafetensorsCheckpointPlan, SafetensorsTensorConstraint, StoredDtypeConstraint,
};
use oi_kit_inference_checkpoint::StoredDtype;

use super::FamilyConfig;

// Publisher-native and Transformers spellings of the same logical parameters.
// The inverse map supplies exact aliases to the schema before reading tensors.
fn consolidated_name(key: &str, to_logical: bool) -> Option<String> {
    let roots = [
        ("tok_embeddings.", "model.embed_tokens."),
        ("norm.", "model.norm."),
        ("output.", "lm_head."),
        ("layers.", "model.layers."),
        ("vision_encoder.", "model.vision_tower."),
        (
            "vision_language_adapter.w_in.",
            "model.multi_modal_projector.linear_1.",
        ),
        (
            "vision_language_adapter.w_out.",
            "model.multi_modal_projector.linear_2.",
        ),
        (
            "pre_mm_projector_norm.",
            "model.multi_modal_projector.norm.",
        ),
        ("patch_merger.", "model.multi_modal_projector.patch_merger."),
    ];
    let (native, logical, suffix) = roots.iter().find_map(|&(native, logical)| {
        key.strip_prefix(if to_logical { native } else { logical })
            .map(|s| (native, logical, s))
    })?;
    let text = native == "layers.";
    let suffix = suffix
        .split('.')
        .map(|component| {
            let names = [
                ("wq", "q_proj"),
                ("wk", "k_proj"),
                ("wv", "v_proj"),
                ("wo", "o_proj"),
                ("w1", "gate_proj"),
                ("w2", "down_proj"),
                ("w3", "up_proj"),
                ("qscale_act", "activation_scale"),
                ("qscale_weight", "weight_scale_inv"),
                ("attention", if text { "self_attn" } else { "attention" }),
                ("feed_forward", if text { "mlp" } else { "feed_forward" }),
                (
                    "attention_norm",
                    if text {
                        "input_layernorm"
                    } else {
                        "attention_norm"
                    },
                ),
                (
                    "ffn_norm",
                    if text {
                        "post_attention_layernorm"
                    } else {
                        "ffn_norm"
                    },
                ),
            ];
            names
                .into_iter()
                .find_map(|(a, b)| {
                    if to_logical {
                        (component == a).then_some(b)
                    } else {
                        (component == b).then_some(a)
                    }
                })
                .unwrap_or(component)
        })
        .collect::<Vec<_>>()
        .join(".");
    Some(format!(
        "{}{suffix}",
        if to_logical { logical } else { native }
    ))
}

/// Normalizes only the family's exact published shared-backbone namespaces.
pub fn canonical_parameter_name(source: &str) -> String {
    if let Some(name) = consolidated_name(source, true) {
        return name;
    }
    if let Some(rest) = source.strip_prefix("nemotron.gguf.pixtral.layers.") {
        if let Some((index, field)) = rest.split_once('.') {
            if index.parse::<usize>().is_ok() && matches!(field, "q_proj.weight" | "k_proj.weight")
            {
                return format!("model.vision_tower.transformer.layers.{index}.attention.{field}");
            }
        }
    }
    if let Some(name) = source.strip_prefix("base_model.model.encoder.layers.") {
        if let Some((layer, suffix)) = name.split_once(".self_attn.o_proj.") {
            if layer.parse::<usize>().is_ok() && matches!(suffix, "lora_A.weight" | "lora_B.weight")
            {
                return format!("draft_adapter.layers.{layer}.o_proj.{suffix}");
            }
        }
    }
    if let Some(name) = source.strip_prefix("language_model.lm_head.") {
        return format!("lm_head.{name}");
    }
    if let Some(name) = source.strip_prefix("vision_tower.vision_model.") {
        return format!("model.vision_tower.{name}");
    }
    if source.starts_with("vision_tower.") || source.starts_with("multi_modal_projector.") {
        return format!("model.{source}");
    }
    if let Some(name) = source.strip_prefix("model.language_model.") {
        return format!("model.{name}");
    }
    if let Some(name) = source.strip_prefix("language_model.model.") {
        return format!("model.{name}");
    }
    if let Some(name) = source.strip_prefix("language_model.diffusion_head.") {
        return format!("lm_head.{name}");
    }
    if let Some(name) = source.strip_prefix("encoder.") {
        format!("model.{name}")
    } else if let Some(name) = source.strip_prefix("diffusion_head.") {
        format!("lm_head.{name}")
    } else {
        source.to_owned()
    }
}

/// Projects exact source conversions through the family-owned declarations.
/// Physical layouts and dtype constraints remain explicit format extensions.
pub fn source_recipes(
    config: &FamilyConfig,
    source: &(impl oi_kit_inference_checkpoint::recipe::ArtifactCatalog + ?Sized),
) -> Result<
    std::collections::BTreeMap<String, oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe>,
    String,
> {
    source_recipes_for(config, source, |_| true)
}

// Keep Q/K contractions in the same channel order across exports. In
// particular, permuting a dot product after rounding can change the next
// static FP8 code even when both sets of weights are identical.
fn split_rotary_pairs(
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

fn source_recipes_for(
    config: &FamilyConfig,
    source: &(impl oi_kit_inference_checkpoint::recipe::ArtifactCatalog + ?Sized),
    owns: impl Fn(&str) -> bool,
) -> Result<
    std::collections::BTreeMap<String, oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe>,
    String,
> {
    let mut recipes = std::collections::BTreeMap::new();
    let mut names = std::collections::BTreeSet::new();
    let keys = source
        .source_keys()
        .into_iter()
        .filter(|key| owns(&canonical_parameter_name(key)))
        .collect::<Vec<_>>();
    let scale_field = if config.consolidated {
        "qscale_weight"
    } else if config.is_causal() {
        "weight_scale_inv"
    } else {
        "weight_scale"
    };
    let mut conversion_inputs = std::collections::BTreeSet::new();
    for key in &keys {
        if source
            .source_metadata(key)
            .map_err(|e| e.to_string())?
            .stored_dtype
            == StoredDtype::F8E4M3
        {
            let prefix = key
                .strip_suffix(".weight")
                .ok_or_else(|| "FP8 source is not a projection weight".to_owned())?;
            conversion_inputs.insert(format!("{prefix}.{scale_field}"));
        }
    }
    for key in keys {
        // Weight-only recipes consume their own scales. Static projections
        // bind both scales and apply them to the complete dot product.
        if (!config.static_activations() && conversion_inputs.contains(&key))
            || (config.consolidated && key.ends_with("_fake_quantizer.qscale_act"))
        {
            continue;
        }
        let canonical = canonical_parameter_name(&key);
        if !names.insert(canonical.clone()) {
            return Err(format!("ambiguous shared-backbone parameter {canonical}"));
        }
        if let Some(format) = config.mlx_affine {
            use oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe as Recipe;
            use oi_kit_inference_checkpoint::store::TensorSelection;
            if canonical == "model.vision_tower.patch_conv.weight" {
                let recipe = Recipe::Transpose {
                    input: Box::new(Recipe::source(key, TensorSelection::Full)),
                    axes: vec![0, 3, 1, 2],
                };
                recipe.infer(source).map_err(|e| e.to_string())?;
                recipes.insert(canonical, recipe);
                continue;
            }
            if !config.dense_mlx_outputs
                && canonical.starts_with("model.multi_modal_projector.")
                && !canonical.ends_with(".norm.weight")
            {
                if let Some(prefix) = key.strip_suffix(".weight") {
                    let recipe = Recipe::DecodeAffine {
                        format,
                        operands: Box::new(["weight", "scales", "biases"].map(|field| {
                            Recipe::source(format!("{prefix}.{field}"), TensorSelection::Full)
                        })),
                    };
                    recipe.infer(source).map_err(|e| e.to_string())?;
                    recipes.insert(canonical, recipe);
                }
                continue;
            }
        }
        if config.is_causal()
            && (canonical.ends_with(".activation_scale")
                || canonical.ends_with(".weight_scale_inv"))
        {
            if !config.static_activations() {
                continue;
            }
            use oi_kit_inference_checkpoint::recipe::{DerivedWeightRecipe as Recipe, RecipeDtype};
            let recipe = Recipe::Reshape {
                input: Box::new(Recipe::Cast {
                    input: Box::new(Recipe::source(
                        &key,
                        oi_kit_inference_checkpoint::store::TensorSelection::Full,
                    )),
                    dtype: RecipeDtype::F32,
                }),
                shape: vec![1],
            };
            recipe.infer(source).map_err(|e| e.to_string())?;
            recipes.insert(canonical, recipe);
        } else if (key.starts_with("nemotron.gguf.pixtral.layers.") && canonical != key)
            || (config.consolidated && super::vision_gguf::vision_pair(&canonical).is_some())
        {
            use oi_kit_inference_checkpoint::recipe::{DerivedWeightRecipe as Recipe, RecipeDtype};
            use oi_kit_inference_nn::DeclareLogicalParameters;
            // Native sources carry their own validated Pixtral geometry.
            // External companions additionally require a pinned GGUF profile.
            let vision = if config.consolidated {
                config
                    .vision
                    .as_ref()
                    .ok_or("missing native Pixtral geometry")?
            } else {
                super::vision_gguf::companion_geometry(config).map_err(|error| error.to_string())?
            };
            let (index, field) = super::vision_gguf::vision_pair(&canonical)
                .ok_or("unresolved Pixtral projection reference")?;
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
            let metadata = source.source_metadata(&key).map_err(|e| e.to_string())?;
            if !matches!(
                metadata.stored_dtype,
                StoredDtype::F16 | StoredDtype::BF16 | StoredDtype::F32
            ) || metadata.logical_shape != parameter.shape
            {
                return Err(
                    "Pixtral Q/K differs from admitted half-head conversion geometry".into(),
                );
            }
            let recipe = split_rotary_pairs(
                Recipe::Cast {
                    input: Box::new(Recipe::source(
                        &key,
                        oi_kit_inference_checkpoint::store::TensorSelection::Full,
                    )),
                    dtype: RecipeDtype::F32,
                },
                layer.attention.geometry.key_dimensions() as usize,
                &parameter.shape,
            )?;
            recipe.infer(source).map_err(|e| e.to_string())?;
            recipes.insert(canonical, recipe);
        } else if source
            .source_metadata(&key)
            .map_err(|e| e.to_string())?
            .stored_dtype
            == StoredDtype::F8E4M3
        {
            use oi_kit_inference_checkpoint::recipe::{DerivedWeightRecipe as Recipe, RecipeDtype};
            use oi_kit_inference_checkpoint::store::TensorSelection;
            let weight = Box::new(Recipe::source(&key, TensorSelection::Full));
            let recipe = if config.static_activations() {
                // Keep the encoded rows through residency and rank selection.
                let metadata = source.source_metadata(&key).map_err(|e| e.to_string())?;
                let codes = Recipe::View {
                    input: weight,
                    dtype: RecipeDtype::U8,
                    shape: metadata.logical_shape.clone(),
                };
                if config.consolidated
                    && (canonical.ends_with(".self_attn.q_proj.weight")
                        || canonical.ends_with(".self_attn.k_proj.weight"))
                {
                    split_rotary_pairs(
                        codes,
                        crate::decoder::Config::head_dim(config) as usize,
                        &metadata.logical_shape,
                    )?
                } else {
                    codes
                }
            } else {
                let prefix = key
                    .strip_suffix(".weight")
                    .ok_or_else(|| "FP8 source is not a projection weight".to_owned())?;
                Recipe::DecodeTensorFp8 {
                    weight,
                    scale: Box::new(Recipe::Cast {
                        input: Box::new(Recipe::source(
                            format!("{prefix}.{scale_field}"),
                            TensorSelection::Full,
                        )),
                        dtype: RecipeDtype::F32,
                    }),
                }
            };
            recipe.infer(source).map_err(|e| e.to_string())?;
            recipes.insert(canonical, recipe);
        } else if config.is_causal()
            && ((config.tensor_fp8()
                && !matches!(
                    canonical.as_str(),
                    "model.embed_tokens.weight" | "lm_head.weight"
                ))
                || (canonical == "model.vision_tower.patch_conv.weight"
                    && source
                        .source_metadata(&key)
                        .map_err(|e| e.to_string())?
                        .stored_dtype
                        == StoredDtype::BF16))
        {
            // Match decoded projections in the residual stream. Vocabulary matrices
            // keep their source storage: lookup already promotes the selected rows
            // to FP32, and expanding a whole 14B vocabulary table takes 2.5 GiB.
            use oi_kit_inference_checkpoint::recipe::{DerivedWeightRecipe as Recipe, RecipeDtype};
            let recipe = Recipe::Cast {
                input: Box::new(Recipe::source(
                    &key,
                    oi_kit_inference_checkpoint::store::TensorSelection::Full,
                )),
                dtype: RecipeDtype::F32,
            };
            recipe.infer(source).map_err(|e| e.to_string())?;
            recipes.insert(canonical, recipe);
        } else if canonical != key {
            recipes.insert(
                canonical,
                oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe::Source {
                    key,
                    selection: oi_kit_inference_checkpoint::store::TensorSelection::Full,
                },
            );
        }
    }
    Ok(recipes)
}

pub(crate) fn module_source_recipes<T: 'static, M: oi_kit_inference_nn::Parameterized<T>>(
    config: &FamilyConfig,
    module: &M,
    source: &dyn oi_kit_inference_checkpoint::store::CheckpointSource,
) -> Result<
    std::collections::BTreeMap<String, oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe>,
    String,
> {
    struct Names(std::collections::BTreeSet<String>);
    impl<'a, T: 'a> oi_kit_inference_nn::ParameterVisitor<'a, T> for Names {
        fn visit(&mut self, metadata: oi_kit_inference_nn::ParameterMetadata, _: &'a T) {
            self.0.insert(metadata.id.to_string());
        }
    }
    let mut names = Names(std::collections::BTreeSet::new());
    module.visit_parameters(&mut names);
    source_recipes_for(config, source, |name| names.0.contains(name))
}

/// Complete text tensor geometry, including independently encoded affine companions.
pub fn safetensors_plan(config: &FamilyConfig) -> Result<SafetensorsCheckpointPlan, String> {
    let description = config
        .text_declaration()
        .parameter_description(config, crate::decoder::ParameterEncoding::Logical)
        .map_err(|error| error.to_string())?;
    let dense = crate::llama::checkpoint::safetensors_plan_from_parameters(
        description.groups().iter().flat_map(|g| g.members()),
    )
    .map_err(|error| error.to_string())?;
    let mut tensors = dense.common_tensors;
    if config.vision.is_some() {
        use oi_kit_inference_nn::DeclareLogicalParameters;
        let declaration =
            super::vision::specs::VisionSpec::new(config).map_err(|e| e.to_string())?;
        for parameter in declaration
            .logical_parameters()
            .map_err(|e| e.to_string())?
        {
            let name = parameter.parameter.id.as_str();
            let mut shape = parameter.shape;
            if let Some(format) = config.mlx_affine {
                if !config.dense_mlx_outputs
                    && name.starts_with("model.multi_modal_projector.")
                    && shape.len() == 2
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
                    tensors.extend(inputs);
                    continue;
                }
                if name == "model.vision_tower.patch_conv.weight" {
                    shape[1..].rotate_left(1);
                }
            }
            tensors.push(SafetensorsTensorConstraint::required(
                name,
                shape,
                StoredDtypeConstraint::OneOf(vec![
                    StoredDtype::F32,
                    StoredDtype::F16,
                    StoredDtype::BF16,
                ]),
            ));
        }
    }
    if config.tensor_fp8() {
        let mut scales = Vec::new();
        for tensor in &mut tensors {
            if tensor.key.starts_with("model.layers.") && tensor.key.ends_with("_proj.weight") {
                tensor.dtype = StoredDtypeConstraint::Exact(StoredDtype::F8E4M3);
                let prefix = tensor
                    .key
                    .strip_suffix(".weight")
                    .expect("projection weight");
                if config.is_causal() {
                    for field in ["activation_scale", "weight_scale_inv"] {
                        let mut scale = SafetensorsTensorConstraint::required(
                            format!("{prefix}.{field}"),
                            vec![],
                            StoredDtypeConstraint::OneOf(vec![StoredDtype::F32, StoredDtype::BF16]),
                        );
                        use oi_kit_inference_checkpoint::schema::TensorRole;
                        scale.role = if field == "activation_scale" && !config.static_activations()
                        {
                            TensorRole::ArtifactMetadata
                        } else {
                            TensorRole::RecipeInput
                        };
                        scales.push(scale);
                    }
                    continue;
                }
                let mut scale = SafetensorsTensorConstraint::required(
                    format!("{prefix}.weight_scale"),
                    vec![],
                    StoredDtypeConstraint::Exact(StoredDtype::F32),
                );
                // The bounded decode recipe consumes this admitted source
                // companion. It is not a separately bound model parameter.
                scale.role = oi_kit_inference_checkpoint::schema::TensorRole::RecipeInput;
                scales.push(scale);
            }
        }
        tensors.extend(scales);
    }
    for tensor in &mut tensors {
        if config.consolidated {
            tensor.aliases.push(
                consolidated_name(&tensor.key, false)
                    .ok_or_else(|| format!("no native equivalent for {}", tensor.key))?,
            );
            continue;
        }
        if config.is_causal() {
            if let Some(name) = tensor.key.strip_prefix("model.").filter(|n| {
                n.starts_with("vision_tower.") || n.starts_with("multi_modal_projector.")
            }) {
                if config.mlx_affine.is_some() && name.starts_with("vision_tower.") {
                    tensor.aliases.push(name.replacen(
                        "vision_tower.",
                        "vision_tower.vision_model.",
                        1,
                    ));
                } else {
                    tensor.aliases.push(name.to_owned());
                }
            } else {
                tensor
                    .aliases
                    .push(format!("language_model.{}", tensor.key));
                if let Some(name) = tensor.key.strip_prefix("model.") {
                    tensor.aliases.push(format!("model.language_model.{name}"));
                }
            }
            continue;
        }
        let source = if let Some(name) = tensor.key.strip_prefix("model.") {
            Some(format!("encoder.{name}"))
        } else {
            tensor
                .key
                .strip_prefix("lm_head.")
                .map(|name| format!("diffusion_head.{name}"))
        };
        if let Some(source) = source {
            tensor.aliases.push(source);
        }
        if let Some(name) = tensor.key.strip_prefix("model.") {
            tensor.aliases.push(format!("language_model.model.{name}"));
        } else if let Some(name) = tensor.key.strip_prefix("lm_head.") {
            tensor
                .aliases
                .push(format!("language_model.diffusion_head.{name}"));
        }
    }
    let mut policy = CatalogPolicy::strict();
    if config.consolidated && config.tensor_fp8() {
        // Auxiliary calibration values absent from the publisher's converted model.
        use crate::decoder::Config;
        for i in 0..config.num_hidden_layers() {
            for field in ["q", "k", "v"] {
                policy.explicitly_allowed_keys.insert(format!(
                    "layers.{i}.attention.{field}_fake_quantizer.qscale_act"
                ));
            }
        }
    }
    policy.allowed_suffixes.push(".rotary_emb.inv_freq".into());
    SafetensorsCheckpointPlan::new(
        if config.is_causal() {
            "Mistral 3 SafeTensors"
        } else {
            "Nemotron-Labs-Diffusion shared text SafeTensors"
        },
        tensors,
        Vec::new(),
        policy,
    )
    .map_err(|error| error.to_string())
}
