//! Published MLX affine sources project to the same portable target and prediction owners.
use super::{safetensors_target::HeaderCatalog, *};
use checkpoint::{
    experts::{self, SourceLayout},
    schema::{aliases, MlxAffinePolicy, VisionSafetensorsLayout},
};
use oi_kit_inference_checkpoint::{
    recipe::RecipeDtype,
    schema::{
        SafetensorsCheckpointPlan, SafetensorsTensorConstraint as Constraint, StoredDtypeConstraint,
    },
    store::TensorSelection,
    StoredDtype,
};

#[derive(Debug, Clone)]
pub(super) struct MlxSources {
    pub(super) recipes: BTreeMap<String, DerivedWeightRecipe>,
    pub(super) formats: ParameterFormats,
    pub(super) banks: BTreeMap<String, Arc<ParameterBankRecipes>>,
}

impl MlxSources {
    pub(super) fn admit<'a>(
        plan: SafetensorsCheckpointPlan,
        catalog: &HeaderCatalog,
        policy: &MlxAffinePolicy,
        experts: impl IntoIterator<Item = &'a oi_kit_inference_nn::GroupedGatedProductSpec>,
    ) -> Result<(SafetensorsCheckpointPlan, Self), PreparationError> {
        use oi_kit_inference_nn::DeclareLogicalParameters;
        let mut common = Vec::new();
        let mut recipes = BTreeMap::new();
        for tensor in plan.common_tensors {
            if VisionSafetensorsLayout::contains(&tensor.key)
                || tensor.key.contains(".ple.ple_embedding.")
            {
                common.push(tensor);
                continue;
            }
            let name = tensor.key.clone();
            let recipe = claim(catalog, policy, &mut common, tensor)?;
            recipes.insert(name, recipe);
        }
        let mut formats = recipes
            .keys()
            .cloned()
            .map(|name| (name, LinearFormat::Dense))
            .collect::<BTreeMap<_, _>>();
        let mut banks = BTreeMap::new();
        for spec in experts {
            let packed = spec.packed_parameters()?;
            let root = experts::source_root(&packed).map_err(PreparationError::Contract)?;
            let projections = experts::sources(spec, SourceLayout::SplitBanks)
                .map_err(PreparationError::Contract)?;
            let mut members = BTreeMap::new();
            for source in projections {
                let (layer, member) = source.name.rsplit_once(".experts.").ok_or_else(|| {
                    PreparationError::Contract(format!("invalid split bank key {}", source.name))
                })?;
                let key = format!("{layer}.switch_mlp.{member}.weight");
                let tensor =
                    Constraint::required(&key, source.shape, StoredDtypeConstraint::Floating)
                        .with_aliases(aliases(&key));
                members.insert(
                    member.to_owned(),
                    claim(catalog, policy, &mut common, tensor)?,
                );
            }
            let mut member = |name| {
                members.remove(name).ok_or_else(|| {
                    PreparationError::Contract(format!(
                        "missing MLX expert projection {root}.{name}"
                    ))
                })
            };
            let bank = BTreeMap::from([
                (
                    "gate_up_proj".into(),
                    DerivedWeightRecipe::Concatenate {
                        axis: 1,
                        inputs: vec![member("gate_proj")?, member("up_proj")?],
                    },
                ),
                ("down_proj".into(), member("down_proj")?),
            ]);
            for parameter in spec.logical_parameters()? {
                formats.insert(parameter.parameter.id.to_string(), LinearFormat::Dense);
            }
            banks.insert(
                root.to_owned(),
                Arc::new(ParameterBankRecipes::new(
                    catalog,
                    bank,
                    packed.group_count(),
                )?),
            );
        }
        let checkpoint =
            SafetensorsCheckpointPlan::new(plan.identity, common, Vec::new(), plan.catalog_policy)
                .map_err(|error| PreparationError::Contract(error.to_string()))?;
        Ok((
            checkpoint,
            Self {
                recipes,
                formats: ParameterFormats(formats, BTreeMap::new()),
                banks,
            },
        ))
    }

    pub(super) fn scope(
        &self,
        config: &Config,
        scope: ParameterScope,
    ) -> Result<BTreeMap<String, DerivedWeightRecipe>, PreparationError> {
        let names = recipes::parameter_recipes(self.recipes.keys().cloned(), config, scope)
            .map_err(PreparationError::Contract)?;
        Ok(names
            .into_keys()
            .map(|name| {
                let recipe = self.recipes[&name].clone();
                (name, recipe)
            })
            .collect())
    }
}

fn claim(
    catalog: &HeaderCatalog,
    policy: &MlxAffinePolicy,
    common: &mut Vec<Constraint>,
    tensor: Constraint,
) -> Result<DerivedWeightRecipe, PreparationError> {
    let invalid =
        |reason: &str| PreparationError::Contract(format!("MLX {}: {reason}", tensor.key));
    let mut keys = std::iter::once(&tensor.key)
        .chain(tensor.aliases.iter())
        .filter(|key| catalog.0.contains_key(*key));
    let key = keys.next().ok_or_else(|| invalid("missing source"))?;
    if keys.next().is_some() {
        return Err(invalid("ambiguous source namespace"));
    }
    let recipe = DerivedWeightRecipe::source(key, TensorSelection::Full);
    if catalog.0[key].stored_dtype != StoredDtype::U32 {
        let recipe = if catalog.0[key].shape != tensor.shape {
            DerivedWeightRecipe::Reshape {
                input: Box::new(recipe),
                shape: tensor.shape.clone(),
            }
        } else {
            recipe
        };
        common.push(tensor);
        return Ok(recipe);
    }

    let module = key
        .strip_suffix(".weight")
        .ok_or_else(|| invalid("unexpected packed tensor"))?;
    if tensor.shape.len() < 2 || !tensor.alternate_shapes.is_empty() {
        return Err(invalid("affine weights require a matrix or bank"));
    }
    let [scales, biases] = ["scales", "biases"].map(|slot| format!("{module}.{slot}"));
    let scale = catalog
        .0
        .get(&scales)
        .ok_or_else(|| invalid("missing scales"))?;
    let dtype = match scale.stored_dtype {
        StoredDtype::BF16 => RecipeDtype::BF16,
        StoredDtype::F16 => RecipeDtype::F16,
        StoredDtype::F32 => RecipeDtype::F32,
        _ => return Err(invalid("invalid scale type")),
    };
    let decoded = DerivedWeightRecipe::DecodeAffine {
        format: policy.format(module),
        operands: Box::new([
            recipe,
            DerivedWeightRecipe::source(&scales, TensorSelection::Full),
            DerivedWeightRecipe::source(&biases, TensorSelection::Full),
        ]),
    };
    let output = decoded
        .infer(catalog)
        .map_err(|error| invalid(&error.to_string()))?;
    if output.shape() != tensor.shape {
        return Err(invalid("affine source does not match the logical shape"));
    }
    for key in [key.clone(), scales, biases] {
        let meta = &catalog.0[&key];
        common.push(Constraint::required(
            key,
            meta.shape.clone(),
            StoredDtypeConstraint::Exact(meta.stored_dtype.clone()),
        ));
    }
    Ok(DerivedWeightRecipe::Cast {
        input: Box::new(decoded),
        dtype,
    })
}
