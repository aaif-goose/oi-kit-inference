//! Compressed-tensors layouts for fused MLA and independent expert sources.

use super::{DerivedWeightRecipe, TensorSelection};
use oi_kit_inference_checkpoint::{
    recipe::RecipeDtype,
    schema::{
        matrix_for_linear_format, MatrixScaleNames, SafetensorsTensorConstraint,
        StoredDtypeConstraint, TensorRole,
    },
    LinearFormat, StoredDtype,
};
use oi_kit_inference_nn::{DeclareLogicalParameters, LogicalParameterRole};
use std::collections::BTreeMap;

pub(crate) fn stem(name: &str) -> Result<&str, String> {
    name.strip_suffix(".weight")
        .ok_or_else(|| format!("invalid compressed MLA matrix name {name}"))
}

pub(crate) fn fp8_constraints(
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

pub(crate) fn projection_recipes(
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

pub(crate) fn nvfp4_constraints(
    module: &str,
    shape: &[usize],
) -> Result<Vec<SafetensorsTensorConstraint>, String> {
    let &[rows, columns] = shape else {
        return Err(format!(
            "compressed MLA projection {module} is not a matrix"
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

pub(crate) fn nvfp4_recipes(
    outputs: &mut BTreeMap<String, DerivedWeightRecipe>,
    name: &str,
    shape: &[usize],
) -> Result<(), String> {
    let module = stem(name)?;
    let &[rows, columns] = shape else {
        return Err(format!(
            "compressed MLA projection {module} is not a matrix"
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
