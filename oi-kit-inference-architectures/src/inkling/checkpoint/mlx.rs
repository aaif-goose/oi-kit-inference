//! MLX MXFP4 target with split expert banks and channel-major short convolutions.
use super::*;
use oi_kit_inference_checkpoint::{
    expert::{
        gated_product_materialization_recipes, GatedProductExpertRecipes,
        GatedProductExpertStorageLayout,
    },
    schema::{matrix_for_linear_format, MatrixScaleNames},
    store::{CheckpointSource, EncodedTensorLease, ReadPolicy, TensorReadRequest},
};
use oi_kit_inference_nn::{DeclareLogicalParameters, LogicalParameterDeclaration};

const TEXT_ROOT: &str = "language_model.model";
pub(crate) const EMBEDDING_NORM: &str = "language_model.model.embed_norm.weight";

struct Layout {
    weights: Vec<SafetensorsTensorConstraint>,
    recipes: BTreeMap<String, DerivedWeightRecipe>,
    banks: Vec<GatedProductExpertRecipes>,
}

impl Layout {
    fn slot(
        &mut self,
        source: &str,
        parameter: &LogicalParameterDeclaration<'_>,
    ) -> Result<(), String> {
        let target = parameter.parameter.id.as_str();
        if let Some(format) = parameter
            .linear_format
            .filter(|f| f.encoding() == LinearFormat::MxFp4)
        {
            let prefix = source
                .strip_suffix(".weight")
                .ok_or("missing MLX matrix suffix")?;
            let scale = format.scale().ok_or("MXFP4 slot lacks an exponent scale")?;
            let mut constraints = matrix_for_linear_format(
                source,
                [target],
                parameter.shape.clone(),
                format.encoding(),
                Some(MatrixScaleNames {
                    key: format!("{prefix}.scales"),
                    aliases: vec![scale.id.to_string()],
                }),
            )
            .map_err(|error| error.to_string())?;
            constraints[1].dtype = StoredDtypeConstraint::Exact(StoredDtype::U8);
            self.weights.extend(constraints);
        } else {
            self.weights
                .push(safe_alias(source, target, parameter.shape.clone()));
        }
        Ok(())
    }

    fn bank(
        &mut self,
        prefix: &str,
        spec: &oi_kit_inference_nn::GroupedGatedProductSpec,
    ) -> Result<(), String> {
        let bank = spec
            .packed_parameters()
            .map_err(|error| error.to_string())?;
        let source = |slot: &str| format!("{prefix}.{slot}.weight");
        let gate = source("gate_proj");
        let up = source("up_proj");
        let down = source("down_proj");
        for (name, shape) in [
            (&gate, bank.unfused_shape()),
            (&up, bank.unfused_shape()),
            (&down, bank.down().shape.clone()),
        ] {
            let mut slots = matrix_for_linear_format(
                name,
                std::iter::empty::<String>(),
                shape,
                LinearFormat::MxFp4,
                None,
            )
            .map_err(|error| error.to_string())?;
            slots[1].dtype = StoredDtypeConstraint::Exact(StoredDtype::U8);
            for slot in &mut slots {
                slot.role = TensorRole::RecipeInput;
                slot.linear_format = None;
                slot.linear_companion = None;
            }
            self.weights.extend(slots);
        }
        self.banks.push(GatedProductExpertRecipes {
            target_gate_up: bank.gate_up().parameter.id.to_string(),
            target_down: bank.down().parameter.id.to_string(),
            layout: GatedProductExpertStorageLayout::SeparatePacked,
            gate_up: DerivedWeightRecipe::Concatenate {
                axis: 1,
                inputs: vec![tensor_source(gate), tensor_source(up)],
            },
            down: tensor_source(down),
        });
        Ok(())
    }
}

fn tensor_source(key: String) -> DerivedWeightRecipe {
    DerivedWeightRecipe::source(key, TensorSelection::Full)
}

fn block_slot(source: &str) -> Result<&'static str, String> {
    Ok(match source {
        "attn_norm.weight" => "input_layernorm.weight",
        "mlp_norm.weight" => "post_attention_layernorm.weight",
        "attn.wq_du.weight" => "self_attn.q_proj.weight",
        "attn.wk_dv.weight" => "self_attn.k_proj.weight",
        "attn.wv_dv.weight" => "self_attn.v_proj.weight",
        "attn.wr_du.weight" => "self_attn.r_proj.weight",
        "attn.wo_ud.weight" => "self_attn.o_proj.weight",
        "attn.q_norm.weight" => "self_attn.q_norm.weight",
        "attn.k_norm.weight" => "self_attn.k_norm.weight",
        "attn.rel_logits_proj.proj" => "self_attn.rel_proj",
        "attn.k_sconv.weight" => "self_attn.k_sconv.conv.weight",
        "attn.v_sconv.weight" => "self_attn.v_sconv.conv.weight",
        "attn_sconv.weight" => "attn_sconv.conv.weight",
        "mlp_sconv.weight" => "mlp_sconv.conv.weight",
        _ => return Err(format!("missing MLX checkpoint name for {source}")),
    })
}

fn layout(args: &ModelArgs) -> Result<Layout, String> {
    let mut layout = Layout {
        weights: Vec::new(),
        recipes: BTreeMap::new(),
        banks: Vec::new(),
    };
    visit_text_pinned_parameters(args, |source, _, parameter, _| {
        let physical = match source {
            "model.llm.embed.weight" => "language_model.model.embed_tokens.weight",
            "model.llm.embed_norm.weight" => EMBEDDING_NORM,
            "model.llm.norm.weight" => "language_model.model.norm.weight",
            "model.llm.unembed.weight" => "language_model.lm_head.weight",
            _ => return Err(format!("missing MLX checkpoint name for {source}")),
        };
        layout.slot(physical, parameter)
    })?;
    for (layer, parameters) in args.common_layers().iter().enumerate() {
        let prefix = format!("{TEXT_ROOT}.layers.{layer}");
        visit_block_parameters(parameters, |source, _, parameter, kind| {
            let physical = format!("{prefix}.{}", block_slot(source)?);
            if matches!(kind, BlockTensorLayout::Convolution) {
                let [channels, 1, kernel] = parameter.shape.as_slice() else {
                    return Err(format!("invalid MLX short convolution at {physical}"));
                };
                let mut slot = safe(&physical, vec![*channels, *kernel, 1]);
                slot.role = TensorRole::RecipeInput;
                layout.weights.push(slot);
                layout.recipes.insert(
                    parameter.parameter.id.to_string(),
                    DerivedWeightRecipe::Transpose {
                        input: Box::new(tensor_source(physical)),
                        axes: vec![0, 2, 1],
                    },
                );
                return Ok(());
            }
            layout.slot(&physical, parameter)
        })?;
        match args
            .feed_forward(layer)
            .map_err(|error| error.to_string())?
        {
            super::super::text::FeedForwardParameters::Dense(dense) => {
                for (name, projection) in [
                    ("gate_proj", &dense.product.gate),
                    ("up_proj", &dense.product.up),
                    ("down_proj", &dense.product.down),
                ] {
                    layout.slot(
                        &format!("{prefix}.mlp.{name}.weight"),
                        &declared_parameter(projection)?,
                    )?;
                }
                layout.slot(
                    &format!("{prefix}.mlp.global_scale"),
                    &dense
                        .scale_declaration()
                        .map_err(|error| error.to_string())?,
                )?;
            }
            super::super::text::FeedForwardParameters::Sparse(sparse) => {
                let params = sparse
                    .router
                    .logical_parameters()
                    .map_err(|error| error.to_string())?;
                for (name, id) in [
                    ("gate_weight", &sparse.router.weight().id),
                    (
                        "e_score_correction_bias",
                        &sparse.router.correction_bias().id,
                    ),
                    ("global_scale", &sparse.router.coefficient_scale().id),
                ] {
                    let parameter = params
                        .iter()
                        .find(|p| &p.parameter.id == id)
                        .ok_or("missing Inkling router parameter")?;
                    layout.slot(&format!("{prefix}.mlp.{name}"), parameter)?;
                }
                layout.bank(&format!("{prefix}.mlp.switch_mlp"), &sparse.routed)?;
                layout.bank(&format!("{prefix}.mlp.shared_experts"), &sparse.shared)?;
                for name in expert_scales(layer) {
                    let mut slot = SafetensorsTensorConstraint::required(
                        name,
                        vec![sparse.routed.group_count() as usize],
                        StoredDtypeConstraint::Exact(StoredDtype::F32),
                    );
                    slot.role = TensorRole::RecipeInput;
                    layout.weights.push(slot);
                }
            }
        }
    }
    visit_media_parameters(args, |source, _, parameter, _| {
        let physical = match source {
            "model.audio.encoder.weight" => "audio_tower.embed_audio_tokens.weight".to_owned(),
            "model.audio.final_norm.weight" => "audio_tower.norm.weight".to_owned(),
            "model.visual.final_norm.weight" => "vision_tower.final_norm.weight".to_owned(),
            _ => {
                let member = source
                    .strip_prefix("model.visual.layers.")
                    .and_then(|member| member.strip_suffix(".weight"))
                    .and_then(|member| member.split_once('_'))
                    .ok_or_else(|| format!("missing MLX media checkpoint name for {source}"))?;
                let kind = match member.0 {
                    "linear" => "projection",
                    "norm" => "layer_norm",
                    _ => return Err(format!("missing MLX media checkpoint name for {source}")),
                };
                format!("vision_tower.encoder_layers.{}.{kind}.weight", member.1)
            }
        };
        layout.slot(&physical, parameter)
    })?;
    Ok(layout)
}

pub(super) fn plan(args: &ModelArgs) -> Result<SafetensorsCheckpointPlan, String> {
    SafetensorsCheckpointPlan::new(
        "Inkling MLX MXFP4",
        layout(args)?.weights,
        Vec::new(),
        CatalogPolicy::strict(),
    )
    .map_err(|error| error.to_string())
}

pub(super) fn recipes<C: RecipeCatalog + ?Sized>(
    args: &ModelArgs,
    catalog: &C,
) -> Result<BTreeMap<String, DerivedWeightRecipe>, String> {
    let Layout {
        mut recipes, banks, ..
    } = layout(args)?;
    for bank in banks {
        recipes.extend(gated_product_materialization_recipes(catalog, &bank)?);
    }
    Ok(recipes)
}

fn expert_scales(layer: usize) -> [String; 2] {
    ["gate_scale", "out_scale"]
        .map(|slot| format!("{TEXT_ROOT}.layers.{layer}.mlp.switch_mlp.{slot}"))
}

pub(crate) fn validate_expert_scales(
    args: &ModelArgs,
    source: &dyn CheckpointSource,
) -> Result<(), String> {
    for (layer, _) in args.sparse_layers() {
        for key in expert_scales(layer) {
            let lease = source
                .acquire_lease(TensorReadRequest {
                    key: key.clone(),
                    selection: TensorSelection::Full,
                    policy: ReadPolicy::RequireBounded,
                })
                .map_err(|e| e.to_string())?;
            let valid = lease.encoded_bytes().is_some_and(|bytes| {
                let (scales, remainder) = bytes.as_chunks::<4>();
                remainder.is_empty() && scales.iter().all(|&word| f32::from_le_bytes(word) == 1.)
            });
            if !lease.bounded_read_proof().physically_bounded || !valid {
                return Err(format!(
                    "Inkling MLX MXFP4 requires identity correction in {key}"
                ));
            }
        }
    }
    Ok(())
}
