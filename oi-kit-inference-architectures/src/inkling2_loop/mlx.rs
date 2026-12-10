//! MLX checkpoint layout projection into the looped decoder's canonical slots.

use super::{declare_text, declare_vision, layout, CheckpointError, Config, Text};
use oi_kit_inference_checkpoint::{
    expert::{ExpertProjection, ExpertProjectionEncoding},
    recipe::{DerivedWeightRecipe as Recipe, RecipeCatalog, RecipeDtype},
    schema::{
        CatalogPolicy, SafetensorsCheckpointPlan, SafetensorsTensorConstraint,
        StoredDtypeConstraint,
    },
    store::{StoreError, TensorMetadata, TensorSelection},
    validation::SafetensorsCatalog,
    AffineQuantization,
};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MlxLayout {
    Fused,
    Split,
}

impl MlxLayout {
    fn root(self) -> &'static str {
        match self {
            Self::Fused => "model.",
            Self::Split => "model.language_model.",
        }
    }

    fn embed_norm(self) -> &'static str {
        match self {
            Self::Fused => "model.embed_norm.weight",
            Self::Split => "model.language_model.embed_norm.weight",
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct MlxPlan {
    pub(super) embed_norm: &'static str,
    pub(super) parameters: BTreeMap<String, (Vec<usize>, Recipe)>,
    pub(super) experts: BTreeMap<(usize, String), (String, ExpertProjectionEncoding)>,
}

struct Headers<'a, C>(&'a C);

impl<C: SafetensorsCatalog> RecipeCatalog for Headers<'_, C> {
    fn tensor_metadata(&self, key: &str) -> Result<TensorMetadata, StoreError> {
        let header = self
            .0
            .metadata(key)
            .map_err(StoreError::InvalidPreparation)?;
        let bits = RecipeDtype::from(header.stored_dtype.clone())
            .bit_width()
            .map_err(|error| StoreError::InvalidPreparation(error.to_string()))?;
        let encoded_byte_len = header
            .shape
            .iter()
            .try_fold(bits, |size, &axis| size.checked_mul(axis as u64))
            .and_then(|bits| bits.checked_add(7))
            .map(|bits| bits / 8)
            .ok_or_else(|| StoreError::Overflow {
                context: key.to_owned(),
            })?;
        Ok(TensorMetadata {
            name: key.to_owned(),
            logical_shape: header.shape.clone(),
            physical_shape: header.shape,
            stored_dtype: header.stored_dtype,
            encoded_byte_len,
            backing_shard: None,
        })
    }
}

impl Config {
    pub(crate) fn resolve_mlx(
        &mut self,
        catalog: &impl SafetensorsCatalog,
    ) -> Result<Option<SafetensorsCheckpointPlan>, CheckpointError> {
        let source_layout = if catalog.metadata("model.layers.0.mlp.router_weight").is_ok() {
            MlxLayout::Fused
        } else if catalog
            .metadata("model.language_model.layers.0.mlp.gate.weight")
            .is_ok()
        {
            MlxLayout::Split
        } else {
            return Ok(None);
        };
        let quantization = self
            .quantization
            .as_ref()
            .ok_or_else(|| layout("missing Inkling 2 MLX quantization"))?;
        let headers = Headers(catalog);
        let text = &self.text_config;
        let mut canonical = Vec::new();
        declare_text(text, None, &mut canonical, &mut Vec::new())?;
        declare_vision(&self.vision_config, text.hidden_size, &mut canonical)?;
        let mut parameters = BTreeMap::new();
        let mut consumed = BTreeSet::new();
        for tensor in canonical
            .iter()
            .filter(|tensor| !tensor.key.contains(".mlp.experts."))
        {
            let recipe = text.packed_vocabulary_recipe(&tensor.key).map_or_else(
                || {
                    parameter_recipe(
                        text,
                        source_layout,
                        &tensor.key,
                        &tensor.shape,
                        quantization,
                        &headers,
                    )
                },
                Ok,
            )?;
            let metadata = recipe
                .infer(&headers)
                .map_err(|error| layout(error.to_string()))?;
            if metadata.shape != tensor.shape
                || !matches!(
                    metadata.dtype,
                    RecipeDtype::BF16 | RecipeDtype::F32 | RecipeDtype::F16
                )
            {
                return Err(layout(format!(
                    "MLX parameter {} resolves to unexpected geometry {:?}",
                    tensor.key, metadata
                )));
            }
            consumed.extend(recipe.source_keys().into_iter().map(str::to_owned));
            parameters.insert(tensor.key.clone(), (tensor.shape.clone(), recipe));
        }
        let mut experts = BTreeMap::new();
        for layer in 0..text.num_hidden_layers {
            for (projection, rows, columns) in [
                ("w13", 2 * text.intermediate_size, text.hidden_size),
                ("w2", text.hidden_size, text.intermediate_size),
            ] {
                let leaf = match (source_layout, projection) {
                    (MlxLayout::Split, "w13") => "gate_up_proj",
                    (MlxLayout::Split, _) => "down_proj",
                    (MlxLayout::Fused, _) => projection,
                };
                let module = format!("{}layers.{layer}.mlp.experts.{leaf}", source_layout.root());
                let weight = format!("{module}.weight");
                let scales = format!("{module}.scales");
                let amax = format!("{module}.global_scale");
                let policy = quantization.get(&module).unwrap_or(quantization);
                let mut third = None;
                let encoding = if source_layout == MlxLayout::Split {
                    if catalog.metadata(&amax).is_ok() {
                        third = Some(amax.clone());
                        ExpertProjectionEncoding::MlxNvFp4 {
                            scales: scales.clone(),
                            amax,
                        }
                    } else {
                        ExpertProjectionEncoding::MlxMxFp8 {
                            scale: scales.clone(),
                        }
                    }
                } else if policy.get("mode").and_then(serde_json::Value::as_str) == Some("nvfp4") {
                    if policy.get("bits").and_then(serde_json::Value::as_i64) != Some(4)
                        || policy.get("group_size").and_then(serde_json::Value::as_i64) != Some(16)
                    {
                        return Err(layout(format!("invalid MLX NVFP4 geometry for {module}")));
                    }
                    third = Some(amax.clone());
                    ExpertProjectionEncoding::MlxNvFp4 {
                        scales: scales.clone(),
                        amax,
                    }
                } else {
                    let biases = format!("{module}.biases");
                    let format = affine(quantization, &module)?;
                    third = Some(biases.clone());
                    ExpertProjectionEncoding::Affine {
                        format,
                        scales: scales.clone(),
                        biases,
                    }
                };
                ExpertProjection::new(
                    &headers,
                    weight.clone(),
                    encoding.clone(),
                    [text.n_routed_experts, rows, columns],
                    projection == "w13",
                )
                .map_err(|error| layout(error.to_string()))?;
                consumed.extend([weight.clone(), scales]);
                consumed.extend(third);
                experts.insert((layer, projection.to_owned()), (weight, encoding));
            }
        }
        let constraints = consumed
            .into_iter()
            .map(|name| {
                let header = catalog.metadata(&name).map_err(layout)?;
                Ok(SafetensorsTensorConstraint::required(
                    name,
                    header.shape,
                    StoredDtypeConstraint::Exact(header.stored_dtype),
                ))
            })
            .collect::<Result<_, CheckpointError>>()?;
        self.text_config.mlx = Some(std::sync::Arc::new(MlxPlan {
            embed_norm: source_layout.embed_norm(),
            parameters,
            experts,
        }));
        Ok(Some(SafetensorsCheckpointPlan::new(
            "inkling2_loop.mlx.target",
            constraints,
            vec![],
            CatalogPolicy::strict(),
        )?))
    }
}

fn affine(policy: &serde_json::Value, module: &str) -> Result<AffineQuantization, CheckpointError> {
    let format: AffineQuantization =
        serde_json::from_value(policy.get(module).unwrap_or(policy).clone())?;
    format
        .validate()
        .map_err(|error| layout(format!("{module}: {error}")))?;
    Ok(format)
}

fn source(key: impl Into<String>) -> Recipe {
    Recipe::source(key, TensorSelection::Full)
}

fn range(axis: usize, start: usize, length: usize) -> TensorSelection {
    TensorSelection::Range {
        axis,
        start,
        end: start + length,
    }
}

fn select(input: Recipe, axis: usize, start: usize, length: usize) -> Recipe {
    Recipe::Select {
        input: Box::new(input),
        selection: range(axis, start, length),
    }
}

fn reshape(input: Recipe, shape: Vec<usize>) -> Recipe {
    Recipe::Reshape {
        input: Box::new(input),
        shape,
    }
}

fn transpose(input: Recipe) -> Recipe {
    Recipe::Transpose {
        input: Box::new(input),
        axes: vec![1, 0],
    }
}

fn packed_rows(
    policy: &serde_json::Value,
    module: &str,
    rows: Option<(usize, usize, usize)>,
    shape: &[usize],
    headers: &impl RecipeCatalog,
) -> Result<Recipe, CheckpointError> {
    let format = affine(policy, module)?;
    let raw = |selection: TensorSelection| Recipe::DecodeAffine {
        format,
        operands: Box::new(
            ["weight", "scales", "biases"]
                .map(|slot| Recipe::source(format!("{module}.{slot}"), selection.clone())),
        ),
    };
    let expected = [rows.map_or(shape[0], |(_, _, total)| total), shape[1]];
    let full = raw(TensorSelection::Full)
        .infer(headers)
        .map_err(|error| layout(error.to_string()))?;
    if full.shape != expected {
        return Err(layout(format!(
            "{module} has shape {:?}, expected {expected:?}",
            full.shape
        )));
    }
    let selection = rows.map_or(TensorSelection::Full, |(first, len, _)| {
        range(0, first, len)
    });
    Ok(Recipe::Cast {
        dtype: RecipeDtype::BF16,
        input: Box::new(raw(selection)),
    })
}

fn parameter_recipe(
    text: &Text,
    source_layout: MlxLayout,
    key: &str,
    shape: &[usize],
    policy: &serde_json::Value,
    headers: &impl RecipeCatalog,
) -> Result<Recipe, CheckpointError> {
    if let Some(leaf) = key.strip_prefix("model.visual.") {
        return vision_recipe(source_layout, leaf);
    }
    let root = source_layout.root();
    let leaf = key
        .strip_prefix("model.llm.")
        .ok_or_else(|| layout(format!("unknown MLX target {key}")))?;
    let width = text.hidden_size;
    match leaf {
        "embed_norm.weight" => return Ok(source(source_layout.embed_norm())),
        "norm.weight" => return Ok(source(format!("{root}norm.weight"))),
        "attn_res.output_query" => {
            return Ok(reshape(
                source(format!("{root}final_input.query")),
                vec![width],
            ))
        }
        "middle_cycle_cross_pass_queries" | "middle_cycle_cross_pass_kv_queries" => {
            let mut rows = Vec::new();
            for (index, layer) in text.schedule()?.repeated_range().enumerate() {
                let query = match source_layout {
                    MlxLayout::Fused => source(format!("{root}layers.{layer}.loop_message.query")),
                    MlxLayout::Split => reshape(
                        Recipe::source(format!("{root}message_input.query"), range(0, index, 1)),
                        vec![4, width],
                    ),
                };
                if leaf == "middle_cycle_cross_pass_queries" {
                    rows.extend([0, 3].map(|row| select(query.clone(), 0, row, 1)));
                } else {
                    rows.push(select(query, 0, 1, 2));
                }
            }
            return Ok(Recipe::Concatenate {
                axis: 0,
                inputs: rows,
            });
        }
        _ => {}
    }
    if let Some(index) = leaf.strip_prefix("attn_res.attn_queries.") {
        let index = index
            .parse::<usize>()
            .map_err(|error| layout(error.to_string()))?;
        return Ok(reshape(
            source(format!(
                "{root}layers.{}.{}.query",
                index + 1,
                if source_layout == MlxLayout::Split {
                    "attention_input"
                } else {
                    "attn_input"
                },
            )),
            shape.to_vec(),
        ));
    }
    if let Some(index) = leaf.strip_prefix("attn_res.mlp_queries.") {
        return Ok(reshape(
            source(format!("{root}layers.{index}.mlp_input.query")),
            shape.to_vec(),
        ));
    }
    let (index, leaf) = leaf
        .strip_prefix("layers.")
        .and_then(|rest| rest.split_once('.'))
        .ok_or_else(|| layout(format!("unknown MLX target {key}")))?;
    let layer = index
        .parse::<usize>()
        .map_err(|error| layout(error.to_string()))?;
    if source_layout == MlxLayout::Split {
        return split_parameter_recipe(layer, leaf, shape, policy, headers);
    }
    let name = |suffix: &str| format!("{root}layers.{layer}.{suffix}");
    if let Some(suffix) = leaf.strip_prefix("controllers.") {
        let (gate, projection) = suffix
            .split_once('.')
            .ok_or_else(|| layout("invalid MLX controller identity"))?;
        let gate = ["attn", "k", "v", "mlp"]
            .iter()
            .position(|&slot| slot == gate)
            .ok_or_else(|| layout("invalid MLX controller input"))?;
        let rank = text.loop_config.gate_rank;
        return match projection {
            "down_weight" => Ok(transpose(reshape(
                Recipe::source(name("loop_down"), range(0, gate, 1)),
                vec![2 * width, rank],
            ))),
            "gain_weight" | "forget_weight" => {
                let pair = reshape(
                    Recipe::source(name("loop_gain_forget"), range(0, gate, 1)),
                    vec![rank, 2 * width],
                );
                Ok(transpose(select(
                    pair,
                    1,
                    usize::from(projection == "forget_weight") * width,
                    width,
                )))
            }
            _ => Err(layout("unknown MLX controller projection")),
        };
    }
    let sliding = text.local_layer_ids.contains(&layer);
    let (heads, key_heads, head_dim) = if sliding {
        (
            text.swa_num_attention_heads,
            text.swa_num_key_value_heads,
            text.swa_head_dim,
        )
    } else {
        (
            text.num_attention_heads,
            text.num_key_value_heads,
            text.head_dim,
        )
    };
    let q = heads * head_dim;
    let kv = key_heads * head_dim;
    let relative = heads * text.d_rel;
    let taps = key_heads * text.sconv_kernel_size;
    let in_proj = if sliding {
        "attn.in_proj"
    } else {
        "attn.q_proj"
    };
    let qkv = if sliding { q + 2 * kv } else { q };
    let fused_width = qkv + relative + q + heads;
    let section = match leaf {
        "attn.wq_du.weight" => Some((in_proj, 0, q, fused_width)),
        "attn.wk_dv.weight" if sliding => Some((in_proj, q, kv, fused_width)),
        "attn.wv_dv.weight" if sliding => Some((in_proj, q + kv, kv, fused_width)),
        "attn.wk_dv.weight" => Some(("attn.k_proj", 0, kv, kv + taps)),
        "attn.wv_dv.weight" => Some(("attn.v_proj", 0, kv, kv + taps)),
        "attn.wr_du.weight" => Some((in_proj, qkv, relative, fused_width)),
        "attn.gate_attn.weight" => Some((in_proj, qkv + relative, q, fused_width)),
        "attn.attn_sink_proj.weight" => Some((in_proj, qkv + relative + q, heads, fused_width)),
        "attn.k_sconv.weight_proj" => Some(("attn.k_proj", kv, taps, kv + taps)),
        "attn.v_sconv.weight_proj" => Some(("attn.v_proj", kv, taps, kv + taps)),
        _ => None,
    };
    if let Some((module, first, rows, total)) = section {
        return packed_rows(
            policy,
            &name(module),
            Some((first, rows, total)),
            shape,
            headers,
        );
    }
    let recipe = match leaf {
        "attn.wo_ud.weight" => packed_rows(policy, &name("attn.o_proj"), None, shape, headers)?,
        "attn.q_l2_clip.scale" => source(name("attn.q_scale")),
        "attn.rel_l2_clip.scale" => source(name("attn.r_scale")),
        "attn.rel_logits_proj.proj" => source(name("attn.rel_proj")),
        "attn.k_sconv.weight" => reshape(source(name("attn.k_conv")), shape.to_vec()),
        "attn.v_sconv.weight" => reshape(source(name("attn.v_conv")), shape.to_vec()),
        "attn.k_sconv.static_w" => source(name("attn.k_static")),
        "attn.v_sconv.static_w" => source(name("attn.v_static")),
        "attn_sconv.weight" => reshape(source(name("attn_conv")), shape.to_vec()),
        "mlp_sconv.weight" => reshape(source(name("mlp_conv")), shape.to_vec()),
        "mlp.gate.weight" => source(name("mlp.router_weight")),
        "mlp.gate.bias" => source(name("mlp.router_bias")),
        "attn_norm.weight"
        | "q_input_norm.weight"
        | "k_input_norm.weight"
        | "v_input_norm.weight"
        | "mlp_norm.weight" => source(name(leaf)),
        _ => return Err(layout(format!("unknown MLX parameter {key}"))),
    };
    Ok(recipe)
}

fn split_parameter_recipe(
    layer: usize,
    leaf: &str,
    shape: &[usize],
    policy: &serde_json::Value,
    headers: &impl RecipeCatalog,
) -> Result<Recipe, CheckpointError> {
    let name = |suffix: &str| format!("model.language_model.layers.{layer}.{suffix}");
    if let Some(suffix) = leaf.strip_prefix("controllers.") {
        let (gate, projection) = suffix
            .split_once('.')
            .ok_or_else(|| layout("invalid MLX controller identity"))?;
        let gate = if gate == "attn" { "q" } else { gate };
        let projection = match projection {
            "down_weight" => "down_proj",
            "gain_weight" => "message_gate_proj",
            "forget_weight" => "forget_gate_proj",
            _ => return Err(layout("invalid MLX controller projection")),
        };
        return Ok(source(name(&format!(
            "{gate}_message_gate.{projection}.weight"
        ))));
    }
    let projection = match leaf {
        "attn.wq_du.weight" => Some("self_attn.q_proj"),
        "attn.wk_dv.weight" => Some("self_attn.k_proj"),
        "attn.wv_dv.weight" => Some("self_attn.v_proj"),
        "attn.wo_ud.weight" => Some("self_attn.o_proj"),
        "attn.wr_du.weight" => Some("self_attn.r_proj"),
        "attn.attn_sink_proj.weight" => Some("self_attn.sink_proj"),
        "attn.gate_attn.weight" => Some("self_attn.gate_proj"),
        "attn.k_sconv.weight_proj" => Some("self_attn.k_sconv.weight_proj"),
        "attn.v_sconv.weight_proj" => Some("self_attn.v_sconv.weight_proj"),
        _ => None,
    };
    if let Some(projection) = projection {
        return packed_rows(policy, &name(projection), None, shape, headers);
    }
    let (leaf, reshape_conv) = match leaf {
        "attn.q_l2_clip.scale" => ("self_attn.q_l2_clip.scale", false),
        "attn.rel_l2_clip.scale" => ("self_attn.rel_l2_clip.scale", false),
        "attn.rel_logits_proj.proj" => ("self_attn.rel_logits_proj.proj", false),
        "attn.k_sconv.static_w" => ("self_attn.k_sconv.static_weight", false),
        "attn.v_sconv.static_w" => ("self_attn.v_sconv.static_weight", false),
        "attn.k_sconv.weight" => ("self_attn.k_sconv.conv1d.weight", true),
        "attn.v_sconv.weight" => ("self_attn.v_sconv.conv1d.weight", true),
        "attn_sconv.weight" => ("post_attention_convolution.conv1d.weight", true),
        "mlp_sconv.weight" => ("post_mlp_convolution.conv1d.weight", true),
        "attn_norm.weight" => ("input_layernorm.weight", false),
        "q_input_norm.weight" => ("q_input_layernorm.weight", false),
        "k_input_norm.weight" => ("k_input_layernorm.weight", false),
        "v_input_norm.weight" => ("v_input_layernorm.weight", false),
        "mlp_norm.weight" => ("post_attention_layernorm.weight", false),
        "mlp.gate.weight" => ("mlp.gate.weight", false),
        "mlp.gate.bias" => ("mlp.gate.e_score_correction_bias", false),
        _ => return Err(layout(format!("unknown split MLX layer parameter {leaf}"))),
    };
    let recipe = source(name(leaf));
    Ok(if reshape_conv {
        reshape(recipe, shape.to_vec())
    } else {
        recipe
    })
}

fn vision_recipe(source_layout: MlxLayout, leaf: &str) -> Result<Recipe, CheckpointError> {
    if source_layout == MlxLayout::Fused {
        return Ok(source(format!("vision_tower.{leaf}")));
    }
    let (prefix, leaf) = if let Some(leaf) = leaf.strip_prefix("backbone.layers.") {
        let (index, leaf) = leaf
            .split_once('.')
            .ok_or_else(|| layout("invalid MLX vision layer"))?;
        let name = match leaf {
            "ls_1.gamma" => "lambda_1".into(),
            "ls_2.gamma" => "lambda_2".into(),
            _ => [
                ("ln_1.", "layernorm_before."),
                ("ln_2.", "layernorm_after."),
                ("mlp.c_fc.", "mlp.fc1."),
                ("mlp.c_proj.", "mlp.fc2."),
            ]
            .into_iter()
            .find_map(|(old, new)| leaf.strip_prefix(old).map(|part| format!("{new}{part}")))
            .unwrap_or_else(|| leaf.to_owned()),
        };
        return Ok(source(format!("model.vision_tower.layers.{index}.{name}")));
    } else if let Some(leaf) = leaf.strip_prefix("backbone.ln_pre.") {
        ("pre_layernorm.", leaf)
    } else if let Some(leaf) = leaf.strip_prefix("proj_in.") {
        ("merger.linear_1.", leaf)
    } else if let Some(leaf) = leaf.strip_prefix("proj_out.") {
        ("merger.linear_2.", leaf)
    } else if leaf == "backbone.embeddings.position_embedding" {
        ("", "embeddings.position_embedding.weight")
    } else {
        (
            "",
            leaf.strip_prefix("backbone.")
                .ok_or_else(|| layout("unknown MLX vision parameter"))?,
        )
    };
    Ok(source(format!("model.vision_tower.{prefix}{leaf}")))
}
