use super::{
    fixtures::{
        dense_values, write_fixture_tokenizer, write_safetensors, write_schema_gguf,
        write_schema_gguf_with_values, SafeTensor,
    },
    Encoding, Fixture,
};
use anyhow::{bail, ensure, Context, Result};
use half::bf16;
use oi_kit_inference_architectures::inkling2_loop::safetensors_plan;
use oi_kit_inference_checkpoint::{schema::StoredDtypeConstraint, StoredDtype};
use oi_kit_inference_core::ArtifactFormat;
use oi_kit_inference_gguf::{GgmlType, MetadataValue as V};
use safetensors::Dtype;
use serde_json::json;
use std::{collections::BTreeMap, fs, path::Path};

fn vocabulary() -> Vec<String> {
    let mut tokens = super::fixtures::vocabulary();
    tokens[60] = "<|unused_200054|>".into();
    tokens
}

pub(super) fn mini(root: &Path) -> Result<Fixture> {
    mini_with_draft(root, None)
}

fn compare_dspark(target: &Fixture, draft: &Path) -> Result<()> {
    #[cfg(feature = "image")]
    super::multimodal::compare_media(&target.checkpoint, target.family, false)?;
    super::speculative::compare_assistant(&target.checkpoint, draft)
}

pub(super) fn mini_dspark(root: &Path, converted_target: Option<&Path>) -> Result<()> {
    let official = mini_with_draft(root, Some(DsparkLayout::Official))?;
    let draft = official.checkpoint.join("mtp.safetensors");
    match converted_target {
        // The ordinary GGUF target case runs its own projector probe.
        Some(target) => super::speculative::compare_assistant(target, &draft),
        None => compare_dspark(&official, &draft),
    }
}

pub(super) fn mini_dspark_mlx_sidecar(root: &Path) -> Result<()> {
    let fixture = mini_with_draft(root, Some(DsparkLayout::MlxSidecar))?;
    compare_dspark(&fixture, &fixture.checkpoint.join("mtp.safetensors"))
}

pub(super) fn mini_dspark_mlx_packed_readout(root: &Path, bits: i32) -> Result<()> {
    let target = mini_gguf(root, Encoding::GgufBf16, GgmlType::F16)?;
    let assistant = mini_with_draft(root, Some(DsparkLayout::MlxPackedReadout(bits)))?;
    compare_dspark(&target, &assistant.checkpoint.join("mtp.safetensors"))
}

pub(super) fn mini_dspark_mlx_packed_vocabulary(
    root: &Path,
    embedding_bits: i32,
    readout_bits: i32,
    separate_attention_layout: bool,
) -> Result<()> {
    let fixture = mini_with_draft(
        root,
        Some(DsparkLayout::MlxPackedVocabulary {
            embedding_bits,
            readout_bits,
            module: if separate_attention_layout {
                "model.language_model.embed_tokens"
            } else {
                "model.embed"
            },
        }),
    )?;
    compare_dspark(&fixture, &fixture.checkpoint.join("mtp.safetensors"))
}

#[derive(Clone, Copy)]
pub(super) enum MlxLayout {
    Split { optiq: bool },
    Fused { expert_bits: i32 },
}

pub(super) fn mini_dspark_mlx_target(root: &Path, layout: MlxLayout) -> Result<()> {
    let fixture = mini_with_draft(root, Some(DsparkLayout::MlxTarget(layout)))?;
    compare_dspark(&fixture, &fixture.checkpoint.join("mtp.safetensors"))?;
    super::causal(fixture)
}

#[derive(Clone, Copy)]
enum DsparkLayout {
    Official,
    MlxSidecar,
    MlxTarget(MlxLayout),
    MlxPackedReadout(i32),
    MlxPackedVocabulary {
        embedding_bits: i32,
        readout_bits: i32,
        module: &'static str,
    },
}

pub(super) fn mini_dspark_gguf(root: &Path, encoding: GgmlType, mainline: bool) -> Result<()> {
    use oi_kit_inference_checkpoint::schema::{
        CatalogPolicy, GgufCheckpointPlan, GgufTensorConstraint, GgufTypeConstraint,
    };
    use oi_kit_inference_gguf::{Checkpoint, MetadataArray};

    let target = mini_gguf(root, Encoding::GgufBf16, GgmlType::F16)?;
    let source = Checkpoint::open(&target.checkpoint)?;
    let mut metadata = source
        .metadata()
        .iter()
        .filter(|(key, _)| key.starts_with("tokenizer."))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect::<BTreeMap<_, _>>();
    metadata.insert("general.architecture".into(), V::String("dflash".into()));
    metadata.insert("general.name".into(), V::String("Inkling-2-Mini".into()));
    metadata.insert(
        "general.file_type".into(),
        V::Uint32(if encoding == GgmlType::Q8_0 { 7 } else { 32 }),
    );
    for (name, value) in [
        ("block_count", 3),
        ("context_length", 128),
        ("embedding_length", 64),
        ("feed_forward_length", 64),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 16),
        ("attention.value_length", 16),
        ("rope.dimension_count", 16),
        ("vocab_size", 64),
        ("vocab_size_unpadded", 63),
        ("block_size", 8),
        ("dspark.markov_rank", 16),
        ("attention.sliding_window", if mainline { 5 } else { 4 }),
    ] {
        metadata.insert(format!("dflash.{name}"), V::Uint32(value));
    }
    for (name, value) in [
        ("rope.freq_base", 1_000_000.0),
        ("attention.layer_norm_rms_epsilon", 1e-6),
        ("final_logit_softcapping", 30.0),
    ] {
        metadata.insert(format!("dflash.{name}"), V::Float32(value));
    }
    for name in [
        "sample_from_anchor",
        "has_confidence_head",
        "attention.causal",
    ] {
        metadata.insert(format!("dflash.{name}"), V::Bool(false));
    }
    if mainline {
        metadata.insert("dflash.has_markov_context".into(), V::Bool(true));
        for key in [
            "attention.causal",
            "dspark.markov_rank",
            "vocab_size",
            "vocab_size_unpadded",
        ] {
            metadata.remove(&format!("dflash.{key}"));
        }
    }
    metadata.insert(
        "dflash.target_layers".into(),
        V::Array(MetadataArray::Uint32([1, 4, 8, 10].into())),
    );
    metadata.insert(
        "dflash.attention.sliding_window_pattern".into(),
        V::Array(MetadataArray::Bool([true, false, true].into())),
    );

    let mut tensors = Vec::new();
    let mut add = |name: String, shape: Vec<usize>, dtype| {
        tensors.push(GgufTensorConstraint::required(
            name,
            shape,
            GgufTypeConstraint::Exact(dtype),
        ));
    };
    if mainline {
        for (name, shape, dtype) in [
            ("markov_ctx_mix.weight", vec![4], GgmlType::F32),
            ("markov_ctx_norm.weight", vec![64], GgmlType::F32),
            ("markov_w2.weight", vec![63, 16], GgmlType::Bf16),
            ("markov_w2.bias", vec![63], GgmlType::F32),
            ("token_embd_norm.weight", vec![64], GgmlType::F32),
            (
                "mask_embd.weight",
                vec![7, 64],
                if encoding == GgmlType::Bf16 {
                    encoding
                } else {
                    GgmlType::F32
                },
            ),
        ] {
            add(name.into(), shape, dtype);
        }
    } else {
        for (name, shape, dtype) in [
            ("dspark_fuse.weight", vec![4, 4], GgmlType::F32),
            ("dspark_hidden_out.bias", vec![64], GgmlType::F32),
            ("dspark_hidden_out.weight", vec![64, 16], GgmlType::Bf16),
            ("dspark_norm.weight", vec![64], GgmlType::F32),
            ("mask_embd.weight", vec![64], GgmlType::F32),
        ] {
            add(name.into(), shape, dtype);
        }
    }
    for (name, shape, dtype) in [
        ("joint_proj.bias", vec![48], GgmlType::F32),
        ("joint_proj.weight", vec![48, 160], GgmlType::Bf16),
        (
            "markov_w1.weight",
            vec![if mainline { 63 } else { 64 }, 16],
            GgmlType::Bf16,
        ),
        ("output_norm.weight", vec![64], GgmlType::F32),
    ] {
        add(name.into(), shape, dtype);
    }
    for layer in 0..3 {
        for name in ["attn_k", "attn_k_ctx", "attn_v", "attn_v_ctx"] {
            add(format!("blk.{layer}.{name}.weight"), vec![32, 64], encoding);
        }
        for name in ["attn_q", "attn_output", "ffn_down", "ffn_gate", "ffn_up"] {
            add(format!("blk.{layer}.{name}.weight"), vec![64, 64], encoding);
        }
        for name in ["attn_k_ctx_norm", "attn_k_norm", "attn_q_norm"] {
            add(
                format!("blk.{layer}.{name}.weight"),
                vec![16],
                GgmlType::F32,
            );
        }
        let context_norm = if mainline { "ctx_norm" } else { "dflare_norm" };
        for name in ["attn_norm", context_norm, "ffn_norm"] {
            add(
                format!("blk.{layer}.{name}.weight"),
                vec![64],
                GgmlType::F32,
            );
        }
        if mainline {
            add(
                format!("blk.{layer}.ctx_mix.weight"),
                vec![4],
                GgmlType::F32,
            );
        }
    }
    let plan = GgufCheckpointPlan::new(
        "Inkling 2 DSpark",
        tensors,
        Vec::new(),
        CatalogPolicy::strict(),
    )?;
    let draft = root.join(if mainline {
        "dspark-Inkling-2-Mini.gguf_file"
    } else {
        "dspark-Inkling-2-Mini.gguf"
    });
    let mut converted = BTreeMap::new();
    if mainline {
        // Mainline exports the target embedding norm, the post-softmax
        // coefficients, identical copies of the mask, and a folded head.
        let mut reader = source.materializer();
        let mut read = |key| -> Result<Vec<f32>> {
            let raw = reader.raw_tensor(key)?;
            ensure!(raw.descriptor().ggml_type == GgmlType::Bf16);
            Ok(raw
                .data()
                .chunks_exact(2)
                .map(|pair| bf16::from_le_bytes([pair[0], pair[1]]).to_f32())
                .collect())
        };
        let norm = read("token_embd_norm.weight")?;
        let head = read("output.weight")?;
        for (index, tensor) in plan.common_tensors.iter().enumerate() {
            let name = tensor.key.as_str();
            let generated = |shape: &[usize]| dense_values(name, shape, 64, index);
            let values = match name {
                "token_embd_norm.weight" => norm.clone(),
                "mask_embd.weight" => generated(&[1, 64]).repeat(7),
                "markov_w2.weight" | "markov_w2.bias" => {
                    // The publisher folds hidden_out into the target's
                    // unembedding in FP64, excluding padded vocabulary rows.
                    let columns = tensor.shape.get(1).copied().unwrap_or(1);
                    let basis = generated(&[64, columns]);
                    let mut folded = Vec::with_capacity(63 * columns);
                    for row in head.chunks_exact(64).take(63) {
                        for column in 0..columns {
                            let dot = row
                                .iter()
                                .zip(basis[column..].iter().step_by(columns))
                                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                                .sum::<f64>();
                            folded.push(dot as f32);
                        }
                    }
                    folded
                }
                _ if name.ends_with("ctx_mix.weight") => {
                    let mut logits = generated(&tensor.shape);
                    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    for v in &mut logits {
                        *v = (*v - max).exp();
                    }
                    let sum: f32 = logits.iter().sum();
                    for v in &mut logits {
                        *v /= sum;
                    }
                    logits
                }
                _ => continue,
            };
            converted.insert(name, values);
        }
    }
    write_schema_gguf_with_values(
        &draft,
        None,
        &metadata,
        &plan,
        |tensor| match tensor.encoding {
            GgufTypeConstraint::Exact(dtype) => dtype,
            _ => unreachable!("fixture physical type"),
        },
        |tensor| converted.get(tensor.key.as_str()).cloned(),
    )?;
    compare_dspark(&target, &draft)
}

fn pack_vocabulary(
    weights: &[SafeTensor],
    dense: &str,
    module: &str,
    bits: i32,
) -> Result<Vec<SafeTensor>> {
    use oi_kit_inference_checkpoint::{
        recipe::RecipeDtype, word_quantization, AffineQuantization, WeightQuantization,
    };
    let source = weights
        .iter()
        .find(|tensor| tensor.name == dense)
        .context("missing generated target vocabulary")?;
    let [vocabulary, width] = source.shape.as_slice() else {
        bail!("Inkling 2 vocabulary must be a matrix");
    };
    let quantization = WeightQuantization::Affine(AffineQuantization::new(64, bits)?);
    let geometry = quantization.packed_word_geometry(*width)?;
    let packed = word_quantization::encode(
        *vocabulary,
        *width,
        quantization,
        RecipeDtype::BF16,
        |index| {
            bf16::from_le_bytes([source.bytes[index * 2], source.bytes[index * 2 + 1]]).to_f32()
        },
    )?;
    Ok([
        ("weight", geometry.word_columns(), Dtype::U32),
        ("scales", geometry.group_columns(), Dtype::BF16),
        ("biases", geometry.group_columns(), Dtype::BF16),
    ]
    .into_iter()
    .zip(packed)
    .map(|((slot, columns, dtype), output)| SafeTensor {
        name: format!("{module}.{slot}"),
        shape: vec![*vocabulary, columns],
        dtype,
        bytes: output.bytes,
    })
    .collect())
}

fn mini_with_draft(root: &Path, draft: Option<DsparkLayout>) -> Result<Fixture> {
    let path = root.join("inkling2-mini");
    let text = json!({
        "model_type": "inkling2_loop_text", "model_max_length": 128,
        "hidden_size": 64, "num_hidden_layers": 6,
        "vocab_size": 64, "unpadded_vocab_size": 63, "final_logit_softcapping": 30.0,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "swa_num_attention_heads": 4, "swa_num_key_value_heads": 2, "swa_head_dim": 16,
        "d_rel": 8, "rel_extent": 16, "qk_l2_clip_threshold": 22.627417,
        "rel_l2_clip_threshold": 8.0, "log_scaling_alpha": 0.1, "log_scaling_n_floor": 8,
        "use_value_norm_no_gamma": true, "q_bias": false, "o_bias": false,
        "local_layer_ids": [0, 2], "sliding_window_size": 4, "sconv_kernel_size": 4,
        "rms_norm_eps": 1e-6, "n_layers_per_attn_res_block": 2,
        "attn_res_normalize_values": true, "n_routed_experts": 4,
        "num_experts_per_tok": 2, "n_shared_experts": 0, "intermediate_size": 64,
        "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 8.0,
        "use_gate_bias": true,
        "loop_config": {"core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": 8}
    });
    let mut config = json!({
        "model_type": "inkling2_loop",
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "bos_token_id": 1, "eos_token_id": 2, "image_token_id": 60,
        "text_config": text,
        "vision_config": {
            "model_type": "inkling2_vision", "text_hidden_size": 64, "native_patch_size": 2,
            "adapter_merge_size": 2, "projection_hidden_dim": 48, "projector_bias": false,
            "hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 4,
            "mlp_ratio": 4.0, "posemb_grid_size": 4, "layer_norm_eps": 1e-5
        },
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    });
    if let Some(layout) = draft {
        // The last tap is the final normalized state after all ten logical visits.
        config["mtp_config"] = json!({
            "hidden_size": 64, "num_hidden_layers": 3, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 16, "intermediate_size": 64,
            "q_bias": false, "o_bias": false, "block_size": 8, "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0, "max_position_embeddings": 128,
            "local_layer_ids": [1], "sliding_window_size": 8, "markov_rank": 16,
            "markov_head_type": "rnn_hidden", "target_layer_ids": [2, 4, 10]
        });
        if matches!(
            layout,
            DsparkLayout::MlxSidecar
                | DsparkLayout::MlxTarget(_)
                | DsparkLayout::MlxPackedReadout(_)
                | DsparkLayout::MlxPackedVocabulary { .. }
        ) {
            // These publications share a BF16 draft with four target taps and
            // a query projection wider than the target's hidden state.
            config["mtp_config"]["head_dim"] = 32.into();
            config["mtp_config"]["local_layer_ids"] = json!([0, 2]);
            config["mtp_config"]["target_layer_ids"] = json!([1, 3, 5, 10]);
        }
    }
    let bank_names = |layers: std::ops::Range<usize>| {
        layers
            .flat_map(|layer| {
                ["w13", "w2"]
                    .map(|slot| format!("model.llm.layers.{layer}.mlp.experts.{slot}_weight"))
            })
            .collect::<Vec<_>>()
    };
    let manifest = json!({
        "quant_method": "inkling2",
        "model": {"parameter_groups": [
            {"weight_transform": "nvfp4_nearest", "weight_scale_format": "amax_denominator", "tensors": bank_names(0..4)},
            {"weight_transform": "mxfp8_nearest", "tensors": bank_names(4..6)}
        ]}
    });
    let plan = safetensors_plan(config.clone(), manifest.clone())?;
    let mut weights = plan
        .common_tensors
        .iter()
        .enumerate()
        .map(|(index, tensor)| {
            let count = tensor.shape.iter().product::<usize>();
            let values = || dense_values(&tensor.key, &tensor.shape, 64, index);
            let (dtype, bytes) = match &tensor.dtype {
                StoredDtypeConstraint::Exact(StoredDtype::BF16) => (
                    Dtype::BF16,
                    values()
                        .into_iter()
                        .flat_map(|value| bf16::from_f32(value).to_le_bytes())
                        .collect(),
                ),
                StoredDtypeConstraint::Exact(StoredDtype::F32) => (
                    Dtype::F32,
                    if tensor.key.ends_with("_amax")
                        || tensor.key.ends_with("_outer_scale_denominator")
                    {
                        let value = if tensor.key.ends_with("_amax") {
                            2.0_f32
                        } else {
                            128.0_f32
                        };
                        (0..count).flat_map(|_| value.to_le_bytes()).collect()
                    } else {
                        values().into_iter().flat_map(f32::to_le_bytes).collect()
                    },
                ),
                StoredDtypeConstraint::Exact(StoredDtype::F8E4M3) => (
                    Dtype::F8_E4M3,
                    if tensor.key.ends_with("_scale") {
                        vec![0x38; count]
                    } else {
                        (0..count)
                            .map(|offset| [0x34, 0xb0, 0x28, 0xb4, 0x2c][(offset + index) % 5])
                            .collect()
                    },
                ),
                StoredDtypeConstraint::Exact(StoredDtype::U8) => (
                    Dtype::U8,
                    if tensor.key.ends_with("_scale") {
                        vec![122; count]
                    } else {
                        (0..count)
                            .map(|offset| [0x12, 0x39, 0x1a, 0xb3, 0x99][(offset + index) % 5])
                            .collect()
                    },
                ),
                dtype => bail!("unexpected Inkling 2 dtype {dtype:?} for {}", tensor.key),
            };
            Ok(SafeTensor {
                name: tensor.key.clone(),
                shape: tensor.shape.clone(),
                dtype,
                bytes,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    if let Some(
        DsparkLayout::MlxPackedReadout(readout_bits)
        | DsparkLayout::MlxPackedVocabulary { readout_bits, .. },
    ) = draft
    {
        let readout = pack_vocabulary(
            &weights,
            "model.llm.unembed.weight",
            "lm_head",
            readout_bits,
        )?;
        let mut mlx = json!({
            "group_size": 64, "bits": 4, "mode": "affine",
            "lm_head": {"group_size": 64, "bits": readout_bits, "mode": "affine"}
        });
        if let Some(DsparkLayout::MlxPackedVocabulary {
            module,
            embedding_bits,
            ..
        }) = draft
        {
            let embedding =
                pack_vocabulary(&weights, "model.llm.embed.weight", module, embedding_bits)?;
            weights.retain(|tensor| {
                !matches!(
                    tensor.name.as_str(),
                    "model.llm.embed.weight" | "model.llm.unembed.weight"
                )
            });
            weights.extend(embedding);
            weights.extend(readout);
            mlx[module] = json!({"group_size": 64, "bits": embedding_bits, "mode": "affine"});
        } else {
            weights = readout;
        }
        config["quantization"] = mlx.clone();
        config["quantization_config"] = mlx;
    }
    if let Some(DsparkLayout::MlxTarget(layout)) = draft {
        weights = match layout {
            MlxLayout::Split { optiq } => split_mlx_weights(&mut config, weights, optiq)?,
            MlxLayout::Fused { expert_bits } => oq_weights(&mut config, weights, expert_bits)?,
        };
    }
    write_safetensors(&path, &config, 2, true, &weights)?;
    write_fixture_tokenizer(&path, vocabulary())?;
    if !matches!(draft, Some(DsparkLayout::MlxTarget(_))) {
        fs::write(
            path.join("hf_quant_config.json"),
            serde_json::to_vec(&manifest)?,
        )?;
    }
    if draft.is_some() {
        let schema =
            oi_kit_inference_architectures::inkling2_loop::safetensors_draft_plan(config.clone())?
                .ok_or_else(|| anyhow::anyhow!("missing generated DSpark schema"))?;
        let tensors = schema
            .common_tensors
            .iter()
            .enumerate()
            .map(|(index, tensor)| SafeTensor {
                name: tensor.key.clone(),
                shape: tensor.shape.clone(),
                dtype: Dtype::BF16,
                bytes: dense_values(&tensor.key, &tensor.shape, 64, index)
                    .into_iter()
                    .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                    .collect(),
            })
            .collect::<Vec<_>>();
        let source = root.join("inkling2-draft");
        write_safetensors(&source, &config, 1, false, &tensors)?;
        fs::rename(
            source.join("model.safetensors"),
            path.join("mtp.safetensors"),
        )?;
    }
    let processor = json!({
        "image_processor": {
            "size": {"height": 4, "width": 4},
            "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
            "rescale_factor": 1.0 / 255.0, "do_normalize": true, "do_rescale": true
        },
        "image_token": "<|unused_200054|>"
    });
    fs::write(
        path.join("processor_config.json"),
        serde_json::to_vec(&processor)?,
    )?;
    Ok(Fixture {
        checkpoint: path.clone(),
        reference_checkpoint: path,
        format: ArtifactFormat::SafeTensors,
        encoding: match draft {
            Some(DsparkLayout::MlxTarget(layout)) => Encoding::Inkling2Mlx(layout),
            _ => Encoding::Inkling2Mixed,
        },
        family: "inkling2_loop",
        vocabulary: 63,
        shards: 2,
    })
}

// Physical widths are reduced, while these slots sample the publisher's
// prelude, repeated core, and epilogue layers in execution order.
const MATRIX_SLOTS: [&str; 11] = [
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "attn_gate",
    "attn_sink_proj",
    "attn_rel",
    "attn_k_conv_proj",
    "attn_v_conv_proj",
    "ffn_gate_up_exps",
    "ffn_down_exps",
];

#[derive(Clone, Copy)]
pub(super) struct UnslothGguf {
    pub label: &'static str,
    file_type: u32,
    token_embd: u8,
    output: u8,
    // GGML type codes from physical layers 0, 5, 9, 11, 20, and 23.
    layers: [[u8; MATRIX_SLOTS.len()]; 6],
}

impl UnslothGguf {
    pub(super) fn from_recipe(recipe: &str) -> Option<Self> {
        let suffix = recipe
            .strip_prefix("inkling2-mini-unsloth-gguf-")
            .or_else(|| recipe.strip_prefix("inkling2-mini-legacy-unsloth-gguf-"))?;
        PROFILES
            .iter()
            .copied()
            .find(|profile| profile.label.to_ascii_lowercase().replace('_', "-") == suffix)
    }

    pub(super) fn tensor_type(self, key: &str) -> Option<GgmlType> {
        match key {
            "token_embd.weight" => return Some(GgmlType::from_code(self.token_embd.into())),
            "output.weight" => return Some(GgmlType::from_code(self.output.into())),
            _ => {}
        }
        let (layer, slot) = key.strip_prefix("blk.")?.split_once('.')?;
        let layer: usize = layer.parse().ok()?;
        let slot = slot.strip_suffix(".weight")?;
        let slot = MATRIX_SLOTS.iter().position(|&name| slot == name)?;
        Some(GgmlType::from_code(self.layers.get(layer)?[slot].into()))
    }
}

const PROFILES: [UnslothGguf; 10] = [
    UnslothGguf {
        label: "UD-IQ1_M",
        file_type: 31,
        token_embd: 23,
        output: 23,
        layers: [
            [14, 8, 8, 8, 14, 30, 8, 0, 0, 19, 42],
            [14, 8, 8, 8, 8, 30, 14, 30, 30, 16, 42],
            [14, 8, 8, 8, 14, 30, 8, 0, 0, 17, 40],
            [8, 8, 8, 8, 14, 30, 8, 30, 30, 17, 40],
            [18, 12, 13, 13, 12, 30, 12, 0, 0, 22, 42],
            [12, 13, 13, 13, 12, 30, 12, 30, 30, 17, 42],
        ],
    },
    UnslothGguf {
        label: "UD-IQ1_S",
        file_type: 24,
        token_embd: 23,
        output: 23,
        layers: [
            [14, 8, 8, 8, 14, 30, 8, 0, 0, 19, 42],
            [14, 8, 8, 8, 8, 30, 14, 30, 30, 16, 42],
            [8, 8, 8, 8, 8, 30, 8, 0, 0, 17, 40],
            [8, 8, 8, 8, 8, 30, 8, 30, 30, 17, 42],
            [18, 12, 13, 13, 12, 30, 13, 0, 0, 22, 42],
            [12, 13, 13, 13, 12, 30, 12, 30, 30, 17, 42],
        ],
    },
    UnslothGguf {
        label: "UD-IQ2_XXS",
        file_type: 19,
        token_embd: 23,
        output: 23,
        layers: [
            [14, 8, 8, 8, 14, 30, 8, 0, 0, 19, 42],
            [14, 8, 8, 8, 8, 30, 14, 30, 30, 16, 40],
            [8, 8, 8, 8, 8, 30, 8, 0, 0, 17, 40],
            [8, 8, 8, 8, 8, 30, 8, 30, 30, 17, 40],
            [18, 12, 13, 13, 12, 30, 13, 0, 0, 22, 42],
            [12, 13, 13, 13, 12, 30, 12, 30, 30, 22, 42],
        ],
    },
    UnslothGguf {
        label: "UD-IQ3_XXS",
        file_type: 23,
        token_embd: 12,
        output: 13,
        layers: [
            [14, 8, 8, 8, 8, 30, 8, 0, 0, 16, 40],
            [8, 8, 8, 8, 8, 30, 14, 30, 30, 22, 40],
            [8, 8, 8, 8, 8, 30, 8, 0, 0, 18, 40],
            [8, 8, 8, 8, 8, 30, 8, 30, 30, 18, 40],
            [13, 13, 14, 14, 13, 30, 14, 0, 0, 18, 20],
            [13, 14, 14, 14, 13, 30, 14, 30, 30, 18, 20],
        ],
    },
    UnslothGguf {
        label: "UD-IQ4_XS",
        file_type: 30,
        token_embd: 8,
        output: 14,
        layers: [
            [8, 8, 8, 8, 8, 30, 8, 0, 0, 40, 40],
            [8, 8, 8, 8, 8, 30, 14, 30, 30, 40, 40],
            [8, 8, 8, 8, 8, 30, 8, 0, 0, 40, 40],
            [8, 8, 8, 8, 8, 30, 8, 30, 30, 40, 40],
            [14, 14, 8, 8, 14, 30, 8, 0, 0, 13, 6],
            [14, 14, 8, 8, 14, 30, 14, 30, 30, 23, 20],
        ],
    },
    UnslothGguf {
        label: "UD-Q2_K_XL",
        file_type: 10,
        token_embd: 23,
        output: 12,
        layers: [
            [14, 8, 8, 8, 14, 30, 8, 0, 0, 19, 42],
            [14, 8, 8, 8, 8, 30, 14, 30, 30, 16, 40],
            [8, 8, 8, 8, 8, 30, 8, 0, 0, 22, 40],
            [8, 8, 8, 8, 8, 30, 8, 30, 30, 22, 40],
            [18, 12, 14, 13, 12, 30, 13, 0, 0, 22, 39],
            [12, 13, 13, 13, 12, 30, 12, 30, 30, 22, 42],
        ],
    },
    UnslothGguf {
        label: "UD-Q3_K_XL",
        file_type: 12,
        token_embd: 13,
        output: 13,
        layers: [
            [14, 8, 8, 8, 8, 30, 8, 0, 0, 17, 40],
            [8, 8, 8, 8, 8, 30, 14, 30, 30, 40, 40],
            [8, 8, 8, 8, 8, 30, 8, 0, 0, 40, 40],
            [8, 8, 8, 8, 8, 30, 8, 30, 30, 40, 40],
            [13, 13, 8, 14, 13, 30, 14, 0, 0, 21, 20],
            [14, 14, 14, 14, 14, 30, 13, 30, 30, 18, 20],
        ],
    },
    UnslothGguf {
        label: "UD-Q4_K_M",
        file_type: 15,
        token_embd: 8,
        output: 8,
        layers: [
            [8, 8, 8, 8, 8, 30, 8, 0, 0, 40, 40],
            [8, 8, 8, 8, 8, 30, 8, 30, 30, 40, 40],
            [8, 8, 8, 8, 8, 30, 8, 0, 0, 40, 40],
            [8, 8, 8, 8, 8, 30, 8, 30, 30, 40, 40],
            [8, 8, 8, 8, 8, 30, 8, 0, 0, 13, 8],
            [8, 8, 8, 8, 8, 30, 8, 30, 30, 13, 8],
        ],
    },
    UnslothGguf {
        label: "UD-Q4_K_XL",
        file_type: 7,
        token_embd: 8,
        output: 8,
        layers: [
            [8, 8, 8, 8, 8, 30, 8, 0, 0, 40, 40],
            [8, 8, 8, 8, 8, 30, 8, 30, 30, 40, 40],
            [8, 8, 8, 8, 8, 30, 8, 0, 0, 40, 40],
            [8, 8, 8, 8, 8, 30, 8, 30, 30, 40, 40],
            [8, 8, 8, 8, 8, 30, 8, 0, 0, 8, 8],
            [8, 8, 8, 8, 8, 30, 8, 30, 30, 8, 8],
        ],
    },
    UnslothGguf {
        label: "UD-Q8_K_XL",
        file_type: 32,
        token_embd: 30,
        output: 30,
        layers: [
            [30, 30, 30, 30, 30, 30, 30, 0, 0, 40, 40],
            [30, 30, 30, 30, 30, 30, 30, 30, 30, 40, 40],
            [30, 30, 30, 30, 30, 30, 30, 0, 0, 40, 40],
            [30, 30, 30, 30, 30, 30, 30, 30, 30, 40, 40],
            [30, 30, 30, 30, 30, 30, 30, 0, 0, 30, 30],
            [30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30],
        ],
    },
];

pub(super) fn mini_gguf(root: &Path, encoding: Encoding, projector: GgmlType) -> Result<Fixture> {
    use oi_kit_inference_architectures::inkling2_loop::{gguf_projector_plan, gguf_target_plan};
    use oi_kit_inference_gguf::MetadataArray;
    use V::Uint32 as U;

    let published = match encoding {
        Encoding::Inkling2Unsloth(published) => Some(published),
        _ => None,
    };
    let width = if published.is_some() { 256 } else { 64 };
    let (main_type, file_type) = match encoding {
        Encoding::GgufBf16 => (GgmlType::Bf16, 32),
        Encoding::Q8 => (GgmlType::Q8_0, 7),
        Encoding::Inkling2Iq4Nl => (GgmlType::IQ4NL, 25),
        Encoding::Inkling2NvFp4 => (GgmlType::NvFp4, 39),
        Encoding::Inkling2Unsloth(profile) => (GgmlType::F32, profile.file_type),
        _ => bail!("unexpected Inkling 2 GGUF profile"),
    };
    let tokens = vocabulary();
    let mut metadata = BTreeMap::from([
        (
            "general.architecture".into(),
            V::String("inkling2_loop".into()),
        ),
        ("general.file_type".into(), U(file_type)),
        ("tokenizer.ggml.model".into(), V::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), V::String("llama-bpe".into())),
        (
            "tokenizer.ggml.tokens".into(),
            V::Array(MetadataArray::String(tokens.into_iter().collect())),
        ),
        (
            "tokenizer.ggml.merges".into(),
            V::Array(MetadataArray::String([].into())),
        ),
        ("tokenizer.ggml.bos_token_id".into(), U(1)),
        ("tokenizer.ggml.eos_token_id".into(), U(2)),
        (
            "tokenizer.chat_template".into(),
            V::String("{{ messages[0].content }}".into()),
        ),
        ("inkling2_loop.loop.varying".into(), V::Bool(false)),
        (
            "inkling2_loop.attention.sliding_window_pattern".into(),
            V::Array(MetadataArray::Bool(
                [true, false, true, false, published.is_some(), false].into(),
            )),
        ),
    ]);
    for (name, value) in [
        ("context_length", 128),
        ("embedding_length", width),
        ("vocab_size", 64),
        ("vocab_size_unpadded", 63),
        ("block_count", 6),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", width / 4),
        ("attention.key_length_swa", width / 4),
        ("attention.value_length", width / 4),
        ("attention.value_length_swa", width / 4),
        ("attention.relative_length", 8),
        ("attention.relative_extent", 16),
        ("attention.log_scale_floor", 8),
        ("attention.sliding_window", 4),
        ("shortconv.l_cache", 4),
        ("attn_res.block_size", 2),
        ("expert_count", 4),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", width),
        ("loop.start", 2),
        ("loop.end", 4),
        ("loop.count", 3),
        ("loop.gate_rank", 8),
    ] {
        metadata.insert(format!("inkling2_loop.{name}"), U(value));
    }
    for (name, value) in [
        ("final_logit_softcapping", 30.0),
        ("attention.qk_clip", 22.627417),
        ("attention.relative_clip", 8.0),
        ("attention.log_scale_alpha", 0.1),
        ("attention.layer_norm_rms_epsilon", 1e-6),
        ("activation.situ_beta", 4.0),
        ("activation.situ_linear_beta", 25.0),
        ("expert_weights_scale", 8.0),
    ] {
        metadata.insert(format!("inkling2_loop.{name}"), V::Float32(value));
    }
    let mut schema = gguf_target_plan(&metadata)?;
    let checkpoint = root.join("inkling2.gguf");
    let nvfp4_bank = |name: &str| {
        (name.ends_with(".ffn_gate_up_exps.weight") || name.ends_with(".ffn_down_exps.weight"))
            && (0..4).any(|layer| name.starts_with(&format!("blk.{layer}.")))
    };
    if main_type == GgmlType::NvFp4 || published.is_some() {
        use oi_kit_inference_checkpoint::schema::{GgufTensorConstraint, GgufTypeConstraint};
        let scales = schema
            .common_tensors
            .iter()
            .filter(|tensor| nvfp4_bank(&tensor.key))
            .map(|tensor| {
                GgufTensorConstraint::required(
                    format!("{}.scale", tensor.key.trim_end_matches(".weight")),
                    [tensor.shape[0]],
                    GgufTypeConstraint::Exact(GgmlType::F32),
                )
            })
            .collect::<Vec<_>>();
        schema.common_tensors.extend(scales);
    }
    let encode = |tensor: &oi_kit_inference_checkpoint::schema::GgufTensorConstraint| {
        if let Some(profile) = published {
            return profile.tensor_type(&tensor.key).unwrap_or(GgmlType::F32);
        }
        if main_type == GgmlType::NvFp4 {
            return if nvfp4_bank(&tensor.key) {
                GgmlType::NvFp4
            } else if tensor.encoding.accepts(GgmlType::Q8_0) {
                GgmlType::Q8_0
            } else {
                GgmlType::F32
            };
        }
        if main_type == GgmlType::IQ4NL && !tensor.encoding.accepts(main_type) {
            if tensor.encoding.accepts(GgmlType::Q8_0) {
                GgmlType::Q8_0
            } else {
                GgmlType::F32
            }
        } else {
            main_type
        }
    };
    write_schema_gguf_with_values(&checkpoint, None, &metadata, &schema, encode, |tensor| {
        // Stable score margins make cached/full-prefix comparison sensitive
        // to parameter binding while keeping routes away from numeric ties.
        (published.is_some() && tensor.key.ends_with(".exp_probs_b.bias")).then(|| {
            (0..tensor.shape[0])
                .map(|expert| 0.125 * expert as f32)
                .collect()
        })
    })?;

    let mut metadata = BTreeMap::from([
        ("general.architecture".into(), V::String("clip".into())),
        (
            "clip.vision.projector_type".into(),
            V::String("inkling2v".into()),
        ),
        ("clip.has_vision_encoder".into(), V::Bool(true)),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            V::Float32(1e-5),
        ),
        (
            "clip.vision.image_mean".into(),
            V::Array(MetadataArray::Float32([0.5; 3].into())),
        ),
        (
            "clip.vision.image_std".into(),
            V::Array(MetadataArray::Float32([0.5; 3].into())),
        ),
    ]);
    for (name, value) in [
        ("embedding_length", 32),
        ("feed_forward_length", 128),
        ("block_count", 1),
        ("attention.head_count", 4),
        ("patch_size", 2),
        ("image_size", 8),
        ("spatial_merge_size", 2),
        ("projection_dim", width),
    ] {
        metadata.insert(format!("clip.vision.{name}"), U(value));
    }
    let schema = gguf_projector_plan(&metadata, width as usize)?;
    write_schema_gguf(
        &root.join("mmproj-inkling2.gguf"),
        &metadata,
        &schema,
        |_| projector,
    )?;
    let reference_checkpoint = if main_type == GgmlType::NvFp4 || published.is_some() {
        let output = root.join("inkling2-dense-experts.gguf");
        inline_expert_scales(&checkpoint, &output)?;
        output
    } else {
        checkpoint.clone()
    };
    Ok(Fixture {
        checkpoint,
        reference_checkpoint,
        format: ArtifactFormat::Gguf,
        encoding,
        family: "inkling2_loop",
        vocabulary: 63,
        shards: 1,
    })
}

fn inline_expert_scales(input: &Path, output: &Path) -> Result<()> {
    use anyhow::ensure;
    use oi_kit_inference_gguf::{
        Checkpoint, ConvertedTensor, QuantizedTensorRepresentation, TensorInput, Writer,
    };
    let checkpoint = Checkpoint::open(input)?;
    let tensors = checkpoint
        .tensors()
        .map(|tensor| tensor.descriptor())
        .collect::<Vec<_>>();
    let scaled = tensors
        .iter()
        .filter_map(|tensor| tensor.name.strip_suffix("_exps.scale"))
        .map(|tensor| format!("{tensor}_exps.weight"))
        .collect::<std::collections::BTreeSet<_>>();
    let quantized = checkpoint
        .tensors()
        .map(|tensor| tensor.descriptor())
        .filter(|tensor| scaled.contains(&tensor.name))
        .map(|tensor| tensor.name.clone())
        .collect::<Vec<_>>();
    let checkpoint = checkpoint
        .into_tensor_representation(quantized, QuantizedTensorRepresentation::DecodedF32)?;
    let mut reader = checkpoint.materializer();
    let mut payloads = Vec::new();
    for tensor in checkpoint.tensors().map(|tensor| tensor.descriptor()) {
        let name = tensor.name.as_str();
        if name.ends_with("_exps.scale") {
            continue;
        }
        let (dtype, data) = if scaled.contains(name) {
            let scale =
                reader.raw_tensor(&format!("{}.scale", name.trim_end_matches(".weight")))?;
            let ConvertedTensor::Dense(mut dense) = reader.converted_tensor(name)?.into_converted()
            else {
                bail!("expected a dense reference for {name}");
            };
            let member_bytes = (tensor.dimensions[0] * tensor.dimensions[1]) as usize * 4;
            ensure!(dense.data.len() / member_bytes * 4 == scale.data().len());
            for (member, factor) in dense
                .data
                .chunks_exact_mut(member_bytes)
                .zip(scale.data().as_chunks::<4>().0)
            {
                let factor = f32::from_le_bytes(*factor);
                for value in member.as_chunks_mut::<4>().0 {
                    *value = (f32::from_le_bytes(*value) * factor).to_le_bytes();
                }
            }
            (GgmlType::F32, dense.data)
        } else {
            (tensor.ggml_type, reader.raw_tensor(name)?.into_data())
        };
        payloads.push((name, tensor.dimensions.as_slice(), dtype, data));
    }
    let tensors = payloads
        .iter()
        .map(|(name, dimensions, dtype, data)| TensorInput {
            name,
            dimensions,
            ggml_type: *dtype,
            data,
        })
        .collect::<Vec<_>>();
    Writer::default().write(fs::File::create(output)?, checkpoint.metadata(), &tensors)?;
    Ok(())
}

pub(super) fn legacy_mini_gguf(root: &Path, profile: UnslothGguf) -> Result<Fixture> {
    use oi_kit_inference_gguf::{Checkpoint, MetadataArray, TensorInput, Writer};

    let mainline = mini_gguf(root, Encoding::Inkling2Unsloth(profile), GgmlType::F16)?;
    let source = Checkpoint::open(&mainline.checkpoint)?;
    let mut metadata: BTreeMap<String, V> = source
        .metadata()
        .iter()
        .map(|(key, value)| {
            let key = key.strip_prefix("inkling2_loop.").map_or_else(
                || key.clone(),
                |name| {
                    let name = match name {
                        "loop.start" => "loop.core_start",
                        "loop.end" => "loop.core_end",
                        "loop.count" => "num_loops",
                        other => other,
                    };
                    format!("inkling2.{name}")
                },
            );
            (key, value.clone())
        })
        .collect();
    // The compact target visits each of its two core blocks three times.
    let visits = [0, 1, 2, 3, 2, 3, 2, 3, 4, 5];
    let sliding = metadata
        .get("inkling2.attention.sliding_window_pattern")
        .and_then(V::as_array)
        .context("missing generated sliding-window pattern")?;
    let MetadataArray::Bool(sliding) = sliding else {
        bail!("invalid generated sliding-window pattern");
    };
    let visit_sliding = visits.map(|layer| sliding[layer]);
    metadata.insert("general.architecture".into(), V::String("inkling2".into()));
    metadata.insert(
        "inkling2.block_count".into(),
        V::Uint32(visits.len() as u32),
    );
    metadata.remove("inkling2.loop.varying");
    metadata.insert(
        "inkling2.attention.sliding_window_pattern".into(),
        V::Array(MetadataArray::Bool(visit_sliding.into())),
    );
    for key in [
        "inkling2.attention.head_count",
        "inkling2.attention.head_count_kv",
    ] {
        let heads = metadata[key]
            .as_i64()
            .context("missing generated head count")?;
        metadata.insert(
            key.into(),
            V::Array(MetadataArray::Uint32([u32::try_from(heads)?; 10].into())),
        );
    }

    let mut reader = source.materializer();
    let mut tensors = Vec::new();
    let mut messages = BTreeMap::new();
    for descriptor in source.tensors().map(|tensor| tensor.descriptor()) {
        let name = &descriptor.name;
        let data = reader.raw_tensor(name)?.into_data();
        if name.ends_with(".loop_msg_query.weight") {
            ensure!(descriptor.ggml_type == GgmlType::F32);
            messages.insert(name.clone(), (descriptor.dimensions[0], data));
            continue;
        }
        let name = name
            .replace(".loop_q_ctrl_", ".loop_attn_")
            .replace(".loop_ffn_ctrl_", ".loop_mlp_")
            .replace(".loop_k_ctrl_", ".loop_k_")
            .replace(".loop_v_ctrl_", ".loop_v_");
        tensors.push((
            name,
            descriptor.dimensions.clone(),
            descriptor.ggml_type,
            data,
        ));
    }
    let width = messages
        .values()
        .next()
        .context("missing loop query rows")?
        .0;
    let row_bytes = usize::try_from(width)? * 4;
    let mut q_ffn = Vec::new();
    let mut k_v = Vec::new();
    for (columns, rows) in messages.values() {
        ensure!(*columns == width && rows.len() == 4 * row_bytes);
        q_ffn.extend_from_slice(&rows[..row_bytes]);
        q_ffn.extend_from_slice(&rows[3 * row_bytes..]);
        k_v.extend_from_slice(&rows[row_bytes..3 * row_bytes]);
    }
    for (name, data) in [
        ("loop_res_query.weight", q_ffn),
        ("loop_kv_res_query.weight", k_v),
    ] {
        tensors.push((
            name.into(),
            vec![width, (2 * messages.len()) as u64],
            GgmlType::F32,
            data,
        ));
    }
    let inputs = tensors
        .iter()
        .map(|(name, dimensions, ggml_type, data)| TensorInput {
            name,
            dimensions,
            ggml_type: *ggml_type,
            data,
        })
        .collect::<Vec<_>>();
    let directory = root.join("legacy");
    fs::create_dir(&directory)?;
    let checkpoint = directory.join("inkling2.gguf");
    Writer::default().write(fs::File::create(&checkpoint)?, &metadata, &inputs)?;
    fs::copy(
        root.join("mmproj-inkling2.gguf"),
        directory.join("mmproj-inkling2.gguf"),
    )?;
    // The mainline file retains the same encoded weights and scales. The
    // shared cached/full-prefix comparison exercises the legacy bindings.
    Ok(Fixture {
        checkpoint,
        reference_checkpoint: mainline.checkpoint,
        ..mainline
    })
}

fn oq_weights(
    config: &mut serde_json::Value,
    weights: Vec<SafeTensor>,
    default_bits: i32,
) -> Result<Vec<SafeTensor>> {
    use oi_kit_inference_checkpoint::{
        recipe::RecipeDtype, word_quantization, AffineQuantization, WeightQuantization,
    };
    let mut policy = json!({"bits": default_bits, "group_size": 64, "mode": "affine"});
    let mut result = Vec::new();
    let mut tensor_index = 0;
    let mut add =
        |name: &str, shape: &[usize], bits: Option<i32>, f32_storage: bool| -> Result<()> {
            let mut values = dense_values(name, shape, 64, tensor_index);
            tensor_index += 1;
            if let Some(bits) = bits {
                let (&input, output) = shape.split_last().context("missing affine input width")?;
                if name == "lm_head" {
                    // Give each token a distinct hidden channel in the square readout.
                    // Adding the identity before packing separates greedy scores that
                    // can otherwise round to the same BF16 value across prefill shapes.
                    for (token, row) in values.chunks_exact_mut(input).enumerate() {
                        row[token] += 1.0;
                    }
                }
                let format = WeightQuantization::Affine(AffineQuantization::new(64, bits)?);
                let geometry = format.packed_word_geometry(input)?;
                let suffixes = [
                    ("weight", geometry.word_columns(), Dtype::U32),
                    ("scales", geometry.group_columns(), Dtype::BF16),
                    ("biases", geometry.group_columns(), Dtype::BF16),
                ];
                let packed = word_quantization::encode(
                    output.iter().product(),
                    input,
                    format,
                    RecipeDtype::BF16,
                    |i| values[i],
                )?;
                for ((suffix, columns, dtype), tensor) in suffixes.into_iter().zip(packed) {
                    let mut shape = output.to_vec();
                    shape.push(columns);
                    result.push(SafeTensor {
                        name: format!("{name}.{suffix}"),
                        shape,
                        dtype,
                        bytes: tensor.bytes,
                    });
                }
                if bits != default_bits {
                    policy[name] = json!({"bits": bits, "group_size": 64, "mode": "affine"});
                }
            } else {
                let (dtype, bytes) = if f32_storage {
                    (
                        Dtype::F32,
                        values.into_iter().flat_map(f32::to_le_bytes).collect(),
                    )
                } else {
                    (
                        Dtype::BF16,
                        values
                            .into_iter()
                            .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                            .collect(),
                    )
                };
                result.push(SafeTensor {
                    name: name.into(),
                    shape: shape.to_vec(),
                    dtype,
                    bytes,
                });
            }
            Ok(())
        };

    add("model.embed", &[64, 64], Some(8), false)?;
    add(
        "lm_head",
        &[64, 64],
        Some(if default_bits == 3 { 6 } else { 8 }),
        false,
    )?;
    add("model.embed_norm.weight", &[64], None, false)?;
    add("model.norm.weight", &[64], None, false)?;
    add("model.final_input.query", &[1, 64], None, true)?;
    for layer in 0..6 {
        let name = |leaf: &str| format!("model.layers.{layer}.{leaf}");
        let local = [0, 2].contains(&layer);
        if local {
            add(&name("attn.in_proj"), &[228, 64], Some(8), false)?;
            for slot in ["attn.k_conv", "attn.v_conv"] {
                add(&name(slot), &[32, 4], None, false)?;
            }
            add(&name("attn_norm.weight"), &[64], None, false)?;
        } else {
            add(&name("attn.q_proj"), &[164, 64], Some(8), false)?;
            for slot in ["attn.k_proj", "attn.v_proj"] {
                add(&name(slot), &[40, 64], Some(8), false)?;
            }
            for slot in ["attn.k_static", "attn.v_static"] {
                add(&name(slot), &[4, 32], None, false)?;
            }
            for slot in [
                "q_input_norm.weight",
                "k_input_norm.weight",
                "v_input_norm.weight",
            ] {
                add(&name(slot), &[64], None, false)?;
            }
        }
        add(&name("attn.o_proj"), &[64, 64], Some(8), false)?;
        add(&name("attn.q_scale"), &[4, 16], None, false)?;
        add(&name("attn.r_scale"), &[4, 8], None, false)?;
        add(
            &name("attn.rel_proj"),
            &[8, if local { 4 } else { 16 }],
            None,
            false,
        )?;
        add(&name("attn_conv"), &[64, 4], None, false)?;
        add(&name("mlp_conv"), &[64, 4], None, false)?;
        add(&name("mlp_norm.weight"), &[64], None, false)?;
        add(&name("mlp.router_weight"), &[4, 64], None, true)?;
        add(&name("mlp.router_bias"), &[4], None, true)?;
        if layer > 0 {
            add(
                &name("attn_input.query"),
                &[if local { 1 } else { 3 }, 64],
                None,
                true,
            )?;
        }
        add(&name("mlp_input.query"), &[1, 64], None, true)?;
        if (2..4).contains(&layer) {
            add(&name("loop_down"), &[4, 2, 64, 8], None, true)?;
            add(&name("loop_gain_forget"), &[4, 8, 128], None, true)?;
            add(&name("loop_message.query"), &[4, 64], None, true)?;
        }
        if default_bits == 4 && layer < 5 {
            continue;
        }
        let bits = if default_bits == 2 && layer % 2 == 1 {
            3
        } else {
            default_bits
        };
        add(&name("mlp.experts.w13"), &[4, 128, 64], Some(bits), false)?;
        add(&name("mlp.experts.w2"), &[4, 64, 64], Some(bits), false)?;
    }
    if default_bits == 4 {
        for layer in 0..5 {
            for (slot, rows) in [("w13", 128), ("w2", 64)] {
                let module = format!("model.layers.{layer}.mlp.experts.{slot}");
                policy[&module] = json!({"bits": 4, "group_size": 16, "mode": "nvfp4"});
                result.extend([
                    SafeTensor {
                        name: format!("{module}.weight"),
                        shape: vec![4, rows, 8],
                        dtype: Dtype::U32,
                        bytes: (0..4 * rows * 32)
                            .map(|i| [0x12, 0x94, 0x3a, 0x28][(i + layer) % 4])
                            .collect(),
                    },
                    SafeTensor {
                        name: format!("{module}.scales"),
                        shape: vec![4, rows, 4],
                        dtype: Dtype::U8,
                        bytes: vec![0x38; 4 * rows * 4],
                    },
                    SafeTensor {
                        name: format!("{module}.global_scale"),
                        shape: vec![4],
                        dtype: Dtype::F32,
                        bytes: [56.0f32, 63.0, 70.0, 77.0]
                            .into_iter()
                            .flat_map(f32::to_le_bytes)
                            .collect(),
                    },
                ]);
            }
        }
    }
    result.extend(weights.into_iter().filter_map(|mut tensor| {
        let name = tensor.name.strip_prefix("model.visual.")?;
        tensor.name = format!("vision_tower.{name}");
        Some(tensor)
    }));
    config["quantization"] = policy.clone();
    config["quantization_config"] = policy;
    Ok(result)
}

fn split_mlx_weights(
    config: &mut serde_json::Value,
    weights: Vec<SafeTensor>,
    optiq: bool,
) -> Result<Vec<SafeTensor>> {
    const ROOT: &str = "model.language_model.";
    let mut policy = if optiq {
        json!({"bits": 4, "group_size": 16, "mode": "nvfp4"})
    } else {
        json!({"bits": 4, "group_size": 64, "mode": "affine"})
    };
    let mut output = Vec::new();
    let mut pack = |key: &str, module: &str, high_precision: bool| -> Result<()> {
        let bits = if optiq && high_precision { 8 } else { 4 };
        policy[module] = json!({"bits": bits, "group_size": 64, "mode": "affine"});
        output.extend(pack_vocabulary(&weights, key, module, bits)?);
        Ok(())
    };
    pack(
        "model.llm.embed.weight",
        "model.language_model.embed_tokens",
        true,
    )?;
    pack("model.llm.unembed.weight", "lm_head", false)?;
    for layer in 0..6 {
        let packed = [
            ("attn.wq_du.weight", "q_proj", true),
            ("attn.wk_dv.weight", "k_proj", true),
            ("attn.wv_dv.weight", "v_proj", false),
            ("attn.wo_ud.weight", "o_proj", true),
            ("attn.wr_du.weight", "r_proj", false),
            ("attn.attn_sink_proj.weight", "sink_proj", true),
            ("attn.gate_attn.weight", "gate_proj", false),
            ("attn.k_sconv.weight_proj", "k_sconv.weight_proj", true),
            ("attn.v_sconv.weight_proj", "v_sconv.weight_proj", true),
        ];
        for (old, new, high_precision) in packed {
            let key = format!("model.llm.layers.{layer}.{old}");
            if weights.iter().any(|tensor| tensor.name == key) {
                pack(
                    &key,
                    &format!("{ROOT}layers.{layer}.self_attn.{new}"),
                    high_precision,
                )?;
            }
        }
    }
    for layer in 0..6 {
        let nvfp4 = layer < 4;
        for (slot, rows) in [("gate_up_proj", 128), ("down_proj", 64)] {
            let module = format!("{ROOT}layers.{layer}.mlp.experts.{slot}");
            let words = if nvfp4 { 8 } else { 16 };
            let blocks = if nvfp4 { 4 } else { 2 };
            let codes = if nvfp4 {
                [0x12, 0x94, 0x3a, 0x28]
            } else {
                [0x34, 0xb0, 0x28, 0x30]
            };
            output.extend([
                SafeTensor {
                    name: format!("{module}.weight"),
                    shape: vec![4, rows, words],
                    dtype: Dtype::U32,
                    bytes: (0..4 * rows * words * 4)
                        .map(|i| codes[(i + layer) % codes.len()])
                        .collect(),
                },
                SafeTensor {
                    name: format!("{module}.scales"),
                    shape: vec![4, rows, blocks],
                    dtype: Dtype::U8,
                    bytes: vec![if nvfp4 { 0x38 } else { 122 }; 4 * rows * blocks],
                },
            ]);
            if nvfp4 {
                output.push(SafeTensor {
                    name: format!("{module}.global_scale"),
                    shape: vec![4],
                    dtype: Dtype::F32,
                    bytes: [56.0f32, 63.0, 70.0, 77.0]
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect(),
                });
            }
        }
    }

    let queries = |name| {
        weights
            .iter()
            .find(|tensor| tensor.name == name)
            .context("missing generated loop query")
    };
    let q = queries("model.llm.middle_cycle_cross_pass_queries")?;
    let kv = queries("model.llm.middle_cycle_cross_pass_kv_queries")?;
    let mut messages = Vec::new();
    for index in 0..2 {
        let lo = index * 2 * 64 * 4;
        let mid = lo + 64 * 4;
        let hi = mid + 64 * 4;
        messages.extend_from_slice(&q.bytes[lo..mid]);
        messages.extend_from_slice(&kv.bytes[lo..hi]);
        messages.extend_from_slice(&q.bytes[mid..hi]);
    }
    output.push(SafeTensor {
        name: format!("{ROOT}message_input.query"),
        shape: vec![2, 4, 64],
        dtype: Dtype::F32,
        bytes: messages,
    });
    for mut tensor in weights {
        if let Some(name) = tensor.name.strip_prefix("model.visual.") {
            tensor.name = split_vision_name(name)?;
            output.push(tensor);
            continue;
        }
        let Some(name) = tensor.name.strip_prefix("model.llm.") else {
            continue;
        };
        let mapped = match name {
            "embed_norm.weight" | "norm.weight" => format!("{ROOT}{name}"),
            "attn_res.output_query" => format!("{ROOT}final_input.query"),
            _ if name.starts_with("attn_res.attn_queries.") => {
                let index = name
                    .rsplit('.')
                    .next()
                    .context("missing attention query index")?
                    .parse::<usize>()?
                    + 1;
                format!("{ROOT}layers.{index}.attention_input.query")
            }
            _ if name.starts_with("attn_res.mlp_queries.") => {
                let index = name.rsplit('.').next().context("missing FFN query index")?;
                format!("{ROOT}layers.{index}.mlp_input.query")
            }
            _ => {
                let Some((layer, leaf)) = name
                    .strip_prefix("layers.")
                    .and_then(|rest| rest.split_once('.'))
                else {
                    continue;
                };
                let leaf = match leaf {
                    "attn.q_l2_clip.scale" => "self_attn.q_l2_clip.scale",
                    "attn.rel_l2_clip.scale" => "self_attn.rel_l2_clip.scale",
                    "attn.rel_logits_proj.proj" => "self_attn.rel_logits_proj.proj",
                    "attn.k_sconv.static_w" => "self_attn.k_sconv.static_weight",
                    "attn.v_sconv.static_w" => "self_attn.v_sconv.static_weight",
                    "attn.k_sconv.weight" => "self_attn.k_sconv.conv1d.weight",
                    "attn.v_sconv.weight" => "self_attn.v_sconv.conv1d.weight",
                    "attn_sconv.weight" => "post_attention_convolution.conv1d.weight",
                    "mlp_sconv.weight" => "post_mlp_convolution.conv1d.weight",
                    "attn_norm.weight" => "input_layernorm.weight",
                    "q_input_norm.weight" => "q_input_layernorm.weight",
                    "k_input_norm.weight" => "k_input_layernorm.weight",
                    "v_input_norm.weight" => "v_input_layernorm.weight",
                    "mlp_norm.weight" => "post_attention_layernorm.weight",
                    "mlp.gate.weight" => "mlp.gate.weight",
                    "mlp.gate.bias" => "mlp.gate.e_score_correction_bias",
                    _ if leaf.starts_with("controllers.") => {
                        let (gate, projection) = leaf["controllers.".len()..]
                            .split_once('.')
                            .context("invalid controller")?;
                        let gate = if gate == "attn" { "q" } else { gate };
                        let projection = match projection {
                            "down_weight" => "down_proj",
                            "gain_weight" => "message_gate_proj",
                            "forget_weight" => "forget_gate_proj",
                            _ => bail!("invalid controller projection"),
                        };
                        tensor.name =
                            format!("{ROOT}layers.{layer}.{gate}_message_gate.{projection}.weight");
                        if projection != "down_proj" {
                            tensor.dtype = Dtype::F32;
                            tensor.bytes = tensor
                                .bytes
                                .chunks_exact(2)
                                .flat_map(|x| {
                                    bf16::from_le_bytes([x[0], x[1]]).to_f32().to_le_bytes()
                                })
                                .collect();
                        }
                        output.push(tensor);
                        continue;
                    }
                    _ => continue,
                };
                if leaf.ends_with("conv1d.weight") {
                    tensor.shape.swap(1, 2);
                }
                format!("{ROOT}layers.{layer}.{leaf}")
            }
        };
        tensor.name = mapped;
        output.push(tensor);
    }
    config["quantization"] = policy.clone();
    config["quantization_config"] = policy;
    Ok(output)
}

fn split_vision_name(name: &str) -> Result<String> {
    let converted = if let Some(rest) = name.strip_prefix("backbone.layers.") {
        let (index, leaf) = rest.split_once('.').context("invalid vision layer")?;
        let leaf = match leaf {
            "ls_1.gamma" => "lambda_1".into(),
            "ls_2.gamma" => "lambda_2".into(),
            _ => [
                ("ln_1.", "layernorm_before."),
                ("ln_2.", "layernorm_after."),
                ("mlp.c_fc.", "mlp.fc1."),
                ("mlp.c_proj.", "mlp.fc2."),
            ]
            .into_iter()
            .find_map(|(old, new)| {
                leaf.strip_prefix(old)
                    .map(|suffix| format!("{new}{suffix}"))
            })
            .unwrap_or_else(|| leaf.into()),
        };
        format!("layers.{index}.{leaf}")
    } else if let Some(leaf) = name.strip_prefix("backbone.ln_pre.") {
        format!("pre_layernorm.{leaf}")
    } else if let Some(leaf) = name.strip_prefix("proj_in.") {
        format!("merger.linear_1.{leaf}")
    } else if let Some(leaf) = name.strip_prefix("proj_out.") {
        format!("merger.linear_2.{leaf}")
    } else if name == "backbone.embeddings.position_embedding" {
        "embeddings.position_embedding.weight".into()
    } else {
        name.strip_prefix("backbone.")
            .context("invalid vision slot")?
            .to_owned()
    };
    Ok(format!("model.vision_tower.{converted}"))
}
