use super::{Encoding, Fixture};
use anyhow::{bail, Context, Result};
use half::{bf16, f16};
use oi_kit_inference_checkpoint::schema::{GgufCheckpointPlan, GgufTensorConstraint};
use oi_kit_inference_core::ArtifactFormat;
use oi_kit_inference_gguf::{GgmlType, MetadataArray, MetadataValue as V, TensorInput, Writer};
use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
use std::{collections::BTreeMap, fs, path::Path};

const WIDTH: usize = 64;
pub(super) const VOCAB: usize = 64;
const LAYERS: usize = 2;

struct Weight {
    safe: String,
    gguf: String,
    shape: Vec<usize>,
    values: Vec<f32>,
}

fn weights(width: usize, tied: bool, qkv_bias: bool, qk_norm: bool) -> Vec<Weight> {
    let mut weights = Vec::new();
    let mut add = |safe: String, gguf: String, shape: &[usize]| {
        let salt = weights.len();
        let values = dense_values(&safe, shape, width, salt);
        weights.push(Weight {
            safe,
            gguf,
            shape: shape.to_vec(),
            values,
        });
    };
    add(
        "model.embed_tokens.weight".into(),
        "token_embd.weight".into(),
        &[VOCAB, width],
    );
    add(
        "model.norm.weight".into(),
        "output_norm.weight".into(),
        &[width],
    );
    if !tied {
        add(
            "lm_head.weight".into(),
            "output.weight".into(),
            &[VOCAB, width],
        );
    }
    for layer in 0..LAYERS {
        for (safe, gguf, shape) in [
            ("input_layernorm", "attn_norm", vec![width]),
            ("post_attention_layernorm", "ffn_norm", vec![width]),
            ("self_attn.q_proj", "attn_q", vec![width, width]),
            ("self_attn.k_proj", "attn_k", vec![width / 2, width]),
            ("self_attn.v_proj", "attn_v", vec![width / 2, width]),
            ("self_attn.o_proj", "attn_output", vec![width, width]),
            ("mlp.gate_proj", "ffn_gate", vec![2 * width, width]),
            ("mlp.up_proj", "ffn_up", vec![2 * width, width]),
            ("mlp.down_proj", "ffn_down", vec![width, 2 * width]),
        ] {
            add(
                format!("model.layers.{layer}.{safe}.weight"),
                format!("blk.{layer}.{gguf}.weight"),
                &shape,
            );
        }
        if qk_norm {
            for axis in ["q", "k"] {
                add(
                    format!("model.layers.{layer}.self_attn.{axis}_norm.weight"),
                    format!("blk.{layer}.attn_{axis}_norm.weight"),
                    &[width / 4],
                );
            }
        }
        if qkv_bias {
            for (projection, rows) in [
                ("q_proj", width),
                ("k_proj", width / 2),
                ("v_proj", width / 2),
            ] {
                add(
                    format!("model.layers.{layer}.self_attn.{projection}.bias"),
                    String::new(),
                    &[rows],
                );
            }
        }
    }
    weights
}

// Each native process executes one recipe. Select once before constructing
// any companion, so stored equivalents derive from the same real values.
static STRESS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static MATRICES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub(super) fn select_distribution(stress: bool) {
    STRESS.set(stress).expect("one distribution per recipe");
}

pub(super) fn verify_stress() -> Result<()> {
    let count = MATRICES.load(std::sync::atomic::Ordering::Relaxed);
    anyhow::ensure!(count > 0, "recipe generated no stress matrices");
    println!("STRESS_MATRICES {count}");
    Ok(())
}

pub(super) fn dense_values(
    name: &str,
    shape: &[usize],
    width: usize,
    tensor_index: usize,
) -> Vec<f32> {
    iter_dense_values(name, shape, width, tensor_index).collect()
}

pub(super) fn iter_dense_values(
    name: &str,
    shape: &[usize],
    width: usize,
    tensor_index: usize,
) -> impl ExactSizeIterator<Item = f32> {
    let bias = name.ends_with(".bias");
    let vector = shape.len() == 1;
    let embedding = name == "model.embed_tokens.weight";
    // The compact distribution shrinks as 1/width. Exercise residual
    // accumulation with roughly constant projection RMS across widths,
    // a symmetric triangular core and rare, larger coefficients. Keep
    // vector conventions and conversion/rounding in the ordinary writers.
    let stress = !vector && !bias && STRESS.get() == Some(&true);
    let scale = if stress {
        MATRICES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        0.8 / (shape.last().copied().unwrap_or(1).max(1) as f32).sqrt()
    } else {
        0.0
    };
    (0..shape.iter().product()).map(move |index: usize| {
        let word = fixture_pattern(index, tensor_index);
        if stress {
            let tail = if word >> 24 == 0 { 4.0 } else { 1.0 };
            let centered = (word & 255) as f32 + ((word >> 8) & 255) as f32 - 255.0;
            return centered * (scale * tail / 104.5);
        }
        let pattern = (word & 127) as f32;
        let centered = (pattern - 63.5) / 1024.0;
        if bias {
            centered / 2.0
        } else if vector {
            1.0 + centered
        } else if embedding && index % width == index / width {
            0.25 + centered
        } else {
            centered * WIDTH as f32 / width as f32
        }
    })
}

pub(super) fn fixture_pattern(index: usize, tensor_index: usize) -> u32 {
    let seed = (index as u32) ^ ((tensor_index as u32 + 1) << 20);
    let mixed = (seed ^ (seed >> 16)).wrapping_mul(0x7feb_352d);
    let mixed = (mixed ^ (mixed >> 15)).wrapping_mul(0x846c_a68b);
    mixed ^ (mixed >> 16)
}

pub(super) fn mistral_controls(tokens: &mut [String]) {
    for (i, s) in [
        (1, "<s>"),
        (2, "</s>"),
        (10, "[IMG]"),
        (12, "[IMG_BREAK]"),
        (13, "[IMG_END]"),
    ] {
        tokens[i] = s.into();
    }
}

pub(super) fn vocabulary() -> Vec<String> {
    ["<unk>", "<s>", "</s>"]
        .into_iter()
        .map(str::to_owned)
        .chain((0..VOCAB - 3).map(|id| char::from(b'A' + id as u8).to_string()))
        .collect()
}

pub(super) fn safetensors(root: &Path, qwen: bool) -> Result<Fixture> {
    let (family, architecture, rope_base) = if qwen {
        ("qwen2", "Qwen2ForCausalLM", 1_000_000.0)
    } else {
        ("llama", "LlamaForCausalLM", 10_000.0)
    };
    let weights = weights(WIDTH, qwen, qwen, false);
    let config = serde_json::json!({
        "model_type": family, "architectures": [architecture],
        "hidden_size": WIDTH, "intermediate_size": 2 * WIDTH, "num_hidden_layers": LAYERS,
        "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": VOCAB,
        "max_position_embeddings": 128, "rms_norm_eps": 1e-5,
        "tie_word_embeddings": qwen, "bos_token_id": 1, "eos_token_id": 2,
        "rope_theta": rope_base, "use_sliding_window": false
    });
    write_dense_pair(
        root,
        family,
        &config,
        1,
        DenseStorage::Bf16WithF32Reference,
        weights
            .iter()
            .map(|weight| {
                (
                    weight.safe.as_str(),
                    weight.shape.as_slice(),
                    weight.values.as_slice(),
                )
            })
            .collect(),
    )
}

#[derive(Clone, Copy)]
pub(super) enum DenseStorage {
    F32,
    Bf16,
    Bf16WithF32Reference,
    MixedBf16(Encoding),
}

impl DenseStorage {
    pub(super) const fn encoding(self) -> Encoding {
        match self {
            Self::F32 => Encoding::F32,
            Self::Bf16 | Self::Bf16WithF32Reference => Encoding::Bf16,
            Self::MixedBf16(encoding) => encoding,
        }
    }
}

pub(super) fn write_dense_pair(
    root: &Path,
    family: &'static str,
    config: &serde_json::Value,
    shards: usize,
    storage: DenseStorage,
    weights: Vec<(&str, &[usize], &[f32])>,
) -> Result<Fixture> {
    anyhow::ensure!(
        (1..=weights.len()).contains(&shards),
        "invalid fixture shard count"
    );
    let checkpoint = root.join("encoded");
    let encoding = storage.encoding();
    let tensor_bytes = |reference| {
        weights
            .iter()
            .map(|&(name, shape, values)| {
                let source_dtype = if encoding.uses_f32(name) {
                    Dtype::F32
                } else {
                    Dtype::BF16
                };
                let dtype = if reference { Dtype::F32 } else { source_dtype };
                let bytes = match (source_dtype, dtype) {
                    (Dtype::BF16, Dtype::BF16) => values
                        .iter()
                        .copied()
                        .map(bf16::from_f32)
                        .flat_map(bf16::to_le_bytes)
                        .collect(),
                    (Dtype::BF16, Dtype::F32) => values
                        .iter()
                        .copied()
                        .map(bf16::from_f32)
                        .flat_map(|value| value.to_f32().to_le_bytes())
                        .collect(),
                    _ => values
                        .iter()
                        .flat_map(|value| value.to_le_bytes())
                        .collect(),
                };
                SafeTensor {
                    name: name.into(),
                    shape: shape.to_vec(),
                    dtype,
                    bytes,
                }
            })
            .collect::<Vec<_>>()
    };
    write_safetensors(
        &checkpoint,
        config,
        shards,
        shards > 1,
        &tensor_bytes(false),
    )?;
    let reference_checkpoint = if matches!(storage, DenseStorage::Bf16WithF32Reference) {
        let path = root.join("dense");
        write_safetensors(&path, config, shards, shards > 1, &tensor_bytes(true))?;
        path
    } else {
        checkpoint.clone()
    };
    Ok(Fixture {
        checkpoint,
        reference_checkpoint,
        format: ArtifactFormat::SafeTensors,
        encoding,
        family,
        vocabulary: VOCAB,
        shards,
    })
}

pub(super) struct SafeTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
    pub bytes: Vec<u8>,
}

pub(super) fn mlx_fixture_bytes(
    tensor: &oi_kit_inference_checkpoint::schema::SafetensorsTensorConstraint,
    format: oi_kit_inference_checkpoint::WeightQuantization,
    salt: usize,
) -> Option<(Dtype, Vec<u8>)> {
    use oi_kit_inference_checkpoint::{StoredDtype, WeightQuantization};
    match format {
        WeightQuantization::Affine(quantization) => {
            affine_fixture_bytes(tensor, quantization.bits as u32, salt)
        }
        WeightQuantization::MxFp4 | WeightQuantization::MxFp8 | WeightQuantization::NvFp4Block => {
            let count = tensor.shape.iter().product::<usize>();
            if tensor.dtype.accepts(&StoredDtype::U32) {
                let bytes = (0..count * 4)
                    .map(|offset| {
                        let code = (offset as u32 ^ (salt as u32).wrapping_mul(0x9e37_79b9))
                            .wrapping_mul(0x7feb_352d);
                        let code = (code ^ (code >> 16)) as u8;
                        if format == WeightQuantization::MxFp8 {
                            (code & 0x87) | 0x38
                        } else {
                            code
                        }
                    })
                    .collect();
                Some((Dtype::U32, bytes))
            } else if tensor.key.ends_with(".scales") {
                let scale = match format {
                    WeightQuantization::MxFp8 => 123,
                    WeightQuantization::NvFp4Block => 0x08,
                    _ => 121,
                };
                Some((Dtype::U8, vec![scale; count]))
            } else {
                None
            }
        }
        _ => None,
    }
}

pub(super) fn affine_fixture_bytes(
    tensor: &oi_kit_inference_checkpoint::schema::SafetensorsTensorConstraint,
    bits: u32,
    salt: usize,
) -> Option<(Dtype, Vec<u8>)> {
    use oi_kit_inference_checkpoint::StoredDtype;

    let count: usize = tensor.shape.iter().product();
    let levels = (1u32 << bits) - 1;
    // Fully packed checkpoints may have no dense matrices. Exercise the
    // endpoints of every group, keeping the matching affine companions.
    let stress = STRESS.get() == Some(&true);
    if tensor.dtype.accepts(&StoredDtype::U32) {
        if stress {
            MATRICES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let mut words = vec![0u32; count];
        for index in 0..count * 32 / bits as usize {
            let mixed = ((index as u32) ^ (salt as u32).wrapping_mul(0x9e37_79b9))
                .wrapping_mul(0x7feb_352d);
            let code = if stress {
                match index % 32 {
                    0 => 0,
                    1 => levels,
                    _ => fixture_pattern(index, salt) & levels,
                }
            } else {
                (mixed ^ (mixed >> 16)) & levels
            };
            let bit = index * bits as usize;
            let word = bit / 32;
            let shift = bit % 32;
            words[word] |= code << shift;
            if shift + bits as usize > 32 {
                words[word + 1] |= code >> (32 - shift);
            }
        }
        return Some((
            Dtype::U32,
            words.into_iter().flat_map(u32::to_le_bytes).collect(),
        ));
    }
    let amplitude = if stress { 0.25 } else { 0.125 };
    let value = if tensor.key.ends_with(".scales") {
        2.0 * amplitude / levels as f32
    } else if tensor.key.ends_with(".biases") {
        -amplitude
    } else {
        return None;
    };
    Some((
        Dtype::BF16,
        bf16::from_f32(value).to_le_bytes().repeat(count),
    ))
}

pub(super) fn write_safetensors(
    directory: &Path,
    config: &serde_json::Value,
    shards: usize,
    indexed: bool,
    weights: &[SafeTensor],
) -> Result<()> {
    let mut groups = BTreeMap::<String, Vec<&SafeTensor>>::new();
    for (index, weight) in weights.iter().enumerate() {
        let member = if shards == 1 {
            "model.safetensors".to_owned()
        } else {
            format!("model-{:05}-of-{shards:05}.safetensors", index % shards + 1)
        };
        groups.entry(member).or_default().push(weight);
    }
    write_safetensors_groups(directory, config, indexed, groups)
}

pub(super) fn write_safetensors_groups(
    directory: &Path,
    config: &serde_json::Value,
    indexed: bool,
    groups: BTreeMap<String, Vec<&SafeTensor>>,
) -> Result<()> {
    fs::create_dir(directory)?;
    fs::write(directory.join("config.json"), serde_json::to_vec(config)?)?;
    let mut tokens = vocabulary();
    if matches!(
        config["model_type"].as_str(),
        Some("mistral3" | "ministral3" | "llava")
    ) || config["vision_encoder"]["mm_projector_id"] == "patch_merge"
    {
        mistral_controls(&mut tokens);
    }
    write_fixture_tokenizer(directory, tokens)?;

    let mut weight_map = BTreeMap::new();
    for (member, weights) in groups {
        let tensors = weights
            .into_iter()
            .map(|weight| {
                weight_map.insert(weight.name.as_str(), member.clone());
                Ok((
                    weight.name.as_str(),
                    TensorView::new(weight.dtype, weight.shape.clone(), &weight.bytes)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let output = directory.join(member);
        if let Some(parent) = output.parent() {
            fs::create_dir_all(parent)?;
        }
        serialize_to_file(tensors, None, &output)?;
    }
    if indexed {
        let index = serde_json::json!({"weight_map": weight_map});
        fs::write(
            directory.join("model.safetensors.index.json"),
            serde_json::to_vec(&index)?,
        )?;
    }
    Ok(())
}

pub(super) fn write_fixture_tokenizer(directory: &Path, tokens: Vec<String>) -> Result<()> {
    let vocab = tokens
        .into_iter()
        .enumerate()
        .map(|(id, text)| (text, serde_json::Value::from(id)))
        .collect::<serde_json::Map<_, _>>();
    let tokenizer = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": null, "post_processor": null, "decoder": null,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"}
    });
    fs::write(
        directory.join("tokenizer.json"),
        serde_json::to_vec(&tokenizer)?,
    )?;
    Ok(())
}

pub(super) fn affine_safetensors(root: &Path, bits: usize) -> Result<Fixture> {
    let encoding = match bits {
        4 => Encoding::Affine4,
        8 => Encoding::Affine8,
        _ => anyhow::bail!("unsupported affine fixture bit width {bits}"),
    };
    let codes_per_word = u32::BITS as usize / bits;
    let max_code = ((1u32 << bits) - 1) as f32;
    let scale_adjustment = if bits == 4 { 1.0 } else { 1.0 / 16.0 };
    let source = root.join("encoded");
    let dense = root.join("dense");
    let mut config = serde_json::json!({
        "model_type": "llama", "architectures": ["LlamaForCausalLM"],
        "hidden_size": WIDTH, "intermediate_size": 2 * WIDTH, "num_hidden_layers": LAYERS,
        "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": VOCAB,
        "tie_word_embeddings": true, "rope_theta": 500000.0, "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5, "bos_token_id": 1, "eos_token_id": 2
    });
    let mut packed = Vec::new();
    let mut reference = Vec::new();
    for weight in weights(WIDTH, true, false, false) {
        let mut decoded = Vec::new();
        if let [rows, columns] = weight.shape.as_slice() {
            let mut words = Vec::new();
            let mut scales = Vec::new();
            let mut biases = Vec::new();
            for (index, group) in weight.values.chunks_exact(64).enumerate() {
                let scale = if weight.safe == "model.embed_tokens.weight" {
                    1.0 / 32.0
                } else {
                    (1 + index % 2) as f32 / 96.0
                };
                let scale = f16::from_f32(scale * scale_adjustment);
                let bias = f16::from_f32(-0.078125);
                scales.extend(scale.to_le_bytes());
                biases.extend(bias.to_le_bytes());
                for values in group.chunks_exact(codes_per_word) {
                    let mut word = 0u32;
                    for (index, &value) in values.iter().enumerate() {
                        let code = ((value - bias.to_f32()) / scale.to_f32())
                            .round()
                            .clamp(0.0, max_code) as u32;
                        word |= code << (index * bits);
                        decoded
                            .extend((code as f32 * scale.to_f32() + bias.to_f32()).to_le_bytes());
                    }
                    words.extend(word.to_le_bytes());
                }
            }
            let prefix = weight
                .safe
                .strip_suffix(".weight")
                .expect("matrix fixture weight");
            packed.extend([
                SafeTensor {
                    name: weight.safe.clone(),
                    shape: vec![*rows, columns / codes_per_word],
                    dtype: Dtype::U32,
                    bytes: words,
                },
                SafeTensor {
                    name: format!("{prefix}.scales"),
                    shape: vec![*rows, columns / 64],
                    dtype: Dtype::F16,
                    bytes: scales,
                },
                SafeTensor {
                    name: format!("{prefix}.biases"),
                    shape: vec![*rows, columns / 64],
                    dtype: Dtype::F16,
                    bytes: biases,
                },
            ]);
        } else {
            let rounded = weight.values.into_iter().map(f16::from_f32);
            decoded.extend(
                rounded
                    .clone()
                    .flat_map(|value| value.to_f32().to_le_bytes()),
            );
            packed.push(SafeTensor {
                name: weight.safe.clone(),
                shape: weight.shape.clone(),
                dtype: Dtype::F16,
                bytes: rounded.flat_map(f16::to_le_bytes).collect(),
            });
        }
        reference.push(SafeTensor {
            name: weight.safe,
            shape: weight.shape,
            dtype: Dtype::F32,
            bytes: decoded,
        });
    }
    write_safetensors(&dense, &config, 1, true, &reference)?;
    config["quantization"] = serde_json::json!({"group_size": 64, "bits": bits});
    write_safetensors(&source, &config, 1, true, &packed)?;
    Ok(Fixture {
        checkpoint: source,
        reference_checkpoint: dense,
        format: ArtifactFormat::SafeTensors,
        encoding,
        family: "llama",
        vocabulary: VOCAB,
        shards: 1,
    })
}

pub(super) fn gguf(root: &Path, family: &'static str, encoding: Encoding) -> Result<Fixture> {
    gguf_text(root, family, encoding, false)
}

pub(super) fn gguf_text(
    root: &Path,
    family: &'static str,
    encoding: Encoding,
    independent_output: bool,
) -> Result<Fixture> {
    let (width, file_type) = match encoding {
        Encoding::GgufF16 => (WIDTH, 1),
        Encoding::GgufBf16 => (WIDTH, 32),
        Encoding::Q4Zero => (WIDTH, 2),
        Encoding::Q8 => (WIDTH, 7),
        Encoding::Q5Zero => (256, 8),
        Encoding::Q2K => (256, 10),
        Encoding::Q3Km => (256, 12),
        Encoding::Q4Km => (256, 15),
        Encoding::Q5Km => (256, 17),
        Encoding::Q6K => (256, 18),
        _ => anyhow::bail!("expected a packed GGUF encoding"),
    };
    let qwen = family == "qwen3";
    let checkpoint = root.join("model.gguf");
    let reference_checkpoint = root.join("dense.gguf");
    let tied =
        !independent_output && (!qwen || !matches!(encoding, Encoding::Q5Km | Encoding::Q6K));
    let mut weights = weights(width, tied, false, qwen);
    if !qwen {
        weights.push(Weight {
            safe: String::new(),
            gguf: "rope_freqs.weight".into(),
            shape: vec![width / 8],
            values: (0..width / 8)
                .map(|pair| if pair < width / 16 { 1.0 } else { 4.0 })
                .collect(),
        });
    }
    let mut metadata: BTreeMap<String, V> = BTreeMap::from([
        ("general.architecture".into(), V::String(family.into())),
        ("llama.block_count".into(), V::Uint32(LAYERS as u32)),
        ("llama.embedding_length".into(), V::Uint32(width as u32)),
        (
            "llama.feed_forward_length".into(),
            V::Uint32((2 * width) as u32),
        ),
        ("llama.attention.head_count".into(), V::Uint32(4)),
        ("llama.attention.head_count_kv".into(), V::Uint32(2)),
        (
            "llama.attention.layer_norm_rms_epsilon".into(),
            V::Float32(1e-5),
        ),
        ("llama.vocab_size".into(), V::Uint32(VOCAB as u32)),
        ("llama.context_length".into(), V::Uint32(128)),
        (
            "llama.rope.dimension_count".into(),
            V::Uint32((width / 4) as u32),
        ),
        ("llama.rope.freq_base".into(), V::Float32(500000.0)),
        ("tokenizer.ggml.model".into(), V::String("gpt2".into())),
        (
            "tokenizer.ggml.pre".into(),
            V::String(if qwen { "qwen2" } else { "llama-bpe" }.into()),
        ),
        (
            "tokenizer.ggml.tokens".into(),
            V::Array(MetadataArray::String(vocabulary().into_iter().collect())),
        ),
        (
            "tokenizer.ggml.merges".into(),
            V::Array(MetadataArray::String([].into())),
        ),
        ("tokenizer.ggml.bos_token_id".into(), V::Uint32(1)),
        ("tokenizer.ggml.eos_token_id".into(), V::Uint32(2)),
    ]);
    if qwen {
        metadata = metadata
            .into_iter()
            .map(|(key, value)| (key.replace("llama.", "qwen3."), value))
            .collect();
    }
    let payloads: Vec<_> = weights
        .iter()
        .map(|weight| {
            if weight.shape.len() == 1 {
                let bytes: Vec<_> = weight
                    .values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect();
                (GgmlType::F32, bytes.clone(), bytes)
            } else if matches!(encoding, Encoding::GgufF16) {
                let values = weight.values.iter().copied().map(f16::from_f32);
                let packed = values.clone().flat_map(f16::to_le_bytes).collect();
                let dense = values
                    .flat_map(|value| value.to_f32().to_le_bytes())
                    .collect();
                (GgmlType::F16, packed, dense)
            } else if matches!(encoding, Encoding::GgufBf16) {
                let values = weight.values.iter().copied().map(bf16::from_f32);
                let packed = values.clone().flat_map(bf16::to_le_bytes).collect();
                let dense = values
                    .flat_map(|value| value.to_f32().to_le_bytes())
                    .collect();
                (GgmlType::Bf16, packed, dense)
            } else {
                let name = weight.gguf.as_str();
                let first_sensitive =
                    matches!(name, "blk.0.attn_v.weight" | "blk.0.ffn_down.weight");
                let sensitive =
                    name.ends_with(".attn_v.weight") || name.ends_with(".ffn_down.weight");
                // K-quants retain Q6_K embeddings. The two fixture layers cover
                // the observed sensitive and ordinary projection encodings.
                let promoted = first_sensitive || qwen && sensitive;
                let dtype = if matches!(encoding, Encoding::Q8) {
                    GgmlType::Q8_0
                } else if matches!(encoding, Encoding::Q4Zero) {
                    GgmlType::Q4_0
                } else if name == "output.weight"
                    || name == "token_embd.weight" && !(qwen && matches!(encoding, Encoding::Q5Km))
                {
                    GgmlType::Q6K
                } else {
                    match encoding {
                        Encoding::Q2K if name.ends_with(".attn_v.weight") => GgmlType::Q4K,
                        Encoding::Q2K if sensitive || name.ends_with(".attn_output.weight") => {
                            GgmlType::Q3K
                        }
                        Encoding::Q2K => GgmlType::Q2K,
                        Encoding::Q3Km if first_sensitive => GgmlType::Q5K,
                        Encoding::Q3Km if sensitive || name.ends_with(".attn_output.weight") => {
                            GgmlType::Q4K
                        }
                        Encoding::Q3Km => GgmlType::Q3K,
                        Encoding::Q4Km if !promoted => GgmlType::Q4K,
                        Encoding::Q5Km if !promoted => GgmlType::Q5K,
                        Encoding::Q5Zero => GgmlType::Q5_0,
                        _ => GgmlType::Q6K,
                    }
                };
                match dtype {
                    GgmlType::Q4_0 => pack(&weight.values, dtype, q4_zero_block),
                    GgmlType::Q5_0 => pack(&weight.values, dtype, q5_zero_block),
                    GgmlType::Q8_0 => pack(&weight.values, dtype, q8_block),
                    GgmlType::Q2K => pack(&weight.values, dtype, q2k_block),
                    GgmlType::Q3K => pack(&weight.values, dtype, q3k_block),
                    GgmlType::Q4K | GgmlType::Q5K => {
                        pack(&weight.values, dtype, |block, index, packed, dense| {
                            affine_k_block(block, index, packed, dense, dtype == GgmlType::Q5K)
                        })
                    }
                    _ => pack(&weight.values, dtype, q6k_block),
                }
            }
        })
        .collect();
    let dimensions: Vec<Vec<u64>> = weights
        .iter()
        .map(|weight| weight.shape.iter().rev().map(|&axis| axis as u64).collect())
        .collect();
    for (path, encoded) in [(&checkpoint, true), (&reference_checkpoint, false)] {
        metadata.insert(
            "general.file_type".into(),
            V::Uint32(if encoded { file_type } else { 0 }),
        );
        let tensors = weights
            .iter()
            .zip(&dimensions)
            .zip(&payloads)
            .map(
                |((weight, dimensions), (dtype, packed, dense))| TensorInput {
                    name: &weight.gguf,
                    dimensions,
                    ggml_type: if encoded { *dtype } else { GgmlType::F32 },
                    data: if encoded { packed } else { dense },
                },
            )
            .collect::<Vec<_>>();
        Writer::default().write(fs::File::create(path)?, &metadata, &tensors)?;
    }
    Ok(Fixture {
        checkpoint,
        reference_checkpoint,
        format: ArtifactFormat::Gguf,
        encoding,
        family,
        vocabulary: VOCAB,
        shards: 1,
    })
}

// Emit the packed block and the dense values represented by its codes.
// The reference path never uses a production packed-weight decoder.
pub(super) fn pack(
    values: &[f32],
    dtype: GgmlType,
    encode: impl Fn(&[f32], usize, &mut Vec<u8>, &mut Vec<u8>),
) -> (GgmlType, Vec<u8>, Vec<u8>) {
    let (elements, bytes) = dtype.block_and_bytes().expect("fixture block geometry");
    let elements = elements as usize;
    assert_eq!(values.len() % elements, 0);
    let mut packed = Vec::with_capacity(values.len() / elements * bytes as usize);
    let mut dense = Vec::with_capacity(values.len() * 4);
    for (index, block) in values.chunks_exact(elements).enumerate() {
        encode(block, index, &mut packed, &mut dense);
    }
    (dtype, packed, dense)
}

pub(super) fn q8_block(block: &[f32], index: usize, packed: &mut Vec<u8>, dense: &mut Vec<u8>) {
    let scale = f16::from_f32((1 + index % 3) as f32 / 256.0);
    packed.extend(scale.to_le_bytes());
    for &value in block {
        let code = (value / scale.to_f32()).round() as i8;
        packed.push(code as u8);
        dense.extend((f32::from(code) * scale.to_f32()).to_le_bytes());
    }
}

fn q5_zero_block(block: &[f32], index: usize, packed: &mut Vec<u8>, dense: &mut Vec<u8>) {
    let scale = f16::from_f32((1 + index % 3) as f32 / 256.0);
    let mut low = [0; 16];
    let mut high = 0u32;
    for (offset, &value) in block.iter().enumerate() {
        let signed = (value / scale.to_f32()).round().clamp(-16.0, 15.0) as i8;
        let code = (signed + 16) as u8;
        low[offset % 16] |= (code & 15) << (offset / 16 * 4);
        high |= u32::from(code >> 4) << offset;
        dense.extend((f32::from(signed) * scale.to_f32()).to_le_bytes());
    }
    packed.extend(scale.to_le_bytes());
    packed.extend(high.to_le_bytes());
    packed.extend(low);
}

fn q2_zero_block(block: &[f32], index: usize, packed: &mut Vec<u8>, dense: &mut Vec<u8>) {
    let scale = f16::from_f32((1 + index % 3) as f32 / 128.0);
    packed.extend(scale.to_le_bytes());
    for group in block.chunks_exact(4) {
        let mut codes = 0;
        for (index, value) in group.iter().enumerate() {
            let code = (value / scale.to_f32() + 1.0).round().clamp(0.0, 3.0) as u8;
            codes |= code << (index * 2);
            dense.extend(((f32::from(code) - 1.0) * scale.to_f32()).to_le_bytes());
        }
        packed.push(codes);
    }
}

pub(super) fn affine_k_block(
    block: &[f32],
    index: usize,
    packed: &mut Vec<u8>,
    dense: &mut Vec<u8>,
    five_bit: bool,
) {
    let scale = f16::from_f32(if five_bit { 1.0 / 512.0 } else { 1.0 / 256.0 });
    let minimum = f16::from_f32(1.0 / 256.0);
    let scales: [u8; 8] = std::array::from_fn(|group| 1 + ((group + index) % 3) as u8);
    let minima = scales.map(|factor| factor * 5);
    packed.extend(scale.to_le_bytes());
    packed.extend(minimum.to_le_bytes());
    // Each group uses a six-bit scale and minimum. These factors fit in
    // four bits, so the upper bits in the first two groups of bytes are zero.
    packed.extend(&scales[..4]);
    packed.extend(&minima[..4]);
    packed.extend((4..8).map(|group| scales[group] | (minima[group] << 4)));
    let mut codes = [0; 128];
    let mut high = [0; 32];
    let maximum = if five_bit { 31.0 } else { 15.0 };
    for (offset, &value) in block.iter().enumerate() {
        let group = offset / 32;
        let step = scale.to_f32() * f32::from(scales[group]);
        let base = minimum.to_f32() * f32::from(minima[group]);
        let code = ((value + base) / step).round().clamp(0.0, maximum) as u8;
        codes[group / 2 * 32 + offset % 32] |= (code & 15) << (group % 2 * 4);
        high[offset % 32] |= (code >> 4) << group;
        dense.extend((step * f32::from(code) - base).to_le_bytes());
    }
    if five_bit {
        packed.extend(high);
    }
    packed.extend(codes);
}

pub(super) fn q6k_block(block: &[f32], index: usize, packed: &mut Vec<u8>, dense: &mut Vec<u8>) {
    let scale = f16::from_f32(1.0 / 2048.0);
    let scales: [u8; 16] = std::array::from_fn(|group| 9 + ((group + index) % 7) as u8);
    let mut lower = [0; 128];
    let mut upper = [0; 64];
    for (offset, &value) in block.iter().enumerate() {
        let step = scale.to_f32() * f32::from(scales[offset / 16]);
        let signed = (value / step).round().clamp(-32.0, 31.0) as i8;
        let code = (signed + 32) as u8;
        let section = offset / 128;
        let part = offset / 32 % 4;
        let lane = offset % 32;
        lower[section * 64 + (part % 2) * 32 + lane] |= (code & 15) << (part / 2 * 4);
        upper[section * 32 + lane] |= (code >> 4) << (part * 2);
        dense.extend((step * f32::from(signed)).to_le_bytes());
    }
    packed.extend(lower);
    packed.extend(upper);
    packed.extend(scales);
    packed.extend(scale.to_le_bytes());
}

fn q2k_block(block: &[f32], index: usize, packed: &mut Vec<u8>, dense: &mut Vec<u8>) {
    let factor = f16::from_f32(1.0 / 128.0);
    let factors: [u8; 16] = std::array::from_fn(|group| 1 + ((group + index) % 3) as u8);
    packed.extend(factors.map(|value| value | (value << 4)));
    let mut codes = [0; 64];
    for (offset, &value) in block.iter().enumerate() {
        let group = offset / 16;
        let scale = factor.to_f32() * f32::from(factors[group]);
        let code = (value / scale + 1.0).round().clamp(0.0, 3.0) as u8;
        let lane = (group / 8) * 32 + offset % 32;
        codes[lane] |= code << ((group % 8) / 2 * 2);
        dense.extend((scale * (f32::from(code) - 1.0)).to_le_bytes());
    }
    packed.extend(codes);
    packed.extend(factor.to_le_bytes());
    packed.extend(factor.to_le_bytes());
}

fn q3k_block(block: &[f32], index: usize, packed: &mut Vec<u8>, dense: &mut Vec<u8>) {
    let factor = f16::from_f32(1.0 / 256.0);
    let factors: [u8; 16] = std::array::from_fn(|group| 1 + ((group + index) % 5) as u8);
    let mut scales = [0; 12];
    for (group, value) in factors.into_iter().enumerate() {
        let code = value + 32;
        scales[group % 8] |= (code & 15) << ((group / 8) * 4);
        scales[8 + group % 4] |= (code >> 4) << ((group / 4) * 2);
    }
    let mut high = [0; 32];
    let mut codes = [0; 64];
    for (offset, &value) in block.iter().enumerate() {
        let group = offset / 16;
        let scale = factor.to_f32() * f32::from(factors[group]);
        let signed = (value / scale).round().clamp(-4.0, 3.0) as i8;
        let lane = (group / 8) * 32 + offset % 32;
        codes[lane] |= (signed as u8 & 3) << ((group % 8) / 2 * 2);
        high[offset % 32] |= u8::from(signed >= 0) << (group / 2);
        dense.extend((scale * f32::from(signed)).to_le_bytes());
    }
    packed.extend(high);
    packed.extend(codes);
    packed.extend(scales);
    packed.extend(factor.to_le_bytes());
}

pub(super) fn lfm3_gguf(root: &Path, encoding: Encoding) -> Result<Fixture> {
    lfm3_backbone_gguf(root, encoding, false)
}

pub(super) fn lfm3_backbone_gguf(root: &Path, encoding: Encoding, vision: bool) -> Result<Fixture> {
    use oi_kit_inference_architectures::lfm3::{config::model_args_from_config_value, Declaration};
    let (main_type, file_type) = match encoding {
        Encoding::GgufF16 => (GgmlType::F16, 1),
        Encoding::GgufBf16 => (GgmlType::Bf16, 32),
        Encoding::QadQ4Zero => (GgmlType::Q4_0, 2),
        Encoding::Q4Km => (GgmlType::Q4K, 15),
        Encoding::Q5Km => (GgmlType::Q5K, 17),
        Encoding::Q6K => (GgmlType::Q6K, 18),
        Encoding::Q8 | Encoding::Lfm3NvFp4 => (GgmlType::Q8_0, 7),
        _ => anyhow::bail!("unexpected official LFM3 GGUF profile"),
    };
    let width = lfm3_width(encoding);
    let config = lfm3_text_config(width);
    let declaration = Declaration::new(model_args_from_config_value(&config)?)?;
    let plan = oi_kit_inference_architectures::lfm3::gguf_plan(&declaration)
        .map_err(anyhow::Error::msg)?;
    let mut meta = BTreeMap::from([
        ("general.architecture".into(), V::String("lfm3".into())),
        ("general.file_type".into(), V::Uint32(file_type)),
        ("lfm3.block_count".into(), V::Uint32(3)),
        ("lfm3.embedding_length".into(), V::Uint32(width as u32)),
        (
            "lfm3.feed_forward_length".into(),
            V::Uint32((2 * width) as u32),
        ),
        ("lfm3.attention.head_count".into(), V::Uint32(4)),
        (
            "lfm3.attention.head_count_kv".into(),
            V::Array(MetadataArray::Uint32([0, 2, 2].into())),
        ),
        (
            "lfm3.attention.sliding_window_pattern".into(),
            V::Array(MetadataArray::Bool([false, true, false].into())),
        ),
        ("lfm3.attention.sliding_window".into(), V::Uint32(4)),
        (
            "lfm3.attention.layer_norm_rms_epsilon".into(),
            V::Float32(1e-5),
        ),
        ("lfm3.shortconv.l_cache".into(), V::Uint32(7)),
        ("lfm3.vocab_size".into(), V::Uint32(VOCAB as u32)),
        ("lfm3.context_length".into(), V::Uint32(128)),
        ("lfm3.rope.freq_base".into(), V::Float32(1000000.0)),
        ("lfm3.rope.freq_base_swa".into(), V::Float32(10000.0)),
        ("tokenizer.ggml.model".into(), V::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), V::String("lfm2".into())),
        (
            "tokenizer.ggml.tokens".into(),
            V::Array(MetadataArray::String(vocabulary().into_iter().collect())),
        ),
        (
            "tokenizer.ggml.merges".into(),
            V::Array(MetadataArray::String([].into())),
        ),
        ("tokenizer.ggml.bos_token_id".into(), V::Uint32(1)),
        ("tokenizer.ggml.eos_token_id".into(), V::Uint32(2)),
    ]);
    if vision {
        meta.insert("general.type".into(), V::String("model".into()));
        meta.insert("general.basename".into(), V::String("LFM3-VL".into()));
    }
    let payloads = plan
        .common_tensors
        .iter()
        .enumerate()
        .map(|(index, tensor)| {
            let name = tensor.key.as_str();
            let dimensions = tensor
                .shape
                .iter()
                .rev()
                .map(|&axis| axis as u64)
                .collect::<Vec<_>>();
            let dtype = if tensor.shape.len() == 1 || name.ends_with("shortconv.conv.weight") {
                GgmlType::F32
            } else if matches!(encoding, Encoding::Lfm3NvFp4)
                && [".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"]
                    .iter()
                    .any(|suffix| name.ends_with(suffix))
            {
                GgmlType::NvFp4
            } else if (matches!(
                encoding,
                Encoding::Q4Km | Encoding::Q5Km | Encoding::QadQ4Zero
            ) && name == "token_embd.weight")
                || (matches!(encoding, Encoding::Q4Km | Encoding::Q5Km)
                    && (name.ends_with(".ffn_down.weight") || name.ends_with(".attn_v.weight")))
            {
                GgmlType::Q6K
            } else {
                main_type
            };
            let values = if name == "rope_freqs.weight" {
                (0..tensor.shape[0])
                    .map(|pair| {
                        if pair < tensor.shape[0] / 2 {
                            1.0
                        } else {
                            1e30
                        }
                    })
                    .collect()
            } else {
                dense_values(name, &tensor.shape, width, index)
            };
            let bytes = match dtype {
                GgmlType::F32 => values.into_iter().flat_map(f32::to_le_bytes).collect(),
                GgmlType::F16 => values
                    .into_iter()
                    .flat_map(|x| f16::from_f32(x).to_le_bytes())
                    .collect(),
                GgmlType::Bf16 => values
                    .into_iter()
                    .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                    .collect(),
                GgmlType::Q4_0 => pack(&values, dtype, q4_zero_block).1,
                GgmlType::Q4K | GgmlType::Q5K => {
                    pack(&values, dtype, |block, index, packed, dense| {
                        affine_k_block(block, index, packed, dense, dtype == GgmlType::Q5K)
                    })
                    .1
                }
                GgmlType::Q6K => pack(&values, dtype, q6k_block).1,
                GgmlType::NvFp4 => nvfp4_fixture_bytes(values.len(), index),
                GgmlType::Q8_0 => pack(&values, dtype, q8_block).1,
                _ => unreachable!("checked LFM3 fixture encoding"),
            };
            (name, dimensions, dtype, bytes)
        })
        .collect::<Vec<_>>();
    let scales = payloads
        .iter()
        .filter(|(_, _, dtype, _)| *dtype == GgmlType::NvFp4)
        .flat_map(|(name, _, _, _)| {
            let root = name.strip_suffix(".weight").expect("FFN slot");
            [
                (format!("{root}.scale"), 0.125_f32.to_le_bytes()),
                (format!("{root}.input_scale"), 1.0_f32.to_le_bytes()),
            ]
        })
        .collect::<Vec<_>>();
    let mut tensors = payloads
        .iter()
        .map(|(name, dimensions, ggml_type, data)| TensorInput {
            name,
            dimensions,
            ggml_type: *ggml_type,
            data,
        })
        .collect::<Vec<_>>();
    tensors.extend(scales.iter().map(|(name, data)| TensorInput {
        name,
        dimensions: &[1],
        ggml_type: GgmlType::F32,
        data,
    }));
    let checkpoint = root.join("lfm3.gguf");
    Writer::default().write(fs::File::create(&checkpoint)?, &meta, &tensors)?;
    Ok(Fixture {
        checkpoint: checkpoint.clone(),
        reference_checkpoint: checkpoint,
        family: "lfm3",
        format: ArtifactFormat::Gguf,
        encoding,
        shards: 1,
        vocabulary: VOCAB,
    })
}

pub(super) fn lfm3_width(encoding: Encoding) -> usize {
    if matches!(
        encoding,
        Encoding::GgufF16 | Encoding::GgufBf16 | Encoding::Q8 | Encoding::Lfm3NvFp4
    ) {
        WIDTH
    } else {
        256
    }
}

pub(super) fn lfm3_text_config(width: usize) -> serde_json::Value {
    serde_json::json!({
        "model_type": "lfm3", "hidden_size": width, "intermediate_size": 2 * width,
        "vocab_size": VOCAB, "num_hidden_layers": 3, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": width / 4, "max_position_embeddings": 128,
        "tie_word_embeddings": true, "norm_eps": 1e-5, "conv_L_cache": 7,
        "conv_bias": false, "use_sandwich_norm": true, "sliding_window": 4,
        "layer_types": ["conv", "sliding_attention", "full_attention"],
        "rope_parameters": {
            "full_attention": {"rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 0.5},
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}
        }
    })
}

#[cfg(feature = "image")]
pub(super) fn lfm3_projector_gguf(
    path: &Path,
    config: &serde_json::Value,
    encoding: Encoding,
) -> Result<()> {
    use oi_kit_inference_architectures::configuration::{
        resolve_model_config, SafetensorsModelConfig,
    };

    let (main_type, file_type) = match encoding {
        Encoding::GgufF16 => (GgmlType::F16, 1),
        Encoding::GgufBf16 => (GgmlType::Bf16, 32),
        Encoding::Q8 => (GgmlType::Q8_0, 7),
        _ => anyhow::bail!("unexpected official LFM3 projector encoding"),
    };
    let mut metadata = BTreeMap::from([
        ("general.architecture".into(), V::String("clip".into())),
        ("general.type".into(), V::String("mmproj".into())),
        ("general.basename".into(), V::String("LFM3-VL".into())),
        ("general.file_type".into(), V::Uint32(file_type)),
        (
            "clip.vision.projector_type".into(),
            V::String("lfm3vl".into()),
        ),
        ("clip.has_vision_encoder".into(), V::Bool(true)),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            V::Float32(1e-5),
        ),
    ]);
    let vision = &config["vision_config"];
    for (name, value) in [
        ("projection_dim", &config["text_config"]["hidden_size"]),
        ("patch_size", &vision["patch_size"]),
        ("embedding_length", &vision["hidden_size"]),
        ("feed_forward_length", &vision["intermediate_size"]),
        ("block_count", &vision["num_hidden_layers"]),
        ("attention.head_count", &vision["num_attention_heads"]),
        ("attention.head_count_kv", &vision["num_key_value_heads"]),
        ("spatial_merge_size", &vision["spatial_merge_size"]),
    ] {
        let value = value
            .as_u64()
            .with_context(|| format!("missing projector geometry {name}"))?;
        metadata.insert(format!("clip.vision.{name}"), V::Uint32(value.try_into()?));
    }
    let architecture = resolve_model_config(config)?.architecture;
    let SafetensorsModelConfig::Lfm3Vl(declaration) = architecture.model() else {
        anyhow::bail!("expected an LFM3 VL declaration")
    };
    let plan = declaration.gguf_projector_schema(&metadata)?;
    let payloads = plan
        .common_tensors
        .iter()
        .enumerate()
        .map(|(index, tensor)| {
            let name = tensor.key.as_str();
            let dimensions = tensor
                .shape
                .iter()
                .rev()
                .map(|&axis| axis as u64)
                .collect::<Vec<_>>();
            let values = dense_values(name, &tensor.shape, WIDTH, index);
            let dtype = if name.starts_with("v.patch_embd.weight") {
                GgmlType::F16
            } else if tensor.shape.len() == 2 {
                main_type
            } else {
                GgmlType::F32
            };
            let bytes = match dtype {
                GgmlType::F32 => values.into_iter().flat_map(f32::to_le_bytes).collect(),
                GgmlType::F16 => values
                    .into_iter()
                    .flat_map(|x| f16::from_f32(x).to_le_bytes())
                    .collect(),
                GgmlType::Bf16 => values
                    .into_iter()
                    .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                    .collect(),
                GgmlType::Q8_0 => pack(&values, dtype, q8_block).1,
                _ => unreachable!("checked LFM3 projector encoding"),
            };
            (name, dimensions, dtype, bytes)
        })
        .collect::<Vec<_>>();
    let tensors = payloads
        .iter()
        .map(|(name, dimensions, ggml_type, data)| TensorInput {
            name,
            dimensions,
            ggml_type: *ggml_type,
            data,
        })
        .collect::<Vec<_>>();
    Writer::default().write(fs::File::create(path)?, &metadata, &tensors)?;
    Ok(())
}

pub(super) fn q4_zero_block(
    block: &[f32],
    index: usize,
    packed: &mut Vec<u8>,
    dense: &mut Vec<u8>,
) {
    let scale = f16::from_f32((1 + index % 3) as f32 / 96.0);
    let mut codes = [0; 16];
    for (offset, &value) in block.iter().enumerate() {
        let signed = (value / scale.to_f32()).round().clamp(-8.0, 7.0) as i8;
        codes[offset % 16] |= ((signed + 8) as u8) << (offset / 16 * 4);
        dense.extend((f32::from(signed) * scale.to_f32()).to_le_bytes());
    }
    packed.extend(scale.to_le_bytes());
    packed.extend(codes);
}

pub(super) fn deepseek_v4_gguf(root: &Path, encoding: Encoding) -> Result<Fixture> {
    deepseek_v4_gguf_with_name(root, encoding, None)
}

#[derive(Clone, Copy)]
pub(super) struct V4PublisherGguf {
    pub label: &'static str,
    pub gate: GgmlType,
    alternate_gate: GgmlType,
    pub down: GgmlType,
    alternate_down: GgmlType,
    pub query_a: GgmlType,
    query_b: GgmlType,
    pub output: GgmlType,
    model: &'static str,
}

impl V4PublisherGguf {
    pub fn from_recipe(recipe: &str) -> Option<Self> {
        use GgmlType::*;
        let (model, quantization) =
            if let Some(suffix) = recipe.strip_prefix("deepseek-v4-pro-0813-gguf-") {
                if !matches!(suffix, "ud-q4-k-xl" | "ud-q8-k-xl") {
                    return None;
                }
                ("DeepSeek-V4-Pro-0813", suffix)
            } else if let Some(suffix) = recipe.strip_prefix("deepseek-v4-flash-0731-gguf-") {
                ("DeepSeek-V4-Flash-0731", suffix)
            } else {
                (
                    "DeepSeek-V4-Flash",
                    recipe.strip_prefix("deepseek-v4-flash-gguf-")?,
                )
            };
        let (label, [mut gate, mut alternate_gate, down, query_a, query_b, output]) =
            match quantization {
                "ud-iq1-m" => ("UD-IQ1_M", [IQ1M, IQ2XXS, IQ3XXS, Q5K, Q8_0, Q4K]),
                "ud-iq1-s" => ("UD-IQ1_S", [IQ1S, IQ2XXS, IQ3XXS, Q5K, Q8_0, Q4K]),
                "ud-iq2-m" => ("UD-IQ2_M", [IQ2XXS, IQ2XXS, IQ3XXS, Q5K, Q8_0, Q4K]),
                "ud-iq2-xxs" => ("UD-IQ2_XXS", [IQ2XXS, IQ2XXS, IQ3XXS, Q5K, Q8_0, Q4K]),
                "ud-iq3-s" => ("UD-IQ3_S", [IQ2S, IQ2S, MxFp4, Q6K, Q8_0, Q6K]),
                "ud-iq3-xxs" => ("UD-IQ3_XXS", [IQ3XXS, IQ2XS, IQ3XXS, Q6K, Q8_0, Q6K]),
                "ud-iq4-nl" => ("UD-IQ4_NL", [IQ3S, IQ3S, MxFp4, Q8_0, Q8_0, Q6K]),
                "ud-iq4-xs" => ("UD-IQ4_XS", [IQ3S, IQ3S, MxFp4, Q8_0, Q8_0, Q6K]),
                "ud-q2-k-xl" => ("UD-Q2_K_XL", [IQ2XS, IQ2XS, IQ3XXS, Q5K, Q8_0, Q4K]),
                "ud-q3-k-m" => ("UD-Q3_K_M", [IQ3XXS, IQ3XXS, MxFp4, Q8_0, Q8_0, Q6K]),
                "ud-q3-k-xl" => ("UD-Q3_K_XL", [IQ3XXS, IQ3XXS, MxFp4, Q8_0, Q8_0, Q6K]),
                "ud-q4-k-xl" => ("UD-Q4_K_XL", [MxFp4, MxFp4, MxFp4, Q8_0, Q8_0, Q8_0]),
                "ud-q8-k-xl" => ("UD-Q8_K_XL", [MxFp4, MxFp4, MxFp4, Bf16, Bf16, Bf16]),
                _ => return None,
            };
        let mut alternate_down = down;
        if model == "DeepSeek-V4-Flash" {
            if quantization == "ud-iq3-xxs" {
                (gate, alternate_gate) = (IQ2S, IQ2S);
            }
            if quantization == "ud-iq1-s" {
                alternate_down = MxFp4;
            }
        }
        Some(Self {
            label,
            gate,
            alternate_gate,
            down,
            alternate_down,
            query_a,
            query_b,
            output,
            model,
        })
    }
}

pub(super) fn deepseek_v4_gguf_with_name(
    root: &Path,
    encoding: Encoding,
    model_name: Option<&str>,
) -> Result<Fixture> {
    use oi_kit_inference_architectures::deepseek::{parse_v4_gguf, v4_gguf_plan};
    use oi_kit_inference_checkpoint::schema::{GgufTypeConstraint, TensorOperation};
    let published = match encoding {
        Encoding::V4PublisherGguf(profile) => Some(profile),
        _ => None,
    };
    let pro = published.is_some_and(|profile| profile.model == "DeepSeek-V4-Pro-0813");
    let compression = if pro {
        &[128, 128, 4, 128, 4, 0][..]
    } else {
        &[0, 4, 128][..]
    };
    let q2 = matches!(encoding, Encoding::V4GgufQ2 | Encoding::V4GgufQ2Small);
    let (width, expert_width) = if q2 || published.is_some() {
        (256, 256)
    } else if model_name.is_none() && matches!(encoding, Encoding::V4GgufMx) {
        // Exercise multiple MXFP4 blocks in both expert projections.
        // Named targets use the compact geometry shared with their companions.
        (128, 64)
    } else {
        (64, 32)
    };
    let mut metadata = BTreeMap::from([
        ("general.architecture".into(), V::String("deepseek4".into())),
        ("general.file_type".into(), V::Uint32(38)),
        ("tokenizer.ggml.model".into(), V::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), V::String("joyai-llm".into())),
        (
            "tokenizer.ggml.tokens".into(),
            V::Array(MetadataArray::String(vocabulary().into_iter().collect())),
        ),
        (
            "tokenizer.ggml.merges".into(),
            V::Array(MetadataArray::String([].into())),
        ),
        ("tokenizer.ggml.bos_token_id".into(), V::Uint32(1)),
        ("tokenizer.ggml.eos_token_id".into(), V::Uint32(2)),
    ]);
    for (name, value) in [
        ("vocab_size", VOCAB as u32),
        ("block_count", compression.len() as u32),
        ("embedding_length", width),
        ("embedding_length_out", width * 4),
        ("context_length", 256),
        ("expert_feed_forward_length", expert_width),
        ("expert_count", 4),
        ("expert_shared_count", 1),
        ("expert_used_count", 2),
        ("expert_gating_func", 4),
        ("hash_layer_count", if pro { 3 } else { 1 }),
        ("hyper_connection.count", 4),
        ("hyper_connection.sinkhorn_iterations", 20),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 32),
        ("attention.q_lora_rank", 32),
        ("attention.output_lora_rank", 32),
        ("attention.output_group_count", 2),
        ("attention.indexer.head_count", 4),
        ("attention.indexer.key_length", 32),
        ("attention.indexer.top_k", 2),
        ("attention.sliding_window", 16),
        ("rope.dimension_count", 8),
        ("rope.scaling.original_context_length", 128),
    ] {
        metadata.insert(format!("deepseek4.{name}"), V::Uint32(value));
    }
    for (name, value) in [
        ("hyper_connection.epsilon", 1e-6),
        ("attention.layer_norm_rms_epsilon", 1e-6),
        ("expert_weights_scale", 1.5),
        ("rope.freq_base", 10000.0),
        ("attention.compress_rope_freq_base", 160000.0),
        ("rope.scaling.factor", 16.0),
    ] {
        metadata.insert(format!("deepseek4.{name}"), V::Float32(value));
    }
    metadata.extend([
        (
            "deepseek4.swiglu_clamp_exp".into(),
            V::Array(MetadataArray::Float32(vec![10.0; compression.len()])),
        ),
        (
            "deepseek4.swiglu_clamp_shexp".into(),
            V::Array(MetadataArray::Float32(vec![10.0; compression.len()])),
        ),
        (
            "deepseek4.attention.compress_ratios".into(),
            V::Array(MetadataArray::Uint32(compression.to_vec())),
        ),
        ("deepseek4.expert_weights_norm".into(), V::Bool(true)),
        (
            "deepseek4.rope.scaling.type".into(),
            V::String("yarn".into()),
        ),
    ]);
    if let Some(name) = model_name.or(published.map(|profile| profile.model)) {
        metadata.insert("general.name".into(), V::String(name.into()));
        metadata.insert(
            "tokenizer.chat_template".into(),
            V::String("{{ messages[0].content }}".into()),
        );
    }
    if published.is_some() && !pro {
        metadata.remove("general.file_type");
    }
    let args = parse_v4_gguf(&metadata.clone().into_iter().collect())?;
    let plan = v4_gguf_plan(&args).map_err(anyhow::Error::msg)?;
    let payloads = plan
        .common_tensors
        .iter()
        .enumerate()
        .map(|(index, tensor)| {
            let name = tensor.key.as_str();
            let dimensions = tensor
                .shape
                .iter()
                .rev()
                .map(|&axis| axis as u64)
                .collect::<Vec<_>>();
            let count = tensor.shape.iter().product::<usize>();
            let values = || dense_values(name, &tensor.shape, width as usize, index);
            let selected = published.and_then(|profile| {
                if name.ends_with("ffn_down_exps.weight") {
                    Some(if name.starts_with("blk.1.") {
                        profile.alternate_down
                    } else {
                        profile.down
                    })
                } else if name.ends_with("_exps.weight") {
                    Some(if name.starts_with("blk.1.") {
                        profile.alternate_gate
                    } else {
                        profile.gate
                    })
                } else if name.ends_with(".attn_q_a.weight") {
                    Some(profile.query_a)
                } else if name.ends_with(".attn_q_b.weight") {
                    Some(profile.query_b)
                } else if name == "output.weight" {
                    Some(profile.output)
                } else if name.ends_with("_shexp.weight") {
                    Some(profile.query_a)
                } else if pro && name.ends_with("ffn_gate_inp.weight") {
                    Some(GgmlType::Bf16)
                } else if pro
                    && (name == "token_embd.weight"
                        || [
                            "attn_kv.weight",
                            "attn_output_a.weight",
                            "attn_output_b.weight",
                            "compressor_gate.weight",
                            "compressor_kv.weight",
                            "indexer.proj.weight",
                        ]
                        .iter()
                        .any(|suffix| name.ends_with(suffix)))
                {
                    Some(profile.query_a)
                } else if pro && tensor.shape.len() > 1 {
                    Some(GgmlType::F32)
                } else {
                    None
                }
            });
            let (dtype, bytes) = match tensor.encoding {
                GgufTypeConstraint::OperationClass(TensorOperation::I32) => (
                    GgmlType::I32,
                    (0..count)
                        .flat_map(|offset| ((offset % 4) as i32).to_le_bytes())
                        .collect(),
                ),
                _ if let Some(dtype) = selected => {
                    let bytes = match dtype {
                        GgmlType::MxFp4 => mxfp4_fixture_bytes(count, index),
                        GgmlType::F32 => values().into_iter().flat_map(f32::to_le_bytes).collect(),
                        GgmlType::Bf16 => values()
                            .into_iter()
                            .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                            .collect(),
                        GgmlType::Q4K | GgmlType::Q5K => {
                            pack(&values(), dtype, |v, i, p, d| {
                                affine_k_block(v, i, p, d, dtype == GgmlType::Q5K)
                            })
                            .1
                        }
                        GgmlType::Q6K => pack(&values(), dtype, q6k_block).1,
                        GgmlType::Q8_0 => pack(&values(), dtype, q8_block).1,
                        dtype if dtype.is_iq() => iq_fixture_bytes(dtype, count, index)?,
                        _ => bail!("unexpected DeepSeek V4 fixture encoding {dtype:?}"),
                    };
                    (dtype, bytes)
                }
                _ if name.ends_with("_exps.weight")
                    && q2
                    && (!name.ends_with("ffn_down_exps.weight")
                        || matches!(encoding, Encoding::V4GgufQ2Small)) =>
                {
                    let (dtype, bytes, _) = pack(&values(), GgmlType::Q2K, q2k_block);
                    (dtype, bytes)
                }
                _ if name.ends_with("_exps.weight") => (
                    GgmlType::MxFp4,
                    (0..count / 32)
                        .flat_map(|block| {
                            let mut bytes = [120; 17];
                            for (offset, code) in bytes.iter_mut().skip(1).enumerate() {
                                let lo = 1 + (offset * 13 + block + index) % 7;
                                let hi = 9 + (offset * 7 + offset / 3 + block + index) % 7;
                                *code = (lo | (hi << 4)) as u8;
                            }
                            bytes
                        })
                        .collect(),
                ),
                _ if name.ends_with("ffn_gate_inp.weight") => (
                    GgmlType::Bf16,
                    values()
                        .into_iter()
                        .flat_map(|f| bf16::from_f32(f).to_le_bytes())
                        .collect(),
                ),
                _ if q2 && name == "output.weight" => {
                    let (dtype, bytes, _) = pack(&values(), GgmlType::Q6K, q6k_block);
                    (dtype, bytes)
                }
                _ if tensor.shape.len() > 1 => {
                    let (dtype, bytes, _) = pack(&values(), GgmlType::Q8_0, q8_block);
                    (dtype, bytes)
                }
                _ => (
                    GgmlType::F32,
                    values().into_iter().flat_map(f32::to_le_bytes).collect(),
                ),
            };
            Ok((name, dimensions, dtype, bytes))
        })
        .collect::<Result<Vec<_>>>()?;
    let tensors = payloads
        .iter()
        .map(|(name, dimensions, ggml_type, data)| TensorInput {
            name,
            dimensions,
            ggml_type: *ggml_type,
            data,
        })
        .collect::<Vec<_>>();
    let first = root.join("deepseek-v4-00001-of-00002.gguf");
    let second = root.join("deepseek-v4-00002-of-00002.gguf");
    let mut split = BTreeMap::from([
        ("split.no".into(), V::Uint16(0)),
        ("split.count".into(), V::Uint16(2)),
        (
            "split.tensors.count".into(),
            V::Int32(tensors.len().try_into()?),
        ),
    ]);
    metadata.extend(split.clone());
    Writer::default().write(fs::File::create(&first)?, &metadata, &[])?;
    split.insert("split.no".into(), V::Uint16(1));
    Writer::default().write(fs::File::create(second)?, &split, &tensors)?;
    Ok(Fixture {
        checkpoint: first.clone(),
        reference_checkpoint: first,
        family: "deepseek_v4",
        format: ArtifactFormat::Gguf,
        encoding,
        shards: 2,
        vocabulary: VOCAB,
    })
}

const GEMMA4_TEXT_CONTEXT: u32 = 160;
// Four sampled frames with up to 70 soft tokens each, timestamps, frame
// delimiters, surrounding text and the teacher-forced continuation.
pub(super) const GEMMA4_MEDIA_CONTEXT: u32 = 320;

pub(super) fn gemma4_gguf(root: &Path, encoding: Encoding) -> Result<Fixture> {
    gemma4_gguf_with_vocabulary(root, encoding, VOCAB, GEMMA4_TEXT_CONTEXT)
}

pub(super) fn gemma4_publisher_gguf(
    root: &Path,
    profile: &str,
    encoding: Encoding,
) -> Result<Fixture> {
    gemma4_publisher_gguf_layers(root, profile, encoding, 4, GEMMA4_TEXT_CONTEXT)
}

fn gemma4_publisher_gguf_layers(
    root: &Path,
    profile: &str,
    encoding: Encoding,
    layers: u32,
    context_length: u32,
) -> Result<Fixture> {
    use oi_kit_inference_architectures::gemma4::{
        checkpoint::gguf_plan, family_from_gguf_metadata, ModelArgs,
    };
    use std::collections::BTreeSet;

    let (shared, local_kv, full_kv, experts) = gemma4_publisher_geometry(profile)?;
    // These QAT recipes include a projector even when generated by the
    // language checkpoint entry point. Unified projectors are supplied separately.
    let qat_projector = matches!(encoding, Encoding::Gemma4Qat) && profile != "12b";
    let context_length = if qat_projector {
        GEMMA4_MEDIA_CONTEXT
    } else {
        context_length
    };
    let (_, file_type) = gemma4_gguf_type(encoding)?;
    let mut metadata = gemma4_gguf_metadata(VOCAB, "gemma4", file_type);
    for (role, id) in [
        ("image", 60),
        ("video", 56),
        ("boi", 61),
        ("eoi", 62),
        ("audio", 57),
        ("boa", 58),
        ("eoa", 59),
    ] {
        metadata.insert(format!("gemma4.{role}_token_id"), V::Uint32(id));
    }
    for (key, value) in [
        ("vocab_size", VOCAB as u32),
        ("block_count", layers),
        ("context_length", context_length),
        ("embedding_length", 256),
        (
            "embedding_length_per_layer_input",
            if shared > 0 { 64 } else { 0 },
        ),
        ("feed_forward_length", 256),
        ("attention.head_count", 8),
        ("attention.key_length", 64),
        ("attention.key_length_swa", 32),
        ("attention.shared_kv_layers", shared),
        ("attention.sliding_window", 5),
        ("expert_count", experts),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", 64),
    ] {
        metadata.insert(format!("gemma4.{key}"), V::Uint32(value));
    }
    metadata.insert(
        "gemma4.attention.layer_norm_rms_epsilon".into(),
        V::Float32(1e-6),
    );
    metadata.insert(
        "gemma4.attention.sliding_window_pattern".into(),
        V::Array(MetadataArray::Bool(
            (0..layers).map(|layer| layer % 2 == 0).collect(),
        )),
    );
    metadata.insert(
        "gemma4.attention.head_count_kv".into(),
        V::Array(MetadataArray::Uint32(
            (0..layers)
                .map(|layer| if layer % 2 == 0 { local_kv } else { full_kv })
                .collect(),
        )),
    );
    let names = if shared == 0 {
        (1..layers)
            .step_by(2)
            .map(|layer| format!("blk.{layer}.attn_k.weight"))
            .collect()
    } else {
        BTreeSet::new()
    };
    let config = metadata.clone().into_iter().collect();
    let args = ModelArgs::from_gguf_metadata(&names, &config)?;
    let family = family_from_gguf_metadata(args, &config, None)?;
    let mut schema = gguf_plan(&family).map_err(anyhow::Error::msg)?;
    for group in std::mem::take(&mut schema.layout_groups) {
        let variant = group
            .variants
            .into_iter()
            .find(|variant| variant.id == "single fused gate and up")
            .with_context(|| format!("missing published fused Gemma 4 bank {}", group.id))?;
        schema.common_tensors.extend(variant.tensors);
    }
    let checkpoint = root.join(format!("gemma4-{profile}.gguf"));
    write_gemma4_gguf(&checkpoint, &metadata, &schema, encoding, 256)?;
    let fixture = Fixture {
        checkpoint: checkpoint.clone(),
        reference_checkpoint: checkpoint,
        family: "gemma4",
        format: ArtifactFormat::Gguf,
        encoding,
        shards: 1,
        vocabulary: VOCAB,
    };
    #[cfg(feature = "image")]
    if qat_projector {
        gemma4_projector_for(root, &fixture, Encoding::GgufBf16, shared > 0)?;
    }
    Ok(fixture)
}

pub(super) fn gemma4_publisher_geometry(profile: &str) -> Result<(u32, u32, u32, u32)> {
    Ok(match profile {
        "e2b" => (2, 1, 1, 0),
        "e4b" => (2, 2, 2, 0),
        "12b" => (0, 4, 1, 0),
        "26b-a4b" => (0, 4, 2, 4),
        "31b" => (0, 8, 2, 0),
        _ => bail!("unknown Gemma 4 checkpoint profile {profile}"),
    })
}

fn gemma4_gguf_with_vocabulary(
    root: &Path,
    encoding: Encoding,
    vocab: usize,
    context_length: u32,
) -> Result<Fixture> {
    use oi_kit_inference_architectures::gemma4::{
        checkpoint::gguf_plan, family_from_gguf_metadata, ModelArgs,
    };
    use std::collections::BTreeSet;

    let (_, file_type) = gemma4_gguf_type(encoding)?;
    let width = 64;
    let mut metadata = gemma4_gguf_metadata(vocab, "gemma4", file_type);
    for (role, id) in [
        ("image", 60),
        ("video", 56),
        ("boi", 61),
        ("eoi", 62),
        ("audio", 57),
        ("boa", 58),
        ("eoa", 59),
    ] {
        metadata.insert(format!("gemma4.{role}_token_id"), V::Uint32(id));
    }
    metadata.extend([
        (
            "gemma4.attention.layer_norm_rms_epsilon".into(),
            V::Float32(1e-6),
        ),
        (
            "gemma4.attention.sliding_window_pattern".into(),
            V::Array(MetadataArray::Bool([true, false, true, false].into())),
        ),
    ]);
    for (name, value) in [
        ("vocab_size", vocab as u32),
        ("block_count", 4),
        ("context_length", context_length),
        ("embedding_length", width),
        ("embedding_length_per_layer_input", 32),
        ("feed_forward_length", 2 * width),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 32),
        ("attention.key_length_swa", 16),
        ("attention.shared_kv_layers", 2),
        ("attention.sliding_window", 5),
    ] {
        metadata.insert(format!("gemma4.{name}"), V::Uint32(value));
    }
    let config_values = metadata.clone().into_iter().collect();
    let text = ModelArgs::from_gguf_metadata(&BTreeSet::new(), &config_values)?;
    let family = family_from_gguf_metadata(text, &config_values, None)?;
    let schema = gguf_plan(&family).map_err(anyhow::Error::msg)?;
    anyhow::ensure!(
        schema.layout_groups.is_empty(),
        "expected dense Gemma 4 blocks"
    );
    let checkpoint = root.join("gemma4.gguf");
    write_gemma4_gguf(&checkpoint, &metadata, &schema, encoding, width as usize)?;
    Ok(Fixture {
        checkpoint: checkpoint.clone(),
        reference_checkpoint: checkpoint,
        family: "gemma4",
        format: ArtifactFormat::Gguf,
        encoding,
        shards: 1,
        vocabulary: vocab,
    })
}

fn gemma4_gguf_type(encoding: Encoding) -> Result<(GgmlType, u32)> {
    Ok(match encoding {
        Encoding::F32 => (GgmlType::F32, 0),
        Encoding::GgufF16 => (GgmlType::F16, 1),
        Encoding::GgufBf16 => (GgmlType::Bf16, 32),
        Encoding::Q4Zero | Encoding::Gemma4Qat | Encoding::Gemma4Q4Zero => (GgmlType::Q4_0, 2),
        Encoding::Q8 => (GgmlType::Q8_0, 7),
        _ => anyhow::bail!("unexpected Gemma 4 GGUF format"),
    })
}

pub(super) fn gemma4_gguf_metadata(
    vocab: usize,
    architecture: &str,
    file_type: u32,
) -> BTreeMap<String, V> {
    let tokens = vocabulary()
        .into_iter()
        .chain((VOCAB..vocab).map(|id| format!("<fixture_{id}>")))
        .collect();
    BTreeMap::from([
        (
            "general.architecture".into(),
            V::String(architecture.into()),
        ),
        ("general.file_type".into(), V::Uint32(file_type)),
        ("tokenizer.ggml.model".into(), V::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), V::String("llama-bpe".into())),
        (
            "tokenizer.ggml.tokens".into(),
            V::Array(MetadataArray::String(tokens)),
        ),
        (
            "tokenizer.ggml.merges".into(),
            V::Array(MetadataArray::String([].into())),
        ),
        ("tokenizer.ggml.bos_token_id".into(), V::Uint32(1)),
        ("tokenizer.ggml.eos_token_id".into(), V::Uint32(2)),
        (
            "tokenizer.chat_template".into(),
            V::String("{{ messages[0].content }}".into()),
        ),
    ])
}

fn write_gemma4_gguf(
    path: &Path,
    metadata: &BTreeMap<String, V>,
    schema: &oi_kit_inference_checkpoint::schema::GgufCheckpointPlan,
    encoding: Encoding,
    width: usize,
) -> Result<()> {
    use oi_kit_inference_checkpoint::schema::{GgufTypeConstraint, TensorOperation};
    let (matrix_type, _) = gemma4_gguf_type(encoding)?;
    let qat = matches!(encoding, Encoding::Gemma4Qat);
    let standardize = schema
        .common_tensors
        .iter()
        .any(|tensor| tensor.key == "v.std_scale");
    anyhow::ensure!(
        schema.layout_groups.is_empty(),
        "expected dense Gemma 4 blocks"
    );
    let payloads = schema
        .common_tensors
        .iter()
        .filter(|tensor| {
            tensor.requirement == oi_kit_inference_checkpoint::schema::TensorRequirement::Required
                || tensor.key == "rope_freqs.weight"
        })
        .enumerate()
        .map(|(index, tensor)| {
            let name = tensor.key.as_str();
            let dimensions = tensor
                .shape
                .iter()
                .rev()
                .map(|&axis| axis as u64)
                .collect::<Vec<_>>();
            let shape = &tensor.shape;
            let (dtype, data) = if name == "rope_freqs.weight" {
                let values =
                    (0..shape[0]).map(|pair| if pair < shape[0] / 4 { 1.0_f32 } else { 1e30 });
                (GgmlType::F32, values.flat_map(f32::to_le_bytes).collect())
            } else if tensor.encoding == GgufTypeConstraint::OperationClass(TensorOperation::I32) {
                (
                    GgmlType::I32,
                    (0..shape.iter().product::<usize>())
                        .flat_map(|id| (id as i32).to_le_bytes())
                        .collect(),
                )
            } else {
                let values = if name.ends_with("_min") {
                    vec![-4.0; shape.iter().product()]
                } else if name.ends_with("_max") {
                    vec![4.0; shape.iter().product()]
                } else {
                    dense_values(name, shape, width, index)
                };
                let projector_f32 = matches!(
                    name,
                    "v.patch_embd.weight" | "v.position_embd.weight" | "a.input_projection.weight"
                ) || (name.starts_with("a.conv1d.")
                    || name.ends_with(".conv_dw.weight"));
                let projector_f16 = (matrix_type == GgmlType::F16 && name == "v.patch_embd.weight")
                    || (matrix_type == GgmlType::Q8_0
                        && standardize
                        && name.starts_with("v.blk.")
                        && name.ends_with(".ffn_down.weight"));
                if projector_f16 {
                    (
                        GgmlType::F16,
                        values
                            .into_iter()
                            .flat_map(|x| f16::from_f32(x).to_le_bytes())
                            .collect(),
                    )
                } else if projector_f32 || shape.len() < 2 || name.ends_with(".ffn_gate_inp.weight")
                {
                    (
                        GgmlType::F32,
                        values.into_iter().flat_map(f32::to_le_bytes).collect(),
                    )
                } else if qat && matches!(name, "token_embd.weight" | "per_layer_token_embd.weight")
                {
                    (GgmlType::Q6K, pack(&values, GgmlType::Q6K, q6k_block).1)
                } else if qat && name == "per_layer_model_proj.weight" {
                    (
                        GgmlType::F16,
                        values
                            .into_iter()
                            .flat_map(|x| f16::from_f32(x).to_le_bytes())
                            .collect(),
                    )
                } else if matches!(encoding, Encoding::Gemma4Q4Zero) && name == "token_embd.weight"
                {
                    (GgmlType::Q8_0, pack(&values, GgmlType::Q8_0, q8_block).1)
                } else if shape.last().is_some_and(|axis| axis % 32 == 0)
                    && matches!(matrix_type, GgmlType::Q8_0 | GgmlType::Q4_0)
                    && name != "per_layer_model_proj.weight"
                {
                    let pack_block = if matrix_type == GgmlType::Q8_0 {
                        q8_block
                    } else {
                        q4_zero_block
                    };
                    (matrix_type, pack(&values, matrix_type, pack_block).1)
                } else if matrix_type == GgmlType::F32 {
                    (
                        GgmlType::F32,
                        values.into_iter().flat_map(f32::to_le_bytes).collect(),
                    )
                } else if matrix_type == GgmlType::F16 {
                    (
                        GgmlType::F16,
                        values
                            .into_iter()
                            .flat_map(|x| f16::from_f32(x).to_le_bytes())
                            .collect(),
                    )
                } else {
                    (
                        GgmlType::Bf16,
                        values
                            .into_iter()
                            .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                            .collect(),
                    )
                }
            };
            (name, dimensions, dtype, data)
        })
        .collect::<Vec<_>>();
    let inputs = payloads
        .iter()
        .map(|(name, dimensions, ggml_type, data)| TensorInput {
            name,
            dimensions,
            ggml_type: *ggml_type,
            data,
        })
        .collect::<Vec<_>>();
    Writer::default().write(fs::File::create(path)?, metadata, &inputs)?;
    Ok(())
}

#[cfg(feature = "image")]
pub(super) fn gemma4_projector_gguf(root: &Path, encoding: Encoding) -> Result<()> {
    let text = gemma4_gguf_with_vocabulary(root, Encoding::GgufBf16, VOCAB, GEMMA4_MEDIA_CONTEXT)?;
    gemma4_projector_for(root, &text, encoding, true)
}

#[cfg(feature = "image")]
pub(super) fn gemma4_community_projector(
    root: &Path,
    profile: &str,
    encoding: Encoding,
) -> Result<()> {
    let audio = match profile {
        "e2b" | "e4b" => true,
        "26b-a4b" | "31b" => false,
        _ => anyhow::bail!("unknown Gemma 4 tower projector profile {profile}"),
    };
    let text =
        gemma4_publisher_gguf_layers(root, profile, Encoding::GgufBf16, 4, GEMMA4_MEDIA_CONTEXT)?;
    gemma4_projector_for(root, &text, encoding, audio)
}

#[cfg(all(feature = "image", feature = "audio"))]
pub(super) fn gemma4_unified_projector(
    root: &Path,
    encoding: Encoding,
    target_encoding: Encoding,
) -> Result<()> {
    use oi_kit_inference_checkpoint::schema::{
        CatalogPolicy, GgufCheckpointPlan, GgufTensorConstraint, GgufTypeConstraint,
    };

    let text = gemma4_publisher_gguf_layers(root, "12b", target_encoding, 4, GEMMA4_MEDIA_CONTEXT)?;
    let (projection, file_type) = gemma4_gguf_type(encoding)?;
    let mut metadata = BTreeMap::from([
        ("general.architecture".into(), V::String("clip".into())),
        ("general.file_type".into(), V::Uint32(file_type)),
        ("clip.has_vision_encoder".into(), V::Bool(true)),
        ("clip.has_audio_encoder".into(), V::Bool(true)),
        (
            "clip.vision.projector_type".into(),
            V::String("gemma4uv".into()),
        ),
        (
            "clip.audio.projector_type".into(),
            V::String("gemma4ua".into()),
        ),
        ("clip.vision.patch_size".into(), V::Uint32(4)),
        ("clip.vision.embedding_length".into(), V::Uint32(64)),
        ("clip.audio.embedding_length".into(), V::Uint32(640)),
        ("clip.vision.max_soft_tokens".into(), V::Uint32(70)),
    ]);
    for component in ["vision", "audio"] {
        for field in ["block_count", "attention.head_count", "feed_forward_length"] {
            metadata.insert(format!("clip.{component}.{field}"), V::Uint32(0));
        }
        metadata.insert(format!("clip.{component}.projection_dim"), V::Uint32(256));
        metadata.insert(
            format!("clip.{component}.attention.layer_norm_epsilon"),
            V::Float32(1e-6),
        );
    }

    let tensors = [
        ("mm.a.input_projection.weight", vec![256, 640], projection),
        ("mm.input_projection.weight", vec![256, 64], projection),
        ("v.patch_embd.bias", vec![64], GgmlType::F32),
        ("v.patch_embd.weight", vec![64, 3 * 12 * 12], GgmlType::F32),
        ("v.patch_norm.1.bias", vec![3 * 12 * 12], GgmlType::F32),
        ("v.patch_norm.1.weight", vec![3 * 12 * 12], GgmlType::F32),
        ("v.patch_norm.2.bias", vec![64], GgmlType::F32),
        ("v.patch_norm.2.weight", vec![64], GgmlType::F32),
        ("v.position_embd.weight", vec![2, 80, 64], GgmlType::F32),
        ("v.patch_norm.3.bias", vec![64], GgmlType::F32),
        ("v.patch_norm.3.weight", vec![64], GgmlType::F32),
    ];
    let plan = GgufCheckpointPlan::new(
        "generated Gemma 4 unified projector",
        tensors
            .into_iter()
            .map(|(key, shape, dtype)| {
                GgufTensorConstraint::required(key, shape, GgufTypeConstraint::Exact(dtype))
            })
            .collect(),
        Vec::new(),
        CatalogPolicy::strict(),
    )?;
    write_schema_gguf(
        &root.join("mmproj-gemma4.gguf"),
        &metadata,
        &plan,
        |tensor| {
            if tensor.key.starts_with("mm.") {
                projection
            } else {
                GgmlType::F32
            }
        },
    )?;
    super::multimodal::compare_media_positions(
        &text.checkpoint,
        "gemma4",
        true,
        true,
        Default::default(),
        Some(7),
    )
}

#[cfg(feature = "image")]
fn gemma4_projector_for(
    root: &Path,
    text: &Fixture,
    encoding: Encoding,
    audio: bool,
) -> Result<()> {
    let (_, file_type) = gemma4_gguf_type(encoding)?;
    use oi_kit_inference_architectures::gemma4::{
        checkpoint::published_mmproj_gguf_plan, family_from_gguf_metadata, ModelArgs,
    };
    let checkpoint = oi_kit_inference_gguf::Checkpoint::open(&text.checkpoint)?;
    let metadata = checkpoint
        .metadata()
        .iter()
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let args = ModelArgs::from_gguf_metadata(&checkpoint, &metadata)?;
    let mut projector = BTreeMap::from([
        ("general.architecture".into(), V::String("clip".into())),
        ("general.file_type".into(), V::Uint32(file_type)),
        ("clip.has_vision_encoder".into(), V::Bool(true)),
        (
            "clip.vision.projector_type".into(),
            V::String("gemma4".into()),
        ),
        (
            "clip.vision.attention.layer_norm_rms_epsilon".into(),
            V::Float32(1e-6),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            V::Float32(1e-6),
        ),
        ("clip.vision.standardize".into(), V::Bool(!audio)),
        ("clip.vision.use_clipped_linears".into(), V::Bool(audio)),
    ]);
    for (name, value) in [
        ("embedding_length", 32),
        ("feed_forward_length", 64),
        ("block_count", 1),
        ("attention.head_count", 4),
        ("patch_size", 4),
        ("pooling_kernel_size", 3),
        ("position_embedding_size", 32),
        ("max_soft_tokens", 70),
    ] {
        projector.insert(format!("clip.vision.{name}"), V::Uint32(value));
    }
    if cfg!(feature = "audio") && audio {
        projector.extend([
            ("clip.has_audio_encoder".into(), V::Bool(true)),
            (
                "clip.audio.projector_type".into(),
                V::String("gemma4".into()),
            ),
            (
                "clip.audio.subsampling_conv_channels".into(),
                V::Array(MetadataArray::Int32([128, 8].into())),
            ),
            (
                "clip.audio.attention.invalid_logits_value".into(),
                V::Float32(-1e9),
            ),
            ("clip.audio.attention.logit_cap".into(), V::Float32(50.0)),
            ("clip.audio.residual_weight".into(), V::Float32(0.5)),
            (
                "clip.audio.attention.layer_norm_rms_epsilon".into(),
                V::Float32(1e-6),
            ),
        ]);
        for (name, value) in [
            ("embedding_length", 32),
            ("projection_dim", 32),
            ("block_count", 1),
            ("attention.head_count", 4),
            ("conv_kernel_size", 3),
            ("attention.chunk_size", 12),
            ("attention.context_left", 13),
            ("attention.context_right", 0),
        ] {
            projector.insert(format!("clip.audio.{name}"), V::Uint32(value));
        }
    }
    let family = family_from_gguf_metadata(
        args,
        &metadata,
        Some(&projector.clone().into_iter().collect()),
    )?;
    let schema = published_mmproj_gguf_plan(&family).map_err(anyhow::Error::msg)?;
    projector.remove("clip.vision.standardize");
    projector.remove("clip.vision.use_clipped_linears");
    projector.insert(
        "clip.vision.projector_type".into(),
        V::String("gemma4v".into()),
    );
    if cfg!(feature = "audio") && audio {
        projector.insert(
            "clip.audio.projector_type".into(),
            V::String("gemma4a".into()),
        );
        projector.insert(
            "clip.audio.projection_dim".into(),
            V::Uint32(family.text.hidden_size as u32),
        );
    }
    write_gemma4_gguf(
        &root.join("mmproj-gemma4.gguf"),
        &projector,
        &schema,
        encoding,
        32,
    )?;
    super::multimodal::compare_media_parts(
        &text.checkpoint,
        "gemma4",
        true,
        audio,
        Default::default(),
    )
}

pub(super) fn gemma4_assistant(
    root: &Path,
    encoding: Encoding,
    safetensors_target: Option<&str>,
) -> Result<()> {
    use oi_kit_inference_architectures::gemma4::{
        assistant_gguf_plan, AssistantConfig, AssistantDefinition,
    };
    let storage = encoding.gemma4_mlx_storage();
    let target = if let Some(recipe) = safetensors_target {
        super::dense_profiles::generate(root, recipe)?
    } else {
        gemma4_gguf_with_vocabulary(root, Encoding::GgufBf16, 2048, GEMMA4_TEXT_CONTEXT)?
    };
    let vocab = target.vocabulary;
    let mut config = serde_json::json!({
        "model_type": "gemma4_assistant", "backbone_hidden_size": 64,
        "block_size": 4, "use_ordered_embeddings": true, "tie_word_embeddings": true,
        "text_config": {
            "model_type": "gemma4_text", "vocab_size": vocab, "hidden_size": 32,
            "num_hidden_layers": 2, "intermediate_size": 64, "num_attention_heads": 4,
            "num_key_value_heads": 2, "num_global_key_value_heads": 2, "head_dim": 16,
            "global_head_dim": 32, "rms_norm_eps": 1e-6, "max_position_embeddings": 128,
            "num_kv_shared_layers": 2, "sliding_window": 5,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_parameters": {
                "full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.25, "rope_theta": 1000000.0},
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}
            }
        }
    });
    if matches!(
        safetensors_target,
        Some(
            "gemma4-e4b-text-bf16"
                | "gemma4-e2b-assistant-mlx-target"
                | "gemma4-e4b-assistant-mlx-target"
        )
    ) {
        config["num_centroids"] = 8.into();
        config["centroid_intermediate_top_k"] = 4.into();
    } else if safetensors_target.is_some() {
        config["backbone_hidden_size"] = 32.into();
        config["use_ordered_embeddings"] = false.into();
        config["text_config"]["head_dim"] = 8.into();
        config["text_config"]["global_head_dim"] = 16.into();
        config["text_config"]["num_global_key_value_heads"] = 1.into();
        config["text_config"]["attention_k_eq_v"] = true.into();
    }
    if matches!(
        safetensors_target,
        Some("gemma4-12b-text-bf16" | "gemma4-12b-assistant-mlx-target")
    ) {
        config["model_type"] = "gemma4_unified_assistant".into();
        config["architectures"] = serde_json::json!(["Gemma4UnifiedAssistantForCausalLM"]);
        config["text_config"]["model_type"] = "gemma4_unified_text".into();
        config["text_config"]["num_hidden_layers"] = 4.into();
        config["text_config"]["num_kv_shared_layers"] = 4.into();
        config["text_config"]["layer_types"] = serde_json::json!([
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention"
        ]);
    }
    if matches!(
        safetensors_target,
        Some("gemma4-31b-assistant-mlx-target" | "gemma4-26b-a4b-assistant-mlx-target")
    ) {
        config["backbone_hidden_size"] = 64.into();
        config["text_config"]["head_dim"] = 16.into();
        config["text_config"]["global_head_dim"] = 32.into();
        config["text_config"]["num_hidden_layers"] = 4.into();
        config["text_config"]["num_kv_shared_layers"] = 4.into();
        config["text_config"]["layer_types"] = serde_json::json!([
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention"
        ]);
    }
    if matches!(
        safetensors_target,
        Some("gemma4-e2b-assistant-mlx-target" | "gemma4-e4b-assistant-mlx-target")
    ) {
        config["text_config"]["num_hidden_layers"] = 4.into();
        config["text_config"]["num_kv_shared_layers"] = 4.into();
        config["text_config"]["layer_types"] = serde_json::json!([
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention"
        ]);
    }
    if safetensors_target == Some("gemma4-12b-assistant-mlx-target") {
        config["backbone_hidden_size"] = 64.into();
        config["text_config"]["head_dim"] = 16.into();
        config["text_config"]["global_head_dim"] = 32.into();
    }
    if let Some(storage) = storage {
        config["backbone_hidden_size"] = 64.into();
        config["text_config"]["hidden_size"] = 64.into();
        config["text_config"]["head_dim"] = 16.into();
        config["text_config"]["global_head_dim"] = 32.into();
        config["quantization"] = serde_json::to_value(storage)?;
        if storage == oi_kit_inference_checkpoint::WeightQuantization::NvFp4Block {
            config["quantization"]["mode"] = "nvfp4".into();
        }
    }
    let args = AssistantConfig::from_json(&serde_json::to_vec(&config)?)?;
    let definition = AssistantDefinition::new(args)?;
    if matches!(encoding, Encoding::Bf16) || storage.is_some() {
        use oi_kit_inference_checkpoint::{schema::StoredDtypeConstraint, StoredDtype};
        let schema =
            oi_kit_inference_architectures::gemma4::assistant_safetensors_plan(&definition)
                .map_err(anyhow::Error::msg)?;
        anyhow::ensure!(
            schema.layout_groups.is_empty(),
            "expected dense Gemma 4 assistant blocks"
        );
        let tensors = schema
            .common_tensors
            .iter()
            .enumerate()
            .map(|(index, tensor)| {
                let count = tensor.shape.iter().product();
                let integer = |dtype| tensor.dtype == StoredDtypeConstraint::Exact(dtype);
                let packed = storage.and_then(|storage| mlx_fixture_bytes(tensor, storage, index));
                let (dtype, bytes) = if let Some(packed) = packed {
                    packed
                } else if integer(StoredDtype::I64) {
                    (
                        Dtype::I64,
                        (0..count)
                            .flat_map(|id: usize| (id as i64).to_le_bytes())
                            .collect(),
                    )
                } else if integer(StoredDtype::I32) {
                    (
                        Dtype::I32,
                        (0..count)
                            .flat_map(|id: usize| (id as i32).to_le_bytes())
                            .collect(),
                    )
                } else {
                    (
                        Dtype::BF16,
                        dense_values(&tensor.key, &tensor.shape, 32, index)
                            .into_iter()
                            .flat_map(|value| bf16::from_f32(value).to_le_bytes())
                            .collect(),
                    )
                };
                SafeTensor {
                    name: tensor.key.clone(),
                    shape: tensor.shape.clone(),
                    dtype,
                    bytes,
                }
            })
            .collect::<Vec<_>>();
        let assistant = root.join("assistant");
        write_safetensors(&assistant, &config, 1, storage.is_some(), &tensors)?;
        fs::remove_file(assistant.join("tokenizer.json"))?;
        return super::speculative::compare_assistant(&target.checkpoint, &assistant);
    }

    let (_, file_type) = gemma4_gguf_type(encoding)?;
    let mut metadata = gemma4_gguf_metadata(vocab, "gemma4-assistant", file_type);
    for (name, value) in [
        ("vocab_size", vocab as u32),
        ("block_count", 2),
        ("context_length", 128),
        ("embedding_length", 32),
        ("embedding_length_out", 64),
        ("feed_forward_length", 64),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 32),
        ("attention.key_length_swa", 16),
        ("attention.shared_kv_layers", 2),
        ("attention.sliding_window", 5),
        ("nextn_predict_layers", 3),
    ] {
        metadata.insert(format!("gemma4-assistant.{name}"), V::Uint32(value));
    }
    metadata.extend([
        (
            "gemma4-assistant.attention.layer_norm_rms_epsilon".into(),
            V::Float32(1e-6),
        ),
        (
            "gemma4-assistant.attention.sliding_window_pattern".into(),
            V::Array(MetadataArray::Bool([true, false].into())),
        ),
    ]);
    let schema = assistant_gguf_plan(&definition).map_err(anyhow::Error::msg)?;
    let assistant = root.join("assistant.gguf");
    write_gemma4_gguf(&assistant, &metadata, &schema, encoding, 32)?;
    super::speculative::compare_assistant(&target.checkpoint, &assistant)?;
    Ok(())
}

pub(super) fn gemma4_community_assistant(
    root: &Path,
    profile: &str,
    encoding: Encoding,
) -> Result<()> {
    use oi_kit_inference_architectures::gemma4::{
        assistant_gguf_plan, AssistantConfig, AssistantDefinition,
    };

    let (_, local_kv, full_kv, _) = gemma4_publisher_geometry(profile)?;
    let target = gemma4_publisher_gguf(root, profile, Encoding::GgufBf16)?;
    let vocab = target.vocabulary;
    let config = serde_json::json!({
        "model_type": "gemma4_assistant", "backbone_hidden_size": 256,
        "block_size": 5, "use_ordered_embeddings": false, "tie_word_embeddings": true,
        "text_config": {
            "model_type": "gemma4_text", "vocab_size": vocab, "hidden_size": 32,
            "num_hidden_layers": 4, "intermediate_size": 64, "num_attention_heads": 8,
            "num_key_value_heads": local_kv, "num_global_key_value_heads": full_kv,
            "head_dim": 32, "global_head_dim": 64, "rms_norm_eps": 1e-6,
            "max_position_embeddings": 128, "num_kv_shared_layers": 4, "sliding_window": 5,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "rope_parameters": {
                "full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.25, "rope_theta": 1000000.0},
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}
            }
        }
    });
    let args = AssistantConfig::from_json(&serde_json::to_vec(&config)?)?;
    let definition = AssistantDefinition::new(args)?;
    let (_, file_type) = gemma4_gguf_type(encoding)?;
    let mut metadata = gemma4_gguf_metadata(vocab, "gemma4-assistant", file_type);
    for (name, value) in [
        ("block_count", 4),
        ("context_length", 128),
        ("embedding_length", 32),
        ("embedding_length_out", 256),
        ("feed_forward_length", 64),
        ("attention.head_count", 8),
        ("attention.key_length", 64),
        ("attention.key_length_swa", 32),
        ("attention.shared_kv_layers", 4),
        ("attention.sliding_window", 5),
        ("nextn_predict_layers", 4),
    ] {
        metadata.insert(format!("gemma4-assistant.{name}"), V::Uint32(value));
    }
    let heads = if local_kv == full_kv {
        V::Uint32(local_kv)
    } else {
        V::Array(MetadataArray::Uint32(
            [local_kv, local_kv, local_kv, full_kv].into(),
        ))
    };
    metadata.extend([
        ("gemma4-assistant.attention.head_count_kv".into(), heads),
        (
            "gemma4-assistant.attention.layer_norm_rms_epsilon".into(),
            V::Float32(1e-6),
        ),
        (
            "gemma4-assistant.attention.sliding_window_pattern".into(),
            V::Array(MetadataArray::Bool([true, true, true, false].into())),
        ),
    ]);
    let mut schema = assistant_gguf_plan(&definition).map_err(anyhow::Error::msg)?;
    for tensor in &mut schema.common_tensors {
        if let Some(name) = tensor.key.strip_prefix("mtp.") {
            tensor.key = format!("nextn.{name}");
        }
    }
    let assistant = root.join("assistant.gguf");
    write_gemma4_gguf(&assistant, &metadata, &schema, encoding, 32)?;
    super::speculative::compare_assistant(&target.checkpoint, &assistant)
}

pub(super) fn gemma4_dflash(root: &Path, profile: &str, encoding: Encoding) -> Result<()> {
    use oi_kit_inference_architectures::muse::{
        assistant::integration::{MuseAssistantConfig, MuseAssistantParameterDefinition},
        DFlashConfig,
    };
    let (name, query_heads, target_layers, captures) = match profile {
        "26b-a4b" => ("gemma-4-26B-A4B-it", 8, 6, [1, 2, 3, 4, 5, 6]),
        "31b" => ("gemma-4-31B-it", 16, 8, [1, 2, 3, 4, 6, 8]),
        _ => anyhow::bail!("unknown Gemma 4 DFlash target {profile}"),
    };
    let target = gemma4_publisher_gguf_layers(
        root,
        profile,
        Encoding::GgufBf16,
        target_layers,
        GEMMA4_TEXT_CONTEXT,
    )?;
    let (matrix, file_type) = gemma4_gguf_type(encoding)?;
    let mut metadata = gemma4_gguf_metadata(target.vocabulary, "dflash", file_type);
    for (name, value) in [
        ("block_count", 5),
        ("block_size", 16),
        ("context_length", 128),
        ("embedding_length", 256),
        ("feed_forward_length", 512),
        ("attention.head_count", query_heads),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 32),
        ("attention.value_length", 32),
        ("attention.sliding_window", 5),
    ] {
        metadata.insert(format!("dflash.{name}"), V::Uint32(value));
    }
    metadata.extend([
        ("general.name".into(), V::String(name.into())),
        ("tokenizer.ggml.mask_token_id".into(), V::Uint32(4)),
        ("dflash.rope.freq_base".into(), V::Float32(1_000_000.0)),
        (
            "dflash.attention.layer_norm_rms_epsilon".into(),
            V::Float32(1e-6),
        ),
        (
            "dflash.target_layers".into(),
            V::Array(MetadataArray::Int32(captures.into())),
        ),
        (
            "dflash.attention.sliding_window_pattern".into(),
            V::Array(MetadataArray::Bool([true, true, true, true, false].into())),
        ),
    ]);
    let parsed = DFlashConfig::from_gguf_metadata(&metadata.clone().into_iter().collect())?;
    let definition =
        MuseAssistantParameterDefinition::new(&MuseAssistantConfig::GemmaDFlash(parsed))
            .map_err(anyhow::Error::msg)?;
    let schema = definition.gguf_plan().map_err(anyhow::Error::msg)?;
    let assistant = root.join("dflash.gguf");
    write_schema_gguf_with_values(
        &assistant,
        None,
        &metadata,
        &schema,
        |tensor| {
            if tensor.shape.len() == 1 {
                GgmlType::F32
            } else {
                matrix
            }
        },
        |_| None,
    )?;
    super::speculative::compare_assistant(&target.checkpoint, &assistant)
}

pub(super) fn diffusion_gemma_gguf(root: &Path, encoding: Encoding) -> Result<Fixture> {
    use oi_kit_inference_architectures::diffusion_gemma::{gguf_plan, FamilyConfig};
    use oi_kit_inference_checkpoint::schema::TensorRequirement;

    let (main_type, file_type) = match encoding {
        Encoding::GgufBf16 => (GgmlType::Bf16, 32),
        Encoding::Q4Km => (GgmlType::Q4K, 15),
        Encoding::Q5Km => (GgmlType::Q5K, 17),
        Encoding::Q6K => (GgmlType::Q6K, 18),
        Encoding::Q8 => (GgmlType::Q8_0, 7),
        _ => anyhow::bail!("unsupported DiffusionGemma GGUF fixture quantization"),
    };
    let width = 256;
    let mut metadata = BTreeMap::from([
        (
            "general.architecture".into(),
            V::String("diffusion-gemma".into()),
        ),
        ("general.file_type".into(), V::Uint32(file_type)),
        ("diffusion.canvas_length".into(), V::Uint32(4)),
        ("diffusion-gemma.attention.causal".into(), V::Bool(false)),
        (
            "diffusion-gemma.attention.layer_norm_rms_epsilon".into(),
            V::Float32(1e-6),
        ),
        (
            "diffusion-gemma.final_logit_softcapping".into(),
            V::Float32(30.0),
        ),
        (
            "diffusion-gemma.attention.sliding_window_pattern".into(),
            V::Array(MetadataArray::Bool([true, false].into())),
        ),
        (
            "diffusion-gemma.attention.head_count_kv".into(),
            V::Array(MetadataArray::Uint32([2, 1].into())),
        ),
        ("tokenizer.ggml.model".into(), V::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), V::String("llama-bpe".into())),
        (
            "tokenizer.ggml.tokens".into(),
            V::Array(MetadataArray::String(vocabulary().into_iter().collect())),
        ),
        (
            "tokenizer.ggml.merges".into(),
            V::Array(MetadataArray::String([].into())),
        ),
        ("tokenizer.ggml.bos_token_id".into(), V::Uint32(1)),
        ("tokenizer.ggml.eos_token_id".into(), V::Uint32(2)),
    ]);
    for (name, value) in [
        ("vocab_size", VOCAB as u32),
        ("block_count", 2),
        ("context_length", 128),
        ("embedding_length", width),
        ("feed_forward_length", width),
        ("attention.head_count", 8),
        ("attention.key_length", 64),
        ("attention.key_length_swa", 32),
        ("attention.sliding_window", 8),
        ("expert_count", 4),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", width),
    ] {
        metadata.insert(format!("diffusion-gemma.{name}"), V::Uint32(value));
    }
    let full_attention = ["blk.1.attn_k.weight".to_owned()]
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    let config =
        FamilyConfig::from_gguf_metadata(&full_attention, &metadata.clone().into_iter().collect())?;
    let plan = gguf_plan(&config).map_err(anyhow::Error::msg)?;
    let mut constraints = plan.common_tensors.iter().collect::<Vec<_>>();
    for group in &plan.layout_groups {
        let layout = group
            .variants
            .iter()
            .find(|variant| {
                variant
                    .tensors
                    .iter()
                    .any(|tensor| tensor.key.ends_with(".ffn_gate_up_exps.weight"))
            })
            .with_context(|| format!("no fused experts in {}", group.id))?;
        constraints.extend(&layout.tensors);
    }
    let payloads = constraints
        .into_iter()
        .filter(|tensor| {
            tensor.requirement == TensorRequirement::Required || tensor.key == "rope_freqs.weight"
        })
        .enumerate()
        .map(|(index, tensor)| {
            let name = tensor.key.as_str();
            let dimensions = tensor
                .shape
                .iter()
                .rev()
                .map(|&axis| axis as u64)
                .collect::<Vec<_>>();
            let mut values = dense_values(name, &tensor.shape, width as usize, index);
            if name == "rope_freqs.weight" {
                let active = values.len() / 4;
                values[..active].fill(1.0);
                values[active..].fill(1e30);
            }
            let dtype = if tensor.shape.len() == 1 || name.ends_with(".ffn_gate_inp.weight") {
                GgmlType::F32
            } else {
                match (main_type, name) {
                    (
                        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K,
                        "token_embd.weight" | "blk.0.attn_v.weight",
                    ) => GgmlType::Q6K,
                    (GgmlType::Q4K, "self_cond_down.weight") => GgmlType::Q5_0,
                    (GgmlType::Q5K, "self_cond_down.weight") => GgmlType::Q5_1,
                    (GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K, name)
                        if name.ends_with(".ffn_down.weight")
                            || name.ends_with(".ffn_down_exps.weight")
                            || name == "self_cond_down.weight" =>
                    {
                        GgmlType::Q8_0
                    }
                    _ => main_type,
                }
            };
            let bytes = match dtype {
                GgmlType::F32 => values.into_iter().flat_map(f32::to_le_bytes).collect(),
                GgmlType::Bf16 => values
                    .into_iter()
                    .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                    .collect(),
                GgmlType::Q5_0 => pack(&values, dtype, q5_zero_block).1,
                GgmlType::Q5_1 => {
                    pack(&values, dtype, |block, offset, encoded, dense| {
                        let start = encoded.len();
                        q5_zero_block(block, offset, encoded, dense);
                        let scale = f16::from_le_bytes([encoded[start], encoded[start + 1]]);
                        let minimum = f16::from_f32(-16.0 * scale.to_f32());
                        encoded.splice(start + 2..start + 2, minimum.to_le_bytes());
                    })
                    .1
                }
                GgmlType::Q4K | GgmlType::Q5K => {
                    pack(&values, dtype, |block, offset, encoded, dense| {
                        affine_k_block(block, offset, encoded, dense, dtype == GgmlType::Q5K)
                    })
                    .1
                }
                GgmlType::Q6K => pack(&values, dtype, q6k_block).1,
                GgmlType::Q8_0 => pack(&values, dtype, q8_block).1,
                _ => unreachable!("checked fixture encoding"),
            };
            (name, dimensions, dtype, bytes)
        })
        .collect::<Vec<_>>();
    let tensors = payloads
        .iter()
        .map(|(name, dimensions, ggml_type, data)| TensorInput {
            name,
            dimensions,
            ggml_type: *ggml_type,
            data,
        })
        .collect::<Vec<_>>();
    let checkpoint = root.join("diffusion-gemma.gguf");
    Writer::default().write(fs::File::create(&checkpoint)?, &metadata, &tensors)?;
    Ok(Fixture {
        checkpoint: checkpoint.clone(),
        reference_checkpoint: checkpoint,
        format: ArtifactFormat::Gguf,
        encoding,
        family: "diffusion_gemma",
        vocabulary: VOCAB,
        shards: 1,
    })
}

pub(super) fn deepseek_draft_gguf(
    path: &Path,
    args: &oi_kit_inference_architectures::deepseek::V4Args,
    precision: oi_kit_inference_architectures::deepseek::checkpoint::V4GgufDraftPrecision,
) -> Result<oi_kit_inference_gguf::Checkpoint> {
    use oi_kit_inference_architectures::deepseek::checkpoint::{
        resolve_v4_gguf_draft, v4_gguf_draft_plan,
    };
    use oi_kit_inference_checkpoint::schema::GgufTypeConstraint;

    let plan = v4_gguf_draft_plan(args, precision).map_err(anyhow::Error::msg)?;
    let dspark = args.dspark.is_some();
    let mut meta = BTreeMap::from([
        (
            "general.architecture".into(),
            V::String(if dspark { "dflash" } else { "deepseek4" }.into()),
        ),
        ("general.type".into(), V::String("model".into())),
        ("general.file_type".into(), V::Uint32(38)),
    ]);
    let name = if dspark {
        "DeepSeek-V4-Flash-0731"
    } else {
        "DeepSeek-V4-Flash"
    };
    meta.insert("general.name".into(), V::String(name.into()));
    let namespace = if dspark { "dflash" } else { "deepseek4" };
    meta.insert(
        format!("{namespace}.embedding_length"),
        V::Uint32(args.hidden_size as u32),
    );
    meta.insert(format!("{namespace}.expert_gating_func"), V::Uint32(4));
    if let Some(config) = &args.dspark {
        meta.insert(
            "tokenizer.ggml.mask_token_id".into(),
            V::Uint32(config.noise_token_id as u32),
        );

        meta.insert(
            "dflash.block_count".into(),
            V::Uint32(args.num_nextn_predict_layers as u32),
        );
        meta.insert(
            "dflash.block_size".into(),
            V::Uint32(config.block_size as u32),
        );
        let layers = args
            .target_capture_policy
            .as_ref()
            .context("missing DSpark capture policy")?
            .layer_ids()
            .iter()
            .map(|&layer| layer as i32 + 1)
            .collect::<Vec<_>>();
        meta.insert(
            "dflash.target_layers".into(),
            V::Array(MetadataArray::Int32(layers)),
        );
    } else {
        meta.insert(
            "deepseek4.block_count".into(),
            V::Uint32((args.num_hidden_layers + args.num_nextn_predict_layers) as u32),
        );
        meta.insert(
            "deepseek4.nextn_predict_layers".into(),
            V::Uint32(args.num_nextn_predict_layers as u32),
        );
    }
    let payloads = plan
        .common_tensors
        .iter()
        .enumerate()
        .map(|(index, tensor)| {
            let name = tensor.key.as_str();
            let dimensions = tensor
                .shape
                .iter()
                .rev()
                .map(|&axis| axis as u64)
                .collect::<Vec<_>>();
            let count = tensor.shape.iter().product::<usize>();
            let values = || dense_values(name, &tensor.shape, args.hidden_size as usize, index);
            let GgufTypeConstraint::Exact(dtype) = tensor.encoding else {
                unreachable!("published V4 draft encoding")
            };
            let bytes = match dtype {
                GgmlType::F32 => values().into_iter().flat_map(f32::to_le_bytes).collect(),
                GgmlType::Bf16 => values()
                    .into_iter()
                    .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                    .collect(),
                GgmlType::Q8_0 => pack(&values(), dtype, q8_block).1,
                GgmlType::MxFp4 => mxfp4_fixture_bytes(count, index),
                _ => unreachable!("checked V4 draft fixture encoding"),
            };
            (name, dimensions, dtype, bytes)
        })
        .collect::<Vec<_>>();
    let tensors = payloads
        .iter()
        .map(|(name, dimensions, ggml_type, data)| TensorInput {
            name,
            dimensions,
            ggml_type: *ggml_type,
            data,
        })
        .collect::<Vec<_>>();
    Writer::default().write(fs::File::create(path)?, &meta, &tensors)?;
    let checkpoint = oi_kit_inference_gguf::Checkpoint::open(path)?;
    resolve_v4_gguf_draft(&checkpoint, args, precision).map_err(anyhow::Error::msg)?;
    Ok(checkpoint)
}

fn mxfp4_fixture_bytes(count: usize, index: usize) -> Vec<u8> {
    (0..count / 32)
        .flat_map(|block| {
            let mut bytes = [120; 17];
            for (offset, code) in bytes.iter_mut().skip(1).enumerate() {
                let lo = 1 + (offset * 13 + block + index) % 7;
                let hi = 9 + (offset * 7 + offset / 3 + block + index) % 7;
                *code = (lo | (hi << 4)) as u8;
            }
            bytes
        })
        .collect()
}

fn nvfp4_fixture_bytes(elements: usize, salt: usize) -> Vec<u8> {
    (0..elements / 64)
        .flat_map(|block| {
            let mut bytes = [0x18; 36];
            for (offset, code) in bytes.iter_mut().skip(4).enumerate() {
                let low = 1 + (offset * 13 + block + salt) % 7;
                let high = 9 + (offset * 7 + offset / 3 + block + salt) % 7;
                *code = (low | (high << 4)) as u8;
            }
            bytes
        })
        .collect()
}

pub(super) fn write_schema_gguf(
    path: &Path,
    metadata: &BTreeMap<String, V>,
    schema: &GgufCheckpointPlan,
    encoding: impl Fn(&GgufTensorConstraint) -> GgmlType,
) -> Result<()> {
    write_schema_gguf_shards(path, None, metadata, schema, encoding)
}

pub(super) fn write_schema_gguf_shards(
    path: &Path,
    second: Option<&Path>,
    metadata: &BTreeMap<String, V>,
    schema: &GgufCheckpointPlan,
    encoding: impl Fn(&GgufTensorConstraint) -> GgmlType,
) -> Result<()> {
    write_schema_gguf_with_values(path, second, metadata, schema, encoding, |_| None)
}

pub(super) fn write_schema_gguf_with_values(
    path: &Path,
    second: Option<&Path>,
    metadata: &BTreeMap<String, V>,
    schema: &GgufCheckpointPlan,
    encoding: impl Fn(&GgufTensorConstraint) -> GgmlType,
    override_values: impl Fn(&GgufTensorConstraint) -> Option<Vec<f32>>,
) -> Result<()> {
    let payloads = schema
        .common_tensors
        .iter()
        .enumerate()
        .map(|(index, tensor)| {
            let shape = &tensor.shape;
            let name = tensor.key.as_str();
            let dimensions = shape
                .iter()
                .rev()
                .map(|&axis| axis as u64)
                .collect::<Vec<_>>();
            let mut dtype = encoding(tensor);
            let (block, _) = dtype.block_and_bytes()?;
            if !tensor.encoding.accepts(dtype)
                || block > 1
                    && !shape
                        .last()
                        .is_some_and(|axis| axis.is_multiple_of(block as usize))
            {
                dtype = GgmlType::F32;
            }
            let generated = iter_dense_values(name, shape, 64, index);
            let elements = generated.len();
            let values = override_values(tensor);
            if let Some(values) = &values {
                anyhow::ensure!(values.len() == elements, "wrong value count at {name}");
            }
            let generated_count = if values.is_some() { 0 } else { elements };
            let values = values
                .into_iter()
                .flatten()
                .chain(generated.take(generated_count));
            let bytes = match dtype {
                GgmlType::F32 => values.into_iter().flat_map(f32::to_le_bytes).collect(),
                GgmlType::Bf16 => values
                    .into_iter()
                    .flat_map(|x| bf16::from_f32(x).to_le_bytes())
                    .collect(),
                GgmlType::F16 => values
                    .into_iter()
                    .flat_map(|x| half::f16::from_f32(x).to_le_bytes())
                    .collect(),
                GgmlType::Q8_0 => pack(&values.collect::<Vec<_>>(), dtype, q8_block).1,
                GgmlType::Q2_0 => pack(&values.collect::<Vec<_>>(), dtype, q2_zero_block).1,
                GgmlType::Q4_0 => pack(&values.collect::<Vec<_>>(), dtype, q4_zero_block).1,
                GgmlType::Q4_1 | GgmlType::Q5_1 => {
                    pack(
                        &values.collect::<Vec<_>>(),
                        dtype,
                        |block, _, packed, dense| {
                            legacy_affine_block(block, packed, dense, dtype == GgmlType::Q5_1)
                        },
                    )
                    .1
                }
                GgmlType::Q5_0 => pack(&values.collect::<Vec<_>>(), dtype, q5_zero_block).1,
                GgmlType::Q2K => pack(&values.collect::<Vec<_>>(), dtype, q2k_block).1,
                GgmlType::Q3K => pack(&values.collect::<Vec<_>>(), dtype, q3k_block).1,
                GgmlType::Q4K | GgmlType::Q5K => {
                    pack(
                        &values.collect::<Vec<_>>(),
                        dtype,
                        |block, index, packed, dense| {
                            affine_k_block(block, index, packed, dense, dtype == GgmlType::Q5K)
                        },
                    )
                    .1
                }
                GgmlType::Q6K => pack(&values.collect::<Vec<_>>(), dtype, q6k_block).1,
                GgmlType::NvFp4 => nvfp4_fixture_bytes(elements, index),
                GgmlType::F8E4M3 => (0..elements)
                    .map(|offset| [0x24, 0x2d, 0xae, 0x30, 0xb5, 0x25, 0xb0][(offset + index) % 7])
                    .collect(),
                GgmlType::MxFp4 => mxfp4_fixture_bytes(elements, index),
                GgmlType::IQ4NL => {
                    // Mix codes across blocks to exercise the codebook without
                    // repeating whole matrix rows, including token readouts.
                    (0..elements / 32)
                        .flat_map(|block| {
                            let mut data = [0; 18];
                            data[..2]
                                .copy_from_slice(&half::f16::from_f32(1.0 / 2048.0).to_le_bytes());
                            for (offset, cell) in data[2..].iter_mut().enumerate() {
                                *cell = fixture_pattern(block * 16 + offset, index) as u8;
                            }
                            data
                        })
                        .collect()
                }
                dtype if dtype.is_iq() => iq_fixture_bytes(dtype, elements, index)?,
                _ => bail!("unsupported fixture GGUF encoding at {name}: {dtype:?}"),
            };
            Ok((name, dimensions, dtype, bytes))
        })
        .collect::<Result<Vec<_>>>()?;
    let inputs = payloads
        .iter()
        .map(|(name, dimensions, ggml_type, data)| TensorInput {
            name,
            dimensions,
            ggml_type: *ggml_type,
            data,
        })
        .collect::<Vec<_>>();
    let writer = Writer::default();
    if let Some(second) = second {
        let mut shard_metadata = metadata.clone();
        shard_metadata.insert("split.no".into(), V::Uint16(0));
        shard_metadata.insert("split.count".into(), V::Uint16(2));
        shard_metadata.insert(
            "split.tensors.count".into(),
            V::Int32(inputs.len().try_into()?),
        );
        let (first_inputs, second_inputs) = inputs.split_at(inputs.len().div_ceil(2));
        writer.write(fs::File::create(path)?, &shard_metadata, first_inputs)?;
        shard_metadata.insert("split.no".into(), V::Uint16(1));
        writer.write(fs::File::create(second)?, &shard_metadata, second_inputs)?;
    } else {
        writer.write(fs::File::create(path)?, metadata, &inputs)?;
    }
    Ok(())
}

fn legacy_affine_block(block: &[f32], packed: &mut Vec<u8>, dense: &mut Vec<u8>, five_bit: bool) {
    let min = block.iter().copied().fold(f32::INFINITY, f32::min);
    let max = block.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let max_code = if five_bit { 31.0 } else { 15.0 };
    let scale = f16::from_f32(((max - min) / max_code).max(1.0 / 32768.0));
    let min = f16::from_f32(min);
    let mut low = [0; 16];
    let mut high = 0u32;
    for (offset, &value) in block.iter().enumerate() {
        let code = ((value - min.to_f32()) / scale.to_f32())
            .round()
            .clamp(0.0, max_code) as u8;
        low[offset % 16] |= (code & 15) << (offset / 16 * 4);
        high |= u32::from(code >> 4) << offset;
        dense.extend((f32::from(code) * scale.to_f32() + min.to_f32()).to_le_bytes());
    }
    packed.extend(scale.to_le_bytes());
    packed.extend(min.to_le_bytes());
    if five_bit {
        packed.extend(high.to_le_bytes());
    }
    packed.extend(low);
}

fn iq_fixture_bytes(dtype: GgmlType, elements: usize, salt: usize) -> Result<Vec<u8>> {
    let (block_values, block_bytes) = dtype.block_and_bytes()?;
    let block_bytes = block_bytes as usize;
    let mut output = vec![0; elements / block_values as usize * block_bytes];
    for (index, block) in output.chunks_exact_mut(block_bytes).enumerate() {
        for (offset, byte) in block.iter_mut().enumerate() {
            *byte = (37 * offset + 13 * index + 29 * salt) as u8;
        }
        let scale = f16::from_f32((1 + (salt + index) % 3) as f32 / 32768.0);
        if dtype == GgmlType::IQ1M {
            // IQ1_M stores one nibble of the shared half scale in each word.
            for (shift, high) in block[49..].iter_mut().step_by(2).enumerate() {
                *high = (*high & 15) | (((scale.to_bits() >> (shift * 4)) as u8 & 15) << 4);
            }
        } else {
            block[..2].copy_from_slice(&scale.to_le_bytes());
        }
    }
    Ok(output)
}

/// Decode a generated GGUF tensor for a native parameter view.
pub(super) fn decode_gguf_tensor(
    materializer: &mut oi_kit_inference_gguf::TensorMaterializer,
    name: &str,
) -> Result<Vec<f32>> {
    use oi_kit_inference_gguf::{BlockDecoder, Endian, GgmlType};

    let payload = materializer.raw_tensor(name)?;
    let bytes = payload.data();
    let endian = payload.endian();
    let dtype = payload.descriptor().ggml_type;
    Ok(match (dtype, endian) {
        (GgmlType::F32, Endian::Little) => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect(),
        (GgmlType::Bf16, Endian::Little) => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(|word| half::bf16::from_le_bytes(word).to_f32())
            .collect(),
        _ => {
            let decoder = BlockDecoder::new(dtype, endian)?;
            let mut values = vec![0.0; decoder.output_len(bytes.len())?];
            decoder.decode_into(bytes, &mut values)?;
            values
        }
    })
}
