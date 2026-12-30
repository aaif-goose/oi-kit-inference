#[cfg(feature = "audio")]
#[path = "voice_observations.rs"]
mod observations;
#[path = "voice_sparse.rs"]
mod sparse;

use anyhow::{ensure, Context, Result};
use oi_kit_inference_architectures::{
    configuration::{resolve_model_config, MODEL_CONFIGURATIONS},
    voicechat::config::VoiceChatConfig,
};
use oi_kit_inference_checkpoint::{schema::StoredDtypeConstraint, StoredDtype};
use oi_kit_inference_core::artifact::{
    inspect_artifact_metadata, ArtifactMetadata, CheckpointMetadata, MetadataProvenance,
    SafetensorsHeader,
};
use serde_json::{json, Value};
use std::{collections::BTreeMap, fs, path::Path};

const OFFICIAL_CONFIG: &str = include_str!(
    "../../../../oi-kit-inference-architectures/src/voicechat/fixtures/official-inference-config.json"
);

pub(super) fn admit(root: &Path, bits: Option<u32>) -> Result<()> {
    sparse_artifact(root, bits, None)
}

pub(super) fn facade_artifact(root: &Path, bits: Option<u32>, host_layerwise: bool) -> Result<()> {
    sparse_artifact(root, bits, Some(host_layerwise))
}

fn sparse_artifact(root: &Path, bits: Option<u32>, facade: Option<bool>) -> Result<()> {
    use oi_kit_inference_architectures::voicechat::{
        artifact::{AdmittedVoiceChatSource, VoiceChatArtifactPlan},
        checkpoint::Component,
    };
    use std::{
        collections::BTreeSet,
        io::{Seek as _, SeekFrom, Write as _},
    };

    // Sparse files preserve the full physical geometry without allocating payloads.
    let mut config: Value = serde_json::from_str(OFFICIAL_CONFIG)?;
    let shards = match bits {
        None => 1,
        Some(4) => 2,
        Some(8) => 3,
        Some(bits) => anyhow::bail!("unexpected VoiceChat affine bit width {bits}"),
    };
    if let Some(bits) = bits {
        let released = resolve_model_config(&config)?;
        let mut modules = released
            .architecture
            .checkpoint()
            .common_tensors
            .iter()
            .filter_map(|tensor| {
                let name = tensor.key.strip_suffix(".weight")?;
                let fixed = matches!(
                    name,
                    "stt_model.embed_tokens" | "stt_model.lm_head" | "stt_model.function_head"
                );
                let layer = name
                    .strip_prefix("stt_model.llm.layers.")
                    .and_then(|local| local.split_once(".mixer."))
                    .is_some_and(|(_, projection)| {
                        matches!(
                            projection,
                            "in_proj"
                                | "out_proj"
                                | "up_proj"
                                | "down_proj"
                                | "q_proj"
                                | "k_proj"
                                | "v_proj"
                                | "o_proj"
                        )
                    });
                (fixed || layer).then(|| (name.to_owned(), json!({"group_size":64, "bits":bits})))
            })
            .collect::<serde_json::Map<_, _>>();
        ensure!(
            modules.len() == 123,
            "unexpected published affine projection count"
        );
        modules.insert("group_size".into(), 64.into());
        modules.insert("bits".into(), bits.into());
        config["quantization"] = Value::Object(modules);
    }
    let voicechat = VoiceChatConfig::from_value(&config)?;
    let plan = oi_kit_inference_architectures::voicechat::checkpoint::safetensors_plan(
        &voicechat,
        &voicechat.linear_formats,
    )
    .map_err(anyhow::Error::msg)?;
    let mut index = BTreeMap::new();
    let mut headers = Vec::with_capacity(shards);
    let mut patches = BTreeMap::new();
    let controls = generated_controls(voicechat.tts.codebook_size as i64);
    let mut weights = BTreeMap::new();
    for shard in 0..shards {
        let name = if shards == 1 {
            "model.safetensors".to_owned()
        } else {
            format!("model-{:05}-of-{shards:05}.safetensors", shard + 1)
        };
        let mut descriptors = BTreeMap::new();
        let mut offset = 0u64;
        for tensor in plan.common_tensors.iter().skip(shard).step_by(shards) {
            let (dtype, width): (&str, u64) = match tensor.dtype {
                StoredDtypeConstraint::Exact(StoredDtype::I64) => ("I64", 8),
                StoredDtypeConstraint::Exact(StoredDtype::U32) => ("U32", 4),
                _ if bits.is_none() || tensor.linear_companion.is_some() => ("F32", 4),
                _ => ("BF16", 2),
            };
            let end = tensor
                .shape
                .iter()
                .try_fold(width, |len, &axis| len.checked_mul(axis as u64))
                .and_then(|len| offset.checked_add(len))
                .context("generated VoiceChat length overflow")?;
            descriptors.insert(
                &tensor.key,
                json!({
                    "dtype":dtype,"shape":tensor.shape,"data_offsets":[offset,end]
                }),
            );
            index.insert(&tensor.key, name.clone());
            if let Some(bytes) = controls.get(tensor.key.as_str()) {
                ensure!(bytes.len() as u64 == end - offset);
                patches
                    .entry(name.clone())
                    .or_insert_with(Vec::new)
                    .push((offset, bytes));
            } else {
                weights
                    .entry(name.clone())
                    .or_insert_with(Vec::new)
                    .push((offset, tensor, dtype));
            }
            offset = end;
        }
        let mut payload = serde_json::to_vec(&descriptors)?;
        payload.resize(payload.len().next_multiple_of(8), b' ');
        let mut bytes = (payload.len() as u64).to_le_bytes().to_vec();
        bytes.extend(payload);
        headers.push(SafetensorsHeader {
            member: name,
            file_len: bytes.len() as u64 + offset,
            bytes,
        });
    }
    let config_bytes = serde_json::to_vec(&config)?;
    let index_bytes = (shards > 1)
        .then(|| serde_json::to_vec(&json!({"weight_map":index})))
        .transpose()?;
    fs::write(root.join("config.json"), &config_bytes)?;
    if let Some(index) = &index_bytes {
        fs::write(root.join("model.safetensors.index.json"), index)?;
    }
    for header in &headers {
        let mut file = fs::File::create(root.join(&header.member))?;
        file.write_all(&header.bytes)?;
        file.set_len(header.file_len)?;
        for &(offset, tensor, dtype) in weights.get(&header.member).into_iter().flatten() {
            sparse::write(
                &mut file,
                header.bytes.len() as u64 + offset,
                &tensor.key,
                &tensor.shape,
                dtype,
                bits,
                false,
            )?;
        }
        for &(offset, bytes) in patches.get(&header.member).into_iter().flatten() {
            file.seek(SeekFrom::Start(header.bytes.len() as u64 + offset))?;
            file.write_all(bytes)?;
        }
    }
    if let Some(host_layerwise) = facade {
        return exercise_facade_artifact(
            root,
            oi_kit_inference::api::realtime::RealtimeArtifactRequest::safetensors(root),
            &config,
            &config_bytes,
            &controls,
            Some(host_layerwise),
            None,
        );
    }
    let sources = AdmittedVoiceChatSource::safetensors(root, &voicechat)?;
    let physical = VoiceChatArtifactPlan::new(
        &voicechat,
        vec![sources],
        None,
        BTreeSet::from([
            Component::Perception,
            Component::Backbone,
            Component::FunctionHead,
            Component::Rnnt,
            Component::Tts,
            Component::CodecEncoder,
            Component::CodecDecoder,
            Component::CodecQuantizer,
            Component::Controls,
        ]),
    )?;
    ensure!(physical
        .parameters()
        .contains_key("stt_model.function_head.weight"));
    let metadata = ArtifactMetadata {
        provenance: MetadataProvenance {
            source: "generated/voicechat".into(),
            revision: "fixture".into(),
        },
        checkpoint: CheckpointMetadata::SafeTensors {
            config: config_bytes.clone(),
            index: index_bytes,
            headers,
        },
        sidecars: BTreeMap::new(),
    };
    let inspected = inspect_artifact_metadata(&metadata, &MODEL_CONFIGURATIONS)?;
    let tensors = inspected.tensors().descriptors().collect::<Vec<_>>();
    let packed = tensors
        .iter()
        .filter(|t| t.dtype == oi_kit_inference_core::checkpoint::TensorDtype::U32)
        .count();
    ensure!(tensors.len() == if bits.is_some() { 1632 + 246 } else { 1632 });
    ensure!(packed == if bits.is_some() { 123 } else { 0 });
    println!(
        "admitted {} VoiceChat tensor descriptors, including {packed} affine weights",
        tensors.len()
    );
    exercise_facade_artifact(
        root,
        oi_kit_inference::api::realtime::RealtimeArtifactRequest::safetensors(root),
        &config,
        &config_bytes,
        &controls,
        None,
        None,
    )
}

pub(super) fn facade_gguf(root: &Path, split: bool) -> Result<()> {
    use oi_kit_inference::api::realtime::{
        RealtimeArtifactRequest, RealtimeArtifactSource, RealtimeAssetDirectories,
    };
    use oi_kit_inference_architectures::voicechat::checkpoint::GgufLayout;

    let config: Value = serde_json::from_str(OFFICIAL_CONFIG)?;
    let voicechat = VoiceChatConfig::from_value(&config)?;
    let controls = generated_controls(voicechat.tts.codebook_size as i64);
    let complete = root.join("voicechat.gguf");
    let metadata = config
        .as_object()
        .context("missing VoiceChat config")?
        .iter()
        .map(|(field, value)| {
            Ok((
                format!("voicechat.config.{field}"),
                oi_kit_inference_gguf::MetadataValue::String(serde_json::to_string(value)?),
            ))
        })
        .collect::<Result<GgufMetadata>>()?;
    sparse_gguf(
        &complete,
        &voicechat,
        GgufLayout::Complete,
        metadata,
        &controls,
    )?;

    let (source, split_digests) = if split {
        let perception = root.join("perception.gguf");
        let backbone = root.join("backbone.gguf");
        let function_head = root.join("function.gguf");
        let tts = root.join("tts.gguf");
        let tokenizer = split_tokenizer_metadata();
        let tokenizer_sha256 = tokenizer_digests(&tokenizer);
        let tables = split_character_tables();
        let character_sha256 = std::array::from_fn(|i| hash(&tables[i].1));
        for (path, layout) in [
            (&perception, GgufLayout::Perception),
            (&backbone, GgufLayout::Backbone),
            (&function_head, GgufLayout::FunctionHead),
            (&tts, GgufLayout::Tts),
        ] {
            let metadata = if layout == GgufLayout::Backbone {
                tokenizer.clone()
            } else {
                BTreeMap::new()
            };
            let mut values = controls.clone();
            if layout == GgufLayout::Tts {
                values.extend(tables.iter().cloned());
            }
            sparse_gguf(path, &voicechat, layout, metadata, &values)?;
        }
        let source = RealtimeArtifactSource::SplitGguf {
            perception,
            backbone,
            function_head,
            tts,
            companion: complete,
        };
        (source, Some((tokenizer_sha256, character_sha256)))
    } else {
        (RealtimeArtifactSource::Gguf { path: complete }, None)
    };
    let request = RealtimeArtifactRequest {
        source,
        assets: RealtimeAssetDirectories {
            model: Some(root.to_owned()),
            ..Default::default()
        },
        prepared_checkpoint_cache: None,
    };
    let config_bytes = serde_json::to_vec(&config)?;
    exercise_facade_artifact(
        root,
        request,
        &config,
        &config_bytes,
        &controls,
        Some(false),
        split_digests,
    )
}

fn sparse_gguf(
    path: &Path,
    config: &VoiceChatConfig,
    layout: oi_kit_inference_architectures::voicechat::checkpoint::GgufLayout,
    extra: GgufMetadata,
    controls: &BTreeMap<&'static str, Vec<u8>>,
) -> Result<()> {
    use oi_kit_inference_architectures::voicechat::checkpoint::{
        gguf_plan, parameter_sources, GgufLayout,
    };
    use oi_kit_inference_checkpoint::schema::GgufTypeConstraint;
    use oi_kit_inference_gguf::{
        Checkpoint, GgmlType, MetadataArray, MetadataValue as V, TensorLayoutInput, Writer,
    };
    use std::io::{Seek, SeekFrom, Write};

    let plan = gguf_plan(config, layout).map_err(anyhow::Error::msg)?;
    let published = match layout {
        GgufLayout::Complete => include_str!("../../../../oi-kit-inference-architectures/tests/fixtures/voicechat/gguf-q4-metadata.json"),
        GgufLayout::Perception => include_str!("../../../../oi-kit-inference-architectures/tests/fixtures/voicechat/gguf-0-metadata.json"),
        GgufLayout::FunctionHead => include_str!("../../../../oi-kit-inference-architectures/tests/fixtures/voicechat/gguf-1-metadata.json"),
        GgufLayout::Backbone => include_str!("../../../../oi-kit-inference-architectures/tests/fixtures/voicechat/gguf-2-metadata.json"),
        GgufLayout::Tts => include_str!("../../../../oi-kit-inference-architectures/tests/fixtures/voicechat/gguf-3-metadata.json"),
    };
    let mut metadata = BTreeMap::new();
    for (key, value) in serde_json::from_str::<BTreeMap<String, Value>>(published)? {
        let value = match value {
            Value::String(value) => V::String(value),
            Value::Bool(value) => V::Bool(value),
            Value::Number(value) if value.is_i64() => V::Int64(value.as_i64().unwrap()),
            Value::Number(value) => {
                V::Float32(value.as_f64().context("missing real metadata")? as f32)
            }
            Value::Array(values) => V::Array(MetadataArray::Int32(
                values
                    .iter()
                    .map(|value| {
                        i32::try_from(value.as_i64().context("missing integer metadata")?)
                            .map_err(anyhow::Error::from)
                    })
                    .collect::<Result<_>>()?,
            )),
            _ => anyhow::bail!("unsupported VoiceChat GGUF metadata {key}"),
        };
        metadata.insert(key, value);
    }
    metadata.extend(extra);
    let dimensions: Vec<Vec<u64>> = plan
        .common_tensors
        .iter()
        .map(|tensor| tensor.shape.iter().rev().map(|&axis| axis as u64).collect())
        .collect();
    let tensors = plan
        .common_tensors
        .iter()
        .zip(&dimensions)
        .map(|(tensor, dimensions)| {
            let ggml_type = match tensor.encoding {
                GgufTypeConstraint::Exact(encoding) => encoding,
                _ => GgmlType::F16,
            };
            TensorLayoutInput {
                name: &tensor.key,
                dimensions,
                ggml_type,
            }
        })
        .collect::<Vec<_>>();
    let params = parameter_sources(config, Some(layout)).map_err(anyhow::Error::msg)?;
    let mut patches = BTreeMap::new();
    let mut sources = BTreeMap::new();
    for (canonical, declaration) in &params {
        if let [key] = declaration.recipe.source_keys().as_slice() {
            let shifted = matches!(
                declaration.recipe,
                oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe::SubtractOne { .. }
            );
            sources.insert((*key).to_owned(), (canonical.as_str(), shifted));
            if let Some(bytes) = controls.get(canonical.as_str()) {
                patches.insert((*key).to_owned(), bytes.as_slice());
            }
        }
    }

    let mut file = fs::File::create(path)?;
    let len = Writer::default().write_header(&mut file, &metadata, &tensors)?;
    file.set_len(len)?;
    let shapes = plan
        .common_tensors
        .iter()
        .map(|t| (t.key.as_str(), &t.shape))
        .collect::<BTreeMap<_, _>>();
    for tensor in Checkpoint::open(path)?.tensors() {
        let descriptor = tensor.descriptor();
        let name = descriptor.name.as_str();
        if let Some(bytes) = patches
            .get(name)
            .copied()
            .or_else(|| controls.get(name).map(Vec::as_slice))
        {
            file.seek(SeekFrom::Start(descriptor.data_offset))?;
            if descriptor.ggml_type == GgmlType::I32 {
                ensure!(descriptor.byte_len * 2 == bytes.len() as u64);
                for value in bytes.chunks_exact(8) {
                    file.write_all(&value[..4])?;
                }
            } else {
                ensure!(descriptor.byte_len == bytes.len() as u64);
                file.write_all(bytes)?;
            }
        } else if name.ends_with(".ssm_a") {
            ensure!(descriptor.ggml_type == GgmlType::F32);
            file.seek(SeekFrom::Start(descriptor.data_offset))?;
            for _ in 0..descriptor.element_count()? {
                file.write_all(&(-1.0f32).to_le_bytes())?;
            }
        } else {
            let &(key, shifted) = sources
                .get(name)
                .with_context(|| format!("no VoiceChat source for {name}"))?;
            sparse::write(
                &mut file,
                descriptor.data_offset,
                key,
                shapes[name],
                &format!("{:?}", descriptor.ggml_type),
                None,
                shifted,
            )?;
        }
    }
    Ok(())
}

type GgufMetadata = BTreeMap<String, oi_kit_inference_gguf::MetadataValue>;
type SplitDigests = ([String; 4], [String; 2]);

fn split_tokenizer_metadata() -> GgufMetadata {
    use oi_kit_inference_gguf::{MetadataArray as A, MetadataStrings, MetadataValue as V};
    let mut types = vec![1; 131072];
    for id in [1, 2, 12, 20, 21, 22] {
        types[id] = 3;
    }
    BTreeMap::from([
        (
            "tokenizer.ggml.tokens".into(),
            V::Array(A::String(
                MetadataStrings::from_iter(generated_vocabulary()),
            )),
        ),
        (
            "tokenizer.ggml.merges".into(),
            V::Array(A::String(MetadataStrings::from_iter(std::iter::repeat_n(
                "g e", 269443,
            )))),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            V::Array(A::Int32(types)),
        ),
        (
            "tokenizer.chat_template".into(),
            V::String("{{ messages[0].content }}".into()),
        ),
        ("tokenizer.ggml.model".into(), V::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), V::String("tekken".into())),
        ("tokenizer.ggml.bos_token_id".into(), V::Int32(1)),
        ("tokenizer.ggml.eos_token_id".into(), V::Int32(2)),
        ("tokenizer.ggml.padding_token_id".into(), V::Int32(12)),
        ("tokenizer.ggml.add_bos_token".into(), V::Bool(false)),
        ("tokenizer.ggml.add_eos_token".into(), V::Bool(false)),
    ])
}

fn tokenizer_digests(metadata: &GgufMetadata) -> [String; 4] {
    let ordered_strings = |key: &str| {
        let values = metadata[key].as_strings().expect("generated string array");
        let mut bytes = (values.len() as u64).to_le_bytes().to_vec();
        for value in values.iter() {
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        }
        hash(&bytes)
    };
    let types = metadata["tokenizer.ggml.token_type"]
        .to_i64_vec()
        .expect("generated token types");
    let mut type_bytes = (types.len() as u64).to_le_bytes().to_vec();
    type_bytes.extend(types.into_iter().flat_map(i64::to_le_bytes));
    [
        ordered_strings("tokenizer.ggml.tokens"),
        ordered_strings("tokenizer.ggml.merges"),
        hash(&type_bytes),
        hash(
            metadata["tokenizer.chat_template"]
                .as_str()
                .expect("generated chat template")
                .as_bytes(),
        ),
    ]
}

fn split_character_tables() -> [(&'static str, Vec<u8>); 2] {
    use oi_kit_inference_architectures::voicechat::controls::VOICECHAT_SPLIT_CHARACTER_BUFFERS;
    let [ids, offsets] = VOICECHAT_SPLIT_CHARACTER_BUFFERS;
    let tokens = generated_vocabulary();
    let alphabet = tokens
        .iter()
        .filter_map(|s| {
            let mut chars = s.chars();
            let first = chars.next()?;
            chars.next().is_none().then_some(first)
        })
        .enumerate()
        .map(|(id, ch)| (ch, id as i64))
        .collect::<BTreeMap<_, _>>();
    let mut ids_bytes = Vec::with_capacity(ids.values * 8);
    let mut offsets_bytes = Vec::with_capacity(offsets.values * 8);
    offsets_bytes.extend_from_slice(&0i64.to_le_bytes());
    for token in tokens {
        for ch in token.chars() {
            ids_bytes.extend_from_slice(&alphabet[&ch].to_le_bytes());
        }
        offsets_bytes.extend_from_slice(&((ids_bytes.len() / 8) as i64).to_le_bytes());
    }
    [(ids.key, ids_bytes), (offsets.key, offsets_bytes)]
}

fn hash(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn generated_controls(cardinality: i64) -> BTreeMap<&'static str, Vec<u8>> {
    use oi_kit_inference_architectures::voicechat::controls::VOICECHAT_INTEGER_BUFFERS;
    let vocab = VOICECHAT_INTEGER_BUFFERS[3].values;
    let mut special = vec![0; vocab];
    special[1] = 1;
    // The base vocabulary uses EOS 12. The live text channel overrides
    // EOS to 2 without rewriting the saved TTS conditioning buffers.
    special[12] = 2;
    let continuation = generated_vocabulary()
        .iter()
        .map(|token| i64::from(!token.starts_with(['Ġ', '▁', '<'])))
        .chain([0])
        .collect();
    VOICECHAT_INTEGER_BUFFERS
        .into_iter()
        .zip([
            vec![cardinality, cardinality + 1, cardinality + 2],
            vec![0; 31],
            vec![vocab as i64 - 1],
            special,
            continuation,
            vec![vocab as i64],
        ])
        .map(|(entry, values)| {
            (
                entry.key,
                values.into_iter().flat_map(i64::to_le_bytes).collect(),
            )
        })
        .collect()
}

fn generated_vocabulary() -> Vec<String> {
    let mut vocabulary = (0..131072)
        .map(|id| format!("g{id:05}"))
        .collect::<Vec<_>>();
    for (id, token) in [
        (0, "<unk>"),
        (1, "<s>"),
        (2, "</s>"),
        (286, "ge"),
        (300, "<generated_300>"),
        (1094, "^"),
        (1036, "$"),
    ] {
        vocabulary[id] = token.into();
    }
    for (id, token) in vocabulary[..32].iter_mut().enumerate().skip(3) {
        *token = format!("<SPECIAL_{id:02}>");
    }
    let characters = (' '..='~')
        .filter(|ch| !matches!(ch, '^' | '$'))
        .chain((0x100..).filter_map(char::from_u32))
        .take(254);
    for (id, ch) in (32..).zip(characters) {
        vocabulary[id] = ch.to_string();
    }
    // Keep the published split table geometry. Every generated character
    // appears in the single-character alphabet, including the suffix.
    let target =
        oi_kit_inference_architectures::voicechat::controls::VOICECHAT_SPLIT_CHARACTER_BUFFERS[0]
            .values;
    let count = vocabulary.iter().map(|s| s.chars().count()).sum::<usize>();
    for token in vocabulary
        .iter_mut()
        .filter(|s| s.starts_with('g') && s.len() > 2)
        .take(target - count)
    {
        token.push('x');
    }
    vocabulary
}

fn exercise_facade_artifact(
    root: &Path,
    mut request: oi_kit_inference::api::realtime::RealtimeArtifactRequest,
    config: &Value,
    config_bytes: &[u8],
    controls: &BTreeMap<&'static str, Vec<u8>>,
    host_layerwise: Option<bool>,
    split: Option<SplitDigests>,
) -> Result<()> {
    use oi_kit_inference::api::realtime::{
        prepare_realtime_model, prepare_voicechat_model_with_manifest,
        prepare_voicechat_split_model_with_manifest, PreparedRealtimeArtifact,
        VoiceChatArtifactManifest, VoiceChatSplitArtifactManifest,
    };
    use oi_kit_inference_architectures::voicechat::{
        assets::{VoiceChatAssetRole as Role, VOICECHAT_ASSET_REQUESTS, VOICECHAT_BASE_MODEL},
        components::PreparedVoiceChatConstruction,
        controls::VOICECHAT_INTEGER_BUFFERS,
    };
    use std::sync::OnceLock;

    let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .context("missing workspace")?;
    let path = workspace.join(
        "oi-kit-inference-architectures/src/voicechat/fixtures/community-inference-config.json",
    );
    let mut backbone = serde_json::from_slice::<Value>(&fs::read(path)?)?["text_config"].clone();
    backbone["eos_token_id"] = 12.into();
    let base_root = root.join("text-backbone");
    fs::create_dir(&base_root)?;
    let vocabulary = generated_vocabulary();
    super::fixtures::write_fixture_tokenizer(&base_root, vocabulary)?;
    let rnnt = config
        .pointer("/_rnnt_merge_info/joint_config/vocabulary")
        .and_then(Value::as_array)
        .context("missing fixture RNNT vocabulary")?;
    let mut rnnt_model = Vec::new();
    for (index, token) in rnnt.iter().enumerate() {
        let token = token.as_str().context("invalid RNNT token")?.as_bytes();
        let mut piece = Vec::new();
        protobuf_bytes(&mut piece, 0x0a, token);
        if index == 0 {
            piece.extend([0x18, 2]);
        }
        protobuf_bytes(&mut rnnt_model, 0x0a, &piece);
    }
    let assets = [
        config_bytes.to_vec(),
        serde_json::to_vec(&backbone)?,
        fs::read(base_root.join("tokenizer.json"))?,
        serde_json::to_vec(&json!({"bos_token":"<s>","eos_token":"</s>"}))?,
        rnnt_model,
        serde_json::to_vec(&json!({"unk_token":"<unk>"}))?,
        serde_json::to_vec(&rnnt)?,
    ];
    static ASSET_DIGESTS: OnceLock<[String; 7]> = OnceLock::new();
    static CONTROL_DIGESTS: OnceLock<[String; 6]> = OnceLock::new();
    let asset_digests = ASSET_DIGESTS.get_or_init(|| std::array::from_fn(|i| hash(&assets[i])));
    let control_digests = CONTROL_DIGESTS
        .get_or_init(|| std::array::from_fn(|i| hash(&controls[VOICECHAT_INTEGER_BUFFERS[i].key])));
    let pins = VoiceChatArtifactManifest {
        assets: std::array::from_fn(|i| {
            let mut request = VOICECHAT_ASSET_REQUESTS[i];
            request.model = "generated/voicechat";
            request.revision = "fixture-v1";
            request.byte_len = assets[i].len();
            request.sha256 = &asset_digests[i];
            request
        }),
        control_sha256: std::array::from_fn(|i| control_digests[i].as_str()),
    };
    for ((request, published), bytes) in
        pins.assets.iter().zip(VOICECHAT_ASSET_REQUESTS).zip(assets)
    {
        let directory = if published.model == VOICECHAT_BASE_MODEL {
            &base_root
        } else {
            root
        };
        let destination = directory.join(request.filename);
        fs::create_dir_all(destination.parent().context("missing asset directory")?)?;
        fs::write(destination, bytes)?;
    }
    fs::write(root.join("config.json"), config_bytes)?;
    request.assets.text_backbone = Some(base_root);
    ensure!(
        matches!(
            prepare_realtime_model(&request),
            Err(oi_kit_inference::api::realtime::RealtimePreparationError::VoiceChatAssets(_))
        ),
        "generated assets passed the published release pins"
    );
    let physical_stores = if split.is_some() { 5 } else { 1 };
    let prepare = |pins: VoiceChatArtifactManifest| {
        if let Some((tokenizer, chars)) = split.as_ref() {
            static SPLIT_DIGESTS: OnceLock<SplitDigests> = OnceLock::new();
            let (tokenizer, chars) =
                SPLIT_DIGESTS.get_or_init(|| (tokenizer.clone(), chars.clone()));
            prepare_voicechat_split_model_with_manifest(
                &request,
                &VoiceChatSplitArtifactManifest {
                    complete: pins,
                    tokenizer_sha256: std::array::from_fn(|i| tokenizer[i].as_str()),
                    character_sha256: std::array::from_fn(|i| chars[i].as_str()),
                },
            )
        } else {
            prepare_voicechat_model_with_manifest(&request, &pins)
        }
    };
    let mut wrong_control = pins.clone();
    wrong_control.control_sha256[0] = VOICECHAT_INTEGER_BUFFERS[0].sha256;
    ensure!(
        matches!(
            prepare(wrong_control),
            Err(
                oi_kit_inference::api::realtime::RealtimePreparationError::VoiceChat(
                    oi_kit_inference_architectures::voicechat::artifact::AdmissionError::Integer(_)
                )
            )
        ),
        "VoiceChat accepted an incorrect integer-buffer pin"
    );
    let prepared = prepare(pins)?;
    let PreparedRealtimeArtifact::VoiceChat(retained) = &prepared else {
        anyhow::bail!("VoiceChat fixture did not select the speech artifact")
    };
    let construction = PreparedVoiceChatConstruction::from_retained(retained)?;
    ensure!(retained.physical_source_count() == physical_stores);
    ensure!(construction.host_conditioning().tokens.eos == 2);
    ensure!(construction.host_conditioning().feedback.codebooks() == 31);
    ensure!(
        retained
            .assets()
            .asset(Role::TextTokenizer)
            .provenance()
            .revision
            == "fixture-v1"
    );
    println!(
        "prepared complete VoiceChat artifact with {} retained control bytes",
        retained.retained_integer_bytes()
    );
    #[cfg(feature = "audio")]
    if crate::selected_ring_rank().is_none() {
        observations::full(root, retained, &construction)?;
    }
    if let Some(_host) = host_layerwise {
        super::conformance(
            "realtime_conformance",
            "voicechat",
            || realtime!(run bind_facade_artifact(&prepared, &construction, _host)),
        )?;
    }
    Ok(())
}

fn protobuf_bytes(output: &mut Vec<u8>, field: u8, bytes: &[u8]) {
    output.push(field);
    let mut length = bytes.len();
    while length >= 128 {
        output.push((length as u8 & 0x7f) | 0x80);
        length >>= 7;
    }
    output.push(length as u8);
    output.extend_from_slice(bytes);
}

realtime! {
fn bind_facade_artifact(
    artifact: &oi_kit_inference::api::realtime::PreparedRealtimeArtifact,
    construction: &oi_kit_inference_architectures::voicechat::components::PreparedVoiceChatConstruction<'_>,
    host_layerwise: bool,
) -> Result<()> {
    use oi_kit_inference::api::realtime::{
        bind_realtime, prepare_realtime, RealtimeLoadOptions, RealtimeSession,
        SpeechSessionOptions, VoiceChatAdvance, VoiceChatInputConfig, VoiceChatPhrasePolicy,
        VoiceChatPublicationCapacity, VoiceChatPublicationLimits, VoiceChatSessionStatus,
        VoiceChatSpeechOptions, VoiceChatStartOptions, VoiceChatTextLimits, VoiceChatToolLimits,
        VoiceChatTurnLimits,
    };
    use oi_kit_inference_architectures::voicechat::{
        agent_sampling::AgentSamplingPolicy,
        channels::PromptPolicy,
        component_residency::{BackboneResources, VoiceChatResidencyPolicy},
        perception_rnnt::PerceptionRnntLimits,
        provider_residency::{SpeechProvider, SpeechResidencyPolicy},
        rnnt::RnntLimits,
        schedule::ScheduleLimits,
    };

    use oi_kit_inference_core::{scheduler::RequestId, ResidencyPlan};
    use oi_kit_inference_runtime::{execution_plan_layer_residency, CacheResidencyPolicy};
    use std::time::{Duration, Instant};

    let mib = 1024 * 1024;
    let bounded = |device, host, retain_host| {
        let residency = if retain_host {
            ResidencyPlan::LayerwiseHost {
                device_layer_window: 2,
                device_budget_bytes: Some(device),
                host_budget_bytes: Some(host),
            }
        } else {
            ResidencyPlan::DenseDiskStream {
                device_budget_bytes: device,
                host_budget_bytes: 0,
                host_lookahead: 0,
                background_queue: 0,
            }
        };
        execution_plan_layer_residency(&residency, 2, Default::default())
            .map(|policy| policy.layers())
    };
    let resources = construction.speech_providers().resources();
    let mut providers = BTreeMap::new();
    for provider in SpeechProvider::ALL {
        let resource = resources[&provider];
        let window = (2 * resource.largest_unit_bytes)
            .next_multiple_of(mib)
            .max(mib);
        providers.insert(
            provider,
            bounded(
                window,
                resource.parameter_bytes.next_multiple_of(mib) + 32 * mib,
                host_layerwise
                    && matches!(
                        provider,
                        SpeechProvider::Perception | SpeechProvider::TtsTransformer
                    ),
            )?,
        );
    }
    let backbone = BackboneResources::from_prepared(construction.backbone_parameters())?;
    let backbone_window =
        (backbone.static_parameter_bytes + 2 * backbone.largest_layer_bytes).next_multiple_of(mib);
    let backbone_host = backbone.layer_parameter_bytes.next_multiple_of(mib) + 32 * mib;
    let speech = SpeechResidencyPolicy::new(providers, 8192 * mib, 16384 * mib)?;
    let parameters = VoiceChatResidencyPolicy::new(
        bounded(backbone_window, backbone_host, host_layerwise)?,
        speech,
        12288 * mib,
        32768 * mib,
    );
    let capacity = VoiceChatPublicationCapacity {
        speech_samples: 8192,
        transcription_tokens: 128,
        agent_text_bytes: 4096,
        transcription_text_bytes: 4096,
        audio_codes: 128,
        tool_events: 8,
        tool_bytes: 4096,
        diagnostics: 128,
    };
    let frontend = Default::default();
    let options = RealtimeLoadOptions::Speech(SpeechSessionOptions {
        quantization: Default::default(),
        parameters,
        state: CacheResidencyPolicy::Device,
        max_branch_bytes: if host_layerwise { 2048 } else { 512 } * mib,
        max_total_copy_bytes: if host_layerwise { 8192 } else { 1024 } * mib,
        seed: 1,
        conversation: VoiceChatStartOptions {
            speech_precision: Default::default(),
            request: RequestId::new(1),
            system_prompt: "A".into(),
            tools: Vec::new(),
            acknowledgement: VoiceChatPhrasePolicy::Disabled,
            initial_reminder: VoiceChatPhrasePolicy::Disabled,
            text_limits: VoiceChatTextLimits {
                max_bytes: 4096,
                max_tokens: 64,
            },
            prompt_policy: PromptPolicy {
                repeat: 1,
                max_tokens: 66,
            },
            tool_limits: VoiceChatToolLimits {
                max_payload_tokens: 64,
                max_payload_bytes: 4096,
                max_calls: 2,
            },
            schedule_limits: ScheduleLimits {
                max_audio_frames: 8,
                max_backbone_positions: 128,
                max_tts_positions: 128,
                max_codec_frames: 128,
            },
            sampling: AgentSamplingPolicy::streaming_defaults(40)?,
            turn_policy: Default::default(),
            turn_limits: VoiceChatTurnLimits {
                max_audio_frames: 8,
                max_model_steps: 8,
                max_history: 40,
            },
            decode_limits: Default::default(),
            transcription_pending_bytes: 4096,
            frontend,
            input_config: VoiceChatInputConfig::default(),
            input_limits: PerceptionRnntLimits {
                frame_capacity: 8,
                rnnt: RnntLimits {
                    max_symbols_per_frame: 10,
                    hypothesis_capacity: 80,
                },
            },
            max_character_cells: 4096,
            max_prompt_positions: 37,
            publication_limits: VoiceChatPublicationLimits {
                max_publications: 1,
                capacity,
            },
            publication_capacity: capacity,
            clock_origin: Instant::now(),
            start_at: Duration::ZERO,
            speech: VoiceChatSpeechOptions {
                force_silence_on_eos: true,
                force_silence_on_pad: true,
            },
        },
    });
    let bind_local = || -> Result<_> {
        let (device, factory) = super::backend::selection()?;
        let selected = prepare_realtime(&factory, artifact, &options)?;
        let report = selected
            .speech_residency_report()
            .context("missing VoiceChat residency report")?;
        println!(
            "selected VoiceChat facade resources, {} device bytes",
            report.device_parameter_bytes
        );
        let RealtimeSession::Speech(session) = bind_realtime(selected, &device)? else {
            anyhow::bail!("VoiceChat facade did not bind a speech session");
        };
        Ok(session)
    };
    #[cfg(all(feature = "mlx", feature = "distributed"))]
    let mut session = if let Some(rank) = crate::selected_ring_rank() {
        let RealtimeLoadOptions::Speech(options) = &options else {
            unreachable!("VoiceChat supplies PCM options");
        };
        crate::mlx_backend::bind_ranked_voicechat(artifact, options, rank)?
    } else {
        bind_local()?
    };
    #[cfg(not(all(feature = "mlx", feature = "distributed")))]
    let mut session = bind_local()?;
    session.advance(VoiceChatAdvance::default())?;
    let deadline = Instant::now() + Duration::from_secs(300);
    while session.status() == VoiceChatSessionStatus::Pending && Instant::now() < deadline {
        session.poll(Duration::ZERO)?;
        std::thread::sleep(Duration::from_millis(10));
    }
    ensure!(
        session.status() == VoiceChatSessionStatus::Ready,
        "VoiceChat prefill ended in {:?}",
        session.status()
    );
    let pcm: Vec<f32> = (0..1280).map(super::audio_sample).collect();
    session.input().submit(&pcm, 16_000)?;
    if host_layerwise || crate::selected_ring_rank().is_some() {
        use oi_kit_inference_core::execution_control::SnapshotLimits;
        // Prefill carries no PCM. Release its publication before taking the snapshot.
        while let Some(output) = session.output().try_pop_output()? {
            ensure!(output.frame.speech.is_none());
        }
        session.enable_snapshots(SnapshotLimits {
            max_snapshots: 1,
            max_branches: 1,
            retained_bytes: 4096 * mib,
            cumulative_copy_bytes: 8192 * mib,
        })?;
        let snapshot = session
            .snapshot()
            .context("taking the VoiceChat PCM snapshot")?;
        let mut fork = session
            .fork(RequestId::new(2))
            .context("forking the VoiceChat PCM session")?
            .session;
        session
            .restore(&snapshot)
            .context("restoring the VoiceChat PCM snapshot")?;
        drop(snapshot);
        let actual = drain_facade_pcm(session.as_mut())?;
        let forked = drain_facade_pcm(fork.as_mut())?;
        ensure!(
            actual == forked,
            "a restored and forked VoiceChat session produced different PCM"
        );
        #[cfg(all(feature = "mlx", feature = "distributed"))]
        crate::ring::record_voicechat_pcm(&actual)?;
    } else {
        drain_facade_pcm(session.as_mut())?;
    }
    Ok(())
}

fn drain_facade_pcm(
    session: &mut dyn oi_kit_inference::api::realtime::SpeechRealtimeSession,
) -> Result<Vec<f32>> {
    use oi_kit_inference::api::realtime::{
        FinalPcmFrame, PcmFinishPolicy, VoiceChatAdvance, VoiceChatSessionStatus,
    };
    use oi_kit_inference_architectures::voicechat::schedule::Step;
    use std::time::{Duration, Instant};

    session.input().finish(PcmFinishPolicy {
        final_frame: FinalPcmFrame::ZeroPad,
        trailing_silence_frames: 0,
    })?;
    let mut at = Duration::ZERO;
    let mut pcm = Vec::new();
    let mut live_frames = 0;
    let mut drain_samples = 0;
    for _ in 0..32 {
        let deadline = Instant::now() + Duration::from_secs(300);
        while session.status() == VoiceChatSessionStatus::Pending {
            ensure!(
                Instant::now() < deadline,
                "VoiceChat PCM invocation timed out"
            );
            session.poll(at)?;
            std::thread::sleep(Duration::from_millis(10));
        }
        while let Some(output) = session.output().try_pop_output()? {
            live_frames += usize::from(output.frame.step == Step::LiveAudio);
            if let Some(chunk) = output.frame.speech {
                ensure!(chunk.sample_rate == 22_050 && chunk.start_sample == pcm.len() as u64);
                ensure!(chunk.samples.iter().all(|sample| sample.is_finite()));
                if output.frame.step == Step::Drain {
                    drain_samples += chunk.samples.len();
                }
                pcm.extend_from_slice(&chunk.samples);
            }
        }
        if session.status() == VoiceChatSessionStatus::Finished {
            break;
        }
        at += Duration::from_millis(80);
        session.advance(VoiceChatAdvance {
            at,
            ..Default::default()
        })?;
    }
    let samples = pcm.len();
    ensure!(
        session.status() == VoiceChatSessionStatus::Finished
            && live_frames == 1
            && drain_samples > 0
            && samples > drain_samples,
        "VoiceChat facade PCM ended in {:?}, {live_frames} live frames, {drain_samples} drain samples, {samples} total samples",
        session.status(),
    );
    println!(
        "VoiceChat facade committed {live_frames} live frames and published {samples} PCM samples, including {drain_samples} from drain"
    );
    Ok(pcm)
}

}

#[cfg(feature = "audio")]
fn bind_generated(
    model: &mut impl oi_kit_inference_nn::Parameterized<super::backend::NativeTensor>,
    path: &Path,
    context: &super::backend::Context,
) -> Result<()> {
    bind_generated_formats(model, path, context, &BTreeMap::new()).map(|_| ())
}

#[cfg(feature = "audio")]
fn bind_generated_formats(
    model: &mut impl oi_kit_inference_nn::Parameterized<super::backend::NativeTensor>,
    path: &Path,
    context: &super::backend::Context,
    affine: &BTreeMap<String, usize>,
) -> Result<usize> {
    use super::backend::NativeTensor;
    use super::fixtures::{dense_values, write_safetensors, SafeTensor};
    use oi_kit_inference_checkpoint::store::{
        CheckpointSource, ReadPolicy, SafetensorsWeightStore, TensorReadRequest, TensorSelection,
    };
    use oi_kit_inference_nn::{
        publish_parameter_replacements, ParameterMetadata, ParameterVisitor, Tensor,
    };
    use safetensors::Dtype;
    #[derive(Default)]
    struct Layout(BTreeMap<String, Vec<i32>>);
    impl ParameterVisitor<'_, NativeTensor> for Layout {
        fn visit(&mut self, metadata: ParameterMetadata, tensor: &NativeTensor) {
            self.0
                .insert(metadata.id.to_string(), tensor.shape().to_vec());
        }
    }
    let mut layout = Layout::default();
    model.visit_parameters(&mut layout);
    let mut count = 0;
    let mut tensors = Vec::new();
    for (index, (name, dimensions)) in layout.0.iter().enumerate() {
        let shape = dimensions
            .iter()
            .map(|&axis| usize::try_from(axis))
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(&bits) = affine.get(name) {
            let [rows, words] = shape.as_slice() else {
                anyhow::bail!("expected an affine matrix at {name}")
            };
            let encoded = affine_matrix(name, *rows, *words * (32 / bits), bits, index)?;
            ensure!(
                encoded
                    .iter()
                    .all(|tensor| layout.0.contains_key(&tensor.name)),
                "affine companions did not bind to {name}"
            );
            tensors.extend(encoded);
            count += 1;
            continue;
        }
        let primary = name
            .strip_suffix(".scales")
            .or_else(|| name.strip_suffix(".biases"))
            .map(|prefix| format!("{prefix}.weight"));
        if primary.is_some_and(|weight| affine.contains_key(&weight)) {
            continue;
        }
        let mut values = dense_values(name, &shape, 16, index);
        if name == "stt_model.rnnt_joint.joint_net.2.bias" {
            // A label wins over blank so each frame also advances the LSTM.
            values[3] += 0.25;
        }
        tensors.push(SafeTensor {
            name: name.clone(),
            shape,
            dtype: Dtype::F32,
            bytes: values.into_iter().flat_map(f32::to_le_bytes).collect(),
        });
    }
    write_safetensors(path, &json!({}), 1, false, &tensors)?;
    let source = SafetensorsWeightStore::open(path)?;
    let replacements = tensors
        .into_iter()
        .map(|tensor| {
            let lease = source.acquire_lease(TensorReadRequest {
                key: tensor.name.clone(),
                selection: TensorSelection::Full,
                policy: ReadPolicy::RequireBounded,
            })?;
            Ok((tensor.name, super::backend::materialize(lease, context)?))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    publish_parameter_replacements(model, &replacements);
    Ok(count)
}

#[cfg(feature = "audio")]
fn affine_matrix(
    name: &str,
    rows: usize,
    columns: usize,
    bits: usize,
    salt: usize,
) -> Result<[super::fixtures::SafeTensor; 3]> {
    use super::fixtures::{iter_dense_values, SafeTensor};
    use safetensors::Dtype;

    let prefix = name
        .strip_suffix(".weight")
        .context("missing affine weight suffix")?;
    ensure!(columns.is_multiple_of(64));
    let per_word = 32 / bits;
    let scale = half::f16::from_f32(if bits == 4 { 1.0 / 96.0 } else { 1.0 / 1536.0 });
    let bias = half::f16::from_f32(-0.078125);
    let max = ((1u32 << bits) - 1) as f32;
    let mut words = Vec::with_capacity(rows * columns / per_word * 4);
    let mut word = 0u32;
    for (index, value) in iter_dense_values(name, &[rows, columns], columns, salt).enumerate() {
        let code = ((value - bias.to_f32()) / scale.to_f32())
            .round()
            .clamp(0.0, max);
        word |= (code as u32) << ((index % per_word) * bits);
        if index % per_word == per_word - 1 {
            words.extend(word.to_le_bytes());
            word = 0;
        }
    }
    let groups = rows * columns / 64;
    Ok([
        SafeTensor {
            name: name.into(),
            shape: vec![rows, columns / per_word],
            dtype: Dtype::U32,
            bytes: words,
        },
        SafeTensor {
            name: format!("{prefix}.scales"),
            shape: vec![rows, columns / 64],
            dtype: Dtype::F16,
            bytes: scale.to_le_bytes().repeat(groups),
        },
        SafeTensor {
            name: format!("{prefix}.biases"),
            shape: vec![rows, columns / 64],
            dtype: Dtype::F16,
            bytes: bias.to_le_bytes().repeat(groups),
        },
    ])
}

#[cfg(feature = "audio")]
pub(super) fn pcm_round_trip(root: &Path, affine_bits: Option<usize>) -> Result<()> {
    use super::backend::{Cache, NativeTensor, Neural};
    use oi_kit_inference_architectures::{
        nemotron_h::{self, CompleteNemotronKernel},
        voicechat::{
            agent_sampling::{AgentSampler, AgentSamplingPolicy},
            backbone_execution::OrdinaryBackbone,
            channel_decision::{ChannelDecisionPolicy, FeedbackTokens},
            channels::{ChannelFusion, FunctionHead, PromptPolicy, TEXT_VOCABULARY_SIZE},
            codec::waveform_decoder_config,
            config::released_configuration,
            execution::{Components, Invocation, PromptConditioning},
            frontend::{FrontendOptions, INPUT_FRAME_SAMPLES, INPUT_SAMPLE_RATE},
            function_head_layered::{FunctionHeadDimensions, FunctionHeadSpec},
            input::InputState,
            perception::PerceptionDimensions,
            perception_rnnt::{PerceptionRnnt, PerceptionRnntLimits},
            rnnt::{RnntDimensions, RnntLimits},
            schedule::{ScheduleLimits, SchedulePolicy, ScheduleState},
            speech::SpeechComponents,
            state::State,
            tts_conditioning::{CharacterFlags, CharacterMapping},
            tts_feedback::{FeedbackControls, OutputPolicy, WaveformSilence},
            tts_generator::TtsGenerator,
            tts_ingress::PromptLayout,
            tts_transformer::TransformerConfig,
            tts_transformer_specs::TransformerDeclaration,
        },
    };
    use oi_kit_inference_codec::ear::AudioDecoder;
    use oi_kit_inference_core::{
        eager_completion::EagerCompletion,
        sampling::{host_random::HostRandomState, host_tensor::HostTensorSampling, TokenDomain},
        scheduler::SemanticStateTransaction,
    };
    use oi_kit_inference_nn::Tensor;
    use oi_kit_inference_runtime::{
        state::{HybridState, KeyValueState},
        JointRealtimeState, RealtimeCopyLimits, RealtimeGenerationState, ResidentRuntime,
    };
    use std::sync::Arc;

    type Backend = Neural;
    type Sampling = HostTensorSampling<NativeTensor>;

    fs::write(root.join("config.json"), OFFICIAL_CONFIG)?;
    let mut profile = released_configuration()?;
    // Keep the release's wire domains and cadence, including the fixed-Aria
    // prompt length. Only learned parameter dimensions are reduced.
    let schedule = SchedulePolicy::from_config(
        &profile,
        ScheduleLimits {
            max_audio_frames: 3,
            max_backbone_positions: 32,
            max_tts_positions: 64,
            max_codec_frames: 3,
        },
    )?;
    let vocabulary = TEXT_VOCABULARY_SIZE;
    let width = if affine_bits.is_some() { 64 } else { 24 };
    let context = super::backend::open_context()?;
    let perception = &mut profile.perception;
    perception.encoder.n_layers = 1;
    perception.encoder.d_model = 16;
    perception.encoder.n_heads = 2;
    perception.encoder.subsampling_conv_channels = 8;
    perception.modality_adapter_dim = 16;
    perception.output_dim = width;
    let mut input = PerceptionRnnt::<Backend>::new(
        PerceptionDimensions::from_config(perception)?,
        RnntDimensions {
            vocab_size: 8,
            predictor_width: 16,
            predictor_layers: 2,
            encoder_width: 16,
            joint_width: 16,
        },
        &context,
    )?;
    bind_generated(&mut input, &root.join("voicechat-perception"), &context)?;

    let backbone_config = json!({
        "model_type": "nemotron_h", "vocab_size": vocabulary, "hidden_size": width,
        "intermediate_size": 48, "num_hidden_layers": 2, "hybrid_override_pattern": "M*",
        "num_attention_heads": width / 8, "num_key_value_heads": 1, "head_dim": 8,
        "ssm_state_size": 4, "mamba_num_heads": 4, "mamba_head_dim": width / 2,
        "n_groups": 1, "conv_kernel": 3, "expand": 2, "chunk_size": 4,
        "rms_norm_eps": 1e-5, "tie_word_embeddings": true, "max_position_embeddings": 64,
    });
    let mut args = nemotron_h::model_args_from_config_value(&backbone_config)?;
    let mut affine = BTreeMap::new();
    if let Some(bits) = affine_bits {
        use oi_kit_inference_checkpoint::{AffineQuantization, WeightQuantization};
        let quantization: AffineQuantization =
            serde_json::from_value(json!({"group_size":64, "bits":bits}))?;
        let slots = [
            "model.layers.0.mamba.in_proj.weight",
            "model.layers.0.mamba.out_proj.weight",
            "model.layers.1.attention.q_proj.weight",
            "model.layers.1.attention.k_proj.weight",
            "model.layers.1.attention.v_proj.weight",
            "model.layers.1.attention.o_proj.weight",
        ];
        let formats = slots
            .iter()
            .map(|name| (name.to_string(), WeightQuantization::Affine(quantization)))
            .collect();
        args = nemotron_h::with_checkpoint_formats(&args, formats).map_err(anyhow::Error::msg)?;
        affine.extend(slots.into_iter().map(|name| (name.to_string(), bits)));
    }
    let declaration = Arc::new(nemotron_h::Declaration::new(args)?);
    let mut architecture =
        CompleteNemotronKernel::<Backend>::from_declaration(declaration, &context)?;
    let backbone_layout = architecture.kernel().state_layout()?;
    let mut bound = bind_generated_formats(
        architecture.kernel_mut().static_modules_mut(),
        &root.join("voicechat-backbone"),
        &context,
        &affine,
    )?;
    let mut backbone =
        ResidentRuntime::<_, Backend, HybridState<Cache>>::new(architecture, &context)?;
    for (group, units) in backbone.units_mut().iter_mut().enumerate() {
        for (index, unit) in units.iter_mut().enumerate() {
            bound += bind_generated_formats(
                unit,
                &root.join(format!("voicechat-backbone-{group}-{index}")),
                &context,
                &affine,
            )?;
        }
    }
    ensure!(
        bound == affine.len(),
        "expected every affine backbone matrix to bind"
    );
    super::check("publisher_fp32", "voicechat", || {
        let mut config = backbone_config;
        if let Some(bits) = affine_bits {
            config["quantization"] = json!({"bits": bits, "group_size": 64});
        }
        fs::write(root.join("backbone.json"), serde_json::to_vec(&config)?)?;
        let prefix = [1, 17, 7, 4, 17];
        let continuation = observations::BACKBONE_CONTINUATION;
        let mut state = HybridState::device(backbone_layout.clone(), &[])?;
        let mut rows = Vec::new();
        for ids in
            std::iter::once(prefix.as_slice()).chain(continuation.iter().map(std::slice::from_ref))
        {
            let tokens = NativeTensor::from_i32_slice(ids, &[1, ids.len().try_into()?], &context)?;
            let scores = backbone
                .forward(
                    nemotron_h::EmbeddedInput::target(&tokens, None),
                    &mut state,
                    &context,
                )?
                .to_f32_vec(&context)?;
            ensure!(
                scores.len() == ids.len() * vocabulary,
                "incomplete VoiceChat scores"
            );
            rows.extend(scores.chunks_exact(vocabulary).map(<[f32]>::to_vec));
        }
        super::publisher(
            root,
            "nemotron_h",
            &prefix,
            &continuation,
            &rows,
            "voicechat",
        )
    });
    let head_format = if let Some(bits) = affine_bits {
        use oi_kit_inference_checkpoint::{AffineQuantization, LinearFormat};
        use oi_kit_inference_nn::{LinearFormatSpec, ParameterSpec};
        let quantization: AffineQuantization =
            serde_json::from_value(json!({"group_size": 64, "bits": bits}))?;
        LinearFormatSpec::affine(
            LinearFormat::Affine(quantization),
            ParameterSpec::trainable("stt_model.function_head.scales")?,
            ParameterSpec::trainable("stt_model.function_head.biases")?,
        )?
    } else {
        oi_kit_inference_nn::LinearFormatSpec::unscaled(
            oi_kit_inference_checkpoint::LinearFormat::Dense,
        )?
    };
    let mut function = FunctionHead::<Backend>::new(
        FunctionHeadSpec::new(
            FunctionHeadDimensions::new(width as i32, vocabulary as i32)?,
            head_format,
        )?,
        &context,
    )?;
    let function_path = root.join("voicechat-function");
    if let Some(bits) = affine_bits {
        let function_formats = BTreeMap::from([("stt_model.function_head.weight".into(), bits)]);
        ensure!(
            bind_generated_formats(&mut function, &function_path, &context, &function_formats)?
                == 1
        );
    } else {
        bind_generated(&mut function, &function_path, &context)?;
    }

    for geometry in [
        &mut profile.tts.backbone,
        &mut profile.tts.character_encoder,
    ] {
        geometry.hidden_size = 16;
        geometry.intermediate_size = 32;
        geometry.num_hidden_layers = 1;
        geometry.num_attention_heads = 2;
        geometry.num_key_value_heads = 1;
        geometry.head_dim = 8;
        geometry.query_pre_attn_scalar = 8;
        geometry.layer_types = vec!["full_attention".into()];
    }
    profile.tts.mog.intermediate_size = 16;
    profile.tts.mog.num_layers = 1;
    profile.tts.mog.low_rank = 2;
    profile.tts.mog.num_predictions = 4;
    profile.tts.latent_size = 8;
    profile.codec.latent_size = profile.tts.latent_size;
    profile.codec.base_hidden_size = 8;
    profile.codec.channel_mult.fill(1);
    profile.codec.num_blocks = 1;
    let prompt_frames = schedule.tts_prefill_positions() as i32;
    let mut generator = TtsGenerator::<Backend>::new(&profile.tts, 26, prompt_frames, &context)?;
    bind_generated(&mut generator, &root.join("voicechat-tts"), &context)?;
    let tts_layout = TransformerDeclaration::new(TransformerConfig::new(&profile.tts.backbone)?)?
        .definition()
        .state_layout()
        .clone();
    let mut decoder = AudioDecoder::<Backend>::new(
        waveform_decoder_config(&profile.codec)?,
        "waveform",
        &context,
    )?;
    bind_generated(&mut decoder, &root.join("voicechat-codec"), &context)?;
    let (mut encoder, mut rnnt) = input.into_parts();
    let probe = observations::VoiceProbe::new(root, &context, true);
    probe.perception(&mut encoder);
    probe.rnnt(&mut rnnt);
    probe.function(&mut function, width as i32);
    probe.codec(&mut decoder);
    let mut input = probe.recognition(encoder, rnnt, None)?;
    let controls = FeedbackControls::new(
        profile.codec.codebook_size as i32,
        oi_kit_inference_architectures::voicechat::channels::TEXT_EOS_ID,
        oi_kit_inference_architectures::voicechat::channels::TEXT_PAD_ID,
        true,
        &[
            profile.tokens.speech_pad as i32,
            profile.tokens.speech_bos as i32,
            profile.tokens.speech_eos as i32,
        ],
        &[0; 31],
    )?;
    let characters = CharacterMapping::new(
        &(0..vocabulary as u32)
            .map(|id| {
                let text = if id < 26 {
                    char::from(b'a' + id as u8).to_string()
                } else {
                    format!("a{id}")
                };
                (id, text)
            })
            .collect(),
        CharacterFlags {
            continuation: (0..=vocabulary)
                .map(|i| i32::from(i < vocabulary))
                .collect(),
            continuation_pad: vocabulary as i32,
            special: vec![0; vocabulary],
            special_pad: vocabulary as i32 - 1,
        },
    )?;
    probe.tts(
        &mut generator,
        &mut decoder,
        &characters,
        prompt_frames,
        &tts_layout,
    );
    super::conformance("controlled_session", "voicechat", || {
        let fusion = ChannelFusion::from_config(&profile.channels)?;
        let prompt = NativeTensor::from_i32_slice(
            &vec![0; prompt_frames as usize * 31],
            &[1, prompt_frames, 31],
            &context,
        )?;
        let prompt_layout =
            PromptLayout::new(1, prompt_frames, &vec![true; prompt_frames as usize])?;
        let prefill = Invocation::Prefill {
            prompt: Some((
                &[3, 4],
                PromptPolicy {
                    repeat: 1,
                    max_tokens: 8,
                },
            )),
            codes: &prompt,
            layout: &prompt_layout,
            conditioning: PromptConditioning::Encoded(None),
        };
        let output_policy = OutputPolicy {
            force_silence_on_eos: true,
            silence_on_pad: &[false],
            waveform: WaveformSilence::PreserveGenerated,
        };
        let live = Invocation::Live {
            decisions: ChannelDecisionPolicy::Main {
                agent_feedback: None,
                function_feedback: None,
                spoken_text: None,
            }
            .into(),
            output: output_policy,
        };
        let mut components = Components {
            input: &mut input,
            backbone: OrdinaryBackbone::new(&mut backbone),
            function: &mut function,
            fusion: &fusion,
            speech: SpeechComponents::new(&mut generator, &controls, &mut decoder)?,
            characters: &characters,
            max_character_cells: 128,
            input_limits: PerceptionRnntLimits {
                frame_capacity: 3,
                rnnt: RnntLimits {
                    max_symbols_per_frame: 2,
                    hypothesis_capacity: 6,
                },
            },
            vocabulary: TokenDomain::new(vocabulary),
        };
        let samples = (0..3 * INPUT_FRAME_SAMPLES)
            .map(|index| {
                libm::sinf(index as f32 * std::f32::consts::TAU * 440.0 / INPUT_SAMPLE_RATE as f32)
                    * 0.1
            })
            .collect::<Vec<_>>();
        let mut run = |chunk| -> Result<_> {
            let neural = JointRealtimeState::new(
                HybridState::device(backbone_layout.clone(), &[])?,
                KeyValueState::device(tts_layout.clone())?,
                context.clone(),
                RealtimeCopyLimits {
                    max_branch_bytes: 8 * 1024 * 1024,
                    max_total_copy_bytes: 32 * 1024 * 1024,
                },
            )?;
            let initial = State::new(
                InputState::new(&profile.perception.preprocessor, FrontendOptions::default())?,
                neural,
                FeedbackTokens::new(12, 12)?,
            );
            let mut state = RealtimeGenerationState::<
                _,
                _,
                _,
                _,
                _,
                EagerCompletion<oi_kit_inference_core::BackendFailure>,
            >::new(
                initial,
                schedule.generation_contract(),
                ScheduleState::new(schedule.clone()),
                (),
                vec![AgentSampler::new(AgentSamplingPolicy::streaming_defaults(
                    8,
                )?)],
                Some(HostRandomState::with_seed(73)),
            )?;
            let mut branch = state.branch()?;
            let startup =
                components.execute::<Sampling, _, _, _>(&prefill, &mut branch, None, &context)?;
            ensure!(startup.prompt_hidden.is_some());
            branch.attach_submission_completion(EagerCompletion::completed())?;
            state.commit_branch(branch)?;
            let mut decisions = Vec::new();
            let mut perception = Vec::new();
            let mut samples_out = Vec::new();
            for index in 0..3 {
                let mut branch = state.branch()?;
                if index == 0 {
                    for pcm in samples.chunks(chunk) {
                        branch
                            .model_state_mut()
                            .input
                            .submit(pcm, INPUT_SAMPLE_RATE)?;
                    }
                }
                let candidate =
                    components.execute::<Sampling, _, _, _>(&live, &mut branch, None, &context)?;
                let frame = candidate
                    .input
                    .context("missing VoiceChat perception output")?;
                let projected = frame.projected.to_f32_vec(&context)?;
                ensure!(
                    !frame.emitted.is_empty() && projected.iter().all(|value| value.is_finite())
                );
                perception.push((frame.start_sample, projected, frame.emitted));
                let decision = candidate
                    .decisions
                    .context("missing VoiceChat channel decisions")?;
                ensure!(decision.spoken_text == decision.raw_agent_id);
                let audio = candidate
                    .speech
                    .context("missing VoiceChat speech output")?;
                let pcm = audio.pcm.to_f32_vec(&context)?;
                ensure!(pcm.len() == schedule.output_samples_per_frame() as usize);
                samples_out.extend(pcm);
                decisions.push((
                    decision.raw_agent_id,
                    decision.raw_function_id,
                    audio.generated.to_i32_vec(&context)?,
                ));
                branch.attach_submission_completion(EagerCompletion::completed())?;
                state.commit_branch(branch)?;
            }
            let mut branch = state.branch()?;
            let tail = components
                .execute::<Sampling, _, _, _>(&Invocation::Drain, &mut branch, None, &context)?
                .tail
                .context("missing VoiceChat waveform tail")?
                .to_f32_vec(&context)?;
            ensure!(tail.len() == schedule.output_delay_samples() as usize);
            samples_out.extend(tail);
            branch.attach_submission_completion(EagerCompletion::completed())?;
            state.commit_branch(branch)?;
            let progress = state.schedule_state().progress();
            ensure!(
                progress.backbone_positions == 3 + 4
                    && progress.codec_frames == 3
                    && progress.codec_finished
            );
            ensure!(
                samples_out.iter().all(|value| value.is_finite())
                    && samples_out.iter().any(|value| value.abs() > 1e-6)
            );
            Ok((decisions, samples_out, perception))
        };
        let baseline = run(samples.len())?;
        ensure!(
        baseline == run(379)?,
        "PCM chunking changed coupled VoiceChat channel decisions, codec IDs or synthesized PCM"
    );
        // Refinement may also advance one slot at a time from the same
        // unpublished speech frame, without another causal invocation.
        use oi_kit_inference_architectures::voicechat::{
            tts_ingress::SpeakerPrompt, tts_mog::TtsError,
        };
        let mut caches = KeyValueState::<Cache>::device(tts_layout)?;
        let speech = &mut components.speech;
        let state = speech.prefill(
            &prompt,
            &prompt_layout,
            SpeakerPrompt::Aria,
            None,
            caches.as_mut(),
            &context,
        )?;
        let frame = speech.begin_text_frame(
            &state,
            &[i32::try_from(baseline.0[0].0)?],
            &characters,
            128,
            output_policy,
            caches.as_mut(),
            &context,
        )?;
        let draw = |slot: usize, logits: &NativeTensor, _: f64| -> Result<_, TtsError> {
            let scores = logits.to_f32_vec(&context)?;
            let mixture = scores
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .ok_or(TtsError::Shape("missing mixture scores"))?
                .0 as i32;
            Ok((
                NativeTensor::from_i32_slice(&[mixture], &[1, 1], &context)?,
                NativeTensor::from_f32_slice(&[0.1 * (slot + 1) as f32; 8], &[1, 1, 8], &context)?,
            ))
        };
        let uninterrupted = speech.generate_frame(&frame, draw, &context)?;
        let mut controlled = frame;
        while controlled.tts().refinement().next_slot().is_some() {
            controlled = speech.advance_frame(&controlled, draw, &context)?;
        }
        let uninterrupted = speech.render(&uninterrupted, &context)?;
        let controlled = speech.render(&controlled, &context)?;
        ensure!(
            uninterrupted.generated.to_i32_vec(&context)?
                == controlled.generated.to_i32_vec(&context)?
                && uninterrupted.pcm.to_f32_vec(&context)?
                    == controlled.pcm.to_f32_vec(&context)?,
            "controlled refinement changed VoiceChat codec IDs or PCM"
        );
        println!(
            "compared {} coupled VoiceChat frames and {} synthesized PCM samples",
            baseline.0.len(),
            baseline.1.len()
        );
        Ok(())
    })
}
