#[path = "liquid.rs"]
mod observations;

use super::backend;
use super::fixtures::{dense_values, write_safetensors, SafeTensor};
use anyhow::{anyhow, ensure, Result};
use half::bf16;
use oi_kit_inference::api::{
    audio::{AudioTask, AudioTaskOutput, PreparedAudioTask},
    realtime::{prepare_realtime_model, PreparedRealtimeArtifact, RealtimeArtifactRequest},
};
use oi_kit_inference_architectures::lfm3;
use oi_kit_inference_checkpoint::schema::{SafetensorsTensorConstraint, TensorRequirement};
use oi_kit_inference_codec::liquid;
use oi_kit_inference_core::DevicePlan;
use safetensors::Dtype;
use serde_json::json;
use std::{fs, path::Path};

pub(super) fn lfm3(root: &Path) -> Result<()> {
    let path = root.join("lfm3-audio");
    let text = json!({
        "model_type": "lfm3", "hidden_size": 32, "vocab_size": 64, "intermediate_size": 64,
        "max_position_embeddings": 512, "num_hidden_layers": 3,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
        "norm_eps": 1e-5, "tie_word_embeddings": true, "conv_bias": false, "conv_L_cache": 7,
        "layer_types": ["conv", "sliding_attention", "full_attention"],
        "use_sandwich_norm": true, "sliding_window": 8,
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 0.5}
        },
        "bos_token_id": 1, "eos_token_id": 2
    });
    let config = json!({
        "model_type": "lfm3_audio", "architectures": ["Lfm3AudioForConditionalGeneration"],
        "format_version": 1, "codebooks": 12, "audio_vocab_size": 2017, "maskgit_steps": 3,
        "interleaved_n_text": 6, "interleaved_n_audio": 12,
        "audio_token_id": 58, "audio_out_token_id": 59, "audio_start_token_id": 60,
        "text_end_token_id": 61, "mixed_start_token_id": 62,
        "lfm": text,
        "encoder": {
            "dim_in": 128, "dim_conv": 8, "dim_out": 32, "sliding_window": 8,
            "lfm": {
                "model_type": "lfm2", "hidden_size": 32, "vocab_size": 2,
                "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                "max_position_embeddings": 128, "intermediate_size": 64,
                "block_auto_adjust_ff_dim": false, "conv_bias": false, "conv_L_cache": 3,
                "layer_types": ["conv", "full_attention"], "rope_theta": 1000000.0
            }
        },
        "depthformer": {
            "model_type": "lfm3", "hidden_size": 32, "vocab_size": 1, "intermediate_size": 64,
            "max_position_embeddings": 12, "num_hidden_layers": 1,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
            "layer_types": ["full_attention"], "tie_word_embeddings": true,
            "use_sandwich_norm": false, "is_causal": false,
            "rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": 1000000.0}}
        }
    });
    let language = lfm3::Declaration::new(lfm3::model_args_from_config_value(&config["lfm"])?)?;
    let language_plan = lfm3::safetensors_plan(&language, false).map_err(anyhow::Error::msg)?;
    let speech_encoder = lfm3::audio::Declaration::from_config(&config)?.safetensors_plan()?;
    let speech_depth = lfm3::audio::DepthDeclaration::from_config(&config)?.safetensors_plan()?;
    let mut weights = Vec::new();
    for (tensor, language) in language_plan
        .common_tensors
        .iter()
        .map(|tensor| (tensor, true))
        .chain(
            speech_encoder
                .common_tensors
                .iter()
                .chain(&speech_depth.common_tensors)
                .map(|tensor| (tensor, false)),
        )
    {
        if tensor.requirement != TensorRequirement::Required {
            continue;
        }
        let name = language
            .then(|| tensor.key.strip_prefix("model."))
            .flatten()
            .map(|suffix| format!("lfm.model.{suffix}"))
            .unwrap_or_else(|| tensor.aliases.first().unwrap_or(&tensor.key).clone());
        let shape = if name == "encoder.downsample.lin_out.weight" {
            let mut shape = tensor.shape.clone();
            shape.push(1);
            shape
        } else {
            tensor.shape.clone()
        };
        weights.push(floating(tensor, name, shape, weights.len()));
    }
    write_safetensors(&path, &config, 1, false, &weights)?;

    // Expose the exact stored language tensors to the ordinary cached text
    // driver. The publisher reads them independently from the audio artifact.
    let backbone = root.join("language");
    let language_weights = weights
        .into_iter()
        .filter_map(|mut tensor| {
            tensor.name = tensor.name.strip_prefix("lfm.")?.to_owned();
            Some(tensor)
        })
        .collect::<Vec<_>>();
    write_safetensors(&backbone, &config["lfm"], 1, false, &language_weights)?;
    language_probe(backbone, &path, super::Encoding::Bf16)?;

    let tokenizer_path = path.join("tokenizer.json");
    let mut tokenizer: serde_json::Value = serde_json::from_slice(&fs::read(&tokenizer_path)?)?;
    let vocabulary = tokenizer["model"]["vocab"]
        .as_object_mut()
        .ok_or_else(|| anyhow!("expected a generated vocabulary"))?;
    for (old, control) in [
        ("t", "<|im_start|>"),
        ("u", "<|im_end|>"),
        ("v", "<|endoftext|>"),
        ("w", "<|mixed_end|>"),
    ] {
        let id = vocabulary
            .remove(old)
            .ok_or_else(|| anyhow!("missing generated token {old}"))?;
        vocabulary.insert(control.into(), id);
    }
    fs::write(tokenizer_path, serde_json::to_vec(&tokenizer)?)?;

    write_audio_processor(&path)?;
    for name in ["special_tokens_map.json", "tokenizer_config.json"] {
        fs::write(path.join(name), "{}")?;
    }
    // ID 58 is the audio placeholder in the generated tokenizer.
    fs::write(
        path.join("chat_template.jinja"),
        "{{ 'A' if messages[-1].content is string else 'x' }}",
    )?;
    fs::write(
        path.join("generation_config.json"),
        r#"{"bos_token_id":1,"eos_token_id":2}"#,
    )?;

    let codec_config = json!({
        "model_type": "liquid_codec", "encoder_dim": 512, "encoder_conv_dim": 16,
        "stft_n_fft": 1280, "stft_hop_length": 320, "stft_win_length": 1280, "stft_frame_stack": 6,
        "quantizer_dim": 32, "fsq_levels": [8, 7, 6, 6],
        "n_q": 12, "decoder_window": 30, "sampling_rate": 24000, "frame_samples": 1920
    });
    let codec = liquid::Declaration::new(liquid::Config::from_json(&serde_json::to_vec(
        &codec_config,
    )?)?)?;
    let codec_plan = codec.safetensors_plan()?;
    let codec_weights = codec_plan
        .common_tensors
        .iter()
        .enumerate()
        .map(|(index, tensor)| floating(tensor, tensor.key.clone(), tensor.shape.clone(), index))
        .collect::<Vec<_>>();
    write_safetensors(
        &path.join("audio_tokenizer"),
        &codec_config,
        1,
        false,
        &codec_weights,
    )?;
    drop(codec_weights);

    let artifact = prepare_realtime_model(&RealtimeArtifactRequest::safetensors(&path))?;
    let (device, factory) = backend::selection()?;
    let PreparedRealtimeArtifact::Lfm3Audio(model) = &artifact else {
        anyhow::bail!("missing speech components");
    };
    observations::speech(&path, model);
    let speak = || synthesize(&artifact, &device, &factory);
    super::conformance("realtime_conformance", "speech", || {
        let pcm = speak()?;
        ensure!(
            !pcm.is_empty() && pcm.iter().all(|sample| sample.is_finite()),
            "speech fixture did not produce finite PCM"
        );
        ensure!(pcm == speak()?, "seeded speech decode differs on replay");
        println!("compared {} generated PCM samples", pcm.len());

        compare_text_tasks(&artifact, &device, &factory)
    })
}

fn synthesize(
    artifact: &PreparedRealtimeArtifact,
    device: &DevicePlan,
    factory: &backend::Factory,
) -> Result<Vec<f32>> {
    let task = PreparedAudioTask::new(artifact, AudioTask::Speak { text: "A" }, 2, 17, factory)
        .map_err(|error| anyhow!(error))?;
    ensure!(
        task.output_sample_rate() == Some(24000),
        "unexpected speech rate"
    );
    let mut session = task.load(device).map_err(|error| anyhow!(error))?;
    let mut pcm = Vec::new();
    while let Some(output) = session.next_output().map_err(|error| anyhow!(error))? {
        if let AudioTaskOutput::Pcm(samples) = output {
            pcm.extend(samples);
        }
    }
    Ok(pcm)
}

fn language_probe(
    checkpoint: std::path::PathBuf,
    artifact: &Path,
    encoding: super::Encoding,
) -> Result<()> {
    let gguf = checkpoint.is_file();
    super::causal_probe(
        super::Fixture {
            reference_checkpoint: checkpoint.clone(),
            checkpoint,
            format: if gguf {
                super::ArtifactFormat::Gguf
            } else {
                super::ArtifactFormat::SafeTensors
            },
            encoding,
            family: "lfm3",
            vocabulary: if gguf { 128_000 } else { 64 },
            shards: 1,
        },
        Some(artifact),
    )
}

fn compare_text_tasks(
    artifact: &PreparedRealtimeArtifact,
    device: &DevicePlan,
    factory: &backend::Factory,
) -> Result<()> {
    let input = (0..3600)
        .map(|index| 0.125 * (std::f32::consts::TAU * 440.0 * index as f32 / 16000.0).sin())
        .collect::<Vec<_>>();
    let translate = |chunk: usize| -> Result<String> {
        let task = PreparedAudioTask::new(
            artifact,
            AudioTask::Translate {
                source_language: "English",
                language: "Spanish",
            },
            8,
            17,
            factory,
        )
        .map_err(|error| anyhow!(error))?;
        ensure!(
            task.input_sample_rate() == Some(16000),
            "unexpected audio input rate"
        );
        let mut session = task.load(device).map_err(|error| anyhow!(error))?;
        let mut text = String::new();
        for samples in input.chunks(chunk) {
            text.push_str(&session.push(samples).map_err(|error| anyhow!(error))?);
        }
        session.finish_input().map_err(|error| anyhow!(error))?;
        while let Some(output) = session.next_output().map_err(|error| anyhow!(error))? {
            match output {
                AudioTaskOutput::Text(fragment) => text.push_str(&fragment),
                AudioTaskOutput::Pcm(_) => anyhow::bail!("text translation produced audio"),
            }
        }
        Ok(text)
    };
    let whole = translate(input.len())?;
    ensure!(
        !whole.is_empty() && whole == translate(277)?,
        "text translation output differs across input chunk boundaries"
    );
    println!("compared text translation across PCM chunk boundaries");
    let speech = (0..20_001)
        .map(|index| 0.125 * (std::f32::consts::TAU * 220.0 * index as f32 / 16000.0).sin())
        .collect::<Vec<_>>();
    let transcribe = |chunk: usize| -> Result<(String, String)> {
        let task = PreparedAudioTask::new(artifact, AudioTask::Transcribe, 128, 17, factory)
            .map_err(|error| anyhow!(error))?;
        let mut session = task.load(device).map_err(|error| anyhow!(error))?;
        let mut live = String::new();
        for samples in speech.chunks(chunk) {
            live.push_str(&session.push(samples).map_err(|error| anyhow!(error))?);
        }
        session.finish_input().map_err(|error| anyhow!(error))?;
        let mut tail = String::new();
        while let Some(output) = session.next_output().map_err(|error| anyhow!(error))? {
            match output {
                AudioTaskOutput::Text(fragment) => tail.push_str(&fragment),
                AudioTaskOutput::Pcm(_) => anyhow::bail!("LiveASR produced audio"),
            }
        }
        Ok((live, tail))
    };
    let streamed = transcribe(2048)?;
    ensure!(
        !streamed.0.is_empty() && streamed == transcribe(277)?,
        "LiveASR output differs across PCM chunk boundaries or emitted no live text",
    );
    println!("compared LiveASR updates and final drain across PCM chunk boundaries");
    Ok(())
}

fn write_audio_processor(path: &Path) -> Result<()> {
    let processor = audio_processor("Lfm3AudioFeatureExtractor");
    fs::write(path.join("preprocessor_config.json"), processor.to_string())?;
    Ok(())
}

fn audio_processor(feature_extractor_type: &str) -> serde_json::Value {
    json!({
        "encoder_stride": 8, "feature_extractor_type": feature_extractor_type,
        "feature_size": 128, "hop_length": 160, "log_floor": -12.0, "n_fft": 400,
        "normalization_divisor": 4.0, "normalization_offset": 4.0, "padding_side": "right",
        "padding_value": 0.0, "return_attention_mask": true, "sampling_rate": 16000, "win_length": 400
    })
}

fn floating(
    tensor: &SafetensorsTensorConstraint,
    name: String,
    shape: Vec<usize>,
    salt: usize,
) -> SafeTensor {
    let (dtype, bytes) = if tensor.key == "decoder.istft.window" {
        let length = shape[0];
        let window = (0..length)
            .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / length as f32).cos());
        (Dtype::F32, window.flat_map(f32::to_le_bytes).collect())
    } else {
        let bytes = dense_values(&tensor.key, &shape, 64, salt)
            .into_iter()
            .flat_map(|x| bf16::from_f32(x).to_le_bytes())
            .collect();
        (Dtype::BF16, bytes)
    };
    SafeTensor {
        name,
        shape,
        dtype,
        bytes,
    }
}

pub(super) fn lfm3_gguf(root: &Path, encoding: super::Encoding, omni: bool) -> Result<()> {
    use lfm3::audio::{
        gguf_backbone_plan, gguf_projector_plan, AdmittedAudioGguf, AudioGgufEncoding,
    };
    use oi_kit_inference_gguf::{Checkpoint, MetadataArray, MetadataValue as V};
    use std::collections::{BTreeMap, BTreeSet};

    let storage = encoding;
    let (encoding, file_type) = match encoding {
        super::Encoding::GgufBf16 => (AudioGgufEncoding::Bf16, 32),
        super::Encoding::GgufF16 => (AudioGgufEncoding::F16, 1),
        super::Encoding::Q4Zero => (AudioGgufEncoding::Q4_0, 2),
        super::Encoding::Q4Km => (AudioGgufEncoding::Q4KM, 15),
        super::Encoding::Q8 => (AudioGgufEncoding::Q8_0, 7),
        _ => anyhow::bail!("unsupported LFM3 Audio GGUF fixture encoding"),
    };
    let mut speech_config = json!({
        "model_type": "lfm3_audio", "architectures": ["Lfm3AudioForConditionalGeneration"],
        "format_version": 1, "codebooks": 12,
        "audio_vocab_size": 2017, "maskgit_steps": 3,
        "interleaved_n_text": 6, "interleaved_n_audio": 12,
        "audio_token_id": 58, "audio_out_token_id": 59, "audio_start_token_id": 60,
        "text_end_token_id": 61, "mixed_start_token_id": 62,
        "lfm": {"hidden_size": 2048},
        "encoder": {
            "dim_in": 128, "dim_conv": 256, "dim_out": 768, "sliding_window": 32,
            "lfm": {
                "model_type": "lfm2", "hidden_size": 768, "vocab_size": 2,
                "num_hidden_layers": 17, "num_attention_heads": 8, "num_key_value_heads": 4,
                "max_position_embeddings": 128000, "intermediate_size": 2560,
                "block_auto_adjust_ff_dim": true, "block_multiple_of": 256, "norm_eps": 1e-5,
                "conv_bias": false, "conv_L_cache": 3, "rope_theta": 1000000.0,
                "layer_types": (0..17).map(|i| if [2, 5, 8, 11, 14, 15, 16].contains(&i) {
                    "full_attention"
                } else {
                    "conv"
                }).collect::<Vec<_>>()
            }
        },
        "depthformer": {
            "model_type": "lfm3", "hidden_size": 1024, "vocab_size": 1, "intermediate_size": 2816,
            "max_position_embeddings": 12, "num_hidden_layers": 3, "num_attention_heads": 32,
            "num_key_value_heads": 8, "head_dim": 32,
            "layer_types": ["full_attention", "full_attention", "full_attention"],
            "tie_word_embeddings": true, "use_sandwich_norm": false, "is_causal": false,
            "rope_parameters": {
                "full_attention": {"rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 1.0}
            }
        }
    });
    let basename = if omni {
        configure_omni(&mut speech_config);
        "LFM3-Omni"
    } else {
        "LFM3-Audio"
    };
    let attention = |layer: u32| (2..=22).contains(&layer) && layer % 2 == 0;
    let mut vocabulary: Vec<_> = (0..128_000).map(|id| format!("<fixture_{id}>")).collect();
    for (id, token) in [
        (0, "x"),
        (1, "A"),
        (2, "<|endoftext|>"),
        (3, "<unk>"),
        (4, "<|im_start|>"),
        (5, "<|im_end|>"),
        (6, "<|mixed_end|>"),
        (7, "<|startoftext|>"),
        (8, "<|image|>"),
        (9, "<|video|>"),
        (10, "<|vision_start|>"),
        (11, "<|vision_end|>"),
        (12, "system\nPerform live ASR."),
        (13, "assistant\n"),
        (14, "\n"),
        (58, "<|audio|>"),
        (59, "<|audio_out|>"),
        (60, "<|audio_start|>"),
        (61, "<|text_end|>"),
        (62, "<|mixed_start|>"),
    ] {
        vocabulary[id] = token.into();
    }
    let mut backbone = BTreeMap::from([
        ("general.architecture".into(), V::String("lfm3".into())),
        ("general.type".into(), V::String("model".into())),
        ("general.basename".into(), V::String(basename.into())),
        ("general.file_type".into(), V::Uint32(file_type)),
        (
            "tokenizer.ggml.tokens".into(),
            V::Array(MetadataArray::String(vocabulary.iter().cloned().collect())),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            V::Array(MetadataArray::Int32(vec![1; 128_000].into())),
        ),
        (
            "tokenizer.ggml.merges".into(),
            V::Array(MetadataArray::String([].into())),
        ),
        ("tokenizer.ggml.eos_token_id".into(), V::Uint32(2)),
        ("general.sampling.temp".into(), V::Float32(0.0)),
        ("general.sampling.penalty_repeat".into(), V::Float32(1.0)),
        ("general.sampling.top_k".into(), V::Uint32(1)),
        (
            "lfm3.attention.head_count_kv".into(),
            V::Array(MetadataArray::Uint32(
                (0..24)
                    .map(|layer| if attention(layer) { 4 } else { 0 })
                    .collect::<Vec<_>>()
                    .into(),
            )),
        ),
        (
            "lfm3.attention.sliding_window_pattern".into(),
            V::Array(MetadataArray::Bool(
                (0..24)
                    .map(|layer| attention(layer) && layer % 4 == 0)
                    .collect::<Vec<_>>()
                    .into(),
            )),
        ),
        (
            "lfm3.attention.layer_norm_rms_epsilon".into(),
            V::Float32(1e-5),
        ),
        ("lfm3.rope.freq_base".into(), V::Float32(1_000_000.0)),
        ("lfm3.rope.freq_base_swa".into(), V::Float32(10_000.0)),
    ]);
    for (name, value) in [
        ("vocab_size", 128_000),
        ("context_length", 128_000),
        ("block_count", 24),
        ("embedding_length", 2048),
        ("feed_forward_length", 7680),
        ("attention.head_count", 16),
        ("attention.sliding_window", 256),
        ("shortconv.l_cache", 7),
    ] {
        backbone.insert(format!("lfm3.{name}"), V::Uint32(value));
    }
    for key in [
        "tokenizer.chat_template",
        "tokenizer.chat_template.tts",
        "tokenizer.chat_template.asr",
    ] {
        backbone.insert(
            key.into(),
            V::String("{{ 'A' if messages[-1].content is string else '<|audio|>' }}".into()),
        );
    }
    if omni {
        backbone.insert("tokenizer.chat_template".into(), V::String(
            "{% for part in messages[-1].content %}{% if part.type == 'text' %}{{ part.text }}{% else %}{{ '<|vision_start|><|' ~ part.type ~ '|><|vision_end|>' }}{% endif %}{% endfor %}".into()
        ));
    }
    let names = BTreeSet::from(["blk.0.post_attention_norm.weight".into()]);
    let args = lfm3::model_args_from_gguf_catalog(&names, &backbone.clone().into_iter().collect())?;
    let declaration = lfm3::Declaration::new(args)?;
    let backbone = audio_gguf_header(
        "backbone.gguf",
        &backbone,
        &gguf_backbone_plan(&declaration, encoding)?,
        18,
    )?;
    let mut projector = BTreeMap::from([
        ("general.architecture".into(), V::String("clip".into())),
        ("general.type".into(), V::String("mmproj".into())),
        ("general.basename".into(), V::String(basename.into())),
        ("general.file_type".into(), V::Uint32(file_type)),
        (
            "clip.audio.projector_type".into(),
            V::String("lfm3a".into()),
        ),
        (
            "clip.gen.audio.projector_type".into(),
            V::String("lfm3a_gen".into()),
        ),
        ("clip.has_audio_encoder".into(), V::Bool(true)),
        ("clip.has_gen_audio_encoder".into(), V::Bool(true)),
        ("clip.gen.audio.sampling.temp".into(), V::Float32(0.0)),
        (
            "clip.gen.audio.sampling.penalty_repeat".into(),
            V::Float32(1.0),
        ),
        ("clip.gen.audio.sampling.top_k".into(), V::Uint32(1)),
        (
            "clip.gen.audio.sampling.penalty_last_n".into(),
            V::Uint32(0),
        ),
        (
            "clip.audio.attention.layer_norm_epsilon".into(),
            V::Float32(1e-5),
        ),
        (
            "clip.gen.audio.attention.layer_norm_epsilon".into(),
            V::Float32(1e-5),
        ),
    ]);
    for (name, value) in [
        ("clip.audio.projection_dim", 2048),
        ("clip.audio.embedding_length", 768),
        ("clip.audio.feed_forward_length", 1792),
        ("clip.audio.block_count", 17),
        ("clip.audio.attention.head_count", 8),
        ("clip.audio.attention.head_count_kv", 4),
        ("clip.audio.num_mel_bins", 128),
        ("clip.audio.window_size", 32),
        ("clip.gen.audio.projection_dim", 2048),
        ("clip.gen.audio.embedding_length", 1024),
        ("clip.gen.audio.feed_forward_length", 2816),
        ("clip.gen.audio.block_count", 3),
        ("clip.gen.audio.attention.head_count", 32),
        ("clip.gen.audio.attention.head_count_kv", 8),
    ] {
        projector.insert(name.into(), V::Uint32(value));
    }
    let mut projector_plan = gguf_projector_plan(encoding, true)?;
    if omni {
        projector.insert("clip.has_vision_encoder".into(), V::Bool(true));
        projector.insert(
            "clip.vision.projector_type".into(),
            V::String("lfm3vl".into()),
        );
        projector.insert(
            "clip.vision.attention.layer_norm_epsilon".into(),
            V::Float32(1e-5),
        );
        for (key, value) in [
            ("projection_dim", 2048),
            ("patch_size", 16),
            ("embedding_length", 1024),
            ("feed_forward_length", 2560),
            ("block_count", 14),
            ("attention.head_count", 16),
            ("attention.head_count_kv", 8),
            ("spatial_merge_size", 2),
        ] {
            projector.insert(format!("clip.vision.{key}"), V::Uint32(value));
        }
        projector_plan.common_tensors.extend(
            lfm3::omni::gguf_vision_projector_schema(&projector, &speech_config)?.common_tensors,
        );
    }
    let projector = audio_gguf_header(
        "mmproj.gguf",
        &projector,
        &projector_plan,
        if omni { 51 } else { 34 },
    )?;
    let backbone_catalog =
        Checkpoint::from_headers(std::slice::from_ref(&backbone), Default::default())?;
    let projector_catalog =
        Checkpoint::from_headers(std::slice::from_ref(&projector), Default::default())?;
    ensure!(backbone_catalog.physical_tensor_count() == 287);
    ensure!(projector_catalog.physical_tensor_count() == if omni { 458 } else { 319 });
    let codec_config = audio_gguf_codec_config();
    let codec = liquid::Declaration::new(liquid::Config::from_json(&serde_json::to_vec(
        &codec_config,
    )?)?)?;
    if omni {
        let admitted = lfm3::omni::AdmittedOmniGguf::from_checkpoints(
            backbone_catalog,
            projector_catalog,
            &speech_config,
            &codec,
        )?;
        ensure!(admitted.encodings() == (encoding, encoding));
    } else {
        let admitted = AdmittedAudioGguf::from_checkpoints(backbone_catalog, projector_catalog)?;
        ensure!(admitted.encodings() == (encoding, encoding));
        let input = lfm3::audio::Declaration::from_config(&speech_config)?;
        let depth = lfm3::audio::DepthDeclaration::from_config(&speech_config)?;
        let speech = admitted.speech_bindings(&input, &depth)?;
        ensure!(!speech.input_recipes().is_empty() && !speech.depth_recipes().is_empty());
        ensure!(!speech.codec_decoder_bindings(&codec)?.recipes().is_empty());
    }
    println!("admitted {encoding:?} {basename} GGUF pair");
    execute_audio_gguf(
        root,
        &speech_config,
        &codec_config,
        vocabulary,
        [&backbone, &projector],
        omni,
        encoding == AudioGgufEncoding::F16,
        storage,
    )
}

fn configure_omni(config: &mut serde_json::Value) {
    let text = config["lfm"].take();
    let mut encoder = config["encoder"].take();
    let depth = config["depthformer"].take();
    let fields = config
        .as_object_mut()
        .expect("generated Omni configuration");
    for key in [
        "lfm",
        "encoder",
        "depthformer",
        "codebooks",
        "audio_vocab_size",
    ] {
        fields.remove(key);
    }
    config["model_type"] = "lfm3_omni".into();
    config["architectures"] = json!(["Lfm3OmniForConditionalGeneration"]);
    config["text_config"] = text;
    config["text_config"]["vocab_size"] = 128000.into();
    config["audio_encoder_config"] = json!({
        "num_mel_bins": encoder["dim_in"], "conv_channels": encoder["dim_conv"],
        "hidden_size": encoder["dim_out"], "sliding_window": encoder["sliding_window"],
        "text_config": encoder["lfm"].take()
    });
    config["depth_config"] = depth;
    config["num_codebooks"] = 12.into();
    config["codebook_size"] = 2017.into();
    config["audio_eos_code"] = 2016.into();
    config["image_token_id"] = 8.into();
    config["video_token_id"] = 9.into();
    config["downsample_factor"] = 2.into();
    config["projector_hidden_size"] = 4096.into();
    config["projector_bias"] = true.into();
    config["projector_layer_norm_eps"] = 1e-6.into();
    config["projector_hidden_act"] = "gelu".into();
    config["vision_config"] = json!({
        "model_type": "lfm3_vl_vision", "hidden_size": 1024, "intermediate_size": 2560,
        "num_hidden_layers": 14, "num_attention_heads": 16, "num_key_value_heads": 8,
        "layer_types": (0..14).map(|i| if i > 0 && i % 2 == 0 { "full_attention" } else { "conv" }).collect::<Vec<_>>(),
        "in_channels": 3, "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2,
        "conv_kernel_size": 3, "norm_eps": 1e-5,
        "rope_parameters": { "rope_type": "axial", "rope_theta": 1000000.0 }
    });
}

fn write_omni_processor(root: &Path) -> Result<()> {
    let image = json!({
        "size": {"shortest_edge": 1024, "longest_edge": 4096}, "patch_size": 16,
        "merge_size": 2, "temporal_patch_size": 2, "rescale_factor": 1.0 / 255.0,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]
    });
    let mut video = image.clone();
    video["fps"] = 2.0.into();
    video["min_frames"] = 2.into();
    video["max_frames"] = 4.into();
    video["max_video_tokens"] = 8.into();
    video["cap_pixels_per_frame"] = false.into();
    let processor = json!({
        "image_processor": image, "video_processor": video,
        "feature_extractor": audio_processor("Lfm3OmniFeatureExtractor"),
        "vision_markers": true, "audio_markers": true,
        "image_token": "<|image|>", "video_token": "<|video|>",
        "vision_start_token": "<|vision_start|>", "vision_end_token": "<|vision_end|>",
        "audio_token": "<|audio|>", "audio_out_token": "<|audio_out|>"
    });
    fs::write(root.join("processor_config.json"), processor.to_string())?;
    Ok(())
}

#[cfg(feature = "image")]
fn execute_omni_gguf(
    root: &Path,
    headers: [&oi_kit_inference_gguf::CheckpointHeader; 2],
    cache: Option<&oi_kit_inference_checkpoint::prepared_cache::PreparedCheckpointCachePolicy>,
) -> Result<()> {
    use lfm3::audio::AudioMode;
    use oi_kit_inference::api::audio::{PreparedMultimodalAudioTask, PreparedOmni};
    use oi_kit_inference_core::{
        Audio, Media, MultimodalRequest, MultimodalSegment, RgbImage, Video, VideoSampling,
    };

    let artifact = PreparedOmni::open_gguf(
        &root.join(&headers[0].member),
        &root.join(&headers[1].member),
        root,
        2,
        cache,
    )?;
    let (device, factory) = backend::selection()?;
    let projector = root.join(&headers[1].member);
    observations::speech(&projector, artifact.speech());
    observations::vision(&projector, &artifact);
    super::conformance("realtime_conformance", "omni", || {
        let image = |salt: usize| {
            RgbImage::new(
                (0..32 * 32 * 3)
                    .map(|i| ((i * 13 + salt * 31) % 256) as u8)
                    .collect(),
                32,
                32,
            )
        };
        let video = Video::new(
            vec![image(1)?, image(2)?],
            Some(2.0),
            VideoSampling::FrameCount(2),
        )?;
        let audio = Audio::new(
            (0..3600).map(|i| (i as f32 * 0.11).sin() * 0.15).collect(),
            16_000,
        )?;
        let input = MultimodalRequest::new(vec![
            MultimodalSegment::Text("A".into()),
            MultimodalSegment::Media(Media::Image(image(0)?)),
            MultimodalSegment::Media(Media::Video(video)),
            MultimodalSegment::Media(Media::Audio(audio)),
        ])?;
        let task =
            PreparedMultimodalAudioTask::new(&artifact, &input, AudioMode::Speech, 2, 17, &factory)
                .map_err(|error| anyhow!(error))?;
        ensure!(task.input_sample_rate() == 16_000 && task.output_sample_rate() == 24_000);
        let mut session = task.load(&device).map_err(|error| anyhow!(error))?;
        let mut pcm = Vec::new();
        while let Some(output) = session.next_output().map_err(|error| anyhow!(error))? {
            if let AudioTaskOutput::Pcm(samples) = output {
                pcm.extend(samples);
            }
        }
        ensure!(
            pcm.len() == 3840
                && pcm.iter().all(|sample| sample.is_finite())
                && pcm.iter().any(|sample| sample.abs() > 1e-6),
            "invalid Omni speech output ({} samples)",
            pcm.len()
        );
        println!(
            "processed image, video and PCM and generated {} Omni speech samples",
            pcm.len()
        );
        Ok(())
    })
}

fn audio_gguf_codec_config() -> serde_json::Value {
    json!({
        "model_type": "liquid_codec", "encoder_dim": 512, "encoder_conv_dim": 16,
        "stft_n_fft": 1280, "stft_hop_length": 320, "stft_win_length": 1280, "stft_frame_stack": 6,
        "quantizer_dim": 256, "fsq_levels": [8, 7, 6, 6],
        "n_q": 12, "decoder_window": 30, "sampling_rate": 24000, "frame_samples": 1920
    })
}

fn execute_audio_gguf(
    root: &Path,
    config: &serde_json::Value,
    codec_config: &serde_json::Value,
    vocabulary: Vec<String>,
    headers: [&oi_kit_inference_gguf::CheckpointHeader; 2],
    omni: bool,
    compare_text: bool,
    storage: super::Encoding,
) -> Result<()> {
    use oi_kit_inference_gguf::{Checkpoint, GgmlType};
    use std::io::{Seek, SeekFrom, Write};

    fs::create_dir(root.join("audio_tokenizer"))?;
    fs::write(
        root.join("audio_tokenizer/config.json"),
        codec_config.to_string(),
    )?;
    fs::write(root.join("config.json"), config.to_string())?;
    if omni {
        write_omni_processor(root)?;
    } else {
        write_audio_processor(root)?;
    }
    for (name, content) in [
        ("special_tokens_map.json", "{}"),
        ("tokenizer_config.json", "{}"),
        (
            "generation_config.json",
            r#"{"bos_token_id":1,"eos_token_id":2}"#,
        ),
    ] {
        fs::write(root.join(name), content)?;
    }
    let vocab: serde_json::Map<_, _> = vocabulary
        .into_iter()
        .enumerate()
        .map(|(id, token)| (token, json!(id)))
        .collect();
    let markers = [
        (58, "<|audio|>"),
        (4, "<|im_start|>"),
        (5, "<|im_end|>"),
        (7, "<|startoftext|>"),
        (8, "<|image|>"),
        (9, "<|video|>"),
        (10, "<|vision_start|>"),
        (11, "<|vision_end|>"),
        (12, "system\nPerform live ASR."),
        (13, "assistant\n"),
        (14, "\n"),
    ];
    let added_tokens = markers.into_iter().map(|(id, content)| {
        json!({"id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true})
    }).collect::<Vec<_>>();
    let tokenizer = json!({"model": {"type": "BPE", "unk_token": "<unk>", "vocab": vocab, "merges": []},
        "added_tokens": added_tokens
    });
    fs::write(root.join("tokenizer.json"), tokenizer.to_string())?;

    // Keep untrained weights sparse while retaining the released tensor geometry.
    for header in headers {
        let path = root.join(&header.member);
        let mut file = fs::File::create(path)?;
        file.write_all(&header.bytes)?;
        file.set_len(header.file_len)?;
        let catalog = Checkpoint::from_headers(std::slice::from_ref(header), Default::default())?;
        for (salt, tensor) in catalog
            .tensors()
            .map(|tensor| tensor.descriptor())
            .enumerate()
        {
            let mut runs = Vec::new();
            let values = match tensor.name.as_str() {
                "a.gen.wav.quant.first.codebook.weight" => (0..2016)
                    .flat_map(|mut code| {
                        [8, 7, 6, 6].map(|level| {
                            let half = level / 2;
                            let value = (code % level - half) as f32 / half as f32;
                            code /= level;
                            value
                        })
                    })
                    .collect::<Vec<_>>(),
                "a.gen.wav.tfm.out_proj.bias" => {
                    let mut bias = vec![0.0; 1282];
                    bias[1] = 0.125;
                    bias
                }
                "mm.a.mlp.3.bias" => {
                    let mut bias = vec![0.0; 2048];
                    bias[0] = 0.125;
                    bias
                }
                "token_embd.weight" => {
                    let mut values = vec![0.0; 2048 * 63];
                    // Audio projects onto the first coordinate and selects x.
                    // The generated x embedding then selects the text-end marker.
                    values[2048 + 48] = 0.03125;
                    values[0] = 3.0 / 256.0;
                    values[32] = 3.0 / 256.0;
                    values[2048 * 60] = 0.25;
                    // Keep the text-end readout above the mixed-start readout
                    // after the smallest fixture quantizer clips its codes.
                    values[2048 * 61 + 32] = 10.0 / 256.0;
                    values[2048 * 62 + 32] = 3.0 / 256.0;
                    values
                }
                "rope_freqs.weight" => (0..tensor.dimensions[0])
                    .map(|pair| {
                        if pair < tensor.dimensions[0] / 2 {
                            1.0
                        } else {
                            1e30
                        }
                    })
                    .collect(),
                "a.gen.code.head_norm.weight" => vec![1.0; 12 * 1024],
                "a.gen.code.mask_embd" => dense_values("mask", &[1, 1024], 64, salt),
                name if tensor.dimensions.len() == 1
                    && (name.contains("norm.weight")
                        || matches!(name, "mm.a.mlp.0.weight" | "a.post_ln.weight")
                        || name.ends_with("ln1.weight")
                        || name.ends_with("ln2.weight")) =>
                {
                    vec![1.0; tensor.dimensions[0] as usize]
                }
                name if tensor.dimensions.len() >= 2 && !name.ends_with(".bias") => {
                    // Fill the leading rows of each logical bank, including every
                    // codebook, temporal patch, gated projection and recurrent
                    // convolution. Leave the other rows sparse on disk.
                    let elements = tensor.dimensions.iter().product::<u64>() as usize;
                    let width = tensor.dimensions[0] as usize;
                    let (banks, rows) = match name {
                        // Every ordinary speech ID needs a competing logit and feedback
                        // embedding. The last row in each bank is the distinct EOS.
                        "a.gen.code.embd.weight" | "a.gen.code.out_embd.weight" => (12, 2016),
                        "a.gen.code.proj_in.weight" => (12, 16),
                        "a.gen.wav.tfm.out_proj.weight" => (2, 32),
                        _ if name.ends_with("conv_pw1.weight")
                            || name.ends_with("conv2d_in_proj.weight")
                            || name.ends_with("shortconv.in_proj.weight") =>
                        {
                            (3, 16)
                        }
                        _ if tensor.dimensions.len() > 2 || width < 32 => (1, elements / width),
                        _ => (1, 16),
                    };
                    let stride = elements / banks;
                    let count = (rows * width).min(stride);
                    for bank in 0..banks {
                        // Coordinates 0 and 32 carry the speech protocol's
                        // existing start/end markers through residual blocks.
                        let first = if name == "mm.a.mlp.3.weight"
                            || (name.starts_with("blk.")
                                && [
                                    "ffn_down.weight",
                                    "shortconv.out_proj.weight",
                                    "attn_output.weight",
                                ]
                                .iter()
                                .any(|suffix| name.ends_with(suffix)))
                        {
                            width
                        } else {
                            0
                        };
                        runs.push((
                            bank * stride + first,
                            dense_values(name, &[1, count - first], 128, salt + 331 * bank),
                        ));
                        if name == "a.gen.code.out_embd.weight" || name == "a.gen.code.embd.weight"
                        {
                            runs.push((
                                (bank + 1) * stride - width,
                                dense_values(name, &[1, width], 128, salt + 337 * bank + 1),
                            ));
                        }
                    }
                    Vec::new()
                }
                _ => continue,
            };
            if !values.is_empty() {
                runs.push((0, values));
            }
            for (offset, values) in runs {
                let (block, bytes) = tensor.ggml_type.block_and_bytes()?;
                ensure!(
                    offset % block as usize == 0 && values.len() % block as usize == 0,
                    "unaligned sparse run in {}",
                    tensor.name
                );
                file.seek(SeekFrom::Start(
                    tensor.data_offset + offset as u64 / block * bytes,
                ))?;
                let bytes: Vec<_> = match tensor.ggml_type {
                    GgmlType::F32 => values.into_iter().flat_map(f32::to_le_bytes).collect(),
                    GgmlType::F16 => values
                        .into_iter()
                        .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
                        .collect(),
                    GgmlType::Bf16 => values
                        .into_iter()
                        .flat_map(|v| bf16::from_f32(v).to_le_bytes())
                        .collect(),
                    GgmlType::Q4_0 => {
                        super::fixtures::pack(
                            &values,
                            tensor.ggml_type,
                            super::fixtures::q4_zero_block,
                        )
                        .1
                    }
                    GgmlType::Q8_0 => {
                        super::fixtures::pack(&values, tensor.ggml_type, super::fixtures::q8_block)
                            .1
                    }
                    GgmlType::Q6K => {
                        super::fixtures::pack(&values, tensor.ggml_type, super::fixtures::q6k_block)
                            .1
                    }
                    GgmlType::Q4K => {
                        super::fixtures::pack(
                            &values,
                            tensor.ggml_type,
                            |values, index, packed, dense| {
                                super::fixtures::affine_k_block(values, index, packed, dense, false)
                            },
                        )
                        .1
                    }
                    dtype => {
                        anyhow::bail!("unsupported speech execution fixture encoding {dtype:?}")
                    }
                };
                file.write_all(&bytes)?;
            }
        }
    }
    let language = root.join(&headers[0].member);
    language_probe(language.clone(), &language, storage)?;
    let mut request = RealtimeArtifactRequest::audio_gguf(
        root.join(&headers[0].member),
        root.join(&headers[1].member),
        root,
    );
    request.prepared_checkpoint_cache = Some(
        oi_kit_inference_checkpoint::prepared_cache::PreparedCheckpointCachePolicy {
            directory: root.join("prepared"),
            max_bytes: 1024 * 1024 * 1024,
        },
    );
    if omni {
        #[cfg(not(feature = "image"))]
        anyhow::bail!("Omni GGUF execution requires the image feature");
        #[cfg(feature = "image")]
        return execute_omni_gguf(root, headers, request.prepared_checkpoint_cache.as_ref());
    }
    let artifact = prepare_realtime_model(&request)?;
    let PreparedRealtimeArtifact::Lfm3Audio(model) = &artifact else {
        anyhow::bail!("missing GGUF speech components");
    };
    observations::speech(&root.join(&headers[1].member), model);
    // Exercise synthesis independently of the text decision that switches
    // an interleaved reply into speech. Both paths must emit real samples.
    super::conformance("realtime_conformance", "synthesis", || {
        let (device, factory) = backend::selection()?;
        let pcm = synthesize(&artifact, &device, &factory)?;
        ensure!(
            pcm.len() == 2 * 1920
                && pcm.iter().all(|sample| sample.is_finite())
                && pcm.iter().any(|sample| sample.abs() > 1e-6),
            "GGUF synthesis produced invalid PCM ({} samples)",
            pcm.len()
        );
        Ok(())
    })?;
    super::conformance("realtime_conformance", "speech", || {
        let (device, factory) = backend::selection()?;
        let task = PreparedAudioTask::new(
            &artifact,
            AudioTask::Respond { instruction: "" },
            3,
            17,
            &factory,
        )
        .map_err(|error| anyhow!(error))?;
        ensure!(
            task.input_sample_rate() == Some(16_000) && task.output_sample_rate() == Some(24_000)
        );
        let mut session = task.load(&device).map_err(|error| anyhow!(error))?;
        let input = (0..3600)
            .map(|index| 0.125 * (std::f32::consts::TAU * 440.0 * index as f32 / 16_000.0).sin())
            .collect::<Vec<_>>();
        for samples in input.chunks(277) {
            session.push(samples).map_err(|error| anyhow!(error))?;
        }
        session.finish_input().map_err(|error| anyhow!(error))?;
        let mut pcm = Vec::new();
        while let Some(output) = session.next_output().map_err(|error| anyhow!(error))? {
            if let AudioTaskOutput::Pcm(samples) = output {
                pcm.extend(samples);
            }
        }
        ensure!(
            pcm.len() == 2 * 1920
                && pcm.iter().all(|sample| sample.is_finite())
                && pcm.iter().any(|sample| sample.abs() > 1e-6),
            "GGUF speech produced invalid PCM ({} samples)",
            pcm.len()
        );
        println!(
            "processed {} input samples and generated {} output samples through the GGUF speech facade",
            input.len(),
            pcm.len(),
        );
        drop(session);
        if compare_text {
            compare_text_tasks(&artifact, &device, &factory)?;
        }
        Ok(())
    })
}

fn audio_gguf_header(
    member: &str,
    metadata: &std::collections::BTreeMap<String, oi_kit_inference_gguf::MetadataValue>,
    schema: &oi_kit_inference_checkpoint::schema::GgufCheckpointPlan,
    mut q6_matrices: usize,
) -> Result<oi_kit_inference_gguf::CheckpointHeader> {
    use oi_kit_inference_checkpoint::schema::GgufTypeConstraint;
    use oi_kit_inference_gguf::{CheckpointHeader, GgmlType, TensorLayoutInput, Writer};
    let mut layouts = Vec::new();
    for tensor in &schema.common_tensors {
        let dtype = match &tensor.encoding {
            GgufTypeConstraint::Exact(dtype) => *dtype,
            GgufTypeConstraint::OneOf(types)
                if types.as_slice() == [GgmlType::Q4K, GgmlType::Q6K] =>
            {
                if q6_matrices > 0 {
                    q6_matrices -= 1;
                    GgmlType::Q6K
                } else {
                    GgmlType::Q4K
                }
            }
            _ => anyhow::bail!("unexpected GGUF encoding constraint for {}", tensor.key),
        };
        let dimensions = tensor
            .shape
            .iter()
            .rev()
            .map(|&axis| axis as u64)
            .collect::<Vec<_>>();
        layouts.push((tensor.key.as_str(), dimensions, dtype));
    }
    let tensors = layouts
        .iter()
        .map(|(name, dimensions, dtype)| TensorLayoutInput {
            name,
            dimensions,
            ggml_type: *dtype,
        })
        .collect::<Vec<_>>();
    let mut output = std::io::Cursor::new(Vec::new());
    let file_len = Writer::default().write_header(&mut output, metadata, &tensors)?;
    Ok(CheckpointHeader {
        member: member.into(),
        bytes: output.into_inner(),
        file_len,
    })
}
