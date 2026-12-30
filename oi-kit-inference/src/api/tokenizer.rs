//! Tokenizer, chat-template, and GGUF metadata loading.

use std::path::Path;

use oi_kit_inference_architectures::ModelKind;
use oi_kit_inference_gguf::MetadataValue as GgufMetadataValue;
use oi_kit_inference_text::gguf::{self as gguf_tokenizer, GgufTokenizer};
use oi_kit_inference_text::tokenizer::{
    chat_template_kwargs as inspect_chat_template_kwargs, load_model_chat_template_from_file,
    ModelChatTemplate,
};
use serde_json::{Map, Value};

use super::{TextModelOptions, TokenizerReader};

/// Derives model identity and the closed generation domain from the same
/// canonical mapping, including holes and added/special tokens.
pub(crate) fn generation_vocabulary(
    tokenizer: &TokenizerReader,
) -> ([u8; 32], oi_kit_inference_core::TokenFilter) {
    let (fingerprint, allowed) =
        oi_kit_inference_text::tokenizer::vocabulary_fingerprint_and_mask(tokenizer);
    (
        fingerprint,
        oi_kit_inference_core::TokenFilter::Allowed(allowed),
    )
}

/// Backend-independent tokenizer, chat-template, and text-sidecar failure.
#[derive(Debug, thiserror::Error)]
pub enum TextMetadataError {
    /// Artifact identity or model-kind normalization failed.
    #[error(transparent)]
    Artifact(#[from] oi_kit_inference_core::artifact::ArtifactError),
    /// Filesystem metadata could not be read.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// JSON metadata was invalid.
    #[error(transparent)]
    Deserialize(#[from] serde_json::Error),
    /// The portable tokenizer rejected its configuration or input.
    #[error(transparent)]
    Tokenizer(#[from] Box<dyn std::error::Error + Send + Sync>),
    /// Chat-template parsing or rendering metadata was invalid.
    #[error(transparent)]
    Template(#[from] oi_kit_inference_text::error::Error),
    /// Portable GGUF parsing failed.
    #[error(transparent)]
    Gguf(#[from] oi_kit_inference_gguf::Error),
    /// Embedded GGUF tokenizer metadata was invalid.
    #[error("GGUF tokenizer error: {0}")]
    GgufTokenizer(String),
    /// The artifact is valid but not supported by the text facade.
    #[error("unsupported text architecture: {0}")]
    UnsupportedArchitecture(String),
    /// Architecture-specific tokenizer reconstruction failed.
    #[error("tokenizer configuration error: {0}")]
    TokenizerConfiguration(String),
}

/// Loads only the tokenizer from a supported model directory or GGUF file.
///
/// Loading from GGUF uses embedded tokenizer metadata. A sibling
/// `tokenizer.json` remains a fallback for missing or unsupported embedded
/// tokenizer formats.
pub fn load_tokenizer(model_dir: impl AsRef<Path>) -> Result<TokenizerReader, TextMetadataError> {
    let model_dir = model_dir.as_ref();
    if is_gguf_file(model_dir) {
        return Ok(load_gguf_tokenizer(model_dir)?.tokenizer);
    }
    let configuration = read_model_configuration(model_dir)?;
    load_tokenizer_for_kind(configuration.kind, model_dir)
}

pub(super) fn load_tokenizer_for_kind(
    kind: ModelKind,
    model_dir: &Path,
) -> Result<TokenizerReader, TextMetadataError> {
    load_tokenizer_for_model_type(kind.canonical_name(), model_dir)
}

pub(crate) fn load_tokenizer_for_model_type(
    model_type: &str,
    model_dir: &Path,
) -> Result<TokenizerReader, TextMetadataError> {
    if is_gguf_file(model_dir) {
        return Ok(load_gguf_tokenizer(model_dir)?.tokenizer);
    }
    match model_type {
        name if name == ModelKind::Mistral3.canonical_name() => {
            let path = model_dir.join("tokenizer.json");
            let spm = model_dir.join("tokenizer.model.v7m1");
            let tokenizer = if spm.is_file() {
                gguf_tokenizer::from_sentencepiece_bpe(&std::fs::read(spm)?)?
            } else if path.exists() {
                TokenizerReader::from_file(path)?
            } else {
                oi_kit_inference_text::tiktoken::load_tekken(model_dir)?
            };
            let path = oi_kit_inference_checkpoint::safetensors::configuration_path(model_dir);
            use oi_kit_inference_architectures::configuration::{resolve_model_config,SafetensorsModelConfig};
            use oi_kit_inference_architectures::decoder::Config;
            let resolved=resolve_model_config(&serde_json::from_slice(&std::fs::read(path)?)?)
                .map_err(|error| TextMetadataError::TokenizerConfiguration(error.to_string()))?;
            let size=match resolved.architecture.model(){
                SafetensorsModelConfig::MlaMoe(args)=>args.vocab_size,
                SafetensorsModelConfig::NemotronLabsDiffusion(config)=>config.vocabulary_size(),
                _=>return Err(TextMetadataError::TokenizerConfiguration("mismatched Mistral tokenizer family".into())),
            };
            let vocabulary = oi_kit_inference_text::tokenizer::token_id_vocabulary(&tokenizer);
            oi_kit_inference_architectures::pixtral::tokenizer::validate_mistral(size as u64,&vocabulary)
                .map_err(|error| TextMetadataError::TokenizerConfiguration(error.to_string()))?;
            Ok(tokenizer)
        }
        name if name == ModelKind::KimiLinear.canonical_name() => {
            let converted = model_dir.join("tokenizer.json");
            if converted.exists() {
                Ok(TokenizerReader::from_file(converted)?)
            } else {
                oi_kit_inference_text::tiktoken::load_kimi_k2(model_dir)
                    .map_err(|error| TextMetadataError::TokenizerConfiguration(error.to_string()))
            }
        }
        name if name == ModelKind::MuseSpark.canonical_name() => {
            let converted = model_dir.join("tokenizer.json");
            if converted.exists() {
                Ok(TokenizerReader::from_file(converted)?)
            } else {
                oi_kit_inference_text::tiktoken::load_muse_spark(model_dir)
                    .map_err(|error| TextMetadataError::TokenizerConfiguration(error.to_string()))
            }
        }
        name if name == ModelKind::Moshi.canonical_name() || name == ModelKind::VoiceChat.canonical_name() => Err(TextMetadataError::UnsupportedArchitecture(
            "Moshi-family models use a realtime tokenizer contract; load it outside the chat tokenizer API".into(),
        )),
        _ => Ok(TokenizerReader::from_file(model_dir.join("tokenizer.json"))?),
    }
}

/// Returns likely user-provided kwargs referenced by a model directory's chat template.
///
/// This reads tokenizer/chat-template metadata only and does not load model weights.
pub fn chat_template_kwargs(model_dir: impl AsRef<Path>) -> Result<Vec<String>, TextMetadataError> {
    let submitted_path = model_dir.as_ref();
    let (template, model_id, tokenizer_template_kwargs) = if is_gguf_file(submitted_path) {
        let metadata = portable_gguf_metadata(submitted_path)?;
        let sidecar_dir = gguf_sidecar_dir(submitted_path);
        let template =
            resolve_chat_template(sidecar_dir, Some(&metadata), &TextModelOptions::default())?;
        let mut template_kwargs = gguf_tokenizer::template_kwargs(&metadata)
            .map_err(|error| TextMetadataError::GgufTokenizer(error.to_string()))?;
        template_kwargs.extend(load_tokenizer_template_kwargs(sidecar_dir)?);
        (
            template,
            submitted_path.display().to_string(),
            template_kwargs,
        )
    } else {
        (
            load_chat_template(submitted_path)?,
            submitted_path.display().to_string(),
            load_tokenizer_template_kwargs(submitted_path)?,
        )
    };
    let Some(template) = template else {
        return Ok(Vec::new());
    };
    let selected = template.select(None)?;
    Ok(
        inspect_chat_template_kwargs(selected.template(), &model_id)?
            .into_iter()
            .filter(|name| !tokenizer_template_kwargs.contains_key(name))
            .collect(),
    )
}

pub(super) fn read_model_configuration(
    model_dir: &Path,
) -> Result<oi_kit_inference_architectures::configuration::ResolvedModelIdentity, TextMetadataError>
{
    let config_path = oi_kit_inference_checkpoint::safetensors::configuration_path(model_dir);
    let file = std::fs::File::open(config_path)?;
    let json = serde_json::from_reader(file)?;
    Ok(oi_kit_inference_architectures::configuration::resolve_model_identity(&json)?)
}

pub(crate) fn is_gguf_file(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
}

pub(crate) fn gguf_sidecar_dir(path: &Path) -> &Path {
    path.parent().unwrap_or_else(|| Path::new("."))
}

pub(super) fn load_gguf_tokenizer(gguf_file: &Path) -> Result<GgufTokenizer, TextMetadataError> {
    let metadata = portable_gguf_metadata(gguf_file)?;
    load_gguf_tokenizer_from_metadata(gguf_file, &metadata)
}

fn portable_gguf_metadata(
    gguf_file: &Path,
) -> Result<std::collections::HashMap<String, GgufMetadataValue>, TextMetadataError> {
    Ok(oi_kit_inference_gguf::Reader::open(gguf_file)?
        .metadata()
        .iter()
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect())
}

pub(crate) fn load_gguf_tokenizer_from_metadata(
    gguf_file: &Path,
    metadata: &std::collections::HashMap<String, GgufMetadataValue>,
) -> Result<GgufTokenizer, TextMetadataError> {
    let sidecar_dir = gguf_sidecar_dir(gguf_file);
    if let Some(mut embedded) = embedded_gguf_tokenizer(metadata)? {
        embedded
            .template_kwargs
            .extend(load_tokenizer_template_kwargs(sidecar_dir)?);
        return Ok(embedded);
    }
    Ok(GgufTokenizer {
        tokenizer: TokenizerReader::from_file(sidecar_dir.join("tokenizer.json"))?,
        template_kwargs: load_tokenizer_template_kwargs(sidecar_dir)?,
    })
}

fn embedded_gguf_tokenizer(
    metadata: &std::collections::HashMap<String, GgufMetadataValue>,
) -> Result<Option<GgufTokenizer>, TextMetadataError> {
    gguf_tokenizer::from_metadata(metadata)
        .map_err(|error| TextMetadataError::GgufTokenizer(error.to_string()))
}

pub(crate) fn load_optional_tokenizer_json(
    directory: &Path,
) -> Result<Option<TokenizerReader>, TextMetadataError> {
    match std::fs::read(directory.join("tokenizer.json")) {
        Ok(bytes) => Ok(Some(TokenizerReader::from_bytes(bytes)?)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// Resolves optional assistant vocabulary without consulting chat-template metadata.
pub(crate) fn load_optional_gguf_tokenizer(
    sidecar_dir: &Path,
    metadata: &std::collections::HashMap<String, GgufMetadataValue>,
) -> Result<Option<TokenizerReader>, TextMetadataError> {
    if let Some(embedded) = embedded_gguf_tokenizer(metadata)? {
        return Ok(Some(embedded.tokenizer));
    }
    if ["tokenizer.huggingface.json", "tokenizer.ggml.tokens"]
        .iter()
        .any(|key| metadata.contains_key(*key))
    {
        return Err(TextMetadataError::GgufTokenizer(
            "cannot verify the declared assistant vocabulary".into(),
        ));
    }
    load_optional_tokenizer_json(sidecar_dir)
}

fn pixtral_template(large: bool) -> ModelChatTemplate {
    let template = include_str!("pixtral.jinja");
    ModelChatTemplate::Single(format!("{{%- set large = {large} -%}}{template}"))
}

pub(crate) fn load_chat_template(
    model_dir: &Path,
) -> Result<Option<ModelChatTemplate>, TextMetadataError> {
    let config_path = model_dir.join("tokenizer_config.json");
    if config_path.exists() {
        if let Some(template) = load_model_chat_template_from_file(config_path)? {
            return Ok(Some(template));
        }
    }

    let jinja_path = model_dir.join("chat_template.jinja");
    if jinja_path.exists() {
        return Ok(Some(ModelChatTemplate::Single(std::fs::read_to_string(
            jinja_path,
        )?)));
    }

    let config = oi_kit_inference_checkpoint::safetensors::configuration_path(model_dir);
    if config.is_file()
        && (model_dir.join("tokenizer.model.v7m1").is_file()
            || model_dir.join("tekken.json").is_file()
            || model_dir.join("processor_config.json").is_file())
    {
        let config: Value = serde_json::from_reader(std::fs::File::open(config)?)?;
        if (config["model_type"] == "llava" && config["vision_config"]["model_type"] == "pixtral")
            || config["vision_encoder"]["patch_size"] == 16
                && config["vision_encoder"]["image_token_id"] == 10
        {
            let large =
                config["vocab_size"] == 32768 || config["text_config"]["vocab_size"] == 32768;
            return Ok(Some(pixtral_template(large)));
        }

        // Small 3.2 and Magistral ship distinct Tekken protocols without Jinja.
        // Preserve raw completion for base models without an instruction template.
        if model_dir.join("tekken.json").is_file() {
            let small = (config["model_type"] == "mistral3"
                && config["text_config"]["model_type"] == "mistral")
                || (config["vision_encoder"]["mm_projector_id"] == "patch_merge"
                    && config["hidden_dim"] == 32768);
            if small {
                #[derive(serde::Deserialize)]
                struct Tekken {
                    config: Value,
                }
                let tekken: Tekken =
                    serde_json::from_slice(&std::fs::read(model_dir.join("tekken.json"))?)?;
                let version = match tekken.config["version"].as_str() {
                    Some("v11") => 11,
                    Some("v13") => 13,
                    _ => return Ok(None),
                };
                let template = include_str!("mistral_small.jinja");
                return Ok(Some(ModelChatTemplate::Single(format!(
                    "{{%- set tekken = {version} -%}}{template}"
                ))));
            }
        }
    }
    Ok(None)
}

/// Applies the shared inspection/loading precedence: override, embedded GGUF
/// template, then sidecars. Invalid selected metadata never selects a fallback.
pub(super) fn resolve_chat_template(
    sidecar_dir: &Path,
    gguf_metadata: Option<&std::collections::HashMap<String, GgufMetadataValue>>,
    options: &TextModelOptions,
) -> Result<Option<ModelChatTemplate>, TextMetadataError> {
    if let Some(template) = &options.chat_template {
        return Ok(Some(template.clone()));
    }
    match gguf_metadata.and_then(|metadata| metadata.get("tokenizer.chat_template")) {
        Some(GgufMetadataValue::String(template)) => {
            // Early 8x22B conversions embed the v1 template despite using
            // the v3 instruction delimiters and tool protocol.
            if template.contains("' [INST] ' + message['content'] + ' [/INST]'")
                && gguf_metadata.is_some_and(|metadata| {
                    metadata.contains_key("llama.expert_count")
                        && gguf_tokenizer::has_mistral_v3_controls(metadata)
                })
            {
                return Ok(Some(ModelChatTemplate::Single(
                    include_str!("mistral_v3.jinja").into(),
                )));
            }
            Ok(Some(ModelChatTemplate::Single(template.clone())))
        }
        Some(_) => Err(TextMetadataError::GgufTokenizer(
            "tokenizer.chat_template must be a string".into(),
        )),
        None => load_chat_template(sidecar_dir),
    }
}

pub(crate) fn load_tokenizer_template_kwargs(
    model_dir: &Path,
) -> Result<Map<String, Value>, TextMetadataError> {
    let config_path = model_dir.join("tokenizer_config.json");
    if !config_path.exists() {
        return Ok(Map::new());
    }

    let value: Value = serde_json::from_reader(std::fs::File::open(config_path)?)?;
    let Some(object) = value.as_object() else {
        return Ok(Map::new());
    };

    Ok(object
        .iter()
        .filter(|(key, value)| key.ends_with("_token") && (value.is_string() || value.is_null()))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect())
}

#[cfg(test)]
mod vocabulary_fingerprint_tests {
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::AddedToken;

    use super::TokenizerReader;
    use oi_kit_inference_text::tokenizer::vocabulary_fingerprint;

    fn tokenizer(tokens: &[&str]) -> TokenizerReader {
        let mut tokenizer = tokenizers::Tokenizer::new(WordLevel::default());
        tokenizer
            .add_tokens(
                tokens
                    .iter()
                    .map(|token| AddedToken::from((*token).to_owned(), false))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        TokenizerReader::from_bytes(tokenizer.to_string(false).unwrap()).unwrap()
    }

    #[test]
    fn fingerprint_tracks_token_id_mapping() {
        let first = tokenizer(&["<unk>", "alpha", "beta"]);
        let identical = tokenizer(&["<unk>", "alpha", "beta"]);
        let remapped = tokenizer(&["<unk>", "beta", "alpha"]);

        assert_eq!(
            vocabulary_fingerprint(&first),
            vocabulary_fingerprint(&identical)
        );
        assert_ne!(
            vocabulary_fingerprint(&first),
            vocabulary_fingerprint(&remapped)
        );
    }
}
