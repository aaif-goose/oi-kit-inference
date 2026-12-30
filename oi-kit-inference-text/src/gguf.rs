//! Reconstruction of executable tokenizers from portable GGUF metadata.

use std::collections::{BTreeMap, HashMap};

use oi_kit_inference_gguf::{MetadataStrings, MetadataValue as GgufMetadataValue};
use serde_json::{json, Map, Value};

use crate::config::{AddedToken, Bpe, Config, Model};
use crate::error::Error;
use crate::tokenizer::TokenizerReader;

/// Portable tokenizer reconstructed from GGUF metadata.
pub struct GgufTokenizer {
    /// Executable Hugging Face tokenizer reconstructed from the metadata.
    pub tokenizer: TokenizerReader,
    /// Template variables derived from named GGUF special-token IDs.
    pub template_kwargs: Map<String, Value>,
}

/// Reconstructs a supported tokenizer from portable GGUF metadata.
///
/// Returns `None` when the metadata does not describe a tokenizer family this
/// crate can reconstruct.
pub fn from_metadata(
    metadata: &HashMap<String, GgufMetadataValue>,
) -> Result<Option<GgufTokenizer>, Error> {
    if let Some(json) = metadata
        .get("tokenizer.huggingface.json")
        .and_then(GgufMetadataValue::as_str)
    {
        let tokenizer = TokenizerReader::from_bytes(json.as_bytes())?;
        return Ok(Some(GgufTokenizer {
            tokenizer,
            template_kwargs: special_token_kwargs(metadata)?,
        }));
    }

    let Some(tokens) = metadata
        .get("tokenizer.ggml.tokens")
        .and_then(GgufMetadataValue::as_strings)
    else {
        return Ok(None);
    };
    let Some(model_type) = metadata
        .get("tokenizer.ggml.model")
        .and_then(GgufMetadataValue::as_str)
    else {
        return Ok(None);
    };
    let architecture = metadata
        .get("general.architecture")
        .and_then(GgufMetadataValue::as_str)
        .unwrap_or_default();

    let mut config = match (architecture, model_type) {
        ("gemma2" | "gemma4" | "gemma4_assistant" | "gemma4-assistant" | "diffusion-gemma", _) => {
            build_gemma(tokens, metadata)?
        }
        ("llama", "gpt2")
            if matches!(
                metadata
                    .get("tokenizer.ggml.pre")
                    .and_then(GgufMetadataValue::as_str),
                Some("pixtral" | "tekken")
            ) =>
        {
            build_gpt(tokens, metadata)?
        }
        ("llama", _) => build_llama(tokens, metadata)?,
        (_, "llama") => build_llama(tokens, metadata)?,
        (_, "gpt2") => build_gpt(tokens, metadata)?,
        _ => return Ok(None),
    };
    config.added_tokens = added_tokens(tokens, metadata)?;
    config.post_processor = post_processor(tokens, metadata)?;

    Ok(Some(GgufTokenizer {
        tokenizer: config.load()?,
        template_kwargs: special_token_kwargs(metadata)?,
    }))
}

/// Extracts chat-template variables derived from named GGUF special-token IDs.
pub fn template_kwargs(
    metadata: &HashMap<String, GgufMetadataValue>,
) -> Result<Map<String, Value>, Error> {
    special_token_kwargs(metadata)
}

fn build_gpt(
    tokens: &MetadataStrings,
    metadata: &HashMap<String, GgufMetadataValue>,
) -> Result<Config, Error> {
    let merges = required_merges(metadata)?;
    let mut vocabulary = vocab(tokens)?;
    if let Some(types) = metadata
        .get("tokenizer.ggml.token_type")
        .and_then(GgufMetadataValue::as_array)
        .and_then(|types| types.to_i64_vec())
    {
        if types.len() != tokens.len() {
            return Err(tokenizer_error(
                "tokenizer.ggml.token_type length does not match the vocabulary",
            ));
        }
        for (id, kind) in types.into_iter().enumerate() {
            if kind == 5 {
                vocabulary.remove(&tokens[id]);
            }
        }
    }
    let pre_tokenizer = metadata
        .get("tokenizer.ggml.pre")
        .and_then(GgufMetadataValue::as_str)
        .unwrap_or_default();
    let architecture = metadata
        .get("general.architecture")
        .and_then(GgufMetadataValue::as_str)
        .unwrap_or_default();
    let mut normalize_nfc = false;
    let pattern = if pre_tokenizer == "k2-horizon" {
        // Publisher pattern: combining marks and joiners stay in words, while
        // numbers split into groups of at most three digits. No NFC transform.
        const K2_HORIZON_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?(?:\p{L}|\p{M}|\x{200C}|\x{200D})+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        Some(K2_HORIZON_PATTERN)
    } else if pre_tokenizer == "kimi-k2" || architecture == "kimi-linear" {
        Some(super::tiktoken::KIMI_K2_PATTERN)
    } else if matches!(pre_tokenizer, "pixtral" | "tekken") {
        const PIXTRAL_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        Some(PIXTRAL_PATTERN)
    } else if matches!(pre_tokenizer, "gpt-4o" | "inkling" | "inkling2")
        || matches!(architecture, "gpt-oss" | "inkling")
    {
        Some(super::tiktoken::LLAMA4_PATTERN)
    } else if matches!(pre_tokenizer, "lfm2" | "glm4")
        || matches!(architecture, "lfm2" | "lfm2moe" | "phi3")
    {
        const THREE_DIGIT_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        Some(THREE_DIGIT_PATTERN)
    } else if matches!(pre_tokenizer, "qwen2" | "qwen35" | "qwen4")
        || matches!(architecture, "qwen3" | "qwen3moe" | "qwen35" | "qwen35moe")
    {
        const QWEN2_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        const QWEN_MARK_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        let pattern = match pre_tokenizer {
            "qwen35" | "qwen4" => QWEN_MARK_PATTERN,
            "" if matches!(architecture, "qwen35" | "qwen35moe") => QWEN_MARK_PATTERN,
            _ => QWEN2_PATTERN,
        };
        // Qwen3.5 and Qwen4 share the word split, but only Qwen4 omits NFC.
        normalize_nfc = pre_tokenizer != "qwen4";
        Some(pattern)
    } else {
        None
    };
    let mut config = Config::byte_bpe(
        Bpe {
            vocab: vocabulary,
            merges,
            ignore_merges: matches!(pre_tokenizer, "gpt-4o" | "inkling2" | "qwen4" | "glm4"),
            fuse_unk: true,
            unk_token: special_token(metadata, tokens, "unknown_token_id")?,
            ..Default::default()
        },
        pattern,
    );
    if normalize_nfc {
        config.normalizer = json!({"type": "NFC"});
    }
    Ok(config)
}

/// Identifies the SentencePiece v3 control block, including older conversions
/// that mark all the instruction and tool delimiters as normal pieces.
pub fn has_mistral_v3_controls(metadata: &HashMap<String, GgufMetadataValue>) -> bool {
    metadata
        .get("tokenizer.ggml.tokens")
        .and_then(GgufMetadataValue::as_strings)
        .is_some_and(|tokens| {
            tokens.get(3) == Some("[INST]")
                && tokens.get(4) == Some("[/INST]")
                && tokens.get(5) == Some("[TOOL_CALLS]")
                && tokens.get(9) == Some("[/TOOL_RESULTS]")
                && tokens.get(771) == Some("<0x00>")
        })
}

fn build_llama(
    tokens: &MetadataStrings,
    metadata: &HashMap<String, GgufMetadataValue>,
) -> Result<Config, Error> {
    let merges = match metadata
        .get("tokenizer.ggml.merges")
        .and_then(GgufMetadataValue::as_strings)
    {
        Some(values) => parse_merges(values)?,
        None => derive_merges(tokens, &required_scores(metadata, tokens.len())?)?,
    };
    let is_llama3 = metadata
        .get("tokenizer.ggml.model")
        .and_then(GgufMetadataValue::as_str)
        != Some("llama");
    let add_prefix_space =
        metadata_bool(metadata, "tokenizer.ggml.add_space_prefix")?.unwrap_or(!is_llama3);
    sentencepiece_bpe(
        tokens,
        merges,
        special_token(metadata, tokens, "unknown_token_id")?,
        is_llama3,
        add_prefix_space,
        has_mistral_v3_controls(metadata),
    )
}

fn fallback_bpe(
    tokens: &MetadataStrings,
    merges: Vec<(String, String)>,
    unknown: Option<String>,
) -> Result<Bpe, Error> {
    Ok(Bpe {
        vocab: vocab(tokens)?,
        merges,
        unk_token: unknown,
        fuse_unk: true,
        byte_fallback: true,
        ..Default::default()
    })
}

fn sentencepiece_bpe(
    tokens: &MetadataStrings,
    merges: Vec<(String, String)>,
    unknown: Option<String>,
    is_llama3: bool,
    add_prefix_space: bool,
    mistral_controls: bool,
) -> Result<Config, Error> {
    let model = fallback_bpe(tokens, merges, unknown)?;
    let mut config = if is_llama3 && !mistral_controls {
        Config::byte_bpe(model, None)
    } else {
        let mut config = Config::new(Model::Bpe(model));
        if mistral_controls {
            // The template supplies spaces after control tokens. Only plain
            // text at the beginning of the input gets a dummy prefix.
            config.piece_normalizer = metaspace("first");
        } else {
            split_metaspace(&mut config, add_prefix_space);
        }
        config
    };
    let mut decoders = vec![
        json!({"type": "ByteFallback"}),
        json!({"type": "Fuse"}),
        replace("▁", " "),
    ];
    if is_llama3 {
        decoders.push(json!({"type": "ByteLevel"}));
    }
    config.decoder = decoder_sequence(decoders, add_prefix_space);
    Ok(config)
}

fn build_gemma(
    tokens: &MetadataStrings,
    metadata: &HashMap<String, GgufMetadataValue>,
) -> Result<Config, Error> {
    let merges = metadata
        .get("tokenizer.ggml.merges")
        .and_then(GgufMetadataValue::as_strings);
    let prefix =
        metadata_bool(metadata, "tokenizer.ggml.add_space_prefix")?.unwrap_or(merges.is_none());
    let mut config = if let Some(merges) = merges {
        let model = fallback_bpe(
            tokens,
            parse_merges(merges)?,
            special_token(metadata, tokens, "unknown_token_id")?,
        )?;
        let mut config = Config::new(Model::Bpe(model));
        if prefix {
            config.piece_normalizer = metaspace("always");
        } else {
            config.pre_tokenizer = literal_split(" ", "MergedWithPrevious");
        }
        config
    } else {
        let mut config = Config::new(gemma_unigram(tokens, metadata)?);
        split_metaspace(&mut config, prefix);
        config
    };
    config.normalizer = replace(" ", "▁");
    // Gemma replaces the space marker before decoding fallback bytes. Ordinary
    // SentencePiece decodes fallback bytes first.
    config.decoder = decoder_sequence(
        vec![
            replace("▁", " "),
            json!({"type": "ByteFallback"}),
            json!({"type": "Fuse"}),
        ],
        prefix,
    );
    Ok(config)
}

fn gemma_unigram(
    tokens: &MetadataStrings,
    metadata: &HashMap<String, GgufMetadataValue>,
) -> Result<Model, Error> {
    let scores = required_scores(metadata, tokens.len())?;
    let vocabulary = tokens
        .iter()
        .zip(scores)
        .map(|(token, score)| {
            let token = if token == "<0x09>" {
                "\t".to_string()
            // Gemma GGUF vocabularies may contain literal newline tokens. Only
            // ordinary spaces use SentencePiece's metaspace representation;
            // converting every whitespace character would flatten line breaks.
            } else if !token.is_empty() && token.chars().all(|character| character == ' ') {
                "▁".repeat(token.chars().count())
            } else {
                token.to_owned()
            };
            (token, f64::from(score))
        })
        .collect();
    Ok(Model::Unigram {
        vocab: vocabulary,
        unk_id: special_id(metadata, "unknown_token_id")?,
        byte_fallback: true,
    })
}

fn replace(pattern: &str, content: &str) -> Value {
    json!({"type": "Replace", "pattern": {"String": pattern}, "content": content})
}

fn literal_split(pattern: &str, behavior: &str) -> Value {
    json!({
        "type": "Split",
        "pattern": {"String": pattern},
        "behavior": behavior,
        "invert": false
    })
}

fn metaspace(prepend: &str) -> Value {
    json!({
        "type": "Metaspace",
        "replacement": "▁",
        "prepend": prepend,
        "whitespace_match": "only_space"
    })
}

fn split_metaspace(config: &mut Config, prefix: bool) {
    config.piece_normalizer = metaspace(if prefix { "always" } else { "never" });
    config.pre_tokenizer = literal_split("▁", "MergedWithNext");
}

fn decoder_sequence(mut decoders: Vec<Value>, strip_prefix: bool) -> Value {
    if strip_prefix {
        decoders.push(json!({"type": "Strip", "content": " ", "start": 1, "stop": 0}));
    }
    json!({"type": "Sequence", "decoders": decoders})
}

fn token_id(index: usize) -> Result<u32, Error> {
    u32::try_from(index).map_err(|_| tokenizer_error("vocabulary exceeds u32 token IDs"))
}

fn vocab(tokens: &MetadataStrings) -> Result<HashMap<String, u32>, Error> {
    tokens
        .iter()
        .enumerate()
        .map(|(id, token)| Ok((token.to_owned(), token_id(id)?)))
        .collect()
}

fn required_merges(
    metadata: &HashMap<String, GgufMetadataValue>,
) -> Result<Vec<(String, String)>, Error> {
    let values = metadata
        .get("tokenizer.ggml.merges")
        .and_then(GgufMetadataValue::as_strings)
        .ok_or_else(|| tokenizer_error("BPE metadata is missing tokenizer.ggml.merges"))?;
    parse_merges(values)
}

fn parse_merges(values: &MetadataStrings) -> Result<Vec<(String, String)>, Error> {
    values
        .iter()
        .map(|merge| {
            merge
                .split_once(' ')
                .map(|(left, right)| (left.to_string(), right.to_string()))
                .ok_or_else(|| tokenizer_error(format!("invalid BPE merge {merge:?}")))
        })
        .collect()
}

/// Reconstruct a byte-fallback SentencePiece BPE with a leading metaspace.
/// The native and GGUF layouts share scored merge construction and decoding.
pub fn from_sentencepiece_bpe(bytes: &[u8]) -> Result<TokenizerReader, Error> {
    use sentencepiece_rs::{ModelType, PieceType, SentencePieceModel};
    let model =
        SentencePieceModel::from_slice(bytes).map_err(|e| tokenizer_error(e.to_string()))?;
    if model.model_type() != ModelType::Bpe {
        return Err(tokenizer_error("expected a SentencePiece BPE model"));
    }
    let pieces = model.pieces();
    let tokens = pieces.iter().map(|p| &p.piece).collect::<MetadataStrings>();
    let scores = pieces.iter().map(|p| p.score).collect::<Vec<_>>();
    let unknown = tokens
        .get(model.unk_id())
        .ok_or_else(|| tokenizer_error("missing unknown token"))?;
    let mut config = sentencepiece_bpe(
        &tokens,
        derive_merges(&tokens, &scores)?,
        Some(unknown.into()),
        false,
        true,
        false,
    )?;
    for (id, piece) in pieces.iter().enumerate() {
        let special = match piece.kind {
            PieceType::Control | PieceType::Unknown => true,
            PieceType::UserDefined => false,
            _ => continue,
        };
        config.added_tokens.push(AddedToken::new(
            token_id(id)?,
            piece.piece.clone(),
            special,
            false,
        ));
    }
    config.load()
}

fn derive_merges(tokens: &MetadataStrings, scores: &[f32]) -> Result<Vec<(String, String)>, Error> {
    let token_scores = tokens
        .iter()
        .zip(scores.iter().copied())
        .collect::<HashMap<_, _>>();
    // Stable score order preserves vocabulary order across tied tokens and
    // left-to-right split order across tied pairs within a token.
    let mut ordered = (0..tokens.len()).collect::<Vec<_>>();
    ordered.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));

    let mut merges = Vec::new();
    let mut splits = Vec::new();
    for id in ordered {
        let token = &tokens[id];
        splits.clear();
        for (index, _) in token.char_indices().skip(1) {
            let (left, right) = token.split_at(index);
            if let (Some(&left_score), Some(&right_score)) =
                (token_scores.get(left), token_scores.get(right))
            {
                splits.push((index, left_score, right_score));
            }
        }
        splits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.2.total_cmp(&a.2)));
        for &(index, _, _) in &splits {
            let (left, right) = token.split_at(index);
            merges.push((left.to_owned(), right.to_owned()));
        }
    }
    Ok(merges)
}

fn required_scores(
    metadata: &HashMap<String, GgufMetadataValue>,
    expected: usize,
) -> Result<Vec<f32>, Error> {
    let scores = metadata
        .get("tokenizer.ggml.scores")
        .and_then(GgufMetadataValue::as_array)
        .and_then(|values| values.to_f32_vec())
        .ok_or_else(|| tokenizer_error("metadata is missing tokenizer.ggml.scores"))?;
    if scores.len() != expected {
        return Err(tokenizer_error(format!(
            "tokenizer.ggml.scores has {} entries for a {expected}-token vocabulary",
            scores.len()
        )));
    }
    Ok(scores)
}

fn added_tokens(
    tokens: &MetadataStrings,
    metadata: &HashMap<String, GgufMetadataValue>,
) -> Result<Vec<AddedToken>, Error> {
    let mut ids = BTreeMap::new();
    if has_mistral_v3_controls(metadata) {
        ids.extend((0..771).map(|id| (id, true)));
    }
    for name in [
        "bos_token_id",
        "eos_token_id",
        "unknown_token_id",
        "padding_token_id",
        "separator_token_id",
    ] {
        if name == "eos_token_id" {
            ids.extend(
                special_ids(metadata, name)?
                    .into_iter()
                    .map(|id| (id, true)),
            );
        } else if let Some(id) = special_id(metadata, name)? {
            ids.insert(id, true);
        }
    }
    for token in ["<|endoftext|>", "<|im_start|>", "<|im_end|>"] {
        if let Some(id) = tokens.iter().position(|candidate| candidate == token) {
            ids.insert(id, true);
        }
    }
    // Explicit user-defined pieces remain ordinary added tokens even when
    // their spelling also occurs in the control-token list.
    if let Some(types) = metadata
        .get("tokenizer.ggml.token_type")
        .and_then(GgufMetadataValue::as_array)
        .and_then(|values| values.to_i64_vec())
    {
        if types.len() != tokens.len() {
            return Err(tokenizer_error(
                "tokenizer.ggml.token_type length does not match the vocabulary",
            ));
        }
        for (id, kind) in types.into_iter().enumerate() {
            match kind {
                3 => {
                    ids.insert(id, true);
                }
                4 => {
                    ids.insert(id, false);
                }
                _ => {}
            }
        }
    }
    // The original Phi-4 GPT tokenizer strips whitespace around every special token.
    let strip = metadata
        .get("general.architecture")
        .and_then(GgufMetadataValue::as_str)
        == Some("phi3")
        && metadata
            .get("tokenizer.ggml.model")
            .and_then(GgufMetadataValue::as_str)
            == Some("gpt2");
    ids.into_iter()
        .map(|(id, special)| {
            let token = tokens.get(id).ok_or_else(|| {
                tokenizer_error(format!("special token id {id} is outside the vocabulary"))
            })?;
            Ok(AddedToken::new(
                token_id(id)?,
                token.to_owned(),
                special,
                strip && special,
            ))
        })
        .collect()
}

fn post_processor(
    tokens: &MetadataStrings,
    metadata: &HashMap<String, GgufMetadataValue>,
) -> Result<Value, Error> {
    let enabled_id = |flag, key| {
        if metadata_bool(metadata, flag)?.unwrap_or(false) {
            special_index(metadata, tokens, key)
        } else {
            Ok(None)
        }
    };
    let bos = enabled_id("tokenizer.ggml.add_bos_token", "bos_token_id")?;
    let eos = enabled_id("tokenizer.ggml.add_eos_token", "eos_token_id")?;
    if bos.is_none() && eos.is_none() {
        return Ok(Value::Null);
    }
    let mut single = Vec::new();
    if let Some(id) = bos {
        single.push(json!({"ids": [id]}));
    }
    single.push(json!({"seq": "A"}));
    if let Some(id) = eos {
        single.push(json!({"ids": [id]}));
    }
    let mut pair = single.clone();
    pair.push(json!({"seq": "B", "type_id": 1}));
    if let Some(id) = eos {
        pair.push(json!({"ids": [id], "type_id": 1}));
    }
    Ok(json!({"type": "TemplateProcessing", "single": single, "pair": pair}))
}

fn special_token_kwargs(
    metadata: &HashMap<String, GgufMetadataValue>,
) -> Result<Map<String, Value>, Error> {
    let Some(tokens) = metadata
        .get("tokenizer.ggml.tokens")
        .and_then(GgufMetadataValue::as_strings)
    else {
        return Ok(Map::new());
    };
    let mut kwargs = Map::new();
    for (metadata_name, kwarg_name) in [
        ("bos_token_id", "bos_token"),
        ("eos_token_id", "eos_token"),
        ("unknown_token_id", "unk_token"),
        ("padding_token_id", "pad_token"),
        ("separator_token_id", "sep_token"),
    ] {
        if let Some(token) = special_token(metadata, tokens, metadata_name)? {
            kwargs.insert(kwarg_name.into(), Value::String(token));
        }
    }
    Ok(kwargs)
}

fn special_token(
    metadata: &HashMap<String, GgufMetadataValue>,
    tokens: &MetadataStrings,
    name: &str,
) -> Result<Option<String>, Error> {
    Ok(special_index(metadata, tokens, name)?.map(|id| tokens[id].to_owned()))
}

fn special_index(
    metadata: &HashMap<String, GgufMetadataValue>,
    tokens: &MetadataStrings,
    name: &str,
) -> Result<Option<usize>, Error> {
    let id = if name == "eos_token_id" {
        special_ids(metadata, name)?.into_iter().next()
    } else {
        special_id(metadata, name)?
    };
    // Some original SentencePiece exports retain the conventional control
    // pieces without duplicating their IDs as separate metadata fields.
    let id = id.or_else(|| {
        if metadata.get("tokenizer.ggml.model")?.as_str()? != "llama" {
            return None;
        }
        let (index, piece) = match name {
            "bos_token_id" => (1, "<s>"),
            "eos_token_id" => (2, "</s>"),
            _ => return None,
        };
        (tokens.get(index) == Some(piece)).then_some(index)
    });
    if let Some(index) = id.filter(|&index| index >= tokens.len()) {
        return Err(tokenizer_error(format!(
            "tokenizer.ggml.{name}={index} is outside the vocabulary"
        )));
    }
    Ok(id)
}

fn special_ids(
    metadata: &HashMap<String, GgufMetadataValue>,
    name: &str,
) -> Result<Vec<usize>, Error> {
    let key = format!("tokenizer.ggml.{name}");
    let Some(value) = metadata.get(&key) else {
        return Ok(Vec::new());
    };
    let values = value
        .to_i64_vec()
        .ok_or_else(|| tokenizer_error(format!("{key} must be an integer or integer array")))?;
    values
        .into_iter()
        .map(|id| {
            u32::try_from(id).map(|id| id as usize).map_err(|_| {
                tokenizer_error(format!(
                    "{key} must contain integers from 0 through {}",
                    u32::MAX
                ))
            })
        })
        .collect()
}

fn special_id(
    metadata: &HashMap<String, GgufMetadataValue>,
    name: &str,
) -> Result<Option<usize>, Error> {
    let key = format!("tokenizer.ggml.{name}");
    metadata
        .get(&key)
        .map(|value| {
            value
                .as_i64()
                .and_then(|id| usize::try_from(id).ok())
                .ok_or_else(|| tokenizer_error(format!("{key} must be a non-negative integer")))
        })
        .transpose()
}

fn metadata_bool(
    metadata: &HashMap<String, GgufMetadataValue>,
    key: &str,
) -> Result<Option<bool>, Error> {
    metadata
        .get(key)
        .map(|value| {
            value
                .as_bool()
                .ok_or_else(|| tokenizer_error(format!("{key} must be a boolean")))
        })
        .transpose()
}

fn tokenizer_error(message: impl Into<String>) -> Error {
    Error::InvalidTokenizer(format!("GGUF tokenizer error: {}", message.into()))
}

#[cfg(test)]
mod tests {
    use oi_kit_inference_gguf::{
        MetadataArray as GgufMetadataArray, MetadataValue as GgufMetadataValue,
    };

    use super::*;

    fn gpt_pieces<'a>(
        metadata: &HashMap<String, GgufMetadataValue>,
        input: &'a str,
    ) -> Vec<&'a str> {
        use tokenizers::pipeline::{PreTokenize, PreTokenizerScratch};

        let config = build_gpt(&["x"].into(), metadata).unwrap();
        let tokenizer = tokenizers::from_json(&serde_json::to_string(&config).unwrap()).unwrap();
        assert!(tokenizer.get_normalizers().is_empty());
        let mut spans = Vec::new();
        tokenizer
            .get_pre_tokenizer()
            .pre_tokenize(input, &mut PreTokenizerScratch::default(), &mut spans)
            .unwrap();
        spans
            .into_iter()
            .map(|span| &input[span.start as usize..span.end as usize])
            .collect()
    }

    #[test]
    fn phi4_preserves_three_digit_and_whitespace_boundaries() {
        let metadata = HashMap::from([
            (
                "general.architecture".into(),
                GgufMetadataValue::String("phi3".into()),
            ),
            (
                "tokenizer.ggml.merges".into(),
                GgufMetadataValue::Array(GgufMetadataArray::String([].into())),
            ),
        ]);
        let input = "it's 1234567\n  A";
        let pieces = gpt_pieces(&metadata, input);
        assert_eq!(
            pieces,
            ["it", "'s", " ", "123", "456", "7", "\n", " ", " A"]
        );
    }

    #[test]
    fn phi4_chat_markers_consume_adjacent_whitespace() {
        let metadata = HashMap::from([
            (
                "general.architecture".into(),
                GgufMetadataValue::String("phi3".into()),
            ),
            (
                "tokenizer.ggml.model".into(),
                GgufMetadataValue::String("gpt2".into()),
            ),
            (
                "tokenizer.ggml.tokens".into(),
                GgufMetadataValue::Array(GgufMetadataArray::String(
                    ["x", "<|im_end|>", "Ġ"].into(),
                )),
            ),
            (
                "tokenizer.ggml.merges".into(),
                GgufMetadataValue::Array(GgufMetadataArray::String([].into())),
            ),
        ]);
        let tokenizer = from_metadata(&metadata).unwrap().unwrap().tokenizer;
        assert_eq!(
            tokenizer
                .encode("x  <|im_end|>  x", false)
                .unwrap()
                .get_ids(),
            [0, 1, 0]
        );
    }

    #[test]
    fn k2_horizon_preserves_joined_words_marks_and_three_digit_boundaries() {
        let metadata = HashMap::from([
            (
                "tokenizer.ggml.pre".into(),
                GgufMetadataValue::String("k2-horizon".into()),
            ),
            (
                "tokenizer.ggml.merges".into(),
                GgufMetadataValue::Array(GgufMetadataArray::String([].into())),
            ),
        ]);
        let input = "a\u{301}b x\u{200c}y\u{200d}z 1234567";
        let pieces = gpt_pieces(&metadata, input);
        assert_eq!(
            pieces,
            ["a\u{301}b", " x\u{200c}y\u{200d}z", " ", "123", "456", "7"]
        );
    }

    #[test]
    fn builds_embedded_gpt_tokenizer() {
        let metadata = HashMap::from([
            (
                "general.architecture".into(),
                GgufMetadataValue::String("qwen3".into()),
            ),
            (
                "tokenizer.ggml.model".into(),
                GgufMetadataValue::String("gpt2".into()),
            ),
            (
                "tokenizer.ggml.tokens".into(),
                GgufMetadataValue::Array(GgufMetadataArray::String(
                    [
                        "<eos>", "h", "e", "l", "o", "he", "ll", "hell", "hello", "<eos2>",
                    ]
                    .into(),
                )),
            ),
            (
                "tokenizer.ggml.merges".into(),
                GgufMetadataValue::Array(GgufMetadataArray::String(
                    ["h e", "l l", "he ll", "hell o"].into(),
                )),
            ),
            (
                "tokenizer.ggml.eos_token_id".into(),
                GgufMetadataValue::Array(GgufMetadataArray::Uint32(vec![0, 9])),
            ),
            (
                "tokenizer.ggml.add_eos_token".into(),
                GgufMetadataValue::Bool(true),
            ),
        ]);

        let loaded = from_metadata(&metadata).unwrap().unwrap();
        let encoding = loaded.tokenizer.encode("hello", true).unwrap();
        assert_eq!(encoding.get_ids(), &[8, 0]);
        assert_eq!(loaded.tokenizer.decode(&[0, 9], true).unwrap(), "");
        assert_eq!(loaded.template_kwargs["eos_token"], "<eos>");
    }

    #[test]
    fn pixtral_separates_case_runs_and_individual_digits_before_bpe() {
        let tokens = [
            "A", "B", "C", "a", "b", "c", "1", "2", "3", "AB", "ABC", "ab", "abc", "abcABC", "12",
            "123",
        ];
        let merges = ["A B", "AB C", "a b", "ab c", "abc ABC", "1 2", "12 3"];
        let metadata = HashMap::from([
            (
                "general.architecture".into(),
                GgufMetadataValue::String("mistral3".into()),
            ),
            (
                "tokenizer.ggml.model".into(),
                GgufMetadataValue::String("gpt2".into()),
            ),
            (
                "tokenizer.ggml.pre".into(),
                GgufMetadataValue::String("pixtral".into()),
            ),
            (
                "tokenizer.ggml.tokens".into(),
                GgufMetadataValue::Array(GgufMetadataArray::String(tokens.into())),
            ),
            (
                "tokenizer.ggml.merges".into(),
                GgufMetadataValue::Array(GgufMetadataArray::String(merges.into())),
            ),
        ]);
        let tokenizer = from_metadata(&metadata).unwrap().unwrap().tokenizer;
        let encoded = tokenizer.encode("abcABC123", false).unwrap();
        assert_eq!(encoded.get_ids(), &[12, 10, 6, 7, 8]);
        assert_eq!(
            tokenizer.decode(encoded.get_ids(), false).unwrap(),
            "abcABC123"
        );
    }

    #[test]
    fn uses_lfm2_pretokenizer_without_unicode_normalization() {
        let metadata = HashMap::from([
            (
                "general.architecture".into(),
                GgufMetadataValue::String("lfm2".into()),
            ),
            (
                "tokenizer.ggml.model".into(),
                GgufMetadataValue::String("gpt2".into()),
            ),
            (
                "tokenizer.ggml.pre".into(),
                GgufMetadataValue::String("lfm2".into()),
            ),
            (
                "tokenizer.ggml.tokens".into(),
                GgufMetadataValue::Array(GgufMetadataArray::String(["<eos>", "a"].into())),
            ),
            (
                "tokenizer.ggml.merges".into(),
                GgufMetadataValue::Array(GgufMetadataArray::String([].into())),
            ),
        ]);
        assert_eq!(
            gpt_pieces(&metadata, "abc1234567"),
            ["abc", "123", "456", "7"]
        );
    }

    #[test]
    fn gpt4o_direct_pieces_and_unused_rows_follow_embedded_metadata() {
        let metadata = HashMap::from([
            (
                "tokenizer.ggml.model".into(),
                GgufMetadataValue::String("gpt2".into()),
            ),
            (
                "tokenizer.ggml.pre".into(),
                GgufMetadataValue::String("gpt-4o".into()),
            ),
            (
                "tokenizer.ggml.tokens".into(),
                GgufMetadataValue::Array(GgufMetadataArray::String(
                    ["a", "b", "ab", "[PAD3]"].into(),
                )),
            ),
            (
                "tokenizer.ggml.token_type".into(),
                GgufMetadataValue::Array(GgufMetadataArray::Int32(vec![1, 1, 1, 5])),
            ),
            (
                "tokenizer.ggml.merges".into(),
                GgufMetadataValue::Array(GgufMetadataArray::String([].into())),
            ),
        ]);
        let tokenizer = from_metadata(&metadata).unwrap().unwrap().tokenizer;
        assert_eq!(tokenizer.encode("ab", false).unwrap().get_ids(), &[2]);
        assert!(tokenizer.id_to_token(3).is_none());
        assert_eq!(tokenizer.get_vocab_size(true), 3);
    }

    #[test]
    fn uses_gpt4o_family_pretokenizers_for_gpt_oss_and_inkling() {
        for (architecture, pre) in [("gpt-oss", "gpt-4o"), ("inkling", "inkling")] {
            let metadata = HashMap::from([
                (
                    "general.architecture".into(),
                    GgufMetadataValue::String(architecture.into()),
                ),
                (
                    "tokenizer.ggml.model".into(),
                    GgufMetadataValue::String("gpt2".into()),
                ),
                (
                    "tokenizer.ggml.pre".into(),
                    GgufMetadataValue::String(pre.into()),
                ),
                (
                    "tokenizer.ggml.tokens".into(),
                    GgufMetadataValue::Array(GgufMetadataArray::String(["a"].into())),
                ),
                (
                    "tokenizer.ggml.merges".into(),
                    GgufMetadataValue::Array(GgufMetadataArray::String([].into())),
                ),
            ]);
            assert_eq!(
                gpt_pieces(&metadata, "a\u{301}b1234567"),
                ["a\u{301}b", "123", "456", "7"]
            );
        }
    }

    #[test]
    fn qwen4_keeps_marks_in_words_and_emits_vocabulary_words_directly() {
        // Byte-level vocabulary in byte order, then extra pieces. The expected IDs
        // are llama.cpp 1579b025's `llama-tokenize` output for a GGUF carrying
        // exactly this vocabulary, these merges and `tokenizer.ggml.pre = qwen4`.
        let mut byte_level = Vec::new();
        let mut unprintable = 0;
        for byte in 0..=255u32 {
            if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
                byte_level.push(char::from_u32(byte).unwrap().to_string());
            } else {
                byte_level.push(char::from_u32(256 + unprintable).unwrap().to_string());
                unprintable += 1;
            }
        }
        let mark = "\u{cc}\u{123}";
        let mut tokens = byte_level;
        tokens.extend(["ab", "abc", &format!("a{mark}"), mark, "<|end|>"].map(str::to_owned));
        let mut token_types = vec![1; tokens.len()];
        token_types[260] = 3;
        let metadata = HashMap::from([
            (
                "general.architecture".into(),
                GgufMetadataValue::String("qwen4exp".into()),
            ),
            (
                "tokenizer.ggml.model".into(),
                GgufMetadataValue::String("gpt2".into()),
            ),
            (
                "tokenizer.ggml.pre".into(),
                GgufMetadataValue::String("qwen4".into()),
            ),
            (
                "tokenizer.ggml.tokens".into(),
                GgufMetadataValue::Array(GgufMetadataArray::String(tokens.into_iter().collect())),
            ),
            (
                "tokenizer.ggml.token_type".into(),
                GgufMetadataValue::Array(GgufMetadataArray::Int32(token_types)),
            ),
            (
                "tokenizer.ggml.merges".into(),
                GgufMetadataValue::Array(GgufMetadataArray::String(
                    ["a b", "\u{cc} \u{123}", &format!("a {mark}")].into(),
                )),
            ),
        ]);
        let tokenizer = from_metadata(&metadata).unwrap().unwrap().tokenizer;
        let input = "abc a\u{301}bc 12 abc<|end|>";
        let encoded = tokenizer.encode(input, false).unwrap();
        assert_eq!(
            encoded.get_ids(),
            &[257, 32, 258, 98, 99, 32, 49, 50, 32, 256, 99, 260]
        );
        assert_eq!(tokenizer.decode(encoded.get_ids(), false).unwrap(), input);
    }

    #[test]
    fn derives_llama_merges_from_scores() {
        let metadata = sentencepiece_metadata("llama");
        let loaded = from_metadata(&metadata).unwrap().unwrap();
        let encoding = loaded.tokenizer.encode("hi", false).unwrap();
        assert_eq!(encoding.get_ids(), &[5]);
        assert_eq!(
            loaded.tokenizer.decode(encoding.get_ids(), false).unwrap(),
            "hi"
        );
    }

    #[test]
    fn builds_gemma_unigram_tokenizer() {
        for family in ["gemma2", "gemma4", "diffusion-gemma"] {
            let metadata = sentencepiece_metadata(family);
            let loaded = from_metadata(&metadata).unwrap().unwrap();
            let encoding = loaded.tokenizer.encode("hi", false).unwrap();
            assert_eq!(encoding.get_ids(), &[5]);
            assert_eq!(
                loaded.tokenizer.decode(encoding.get_ids(), false).unwrap(),
                "hi"
            );
        }
    }

    #[test]
    fn builds_gemma_assistant_unigram_tokenizers() {
        for architecture in ["gemma4_assistant", "gemma4-assistant"] {
            let metadata = sentencepiece_metadata(architecture);
            let loaded = from_metadata(&metadata).unwrap().unwrap();
            let encoding = loaded.tokenizer.encode("hi", false).unwrap();
            assert_eq!(encoding.get_ids(), &[5], "{architecture}");
            assert_eq!(
                loaded.tokenizer.decode(encoding.get_ids(), false).unwrap(),
                "hi",
                "{architecture}"
            );
        }
    }

    #[test]
    fn gemma_decoder_preserves_literal_newlines() {
        let metadata = sentencepiece_metadata("gemma4");
        let tokenizer = from_metadata(&metadata).unwrap().unwrap().tokenizer;

        assert_eq!(
            tokenizer.decode(&[5, 6, 4, 7, 4], false).unwrap(),
            "hi\nhi\n\nhi"
        );
        assert_eq!(tokenizer.decode(&[5, 6, 5], false).unwrap(), "hi\n hi");
        assert_eq!(tokenizer.decode(&[5, 6, 1, 5], false).unwrap(), "hi\n  hi");
        let encoding = tokenizer.encode("hi\nhi", false).unwrap();
        assert_eq!(
            tokenizer.decode(encoding.get_ids(), false).unwrap(),
            "hi\nhi"
        );
    }

    #[test]
    fn gemma_bpe_merges_preserve_cross_word_and_newline_tokens() {
        let mut metadata = sentencepiece_metadata("diffusion-gemma");
        metadata.remove("tokenizer.ggml.scores");
        metadata.insert(
            "tokenizer.ggml.tokens".into(),
            GgufMetadataValue::Array(GgufMetadataArray::String(
                ["<unk>", "▁", "a", "b", "ab", "▁ab", "ab▁ab", "\n", "\n\n"].into(),
            )),
        );
        metadata.insert(
            "tokenizer.ggml.merges".into(),
            GgufMetadataValue::Array(GgufMetadataArray::String(
                ["a b", "▁ ab", "ab ▁ab", "\n \n"].into(),
            )),
        );
        metadata.insert(
            "tokenizer.ggml.add_space_prefix".into(),
            GgufMetadataValue::Bool(false),
        );
        let tokenizer = from_metadata(&metadata).unwrap().unwrap().tokenizer;
        let encoded = tokenizer.encode("ab ab\n\n", false).unwrap();
        assert_eq!(encoded.get_ids(), [6, 8]);
        assert_eq!(
            tokenizer.decode(encoded.get_ids(), false).unwrap(),
            "ab ab\n\n"
        );
    }

    #[test]
    #[ignore = "requires the pinned published GGUF and official tokenizer JSON"]
    fn released_diffusion_gemma_bpe_matches_official_tokenizer() {
        let path = std::env::var_os("OI_KIT_INFERENCE_DIFFUSION_GGUF").expect("GGUF path");
        let root = std::path::PathBuf::from(
            std::env::var_os("OI_KIT_INFERENCE_DIFFUSION_CHECKPOINT")
                .expect("official checkpoint path"),
        );
        let checkpoint = oi_kit_inference_gguf::Checkpoint::open(path).unwrap();
        let metadata = checkpoint
            .metadata()
            .iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        let actual = from_metadata(&metadata).unwrap().unwrap().tokenizer;
        let expected = TokenizerReader::from_file(root.join("tokenizer.json")).unwrap();
        for text in [
            "Hello, world!",
            "  leading  and trailing  ",
            "line one\n\nline two\tend",
            "España 日本語 👩‍💻",
            "<bos><start_of_turn>user\nWhat is 2 + 2?<end_of_turn>\n",
        ] {
            let a = actual.encode(text, false).unwrap();
            let b = expected.encode(text, false).unwrap();
            assert_eq!(a.get_ids(), b.get_ids(), "{text:?}");
            assert_eq!(
                actual.decode(a.get_ids(), false).unwrap(),
                expected.decode(b.get_ids(), false).unwrap(),
                "{text:?}"
            );
        }
    }

    fn sentencepiece_metadata(architecture: &str) -> HashMap<String, GgufMetadataValue> {
        HashMap::from([
            (
                "general.architecture".into(),
                GgufMetadataValue::String(architecture.into()),
            ),
            (
                "tokenizer.ggml.model".into(),
                GgufMetadataValue::String("llama".into()),
            ),
            (
                "tokenizer.ggml.tokens".into(),
                GgufMetadataValue::Array(GgufMetadataArray::String(
                    ["<unk>", "▁", "h", "i", "hi", "▁hi", "\n", "\n\n"].into(),
                )),
            ),
            (
                "tokenizer.ggml.scores".into(),
                GgufMetadataValue::Array(GgufMetadataArray::Float32(vec![
                    0.0, 1.0, 2.0, 2.0, 3.0, 10.0, 1.0, 1.0,
                ])),
            ),
            (
                "tokenizer.ggml.unknown_token_id".into(),
                GgufMetadataValue::Uint32(0),
            ),
        ])
    }
}
