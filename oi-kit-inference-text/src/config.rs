//! Private Tokenizers 1.x configuration for reconstructed vocabularies.
//!
//! Serialize large vocabulary and merge tables directly into the canonical
//! tokenizer.json format. Only small pipeline components use JSON values.

use std::collections::HashMap;

use serde::Serialize;
use serde_json::{json, Value};

use crate::{error::Error, tokenizer::TokenizerReader};

#[derive(Serialize)]
pub(crate) struct Config {
    version: &'static str,
    model: Model,
    pub normalizer: Value,
    pub piece_normalizer: Value,
    pub pre_tokenizer: Value,
    pub decoder: Value,
    pub post_processor: Value,
    pub added_tokens: Vec<AddedToken>,
}

#[derive(Serialize)]
#[serde(tag = "type")]
pub(crate) enum Model {
    #[serde(rename = "BPE")]
    Bpe(Bpe),
    Unigram {
        vocab: Vec<(String, f64)>,
        unk_id: Option<usize>,
        byte_fallback: bool,
    },
}

#[derive(Default, Serialize)]
pub(crate) struct Bpe {
    pub vocab: HashMap<String, u32>,
    pub merges: Vec<(String, String)>,
    pub byte_level: bool,
    pub ignore_merges: bool,
    pub fuse_unk: bool,
    pub byte_fallback: bool,
    pub unk_token: Option<String>,
}

#[derive(Serialize)]
pub(crate) struct AddedToken {
    id: u32,
    content: String,
    special: bool,
    single_word: bool,
    lstrip: bool,
    rstrip: bool,
    normalized: bool,
    control: bool,
}

impl AddedToken {
    pub fn special(id: u32, content: String) -> Self {
        Self::new(id, content, true, false)
    }

    pub fn new(id: u32, content: String, special: bool, strip: bool) -> Self {
        Self {
            id,
            content,
            special,
            single_word: false,
            lstrip: strip,
            rstrip: strip,
            normalized: false,
            control: false,
        }
    }
}

impl Config {
    pub fn new(model: Model) -> Self {
        Self {
            version: "2.0",
            model,
            normalizer: Value::Null,
            piece_normalizer: Value::Null,
            pre_tokenizer: Value::Null,
            decoder: Value::Null,
            post_processor: Value::Null,
            added_tokens: Vec::new(),
        }
    }

    pub fn byte_bpe(mut bpe: Bpe, pattern: Option<&str>) -> Self {
        // A byte-level tokenizer without a publisher split uses the GPT-2 pattern.
        const GPT2: &str =
            r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
        let (pattern, syntax) = match pattern {
            Some(pattern) => (pattern, "oniguruma"),
            None => (GPT2, "fancy_regex"),
        };
        bpe.byte_level = true;
        let mut config = Self::new(Model::Bpe(bpe));
        config.pre_tokenizer = json!({
            "type": "Split",
            "pattern": {"Regex": {"pattern": pattern, "syntax": syntax}},
            "behavior": "Isolated",
            "invert": false
        });
        config.decoder = json!({"type": "ByteLevel"});
        config
    }

    pub fn load(self) -> Result<TokenizerReader, Error> {
        let json = serde_json::to_string(&self)?;
        drop(self.model);
        let reader = TokenizerReader::from_canonical_json(&json)?;
        // The engine assigns new IDs in declaration order. The JSON id field
        // alone does not ensure the resulting IDs match the checkpoint.
        for token in self.added_tokens {
            if reader.token_to_id(&token.content) != Some(token.id)
                || reader.id_to_token(token.id).as_ref() != Some(&token.content)
            {
                return Err(Error::InvalidTokenizer(format!(
                    "added token {} was not registered at its declared ID",
                    token.id
                )));
            }
        }
        Ok(reader)
    }
}
