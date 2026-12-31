//! Immutable tokenizer operations shared by chat, inference and grammar compilation.

use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
    sync::OnceLock,
};

use tokenizers::{
    decoders::Decoder,
    pipeline::{Model, Normalizer, PieceNormalizer},
    DecodeOptions, EncodeOptions,
};

/// A tokenizer loading, encoding or decoding failure with its underlying cause.
pub type TokenizerError = Box<dyn std::error::Error + Send + Sync>;

/// Encoded text in model input order.
pub struct Encoding(tokenizers::Encoding);

impl Encoding {
    /// Number of token IDs.
    pub fn len(&self) -> usize {
        self.get_ids().len()
    }

    /// Whether the input produced no token IDs.
    pub fn is_empty(&self) -> bool {
        self.get_ids().is_empty()
    }

    /// Token IDs, including any requested special tokens.
    pub fn get_ids(&self) -> &[u32] {
        self.0.ids()
    }
}

/// Immutable tokenization configuration and lazily computed vocabulary bounds.
#[derive(Clone)]
pub struct TokenizerReader {
    tokenizer: tokenizers::Tokenizer,
    bounds: OnceLock<Option<(u32, usize)>>,
}

impl TokenizerReader {
    /// Loads a Hugging Face tokenizer JSON file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        Self::from_bytes(std::fs::read(path)?)
    }

    /// Loads a Hugging Face tokenizer JSON document.
    pub fn from_bytes(bytes: impl AsRef<[u8]>) -> Result<Self, TokenizerError> {
        tokenizers::from_bytes(bytes).map(Self::new)
    }

    pub(crate) fn from_canonical_json(json: &str) -> Result<Self, TokenizerError> {
        tokenizers::from_json(json).map(Self::new)
    }

    fn new(tokenizer: tokenizers::Tokenizer) -> Self {
        Self {
            tokenizer,
            bounds: OnceLock::new(),
        }
    }

    /// Encodes a single text input.
    pub fn encode(
        &self,
        text: impl AsRef<str>,
        add_special_tokens: bool,
    ) -> Result<Encoding, TokenizerError> {
        let options = EncodeOptions::default().with_add_special_tokens(add_special_tokens);
        self.encode_one(text.as_ref(), options)
    }

    /// Encodes the complete input without special tokens, padding or truncation.
    pub fn encode_unpadded(&self, text: &str) -> Result<Encoding, TokenizerError> {
        self.encode_one(
            text,
            EncodeOptions::no_specials()
                .without_padding()
                .without_truncation(),
        )
    }

    fn encode_one(&self, text: &str, options: EncodeOptions) -> Result<Encoding, TokenizerError> {
        let mut batch = self.tokenizer.encode(text, &options).wait()?;
        batch
            .pop()
            .map(Encoding)
            .ok_or_else(|| "missing tokenizer output".into())
    }

    pub(super) fn encode_batch(
        &self,
        inputs: Vec<String>,
    ) -> Result<Vec<Encoding>, TokenizerError> {
        Ok(self
            .tokenizer
            .encode(inputs, &EncodeOptions::no_specials())
            .wait()?
            .into_iter()
            .map(Encoding)
            .collect())
    }

    /// Decodes a sequence of token IDs.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, TokenizerError> {
        self.tokenizer.decode(
            ids,
            &DecodeOptions::default().with_skip_special_tokens(skip_special_tokens),
        )
    }

    /// Looks up a token by its vocabulary spelling.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }

    /// Looks up the spelling for a token ID.
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.tokenizer.id_to_token(id)
    }

    /// Number of vocabulary entries. Sparse IDs can exceed this count.
    pub fn get_vocab_size(&self, include_added: bool) -> usize {
        self.tokenizer.get_vocab_size(include_added)
    }

    pub(super) fn vocabulary(&self) -> impl Iterator<Item = (String, u32)> + '_ {
        self.tokenizer.get_vocab(true)
    }

    /// IDs and spellings explicitly registered as special tokens.
    pub fn special_tokens(&self) -> BTreeMap<u32, String> {
        self.tokenizer
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .filter(|(_, token)| token.special)
            .map(|(id, token)| (id, token.content))
            .collect()
    }

    /// Looks up a spelling only if registered as an added token.
    pub fn added_token_id(&self, spelling: &str) -> Option<u32> {
        self.tokenizer
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .find_map(|(id, token)| (token.content == spelling).then_some(id))
    }

    /// Builds a reader for tokenizing continuations without inserting a
    /// start-of-input prefix. Readers with no such prefix share the pipeline.
    pub fn without_input_prefixes(&self) -> Result<Self, TokenizerError> {
        let prepend = self
            .tokenizer
            .get_normalizers()
            .iter()
            .any(|n| matches!(n, Normalizer::Prepend(_)));
        let metaspace = matches!(self.tokenizer.get_piece_normalizer(),
            Some(PieceNormalizer::Metaspace(m)) if m.prepend() != tokenizers::piece_normalizers::PrependScheme::Never);
        if !prepend && !metaspace {
            return Ok(self.clone());
        }
        // The canonical writer flattens nested normalizer sequences. Changing
        // the immutable pipeline requires reloading its canonical configuration.
        let mut config: serde_json::Value =
            serde_json::from_str(&tokenizers::to_json(&self.tokenizer)?)?;
        if prepend {
            let normalizer = &mut config["normalizer"];
            if let Some(members) = normalizer["normalizers"].as_array_mut() {
                members.retain(|member| member["type"] != "Prepend");
            } else {
                *normalizer = serde_json::Value::Null;
            }
        }
        if metaspace {
            config["piece_normalizer"]["prepend"] = "never".into();
        }
        Self::from_bytes(serde_json::to_vec(&config)?)
    }

    fn vocabulary_bounds(&self) -> Option<(u32, usize)> {
        *self.bounds.get_or_init(|| {
            self.vocabulary()
                .map(|(token, id)| (id, token.len()))
                .reduce(|(id, len), (next_id, next_len)| (id.max(next_id), len.max(next_len)))
        })
    }

    /// Largest ID in the forward vocabulary, including added tokens and aliases.
    pub fn max_token_id(&self) -> Option<u32> {
        self.vocabulary_bounds().map(|(id, _)| id)
    }

    /// Longest vocabulary spelling in bytes, including added tokens and aliases.
    pub fn max_token_bytes(&self) -> Option<usize> {
        self.vocabulary_bounds().map(|(_, len)| len)
    }
}

impl TokenizerReader {
    /// Conservative byte bound for one full decode, including expansion at
    /// each stage of the decoder chain. Returns None on overflow or an unknown stage.
    pub fn decoded_byte_bound(&self, max_tokens: u64) -> Option<u64> {
        use tokenizers::decoders::Decoder as D;
        fn decoded_bound(decoder: &D, bytes: u64, count: u64) -> Option<u64> {
            match decoder {
                D::Sequence(sequence) => sequence
                    .iter()
                    .try_fold(bytes, |bytes, decoder| decoded_bound(decoder, bytes, count)),
                D::ByteLevel(_) | D::ByteFallback(_) => bytes.checked_mul(3),
                D::BPE(bpe) if bpe.suffix.is_empty() => bytes.checked_mul(2)?.checked_add(count),
                D::BPE(_) | D::Metaspace(_) | D::Fuse(_) | D::Strip(_) => Some(bytes),
                D::WordPiece(_) => bytes.checked_add(count),
                D::CTC(_) => bytes.checked_mul(2)?.checked_add(count),
                D::Replace(replace) => bytes.checked_add(
                    bytes
                        .checked_add(count)?
                        .checked_mul(replace.content().len() as u64)?,
                ),
                _ => None,
            }
        }
        let token_bytes = self.max_token_bytes()? as u64;
        let raw = token_bytes.checked_mul(max_tokens)?;
        // Byte-level BPE decodes raw bytes directly, bypassing the decoder
        // chain. Each invalid byte can expand to one UTF-8 replacement scalar.
        if self.is_byte_level_bpe() {
            return raw.checked_mul(3);
        }
        match self.tokenizer.get_decoder() {
            Some(decoder) => decoded_bound(decoder, raw, max_tokens),
            None => raw.checked_add(max_tokens),
        }
    }

    fn is_byte_level_bpe(&self) -> bool {
        matches!(self.tokenizer.get_model(), Model::BPE(bpe) if bpe.is_byte_level())
    }

    /// Added tokens bypass the byte-level alphabet. Keep their exact spelling
    /// only for pipelines where they cannot absorb adjacent source bytes.
    pub(crate) fn offset_literals(&self) -> Result<HashMap<u32, String>, String> {
        if !self.is_byte_level_bpe()
            || !self.tokenizer.get_normalizers().is_empty()
            || self.tokenizer.get_piece_normalizer().is_some()
            || self.tokenizer.get_padding().is_some()
            || self.tokenizer.get_truncation().is_some()
        {
            return Err("source offsets require byte-level BPE without normalization, padding or truncation".into());
        }
        self.tokenizer
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .map(|(id, token)| {
                if token.lstrip || token.rstrip {
                    return Err(
                        "source offsets require added tokens without whitespace stripping".into(),
                    );
                }
                Ok((id, token.content))
            })
            .collect()
    }

    /// Interprets vocabulary spellings as bytes for grammar compilation.
    pub fn byte_decoder(&self) -> Result<TokenByteDecoder, TokenizerError> {
        #[derive(Default)]
        struct Parts {
            byte_level: bool,
            byte_fallback: bool,
            space_marker: Option<char>,
        }
        fn visit(decoder: &Decoder, parts: &mut Parts) {
            match decoder {
                Decoder::ByteLevel(_) => parts.byte_level = true,
                Decoder::ByteFallback(_) => parts.byte_fallback = true,
                Decoder::Replace(replace) if replace.content() == " " => {
                    if let tokenizers::normalizers::ReplacePattern::String(pattern) =
                        replace.pattern()
                    {
                        let mut chars = pattern.chars();
                        if let (Some(marker), None) = (chars.next(), chars.next()) {
                            parts.space_marker = Some(marker);
                        }
                    }
                }
                Decoder::Sequence(sequence) => {
                    for member in sequence {
                        visit(member, parts);
                    }
                }
                _ => {}
            }
        }
        let mut parts = Parts::default();
        if let Some(decoder) = self.tokenizer.get_decoder() {
            visit(decoder, &mut parts);
        }
        if parts.byte_fallback {
            Ok(TokenByteDecoder(DecoderKind::ByteFallback {
                space_marker: parts.space_marker.unwrap_or(' '),
            }))
        } else if parts.byte_level || self.is_byte_level_bpe() {
            Ok(TokenByteDecoder::byte_level())
        } else {
            Err("cannot determine byte encoding from tokenizer decoder".into())
        }
    }
}

/// Converts ordinary vocabulary spellings to the underlying byte sequence.
pub struct TokenByteDecoder(DecoderKind);

enum DecoderKind {
    ByteLevel(HashMap<char, u8>),
    ByteFallback { space_marker: char },
}

impl TokenByteDecoder {
    pub(crate) fn byte_level() -> Self {
        Self(DecoderKind::ByteLevel(byte_level_alphabet()))
    }

    /// Returns the bytes represented by an ordinary token.
    pub fn token_bytes(&self, token: &str) -> Result<Vec<u8>, String> {
        match &self.0 {
            DecoderKind::ByteLevel(alphabet) => token
                .chars()
                .map(|character| {
                    alphabet.get(&character).copied().ok_or_else(|| {
                        format!(
                            "byte-level token {token:?} contains unmapped character {character:?}"
                        )
                    })
                })
                .collect(),
            DecoderKind::ByteFallback { space_marker } => {
                if token.len() == 6 && token.starts_with("<0x") && token.ends_with('>') {
                    u8::from_str_radix(&token[3..5], 16)
                        .map(|byte| vec![byte])
                        .map_err(|error| format!("invalid byte-fallback token {token:?}: {error}"))
                } else if token.starts_with("<0x") {
                    Err(format!("invalid byte-fallback token {token:?}"))
                } else {
                    Ok(token.replace(*space_marker, " ").into_bytes())
                }
            }
        }
    }
}

fn byte_level_alphabet() -> HashMap<char, u8> {
    let mut alphabet = HashMap::with_capacity(256);
    let mut escaped = 0x100;
    for byte in 0..=u8::MAX {
        let character = byte as char;
        if matches!(character, '!'..='~' | '\u{00a1}'..='\u{00ac}' | '\u{00ae}'..='\u{00ff}') {
            alphabet.insert(character, byte);
        } else {
            alphabet.insert(
                char::from_u32(escaped).expect("valid byte-level scalar"),
                byte,
            );
            escaped += 1;
        }
    }
    alphabet
}
