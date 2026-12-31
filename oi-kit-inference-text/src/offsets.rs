//! Tokenization for consumers that need exact byte positions in the original input.

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
};

use crate::{
    error::Error,
    tokenizer::{token_id_vocabulary, Encoding, TokenByteDecoder, TokenizerReader},
};

/// A byte-preserving BPE tokenizer with source alignment.
///
/// Ordinary tokens use the byte-level alphabet. Added tokens, including
/// non-special ones, match literal UTF-8 before byte-level pre-tokenization.
pub struct OffsetTokenizer {
    reader: TokenizerReader,
    decoder: TokenByteDecoder,
    literals: HashMap<u32, String>,
}

/// Token IDs paired with half-open byte ranges in the original UTF-8 input.
pub struct OffsetEncoding {
    encoding: Encoding,
    offsets: Vec<(usize, usize)>,
}

impl OffsetEncoding {
    /// Token IDs in input order.
    pub fn get_ids(&self) -> &[u32] {
        self.encoding.get_ids()
    }

    /// One source range per token ID. Tokens sharing a UTF-8 scalar overlap.
    pub fn get_offsets(&self) -> &[(usize, usize)] {
        &self.offsets
    }
}

impl OffsetTokenizer {
    /// Loads a byte-level BPE tokenizer without normalization, padding,
    /// truncation, whitespace stripping or post-processing of source ranges.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        // The compiled pipeline retains templates but discards offset trimming.
        #[derive(serde::Deserialize)]
        struct Config {
            post_processor: Option<serde_json::Value>,
        }
        let config: Config = serde_json::from_slice(bytes)?;
        if config.post_processor.is_some_and(|processor| {
            processor["type"] != "ByteLevel" || processor["trim_offsets"] != false
        }) {
            return Err(Error::InvalidTokenizer(
                "source offsets require an absent or untrimmed ByteLevel post-processor".into(),
            ));
        }
        let reader = TokenizerReader::from_bytes(bytes)?;
        let literals = reader.offset_literals().map_err(Error::InvalidTokenizer)?;
        Ok(Self {
            reader,
            decoder: TokenByteDecoder::byte_level(),
            literals,
        })
    }

    /// Encodes without inserting special tokens. Fails if the token bytes
    /// do not reproduce the entire input exactly and in order.
    pub fn encode(&self, text: &str) -> Result<OffsetEncoding, Error> {
        let encoding = self.reader.encode(text, false)?;
        let mut offsets = Vec::with_capacity(encoding.len());
        let mut remaining = text.as_bytes();
        for &id in encoding.get_ids() {
            let bytes = self.token_bytes(id)?;
            let start = text.len() - remaining.len();
            remaining = remaining
                .strip_prefix(bytes.as_ref())
                .filter(|_| !bytes.is_empty())
                .ok_or_else(|| {
                    Error::InvalidTokenizer(format!(
                        "token {id} does not match source byte {start}"
                    ))
                })?;
            let end = text.len() - remaining.len();
            // A BPE boundary can fall inside a scalar. Round only the reported
            // span outwards, keeping the byte cursor exact for the next token.
            offsets.push((
                text.floor_char_boundary(start),
                text.ceil_char_boundary(end),
            ));
        }
        if !remaining.is_empty() {
            return Err(Error::InvalidTokenizer(
                "tokens do not cover the full input".into(),
            ));
        }
        Ok(OffsetEncoding { encoding, offsets })
    }

    fn token_bytes(&self, id: u32) -> Result<Cow<'_, [u8]>, Error> {
        if let Some(literal) = self.literals.get(&id) {
            return Ok(Cow::Borrowed(literal.as_bytes()));
        }
        let token = self
            .reader
            .id_to_token(id)
            .ok_or_else(|| Error::InvalidTokenizer(format!("missing spelling for token {id}")))?;
        self.decoder
            .token_bytes(&token)
            .map(Cow::Owned)
            .map_err(Error::InvalidTokenizer)
    }

    /// Decodes IDs, preserving special tokens.
    pub fn decode(&self, ids: &[u32]) -> Result<String, Error> {
        Ok(self.reader.decode(ids, false)?)
    }

    /// Looks up a vocabulary spelling.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.reader.token_to_id(token)
    }

    /// Spellings of all explicitly registered special tokens.
    pub fn special_tokens(&self) -> impl Iterator<Item = String> {
        self.reader.special_tokens().into_values()
    }

    /// Canonical token IDs and spellings that round-trip in both directions.
    pub fn token_id_vocabulary(&self) -> BTreeMap<u32, String> {
        token_id_vocabulary(&self.reader)
    }
}
