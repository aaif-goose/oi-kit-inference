//! Tokenization for consumers that need exact byte positions in the original input.

use std::collections::BTreeMap;

use crate::error::Error;

/// A tokenizer that produces IDs and source spans in the same pass.
///
/// The offset-capable engine reads Hugging Face version 1 tokenizer files.
/// Decoding token spellings cannot recover offsets across normalization.
pub struct OffsetTokenizer(tokenizers_legacy::Tokenizer);

/// Token IDs paired with half-open byte ranges in the original UTF-8 input.
pub struct OffsetEncoding(tokenizers_legacy::Encoding);

impl OffsetEncoding {
    /// Token IDs in input order.
    pub fn get_ids(&self) -> &[u32] {
        self.0.get_ids()
    }

    /// One source range per token ID.
    pub fn get_offsets(&self) -> &[(usize, usize)] {
        self.0.get_offsets()
    }
}

impl OffsetTokenizer {
    /// Loads a tokenizer from JSON.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        Ok(Self(tokenizers_legacy::Tokenizer::from_bytes(bytes)?))
    }

    /// Encodes text without inserting special tokens.
    pub fn encode(&self, text: &str) -> Result<OffsetEncoding, Error> {
        Ok(OffsetEncoding(self.0.encode(text, false)?))
    }

    /// Decodes IDs, preserving special tokens.
    pub fn decode(&self, ids: &[u32]) -> Result<String, Error> {
        Ok(self.0.decode(ids, false)?)
    }

    /// Looks up a vocabulary spelling.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.0.token_to_id(token)
    }

    /// Spellings of all explicitly registered special tokens.
    pub fn special_tokens(&self) -> impl Iterator<Item = String> {
        self.0
            .get_added_tokens_decoder()
            .into_values()
            .filter(|token| token.special)
            .map(|token| token.content)
    }

    /// Canonical token IDs and spellings that round-trip in both directions.
    pub fn token_id_vocabulary(&self) -> BTreeMap<u32, String> {
        self.0
            .get_vocab(true)
            .into_iter()
            .filter(|(token, id)| self.0.id_to_token(*id).as_ref() == Some(token))
            .map(|(token, id)| (id, token))
            .collect()
    }
}
