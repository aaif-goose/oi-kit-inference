//! Tekken vocabulary and image identity checks shared across decoder families.
/// Shared Tekken control tokens for causal text and Pixtral prompts.
pub(crate) const MISTRAL_TOKENS: [(&str, u32); 5] = [
    ("<s>", 1),
    ("</s>", 2),
    ("[IMG]", 10),
    ("[IMG_BREAK]", 12),
    ("[IMG_END]", 13),
];

/// Tokenizer assets disagree with the admitted neural vocabulary or reserved IDs.
#[derive(Debug, thiserror::Error)]
pub enum TokenizerPolicyError {
    /// Highest canonical ID does not match the released readout extent.
    #[error("tokenizer ID extent {actual} differs from neural vocabulary {expected}")]
    Vocabulary {
        /// Canonical tokenizer ID extent.
        actual: u64,
        /// Admitted readout row count.
        expected: u64,
    },
    /// A required reserved spelling maps to a different identity.
    #[error("required token {token} does not map to canonical ID {id}")]
    Reserved {
        /// Published canonical spelling.
        token: String,
        /// Required neural identity.
        id: u32,
    },
}

/// Checks the published Tekken markers and readout extent.
pub fn validate_mistral(
    expected: u64,
    vocabulary: &std::collections::BTreeMap<u32, String>,
) -> Result<(), TokenizerPolicyError> {
    validate_reserved(
        expected,
        vocabulary,
        MISTRAL_TOKENS
            .into_iter()
            .map(|(name, id)| (name.to_owned(), id)),
    )
}
pub(crate) fn validate_reserved(
    expected: u64,
    vocabulary: &std::collections::BTreeMap<u32, String>,
    reserved: impl IntoIterator<Item = (String, u32)>,
) -> Result<(), TokenizerPolicyError> {
    let extent = vocabulary
        .last_key_value()
        .map_or(0, |(id, _)| u64::from(*id) + 1);
    if extent != expected {
        return Err(TokenizerPolicyError::Vocabulary {
            actual: extent,
            expected,
        });
    }
    for (token, id) in reserved {
        if vocabulary.get(&id) != Some(&token) {
            return Err(TokenizerPolicyError::Reserved { token, id });
        }
    }
    Ok(())
}

/// Checks the released Tekken control vocabulary before binding a GGUF decoder.
pub(crate) fn matches_gguf<'a>(
    get: impl Fn(&str) -> Option<&'a oi_kit_inference_gguf::MetadataValue>,
) -> bool {
    use oi_kit_inference_gguf::MetadataValue;
    let Some(tokens) = get("tokenizer.ggml.tokens").and_then(MetadataValue::as_strings) else {
        return false;
    };
    tokens.len() == 131072
        && MISTRAL_TOKENS
            .iter()
            .all(|&(s, i)| &tokens[i as usize] == s)
        && get("tokenizer.ggml.bos_token_id").and_then(MetadataValue::as_i64) == Some(1)
        && get("tokenizer.ggml.eos_token_id").and_then(MetadataValue::as_i64) == Some(2)
}
