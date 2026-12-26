//! Vocabulary and image identity checks shared across decoder families.

/// Pixtral Large uses SentencePiece v7. Tekken reserves the same image
/// placeholder but a different pair of consecutive row and end IDs.
pub(crate) fn image_break(vocab: u64) -> u32 {
    if vocab == 32768 {
        14
    } else {
        12
    }
}

pub(crate) fn controls(vocab: u64) -> [(&'static str, u32); 5] {
    let line = image_break(vocab);
    [
        ("<s>", 1),
        ("</s>", 2),
        ("[IMG]", 10),
        ("[IMG_BREAK]", line),
        ("[IMG_END]", line + 1),
    ]
}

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

/// Checks the published image markers and readout extent.
pub fn validate_mistral(
    expected: u64,
    vocabulary: &std::collections::BTreeMap<u32, String>,
) -> Result<(), TokenizerPolicyError> {
    validate_reserved(
        expected,
        vocabulary,
        controls(expected)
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
    matches_vocabulary(131072, get)
}
pub(crate) fn matches_vocabulary<'a>(
    vocab: usize,
    get: impl Fn(&str) -> Option<&'a oi_kit_inference_gguf::MetadataValue>,
) -> bool {
    use oi_kit_inference_gguf::MetadataValue;
    let Some(tokens) = get("tokenizer.ggml.tokens").and_then(MetadataValue::as_strings) else {
        return false;
    };
    // The original Large GGUF stores the SentencePiece vocabulary and
    // token types but omits the redundant BOS and EOS metadata fields.
    let identity = |key, id| match get(key) {
        Some(value) => value.as_i64() == Some(id),
        None => vocab == 32768,
    };
    tokens.len() == vocab
        && controls(vocab as u64)
            .iter()
            .all(|&(s, i)| &tokens[i as usize] == s)
        && identity("tokenizer.ggml.bos_token_id", 1)
        && identity("tokenizer.ggml.eos_token_id", 2)
}
