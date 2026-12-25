//! Released tokenizer vocabulary and reserved-identity policy.
use super::FamilyConfig;
use crate::decoder::Config;

pub use crate::pixtral::tokenizer::TokenizerPolicyError;
pub(super) use crate::pixtral::tokenizer::MISTRAL_TOKENS;
/// Checks the full fast-tokenizer mapping, including the VLM's extra placeholder
/// row. This policy does not select a backend or allocate a native tensor.
pub fn validate(
    config: &FamilyConfig,
    tokenizer: &oi_kit_inference_text::tokenizer::Tokenizer,
) -> Result<(), TokenizerPolicyError> {
    let vocabulary = oi_kit_inference_text::tokenizer::token_id_vocabulary(tokenizer);
    validate_vocabulary(config, &vocabulary)
}

/// Checks the canonical, bidirectionally consistent ID mapping of a fast tokenizer.
pub fn validate_vocabulary(
    config: &FamilyConfig,
    vocabulary: &std::collections::BTreeMap<u32, String>,
) -> Result<(), TokenizerPolicyError> {
    let mut reserved = if config.is_causal() {
        MISTRAL_TOKENS
            .into_iter()
            .map(|(name, id)| (name.to_owned(), id))
            .collect()
    } else {
        vec![
            ("<s>".to_owned(), 1),
            ("<|im_end|>".to_owned(), 11),
            (
                format!("<SPECIAL_{}>", config.mask_token_id),
                config.mask_token_id,
            ),
        ]
    };
    if !config.is_causal() && config.vision.is_some() {
        reserved.extend(
            super::processing::IMAGE_TOKENS
                .into_iter()
                .map(|(token, id)| (token.to_owned(), id)),
        );
    }
    crate::pixtral::tokenizer::validate_reserved(
        config.vocabulary_size() as u64,
        vocabulary,
        reserved,
    )
}
