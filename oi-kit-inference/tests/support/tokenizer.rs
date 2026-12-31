//! Small Hugging Face tokenizer documents used by the facade tests.

use serde_json::{json, Value};
use std::collections::BTreeMap;

pub fn added_token(id: u32, content: &str, special: bool) -> Value {
    json!({
        "id": id, "content": content, "special": special,
        "single_word": false, "lstrip": false, "rstrip": false, "normalized": false
    })
}

/// A whitespace tokenizer with byte-level decoding. Sparse fixtures supply
/// the EOS ID explicitly, while dense fixtures can append it to the vocabulary.
pub fn chat_words(vocabulary: BTreeMap<String, u32>) -> Value {
    let eos = vocabulary
        .get("<|im_end|>")
        .copied()
        .unwrap_or(vocabulary.len() as u32);
    json!({
        "model": {"type": "WordLevel", "vocab": vocabulary, "unk_token": "[UNK]"},
        "pre_tokenizer": {"type": "Whitespace"},
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "added_tokens": [added_token(eos, "<|im_end|>", true)]
    })
}
