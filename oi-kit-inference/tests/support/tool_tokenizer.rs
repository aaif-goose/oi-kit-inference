use super::tokenizer_fixture::added_token;

/// One BPE token for each byte, so all tool grammar continuations are possible.
pub fn byte_bpe(markers: &[&str], special: bool) -> Vec<u8> {
    // Sorted GPT-2 byte alphabet. The 68 escaped bytes occupy U+0100..U+0143.
    let vocab = ('!'..='~')
        .chain('¡'..='¬')
        .chain('®'..='ÿ')
        .chain('\u{100}'..='\u{143}')
        .enumerate()
        .map(|(id, ch)| (ch.to_string(), id as u32))
        .collect::<std::collections::BTreeMap<_, _>>();
    let added = markers
        .iter()
        .enumerate()
        .map(|(index, token)| added_token((vocab.len() + index) as u32, token, special))
        .collect::<Vec<_>>();
    let config = serde_json::json!({
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "pre_tokenizer": {
            "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false
        },
        "decoder": {
            "type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true
        },
        "added_tokens": added
    });
    serde_json::to_vec(&config).unwrap()
}
