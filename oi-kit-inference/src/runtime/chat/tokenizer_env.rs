use std::{collections::HashSet, sync::Arc};

use llguidance::toktrie::{TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};
use oi_kit_inference_text::tokenizer::{
    TokenByteDecoder, Tokenizer as ChatTokenizer, TokenizerReader,
};

struct HuggingFaceTokenEnv {
    tokenizer: TokenizerReader,
    trie: TokTrie,
}

impl TokenizerEnv for HuggingFaceTokenEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<TokenId> {
        self.trie.tokenize_with_greedy_fallback(bytes, |text| {
            self.tokenizer
                .encode(text, false)
                .expect("tokenizer rejected valid UTF-8")
                .get_ids()
                .to_vec()
        })
    }

    fn tokenize_bytes_special(&self, bytes: &[u8]) -> Vec<TokenId> {
        self.trie.tokenize_with_greedy_fallback(bytes, |text| {
            self.trie.tokenize_with_special(text, |text| {
                self.tokenizer
                    .encode(text, false)
                    .expect("tokenizer rejected valid UTF-8")
                    .get_ids()
                    .to_vec()
            })
        })
    }
}

pub(super) fn from_tokenizer(
    tokenizer: &ChatTokenizer,
    eos_token_ids: &[u32],
) -> Result<TokEnv, String> {
    let tokenizer = tokenizer
        .without_input_prefixes()
        .map_err(|error| error.to_string())?;
    let decoder = tokenizer
        .byte_decoder()
        .map_err(|error| error.to_string())?;
    let vocabulary = oi_kit_inference_text::tokenizer::token_id_vocabulary(&tokenizer);
    let vocab_size = vocabulary
        .last_key_value()
        .and_then(|(&id, _)| id.checked_add(1))
        .ok_or("tokenizer has an empty or unrepresentable token ID domain")?;
    if let Some(id) = eos_token_ids.iter().find(|id| !vocabulary.contains_key(id)) {
        return Err(format!(
            "EOS token ID {id} has no consistent tokenizer mapping"
        ));
    }

    let mut info = TokRxInfo::new(vocab_size, 0);
    let token_bytes = vocabulary_bytes(&tokenizer, &vocabulary, &decoder, &mut info)?;
    if let Some(&primary_eos) = eos_token_ids.first() {
        info.tok_eos = primary_eos;
    }

    let mut trie = TokTrie::from(&info, &token_bytes);
    if eos_token_ids.len() > 1 {
        trie = trie.with_eos_tokens(eos_token_ids);
    }
    Ok(Arc::new(HuggingFaceTokenEnv { tokenizer, trie }))
}

fn vocabulary_bytes(
    tokenizer: &TokenizerReader,
    vocabulary: &std::collections::BTreeMap<u32, String>,
    decoder: &TokenByteDecoder,
    info: &mut TokRxInfo,
) -> Result<Vec<Vec<u8>>, String> {
    let mut token_bytes = vec![Vec::new(); info.vocab_size as usize];
    let mut special_ids = HashSet::new();

    for (id, spelling) in tokenizer.special_tokens() {
        if !vocabulary.contains_key(&id) {
            continue;
        }
        // Ordinary added tokens participate in text grammar literals and regexes.
        // In particular, promoting an ordinary </think> to a special token makes
        // it unreachable from a reasoning grammar that names its text spelling.
        // Dialects can still refer to any explicitly structural token by ID.
        match spelling.as_str() {
            "</s>" | "<|endoftext|>" | "<|end_of_text|>" | "<｜end▁of▁sentence｜>" | "<eos>" => {
                info.tok_eos = id
            }
            "<|end|>" | "<|eot_id|>" | "<|im_end|>" => info.tok_end_of_turn = Some(id),
            "<unk>" | "<|unk|>" => info.tok_unk = Some(id),
            "<pad>" | "<|pad|>" => info.tok_pad = Some(id),
            _ => {}
        }
        special_ids.insert(id);
    }

    // Empty slots are absent from TokTrie, not invented tokenizer entries.
    for (&id, token) in vocabulary {
        token_bytes[id as usize] = if special_ids.contains(&id) {
            let mut bytes = Vec::with_capacity(token.len() + 1);
            bytes.push(TokTrie::SPECIAL_TOKEN_MARKER);
            bytes.extend_from_slice(token.as_bytes());
            bytes
        } else {
            decoder.token_bytes(token)?
        };
    }

    Ok(token_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::{decoders::byte_level::ByteLevel, models::bpe::BPE, AddedToken};

    #[test]
    fn sparse_ids_keep_their_positions_and_unmapped_eos_is_rejected() {
        let model = BPE::builder()
            .vocab_and_merges([("a".to_owned(), 0), ("b".to_owned(), 5)], Vec::new())
            .build()
            .unwrap();
        let mut raw = tokenizers::Tokenizer::new(model);
        raw.with_decoder(Some(ByteLevel::default()));
        let tokenizer = ChatTokenizer::from_bytes(raw.to_string(false).unwrap()).unwrap();
        let environment = from_tokenizer(&tokenizer, &[5]).unwrap();
        assert_eq!(environment.tok_trie().vocab_size(), 6);
        assert_eq!(environment.tok_trie().token(5), b"b");
        assert!(environment.tok_trie().token(1).is_empty());
        assert!(from_tokenizer(&tokenizer, &[1])
            .err()
            .unwrap()
            .contains("no consistent tokenizer mapping"));
    }

    #[test]
    fn current_hugging_face_tokenizer_builds_toktrie_without_serialization() {
        let model = BPE::builder()
            .vocab_and_merges([("a".to_owned(), 0), ("Ġb".to_owned(), 1)], Vec::new())
            .build()
            .unwrap();
        let mut raw = tokenizers::Tokenizer::new(model);
        raw.with_decoder(Some(ByteLevel::new(false, false, true)));
        assert_eq!(
            raw.add_special_tokens([AddedToken::from("<|end|>", true).normalized(false)])
                .unwrap(),
            1
        );
        let tokenizer = ChatTokenizer::from_bytes(raw.to_string(false).unwrap()).unwrap();

        let environment = from_tokenizer(&tokenizer, &[2]).unwrap();

        assert_eq!(environment.tok_trie().token(0), b"a");
        assert_eq!(environment.tok_trie().token(1), b" b");
        assert_eq!(environment.tok_trie().token(2), b"\xff<|end|>");
        assert_eq!(environment.tok_trie().eos_tokens(), &[2]);
    }
}
