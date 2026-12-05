//! Ordered comparison of GGUF and Hugging Face BPE rules.

use super::AudioGgufError;
use oi_kit_inference_gguf::MetadataStrings;
use serde::{
    de::{value::SeqAccessDeserializer, DeserializeSeed, SeqAccess, Visitor},
    Deserialize, Deserializer,
};
use serde_json::value::RawValue;
use std::{borrow::Cow, fmt};

/// Compares the sidecar's BPE rules in order, borrowing the JSON and decoding
/// one rule at a time. Both single-string and two-token spellings are supported.
pub(super) fn validate(bytes: &[u8], expected: &MetadataStrings) -> Result<(), AudioGgufError> {
    let sidecar: Sidecar = serde_json::from_slice(bytes)
        .map_err(|_| AudioGgufError::Metadata("sidecar tokenizer merges"))?;
    if matches!(
        serde_json::Deserializer::from_str(sidecar.model.merges.get())
            .deserialize_seq(ExpectedRules(expected)),
        Ok(true)
    ) {
        Ok(())
    } else {
        Err(AudioGgufError::Metadata(
            "sidecar merges differ from tokenizer.ggml.merges",
        ))
    }
}

#[derive(Deserialize)]
struct Sidecar<'a> {
    #[serde(borrow)]
    model: Model<'a>,
}
#[derive(Deserialize)]
struct Model<'a> {
    #[serde(borrow)]
    merges: &'a RawValue,
}
#[derive(Deserialize)]
struct Token<'a>(#[serde(borrow)] Cow<'a, str>);

struct ExpectedRule<'a>(&'a str);

impl<'de> DeserializeSeed<'de> for ExpectedRule<'_> {
    type Value = bool;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<bool, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for ExpectedRule<'_> {
    type Value = bool;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a BPE rule string or token pair")
    }

    fn visit_str<E>(self, spelling: &str) -> Result<bool, E> {
        Ok(self.0 == spelling)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, pair: A) -> Result<bool, A::Error> {
        let [Token(a), Token(b)] = Deserialize::deserialize(SeqAccessDeserializer::new(pair))?;
        Ok(self
            .0
            .split_once(' ')
            .is_some_and(|(left, right)| a == left && b == right))
    }
}

struct ExpectedRules<'a>(&'a MetadataStrings);

impl<'de> Visitor<'de> for ExpectedRules<'_> {
    type Value = bool;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("an array of BPE merge rules")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut rules: A) -> Result<bool, A::Error> {
        for rule in self.0.iter() {
            if rules.next_element_seed(ExpectedRule(rule))? != Some(true) {
                return Ok(false);
            }
        }
        Ok(rules.next_element::<serde::de::IgnoredAny>()?.is_none())
    }
}
