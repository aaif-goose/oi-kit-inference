//! OpenAI response-format admission and final content validation.
use super::ApiError;
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema { json_schema: SchemaDescription },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SchemaDescription {
    name: String,
    #[serde(rename = "description")]
    _description: Option<String>,
    // Both strictness settings use the supplied schema for constrained decoding.
    #[serde(rename = "strict")]
    _strict: Option<bool>,
    schema: serde_json::Map<String, Value>,
}

impl ResponseFormat {
    pub(super) fn schema(self) -> Result<Option<Value>, ApiError> {
        match self {
            Self::Text => Ok(None),
            Self::JsonObject => Ok(Some(json!({"type":"object"}))),
            Self::JsonSchema { json_schema } => {
                let name = &json_schema.name;
                if name.is_empty()
                    || name.len() > 64
                    || !name
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
                {
                    return Err(ApiError::invalid("json_schema.name must contain 1–64 letters, digits, underscores or hyphens"));
                }
                Ok(Some(Value::Object(json_schema.schema)))
            }
        }
    }
}
