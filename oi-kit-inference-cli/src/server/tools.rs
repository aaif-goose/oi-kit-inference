//! OpenAI function declarations and conversation history at the HTTP boundary.
use super::ApiError;
use oi_kit_inference::{
    api::{
        ChatInputRequest, ChatMessage, ChatPart, ChatPreparationOptions, ChatToolCall,
        ChatToolDefinition,
    },
    runtime::chat::{ParallelToolCallPolicy, ToolChoice},
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum Content {
    String(String),
    Parts(Vec<TextPart>),
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
pub(super) enum TextPart {
    Text { text: String },
}

impl Content {
    fn into_parts(self) -> Vec<ChatPart> {
        match self {
            Self::String(text) => vec![ChatPart::Text(text)],
            Self::Parts(parts) => parts
                .into_iter()
                .map(|TextPart::Text { text }| ChatPart::Text(text))
                .collect(),
        }
    }
}

#[derive(Deserialize)]
#[serde(tag = "role", rename_all = "lowercase", deny_unknown_fields)]
pub(super) enum Message {
    System {
        content: Content,
    },
    Developer {
        content: Content,
    },
    User {
        content: Content,
    },
    Assistant {
        content: Option<Content>,
        reasoning_content: Option<String>,
        tool_calls: Option<Vec<HistoryCall>>,
        // SDK message objects carry parsed projections and nullable output fields on replay.
        #[serde(rename = "parsed")]
        _parsed: Option<serde::de::IgnoredAny>,
        #[serde(rename = "refusal")]
        _refusal: Option<()>,
        #[serde(rename = "audio")]
        _audio: Option<()>,
        #[serde(rename = "function_call")]
        _function_call: Option<()>,
        #[serde(rename = "annotations")]
        _annotations: Option<Vec<serde::de::IgnoredAny>>,
    },
    Tool {
        tool_call_id: String,
        content: Content,
        name: Option<String>,
    },
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Kind {
    Function,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct HistoryCall {
    id: String,
    #[serde(rename = "type")]
    _kind: Kind,
    function: Invocation,
    #[serde(rename = "index")]
    _index: Option<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Invocation {
    name: String,
    arguments: String,
    #[serde(rename = "parsed_arguments")]
    _parsed_arguments: Option<serde::de::IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
pub(super) enum Function<T> {
    Function { function: T },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Definition {
    name: String,
    description: Option<String>,
    parameters: Option<Value>,
    // Native completion validates arguments against the declared schema in both modes.
    #[serde(rename = "strict")]
    _strict: Option<bool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Named {
    name: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Mode {
    Auto,
    None,
    Required,
}

#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum Choice {
    Mode(Mode),
    Named(Function<Named>),
}

fn messages(history: Vec<Message>) -> Result<Vec<ChatMessage>, ApiError> {
    let mut pending = HashMap::new();
    let mut results = BTreeMap::new();
    let mut messages = Vec::with_capacity(history.len());
    for message in history {
        if !pending.is_empty() && !matches!(message, Message::Tool { .. }) {
            return Err(ApiError::invalid(
                "Expected tool results for the preceding assistant calls",
            ));
        }
        let message = match message {
            Message::System { content } => ChatMessage::System(content.into_parts()),
            Message::Developer { content } => ChatMessage::Developer(content.into_parts()),
            Message::User { content } => ChatMessage::User(content.into_parts()),
            Message::Assistant {
                content,
                reasoning_content,
                tool_calls,
                ..
            } => {
                let tool_calls = tool_calls.unwrap_or_default();
                if content.is_none() && tool_calls.is_empty() {
                    return Err(ApiError::invalid(
                        "Assistant messages require content or tool_calls",
                    ));
                }
                let mut calls = Vec::with_capacity(tool_calls.len());
                for call in tool_calls {
                    if call.id.is_empty()
                        || call.function.name.is_empty()
                        || pending
                            .insert(call.id.clone(), (calls.len(), call.function.name.clone()))
                            .is_some()
                    {
                        return Err(ApiError::invalid(
                            "Assistant calls require distinct nonempty IDs and a function name",
                        ));
                    }
                    calls.push(
                        ChatToolCall::from_json_arguments(
                            Some(call.id),
                            call.function.name,
                            &call.function.arguments,
                        )
                        .map_err(ApiError::invalid)?,
                    );
                }
                ChatMessage::Assistant {
                    content: content.map(Content::into_parts).unwrap_or_default(),
                    reasoning_content,
                    tool_calls: calls,
                }
            }
            Message::Tool {
                tool_call_id,
                content,
                name,
            } => {
                let (index, function) = pending
                    .remove(&tool_call_id)
                    .ok_or_else(|| ApiError::invalid("Unknown or already answered tool_call_id"))?;
                if name.is_some_and(|name| name != function) {
                    return Err(ApiError::invalid(
                        "Tool result name differs from the assistant call",
                    ));
                }
                results.insert(
                    index,
                    ChatMessage::Tool {
                        tool_call_id,
                        name: Some(function),
                        content: content.into_parts(),
                    },
                );
                // Some native templates associate results with calls by position.
                if pending.is_empty() {
                    messages.extend(std::mem::take(&mut results).into_values());
                }
                continue;
            }
        };
        messages.push(message);
    }
    if !pending.is_empty() {
        return Err(ApiError::invalid(
            "Missing tool results for the preceding assistant calls",
        ));
    }
    Ok(messages)
}

pub(super) fn input(
    history: Vec<Message>,
    definitions: Vec<Function<Definition>>,
    choice: Option<Choice>,
    parallel: Option<bool>,
) -> Result<ChatInputRequest, ApiError> {
    let mut tools = Vec::with_capacity(definitions.len());
    let mut names = HashSet::new();
    for Function::Function { function } in definitions {
        if function.name.is_empty() || !names.insert(function.name.clone()) {
            return Err(ApiError::invalid("Tool names must be nonempty and unique"));
        }
        tools.push(ChatToolDefinition {
            name: function.name,
            description: function.description,
            parameters: function.parameters.unwrap_or_else(
                || json!({"type":"object","properties":{},"additionalProperties":false}),
            ),
        });
    }
    let choice = match choice {
        Some(Choice::Named(Function::Function { function })) => {
            if !names.contains(&function.name) {
                return Err(ApiError::invalid(
                    "tool_choice names an undeclared function",
                ));
            }
            tools.retain(|tool| tool.name == function.name);
            ToolChoice::Required
        }
        Some(Choice::Mode(Mode::Required)) if tools.is_empty() => {
            return Err(ApiError::invalid(
                "Required tool_choice needs at least one tool",
            ))
        }
        Some(Choice::Mode(Mode::Required)) => ToolChoice::Required,
        Some(Choice::Mode(Mode::None)) => ToolChoice::None,
        _ if tools.is_empty() => ToolChoice::None,
        _ => ToolChoice::Auto,
    };
    Ok(ChatInputRequest {
        messages: messages(history)?,
        tools,
        options: ChatPreparationOptions {
            tool_choice: choice,
            parallel_tool_calls: if parallel.unwrap_or(true) && choice != ToolChoice::None {
                ParallelToolCallPolicy::Enabled { max_calls: None }
            } else {
                ParallelToolCallPolicy::Disabled
            },
            add_generation_prompt: true,
            ..Default::default()
        },
    })
}
