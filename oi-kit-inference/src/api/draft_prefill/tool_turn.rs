//! Typed result revisions over committed tool calls. The ordinary chat
//! template and tokenizer define every candidate and submitted prefix.
use super::*;
use crate::api::{
    ChatInputPreparationError, ChatInputRequest, ChatMessage, ChatPart, ChatToolCall,
    PreparedChatRequest,
};
use crate::runtime::generation::storage::SnapshotStorage;

/// One complete result keyed by its completion event. Use `Vec<ChatPart>`
/// for multimodal history or results, including mixed text and media.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolResult<C = String> {
    /// Application call ID from `SemanticEvent::ToolCallCompleted`.
    pub tool_call_id: String,
    /// Entire replacement, including intentional whitespace. Empty text is valid.
    pub content: C,
}

/// A typed assistant turn and its private prefill. No model borrow or live
/// sampler is held while the application runs tools.
pub struct ToolTurn<T> {
    history: ChatInputRequest,
    draft: DraftPrefill<T>,
    assistant_bytes: u64,
}

/// One immutable revision. The first advance renders and encodes the
/// complete conversation. Drop it before changing results or submitting.
pub struct ToolResultRevision<'a, T, C = String, P = (crate::api::PreparedTypedChat, Vec<u32>)> {
    turn: &'a mut ToolTurn<T>,
    results: &'a [ToolResult<C>],
    prepared: Option<P>,
}

/// A revision retaining a counted, materialized media request across worker steps.
pub type MultimodalToolRevision<'a, T, P> =
    ToolResultRevision<'a, T, Vec<ChatPart>, PreparedChatRequest<P>>;

/// Failure to associate a result revision with its committed call or prepare it.
#[derive(Debug, thiserror::Error)]
pub enum ToolTurnError {
    /// No complete, accepted tool-call batch was retained.
    #[error("no completed assistant tool turn is available")]
    NoCompletedTurn,
    /// Results must cover every completed call once, in call order.
    #[error("expected {expected} tool results, received {actual}")]
    ResultCount {
        /// Number of completed assistant calls.
        expected: usize,
        /// Number of supplied results.
        actual: usize,
    },
    /// A result belongs to a different call.
    #[error("tool result at index {index} does not match the completed call")]
    CallMismatch {
        /// Zero-based position in this batch.
        index: usize,
    },
    /// Ordinary chat rendering, validation or encoding failed.
    #[error(transparent)]
    Preparation(#[from] ChatInputPreparationError),
    /// Draft prefill failed.
    #[error(transparent)]
    Generation(#[from] PreparedChatError),
}

#[derive(Default)]
pub(in crate::api) struct Assistant {
    text: String,
    reasoning: Option<String>,
    calls: Vec<ChatToolCall>,
    started: usize,
    invalid: bool,
    pub(in crate::api) bytes: u64,
}

impl Assistant {
    pub(super) fn from_output<B: TextGenerationBackend, S: TextExecutionSession<B>>(
        model: &LoadedModel<B, S>,
        chat: &crate::runtime::chat::PreparedChat,
        stops: &[String],
        output: &GenerationOutput,
        limit: u64,
    ) -> Result<Self, PreparedChatError> {
        use crate::api::request::{PreparedChatSemanticState, PreparedChatTokenDecoder};
        use oi_kit_inference_core::SpeculativeSemanticState;
        let control = crate::api::OutputMode::Semantic
            .prepare_control(chat, stops, model.token_validity.clone())
            .map_err(crate::api::loaded::map_prepared_chat_setup_error)?;
        let mut state = PreparedChatSemanticState::new(
            PreparedChatTokenDecoder {
                decoder: model.text_decoder(true),
            },
            control.parser,
            control.structural_tokens,
        );
        let mut assistant = Self::default();
        if !state.tool_calls_enabled() {
            return Ok(assistant);
        }
        let error = |e: oi_kit_inference_core::speculative::SpeculativeOutputError| {
            PreparedChatError::Semantic(e.to_string())
        };
        for token in output.token_ids() {
            state.push_token(*token).map_err(error)?;
            for event in state.take_events() {
                assistant.record(&event, limit);
            }
        }
        state.finish(output.finish_reason()).map_err(error)?;
        for event in state.take_events() {
            assistant.record(&event, limit);
        }
        Ok(if assistant.complete() {
            assistant
        } else {
            Self::default()
        })
    }

    pub(in crate::api) fn record(&mut self, event: &SemanticEvent, limit: u64) {
        use SemanticEvent::*;
        if self.invalid {
            return;
        }
        let charge = match event {
            ToolCallStart { .. } => {
                self.started += 1;
                return;
            }
            ToolCallRejected { .. } => {
                self.invalid = true;
                return;
            }
            ToolArgumentsDelta { .. } | Finished { .. } => return,
            TextDelta(text) | ReasoningDelta(text) => Some(text.len() as u64),
            ToolCallCompleted { .. } => event.snapshot_bytes(),
        };
        let Some(bytes) = charge
            .and_then(|n| self.bytes.checked_add(n))
            .filter(|n| *n <= limit)
        else {
            *self = Self {
                invalid: true,
                ..Default::default()
            };
            return;
        };
        self.bytes = bytes;
        match event {
            TextDelta(text) => self.text.push_str(text),
            ReasoningDelta(text) => self.reasoning.get_or_insert_default().push_str(text),
            ToolCallCompleted {
                index,
                id,
                name,
                arguments,
            } => {
                if *index != self.calls.len()
                    || self.calls.iter().any(|c| c.id.as_ref() == Some(id))
                {
                    self.invalid = true;
                    return;
                }
                self.calls.push(ChatToolCall {
                    id: Some(id.clone()),
                    name: name.clone(),
                    arguments: arguments.clone(),
                });
            }
            _ => unreachable!(),
        }
    }

    pub(in crate::api) fn complete(&self) -> bool {
        !self.invalid && !self.calls.is_empty() && self.calls.len() == self.started
    }
}

impl<T> DraftHandoff<T> {
    /// Appends the actual semantic assistant message to the supplied prior
    /// conversation. Supply next-turn tools and template options. Changes
    /// to the prior render automatically invalidate incompatible prefixes.
    pub fn into_tool_turn(
        self,
        mut history: ChatInputRequest,
    ) -> Result<ToolTurn<T>, ToolTurnError> {
        if !self.assistant.complete() {
            return Err(ToolTurnError::NoCompletedTurn);
        }
        history.messages.push(ChatMessage::Assistant {
            content: vec![ChatPart::Text(self.assistant.text)],
            reasoning_content: self.assistant.reasoning,
            tool_calls: self.assistant.calls,
        });
        Ok(ToolTurn {
            history,
            draft: self.draft,
            assistant_bytes: self.assistant.bytes,
        })
    }
}

impl<T> ToolTurn<T> {
    /// Typed prior conversation including the completed assistant turn.
    pub fn history(&self) -> &ChatInputRequest {
        &self.history
    }

    /// Retained decoder positions. They are provisional until checked against the final render.
    pub fn positions(&self) -> usize {
        self.draft.positions()
    }

    /// Logical retention, excluding the caller-supplied conversation.
    pub fn retained_bytes(&self) -> u64 {
        self.draft.retained_bytes() + self.assistant_bytes
    }

    /// Releases old checkpoints or the entire decoder prefix. Drop the
    /// turn to release the conversation and completed assistant message too.
    pub fn trim_to(&mut self, bytes: u64) -> u64 {
        self.draft
            .trim_to(bytes.saturating_sub(self.assistant_bytes));
        self.retained_bytes()
    }

    /// Reuse one render across worker steps. The revision borrows the
    /// turn and its result messages, leaving the model free between calls.
    pub fn revision<'a>(&'a mut self, results: &'a [ToolResult]) -> ToolResultRevision<'a, T> {
        ToolResultRevision {
            turn: self,
            results,
            prepared: None,
        }
    }

    /// Reuse a materialized input across worker steps. The model's prompt
    /// type is inferred from the call to `advance`.
    pub fn multimodal_revision<'a, P>(
        &'a mut self,
        results: &'a [ToolResult<Vec<ChatPart>>],
    ) -> MultimodalToolRevision<'a, T, P> {
        ToolResultRevision {
            turn: self,
            results,
            prepared: None,
        }
    }

    /// Constructs ordinary typed history. Revisions replace all result
    /// messages together. Use empty content for calls still waiting on data.
    pub fn request(&self, results: &[ToolResult]) -> Result<ChatInputRequest, ToolTurnError> {
        self.request_with(results, |text| vec![ChatPart::Text(text.clone())])
    }

    /// Constructs history with ordered text, image, audio or video parts.
    pub fn multimodal_request(
        &self,
        results: &[ToolResult<Vec<ChatPart>>],
    ) -> Result<ChatInputRequest, ToolTurnError> {
        self.request_with(results, Clone::clone)
    }

    fn request_with<C>(
        &self,
        results: &[ToolResult<C>],
        parts: impl Fn(&C) -> Vec<ChatPart>,
    ) -> Result<ChatInputRequest, ToolTurnError> {
        let Some(ChatMessage::Assistant { tool_calls, .. }) = self.history.messages.last() else {
            unreachable!("tool turns end with their assistant message")
        };
        if results.len() != tool_calls.len() {
            return Err(ToolTurnError::ResultCount {
                expected: tool_calls.len(),
                actual: results.len(),
            });
        }
        if let Some(index) = tool_calls
            .iter()
            .zip(results)
            .position(|(call, result)| call.id.as_ref() != Some(&result.tool_call_id))
        {
            return Err(ToolTurnError::CallMismatch { index });
        }
        let mut request = self.history.clone();
        for (call, result) in tool_calls.iter().zip(results) {
            request.messages.push(ChatMessage::Tool {
                tool_call_id: result.tool_call_id.clone(),
                name: Some(call.name.clone()),
                content: parts(&result.content),
            });
        }
        Ok(request)
    }
}

fn agree_render<B: TextGenerationBackend, S: TextExecutionSession<B>, R>(
    model: &LoadedModel<B, S>,
    local: Result<R, ToolTurnError>,
) -> Result<R, ToolTurnError> {
    if !model.runtime.session().requires_draft_agreement() {
        return local;
    }
    model.runtime.finish_text_preparation(
        oi_kit_inference_core::run_preparation::TextPreparationStage::Request,
        local,
        |error| PreparedChatError::Backend(error).into(),
    )
}

// A revision keeps either encoded text or a complete counted input. The
// text route remains available on backends without media preparation.
pub(in crate::api) trait RevisionInput<B: TextGenerationBackend, S: TextExecutionSession<B>, C>:
    Sized
{
    fn render<T>(
        model: &mut LoadedModel<B, S>,
        turn: &ToolTurn<T>,
        results: &[ToolResult<C>],
    ) -> Result<Self, ToolTurnError>;
    fn input(
        &self,
        model: &LoadedModel<B, S>,
    ) -> Result<PreparedChatInput<'_, S::Prompt>, ToolTurnError>;
}

impl<B: TextGenerationBackend, S: TextExecutionSession<B>> RevisionInput<B, S, String>
    for (crate::api::PreparedTypedChat, Vec<u32>)
{
    fn render<T>(
        model: &mut LoadedModel<B, S>,
        turn: &ToolTurn<T>,
        results: &[ToolResult],
    ) -> Result<Self, ToolTurnError> {
        let prepared = model.prepare_typed_chat(turn.request(results)?)?;
        let ids = model.encode_typed_text(&prepared)?;
        Ok((prepared, ids))
    }

    fn input(
        &self,
        model: &LoadedModel<B, S>,
    ) -> Result<PreparedChatInput<'_, S::Prompt>, ToolTurnError> {
        model.validate_typed_chat(&self.0)?;
        Ok(PreparedChatInput::token_ids(self.0.chat(), self.1.clone()))
    }
}

impl<B, S> RevisionInput<B, S, Vec<ChatPart>> for PreparedChatRequest<S::Prompt>
where
    B: TextGenerationBackend,
    S: TextExecutionSession<B>
        + oi_kit_inference_core::ModelCapabilitySession<B>
        + oi_kit_inference_core::MultimodalPreparationSession<B>,
    S::Prompt: Clone,
{
    fn render<T>(
        model: &mut LoadedModel<B, S>,
        turn: &ToolTurn<T>,
        results: &[ToolResult<Vec<ChatPart>>],
    ) -> Result<Self, ToolTurnError> {
        Ok(model.prepare_chat_input(turn.multimodal_request(results)?)?)
    }

    fn input(
        &self,
        model: &LoadedModel<B, S>,
    ) -> Result<PreparedChatInput<'_, S::Prompt>, ToolTurnError> {
        Ok(self.draft_input(model)?)
    }
}

#[allow(private_bounds)]
impl<T, C, P> ToolResultRevision<'_, T, C, P> {
    /// Advances a single nonfinal chunk. The render and any
    /// materialized media live only as long as this revision.
    pub fn advance<B, S>(
        &mut self,
        model: &mut LoadedModel<B, S>,
        settings: PreparedChatGenerationSettings,
        mut limits: DraftPrefillLimits,
        cancel: &GenerationCancellationToken,
    ) -> Result<DraftProgress, ToolTurnError>
    where
        B: TextGenerationBackend,
        P: RevisionInput<B, S, C>,
        S: TextExecutionSession<B>
            + NativeTextStateSession<B, NativeTextState = T>
            + AutomaticPromptCacheSession<B>,
    {
        let (input, draft) = match self.prepare(model, &mut limits, cancel)? {
            std::ops::ControlFlow::Continue(parts) => parts,
            std::ops::ControlFlow::Break(step) => return Ok(step),
        };
        Ok(model.advance_draft(draft, input, settings, limits, cancel)?)
    }

    pub(in crate::api) fn prepare<B, S>(
        &mut self,
        model: &mut LoadedModel<B, S>,
        limits: &mut DraftPrefillLimits,
        cancel: &GenerationCancellationToken,
    ) -> Result<
        std::ops::ControlFlow<
            DraftProgress,
            (PreparedChatInput<'_, S::Prompt>, &mut DraftPrefill<T>),
        >,
        ToolTurnError,
    >
    where
        B: TextGenerationBackend,
        P: RevisionInput<B, S, C>,
        S: TextExecutionSession<B>,
    {
        let idle = |status| {
            std::ops::ControlFlow::Break(DraftProgress {
                status,
                reused: 0,
                computed: 0,
                discarded: 0,
            })
        };
        if !collective::agree(&model.runtime, !cancel.is_cancelled())? {
            return Ok(idle(DraftStatus::Cancelled));
        }
        let available = limits.retained_bytes.checked_sub(self.turn.assistant_bytes);
        if !collective::agree(&model.runtime, available.is_some())? {
            return Ok(idle(DraftStatus::Budget));
        }
        limits.retained_bytes = available.expect("agreed budget");
        let rendered = if self.prepared.is_none() {
            P::render(model, self.turn, self.results).map(|p| self.prepared = Some(p))
        } else {
            Ok(())
        };
        let local = rendered.and_then(|()| {
            self.prepared
                .as_ref()
                .expect("prepared revision")
                .input(model)
        });
        let input = agree_render(model, local)?;
        Ok(std::ops::ControlFlow::Continue((
            input,
            &mut self.turn.draft,
        )))
    }
}

impl<B, S> LoadedModel<B, S>
where
    B: TextGenerationBackend,
    S: TextExecutionSession<B> + NativeTextStateSession<B> + AutomaticPromptCacheSession<B>,
{
    /// Renders the complete revised conversation and advances at most one
    /// bounded chunk. Coalesce pending updates and use a separate token for Send.
    pub fn advance_tool_turn(
        &mut self,
        turn: &mut ToolTurn<S::NativeTextState>,
        results: &[ToolResult],
        settings: PreparedChatGenerationSettings,
        limits: DraftPrefillLimits,
        cancel: &GenerationCancellationToken,
    ) -> Result<DraftProgress, ToolTurnError> {
        turn.revision(results)
            .advance(self, settings, limits, cancel)
    }

    /// Independently validates and tokenizes the submitted results, even
    /// when they differ from the last update. Pass both values to ordinary
    /// or controlled generation, which checks the exact prefix before adoption.
    pub fn finish_tool_turn(
        &mut self,
        turn: ToolTurn<S::NativeTextState>,
        results: &[ToolResult],
    ) -> Result<
        (
            PreparedChatRequest<S::Prompt>,
            DraftPrefill<S::NativeTextState>,
        ),
        ToolTurnError,
    > {
        let local = turn
            .request(results)
            .and_then(|request| Ok(self.prepare_chat_text_input(request)?));
        let prepared = agree_render(self, local)?;
        Ok((prepared, turn.draft))
    }
}

impl<B, S> LoadedModel<B, S>
where
    B: TextGenerationBackend,
    S: TextExecutionSession<B>
        + NativeTextStateSession<B>
        + AutomaticPromptCacheSession<B>
        + oi_kit_inference_core::ModelCapabilitySession<B>
        + oi_kit_inference_core::MultimodalPreparationSession<B>,
{
    /// Independently renders and materializes the final conversation with
    /// all media. Send verifies this request against the retained positions.
    pub fn finish_multimodal_tool_turn(
        &mut self,
        turn: ToolTurn<S::NativeTextState>,
        results: &[ToolResult<Vec<ChatPart>>],
    ) -> Result<
        (
            PreparedChatRequest<S::Prompt>,
            DraftPrefill<S::NativeTextState>,
        ),
        ToolTurnError,
    > {
        let local = turn
            .multimodal_request(results)
            .and_then(|request| Ok(self.prepare_chat_input(request)?));
        Ok((agree_render(self, local)?, turn.draft))
    }
}
