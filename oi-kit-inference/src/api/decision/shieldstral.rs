//! Shieldstral 1.0 uses a single next-token decision on a Ministral 3 prompt.

use crate::api::{
    ChatInputPreparationError, ChatInputRequest, ChatMessage, ChatPart, ChatPreparationOptions,
    LoadedModel, ObservedGenerationEvent, ObservedGenerationRecord, OutputMode,
    PreparedChatGenerationSettings, PreparedChatRequest, PreparedObservedGeneration, TraceLimits,
};
use oi_kit_inference_architectures::ModelKind;
use oi_kit_inference_core::{
    capture::*, GenerationConfigOverrides, ModelCapabilitySession, MultimodalPreparationSession,
    RgbImage, TextExecutionSession, TextGenerationBackend,
};
use std::ops::ControlFlow;

const SYSTEM: &str = concat!(
    "Judge whether the Document meets the requirements based on the Query ",
    "and the Instruction provided. Note that the answer can only be \"yes\" or \"no\"."
);
const SELECTION: &str = "shieldstral.answer";
const TOP: u64 = 20;

/// Failures during policy validation, prompt preparation or answer extraction.
#[derive(Debug, thiserror::Error)]
pub enum ShieldstralError {
    /// Invalid policy, evidence, checkpoint or threshold.
    #[error("invalid Shieldstral request: {0}")]
    InvalidRequest(&'static str),
    /// Chat, media or bounded capture admission failed.
    #[error(transparent)]
    Input(#[from] ChatInputPreparationError),
    /// The one-token prediction failed.
    #[error(transparent)]
    Generation(#[from] crate::api::PreparedChatError),
    /// The committed prediction did not contain usable answer scores.
    #[error("invalid Shieldstral answer: {0}")]
    InvalidAnswer(&'static str),
}

use ShieldstralError::{InvalidAnswer, InvalidRequest};
type Result<T> = std::result::Result<T, ShieldstralError>;

/// One policy question. Select Shieldstral weights explicitly, since the
/// architecture and vocabulary are shared with other Ministral 3 releases.
#[derive(Debug, Clone)]
pub struct ShieldstralRequest {
    /// Task framing and policy, including any criteria for the decision.
    pub instruction: String,
    /// One yes/no question. Phrase the condition to flag as the positive answer.
    pub query: String,
    /// Text evidence, or the caption following the images. May be empty for images.
    pub document: String,
    /// Ordered images. Leave empty for a text-only decision.
    pub images: Vec<RgbImage>,
}

impl ShieldstralRequest {
    /// Build the publisher's two messages, preserving document whitespace.
    pub fn into_chat(self) -> Result<ChatInputRequest> {
        if self.instruction.trim().is_empty() {
            return Err(InvalidRequest("missing instruction"));
        }
        if self.query.trim().is_empty() {
            return Err(InvalidRequest("missing query"));
        }
        if self.images.is_empty() && self.document.trim().is_empty() {
            return Err(InvalidRequest("missing document"));
        }
        let mut prefix = format!(
            "<Instruct>: {}\n\n<Query>: {}\n\n<Document>: ",
            self.instruction, self.query
        );
        let user = if self.images.is_empty() {
            prefix.push_str(&self.document);
            vec![ChatPart::Text(prefix)]
        } else {
            let mut parts = vec![ChatPart::Text(prefix)];
            parts.extend(self.images.into_iter().map(ChatPart::Image));
            // Keep the text/image/text order even for an uncaptioned image.
            let suffix = if self.document.is_empty() {
                "\n\n".to_owned()
            } else {
                format!(" {}\n\n", self.document)
            };
            parts.push(ChatPart::Text(suffix));
            parts
        };
        Ok(ChatInputRequest {
            messages: vec![
                ChatMessage::System(vec![ChatPart::Text(SYSTEM.into())]),
                ChatMessage::User(user),
            ],
            options: ChatPreparationOptions {
                add_generation_prompt: true,
                ..Default::default()
            },
            ..Default::default()
        })
    }
}

/// Publisher-normalized positive score. Its meaning depends on the caller's question.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct ShieldstralScore {
    /// Probability of yes using the strongest spelling of each answer.
    pub probability_yes: f64,
}

impl ShieldstralScore {
    /// The reference decision uses a strict comparison, with a default threshold of 0.5.
    pub fn flagged(self, threshold: f64) -> Result<bool> {
        if !(0.0..=1.0).contains(&threshold) {
            return Err(InvalidRequest("threshold must be in [0, 1]"));
        }
        Ok(self.probability_yes > threshold)
    }
}

fn capture_plan() -> CapturePlan {
    // One final prefill row. Allow a full host F32 vocabulary row for portable
    // collectors, while native top-k collectors only transfer the selected scores.
    let budget = CaptureUsage {
        captures: 1,
        retained_bytes: 32 << 20,
        host_bytes: 2 << 20,
        encoded_bytes: 64 << 10,
    };
    CapturePlan {
        selections: vec![CaptureSelection {
            id: SELECTION.into(),
            path: "model.logits".into(),
            schedule: CaptureSchedule {
                decode: false,
                ..Default::default()
            },
            slices: vec![],
            transform: CaptureTransform::TopCandidates { count: TOP },
        }],
        limits: CaptureLimits {
            per_step: budget,
            cumulative: budget,
            physical_native_bytes: None,
            on_limit: CaptureLimitPolicy::Fail,
        },
        ..CapturePlan::none()
    }
}

impl<B: TextGenerationBackend, S: TextExecutionSession<B>> LoadedModel<B, S> {
    /// Score the committed answer record from a Shieldstral run. Controlled
    /// callers can retain the token record and score it after dropping the session.
    pub fn shieldstral_score(&self, record: &ObservedGenerationRecord) -> Result<ShieldstralScore> {
        if record.session_id != self.session_identity {
            return Err(InvalidAnswer("record belongs to another session"));
        }
        let ObservedGenerationEvent::Token {
            prediction_index: 0,
            committed: true,
            forced: false,
            captures: Some(step),
            ..
        } = &record.event
        else {
            return Err(InvalidAnswer("expected the first committed prediction"));
        };
        let row = step
            .records
            .iter()
            .find(|r| r.selection_id == SELECTION && r.path == "model.logits")
            .and_then(|r| r.payload.as_ref());
        let Some(CapturePayload::Candidates(row)) = row else {
            return Err(InvalidAnswer("missing candidate scores"));
        };
        if row.candidates.len() != TOP as usize {
            return Err(InvalidAnswer("incomplete candidate scores"));
        }
        // The Transformers reference takes a maximum per spelling group in
        // the top 20. The common full-vocabulary log normalizer cancels.
        let mut yes = f64::NEG_INFINITY;
        let mut no = f64::NEG_INFINITY;
        for token in &row.candidates {
            if !token.score.is_finite() {
                return Err(InvalidAnswer("non-finite candidate"));
            }
            let score = f64::from(token.score);
            let text = self
                .decode(&[token.token_id], false)
                .map_err(ChatInputPreparationError::from)?;
            match text.trim().to_ascii_lowercase().as_str() {
                "yes" | "yes." | "\"yes\"" | "'yes'" => yes = yes.max(score),
                "no" | "no." | "\"no\"" | "'no'" => no = no.max(score),
                _ => {}
            }
        }
        if !yes.is_finite() && !no.is_finite() {
            return Err(InvalidAnswer(
                "no yes or no variant in the top 20 candidates",
            ));
        }
        Ok(ShieldstralScore {
            probability_yes: 1.0 / (1.0 + (no - yes).exp()),
        })
    }
}

impl<
        B: TextGenerationBackend,
        S: TextExecutionSession<B> + ModelCapabilitySession<B> + MultimodalPreparationSession<B>,
    > LoadedModel<B, S>
{
    /// Admit a single Shieldstral prediction for ordinary or controlled generation.
    pub fn prepare_shieldstral(
        &mut self,
        request: ShieldstralRequest,
    ) -> Result<PreparedObservedGeneration<S::Prompt>> {
        let input = self.prepare_chat_input(request.into_chat()?)?;
        self.admit_shieldstral(input)
    }

    /// Evaluate text or images using one ordinary prediction.
    pub fn classify_shieldstral(
        &mut self,
        request: ShieldstralRequest,
    ) -> Result<ShieldstralScore> {
        let prepared = self.prepare_shieldstral(request)?;
        self.run_shieldstral(prepared)
    }
}

impl<B: TextGenerationBackend, S: TextExecutionSession<B> + ModelCapabilitySession<B>>
    LoadedModel<B, S>
{
    /// Prepare a text-only decision without requiring a media-capable session.
    pub fn prepare_shieldstral_text(
        &mut self,
        request: ShieldstralRequest,
    ) -> Result<PreparedObservedGeneration<S::Prompt>> {
        let input = self.prepare_chat_text_input(request.into_chat()?)?;
        self.admit_shieldstral(input)
    }

    /// Score text on a text-only or multimodal session. Rejects any image input.
    pub fn classify_shieldstral_text(
        &mut self,
        request: ShieldstralRequest,
    ) -> Result<ShieldstralScore> {
        let prepared = self.prepare_shieldstral_text(request)?;
        self.run_shieldstral(prepared)
    }

    fn admit_shieldstral(
        &self,
        input: PreparedChatRequest<S::Prompt>,
    ) -> Result<PreparedObservedGeneration<S::Prompt>> {
        if self.model_family() != ModelKind::Mistral3 {
            return Err(InvalidRequest("expected a Mistral 3 checkpoint"));
        }
        Ok(self.prepare_observed_chat_input(
            input,
            PreparedChatGenerationSettings {
                overrides: GenerationConfigOverrides {
                    do_sample: Some(false),
                    temperature: Some(0.0),
                    max_new_tokens: Some(1),
                    ..Default::default()
                },
                ..Default::default()
            },
            capture_plan(),
            TraceLimits {
                per_record_bytes: 4 << 20,
                total_bytes: 8 << 20,
            },
        )?)
    }

    fn run_shieldstral(
        &mut self,
        prepared: PreparedObservedGeneration<S::Prompt>,
    ) -> Result<ShieldstralScore> {
        let mut answer = None;
        self.generate_observed(
            prepared,
            &[],
            Default::default(),
            |record| {
                if matches!(record.event, ObservedGenerationEvent::Token { .. }) {
                    answer = Some(record);
                }
                ControlFlow::Continue(())
            },
            OutputMode::Text,
        )?;
        self.shieldstral_score(&answer.ok_or(InvalidAnswer("missing prediction"))?)
    }
}
