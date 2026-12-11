//! Exact host publication identity for the shared distributed commit gate.

use std::convert::Infallible;

use oi_kit_inference_architectures::voicechat::schedule::{AudioSource, Progress, Step};
use oi_kit_inference_core::{
    scheduler::WorkDescriptor, BackendFailure, RealtimeDecisionDiagnostics,
};
use oi_kit_inference_media::audio::streaming::PcmFrameSource;
use sha2::{Digest, Sha256};

use super::super::{VoiceChatConversationOutput, VoiceChatToolTicket, VoiceChatTurnEvent};
use super::VoiceChatPublicationError;

pub struct PublicationFingerprint([u32; 8]);

impl WorkDescriptor for PublicationFingerprint {
    type Error = Infallible;

    fn encode_descriptor(&self, output: &mut Vec<u32>) -> Result<(), Infallible> {
        output.extend(self.0);
        Ok(())
    }
}

struct Fingerprint(Sha256);

impl Fingerprint {
    fn number(&mut self, value: u64) {
        self.0.update(value.to_le_bytes());
    }

    fn numbers(&mut self, values: impl IntoIterator<Item = u64>) {
        for value in values {
            self.number(value);
        }
    }

    fn bytes(&mut self, value: &[u8]) {
        self.number(value.len() as u64);
        self.0.update(value);
    }

    fn optional<T>(&mut self, value: Option<T>, encode: impl FnOnce(&mut Self, T)) {
        self.number(u64::from(value.is_some()));
        if let Some(value) = value {
            encode(self, value);
        }
    }

    fn progress(&mut self, progress: Progress) {
        self.numbers([
            progress.audio_frames,
            progress.perception_frames,
            progress.rnnt_frames,
            progress.backbone_positions,
            progress.tts_conditional_positions,
            progress.tts_unconditional_positions,
            progress.codec_frames,
            progress.output_samples,
            u64::from(progress.codec_finished),
        ]);
    }

    fn ticket(&mut self, ticket: VoiceChatToolTicket) {
        self.numbers([ticket.request().value(), ticket.turn(), ticket.batch()]);
    }
}

pub(super) fn fingerprint(
    publication: &VoiceChatConversationOutput<RealtimeDecisionDiagnostics>,
) -> Result<PublicationFingerprint, VoiceChatPublicationError> {
    let frame = &publication.frame;
    let mut hash = Fingerprint(Sha256::new());
    hash.bytes(b"oi-kit-inference/voicechat/publication/v1");
    hash.number(frame.invocation_index);
    match frame.step {
        Step::Prefill { backbone_tokens } => hash.numbers([0, backbone_tokens]),
        Step::LiveAudio => hash.number(1),
        Step::PerceptionOnly => hash.number(2),
        Step::ReplayAudio => hash.number(3),
        Step::Tool { audio } => hash.numbers([
            4,
            match audio {
                AudioSource::Fresh => 0,
                AudioSource::Silence => 1,
                AudioSource::Retained => 2,
            },
        ]),
        Step::Reminder => hash.number(5),
        Step::Drain => hash.number(6),
    }
    hash.optional(frame.reminder_token, |hash, token| {
        hash.number(token.into())
    });
    hash.progress(frame.before);
    hash.progress(frame.after);
    hash.optional(frame.decisions, |hash, value| {
        hash.numbers([
            value.raw_agent.into(),
            value.raw_function.into(),
            value.feedback.agent().into(),
            value.feedback.function().into(),
            value.spoken_text.into(),
        ]);
    });
    hash.optional(frame.generated_codes.as_ref(), |hash, codes| {
        hash.number(codes.len() as u64);
        hash.numbers(codes.iter().map(|&code| u64::from(code as u32)));
    });
    hash.optional(frame.speech.as_ref(), |hash, speech| {
        hash.numbers([
            speech.sample_rate,
            speech.start_sample,
            speech.delay_samples,
            u64::from(speech.is_tail),
            speech.samples.len() as u64,
        ]);
        hash.numbers(
            speech
                .samples
                .iter()
                .map(|value| u64::from(value.to_bits())),
        );
    });
    hash.optional(frame.transcription.as_ref(), |hash, transcription| {
        hash.numbers([
            transcription.frame_index,
            transcription.sample_rate,
            transcription.start_sample,
            transcription.valid_samples as u64,
            match transcription.source {
                PcmFrameSource::Input => 0,
                PcmFrameSource::Continuation => 1,
            },
            u64::from(transcription.first_blank),
            u64::from(transcription.ended_blank),
            u64::from(transcription.hit_symbol_limit),
            transcription.emitted.len() as u64,
        ]);
        hash.numbers(transcription.emitted.iter().map(|&token| token as u64));
    });
    hash.number(frame.diagnostics.len() as u64);
    for diagnostic in &frame.diagnostics {
        hash.numbers([
            diagnostic.prediction() as u64,
            diagnostic.shape().len() as u64,
        ]);
        hash.numbers(diagnostic.shape().iter().map(|&dimension| dimension as u64));
        hash.number(diagnostic.logits().len() as u64);
        hash.numbers(
            diagnostic
                .logits()
                .iter()
                .map(|value| u64::from(value.to_bits())),
        );
    }
    hash.optional(publication.turn, |hash, turn| {
        hash.number(match turn {
            VoiceChatTurnEvent::AgentStarted => 0,
            VoiceChatTurnEvent::UserEnded => 1,
            VoiceChatTurnEvent::FirstTurnFallback => 2,
            VoiceChatTurnEvent::AgentEnded => 3,
            VoiceChatTurnEvent::Interrupted => 4,
        });
    });
    let tools = publication
        .tools
        .as_ref()
        .map(|tools| serde_json::to_vec(&tools.events).map(|events| (tools.ticket, events)))
        .transpose()
        .map_err(|error| {
            VoiceChatPublicationError::Backend(
                BackendFailure::from_error(error)
                    .with_operation("VoiceChat tool publication encoding"),
            )
        })?;
    hash.optional(tools, |hash, (ticket, events)| {
        hash.ticket(ticket);
        hash.bytes(&events);
    });
    hash.optional(publication.playback, |hash, playback| {
        let (ticket, phrase) = playback.identity();
        hash.ticket(ticket);
        hash.number(phrase as u64);
    });
    hash.optional(publication.agent_text.as_ref(), |hash, text| {
        hash.bytes(text.text.as_bytes());
    });
    hash.optional(publication.transcription.as_ref(), |hash, text| {
        hash.bytes(text.text.as_bytes());
    });

    let digest = hash.0.finalize();
    Ok(PublicationFingerprint(std::array::from_fn(|index| {
        let start = index * 4;
        u32::from_le_bytes(digest[start..start + 4].try_into().expect("SHA-256 word"))
    })))
}
