//! Run the ordinary streaming perception and RNNT driver with a forced transcript.

use super::{check, values, Context, NativeTensor, Neural, VoiceProbe};
use anyhow::{ensure, Context as _, Result};
use oi_kit_inference_architectures::voicechat::{
    artifact::RetainedVoiceChatArtifacts,
    frontend::{FrontendOptions, PcmPrecision, VoiceChatFrontend},
    perception::Perception,
    perception_rnnt::{PerceptionRnnt, PerceptionRnntLimits},
    rnnt::{Rnnt, RnntDimensions, RnntError, RnntExecution, RnntLimits, RnntPredictionState},
};
use oi_kit_inference_nn::Tensor;
use serde_json::{json, Value};

const LABELS: [usize; 4] = [1, 3, 2, 4];

/// Keep the joint's vocabulary rows before selection. The first four frames
/// each receive one forced label followed by blank. The fifth is blank only.
/// Both sides still compare their unconstrained greedy IDs at every decision.
struct ForcedJoint {
    inner: Rnnt<Neural>,
    rows: Vec<NativeTensor>,
}

impl RnntExecution<Neural> for ForcedJoint {
    fn dimensions(&self) -> RnntDimensions {
        self.inner.dimensions()
    }

    fn embed_token(&mut self, token: usize, ctx: &Context) -> Result<NativeTensor, RnntError> {
        self.inner.embed_token(token, ctx)
    }

    fn predictor_step(
        &mut self,
        input: &NativeTensor,
        previous: Option<&RnntPredictionState<NativeTensor>>,
        ctx: &Context,
    ) -> Result<RnntPredictionState<NativeTensor>, RnntError> {
        self.inner.predictor_step(input, previous, ctx)
    }

    fn encode_frame(
        &mut self,
        input: &NativeTensor,
        ctx: &Context,
    ) -> Result<NativeTensor, RnntError> {
        self.inner.encode_frame(input, ctx)
    }

    fn project_prediction(
        &mut self,
        input: &NativeTensor,
        ctx: &Context,
    ) -> Result<NativeTensor, RnntError> {
        self.inner.project_prediction(input, ctx)
    }

    fn project_output(
        &mut self,
        input: &NativeTensor,
        ctx: &Context,
    ) -> Result<NativeTensor, RnntError> {
        self.inner.project_output(input, ctx)
    }

    fn select_symbol(&mut self, logits: &NativeTensor, _: &Context) -> Result<usize, RnntError> {
        let index = self.rows.len();
        self.rows.push(logits.clone());
        if index < 2 * LABELS.len() && index.is_multiple_of(2) {
            Ok(LABELS[index / 2])
        } else {
            Ok(self.dimensions().vocab_size as usize)
        }
    }
}

impl VoiceProbe<'_> {
    pub(in super::super) fn recognition(
        &self,
        encoder: Perception<Neural>,
        joint: Rnnt<Neural>,
        retained: Option<&RetainedVoiceChatArtifacts>,
    ) -> Result<PerceptionRnnt<Neural>> {
        let forced = ForcedJoint {
            inner: joint,
            rows: Vec::new(),
        };
        let mut model = PerceptionRnnt::from_parts(encoder, forced)?;
        let name = if retained.is_some() {
            "frontend-rnnt"
        } else {
            "speech-rnnt"
        };
        let request = self.recognize(&mut model, retained);
        let (encoder, joint) = model.into_parts();
        check("publisher_fp32", name, || {
            let request = request?;
            let rows = joint
                .rows
                .iter()
                .map(|t| t.to_f32_vec(self.ctx))
                .collect::<Result<Vec<_>, _>>()?;
            ensure!(rows.len() == 2 * LABELS.len() + 1);
            self.compare(name, &rows, request)
        });
        Ok(PerceptionRnnt::from_parts(encoder, joint.inner)?)
    }

    fn recognize(
        &self,
        model: &mut PerceptionRnnt<Neural, Perception<Neural>, ForcedJoint>,
        retained: Option<&RetainedVoiceChatArtifacts>,
    ) -> Result<Value> {
        let mut state = Default::default();
        let frames = LABELS.len() + 1;
        let limits = PerceptionRnntLimits {
            frame_capacity: frames as u64,
            rnnt: RnntLimits {
                max_symbols_per_frame: 1,
                hypothesis_capacity: LABELS.len(),
            },
        };
        let mut advance = |mel: &[f32], drop| -> Result<()> {
            let input =
                NativeTensor::from_f32_slice(mel, &[1, (mel.len() / 128) as i32, 128], self.ctx)?;
            let frame = model.advance(&input, drop, &state, limits, self.ctx)?;
            ensure!(frame.ended_blank);
            state = frame.state;
            Ok(())
        };
        let request = if let Some(retained) = retained {
            let mut frontend = VoiceChatFrontend::from_retained(
                retained,
                FrontendOptions {
                    pcm_precision: PcmPrecision::F32,
                    ..Default::default()
                },
            )?;
            let pcm = super::wave((frames * 1280) as i32);
            frontend.submit(&pcm, 16000)?;
            for _ in 0..frames {
                let step = frontend
                    .advance()?
                    .context("missing VoiceChat audio frame")?;
                advance(&step.mel.values, step.drop_preencoded)?;
                frontend = step.state;
            }
            json!({"pcm":pcm,"labels":LABELS})
        } else {
            // Compact artifacts start at mel features. The initial window
            // has one row, followed by eight new rows with nine rows of context.
            let features = values(33 * 128);
            let mut padded = vec![0.0; 8 * 128];
            padded.extend_from_slice(&features);
            advance(&features[..128], 0)?;
            for start in [0, 8, 16, 24] {
                advance(&padded[start * 128..(start + 17) * 128], 2)?;
            }
            json!({"features":features,"labels":LABELS})
        };
        ensure!(state.rnnt().hypothesis() == LABELS && state.frames() == frames as u64);
        Ok(request)
    }
}
