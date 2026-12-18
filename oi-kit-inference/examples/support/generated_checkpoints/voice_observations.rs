//! Identical inputs to the VoiceChat neural components and pinned NeMo modules.

use super::super::{
    backend::{Cache, Context, NativeTensor, Neural},
    reference::{check, publisher_request},
};
use anyhow::Result;
use oi_kit_inference_architectures::voicechat::{
    channels::FunctionHead,
    perception::Perception,
    rnnt::{Rnnt, RnntExecution},
    tts_conditioning::CharacterMapping,
    tts_generator::TtsGenerator,
    tts_ingress::{PromptLayout, SpeakerPrompt},
    tts_mog::TtsError,
};
use oi_kit_inference_codec::ear::AudioDecoder;
use oi_kit_inference_nn::Tensor;
use oi_kit_inference_runtime::{state::KeyValueState, StateLayout};
use serde_json::{json, Value};
use std::path::Path;

#[path = "voice_recognition.rs"]
mod recognition;

pub(super) const BACKBONE_CONTINUATION: [i32; 6] = [21, 12, 31, 4, 32, 31];

fn wave(n: i32) -> Vec<f32> {
    (0..n)
        .map(|i| libm::sinf(i as f32 * 0.11) * 0.1 + libm::cosf(i as f32 * 0.021) * 0.03)
        .collect()
}

pub(super) struct VoiceProbe<'a> {
    root: &'a Path,
    ctx: &'a Context,
    compact: bool,
}

fn values(n: i32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 197 + i / 43) % 251 - 125) as f32 / 128.)
        .collect()
}

impl<'a> VoiceProbe<'a> {
    pub(super) fn new(root: &'a Path, ctx: &'a Context, compact: bool) -> Self {
        Self { root, ctx, compact }
    }

    fn compare(&self, name: &str, observed: &[Vec<f32>], mut request: Value) -> Result<()> {
        request["compact"] = json!(self.compact);
        publisher_request(self.root, "nemotron_voicechat", name, observed, request)
    }

    pub(super) fn perception(&self, encoder: &mut Perception<Neural>) {
        check("publisher_fp32", "speech", || {
            let features = values(33 * 128);
            let input = NativeTensor::from_f32_slice(&features, &[1, 33, 128], self.ctx)?;
            let output = encoder.forward(&input, 0, &Default::default(), self.ctx)?;
            self.compare(
                "speech",
                &[
                    output.encoder.to_f32_vec(self.ctx)?,
                    output.projected.to_f32_vec(self.ctx)?,
                ],
                json!({"measurement":"tensor", "features":features}),
            )
        });
    }

    pub(super) fn rnnt(&self, joint: &mut Rnnt<Neural>) {
        check("publisher_fp32", "rnnt", || {
            let labels = [1, 3, 2];
            let width = joint.dimensions().encoder_width;
            let frames = values(4 * width);
            let mut state = joint.prime(&Default::default(), self.ctx)?;
            let mut rows = Vec::new();
            for (i, row) in frames.chunks_exact(width as usize).enumerate() {
                let frame = NativeTensor::from_f32_slice(row, &[1, width], self.ctx)?;
                rows.push(
                    joint
                        .joint_logits(&frame, &state, self.ctx)?
                        .to_f32_vec(self.ctx)?,
                );
                if let Some(&label) = labels.get(i) {
                    state = joint.predict_token(label, &state, labels.len(), self.ctx)?;
                }
            }
            self.compare("rnnt", &rows, json!({"frames":frames,"labels":labels}))
        });
    }

    pub(super) fn function(&self, head: &mut FunctionHead<Neural>, width: i32) {
        check("publisher_fp32", "function", || {
            let hidden = values(2 * width);
            let input = NativeTensor::from_f32_slice(&hidden, &[1, 2, width], self.ctx)?;
            let output = head.project(&input, self.ctx)?;
            let scores = output.to_f32_vec(self.ctx)?;
            let rows = scores
                .chunks_exact(output.dim(2) as usize)
                .map(<[f32]>::to_vec)
                .collect::<Vec<_>>();
            self.compare("function", &rows, json!({"hidden":hidden}))
        });
    }

    pub(super) fn tts(
        &self,
        generator: &mut TtsGenerator<Neural>,
        decoder: &mut AudioDecoder<Neural>,
        characters: &CharacterMapping,
        frames: i32,
        state: &StateLayout,
    ) {
        check("publisher_fp32", "tts", || {
            let count = frames * 31;
            let codes = (0..count + 93)
                .map(|i| (i * 37 + i / 31) % 1024)
                .collect::<Vec<_>>();
            let prompt =
                NativeTensor::from_i32_slice(&codes[..count as usize], &[1, frames, 31], self.ctx)?;
            let mut mask = vec![false; frames as usize];
            mask[frames as usize - 1] = true;
            let layout = PromptLayout::new(1, frames, &mask)?;
            let mut rows = Vec::new();
            // Exercise the frozen code projection and the precomputed Aria latent.
            let mut caches = KeyValueState::<Cache>::device(state.clone())?;
            let projected = generator.prefill(
                &prompt,
                &layout,
                SpeakerPrompt::ProjectedCodes,
                None,
                caches.as_mut(),
                self.ctx,
            )?;
            rows.push(projected.to_f32_vec(self.ctx)?);
            let mut caches = KeyValueState::<Cache>::device(state.clone())?;
            let aria = generator.prefill(
                &prompt,
                &layout,
                SpeakerPrompt::Aria,
                None,
                caches.as_mut(),
                self.ctx,
            )?;
            rows.push(aria.to_f32_vec(self.ctx)?);
            let text = if self.compact {
                [4, 17, 42]
            } else {
                [36, 41, 300]
            };
            let latent = generator.config().latent_size as i32;
            let mut mixtures = Vec::new();
            let mut noises = Vec::new();
            for (index, (&id, frame_codes)) in text
                .iter()
                .zip(codes[count as usize..].chunks_exact(31))
                .enumerate()
            {
                let batch = characters.prepare(&[id], None, 1, 1, 128)?;
                let cond = generator
                    .condition_text(&batch, self.ctx)?
                    .ok_or_else(|| anyhow::anyhow!("empty VoiceChat character input"))?;
                rows.push(cond.to_f32_vec(self.ctx)?);
                let input = NativeTensor::from_i32_slice(frame_codes, &[1, 1, 31], self.ctx)?;
                let frame =
                    generator.begin_frame(&input, Some(&cond), caches.as_mut(), self.ctx)?;
                rows.push(frame.conditional().to_f32_vec(self.ctx)?);
                rows.push(
                    frame
                        .unconditional()
                        .ok_or_else(|| anyhow::anyhow!("missing guidance lane"))?
                        .to_f32_vec(self.ctx)?,
                );
                if index + 1 == text.len() {
                    let draw =
                        |slot: usize, logits: &NativeTensor, _: f64| -> Result<_, TtsError> {
                            let scores = logits.to_f32_vec(self.ctx)?;
                            let mixture = (slot * 3 % scores.len()) as i32;
                            let noise = vec![0.1 * (slot + 1) as f32; latent as usize];
                            rows.push(scores);
                            mixtures.push(mixture);
                            noises.push(noise.clone());
                            Ok((
                                NativeTensor::from_i32_slice(&[mixture], &[1, 1], self.ctx)?,
                                NativeTensor::from_f32_slice(&noise, &[1, 1, latent], self.ctx)?,
                            ))
                        };
                    let output = generator.generate_frame(&frame, draw, self.ctx)?;
                    let chosen = output
                        .codes()
                        .ok_or_else(|| anyhow::anyhow!("missing RVQ frame"))?;
                    rows.push(
                        chosen
                            .to_i32_vec(self.ctx)?
                            .into_iter()
                            .map(|x| x as f32)
                            .collect(),
                    );
                    rows.push(
                        decoder
                            .forward(chosen, true, self.ctx)?
                            .to_f32_vec(self.ctx)?,
                    );
                }
            }
            self.compare(
                "tts",
                &rows,
                json!({"measurement":"tensor","exact_row":rows.len()-2, "mask":mask,
                "codes":codes,"text":text,"mixtures":mixtures,"noise":noises}),
            )
        });
    }

    pub(super) fn codec(&self, decoder: &mut AudioDecoder<Neural>) {
        check("publisher_fp32", "codec", || {
            let codes = (0..3 * 31)
                .map(|i| (i * 11 + i / 31) % 32)
                .collect::<Vec<i32>>();
            let input = NativeTensor::from_i32_slice(&codes, &[1, 3, 31], self.ctx)?;
            let pcm = decoder
                .forward(&input, true, self.ctx)?
                .to_f32_vec(self.ctx)?;
            self.compare(
                "codec",
                &[pcm],
                json!({"measurement":"tensor","codes":codes}),
            )
        });
    }
}

use super::super::{
    backend,
    reference::{bind_parameters, component_parameter},
};
use oi_kit_inference_architectures::voicechat::{
    artifact::RetainedVoiceChatArtifacts, components::PreparedVoiceChatConstruction,
};
use oi_kit_inference_nn::Parameterized;

fn bind(
    retained: &RetainedVoiceChatArtifacts,
    module: &mut impl Parameterized<NativeTensor>,
    ctx: &Context,
) -> Result<()> {
    bind_parameters(module, ctx, |name, _| {
        let p = retained
            .plan()
            .parameters()
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("unknown VoiceChat parameter {name}"))?;
        let source = retained
            .component_source(p.component)
            .ok_or_else(|| anyhow::anyhow!("missing VoiceChat source {name}"))?
            .as_ref();
        component_parameter(p.recipe.clone(), source, ctx)
    })
}

pub(super) fn full(
    root: &Path,
    retained: &RetainedVoiceChatArtifacts,
    construction: &PreparedVoiceChatConstruction<'_>,
) -> Result<()> {
    use oi_kit_inference_architectures::voicechat::{
        codec::{waveform_decoder_config, waveform_encoder_config},
        component_residency::BackboneResources,
        frontend::{FrontendOptions, PcmPrecision, VoiceChatFrontend},
        function_head_layered::{FunctionHeadDimensions, FunctionHeadSpec},
        perception::PerceptionDimensions,
        perception_rnnt::PerceptionRnnt,
        rnnt::RnntDimensions,
        tts_transformer::TransformerConfig,
        tts_transformer_specs::TransformerDeclaration,
    };
    use oi_kit_inference_checkpoint::LinearFormat;
    use oi_kit_inference_codec::{ear::AudioEncoder, prvq::ResidualQuantizer};
    use oi_kit_inference_nn::{LinearFormatSpec, ParameterSpec};

    let config = retained.plan().config();
    let ctx = &backend::open_context()?;
    let probe = VoiceProbe::new(root, ctx, false);
    check("publisher_fp32", "frontend", || {
        let mut frontend = VoiceChatFrontend::from_retained(
            retained,
            FrontendOptions {
                pcm_precision: PcmPrecision::F32,
                pad_and_drop_preencoded: true,
                ..Default::default()
            },
        )?;
        let pcm = wave(1280);
        frontend.submit(&pcm, 16000)?;
        let frame = frontend
            .advance()?
            .ok_or_else(|| anyhow::anyhow!("missing VoiceChat frontend output"))?;
        anyhow::ensure!(frame.mel.frames == 17 && frame.mel.mel_bins == 128);
        probe.compare(
            "frontend",
            &[frame.mel.values[9 * 128..].to_vec()],
            json!({"measurement":"tensor","pcm":pcm}),
        )
    });
    {
        let (mut encoder, mut rnnt) = PerceptionRnnt::<Neural>::new(
            PerceptionDimensions::from_config(&config.perception)?,
            RnntDimensions::from_config(&config.rnnt)?,
            ctx,
        )?
        .into_parts();
        bind(retained, &mut encoder, ctx)?;
        bind(retained, &mut rnnt, ctx)?;
        probe.perception(&mut encoder);
        probe.rnnt(&mut rnnt);
        probe.recognition(encoder, rnnt, Some(retained))?;
    }
    {
        let fmt = retained.plan().parameters()["stt_model.function_head.weight"].linear_format;
        let spec = if matches!(fmt, LinearFormat::Affine(_)) {
            LinearFormatSpec::affine(
                fmt,
                ParameterSpec::trainable("stt_model.function_head.scales")?,
                ParameterSpec::trainable("stt_model.function_head.biases")?,
            )?
        } else {
            LinearFormatSpec::unscaled(fmt)?
        };
        let dimensions = FunctionHeadDimensions::from_config(config)?;
        let mut head = FunctionHead::<Neural>::new(FunctionHeadSpec::new(dimensions, spec)?, ctx)?;
        bind(retained, &mut head, ctx)?;
        probe.function(&mut head, dimensions.width);
    }
    {
        let mut decoder = AudioDecoder::<Neural>::new(
            waveform_decoder_config(&config.codec)?,
            "tts_model.audio_codec",
            ctx,
        )?;
        bind(retained, &mut decoder, ctx)?;
        probe.codec(&mut decoder);
        check("publisher_fp32", "codec-control", || {
            // Exercise every residual codebook with a speech control alongside
            // ordinary codes. Both models derive their own codec-safe frames.
            let feedback = &construction.host_conditioning().feedback;
            let codes: Vec<i32> = (0..3 * 31)
                .map(|i| {
                    if i % 3 == 0 {
                        feedback.cardinality() + (i / 3) % 3
                    } else {
                        (i * 11 + i / 31) % 32
                    }
                })
                .collect();
            let input = NativeTensor::from_i32_slice(&codes, &[1, 3, 31], ctx)?;
            let safe = feedback.replace_controls(&input, ctx)?;
            let pcm = decoder.forward(&safe, true, ctx)?.to_f32_vec(ctx)?;
            probe.compare(
                "codec-control",
                &[
                    safe.to_i32_vec(ctx)?
                        .into_iter()
                        .map(|id| id as f32)
                        .collect(),
                    pcm,
                ],
                json!({"measurement":"tensor","exact_row":0,"codes":codes}),
            )
        });
        check("publisher_fp32", "codec-encode", || {
            let settings = waveform_encoder_config(&config.codec)?;
            let mut quantizer = ResidualQuantizer::<Neural>::new(
                settings.quantizer,
                "tts_model.audio_codec.prvq",
                ctx,
            )?;
            let mut encoder = AudioEncoder::<Neural>::new(settings, "tts_model.audio_codec", ctx)?;
            bind(retained, &mut quantizer, ctx)?;
            bind(retained, &mut encoder, ctx)?;
            let pcm = wave(3 * 1764);
            let x = NativeTensor::from_f32_slice(&pcm, &[1, 1, pcm.len() as i32], ctx)?;
            let latent = encoder.latent(&x, ctx)?;
            let ids = encoder.encode(&x, &mut quantizer, ctx)?;
            let decoded = decoder.forward(&ids, true, ctx)?.to_f32_vec(ctx)?;
            probe.compare(
                "codec-encode",
                &[
                    latent.to_f32_vec(ctx)?,
                    ids.to_i32_vec(ctx)?
                        .into_iter()
                        .map(|id| id as f32)
                        .collect(),
                    decoded,
                ],
                json!({"measurement":"tensor","exact_row":1,"pcm":pcm}),
            )
        });
        let mut generator = TtsGenerator::<Neural>::new(&config.tts, 256, 37, ctx)?;
        bind(retained, &mut generator, ctx)?;
        let declaration =
            TransformerDeclaration::new(TransformerConfig::new(&config.tts.backbone)?)?;
        probe.tts(
            &mut generator,
            &mut decoder,
            &construction.host_conditioning().characters,
            37,
            declaration.definition().state_layout(),
        );
    }
    check("publisher_fp32", "voicechat", || {
        use oi_kit_inference_architectures::nemotron_h;
        use oi_kit_inference_core::ResidencyPlan;
        use oi_kit_inference_runtime::{
            execution_plan_layer_residency, state::HybridState, BoundLocalComponent,
        };
        let parameters = construction.backbone_parameters();
        let resources = BackboneResources::from_prepared(parameters)?;
        let policy = execution_plan_layer_residency(
            &ResidencyPlan::DenseDiskStream {
                device_budget_bytes: resources.static_parameter_bytes
                    + 2 * resources.largest_layer_bytes,
                host_budget_bytes: 0,
                host_lookahead: 0,
                background_queue: 0,
            },
            2,
            Default::default(),
        )?
        .layers();
        let prepared = parameters.prepare_local::<Neural, HybridState<Cache>>(policy, ctx)?;
        let binder = backend::component_binder(ctx)?;
        let mut model = prepared.bind::<Neural, HybridState<Cache>, _>(&binder, ctx)?;
        let mut state = HybridState::device(model.state_layout().clone(), &[])?;
        let prompt = [1, 17, 7, 4, 17];
        // Row 32 is the first unpopulated large embedding row. Return
        // immediately to the last populated row on the retained cache.
        let continuation = BACKBONE_CONTINUATION;
        let vocab = parameters.args().vocab_size as usize;
        // The ordinary layerwise path projects only the final position.
        // Capture the earlier rows with fresh state on the same weights.
        let mut rows = {
            let tokens = NativeTensor::from_i32_slice(&prompt, &[1, prompt.len() as i32], ctx)?;
            let mut observed = HybridState::device(model.state_layout().clone(), &[])?;
            let scores = model
                .execute(
                    nemotron_h::EmbeddedInput::target(&tokens, None),
                    &mut observed,
                    &mut oi_kit_inference_runtime::NoopObserver,
                )?
                .to_f32_vec(ctx)?;
            anyhow::ensure!(scores.len() == prompt.len() * vocab);
            scores
                .chunks_exact(vocab)
                .take(prompt.len() - 1)
                .map(<[f32]>::to_vec)
                .collect::<Vec<_>>()
        };
        for ids in
            std::iter::once(prompt.as_slice()).chain(continuation.iter().map(std::slice::from_ref))
        {
            let tokens = NativeTensor::from_i32_slice(ids, &[1, ids.len() as i32], ctx)?;
            let scores = model
                .execute_final_text(nemotron_h::EmbeddedInput::target(&tokens, None), &mut state)?;
            let row = scores.to_f32_vec(ctx)?;
            anyhow::ensure!(row.len() == vocab || row.len() == ids.len() * vocab);
            rows.push(row[row.len() - vocab..].to_vec());
        }
        // The native embedding, output projection and last layer window can
        // occupy several GiB. Keep only the host rows for the comparison.
        drop(state);
        drop(model);
        probe.compare(
            "voicechat",
            &rows,
            json!({
                "prompt": prompt,
                "prefill_positions": (0..prompt.len()).collect::<Vec<_>>(),
                "continuation": continuation,
            }),
        )
    });
    Ok(())
}
