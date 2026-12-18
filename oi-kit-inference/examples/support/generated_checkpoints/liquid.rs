//! LFM3 Audio and Omni component probes. Only the inputs and artifact location
//! are shared with the publisher. Decoder chunks retain the native stream state.

use super::super::{
    backend::{self, Cache, Context, NativeTensor, Neural},
    reference::{
        bind_parameters, check, component_parameter, publisher_media, publisher_request,
        MediaObservation,
    },
};
use anyhow::{ensure, Result};
use oi_kit_inference_architectures::lfm3::audio::{
    BindingSource, DepthDecoder, Encoder, Feedback, PreparedAudio, Projector,
};
use oi_kit_inference_checkpoint::{recipe::DerivedWeightRecipe, store::TensorSelection};
use oi_kit_inference_codec::liquid::{NeuralCodec, NeuralDecoder};
use oi_kit_inference_media::audio::AudioWaveform;
use oi_kit_inference_nn::{Parameterized, Tensor};
use oi_kit_inference_runtime::state::HybridState;
use serde_json::json;
use std::path::Path;

fn bind(
    component: &mut impl Parameterized<NativeTensor>,
    weights: &BindingSource,
    ctx: &Context,
) -> Result<()> {
    bind_parameters(component, ctx, |name, _| {
        let recipe = weights
            .recipes()
            .get(name)
            .cloned()
            .unwrap_or_else(|| DerivedWeightRecipe::source(name, TensorSelection::Full));
        component_parameter(recipe, weights.source().as_ref(), ctx)
    })
}

fn signal(samples: usize) -> Vec<f32> {
    (0..samples)
        .map(|i| super::super::audio_sample(i) + libm::cosf(i as f32 * 0.037) * 0.05)
        .collect()
}

pub(super) fn speech(path: &Path, model: &PreparedAudio) {
    check("publisher_fp32", "speech", || {
        let ctx = &backend::open_context()?;
        let mut encoder = Encoder::<Neural>::new(&model.encoder, ctx)?;
        let mut projector = Projector::<Neural>::new(&model.encoder, ctx)?;
        bind(&mut encoder, &model.encoder_weights, ctx)?;
        bind(&mut projector, &model.encoder_weights, ctx)?;
        let pcm = signal(8400);
        let features = model
            .processor
            .transform()?
            .extract(AudioWaveform::new(&pcm, 16000)?)?;
        let input =
            NativeTensor::from_f32_slice(&features.values, &[1, features.frames as i32, 128], ctx)?
                .transpose_axes(&[0, 2, 1], ctx)?;
        let mut state = HybridState::<Cache>::device(model.encoder.state_layout().clone(), &[])?;
        let hidden = encoder.forward(&input, &mut state, ctx)?;
        let projected = projector.forward(&hidden, ctx)?;
        let mut observation = MediaObservation::new(json!({"samples":pcm,"sampling_rate":16000}));
        observation.append(
            "features",
            vec![1, features.frames, features.mel_bins],
            features.values,
        )?;
        publisher_media(
            path,
            "lfm3_audio",
            "speech",
            &[hidden.to_f32_vec(ctx)?, projected.to_f32_vec(ctx)?],
            json!({"measurement":"tensor"}),
            observation,
        )
    });
    let codes = (0..12).map(|i| (i * 13 + 5) % 31).collect::<Vec<i32>>();
    check("publisher_fp32", "depth", || {
        let ctx = &backend::open_context()?;
        let mut depth = DepthDecoder::<Neural>::new(&model.depth, ctx)?;
        bind(&mut depth, &model.depth_weights, ctx)?;
        let order = [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11];
        let width = model.language.args().hidden_size;
        let values = (0..width)
            .map(|i| (i % 67 - 33) as f32 / 32.0)
            .collect::<Vec<_>>();
        let hidden = NativeTensor::from_f32_slice(&values, &[1, width], ctx)?;
        let mut frame = model.depth.begin_frame(&order)?;
        let mut rows = Vec::new();
        while let Some((pass, slots)) = frame.next_pass() {
            let scores = depth.score_frame(&hidden, &frame, ctx)?.to_f32_vec(ctx)?;
            rows.extend(
                scores
                    .chunks_exact(model.depth.vocabulary() as usize)
                    .map(<[f32]>::to_vec),
            );
            let forced = slots.iter().map(|&slot| codes[slot]).collect::<Vec<_>>();
            frame.reveal(pass, &forced)?;
        }
        ensure!(rows.len() == 36, "expected three full depth passes");
        publisher_request(
            path,
            "lfm3_audio",
            "depth",
            &rows,
            json!({"hidden":values,"codes":codes,"order":order}),
        )
    });
    check("publisher_fp32", "feedback", || {
        let ctx = &backend::open_context()?;
        let mut feedback = Feedback::<Neural>::new(&model.depth, ctx)?;
        bind(&mut feedback, &model.depth_weights, ctx)?;
        let frames = [codes.clone(), vec![model.depth.eos_code(); 12]];
        let input = NativeTensor::from_i32_slice(&frames.concat(), &[2, 12], ctx)?;
        let output = feedback.embed(&input, ctx)?.to_f32_vec(ctx)?;
        publisher_request(
            path,
            "lfm3_audio",
            "feedback",
            &[output],
            json!({"measurement":"tensor","codes":frames}),
        )
    });
    if path.is_dir() {
        check("publisher_fp32", "codec-encode", || {
            let ctx = &backend::open_context()?;
            let mut codec = NeuralCodec::<Neural>::new(&model.codec, ctx)?;
            bind(&mut codec, &model.codec_weights, ctx)?;
            let pcm = signal(7250);
            let input = NativeTensor::from_f32_slice(&pcm, &[1, 1, pcm.len() as i32], ctx)?;
            let fresh =
                || HybridState::<Cache>::device(model.codec.encoder_state_layout().clone(), &[]);
            let latents = codec
                .encode_latents(&input, &mut fresh()?, ctx)?
                .to_f32_vec(ctx)?;
            let ids = codec.encode(&input, &mut fresh()?, ctx)?;
            let mut state =
                HybridState::<Cache>::device(model.codec.decoder_state_layout().clone(), &[])?;
            let decoded = codec.decode(&ids, &mut state, ctx)?.to_f32_vec(ctx)?;
            let codes = ids.to_i32_vec(ctx)?.into_iter().map(|i| i as f32).collect();
            publisher_request(
                path,
                "lfm3_audio",
                "codec-encode",
                &[latents, codes, decoded],
                json!({"measurement":"tensor", "exact_row":1, "pcm":pcm}),
            )
        });
    }
    check("publisher_fp32", "codec", || {
        let ctx = &backend::open_context()?;
        let mut decoder = NeuralDecoder::<Neural>::new(&model.codec, ctx)?;
        bind(&mut decoder, &model.codec_weights, ctx)?;
        let neural = HybridState::<Cache>::device(model.codec.decoder_state_layout().clone(), &[])?;
        let mut state = decoder.decoder_state(neural, 1)?;
        let codes = (0..12)
            .map(|book| {
                (0..10)
                    .map(|frame| (73 * frame + 149 * book + 31 * frame * book) % 2016)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut actual = Vec::new();
        let mut start = 0;
        for count in [1, 3, 6] {
            let rows = codes
                .iter()
                .flat_map(|row| row[start..start + count].iter().copied())
                .collect::<Vec<_>>();
            let input = NativeTensor::from_i32_slice(&rows, &[1, 12, count as i32], ctx)?;
            actual.extend(
                decoder
                    .decode_chunk(Some(&input), &mut state, false, ctx)?
                    .to_f32_vec(ctx)?,
            );
            start += count;
        }
        actual.extend(
            decoder
                .decode_chunk(None, &mut state, true, ctx)?
                .to_f32_vec(ctx)?,
        );
        ensure!(actual.len() == 19200, "invalid streaming sample count");
        publisher_request(
            path,
            "lfm3_audio",
            "codec",
            &[actual],
            json!({"measurement":"tensor","codes":codes}),
        )
    });
}

#[cfg(feature = "image")]
pub(super) fn vision(
    path: &Path,
    artifact: &oi_kit_inference::api::audio::PreparedOmni,
    image: &oi_kit_inference_core::RgbImage,
    video: &oi_kit_inference_core::Video,
) {
    use super::super::multimodal::raw_vision;
    use oi_kit_inference::api::ChatPart;
    use oi_kit_inference_architectures::lfm3::vision::{
        VisionBlock, VisionInput, VisionPatchifier, VisionProjector,
    };
    use oi_kit_inference_core::{
        decision::{DecisionBinding, DecisionBindingFactory},
        InputMetadataKey, Media, PreparedInputPayload, TokenizedMultimodalRequest,
    };
    use oi_kit_inference_text::tokenizer::Tokenizer;
    let (declaration, weights) = artifact.vision_components();
    let forward =
        |input: &NativeTensor, grid: &[(i32, i32, i32)], ctx: &Context| -> Result<[Vec<f32>; 2]> {
            let mut patchifier = VisionPatchifier::<Neural>::new(declaration, ctx)?;
            bind(&mut patchifier, weights, ctx)?;
            let (mut h, state) = patchifier.forward(
                VisionInput {
                    pixels: input,
                    grid,
                },
                ctx,
            )?;
            for layer in 0..declaration.config().num_hidden_layers {
                let mut block = VisionBlock::<Neural>::new(declaration, layer, ctx)?;
                bind(&mut block, weights, ctx)?;
                h = block.forward(&h, &state, ctx)?;
            }
            let mut projector = VisionProjector::<Neural>::new(declaration, ctx)?;
            bind(&mut projector, weights, ctx)?;
            let projected = projector.forward(&h, &state, ctx)?;
            Ok([h.to_f32_vec(ctx)?, projected.to_f32_vec(ctx)?])
        };
    // Retain the larger, two-time-step synthetic probes independently.
    for (name, time) in [("vision-image", 1), ("vision-video", 2)] {
        check("publisher_fp32", name, || {
            let ctx = &backend::open_context()?;
            let grid = [(time, 4, 4)];
            let count = time * 16;
            let pixels = (0..count * 1536)
                .map(|i| ((i * 31 + i / 67) % 257 - 128) as f32 / 128.0)
                .collect::<Vec<_>>();
            let input = NativeTensor::from_f32_slice(&pixels, &[count, 1536], ctx)?;
            publisher_request(
                path,
                "lfm3_audio",
                name,
                &forward(&input, &grid, ctx)?,
                json!({"measurement":"tensor","pixels":pixels,"grid":grid}),
            )
        });
    }
    for (name, source, media) in [
        (
            "omni-image",
            ChatPart::Image(image.clone()),
            Media::Image(image.clone()),
        ),
        (
            "omni-video",
            ChatPart::Video(video.clone()),
            Media::Video(video.clone()),
        ),
    ] {
        check("publisher_fp32", name, || {
            let (device, factory) = backend::selection()?;
            let binding = factory.decision_binding(&device)?;
            let ctx = binding.context();
            let tokenizer = Tokenizer::from_bytes(&artifact.speech().text_assets.tokenizer)
                .map_err(|error| anyhow::anyhow!("{error}"))?;
            let (input, _) = oi_kit_inference_runtime::processor_binding::prepare_graph_input::<
                NativeTensor,
                _,
                _,
            >(
                &binding.input_lowering(),
                &artifact.vision_processor(),
                &TokenizedMultimodalRequest::from_media(media),
                &mut |text| {
                    tokenizer
                        .encode(text, false)
                        .map(|encoding| encoding.get_ids().to_vec())
                        .map_err(|error| std::io::Error::other(error.to_string()))
                },
            )?;
            let mut observations = MediaObservation::new(raw_vision(&source)?);
            let mut visuals = input
                .parts()
                .iter()
                .filter_map(|part| match part.payload() {
                    PreparedInputPayload::Tensor(t) => {
                        Some((t, part.metadata_value(InputMetadataKey::PatchGrid)))
                    }
                    _ => None,
                });
            let Some((pixels, Some(grid))) = visuals.next() else {
                anyhow::bail!("missing Omni visual input")
            };
            ensure!(
                visuals.next().is_none() && grid.shape() == [1, 3],
                "expected one Omni visual grid"
            );
            let dims = grid.to_i32_vec(ctx)?;
            let grid = [(dims[0], dims[1], dims[2])];
            observations.append(
                "pixels",
                pixels.shape().iter().map(|&v| v as usize).collect(),
                pixels.to_f32_vec(ctx)?,
            )?;
            observations.append("grid", vec![1, 3], dims.iter().map(|&v| v as f32).collect())?;
            publisher_media(
                path,
                "lfm3_audio",
                name,
                &forward(pixels, &grid, ctx)?,
                json!({"measurement":"tensor"}),
                observations,
            )
        });
    }
}
