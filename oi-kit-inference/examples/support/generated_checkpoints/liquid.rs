//! LFM3 Audio and Omni component probes. Only the inputs and artifact location
//! are shared with the publisher. Decoder chunks retain the native stream state.

use super::super::{
    backend::{self, Cache, Context, NativeTensor, Neural},
    reference::{bind_parameters, check, component_parameter, publisher_media, publisher_request},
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
        publisher_media(
            path,
            "lfm3_audio",
            "speech",
            &[hidden.to_f32_vec(ctx)?, projected.to_f32_vec(ctx)?],
            json!({"measurement":"tensor", "raw_media":{"samples":pcm,"sampling_rate":16000}}),
            json!({"features":{"shape":[1,features.frames,features.mel_bins],"values":features.values}}),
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
            let ids = codec.encode(&input, &mut fresh()?, ctx)?.to_i32_vec(ctx)?;
            let codes = ids.into_iter().map(|i| i as f32).collect();
            publisher_request(
                path,
                "lfm3_audio",
                "codec-encode",
                &[latents, codes],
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
pub(super) fn vision(path: &Path, artifact: &oi_kit_inference::api::audio::PreparedOmni) {
    use oi_kit_inference_architectures::lfm3::vision::{
        VisionBlock, VisionInput, VisionPatchifier, VisionProjector,
    };
    let (declaration, weights) = artifact.vision_components();
    for (name, time) in [("vision-image", 1), ("vision-video", 2)] {
        check("publisher_fp32", name, || {
            let ctx = &backend::open_context()?;
            let grid = [(time, 4, 4)];
            let count = time * 16;
            let pixels = (0..count * 1536)
                .map(|i| ((i * 31 + i / 67) % 257 - 128) as f32 / 128.0)
                .collect::<Vec<_>>();
            let input = NativeTensor::from_f32_slice(&pixels, &[count, 1536], ctx)?;
            let mut patchifier = VisionPatchifier::<Neural>::new(declaration, ctx)?;
            bind(&mut patchifier, weights, ctx)?;
            let (mut h, state) = patchifier.forward(
                VisionInput {
                    pixels: &input,
                    grid: &grid,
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
            publisher_request(
                path,
                "lfm3_audio",
                name,
                &[h.to_f32_vec(ctx)?, projected.to_f32_vec(ctx)?],
                json!({"measurement":"tensor","pixels":pixels,"grid":grid}),
            )
        });
    }
}
