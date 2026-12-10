use super::fixtures::{dense_values, write_safetensors, SafeTensor};
use anyhow::{ensure, Context, Result};
use half::bf16;
use oi_kit_inference::api::realtime::{
    bind_realtime, prepare_realtime, prepare_realtime_model, CategoricalRealtimeModel,
    RealtimeArtifactRequest, RealtimeInputFrame, RealtimeLoadOptions, RealtimeOutputFrame,
    RealtimeSampling, RealtimeSession, RequestId, SchedulerLimits,
};
use oi_kit_inference_architectures::moshi::{parameter_contract, safetensors_plan, MoshiConfig};
use super::backend;
use oi_kit_inference_checkpoint::StoredDtype;
use oi_kit_inference_evaluation::compare_checkpoint_logit_rows;
use oi_kit_inference_runtime::{NormalizedLoadRequest, WeightResidency};
use safetensors::Dtype;
use std::{
    path::Path,
    thread,
    time::{Duration, Instant},
};

#[path = "../../../tests/support/moshi_config.rs"]
mod moshi_config;

fn open(root: &Path, residency: WeightResidency) -> Result<Box<dyn CategoricalRealtimeModel>> {
    let source = prepare_realtime_model(&RealtimeArtifactRequest::safetensors(root))?;
    let (device, factory) = backend::selection()?;
    let selection = prepare_realtime(
        &factory,
        &source,
        &RealtimeLoadOptions::Categorical(
            NormalizedLoadRequest::default().with_weight_residency(residency),
        ),
    )?;
    let RealtimeSession::Categorical(model) = bind_realtime(selection, &device)? else {
        anyhow::bail!("Moshi did not select the categorical realtime protocol")
    };
    Ok(model)
}

fn frames(
    root: &Path,
    personaplex: bool,
    residency: WeightResidency,
) -> Result<Vec<RealtimeOutputFrame>> {
    let model = open(root, residency)?;
    let mut session = model.start(
        RequestId::new(1),
        RealtimeSampling::greedy(),
        SchedulerLimits::new(1, 2)?,
    )?;
    let (depth, inputs) = if personaplex {
        use oi_kit_inference_architectures::moshi::personaplex_prompt::{
            materialize_prompt_frames, released_conditioning_plan,
        };
        let prompt = released_conditioning_plan(Some(&[1, 8, 1]), &[1, 2])?;
        let mut inputs = vec![RealtimeInputFrame::new(1, vec![8; 8])];
        inputs.extend(materialize_prompt_frames(
            &prompt,
            &[31, 62, 93, 124, 155, 186, 217, 248],
            1,
            &[7, 11],
            2,
        )?);
        inputs.extend([
            RealtimeInputFrame::new(1, vec![8; 8]),
            RealtimeInputFrame::new(1, vec![9; 8]),
        ]);
        (16, inputs)
    } else {
        (
            1,
            [11, 7, 5, 13, 2, 4, 8, 3]
                .into_iter()
                .map(|token| {
                    RealtimeInputFrame::new(1, vec![token])
                        .with_forced_text(vec![token + 1])
                        .with_forced_generated_audio(vec![token + 2])
                })
                .collect(),
        )
    };
    let mut emitted = Vec::new();
    let mut previous_audio = None;
    for (index, input) in inputs.into_iter().enumerate() {
        let expected_text = input.forced_text_tokens().map(<[i32]>::to_vec);
        let expected_audio = input.forced_generated_audio_tokens().map(|values| {
            (
                values.to_vec(),
                input
                    .forced_generated_audio_codebooks()
                    .map(<[bool]>::to_vec),
            )
        });
        let input = input.with_diagnostics();
        let work = session.enqueue(input)?;
        let deadline = Instant::now() + Duration::from_secs(10);
        let frame = loop {
            let progress = session.advance(Instant::now())?;
            ensure!(
                progress.failed.is_empty(),
                "realtime frame failed: {:?}",
                progress.failed
            );
            if let Some((id, _, output)) = progress.committed.into_iter().next() {
                ensure!(id == work, "realtime work committed out of order");
                break output?;
            }
            ensure!(Instant::now() < deadline, "realtime frame {index} did not complete");
            thread::sleep(Duration::from_millis(1));
        };
        if personaplex && index == 0 {
            ensure!(
                frame.output_audio_tokens().is_none()
                    && frame.decision_audio_tokens().is_empty()
                    && frame.diagnostics().is_empty(),
                "PersonaPlex warmup performed a model decision"
            );
            continue;
        }
        if let Some(expected) = expected_text {
            ensure!(frame.text_tokens() == expected, "forced text token differs");
        }
        let (forced_audio, audio) = if personaplex {
            (
                std::mem::replace(&mut previous_audio, expected_audio),
                frame.output_audio_tokens(),
            )
        } else {
            (expected_audio, Some(frame.sampled_audio_tokens()))
        };
        if let Some((expected, mask)) = forced_audio {
            let audio = audio.context("missing delay-aligned forced audio")?;
            ensure!(
                expected.len() == audio.len()
                    && expected
                        .iter()
                        .zip(audio)
                        .enumerate()
                        .all(|(index, (expected, actual))| {
                            mask.as_ref().is_some_and(|mask| !mask[index]) || expected == actual
                        }),
                "forced audio tokens differ"
            );
        }
        ensure!(
            frame.decision_audio_tokens().len() == depth,
            "unexpected audio depth"
        );
        emitted.push(frame);
    }
    session.finish()?;
    Ok(emitted)
}

pub(super) fn moshi(root: &Path, personaplex: bool) -> Result<()> {
    let mut config_value: serde_json::Value =
        serde_json::from_str(moshi_config::TINY_NATIVE_CONFIG)?;
    if personaplex {
        config_value
            .as_object_mut()
            .expect("Moshi fixture object")
            .remove("model_type");
        config_value["n_q"] = 16.into();
        config_value["dep_q"] = 16.into();
        config_value["generated_audio_codebooks"] = 8.into();
        config_value["card"] = 2048.into();
        config_value["depformer_context"] = 8.into();
        config_value["delays"] =
            serde_json::json!([0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1]);
        config_value["existing_text_padding_id"] = 3.into();
        config_value = serde_json::json!({
            "model_type": "personaplex", "version": "7b-v1", "geometry": config_value
        });
    }
    let config = MoshiConfig::from_config_value(Some(&config_value))?;
    let contract = parameter_contract(&config).map_err(anyhow::Error::msg)?;
    let plan = safetensors_plan(&contract).map_err(anyhow::Error::msg)?;
    ensure!(
        plan.layout_groups.is_empty(),
        "unexpected Moshi layout alternatives"
    );
    let source = root.join("encoded");
    let dense = root.join("dense");
    let mut fixtures = vec![(&source, Dtype::BF16)];
    if !personaplex {
        fixtures.push((&dense, Dtype::F32));
    }
    for (directory, dtype) in fixtures {
        let tensors = plan
            .common_tensors
            .iter()
            .enumerate()
            .map(|(index, entry)| {
                ensure!(
                    entry.dtype.accepts(&StoredDtype::BF16),
                    "non-BF16 Moshi storage for {}",
                    entry.key
                );
                let rounded = dense_values(&entry.key, &entry.shape, 32, index)
                    .into_iter()
                    .map(bf16::from_f32);
                let bytes = if dtype == Dtype::BF16 {
                    rounded.flat_map(bf16::to_le_bytes).collect()
                } else {
                    rounded
                        .flat_map(|value| value.to_f32().to_le_bytes())
                        .collect()
                };
                Ok(SafeTensor {
                    name: entry.key.clone(),
                    shape: entry.shape.clone(),
                    dtype,
                    bytes,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        write_safetensors(directory, &config_value, 1, false, &tensors)?;
    }

    let depth = if personaplex { 16 } else { 1 };
    let observed = frames(&source, personaplex, WeightResidency::fully_resident())?;
    let reference = if personaplex {
        frames(
            &source,
            true,
            WeightResidency::layerwise_host(Default::default()),
        )?
    } else {
        frames(&dense, false, WeightResidency::fully_resident())?
    };
    ensure!(
        !observed.is_empty() && observed.len() == reference.len(),
        "categorical frame counts differ"
    );
    for (index, (actual, expected)) in observed.iter().zip(&reference).enumerate() {
        ensure!(
            actual.text_tokens() == expected.text_tokens()
                && actual.decision_audio_tokens() == expected.decision_audio_tokens()
                && actual.sampled_audio_tokens() == expected.sampled_audio_tokens()
                && actual.output_audio_tokens() == expected.output_audio_tokens(),
            "delay-aligned audio differs at frame {index}"
        );
        ensure!(
            actual.diagnostics().len() == depth + 1 && expected.diagnostics().len() == depth + 1,
            "expected text and depth decisions"
        );
        for (one, other) in actual.diagnostics().iter().zip(expected.diagnostics()) {
            ensure!(
                one.prediction() == other.prediction() && one.shape() == other.shape(),
                "decision geometry differs"
            );
            let report = compare_checkpoint_logit_rows(
                one.logits().to_vec(),
                other.logits().to_vec(),
                1,
                one.logits().len(),
            )?;
            ensure!(
                report.passed,
                "realtime parity failed at frame {index}: {report:?}"
            );
        }
    }
    println!("compared {} categorical frames", observed.len());
    Ok(())
}
