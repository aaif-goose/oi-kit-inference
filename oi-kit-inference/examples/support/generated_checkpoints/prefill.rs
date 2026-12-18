//! Earlier text positions come from the full, observed invocation. The
//! final row and its continuation keep the ordinary optimized invocation.

use super::{backend, text_prompt, NativeTensor, Runtime};
use anyhow::{ensure, Context, Result};
use oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH;
use oi_kit_inference_nn::Tensor;
use oi_kit_inference_runtime::ActivationObserver;

#[derive(Default)]
struct PromptScores {
    scores: Option<NativeTensor>,
    visits: usize,
}

impl<E> ActivationObserver<NativeTensor, E> for PromptScores {
    fn wants_tensor(&self, path: &str) -> bool {
        path == MODEL_LOGITS_OBSERVATION_PATH
    }

    fn observe(&mut self, path: &str, value: &NativeTensor) -> Result<(), E> {
        if path == MODEL_LOGITS_OBSERVATION_PATH {
            self.scores = Some(value.clone());
            self.visits += 1;
        }
        Ok(())
    }
}

pub(super) fn with_earlier_rows(
    runtime: &mut Runtime,
    prompt: &[i32],
    ordinary: Vec<Vec<f32>>,
) -> Result<Vec<Vec<f32>>> {
    let vocabulary = ordinary.first().context("missing ordinary prefill")?.len();
    ensure!(
        vocabulary > 0 && !prompt.is_empty(),
        "empty prompt or vocabulary"
    );
    runtime.reset()?;
    let input = text_prompt(runtime, prompt)?;
    let mut observation = PromptScores::default();
    let (backend, session) = runtime.parts_mut();
    session
        .advance_observed_prefill(backend, Ok(input), None, &mut observation)?
        .wait()?;
    ensure!(
        observation.visits == 1,
        "expected exactly one full prefill observation"
    );
    let tensor = observation.scores.context("missing prompt scores")?;
    let shape = [prompt.len().try_into()?, vocabulary.try_into()?];
    ensure!(
        tensor.shape() == shape || tensor.shape() == [1, shape[0], shape[1]],
        "expected [positions, vocabulary] for one prompt, received {:?}",
        tensor.shape()
    );
    let values = backend::scores(runtime, tensor)?;
    ensure!(
        values.len() == prompt.len() * vocabulary,
        "incomplete prompt scores"
    );
    Ok(values
        .chunks_exact(vocabulary)
        .take(prompt.len() - 1)
        .map(<[f32]>::to_vec)
        .chain(ordinary)
        .collect())
}
