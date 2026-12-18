//! Earlier prompt positions come from the full, observed invocation. The
//! final row and its continuation keep the ordinary optimized invocation.

use super::{backend, text_prompt, NativeTensor, PreparedTextPrompt, Runtime};
use anyhow::{ensure, Context, Result};
use oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH;
use oi_kit_inference_nn::Tensor;
use oi_kit_inference_runtime::ActivationObserver;

#[derive(Default)]
struct PromptScores {
    spans: Vec<NativeTensor>,
}

impl PromptScores {
    // A retained component session can return its full decoder tensor
    // directly, without publishing an extra logits event.
    fn into_spans(mut self, returned: impl Into<NativeTensor>) -> Vec<NativeTensor> {
        if self.spans.is_empty() {
            self.spans.push(returned.into());
        }
        self.spans
    }
}

impl<E> ActivationObserver<NativeTensor, E> for PromptScores {
    fn wants_tensor(&self, path: &str) -> bool {
        path == MODEL_LOGITS_OBSERVATION_PATH
    }

    fn observe(&mut self, path: &str, value: &NativeTensor) -> Result<(), E> {
        if path == MODEL_LOGITS_OBSERVATION_PATH {
            self.spans.push(value.clone());
        }
        Ok(())
    }
}

pub(super) fn with_earlier_rows(
    runtime: &mut Runtime,
    prompt: &[i32],
    ordinary: Vec<Vec<f32>>,
) -> Result<Vec<Vec<f32>>> {
    let input = text_prompt(runtime, prompt)?;
    with_prepared_rows(runtime, input, prompt.len(), ordinary)
}

pub(super) fn with_prepared_rows(
    runtime: &mut Runtime,
    input: PreparedTextPrompt<backend::DeviceTensor>,
    positions: usize,
    ordinary: Vec<Vec<f32>>,
) -> Result<Vec<Vec<f32>>> {
    let vocabulary = ordinary.first().context("missing ordinary prefill")?.len();
    ensure!(
        vocabulary > 0 && positions > 0,
        "empty prompt or vocabulary"
    );
    runtime.reset()?;
    let mut observation = PromptScores::default();
    let (backend, session) = runtime.parts_mut();
    let output = session
        .advance_observed_prefill(backend, Ok(input), None, &mut observation)?
        .wait()?;
    // A composite prompt can execute as several ordered decoder spans.
    // The observer sees each span before the session selects a final row.
    let mut rows = Vec::with_capacity(positions + ordinary.len());
    for tensor in observation.into_spans(output) {
        let shape = tensor.shape();
        let count = match shape {
            &[n, width] | &[1, n, width] if n > 0 && width == i32::try_from(vocabulary)? => {
                usize::try_from(n)?
            }
            _ => anyhow::bail!("invalid prompt scores {shape:?} for vocabulary {vocabulary}"),
        };
        let values = backend::scores(runtime, tensor)?;
        ensure!(values.len() == count * vocabulary, "incomplete prompt span");
        rows.extend(values.chunks_exact(vocabulary).map(<[f32]>::to_vec));
    }
    ensure!(
        rows.len() == positions,
        "expected {positions} prefill rows, observed {}",
        rows.len()
    );
    rows.truncate(positions - 1);
    rows.extend(ordinary);
    Ok(rows)
}
