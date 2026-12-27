//! Full-prompt and cached controls for dense causal calibration. The publisher
//! never receives native values. Each comparison uses the checkpoint policy.

use super::{cached_rows, load_inspected, prefill, ArtifactFormat, Encoding, Fixture};
use anyhow::{ensure, Context, Result};
use oi_kit_inference::api::{
    inspect_artifact, inspect_dense_artifact, ArtifactSource, DenseActivationPrecision,
};
use oi_kit_inference_architectures::configuration::ModelKind;
use oi_kit_inference_evaluation::{compare_checkpoint_logit_rows, ParityMetrics};
use oi_kit_inference_nn::{Tensor, TensorElementType};
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    family: String,
    checkpoint: PathBuf,
    widened: PathBuf,
    reference: PathBuf,
    prompt: Vec<i32>,
    continuation: Vec<i32>,
}

fn compare(actual: &[f32], expected: &[f32], rows: usize, width: usize) -> Result<Value> {
    let report = compare_checkpoint_logit_rows(actual.to_vec(), expected.to_vec(), rows, width)?;
    let Some(ParityMetrics::Logits { rows, .. }) = &report.observations[0].metrics else {
        anyhow::bail!("missing calibration metrics")
    };
    // Generated acceptance requires exact greedy IDs even on tied rows.
    let passed = report.passed && rows.iter().all(|row| row.argmax_match);
    Ok(json!({"passed": passed, "rows": rows}))
}

pub(super) fn run(path: &Path) -> Result<()> {
    let request: Request = serde_json::from_slice(&std::fs::read(path)?)?;
    let family = ModelKind::ALL
        .into_iter()
        .map(ModelKind::canonical_name)
        .find(|&name| name == request.family)
        .context("unknown calibration family")?;
    ensure!(
        !request.prompt.is_empty() && request.continuation.len() >= 3,
        "incomplete replay"
    );
    let rows = request.prompt.len() + request.continuation.len();
    let bytes = std::fs::read(&request.reference)?;
    let reference = SafeTensors::deserialize(&bytes)?;
    let width = *reference
        .tensor("fp32")?
        .shape()
        .get(1)
        .context("missing vocabulary")?;
    ensure!(
        width >= 5
            && request
                .prompt
                .iter()
                .chain(&request.continuation)
                .all(|&id| id >= 0 && (id as usize) < width),
        "invalid calibration IDs"
    );
    let read = |key| -> Result<Vec<f32>> {
        let tensor = reference.tensor(key)?;
        ensure!(
            tensor.dtype() == Dtype::F32 && tensor.shape() == [rows, width],
            "invalid reference shape or type"
        );
        let scores: Vec<_> = tensor
            .data()
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        ensure!(scores.iter().all(|v| v.is_finite()), "nonfinite reference");
        Ok(scores)
    };
    let native = |path: PathBuf, precision: Option<DenseActivationPrecision>| -> Result<Vec<f32>> {
        let fixture = Fixture {
            checkpoint: path.clone(),
            reference_checkpoint: path,
            format: ArtifactFormat::SafeTensors,
            encoding: if precision.is_some() {
                Encoding::Bf16
            } else {
                Encoding::F32
            },
            family,
            vocabulary: width,
            shards: 1,
        };
        let source = ArtifactSource::new(&fixture.checkpoint);
        let inspected = match precision {
            Some(mode) => inspect_dense_artifact(&source, mode)?,
            None => inspect_artifact(&source)?,
        };
        let mut runtime = load_inspected(inspected, &fixture, true, Default::default())?;
        let scores = prefill(&mut runtime, &request.prompt)?;
        let expected = match precision {
            Some(DenseActivationPrecision::Bfloat16) => TensorElementType::Bf16,
            _ => TensorElementType::F32,
        };
        ensure!(
            scores.element_type() == Some(expected),
            "unexpected score precision {:?}, expected {expected:?}",
            scores.element_type()
        );
        let ordinary = cached_rows(&mut runtime, scores, &request.continuation)?;
        let all = prefill::with_earlier_rows(&mut runtime, &request.prompt, ordinary)?;
        ensure!(
            all.len() == rows
                && all
                    .iter()
                    .all(|r| r.len() == width && r.iter().all(|v| v.is_finite())),
            "incomplete native scores"
        );
        Ok(all.concat())
    };
    let fp32 = read("fp32")?;
    let bf16 = read("bf16")?;
    let widened = native(request.widened, None)?;
    let observed = native(request.checkpoint.clone(), Some(DenseActivationPrecision::Float32))?;
    let reduced = native(request.checkpoint, Some(DenseActivationPrecision::Bfloat16))?;
    let measurements = json!({
        "widened_vs_fp32": compare(&widened, &fp32, rows, width)?,
        "native_vs_fp32": compare(&observed, &fp32, rows, width)?,
        "native_vs_bf16": compare(&reduced, &bf16, rows, width)?,
        "publisher_bf16_vs_fp32": compare(&bf16, &fp32, rows, width)?,
    });
    println!("CALIBRATION {measurements}");
    ensure!(
        measurements
            .as_object()
            .unwrap()
            .iter()
            .all(|(key, value)| key == "publisher_bf16_vs_fp32" || value["passed"] == true),
        "calibration failed"
    );
    Ok(())
}
