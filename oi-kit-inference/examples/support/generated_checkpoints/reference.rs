//! Independent publisher probes and separate native conformance outcomes.
//! Only inputs and artifact paths cross into the publisher process.

use anyhow::{ensure, Context, Result};
use oi_kit_inference_evaluation::{compare_checkpoint_logit_rows, ParityMetrics};
use serde_json::{json, Value};
use std::{collections::BTreeMap, path::Path};

#[derive(Debug)]
enum Failure {
    Missing,
    Reference,
    Numerical,
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Missing => "independent publisher reference is unavailable",
            Self::Reference => "publisher loading, execution or output validation failed",
            Self::Numerical => "publisher numerical comparison failed",
        })
    }
}

// One recipe per process. A mismatch must never suppress later observations.
static CHECKS: std::sync::Mutex<Vec<(&str, String, bool)>> = std::sync::Mutex::new(Vec::new());

pub(super) fn check(name: &'static str, input: &str, run: impl FnOnce() -> Result<()>) {
    let result = run();
    let status = match &result {
        Ok(()) => "passed",
        Err(error) => {
            eprintln!("{name} ({input}): {error:#}");
            match error.downcast_ref::<Failure>() {
                Some(Failure::Missing) => "missing_reference",
                Some(Failure::Reference) => "reference_error",
                Some(Failure::Numerical) => "numerical_failure",
                None if name == "publisher_fp32" => "native_error",
                None => "conformance_failure",
            }
        }
    };
    let passed = result.is_ok();
    println!(
        "CHECK {}",
        json!({"name": name, "input": input, "status": status, "passed": passed})
    );
    CHECKS.lock().unwrap().push((name, input.into(), passed));
}

/// Record ordinary conformance independently. Distributed ranks must
/// propagate failures immediately so the launcher can reap their peers.
pub(super) fn conformance(
    name: &'static str,
    input: &str,
    run: impl FnOnce() -> Result<()>,
) -> Result<()> {
    if crate::selected_ring_rank().is_some() {
        return run();
    }
    check(name, input, run);
    Ok(())
}

pub(super) fn finish(recipe: &str) -> Result<()> {
    let checks = CHECKS.lock().unwrap();
    let catalog: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../validation/generated_checkpoints/catalog.json"
    )))?;
    let required = catalog["cases"]
        .as_array()
        .context("no cases")?
        .iter()
        .find(|c| c["recipe"] == recipe)
        .and_then(|c| c["reference_inputs"].as_array())
        .context("missing required publisher inputs")?;
    println!("NATIVE_CHECKS_COMPLETE");
    ensure!(!required.is_empty(), "empty publisher coverage");
    for input in required {
        ensure!(
            checks
                .iter()
                .filter(|(name, which, _)| *name == "publisher_fp32" && input == which)
                .count()
                == 1,
            "expected one independent FP32 publisher comparison for {input}"
        );
    }
    ensure!(
        checks
            .iter()
            .filter(|(name, _, _)| *name == "publisher_fp32")
            .count()
            == required.len(),
        "publisher observations differ from the catalog"
    );
    ensure!(
        checks.iter().all(|(_, _, passed)| *passed),
        "generated checkpoint checks failed"
    );
    Ok(())
}

pub(super) fn publisher<T: serde::Serialize>(
    checkpoint: &Path,
    family: &str,
    prefix: &[T],
    continuation: &[T],
    observed: &[Vec<f32>],
    modality: &str,
) -> Result<()> {
    let mut request = json!({"prompt": prefix, "continuation": continuation});
    if matches!(
        modality,
        "text" | "target" | "target-accept" | "pool-transition" | "voicechat"
    ) {
        ensure!(
            observed.len() == prefix.len() + continuation.len(),
            "missing text rows"
        );
        request["prefill_positions"] = json!((0..prefix.len()).collect::<Vec<_>>());
    }
    publisher_request(checkpoint, family, modality, observed, request)
}

pub(super) fn publisher_request(
    checkpoint: &Path,
    family: &str,
    input: &str,
    observed: &[Vec<f32>],
    request: Value,
) -> Result<()> {
    compare(
        checkpoint,
        family,
        input,
        observed,
        request,
        BTreeMap::new(),
    )
}

/// The processor comparison receives only raw media. The separate prepared
/// replay isolates the learned Gemma and Liquid towers on identical inputs.
pub(super) fn publisher_media(
    checkpoint: &Path,
    family: &str,
    input: &str,
    observed: &[Vec<f32>],
    mut request: Value,
    prepared: MediaObservation,
) -> Result<()> {
    let MediaObservation { raw, tensors } = prepared;
    ensure!(
        raw.is_object() && !tensors.is_empty() && tensors.values().all(ProcessorTensor::valid),
        "invalid native processor observations"
    );
    let isolated = match (family, input) {
        ("gemma4", "audio") => Some("audio-prepared"),
        ("lfm3_audio", "speech") => Some("speech-prepared"),
        _ => None,
    };
    if let Some(role) = isolated {
        check("publisher_fp32", role, || {
            let mut replay = request.clone();
            replay["prepared_features"] = serde_json::to_value(&tensors)?;
            publisher_request(checkpoint, family, role, observed, replay)
        });
    }
    request["raw_media"] = raw;
    compare(checkpoint, family, input, observed, request, tensors)
}

pub(super) struct MediaObservation {
    raw: Value,
    tensors: BTreeMap<String, ProcessorTensor>,
}

impl MediaObservation {
    pub(super) fn new(raw: Value) -> Self {
        Self {
            raw,
            tensors: BTreeMap::new(),
        }
    }

    /// The fixtures tokenize the publisher's timestamp and separator text
    /// but insert the actual media marker IDs separately.
    pub(super) fn video_text(&mut self, text: &str) -> Result<()> {
        self.append(
            "video_text",
            vec![text.len()],
            text.bytes().map(f32::from).collect(),
        )
    }

    /// Consecutive frame parts share the leading frame dimension in the
    /// publisher batch. Preserve padding, grid rows and coordinates verbatim.
    pub(super) fn append(&mut self, name: &str, shape: Vec<usize>, values: Vec<f32>) -> Result<()> {
        let tensor = ProcessorTensor { shape, values };
        ensure!(tensor.valid(), "invalid native {name} observation");
        if let Some(previous) = self.tensors.get_mut(name) {
            ensure!(
                previous.shape[1..] == tensor.shape[1..],
                "inconsistent {name} frame shapes"
            );
            previous.shape[0] += tensor.shape[0];
            previous.values.extend(tensor.values);
        } else {
            self.tensors.insert(name.to_owned(), tensor);
        }
        Ok(())
    }
}

#[derive(serde::Deserialize, serde::Serialize)]
struct ProcessorTensor {
    shape: Vec<usize>,
    values: Vec<f32>,
}

impl ProcessorTensor {
    // Keep cross-placement input identity separate from numerical parity.
    // The raw-media comparison records only a digest of the native input.
    fn digest(&self) -> String {
        use sha2::{Digest, Sha256};
        use std::fmt::Write;
        let mut digest = Sha256::new();
        for value in &self.values {
            digest.update(value.to_le_bytes());
        }
        let mut hex = String::with_capacity(64);
        for byte in digest.finalize() {
            write!(hex, "{byte:02x}").expect("write to string");
        }
        hex
    }

    fn valid(&self) -> bool {
        !self.shape.is_empty()
            && !self.values.is_empty()
            && self
                .shape
                .iter()
                .copied()
                .try_fold(1usize, usize::checked_mul)
                == Some(self.values.len())
            && self.values.iter().all(|v| v.is_finite())
    }
}

fn compare(
    checkpoint: &Path,
    family: &str,
    input: &str,
    observed: &[Vec<f32>],
    mut request: Value,
    prepared: BTreeMap<String, ProcessorTensor>,
) -> Result<()> {
    ensure!(
        !observed.is_empty() && observed.iter().all(|row| valid_row(row, &request)),
        "missing, nonfinite or incomplete native observation"
    );
    request["checkpoint"] = json!(checkpoint);
    request["family"] = json!(family);
    request["input"] = json!(input);
    if !Path::new(PUBLISHER).is_file() {
        return Err(anyhow::anyhow!("publisher script {}", PUBLISHER).context(Failure::Missing));
    }
    println!("PUBLISHER_FP32_START {input}");
    let ReferenceRows {
        rows: expected,
        execution,
        preprocessing,
    } = reference_rows(&request, observed, &prepared).map_err(|error| {
        if error.is::<Failure>() {
            error
        } else {
            error.context(Failure::Reference)
        }
    })?;
    let mut processor_scores = BTreeMap::new();
    for (name, tensor) in preprocessing {
        let native = &prepared[&name];
        let policy = if name == "features"
            && execution.processor.as_deref() != Some("Gemma4UnifiedAudioFeatureExtractor")
        {
            TensorComparison::Activation
        } else {
            TensorComparison::Exact
        };
        let mut score = compare_tensor(&native.values, tensor.values, policy)?;
        score["shape"] = json!(native.shape);
        score["native_sha256"] = json!(native.digest());
        if score["passed"] != true {
            eprintln!("publisher {input} processor {name}: {score}");
        }
        processor_scores.insert(name, score);
    }
    let processor_failed = processor_scores.values().any(|s| s["passed"] != true);
    let mut scores = Vec::new();
    let mut failures = 0;
    for (index, (actual, reference)) in observed.iter().zip(expected).enumerate() {
        if request["measurement"] == "tensor" {
            let policy = match (input, index) {
                ("codec", 0) | ("codec-control", 1) | ("codec-encode", 2) | ("tts", 17) => {
                    TensorComparison::Waveform
                }
                _ if request["exact_row"].as_u64() == Some(index as u64) => TensorComparison::Exact,
                _ => TensorComparison::Activation,
            };
            let result = compare_tensor(actual, reference, policy)?;
            if result["passed"] != true {
                failures += 1;
                eprintln!("publisher {input} tensor {index}: {result}");
            }
            scores.push(result);
            continue;
        }
        let id = super::greedy(actual);
        let reference_id = execution.greedy_ids[index];
        // Candidate selectors expose a sparse distribution. Compare the
        // support exactly, then the scores at every selected vocabulary ID.
        // An absent candidate always fails, even if its score would be zero.
        let mut native_only = Vec::new();
        let mut publisher_only = Vec::new();
        let mut left = Vec::new();
        let mut right = Vec::new();
        for (token, (&a, b)) in actual.iter().zip(reference).enumerate() {
            if a.is_finite() && !b.is_finite() {
                native_only.push(token);
            } else if b.is_finite() && !a.is_finite() {
                publisher_only.push(token);
            }
            if a.is_finite() || b.is_finite() {
                left.push(if a.is_finite() { a } else { 0.0 });
                right.push(if b.is_finite() { b } else { 0.0 });
            }
        }
        let support_matches = native_only.is_empty() && publisher_only.is_empty();
        let compared = left.len();
        let report = compare_checkpoint_logit_rows(left, right, 1, compared)?;
        let Some(ParityMetrics::Logits { rows, .. }) = &report.observations[0].metrics else {
            anyhow::bail!("missing parity metrics");
        };
        let passed = support_matches && report.passed && id == reference_id;
        if !passed {
            failures += 1;
            if failures <= 5 {
                eprintln!(
                    "publisher {input} row {index}, greedy {id} versus {reference_id}: {:?}",
                    rows[0]
                );
            }
        }
        let mut score = json!({
            "native_id": id, "publisher_id": reference_id, "width": actual.len(),
            "support_matches": support_matches, "compared": compared,
            "passed": passed, "metrics": rows[0].numeric, "top_k_overlap": rows[0].top_k_overlap
        });
        if !support_matches {
            score["native_only"] = json!(native_only);
            score["publisher_only"] = json!(publisher_only);
        }
        scores.push(score);
    }
    println!(
        "PUBLISHER_FP32_MEASURED {}",
        json!({
            "input": input, "rows": observed.len(), "failed_rows": failures,
            "scores": scores, "execution": execution, "preprocessing": processor_scores
        })
    );
    if failures > 0 || processor_failed {
        return Err(anyhow::anyhow!(
            "{failures} of {} rows failed, processor failure {processor_failed}",
            observed.len()
        )
        .context(Failure::Numerical));
    }
    Ok(())
}

enum TensorComparison {
    Exact,
    Activation,
    Waveform,
}

/// Ordinary activations share the checkpoint relative and cosine bounds.
/// Codec waveform samples also retain the released absolute error bound.
fn compare_tensor(actual: &[f32], reference: Vec<f32>, policy: TensorComparison) -> Result<Value> {
    use oi_kit_inference_core::{
        ObservationSet, ObservationValue, TensorObservation, TensorObservationData,
    };
    use oi_kit_inference_evaluation::{
        compare_observations, CheckpointParityOptions, NumericTolerance, ParityComparison,
        ParityPolicy,
    };
    let width = actual.len();
    let observation = |values| -> Result<_> {
        let mut set = ObservationSet::new();
        set.insert(
            "output",
            ObservationValue::Tensor(TensorObservation::new(
                vec![width],
                TensorObservationData::F32(values),
            )?),
        )?;
        Ok(set)
    };
    let limits = CheckpointParityOptions::default().logits;
    let exact = matches!(policy, TensorComparison::Exact);
    let tolerance = NumericTolerance {
        absolute_max: if matches!(policy, TensorComparison::Waveform) {
            0.05
        } else {
            f64::MAX
        },
        relative_l2_max: limits.relative_l2_max,
        cosine_similarity_min: limits.cosine_similarity_min,
    };
    let mut score = json!({"width": width, "exact": exact});
    let same = actual == reference;
    if exact && !same {
        let mut mismatches = actual
            .iter()
            .zip(&reference)
            .enumerate()
            .filter(|(_, (a, b))| a != b);
        if let Some((index, (native, publisher))) = mismatches.next() {
            score["code_difference"] = json!({
                "count": 1 + mismatches.count(), "index": index,
                "native": native, "publisher": publisher
            });
        }
    }
    let report = compare_observations(
        &observation(actual.to_vec())?,
        &observation(reference)?,
        &ParityPolicy {
            default: ParityComparison::Numeric { tolerance },
            rules: vec![],
            require_same_paths: true,
        },
    )?;
    let Some(ParityMetrics::Numeric { metrics }) = &report.observations[0].metrics else {
        anyhow::bail!("missing publisher tensor metrics");
    };
    score["passed"] = json!(if exact { same } else { report.passed });
    score["metrics"] = json!(metrics);
    Ok(score)
}

const PUBLISHER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../validation/generated_checkpoints/publisher.py"
);

/// Only selector heads expose a partially masked vocabulary. Require the
/// declared candidate count independently on each side before comparing IDs.
fn valid_row(row: &[f32], request: &Value) -> bool {
    if let Some(count) = request["selector_top_k"].as_u64() {
        count > 0
            && row.iter().filter(|v| v.is_finite()).count() as u64 == count
            && row.iter().all(|v| v.is_finite() || *v == f32::NEG_INFINITY)
    } else {
        !row.is_empty() && row.iter().all(|v| v.is_finite())
    }
}

/// The publisher records actual forward calls, including any auxiliary
/// towers and prediction modules. Retain the counts alongside the scores.
#[derive(serde::Deserialize, serde::Serialize)]
struct PublisherExecution {
    torch: String,
    transformers: String,
    modules: std::collections::BTreeMap<String, usize>,
    replay: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    processor: Option<String>,
    // Each score record already includes its publisher choice.
    #[serde(skip_serializing)]
    greedy_ids: Vec<usize>,
}

#[derive(serde::Deserialize)]
struct PublisherOutput {
    input: String,
    request_sha256: [u8; 32],
    execution: PublisherExecution,
    preprocessing: BTreeMap<String, ProcessorTensor>,
    rows: Vec<Vec<Option<f32>>>,
}

struct ReferenceRows {
    rows: Vec<Vec<f32>>,
    execution: PublisherExecution,
    preprocessing: BTreeMap<String, ProcessorTensor>,
}

fn reference_rows(
    request: &Value,
    observed: &[Vec<f32>],
    prepared: &BTreeMap<String, ProcessorTensor>,
) -> Result<ReferenceRows> {
    let output = tempfile::tempdir()?;
    let input = output.path().join("request.json");
    let result = output.path().join("rows.json");
    // Unlike the stable replay digest, this covers the exact request
    // including the temporary checkpoint paths, even for identical prompts.
    use sha2::{Digest, Sha256};
    let payload = serde_json::to_vec(request)?;
    let sent: [u8; 32] = Sha256::digest(&payload).into();
    std::fs::write(&input, payload)?;
    let status = std::process::Command::new(
        std::env::var_os("OI_REFERENCE_PYTHON").unwrap_or_else(|| "python3".into()),
    )
    .arg(PUBLISHER)
    .env("HF_HUB_OFFLINE", "1")
    .arg(&input)
    .arg(&result)
    .status()
    .context("launch independent FP32 publisher reference")?;
    if status.code() == Some(3) {
        return Err(anyhow::anyhow!("publisher route missing").context(Failure::Missing));
    }
    ensure!(status.success(), "publisher reference failed: {status}");
    let PublisherOutput {
        input,
        request_sha256,
        execution,
        preprocessing,
        rows,
    } = serde_json::from_slice(&std::fs::read(result)?)?;
    ensure!(
        preprocessing.keys().eq(prepared.keys())
            && execution
                .processor
                .as_deref()
                .is_some_and(|s| !s.is_empty())
                != prepared.is_empty(),
        "missing or unexpected publisher processor tensors for {input}"
    );
    for (name, tensor) in &preprocessing {
        ensure!(
            tensor.valid() && tensor.shape == prepared[name].shape,
            "invalid {input} {name} geometry, publisher {:?}, native {:?}",
            tensor.shape,
            prepared[name].shape
        );
    }
    ensure!(
        request_sha256 == sent
            && request["input"] == input
            && execution.replay["sha256"].as_str().is_some_and(|s| {
                s.len() == 64
                    && s.bytes()
                        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
            })
            && !execution.torch.is_empty()
            && !execution.transformers.is_empty()
            && !execution.modules.is_empty()
            && execution
                .modules
                .iter()
                .all(|(name, &count)| !name.is_empty() && count > 0),
        "missing or inconsistent publisher execution evidence"
    );
    // Draft anchors and verified prefixes can vary by placement. Confirm
    // the publisher saw this observation's IDs before accepting its rows.
    for field in [
        "prompt",
        "continuation",
        "prefill_positions",
        "positions",
        "capacity",
        "selector_top_k",
    ] {
        ensure!(
            execution.replay[field] == request[field],
            "publisher replay disagrees on {field}"
        );
    }
    let rows: Vec<Vec<f32>> = rows
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|s| s.unwrap_or(f32::NEG_INFINITY))
                .collect()
        })
        .collect();
    ensure!(
        rows.len() == observed.len()
            && rows
                .iter()
                .zip(observed)
                .all(|(reference, actual)| reference.len() == actual.len()
                    && valid_row(reference, request)),
        "invalid publisher geometry or nonfinite scores, native widths {:?}, reference widths {:?}",
        observed.iter().map(Vec::len).take(16).collect::<Vec<_>>(),
        rows.iter().map(Vec::len).take(16).collect::<Vec<_>>()
    );
    if request["measurement"] == "tensor" {
        ensure!(
            execution.greedy_ids.is_empty(),
            "unexpected publisher choices"
        );
    } else {
        ensure!(
            execution.greedy_ids.len() == rows.len()
                && execution.greedy_ids.iter().zip(&rows).all(|(&id, row)| {
                    row.get(id)
                        .is_some_and(|&score| score.is_finite() && row.iter().all(|&x| x <= score))
                }),
            "missing or inconsistent publisher greedy IDs"
        );
        ensure!(
            rows.iter().any(|row| row.iter().any(|x| *x != row[0])),
            "publisher returned only constant score vectors"
        );
    }
    Ok(ReferenceRows {
        rows,
        execution,
        preprocessing,
    })
}

/// Use FP32 for floating component parameters and preserve a quantized
/// operator's actual packed storage, including its integer words.
pub(super) fn component_parameter(
    recipe: oi_kit_inference_checkpoint::recipe::DerivedWeightRecipe,
    source: &dyn oi_kit_inference_checkpoint::store::CheckpointSource,
    context: &super::backend::Context,
) -> Result<super::backend::NativeTensor> {
    use oi_kit_inference_checkpoint::recipe::{DerivedWeightRecipe, RecipeDtype};

    let recipe = match recipe.infer(source)?.dtype() {
        RecipeDtype::F16 | RecipeDtype::BF16 => DerivedWeightRecipe::Cast {
            input: Box::new(recipe),
            dtype: RecipeDtype::F32,
        },
        _ => recipe,
    };
    super::backend::materialize_recipe(&recipe, source, context)
}

pub(super) fn bind_parameters(
    component: &mut impl oi_kit_inference_nn::Parameterized<super::backend::NativeTensor>,
    context: &super::backend::Context,
    mut load: impl FnMut(&str, &[i32]) -> Result<super::backend::NativeTensor>,
) -> Result<()> {
    use super::backend::NativeTensor;
    use oi_kit_inference_nn::{
        publish_parameter_replacements, ParameterMetadata, ParameterVisitor, Tensor,
    };
    use std::collections::BTreeMap;

    #[derive(Default)]
    struct Layout(BTreeMap<String, Vec<i32>>);
    impl<'a> ParameterVisitor<'a, NativeTensor> for Layout {
        fn visit(&mut self, parameter: ParameterMetadata, tensor: &'a NativeTensor) {
            self.0
                .insert(parameter.id.to_string(), tensor.shape().to_vec());
        }
    }
    let mut layout = Layout::default();
    component.visit_parameters(&mut layout);
    let replacements = layout
        .0
        .into_iter()
        .map(|(name, shape)| {
            let value = load(&name, &shape)?;
            ensure!(
                value.shape() == shape
                    && (value.element_type() != Some(oi_kit_inference_nn::TensorElementType::F32)
                        || value.to_f32_vec(context)?.iter().all(|v| v.is_finite())),
                "invalid generated parameter {name}"
            );
            Ok((name, value))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    publish_parameter_replacements(component, &replacements);
    Ok(())
}
