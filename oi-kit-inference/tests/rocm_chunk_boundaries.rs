//! Released-checkpoint acceptance of ROCm prompt chunking: the same token
//! prefix scored in one prompt pass, in chunks of 9, 8 and 1, and with its
//! last tokens fed as cached one-token steps must give score rows within the
//! limits declared per class of model file and declared state width in
//! `criterion` (derived in `doc/rocm-validation.md`), every schedule pair
//! over the prompt rows and the forced cached continuation. Greedy
//! agreement between the schedules and the top-two margins of rows whose
//! argmax differs are reported, not gated.
//!
//! Run on a GPU with `ROCM_PATH` naming the SDK, for example
//! `OI_KIT_INFERENCE_ROCM_BF16_CHECKPOINT=/models/SmolLM2-135M-Instruct
//! cargo test --release -p oi-kit-inference --no-default-features
//! --features rocm,tensor-capture --test rocm_chunk_boundaries -- --ignored
//! --test-threads=1`; `OI_KIT_INFERENCE_ROCM_DEVICE` selects the card
//! (`gpu:0` by default).
use oi_kit_inference::api::{
    inspect_artifact, ArtifactSource, ControlledGenerationRecord, LoadedModel,
    ObservedGenerationEvent, OutputMode, PreparedChatGenerationSettings, PreparedTextModel,
    TextModelError, TextModelOptions, TextSessionComposition, TraceLimits,
};
use oi_kit_inference::backends::RocmBackendFactory;
use oi_kit_inference::runtime::chat::ChatTemplateRequest;
use oi_kit_inference_backend_rocm::RocmContext;
use oi_kit_inference_core::{
    capture::{
        CaptureLimitPolicy, CaptureLimits, CapturePayload, CapturePlan, CaptureProvenance,
        CaptureSelection, CaptureTransform, CaptureUsage, CapturedStep, CAPTURE_SCHEMA_VERSION,
    },
    execution_control::GenerationStatus,
    observation::TensorObservationData,
    DevicePlan, GenerationConfigOverrides, ModelLoadOptions, PrefillChunkPolicy,
};
use oi_kit_inference_gguf::GgmlType;
use oi_kit_inference_runtime::{ModelLoadFacts, NormalizedLoadRequest};
use std::{num::NonZeroUsize, ops::ControlFlow, path::Path};

type RocmModel = LoadedModel<RocmContext, <RocmContext as TextSessionComposition>::Installed>;

/// Scored prefix length: chunks of 9 leave a 4-row remainder, so the
/// schedules put the same position in chunks of 1, 4, 8, 9 and 40 rows.
const PREFIX: usize = 40;
/// Prefix tokens fed as cached one-token steps by the prompt-then-decode schedule.
const DECODED_TAIL: usize = 4;
/// Continuation tokens forced through every schedule's cache.
const CONTINUATION: usize = 4;
/// Free-running greedy tokens compared between schedules.
const GREEDY: usize = 16;

/// Plain English text, tokenized by each model; its first `PREFIX` tokens are
/// the prefix and the next `CONTINUATION` tokens are forced after it.
const PASSAGE: &str = "The lighthouse keeper climbed the narrow stairs every evening \
    before sunset. He cleaned the great lens, trimmed the wick and wrote the \
    weather in a worn notebook. Ships passed far out at sea, and their crews \
    never knew his name, but they trusted the steady light that he kept burning \
    through every storm of the long northern winter.";

/// Arithmetic selection of the ROCm context; every schedule of one run uses
/// the same one, and the limits are declared per arithmetic and class.
#[derive(Clone, Copy, Debug)]
enum Arithmetic {
    /// The backend's arithmetic: packed GGUF blocks decoded exactly to F32
    /// and multiplied with F32 activations, other tensors in their stored type.
    Exact,
}

const ARITHMETICS: [Arithmetic; 1] = [Arithmetic::Exact];

/// Class of model file, read from the file's own tensor types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FileClass {
    F32SafeTensors,
    Bf16SafeTensors,
    PackedGguf,
}

/// Per-row limit between any two schedules on one card with one SDK.
#[derive(Clone, Copy, Debug)]
enum Limit {
    MaxAbs(f64),
    Bf16 {
        relative_l2: f64,
        cosine: f64,
        top5_overlap: usize,
    },
}

/// The declared limit of one class under one arithmetic, given the width
/// in bytes of the floating state the loaded model declares; any row pair
/// beyond it fails the test. `doc/rocm-validation.md` derives each limit
/// and records the measured margins. A BF16 file whose model keeps 16-bit
/// state takes the repository's per-row BF16 limits; one whose model
/// declares F32 state (F32 lookups: residual stream and key/value cache in
/// F32 over the stored BF16 weights) computes in F32 and takes the F32
/// limit.
fn criterion(class: FileClass, state_bytes: u8, arithmetic: Arithmetic) -> Limit {
    match (class, arithmetic) {
        (FileClass::F32SafeTensors | FileClass::PackedGguf, Arithmetic::Exact) => {
            Limit::MaxAbs(5e-4)
        }
        (FileClass::Bf16SafeTensors, Arithmetic::Exact) if state_bytes == 4 => Limit::MaxAbs(5e-4),
        (FileClass::Bf16SafeTensors, Arithmetic::Exact) => Limit::Bf16 {
            relative_l2: 0.02,
            cosine: 0.999,
            top5_overlap: 4,
        },
    }
}

/// Bytes per floating-state scalar the loaded model declares, from its
/// runtime-state estimate.
fn state_bytes(model: &RocmModel) -> u8 {
    let input = model.count_token_ids(&[0]).unwrap();
    model
        .estimate_runtime_state(input, 1, 1)
        .unwrap()
        .assumptions
        .floating_state_dtype_bytes
        .get()
}

#[derive(Clone, Copy, Debug)]
enum Schedule {
    Full,
    Chunks(usize),
    PromptThenDecode,
}

const SCHEDULES: [Schedule; 5] = [
    Schedule::Full,
    Schedule::Chunks(9),
    Schedule::Chunks(8),
    Schedule::Chunks(1),
    Schedule::PromptThenDecode,
];

impl Schedule {
    fn name(self) -> String {
        match self {
            Self::Full => "full".into(),
            Self::Chunks(n) => format!("chunks-of-{n}"),
            Self::PromptThenDecode => format!("prompt-then-{DECODED_TAIL}-steps"),
        }
    }

    fn policy(self) -> PrefillChunkPolicy {
        match self {
            Self::Full | Self::PromptThenDecode => PrefillChunkPolicy::Unchunked,
            Self::Chunks(n) => PrefillChunkPolicy::Bounded(NonZeroUsize::new(n).unwrap()),
        }
    }

    /// Prompt tokens submitted before the first prediction.
    fn prompt(self) -> usize {
        match self {
            Self::PromptThenDecode => PREFIX - DECODED_TAIL,
            _ => PREFIX,
        }
    }

    /// Rows of every invocation of a run with `predictions` committed tokens.
    fn invocations(self, predictions: usize) -> Vec<usize> {
        let prompt = self.prompt();
        let mut rows = match self {
            Self::Chunks(n) => {
                let mut rows = vec![n; prompt / n];
                if !prompt.is_multiple_of(n) {
                    rows.push(prompt % n);
                }
                rows
            }
            _ => vec![prompt],
        };
        rows.extend(std::iter::repeat_n(1, predictions - 1));
        rows
    }
}

/// Typed reason for not running a configured test.
#[derive(Debug)]
enum Skip {
    Unset(&'static str),
}

impl std::fmt::Display for Skip {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unset(variable) => write!(f, "{variable} is not set"),
        }
    }
}

fn checkpoint(variable: &'static str) -> Result<std::path::PathBuf, Skip> {
    std::env::var_os(variable)
        .map(Into::into)
        .ok_or(Skip::Unset(variable))
}

fn file_class(path: &Path) -> FileClass {
    if path.extension().is_some_and(|e| e == "gguf") {
        let checkpoint = oi_kit_inference_gguf::Checkpoint::open(path).unwrap();
        let packed = checkpoint.shards().iter().any(|shard| {
            shard.tensors().iter().any(|tensor| {
                !matches!(
                    tensor.descriptor().ggml_type,
                    GgmlType::F32
                        | GgmlType::F16
                        | GgmlType::Bf16
                        | GgmlType::F64
                        | GgmlType::I8
                        | GgmlType::I16
                        | GgmlType::I32
                        | GgmlType::I64
                )
            })
        });
        assert!(packed, "{path:?} holds no packed block tensors");
        return FileClass::PackedGguf;
    }
    let mut dtypes = std::collections::BTreeSet::new();
    for entry in std::fs::read_dir(path).unwrap() {
        let file = entry.unwrap().path();
        if file.extension().is_none_or(|e| e != "safetensors") {
            continue;
        }
        let bytes = std::fs::read(&file).unwrap();
        let length = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&bytes[8..8 + length]).unwrap();
        for (name, tensor) in header {
            if name != "__metadata__" {
                dtypes.insert(tensor["dtype"].as_str().unwrap().to_owned());
            }
        }
    }
    if dtypes.contains("BF16") {
        FileClass::Bf16SafeTensors
    } else if dtypes.iter().all(|dtype| dtype == "F32") && !dtypes.is_empty() {
        FileClass::F32SafeTensors
    } else {
        panic!("{path:?} has tensor types {dtypes:?}, for which no limit is declared")
    }
}

fn open(path: &Path, arithmetic: Arithmetic) -> RocmModel {
    let device = std::env::var("OI_KIT_INFERENCE_ROCM_DEVICE").unwrap_or_else(|_| "gpu:0".into());
    let factory = match arithmetic {
        Arithmetic::Exact => {
            RocmBackendFactory::for_device(&DevicePlan::new("rocm", device).unwrap()).unwrap()
        }
    };
    let artifact = inspect_artifact(&ArtifactSource::new(path)).unwrap();
    let mut model = PreparedTextModel::from_artifact(artifact, TextModelOptions::default())
        .unwrap()
        .load_on::<_, ModelLoadFacts<_>>(
            factory.open().unwrap(),
            ModelLoadOptions::new(NormalizedLoadRequest::default()),
        )
        .unwrap();
    if matches!(
        model.prepare_chat(chat_request()),
        Err(TextModelError::MissingChatTemplate)
    ) {
        // The chat only supplies the output contract; prompts are token IDs.
        model.set_chat_template(Some(
            "{% for message in messages %}{{ message.content }}{% endfor %}"
                .to_owned()
                .into(),
        ));
    }
    model
}

fn chat_request() -> ChatTemplateRequest {
    ChatTemplateRequest {
        messages: vec![serde_json::json!({"role": "user", "content": "prefix"})],
        add_generation_prompt: true,
        ..Default::default()
    }
}

fn logits_plan(capture: bool) -> CapturePlan {
    if !capture {
        return CapturePlan::none();
    }
    let usage = CaptureUsage {
        captures: 1 << 20,
        retained_bytes: 4 << 30,
        host_bytes: 4 << 30,
        encoded_bytes: 4 << 30,
    };
    CapturePlan {
        schema_version: CAPTURE_SCHEMA_VERSION,
        provenance: CaptureProvenance::Session,
        selections: vec![CaptureSelection {
            id: "logits".into(),
            path: oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH.into(),
            schedule: Default::default(),
            slices: vec![],
            transform: CaptureTransform::FullTensor,
        }],
        limits: CaptureLimits {
            per_step: usage,
            cumulative: usage,
            physical_native_bytes: None,
            on_limit: CaptureLimitPolicy::Fail,
        },
    }
}

/// Score rows by absolute position, the rows of every invocation and the
/// committed tokens of one run.
#[derive(Default)]
struct Run {
    rows: std::collections::BTreeMap<u64, Vec<f32>>,
    invocations: Vec<usize>,
    tokens: Vec<u32>,
}

impl Run {
    fn record(&mut self, step: CapturedStep, input: Option<[u64; 2]>) {
        let start = step
            .prefill_span
            .map(|span| span.start)
            .or(input.map(|range| range[0]))
            .expect("captured step without positions");
        for record in step.records {
            let Some(CapturePayload::Tensor(tensor)) = record.payload else {
                panic!("logits capture without a tensor at {}", record.selection_id);
            };
            let TensorObservationData::F32(values) = tensor.data() else {
                panic!("logits are not F32");
            };
            let columns = *tensor.shape().last().unwrap();
            let rows = values.len() / columns;
            if let Some(invocation) = step.invocation {
                assert_eq!(invocation.sequence as usize, rows, "invocation rows");
            }
            self.invocations.push(rows);
            for (offset, row) in values.chunks_exact(columns).enumerate() {
                let position = start + offset as u64;
                let previous = self.rows.insert(position, row.to_vec());
                assert!(previous.is_none(), "position {position} captured twice");
            }
        }
    }
}

/// Runs `prompt` under `schedule`, forcing `forced` as the first decisions
/// and committing `predictions` tokens in all.
fn run(
    model: &mut RocmModel,
    schedule: Schedule,
    prompt: &[u32],
    forced: &[u32],
    predictions: usize,
    capture: bool,
) -> Run {
    model.reset().unwrap();
    let chat = model.prepare_chat(chat_request()).unwrap();
    let settings = PreparedChatGenerationSettings {
        overrides: GenerationConfigOverrides {
            do_sample: Some(false),
            max_new_tokens: Some(predictions),
            ..Default::default()
        },
        prefill: schedule.policy(),
        ..Default::default()
    };
    let prepared = model
        .prepare_observed_token_ids(
            &chat,
            prompt.to_vec(),
            settings,
            logits_plan(capture),
            TraceLimits {
                per_record_bytes: 1 << 34,
                total_bytes: 1 << 36,
            },
        )
        .unwrap();
    let mut result = Run::default();
    let mut emit = |record: ControlledGenerationRecord| {
        match record.generation.event {
            ObservedGenerationEvent::Progress {
                captures: Some(step),
                ..
            } => result.record(step, None),
            ObservedGenerationEvent::Token {
                token_id,
                input_range,
                captures,
                ..
            } => {
                result.tokens.push(token_id);
                if let Some(step) = captures {
                    result.record(step, input_range);
                }
            }
            _ => {}
        }
        ControlFlow::Continue(())
    };
    let mut session = model
        .start_controlled(
            prepared,
            &[],
            Default::default(),
            &mut emit,
            OutputMode::Text,
        )
        .unwrap();
    loop {
        let next = session.next_prediction() as usize;
        if session.pending_forced_token().is_none() && next < forced.len() {
            session.force_next_token(forced[next]).unwrap();
        }
        match session.step(&mut emit).unwrap() {
            GenerationStatus::Completed => break,
            GenerationStatus::Prepared | GenerationStatus::Paused | GenerationStatus::Running => {}
            status => panic!("{} ended {status:?}", schedule.name()),
        }
    }
    drop(session);
    assert_eq!(result.tokens.len(), predictions, "{}", schedule.name());
    result
}

fn top(row: &[f32], k: usize) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..row.len()).collect();
    indices.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
    indices.truncate(k);
    indices
}

struct RowDifference {
    max_abs: f64,
    relative_l2: f64,
    cosine: f64,
    top5_overlap: usize,
    argmax: [usize; 2],
    /// Top-two margins of both rows.
    margins: [f64; 2],
}

fn difference(a: &[f32], b: &[f32]) -> RowDifference {
    assert_eq!(a.len(), b.len());
    let (mut max_abs, mut diff, mut aa, mut bb, mut ab) = (0.0f64, 0.0f64, 0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        max_abs = max_abs.max((x - y).abs());
        diff += (x - y) * (x - y);
        aa += x * x;
        bb += y * y;
        ab += x * y;
    }
    let (ta, tb) = (top(a, 5), top(b, 5));
    let margin = |row: &[f32], top: &[usize]| f64::from(row[top[0]]) - f64::from(row[top[1]]);
    RowDifference {
        max_abs,
        relative_l2: diff.sqrt() / bb.sqrt(),
        cosine: ab / (aa.sqrt() * bb.sqrt()),
        top5_overlap: ta.iter().filter(|index| tb.contains(index)).count(),
        argmax: [ta[0], tb[0]],
        margins: [margin(a, &ta), margin(b, &tb)],
    }
}

fn violation(limit: Limit, row: &RowDifference) -> Option<String> {
    if !row.max_abs.is_finite() || !row.relative_l2.is_finite() || !row.cosine.is_finite() {
        return Some(format!(
            "nonfinite metrics: max abs {}, relative L2 {}, cosine {}",
            row.max_abs, row.relative_l2, row.cosine
        ));
    }
    match limit {
        Limit::MaxAbs(bound) => {
            (row.max_abs > bound).then(|| format!("max abs {:.3e} > {bound:e}", row.max_abs))
        }
        Limit::Bf16 {
            relative_l2,
            cosine,
            top5_overlap,
        } => (row.relative_l2 > relative_l2
            || row.cosine < cosine
            || row.top5_overlap < top5_overlap)
            .then(|| {
                format!(
                    "relative L2 {:.3e} (limit {relative_l2}), cosine {:.6} (limit {cosine}), \
                     top-5 overlap {} (limit {top5_overlap})",
                    row.relative_l2, row.cosine, row.top5_overlap
                )
            }),
    }
}

fn accept(variable: &'static str, expected: FileClass) {
    let path = match checkpoint(variable) {
        Ok(path) => path,
        Err(skip) => {
            eprintln!("rocm chunk boundaries skipped: {skip}");
            return;
        }
    };
    let class = file_class(&path);
    assert_eq!(class, expected, "{variable} names a file of another class");
    for arithmetic in ARITHMETICS {
        let mut model = open(&path, arithmetic);
        let state = state_bytes(&model);
        let limit = criterion(class, state, arithmetic);
        let passage = model.encode(PASSAGE, false).unwrap();
        assert!(
            passage.len() >= PREFIX + CONTINUATION,
            "the passage has {} tokens",
            passage.len()
        );
        let prefix = &passage[..PREFIX];
        let continuation = &passage[PREFIX..PREFIX + CONTINUATION];
        eprintln!(
            "rocm chunk boundaries: file={path:?} class={class:?} state_bytes={state} \
             arithmetic={arithmetic:?} limit={limit:?} prefix={prefix:?} \
             continuation={continuation:?}"
        );
        let mut runs = Vec::new();
        for schedule in SCHEDULES {
            let prompt = &prefix[..schedule.prompt()];
            let forced: Vec<u32> = prefix[schedule.prompt()..]
                .iter()
                .chain(continuation)
                .copied()
                .collect();
            let predictions = forced.len();
            let scored = run(&mut model, schedule, prompt, &forced, predictions, true);
            assert_eq!(
                scored.invocations,
                schedule.invocations(predictions),
                "{} invocation rows",
                schedule.name()
            );
            assert_eq!(scored.tokens, forced, "{} forced tokens", schedule.name());
            assert_eq!(
                scored.rows.keys().copied().collect::<Vec<_>>(),
                (0..(PREFIX + CONTINUATION - 1) as u64).collect::<Vec<_>>(),
                "{} scored positions",
                schedule.name()
            );
            for (position, row) in &scored.rows {
                if let Some(token) = row.iter().position(|value| !value.is_finite()) {
                    panic!(
                        "{} position {position} token {token}: nonfinite logit {}",
                        schedule.name(),
                        row[token]
                    );
                }
            }
            let tail = &prefix[schedule.prompt()..];
            let greedy = run(
                &mut model,
                schedule,
                prompt,
                tail,
                tail.len() + GREEDY,
                false,
            )
            .tokens[tail.len()..]
                .to_vec();
            eprintln!(
                "rocm chunk boundaries: schedule={} invocations={:?} greedy={greedy:?}",
                schedule.name(),
                scored.invocations
            );
            runs.push((schedule, scored, greedy));
        }
        let mut failures = Vec::new();
        for (index, (a, run_a, greedy_a)) in runs.iter().enumerate() {
            for (b, run_b, greedy_b) in &runs[index + 1..] {
                let pair = format!("{} vs {}", a.name(), b.name());
                let (mut max_abs, mut relative_l2, mut cosine, mut overlap) =
                    (0.0f64, 0.0f64, 1.0f64, 5);
                let mut argmax_equal = 0;
                let mut beyond = 0;
                for (position, row_a) in &run_a.rows {
                    let row = difference(row_a, &run_b.rows[position]);
                    max_abs = max_abs.max(row.max_abs);
                    relative_l2 = relative_l2.max(row.relative_l2);
                    cosine = cosine.min(row.cosine);
                    overlap = overlap.min(row.top5_overlap);
                    if row.argmax[0] == row.argmax[1] {
                        argmax_equal += 1;
                    } else {
                        eprintln!(
                            "rocm chunk boundaries: {pair} position={position} argmax {} / {} \
                             top-two margins {:.4e} / {:.4e}",
                            row.argmax[0], row.argmax[1], row.margins[0], row.margins[1]
                        );
                    }
                    if let Some(reason) = violation(limit, &row) {
                        beyond += 1;
                        failures.push(format!("{pair} position {position}: {reason}"));
                    }
                }
                let greedy_equal = greedy_a
                    .iter()
                    .zip(greedy_b)
                    .take_while(|(x, y)| x == y)
                    .count();
                eprintln!(
                    "rocm chunk boundaries: {pair} rows={} max_abs={max_abs:.4e} \
                     max_rel_l2={relative_l2:.4e} min_cosine={cosine:.7} min_top5={overlap} \
                     argmax_equal={argmax_equal}/{} greedy_prefix_equal={greedy_equal}/{GREEDY} \
                     beyond_limit={beyond}",
                    run_a.rows.len(),
                    run_a.rows.len()
                );
            }
        }
        assert!(
            failures.is_empty(),
            "chunk-boundary scores exceed the declared {class:?} limit {limit:?} under \
             {arithmetic:?} in {} rows:\n{}",
            failures.len(),
            failures.join("\n")
        );
    }
}

#[test]
#[ignore = "requires OI_KIT_INFERENCE_ROCM_F32_CHECKPOINT and a ROCm GPU"]
fn rocm_f32_safetensors_chunk_boundaries_within_declared_limit() {
    accept(
        "OI_KIT_INFERENCE_ROCM_F32_CHECKPOINT",
        FileClass::F32SafeTensors,
    );
}

#[test]
#[ignore = "requires OI_KIT_INFERENCE_ROCM_BF16_CHECKPOINT and a ROCm GPU"]
fn rocm_bf16_safetensors_chunk_boundaries_within_declared_limit() {
    accept(
        "OI_KIT_INFERENCE_ROCM_BF16_CHECKPOINT",
        FileClass::Bf16SafeTensors,
    );
}

#[test]
#[ignore = "requires OI_KIT_INFERENCE_ROCM_GGUF_CHECKPOINT and a ROCm GPU"]
fn rocm_packed_gguf_chunk_boundaries_within_declared_limit() {
    accept(
        "OI_KIT_INFERENCE_ROCM_GGUF_CHECKPOINT",
        FileClass::PackedGguf,
    );
}
