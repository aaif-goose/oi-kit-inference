//! Qwen4 prediction-head score rows on Candle CPU: greedy generation with
//! embedded drafting, every raw `model.logits` row captured.
//!
//! ```text
//! qwen4_prediction_candle TARGET HEAD|- K PROMPT_IDS N OUT
//! ```
//! Loads TARGET fully resident on `cpu:0`. With K > 0 the head (HEAD, a
//! head-only GGUF, or `-` for the head the target embeds) drafts up to K
//! tokens per round; K = 0 generates with the target alone. Generates N
//! greedy tokens through the controlled scheduler and writes every captured
//! record to OUT as a line `role position rows columns` (role `target` or
//! `draft`; the last row predicts generated token `position`, earlier rows
//! are the prompt rows of the prefill) followed by little-endian F32 values. Prints the token IDs, the drafted
//! and committed blocks and the acceptance counts.

use std::io::Write as _;

use oi_kit_inference::api::{
    GenerationControlOptions, ObservedGenerationEvent, TraceLimits, GenerationRequest, GenerationStep, LoadedModel, OutputMode,
    PreparedChatGenerationSettings, PreparedChatInput,
};
use oi_kit_inference::runtime::chat::ChatTemplateRequest;
use oi_kit_inference_core::{
    capture::{
        CaptureLimitPolicy, CaptureLimits, CapturePayload, CapturePlan, CaptureProvenance,
        CaptureSelection, CaptureTransform, CaptureUsage, CAPTURE_SCHEMA_VERSION,
    },
    capture::CapturedStep,
    observation::TensorObservationData,
    speculative::SpeculativeCaptureRole,
    DevicePlan, DraftingPlan, ExecutionPlan, GenerationConfigOverrides,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn logits_plan() -> CapturePlan {
    let usage = CaptureUsage {
        captures: 1 << 20,
        retained_bytes: 64 << 30,
        host_bytes: 64 << 30,
        encoded_bytes: 64 << 30,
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

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 6 {
        return Err("usage: qwen4_prediction_candle TARGET HEAD|- K PROMPT_IDS N OUT".into());
    }
    let (target, head) = (&args[0], (args[1] != "-").then(|| args[1].clone()));
    let draft: usize = args[2].parse()?;
    let prompt: Vec<u32> = args[3]
        .trim()
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()?;
    let tokens: usize = args[4].parse()?;
    let out = &args[5];

    let device = DevicePlan::new("candle", "cpu:0")?;
    let factory = oi_kit_inference::backends::CandleBackendFactory::for_device(&device)?;
    let mut plan = ExecutionPlan::fully_resident(device);
    if draft > 0 {
        plan = plan.with_drafting(DraftingPlan::Embedded {
            max_draft_tokens: draft,
            lookahead: false,
            adaptive_lookahead: false,
        });
        if let Some(head) = &head {
            plan = plan.with_prediction_source(head);
        }
    }
    let started = std::time::Instant::now();
    let mut session =
        LoadedModel::load_execution_plan(&factory, target, &plan, Default::default())?;
    println!(
        "load_seconds={:.3} drafting={}",
        started.elapsed().as_secs_f64(),
        session.drafting().is_enabled()
    );
    let chat = session
        .model_mut()
        .prepare_chat(ChatTemplateRequest::default())?;
    let request = GenerationRequest {
        input: PreparedChatInput::token_ids(&chat, prompt),
        output_mode: OutputMode::Text,
        settings: PreparedChatGenerationSettings {
            overrides: GenerationConfigOverrides {
                do_sample: Some(false),
                max_new_tokens: Some(tokens),
                ..Default::default()
            },
            ..Default::default()
        },
        caller_stop_sequences: &[],
        cancellation: Default::default(),
        control_handle: None,
        on_event: |_| {},
    };
    let options = GenerationControlOptions {
        capture: logits_plan(),
        trace_limits: TraceLimits {
            per_record_bytes: 1 << 34,
            total_bytes: 1 << 36,
        },
        ..Default::default()
    };
    let started = std::time::Instant::now();
    let mut rows: Vec<(SpeculativeCaptureRole, u64, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut keep = |role, position, step: CapturedStep| {
        for record in step.records {
            if let Some(CapturePayload::Tensor(tensor)) = record.payload {
                if let TensorObservationData::F32(values) = tensor.data() {
                    rows.push((role, position, tensor.shape().to_vec(), values.clone()));
                }
            }
        }
    };
    let (mut drafts, mut commits) = (Vec::new(), Vec::new());
    let output = session.with_controlled(request, options, |control| {
        while let Some(step) = control.step()? {
            match step {
                GenerationStep::Ordinary(records) => {
                    for record in records {
                        if let ObservedGenerationEvent::Token {
                            prediction_index,
                            captures: Some(step),
                            ..
                        } = record.generation.event
                        {
                            keep(SpeculativeCaptureRole::Target, prediction_index, step);
                        }
                    }
                }
                GenerationStep::Speculative(step) => {
                    for capture in step.captures {
                        keep(capture.role, capture.position, capture.capture);
                    }
                    if let Some(draft) = &step.drafted {
                        drafts.push(draft.token_ids.clone());
                    }
                    if !step.committed_token_ids.is_empty() {
                        commits.push(step.committed_token_ids.clone());
                    }
                }
            }
        }
        Ok(())
    })?;
    let mut file = std::io::BufWriter::new(std::fs::File::create(out)?);
    let mut summary = Vec::new();
    for (role, position, shape, values) in &rows {
        let columns = *shape.last().ok_or("scalar logits")?;
        let role = match role {
            SpeculativeCaptureRole::Target => "target",
            SpeculativeCaptureRole::Draft => "draft",
        };
        writeln!(file, "{role} {position} {} {columns}", values.len() / columns)?;
        for value in values {
            file.write_all(&value.to_le_bytes())?;
        }
        summary.push(format!("{role}:{position}x{}", values.len() / columns));
    }
    file.flush()?;
    println!("generate_seconds={:.3}", started.elapsed().as_secs_f64());
    println!("ids={:?}", output.token_ids());
    println!("drafts={drafts:?}");
    println!("commits={commits:?}");
    println!("captures={}", summary.join(","));
    if let Some(stats) = &output.stats().drafting {
        println!("accept_lens={:?}", stats.accept_lens());
        println!(
            "draft_tokens={} accepted_tokens={}",
            stats.draft_tokens(),
            stats.accepted_tokens()
        );
    }
    Ok(())
}
