//! Export bounded target and draft logits for independent checkpoint acceptance.
use anyhow::{ensure, Context};
use oi_kit_inference::{api::*, runtime::chat::ChatTemplateRequest};
use oi_kit_inference_backend_mlx::MlxBackendFactory;
use oi_kit_inference_core::{
    capture::*, DevicePlan, DraftingPlan, ExecutionPlan, GenerationConfigOverrides,
};
use std::{path::PathBuf, time::Duration};

fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        (3..=4).contains(&args.len()),
        "usage: embedded_prediction_probe CHECKPOINT INPUT_IDS_CSV NEW_OUTPUT_DIRECTORY [EXECUTION_PLAN_JSON]"
    );
    let ids = args[1]
        .split(',')
        .map(str::parse::<u32>)
        .collect::<Result<Vec<_>, _>>()?;
    ensure!(!ids.is_empty(), "expected prompt token IDs");
    let plan = if let Some(file) = args.get(3) {
        serde_json::from_slice(&std::fs::read(file)?)?
    } else {
        ExecutionPlan::fully_resident(DevicePlan::new("mlx", "metal:0")?)
    };
    let plan = if matches!(plan.drafting(), DraftingPlan::External { .. }) {
        plan
    } else {
        plan.with_drafting(DraftingPlan::Embedded {
            max_draft_tokens: 1,
            lookahead: false,
            adaptive_lookahead: false,
        })
    };
    let mut directory = PathBuf::from(&args[2]);
    let mut factory = MlxBackendFactory::default();
    let topology = *plan.topology();
    let parallel = if topology.world_size() > 1 {
        let rank = std::env::var("MLX_RANK")
            .context("distributed execution requires MLX_RANK")?
            .parse()?;
        directory.push(format!("rank-{rank}"));
        factory = factory.with_world_backend("ring".parse()?);
        Some(oi_kit_inference_runtime::ParallelLoadRequest::new(
            oi_kit_inference_core::ParallelRankTopology::new(topology, rank)?,
            oi_kit_inference_runtime::PipelineWireContract::new(
                oi_kit_inference_core::communication::PipelineActivationDtype::Float32,
            ),
            1,
            i32::try_from(ids.len())?
                .checked_add(5)
                .context("prompt length overflow")?,
            oi_kit_inference_core::communication::CommunicationCompletionPolicy::new(
                Duration::from_secs(30),
                oi_kit_inference_core::CompletionCancellationMode::QuarantineUntilComplete,
            )?,
        )?)
    } else {
        None
    };
    if let Some(parent) = directory.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::create_dir(&directory)?;
    let mut loaded = LoadedModel::load_execution_plan(&factory, &args[0], &plan, parallel)?;
    let generation = loaded.drafting_options()?.context("drafting options")?;
    let (model, drafting) = loaded.parts_mut();
    let chat = model.prepare_chat(ChatTemplateRequest {
        messages: vec![serde_json::json!({"role":"user","content":"checkpoint acceptance"})],
        add_generation_prompt: true,
        ..Default::default()
    })?;
    let settings = PreparedChatGenerationSettings {
        decoding_mode: Some(
            oi_kit_inference_core::decoding::DecodingMode::SelfSpeculation(generation),
        ),
        overrides: GenerationConfigOverrides {
            max_new_tokens: Some(9),
            temperature: Some(0.0),
            repetition_penalty: Some(1.0),
            ..Default::default()
        },
        ..Default::default()
    };
    let usage = CaptureUsage {
        captures: 32,
        retained_bytes: 64 << 20,
        host_bytes: 64 << 20,
        encoded_bytes: 128 << 20,
    };
    let capture = model.prepare_speculative_capture(
        settings,
        CapturePlan {
            schema_version: CAPTURE_SCHEMA_VERSION,
            provenance: CaptureProvenance::ContentExact,
            selections: vec![CaptureSelection {
                id: "raw".into(),
                path: oi_kit_inference_core::MODEL_LOGITS_OBSERVATION_PATH.into(),
                schedule: Default::default(),
                slices: vec![],
                transform: CaptureTransform::FullTensor,
            }],
            limits: CaptureLimits {
                per_step: usage,
                cumulative: CaptureUsage {
                    retained_bytes: 1 << 30,
                    host_bytes: 256 << 20,
                    encoded_bytes: 512 << 20,
                    ..usage
                },
                physical_native_bytes: None,
                on_limit: CaptureLimitPolicy::Fail,
            },
        },
    )?;
    let mut captures = Vec::new();
    let output = model
        .drafting_session(drafting.as_speculative_draft().context("draft")?, None)
        .with_controlled(
            GenerationRequest {
                input: PreparedChatInput::token_ids(&chat, ids.clone()),
                output_mode: OutputMode::Text,
                control_handle: None,
                settings,
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                on_event: |_| {},
            },
            GenerationControlOptions {
                speculative_capture: Some(capture),
                trace_limits: TraceLimits {
                    per_record_bytes: 32 << 20,
                    total_bytes: 256 << 20,
                },
                ..Default::default()
            },
            |session| {
                let session = session.speculative().expect("speculation selected");
                while let Some(step) = session.step()? {
                    captures.extend(step.captures);
                }
                Ok(())
            },
        )?;
    let mut metadata = Vec::new();
    for capture in captures {
        let record = capture
            .capture
            .records
            .first()
            .context("missing prediction capture")?;
        let Some(CapturePayload::Tensor(tensor)) = &record.payload else {
            anyhow::bail!("missing raw logits");
        };
        let oi_kit_inference_core::TensorObservationData::F32(values) = tensor.data() else {
            anyhow::bail!("expected F32 logits");
        };
        let file = format!("row-{}.f32", metadata.len());
        let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(directory.join(&file), bytes)?;
        metadata.push(
            serde_json::json!({"role":capture.role, "position":capture.position, "file":file}),
        );
    }
    std::fs::write(
        directory.join("predictions.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "prompt_ids":ids, "committed_ids":output.token_ids(), "rows":metadata,
        }))?,
    )?;
    Ok(())
}
