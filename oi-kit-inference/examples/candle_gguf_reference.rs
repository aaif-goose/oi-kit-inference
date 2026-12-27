//! Compare Candle prefill and cached decode to checkpoint reference rows.
use anyhow::{ensure, Context, Result};
use clap::Parser;
use oi_kit_inference_backend_candle::{CandleBackendFactory, CandleContext, CandleTensor};
use oi_kit_inference_core::{
    BackendFailure, DevicePlan, ExecutionPlan, InputModality, PreparedInputPart,
    PreparedInputPayload, MODEL_LOGITS_OBSERVATION_PATH,
};
use oi_kit_inference_evaluation::compare_checkpoint_logit_rows;
use oi_kit_inference_nn::Tensor;
use oi_kit_inference_runtime::text_session_driver::{
    PreparedTextDriver, PreparedTextPrompt, TextPromptView,
};
use oi_kit_inference_runtime::ActivationObserver;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    checkpoint: PathBuf,
    #[arg(long, default_value = "cpu:0")]
    device: String,
    /// Limit each prefill invocation when only the last prompt row is scored.
    #[arg(long, conflicts_with = "all_prefill")]
    prefill_chunk_tokens: Option<std::num::NonZeroUsize>,
    /// Reference scores with the runner's adjacent JSON token manifest.
    reference: PathBuf,
    /// Compare every prompt position to a reference exported with --all-prefill.
    #[arg(long)]
    all_prefill: bool,
}

#[derive(Deserialize)]
struct Report {
    input: Input,
    output: Output,
}
#[derive(Deserialize)]
struct Input {
    token_ids: Vec<i32>,
}
#[derive(Deserialize)]
struct Output {
    fed_token_ids: Vec<i32>,
    greedy_token_ids: Vec<usize>,
}

#[derive(Default)]
struct PrefillLogits(Option<CandleTensor>);

impl ActivationObserver<CandleTensor, BackendFailure> for PrefillLogits {
    fn wants_tensor(&self, path: &str) -> bool {
        path == MODEL_LOGITS_OBSERVATION_PATH
    }

    fn observe(&mut self, path: &str, value: &CandleTensor) -> Result<(), BackendFailure> {
        if self.wants_tensor(path) {
            self.0 = Some(value.clone());
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let report: Report =
        serde_json::from_slice(&std::fs::read(args.reference.with_extension("json"))?)?;
    let data = std::fs::read(&args.reference)?;
    let reference = SafeTensors::deserialize(&data)?;
    let prompt = &report.input.token_ids;
    let decode = &report.output.fed_token_ids;
    ensure!(
        !prompt.is_empty()
            && decode.len() >= 3
            && report.output.greedy_token_ids.len() == decode.len() + 1,
        "incomplete reference"
    );
    let device = DevicePlan::new("candle", &args.device)?;
    let factory = CandleBackendFactory::for_device(&device)?;
    let plan = ExecutionPlan::fully_resident(device);
    let inspection =
        oi_kit_inference_architectures::configuration::inspect_artifact(args.checkpoint)?;
    let selected =
        oi_kit_inference_core::select_execution_plan_target(&factory, &plan, inspection, None)?;
    let mut runtime =
        oi_kit_inference_core::realize_execution_plan_target(&factory, &plan, selected)?
            .install::<PreparedTextDriver<CandleContext, CandleContext>>()?;
    let tokens =
        CandleTensor::from_i32_slice(prompt, &[1, prompt.len().try_into()?], runtime.backend())?;
    let parts = [PreparedInputPart::new_with_extents(
        InputModality::Text,
        PreparedInputPayload::TokenIds(tokens),
        [],
        [],
    )?];
    let mut input = PreparedTextPrompt::from(TextPromptView::new(&parts));
    if let Some(limit) = args.prefill_chunk_tokens {
        use oi_kit_inference_core::backend::TextOperationDriver;
        type Driver = PreparedTextDriver<CandleContext, CandleContext>;
        let (backend, session) = runtime.parts_mut();
        <Driver as TextOperationDriver<CandleContext>>::text_prefill_chunking_support(session)
            .map_err(anyhow::Error::msg)?;
        let config = oi_kit_inference_core::TextGenerationConfig::new(
            oi_kit_inference_core::resolve_generation_config(None, Default::default())?,
        )
        .with_prefill_chunk_policy(oi_kit_inference_core::PrefillChunkPolicy::Bounded(limit));
        let mut state = session.start_text_generation(backend, config)?;
        while Driver::prefill_text_prefix(&mut runtime, &mut input, limit, &mut state)? {}
    }
    let mut output = if args.all_prefill {
        let (backend, session) = runtime.parts_mut();
        let mut logits = PrefillLogits::default();
        session
            .advance_observed_prefill(backend, Ok(input), None, &mut logits)?
            .wait()?;
        logits.0
    } else {
        runtime.prefill(input)?.wait()?.into_scores()
    };
    let mut passed = true;
    for (step, &expected_id) in report.output.greedy_token_ids.iter().enumerate() {
        let expected = reference.tensor(if step == 0 {
            "prefill.logits"
        } else {
            "decode.logits"
        })?;
        let [rows, vocab] = *expected.shape() else {
            anyhow::bail!("expected a matrix of reference scores")
        };
        ensure!(vocab > 0 && expected.dtype() == Dtype::F32);
        let logits = output.take().context("missing score output")?;
        let actual = logits.to_f32_vec(runtime.backend())?;
        let reference_row = if step == 0 {
            ensure!(rows == 1 || rows == prompt.len());
            ensure!(actual.len() == vocab || actual.len() == prompt.len() * vocab);
            rows - 1
        } else {
            ensure!(rows == decode.len() && actual.len() == vocab);
            step - 1
        };
        let row = &actual[actual.len() - vocab..];
        let id = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .unwrap()
            .0;
        let compared_rows = if step == 0 && args.all_prefill {
            ensure!(
                rows == prompt.len() && actual.len() == rows * vocab,
                "full prefill scores are required from both engines"
            );
            rows
        } else {
            1
        };
        let end = (reference_row + 1) * vocab;
        let values = compared_rows * vocab;
        let scores = expected.data()[(end - values) * 4..end * 4]
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        let parity = compare_checkpoint_logit_rows(
            actual[actual.len() - values..].to_vec(),
            scores,
            compared_rows,
            vocab,
        )?;
        println!(
            "step {step} greedy {id} {}",
            serde_json::to_string(&parity)?
        );
        passed &= parity.passed && expected_id == id;
        if let Some(token) = decode.get(step) {
            let input = CandleTensor::from_i32_slice(&[*token], &[1, 1], runtime.backend())?;
            output = runtime.decode(input)?.wait()?.into_scores();
        }
    }
    ensure!(passed, "reference scores or greedy tokens differ");
    Ok(())
}
