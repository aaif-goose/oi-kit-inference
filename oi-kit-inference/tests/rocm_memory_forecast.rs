//! ROCm memory forecasts used for server admission must have finite upper
//! bounds, admit a request the card runs, and hold for the run they describe.
//!
//! The allocator cache is disabled, so the forecasts carry no cache
//! allowance and the device's peak reservation counts only live and
//! retiring buffers.
//!
//! Run on a GPU with `ROCM_PATH` naming the SDK, for example
//! `OI_KIT_INFERENCE_ROCM_FORECAST_CHECKPOINT=/models/SmolLM2-135M-Instruct
//! cargo test --release -p oi-kit-inference --no-default-features
//! --features rocm --test rocm_memory_forecast -- --ignored`;
//! `OI_KIT_INFERENCE_ROCM_DEVICE` selects the card (`gpu:0` by default).
use oi_kit_inference::api::{
    forecast_model_residency_for_admission, forecast_request_memory_for_admission,
    inspect_execution, GenerationMemoryOptions, LoadedModel, MemoryBytes, MemoryDomain,
    PreparedChatGenerationSettings,
};
use oi_kit_inference::backends::RocmBackendFactory;
use oi_kit_inference_core::{
    preparation::BackendInspection, DevicePlan, ExecutionPlan, GenerationConfigOverrides,
    InputTokenCount, PrefillChunkPolicy, TextGenerationConfig,
};

/// Prompt positions, filled in one unchunked pass so that the largest
/// attention workspace is live at once.
const PROMPT: usize = 1024;
const OUTPUT: usize = 16;

fn finite(label: &str, bytes: &MemoryBytes) -> u64 {
    bytes
        .upper_bytes
        .unwrap_or_else(|| panic!("{label} has no upper bound: {bytes:?}"))
}

#[test]
#[ignore = "needs a ROCm GPU and OI_KIT_INFERENCE_ROCM_FORECAST_CHECKPOINT"]
fn admission_forecasts_are_finite_and_hold() {
    let Ok(path) = std::env::var("OI_KIT_INFERENCE_ROCM_FORECAST_CHECKPOINT") else {
        eprintln!("OI_KIT_INFERENCE_ROCM_FORECAST_CHECKPOINT is not set; skipped");
        return;
    };
    let device = std::env::var("OI_KIT_INFERENCE_ROCM_DEVICE").unwrap_or_else(|_| "gpu:0".into());
    let device = DevicePlan::new("rocm", device).unwrap();
    let factory = RocmBackendFactory::for_device(&device).unwrap();
    factory.set_allocator_cache_limit(0).unwrap();
    let observer = factory.open().unwrap();
    let peak = || observer.device().memory_stats().peak_reserved_bytes as u64;
    let plan = ExecutionPlan::fully_resident(device.clone());
    // Dropped buffers wait in the allocator's retiring queue up to its limit
    // before allocations block, so every forecast must allow for them.
    let retiring = observer
        .device()
        .allocator_policy()
        .retiring_limit
        .expect("a bounded retiring queue") as u64;
    let allowance = |label: &str, bytes: &MemoryBytes| {
        let upper = finite(label, bytes);
        assert!(
            upper >= retiring,
            "{label} {upper} does not cover the {retiring} retiring bytes"
        );
    };

    // The cold model forecast the server charges before loading a worker's model.
    let inspection = inspect_execution(&factory, &path, &plan, None).unwrap();
    let options =
        GenerationMemoryOptions::for_backend_device(&factory, InputTokenCount::text(1), &device)
            .unwrap();
    allowance("cold allocator allowance", &options.backend_overhead);
    let residency = forecast_model_residency_for_admission(&inspection, &options).unwrap();
    assert!(!residency.is_empty());
    let mut loading_device = None;
    for pool in &residency {
        let loading = finite(&format!("{:?} loading", pool.domain), &pool.loading);
        finite(&format!("{:?} idle", pool.domain), &pool.idle);
        if matches!(pool.domain, MemoryDomain::Device(_)) {
            loading_device = Some(loading);
        }
    }
    let loading_device = loading_device.expect("a device pool");

    let (mut model, _) = LoadedModel::load_execution_plan(&factory, &path, &plan, None)
        .unwrap()
        .into_parts();
    model.synchronize().unwrap();
    let loaded = peak();
    assert!(
        loaded <= loading_device,
        "loading reserved at most {loaded} device bytes, above the forecast {loading_device}"
    );

    // The per-request forecast the server charges before each generation.
    let settings = PreparedChatGenerationSettings {
        overrides: GenerationConfigOverrides {
            temperature: Some(0.0),
            max_new_tokens: Some(OUTPUT),
            ..Default::default()
        },
        prefill: PrefillChunkPolicy::Unchunked,
        ..Default::default()
    };
    let prompt = vec![1u32; PROMPT];
    let forecast = model
        .forecast_token_ids(&prompt, settings, &Default::default())
        .unwrap();
    for pool in &forecast.request.domains {
        if matches!(pool.domain, MemoryDomain::Device(_)) {
            allowance("loaded allocator allowance", &pool.backend_overhead);
        }
    }
    let mut request_device = None;
    for (domain, peak) in forecast_request_memory_for_admission(&forecast).unwrap() {
        let upper = finite(&format!("{domain:?} request"), &peak);
        if matches!(domain, MemoryDomain::Device(_)) {
            request_device = Some(upper);
        }
    }
    let request_device = request_device.expect("a device pool");
    let available = forecast
        .request
        .domains
        .iter()
        .find(|pool| matches!(pool.domain, MemoryDomain::Device(_)))
        .and_then(|pool| pool.budget.available_bytes)
        .expect("observed device headroom");
    assert!(
        request_device <= available,
        "the request forecast {request_device} exceeds the {available} available device bytes"
    );

    let config = model.resolve_generation_config(settings.overrides).unwrap();
    let config = TextGenerationConfig::new(config).with_prefill_chunk_policy(settings.prefill);
    let mut tokens = model.generate_tokens(prompt, config).unwrap();
    for token in tokens.by_ref() {
        token.unwrap();
    }
    tokens.synchronize().unwrap();
    drop(tokens);
    let generated = peak();
    eprintln!(
        "device bytes: loading forecast {loading_device}, peak reserved after loading {loaded}; \
         request forecast {request_device} of {available} available, peak reserved after \
         generation {generated}"
    );
    assert!(
        generated == loaded || generated <= request_device,
        "generation reserved at most {generated} device bytes, above the forecast {request_device}"
    );
}
