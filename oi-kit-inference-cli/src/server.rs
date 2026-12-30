//! OpenAI-compatible text chat over local checkpoints.
mod admission;
mod catalog;
mod response_format;
mod tools;

use self::admission::{Admission, AdmissionError, ResidentLease};
use super::ResolvedModel;
use super::{
    discover_devices, resolve_device, AutomaticCliOverrides, CliBackend, FinishReason,
    GenerationCancellationToken, GenerationConfigOverrides, GenerationRequest, LoadedModel,
    PlanningArgs, PreparedChatGenerationSettings, PreparedChatInput, SemanticEvent,
};
use anyhow::{Context, Result};
use axum::{
    extract::{rejection::JsonRejection, Path, State},
    http::StatusCode,
    response::{sse::Event, IntoResponse, Response, Sse},
    routing::{get, post},
    Json, Router,
};
use futures_util::{stream, StreamExt};
use oi_kit_inference::{
    api::{
        forecast_model_residency_for_admission, forecast_request_memory_for_admission,
        BackendInspection, GenerationForecastError, GenerationForecastOptions,
        GenerationMemoryOptions, GenerationOutput, MemoryAdmissionCapacity, MemoryFit,
        PlannedModel, PrefillChunkPolicy, PreparedChatError, SpeculativeForecastSession,
    },
    runtime::speculative::SpeculativeBatchBackend,
};
use oi_kit_inference_core::{
    AutomaticModelPlanning, AutomaticPlanningBackend, HardwareMemorySemantics, RealizedDrafting,
};
use oi_kit_inference_core::{AutomaticPromptCacheSession, GenerationError, TextExecutionSession};
use oi_kit_inference_runtime::speculative::autoregressive::SpeculativeGenerationBackend;
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::{
    collections::BTreeMap,
    net::SocketAddr,
    num::NonZeroUsize,
    sync::{
        mpsc::{sync_channel, RecvTimeoutError, SyncSender, TrySendError},
        Arc, Mutex,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::mpsc;

#[derive(Debug, clap::Args)]
pub(super) struct Args {
    #[command(flatten)]
    planning: PlanningArgs,
    /// Model identifier advertised to clients (defaults to --model).
    #[arg(long, requires = "model")]
    served_model_name: Option<String>,
    /// Override the per-model automatic prompt cache budget in bytes. Zero disables reuse.
    #[arg(long)]
    prompt_cache_bytes: Option<u64>,
    /// Maximum number of independent inference workers.
    #[arg(long, default_value = "2")]
    workers: NonZeroUsize,
    /// Optional modeled memory ceiling in bytes per physical pool.
    #[arg(long)]
    memory_budget_bytes: Option<u64>,
    /// Headroom to leave unreserved in each physical pool, in bytes.
    #[arg(long, default_value_t = 256 << 20)]
    memory_reserve_bytes: u64,
    /// Maximum completion tokens allowed per request, also used when omitted.
    #[arg(long, default_value = "1024")]
    max_completion_tokens: NonZeroUsize,
    /// Maximum tokens per eligible target-only prefill pass. Omit for automatic sizing.
    /// Zero removes the caller's limit and disables all prompt-cache reuse.
    #[arg(long, value_name = "TOKENS")]
    prefill_chunk_size: Option<usize>,
    /// Log per-generation token rates, prompt cache usage, and memory to stderr.
    #[arg(short, long)]
    verbose: bool,
    /// Address and port for the unauthenticated HTTP listener.
    #[arg(long, default_value = "127.0.0.1:8000")]
    listen: SocketAddr,
}

const FALLBACK_CACHE_BYTES: u64 = 256 << 20;

fn prompt_cache_budget(
    factory: &impl AutomaticPlanningBackend<
        oi_kit_inference_architectures::processor_plan::ArtifactArchitecturePlan,
        Inspection = super::TextArtifactInspection,
    >,
    plan: &super::ExecutionPlan,
    report: Option<&super::ExecutionPlanReport>,
    inspection: &super::TextArtifactInspection,
    requested: Option<u64>,
) -> (u64, &'static str) {
    if let Some(bytes) = requested {
        return (bytes, "explicit override");
    }
    let Some(report) = report else {
        return (FALLBACK_CACHE_BYTES, "manual planning");
    };
    let hardware = &report.hardware;
    let host = hardware.available_memory_bytes.value().copied();
    let device = super::selected_device_available_memory(hardware, plan.device());
    let speculative = plan.drafting().max_draft_tokens().is_some();
    let draft_device = match plan.drafting() {
        super::DraftingPlan::External { placement, .. } => super::selected_device_available_memory(
            hardware,
            placement.execution_device(plan.device()),
        ),
        _ => None,
    };
    let available =
        if speculative || hardware.physical_memory_semantics == HardwareMemorySemantics::Unified {
            host.into_iter().chain(device).chain(draft_device).min()
        } else {
            host
        };
    let Some(available) = available else {
        return (FALLBACK_CACHE_BYTES, "available memory unknown");
    };
    let budget = super::automatic_budget(Some(available), 0);
    let peaks = factory
        .model_facts(Some(plan))
        .ok()
        .and_then(|facts| facts.memory_peaks(inspection, plan, hardware, Default::default()));
    let Some(peaks) = peaks else {
        return (
            FALLBACK_CACHE_BYTES.min(budget / 4),
            "model memory forecast unavailable",
        );
    };
    // Ordinary snapshots reside in host RAM. Speculative snapshots retain native
    // state, so their ceiling must also fit the selected execution placement.
    let pool = peaks.separate_host.unwrap_or(peaks.execution);
    let required = |range: oi_kit_inference_core::PlanningMemoryRange| {
        range.upper_bytes.unwrap_or(range.lower_bytes)
    };
    let peak = |pool: oi_kit_inference_core::PlanningPoolPeaks| {
        required(pool.loading).max(required(pool.generation))
    };
    let peak = if speculative {
        peak(pool).max(peak(peaks.execution))
    } else {
        peak(pool)
    };
    // Keep room for longer requests, uncertain native workspace and other applications.
    (budget.saturating_sub(peak) / 4, "automatic memory headroom")
}

pub(super) fn run(args: Args, overrides: AutomaticCliOverrides) -> Result<()> {
    let mut planning = args.planning;
    let prefill = super::prefill_chunk_policy(args.prefill_chunk_size, 0);
    if planning.no_auto {
        planning.auto = None;
    }
    planning.validate()?;
    let trial_plan = planning
        .auto_trial_plan
        .as_deref()
        .map(super::read_trial_plan)
        .transpose()?;
    let preload = planning.common.model.is_some();
    let (models, draft) = if let Some(spec) = &planning.common.model {
        let (target, draft) = super::resolve_model_pair(
            spec,
            planning.draft_model.as_deref(),
            planning.common.revision.as_deref(),
        )?;
        let name = args.served_model_name.unwrap_or_else(|| spec.clone());
        anyhow::ensure!(!name.is_empty(), "served model name must be nonempty");
        (BTreeMap::from([(name, target)]), draft)
    } else {
        let draft = planning
            .draft_model
            .as_deref()
            .map(|spec| super::resolve_model(spec, None, super::CachedGgufRole::SpeculativeDraft))
            .transpose()?;
        (catalog::cached_models()?, draft)
    };
    // Each factory produces a distinct native session type.
    macro_rules! load_and_serve {
        ($factory:expr) => {{
            let factory = $factory;
            let devices = discover_devices(&factory)?;
            let device = if trial_plan.is_some() && planning.common.device.is_none() {
                None
            } else {
                Some(resolve_device(&devices, planning.common.device)?)
            };
            let plan_cache = Mutex::new(());
            let select = |model: &ResolvedModel| {
                // Automatic planning can update the caller's plan-cache file.
                let _cache = planning
                    .auto_cache
                    .as_ref()
                    .map(|_| plan_cache.lock().expect("server plan cache"));
                if let Some(draft) = &draft {
                    super::validate_artifact_pair(model, draft, planning.require_same_revision)?;
                }
                let Some(mut selected) = super::select_text_plan(
                    &factory,
                    &mut planning.clone(),
                    &overrides,
                    model,
                    draft.as_ref().map(|draft| draft.path.as_path()),
                    &devices,
                    super::TextPlanOptions {
                        device: device.as_ref(),
                        trial_plan: trial_plan.clone(),
                        benchmark_prompt: None,
                        allow_sidecar: true,
                        device_budget_limit: None,
                    },
                )?
                else {
                    return Ok::<_, anyhow::Error>(None);
                };
                let inspection = match selected.inspection.take() {
                    Some(inspection) => inspection,
                    None => oi_kit_inference_architectures::configuration::inspect_artifact(
                        &model.path,
                    )?,
                };
                let budget = if prefill == PrefillChunkPolicy::Unchunked {
                    (0, "disabled by --prefill-chunk-size 0")
                } else {
                    prompt_cache_budget(
                        &factory,
                        &selected.execution_plan,
                        selected.automatic_report.as_ref(),
                        &inspection,
                        args.prompt_cache_bytes,
                    )
                };
                Ok(Some((selected, inspection, budget)))
            };
            if planning.auto != Some(super::AutoMode::Plan) {
                planning.common.initialize_allocator_cache(&factory)?;
            }
            if matches!(
                planning.auto,
                Some(super::AutoMode::Plan | super::AutoMode::Benchmark)
            ) {
                for (id, path) in &models {
                    eprintln!("Planning {id}");
                    if let Some((selected, _, (bytes, reason))) = select(path)? {
                        let mut report = serde_json::to_value(selected.automatic_report)?;
                        report["prompt_cache_bytes"] = json!(bytes);
                        report["prompt_cache_budget_reason"] = json!(reason);
                        serde_json::to_writer_pretty(std::io::stdout().lock(), &report)?;
                        println!();
                    }
                }
                return Ok(());
            }
            let hardware = oi_kit_inference_core::BackendHardware::discover_hardware(&factory)?;
            let admission = Admission::new(
                MemoryAdmissionCapacity::for_backend(&hardware, &factory)?,
                args.memory_budget_bytes,
                args.memory_reserve_bytes,
            );
            let load = |model: &ResolvedModel, worker| {
                let path = &model.path;
                let (selected, inspection, (bytes, reason)) = select(model)
                    .map_err(ApiError::internal)?
                    .ok_or_else(|| ApiError::internal("planning did not select a serving plan"))?;
                let plan = selected.execution_plan;
                let speculative = !matches!(plan.drafting(), super::DraftingPlan::Disabled);
                let mut selected_model = selected.selected_sidecar;
                let peaks = if matches!(plan.drafting(), super::DraftingPlan::External { .. }) {
                    if selected_model.is_none() {
                        let prepared = oi_kit_inference::api::PreparedTextModel::from_artifact(
                            inspection.clone(),
                            Default::default(),
                        )
                        .map_err(ApiError::internal)?;
                        selected_model = Some(
                            prepared
                                .select_execution_plan(&factory, &plan, Default::default())
                                .map_err(ApiError::internal)?,
                        );
                    }
                    selected_model
                        .as_ref()
                        .expect("external draft selection retained")
                        .forecast_residency_for_admission(admission.capacity())
                        .map_err(ApiError::internal)?
                } else {
                    let cold =
                        oi_kit_inference::api::inspect_execution(&factory, path, &plan, None)
                            .map_err(ApiError::internal)?;
                    let mut options = GenerationMemoryOptions::for_backend_device(
                        &factory,
                        oi_kit_inference_core::InputTokenCount::text(1),
                        plan.device(),
                    )
                    .map_err(ApiError::internal)?;
                    if let Some(overhead) = admission.backend_overhead_override() {
                        options.backend_overhead = overhead;
                    }
                    forecast_model_residency_for_admission(&cold, &options)
                        .map_err(ApiError::internal)?
                };
                let reserve = |demand| admission.prompt_cache(demand, bytes, speculative);
                let loading = reserve(
                    admission.demand(peaks.iter().map(|pool| (&pool.domain, &pool.loading))),
                );
                let idle =
                    reserve(admission.demand(peaks.iter().map(|pool| (&pool.domain, &pool.idle))));
                let mut lease = admission.load(worker, loading, idle)?;
                eprintln!(
                    "{}: worker {worker} prompt cache budget {bytes} bytes ({reason})",
                    path.display()
                );
                let ordinary = || {
                    LoadedModel::load_inspected_execution_plan(
                        &factory,
                        inspection.clone(),
                        &plan,
                        Default::default(),
                    )
                };
                let mut session = if let Some(selected_model) = selected_model {
                    selected_model.load().map_err(ApiError::internal)?
                } else if bytes > 0 && !speculative {
                    use oi_kit_inference::api::{LoadedModelLoadError, PlannedModelLoadError};
                    match LoadedModel::load_inspected_execution_plan_with_prompt_cache(
                        &factory,
                        inspection.clone(),
                        &plan,
                        Default::default(),
                        Arc::new(oi_kit_inference::api::MemoryPromptCacheStore::multi_entry(
                            bytes,
                        )),
                    ) {
                        Ok(session) => session,
                        Err(
                            error @ (PlannedModelLoadError::PromptCache(_)
                            | PlannedModelLoadError::Loading(LoadedModelLoadError::Load(
                                oi_kit_inference_core::ModelLoadError::Selection(_)
                                | oi_kit_inference_core::ModelLoadError::SessionCapability(_),
                            ))
                            | PlannedModelLoadError::Planning(
                                oi_kit_inference_core::AutomaticPlanningError::Unsupported {
                                    ..
                                },
                            )),
                        ) => {
                            eprintln!("Loading {} without prompt caching: {error}", path.display());
                            ordinary().map_err(ApiError::internal)?
                        }
                        Err(error) => return Err(ApiError::internal(error)),
                    }
                } else {
                    ordinary().map_err(ApiError::internal)?
                };
                if speculative {
                    session.set_speculative_prompt_cache_bytes(bytes);
                }
                session.model().synchronize().map_err(ApiError::internal)?;
                lease.settle();
                if !session.model().has_chat_template() {
                    return Err(ApiError::invalid(
                        "chat completions require a model with a chat template",
                    ));
                }
                Ok(ResidentModel {
                    session,
                    lease,
                    prompt_cache_bytes: bytes,
                    speculative,
                })
            };
            serve(
                models,
                preload,
                args.listen,
                &planning.common,
                args.verbose.then_some(&factory),
                ServerMemory {
                    admission: &admission,
                    prefill,
                    workers: args.workers,
                    max_completion_tokens: args.max_completion_tokens,
                },
                load,
            )
        }};
    }
    match planning
        .backend
        .unwrap_or_else(CliBackend::default_available)
    {
        #[cfg(feature = "mlx")]
        CliBackend::Mlx => {
            load_and_serve!(oi_kit_inference::backends::MlxBackendFactory::default())
        }
        #[cfg(not(feature = "mlx"))]
        CliBackend::Mlx => anyhow::bail!("this build does not enable the MLX backend"),
        #[cfg(feature = "candle")]
        CliBackend::Candle => load_and_serve!(
            oi_kit_inference::backends::CandleBackendFactory::for_device(&match (
                &trial_plan,
                planning.common.device
            ) {
                (Some(plan), None) => plan.device().clone(),
                (_, requested) => super::candle_device(requested)?,
            })?
        ),
        #[cfg(not(feature = "candle"))]
        CliBackend::Candle => anyhow::bail!("this build does not enable the Candle backend"),
        #[cfg(feature = "rocm")]
        CliBackend::Rocm => {
            load_and_serve!(oi_kit_inference::backends::RocmBackendFactory::for_device(
                &match (&trial_plan, planning.common.device) {
                    (Some(plan), None) => plan.device().clone(),
                    (_, requested) => super::rocm_device(requested)?,
                }
            )?)
        }
        #[cfg(not(feature = "rocm"))]
        CliBackend::Rocm => anyhow::bail!("this build does not enable the ROCm backend"),
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Stop {
    One(String),
    Many(Vec<String>),
}
impl Stop {
    fn sequences(&self) -> &[String] {
        match self {
            Self::One(stop) => std::slice::from_ref(stop),
            Self::Many(stops) => stops,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Chat {
    model: String,
    messages: Vec<tools::Message>,
    #[serde(default)]
    tools: Vec<tools::Function<tools::Definition>>,
    tool_choice: Option<tools::Choice>,
    response_format: Option<response_format::ResponseFormat>,
    parallel_tool_calls: Option<bool>,
    #[serde(alias = "max_tokens")]
    max_completion_tokens: Option<usize>,
    store: Option<bool>,
    reasoning_effort: Option<String>,
    frequency_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    seed: Option<u64>,
    stop: Option<Stop>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    n: Option<usize>,
}

type Reply = Result<Value, ApiError>;
struct Job {
    artifact: ResolvedModel,
    chat: Chat,
    reply: mpsc::Sender<Reply>,
    cancellation: GenerationCancellationToken,
}

#[derive(Debug)]
struct ApiError(StatusCode, &'static str, String);

impl From<AdmissionError> for ApiError {
    fn from(error: AdmissionError) -> Self {
        match error {
            AdmissionError::TooLarge => Self::invalid(error),
            AdmissionError::Busy => Self(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                error.to_string(),
            ),
            AdmissionError::Unknown | AdmissionError::Fenced => Self(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                error.to_string(),
            ),
        }
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.2)
    }
}

impl std::error::Error for ApiError {}
impl ApiError {
    fn unknown_model() -> Self {
        Self(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "Unknown model".into(),
        )
    }
    fn invalid(message: impl ToString) -> Self {
        Self(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            message.to_string(),
        )
    }
    fn internal(error: impl std::fmt::Display) -> Self {
        eprintln!("chat completion failed: {error}");
        Self(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "Chat completion failed".into(),
        )
    }
    fn body(&self) -> Value {
        json!({"error":{"type":self.1,"message":self.2,"param":null,"code":null}})
    }
}
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(self.body())).into_response()
    }
}

#[derive(Clone)]
struct Server {
    models: Arc<BTreeMap<String, ResolvedModel>>,
    created: u64,
    jobs: SyncSender<Job>,
}

fn timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn model_object(id: &str, created: u64) -> Value {
    json!({"id":id, "object":"model", "created":created, "owned_by":"local"})
}

async fn list_models(State(server): State<Server>) -> Json<Value> {
    let data: Vec<_> = server
        .models
        .keys()
        .map(|id| model_object(id, server.created))
        .collect();
    Json(json!({"object":"list","data":data}))
}

async fn retrieve_model(
    State(server): State<Server>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let (id, _) = server
        .models
        .get_key_value(&id)
        .ok_or_else(ApiError::unknown_model)?;
    Ok(Json(model_object(id, server.created)))
}

struct CancelOnDrop(GenerationCancellationToken);
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

async fn completion(
    State(server): State<Server>,
    body: Result<Json<Chat>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(chat) =
        body.map_err(|e| ApiError(e.status(), "invalid_request_error", e.body_text()))?;
    let Some(artifact) = server.models.get(&chat.model) else {
        return Err(ApiError::unknown_model());
    };
    if chat.store == Some(true) {
        return Err(ApiError::invalid(
            "Stored chat completions are unavailable; use store: false",
        ));
    }
    for (name, value) in [
        ("frequency_penalty", chat.frequency_penalty),
        ("presence_penalty", chat.presence_penalty),
    ] {
        if value.is_some_and(|p| !(-2.0..=2.0).contains(&p)) {
            return Err(ApiError::invalid(format!(
                "{name} must be between -2 and 2"
            )));
        }
    }
    if chat.messages.is_empty() {
        return Err(ApiError::invalid(
            "messages must contain at least one message",
        ));
    }
    if chat.n.is_some_and(|n| n != 1) {
        return Err(ApiError::invalid("Only one choice is supported"));
    }
    if chat.max_completion_tokens == Some(0)
        || chat.temperature.is_some_and(|t| !(0.0..=2.0).contains(&t))
        || chat.top_p.is_some_and(|p| !(0.0 < p && p <= 1.0))
    {
        return Err(ApiError::invalid(
            "Expected positive max_completion_tokens, temperature in [0,2] and top_p in (0,1]",
        ));
    }
    if let Some(stop) = &chat.stop {
        let sequences = stop.sequences();
        if !(1..=4).contains(&sequences.len()) || sequences.iter().any(String::is_empty) {
            return Err(ApiError::invalid(
                "stop requires one to four nonempty strings",
            ));
        }
    }
    let streaming = chat.stream == Some(true);
    if chat.stream_options.is_some() && !streaming {
        return Err(ApiError::invalid("stream_options requires stream: true"));
    }
    let (reply, mut result) = mpsc::channel(8);
    let guard = CancelOnDrop(GenerationCancellationToken::new());
    server
        .jobs
        .try_send(Job {
            artifact: artifact.clone(),
            chat,
            reply,
            cancellation: guard.0.clone(),
        })
        .map_err(|error| match error {
            TrySendError::Full(_) => ApiError(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                "Inference queue is full".into(),
            ),
            TrySendError::Disconnected(_) => ApiError::internal("inference worker stopped"),
        })?;
    let first = result
        .recv()
        .await
        .ok_or_else(|| ApiError::internal("inference worker stopped"))??;
    if !streaming {
        return Ok(Json(first).into_response());
    }

    // The response body owns cancellation until the client consumes or drops it.
    let events = stream::once(async move { sse_event(first) })
        .chain(stream::unfold(
            (result, guard),
            |(mut result, guard)| async move {
                let item = result.recv().await?;
                Some((
                    sse_event(item.unwrap_or_else(|error| error.body())),
                    (result, guard),
                ))
            },
        ))
        .chain(stream::once(async { Ok(Event::default().data("[DONE]")) }));
    Ok(Sse::new(events).into_response())
}

fn sse_event(data: Value) -> Result<Event, Infallible> {
    Ok(Event::default().data(data.to_string()))
}

type ServingModel<B, S> =
    PlannedModel<B, S, RealizedDrafting<<B as SpeculativeGenerationBackend<S>>::Drafter>>;

struct ResidentModel<'a, B: SpeculativeBatchBackend<S>, S: TextExecutionSession<B>> {
    session: ServingModel<B, S>,
    lease: ResidentLease<'a>,
    prompt_cache_bytes: u64,
    speculative: bool,
}

struct ServerMemory<'a> {
    admission: &'a Admission,
    prefill: PrefillChunkPolicy,
    workers: NonZeroUsize,
    max_completion_tokens: NonZeroUsize,
}

fn serve<
    'a,
    B: SpeculativeBatchBackend<S>,
    S: TextExecutionSession<B>
        + AutomaticPromptCacheSession<B>
        + SpeculativeForecastSession<B, B::Drafter>,
>(
    models: BTreeMap<String, ResolvedModel>,
    preload: bool,
    listen: SocketAddr,
    defaults: &super::common::CommonOptions,
    diagnostics: Option<&(impl BackendInspection + Sync)>,
    memory: ServerMemory<'a>,
    load: impl Fn(&ResolvedModel, usize) -> Result<ResidentModel<'a, B, S>, ApiError> + Sync,
) -> Result<()> {
    let (jobs, receiver) = sync_channel::<Job>(8);
    let receiver = Mutex::new(receiver);
    let server = Server {
        models: Arc::new(models),
        created: timestamp(),
        jobs,
    };
    std::thread::scope(|scope| {
        let preload = preload
            .then(|| server.models.values().next().cloned())
            .flatten();
        let receiver = &receiver;
        let load = &load;
        let memory = &memory;
        for worker in 0..memory.workers.get() {
            let preload = if worker == 0 { preload.clone() } else { None };
            let (ready, startup) = sync_channel(0);
            let spawned = std::thread::Builder::new().spawn_scoped(scope, move || {
                let mut active = None;
                if let Some(artifact) = preload {
                    match load(&artifact, worker) {
                        Ok(model) => active = Some((artifact.path, model)),
                        Err(error) => {
                            let _ = ready.send(Err(error));
                            return;
                        }
                    }
                }
                if ready.send(Ok(())).is_err() {
                    return;
                }
                let mut pressure = memory.admission.pressure();
                loop {
                    if let Some((_, model)) = &active {
                        model.lease.set_idle(true);
                    }
                    // The lock only distributes jobs. Each native session stays
                    // on its worker thread for loading, execution and destruction.
                    let next = receiver
                        .lock()
                        .expect("server job queue")
                        .recv_timeout(Duration::from_millis(100));
                    let current = memory.admission.pressure();
                    if pressure != current {
                        active = None;
                        pressure = current;
                    }
                    let job = match next {
                        Ok(job) => job,
                        Err(RecvTimeoutError::Timeout) => continue,
                        Err(RecvTimeoutError::Disconnected) => break,
                    };
                    if job.reply.is_closed() {
                        continue;
                    }
                    if job
                        .chat
                        .max_completion_tokens
                        .is_some_and(|tokens| tokens > memory.max_completion_tokens.get())
                    {
                        let _ = job.reply.blocking_send(Err(ApiError::invalid(
                            "max_completion_tokens exceeds the server limit",
                        )));
                        continue;
                    }
                    if active
                        .as_ref()
                        .is_none_or(|(path, _)| path != &job.artifact.path)
                    {
                        drop(active.take());
                        match load(&job.artifact, worker) {
                            Ok(model) => active = Some((job.artifact.path, model)),
                            Err(error) => {
                                let _ = job.reply.blocking_send(Err(error));
                                continue;
                            }
                        }
                    }
                    let (_, model) = active.as_mut().expect("requested checkpoint is loaded");
                    model.lease.set_idle(false);
                    if !job.reply.is_closed() {
                        if let Err(error) = generate(
                            model,
                            defaults,
                            diagnostics,
                            memory,
                            job.chat,
                            job.cancellation,
                            &job.reply,
                        ) {
                            // Drop a worker's model after memory pressure or
                            // failed settlement so its lease can retire or fence.
                            if error.0 == StatusCode::TOO_MANY_REQUESTS || !model.lease.is_settled()
                            {
                                active = None;
                            }
                            let _ = job.reply.blocking_send(Err(error));
                        }
                    }
                }
            });
            if let Err(error) = spawned
                .with_context(|| format!("starting inference worker {worker}"))
                .and_then(|_| {
                    startup
                        .recv()
                        .context("inference worker stopped during startup")
                        .and_then(|result| result.map_err(Into::into))
                })
            {
                drop(server);
                return Err(error);
            }
        }
        let http = std::thread::spawn(move || -> Result<()> {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()?
                .block_on(async {
                    let listener = tokio::net::TcpListener::bind(listen)
                        .await
                        .with_context(|| format!("binding {listen}"))?;
                    let app = Router::new()
                        .route("/v1/models", get(list_models))
                        .route("/v1/models/{*id}", get(retrieve_model))
                        .route("/v1/chat/completions", post(completion))
                        .with_state(server);
                    eprintln!(
                        "Serving OpenAI-compatible chat at http://{}/v1",
                        listener.local_addr()?
                    );
                    axum::serve(listener, app).await?;
                    Ok(())
                })
        });
        http.join()
            .map_err(|_| anyhow::anyhow!("HTTP thread panicked"))?
    })
}

fn generate<
    B: SpeculativeBatchBackend<S>,
    S: TextExecutionSession<B>
        + AutomaticPromptCacheSession<B>
        + SpeculativeForecastSession<B, B::Drafter>,
>(
    resident: &mut ResidentModel<'_, B, S>,
    defaults: &super::common::CommonOptions,
    diagnostics: Option<&impl BackendInspection>,
    memory: &ServerMemory<'_>,
    chat: Chat,
    cancellation: GenerationCancellationToken,
    reply: &mpsc::Sender<Reply>,
) -> Result<(), ApiError> {
    let ResidentModel {
        session,
        lease,
        prompt_cache_bytes,
        speculative,
    } = resident;
    let model = session.model_mut();
    let mut input = tools::input(
        chat.messages,
        chat.tools,
        chat.tool_choice,
        chat.parallel_tool_calls,
    )?;
    input.options.reasoning_effort = chat.reasoning_effort;
    let schema = chat
        .response_format
        .map(response_format::ResponseFormat::schema)
        .transpose()?
        .flatten();
    let validator = schema
        .as_ref()
        .map(jsonschema::validator_for)
        .transpose()
        .map_err(ApiError::invalid)?;
    if schema.is_some() && input.options.tool_choice == super::ToolChoice::None {
        input.tools.clear();
    }
    let tools_requested = !input.tools.is_empty();
    let required = input.options.tool_choice == super::ToolChoice::Required;
    let prepared = match schema {
        Some(schema) => model.prepare_json_chat(input, schema),
        None => model.prepare_typed_chat(input),
    }
    .map_err(ApiError::invalid)?;
    let prepared = prepared.chat();
    let semantic = super::use_semantic_generation(
        prepared.semantic_support(),
        prepared.native_tool_support(),
        tools_requested,
    )
    .map_err(ApiError::invalid)?;
    let tokens = model
        .encode(prepared.rendered_prompt(), false)
        .map_err(ApiError::invalid)?;
    let prompt_tokens = tokens.len();
    let id = format!("chatcmpl-{:032x}", rand::random::<u128>());
    let created = timestamp();
    let include_usage = chat
        .stream_options
        .is_some_and(|options| options.include_usage);
    let send_chunk = |choices: Value, usage: Value| {
        let mut chunk = json!({"id":id, "object":"chat.completion.chunk", "created":created,
            "model":chat.model, "choices":choices});
        if include_usage {
            chunk["usage"] = usage;
        }
        let _ = reply.blocking_send(Ok(chunk));
    };
    let mut started = false;
    let mut send_choice = |delta: Value, finish_reason: Option<&str>| {
        if !started {
            send_chunk(
                json!([{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]),
                Value::Null,
            );
            started = true;
        }
        send_chunk(
            json!([{"index":0,"delta":delta,"finish_reason":finish_reason}]),
            Value::Null,
        );
    };
    let streaming = chat.stream == Some(true);
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut calls = std::collections::BTreeMap::new();
    let mut call_ids = std::collections::HashSet::new();
    let mut completed_calls = 0;
    let mut rejection = None;
    let cancel_on_rejection = cancellation.clone();
    let started_at = diagnostics.map(|_| Instant::now());
    let mut request = GenerationRequest {
        input: PreparedChatInput::token_ids(prepared, tokens),
        output_mode: if semantic {
            oi_kit_inference::api::OutputMode::Semantic
        } else {
            oi_kit_inference::api::OutputMode::Text
        },
        settings: PreparedChatGenerationSettings {
            overrides: GenerationConfigOverrides {
                temperature: chat.temperature.or(defaults.temperature),
                top_p: chat.top_p.or(defaults.top_p),
                repetition_penalty: defaults.repeat_penalty,
                frequency_penalty: chat.frequency_penalty,
                presence_penalty: chat.presence_penalty,
                max_new_tokens: Some(
                    chat.max_completion_tokens
                        .unwrap_or(memory.max_completion_tokens.get()),
                ),
                ..Default::default()
            },
            seed: chat.seed.or(defaults.seed).unwrap_or_else(rand::random),
            prefill: memory.prefill,
            ..Default::default()
        },
        caller_stop_sequences: chat.stop.as_ref().map_or(&[], Stop::sequences),
        control_handle: None,
        cancellation: cancellation.clone(),
        on_event: |event| match event {
            SemanticEvent::TextDelta(text) => {
                if !streaming || validator.is_some() {
                    content.push_str(&text);
                }
                if streaming {
                    send_choice(json!({"content":text}), None);
                }
            }
            SemanticEvent::ReasoningDelta(text) if streaming => {
                send_choice(json!({"reasoning_content":text}), None)
            }
            SemanticEvent::ReasoningDelta(text) => reasoning.push_str(&text),
            SemanticEvent::ToolCallStart { index, id, name } => {
                if !call_ids.insert(id.clone()) {
                    rejection = Some("Model generated a duplicate tool call ID".to_owned());
                    cancel_on_rejection.cancel();
                    return;
                }
                if streaming {
                    let call = json!({
                        "index": index, "id": id, "type": "function",
                        "function": {"name": name, "arguments": ""}
                    });
                    send_choice(json!({"tool_calls": [call]}), None);
                }
            }
            SemanticEvent::ToolArgumentsDelta {
                index,
                json_fragment,
            } if streaming => {
                let delta = json!({"index": index, "function": {"arguments": json_fragment}});
                send_choice(json!({"tool_calls": [delta]}), None);
            }
            SemanticEvent::ToolCallCompleted {
                index,
                id,
                name,
                arguments,
            } => {
                completed_calls += 1;
                if !streaming {
                    calls.insert(index, json!({
                            "id": id, "type": "function",
                            "function": {"name": name, "arguments": Value::Object(arguments).to_string()}
                        }));
                }
            }
            SemanticEvent::ToolCallRejected { error, .. } => {
                rejection = Some(error);
                cancel_on_rejection.cancel();
            }
            _ => {}
        },
    };
    let forecast = session.forecast_generation(
        &request,
        &GenerationForecastOptions {
            backend_overhead: memory.admission.backend_overhead_override(),
            ..GenerationForecastOptions::default()
        },
    );
    let mut peak = match forecast {
        Ok(forecast) => {
            if forecast.estimate.fit == MemoryFit::LikelyShortfall {
                return Err(ApiError::from(AdmissionError::Busy));
            }
            if request.settings.prefill.automatic_reserve_bytes().is_some()
                && forecast.execution.full_pass_reason.is_none()
                && forecast.speculative.is_none()
                && forecast.refinement.is_none()
            {
                // Keep later availability samples from growing the submitted
                // chunk beyond the geometry this reservation covers.
                let chunk = usize::try_from(forecast.request.prefill_chunk_tokens)
                    .ok()
                    .and_then(NonZeroUsize::new)
                    .ok_or_else(|| ApiError::internal("invalid forecast prefill chunk"))?;
                request.settings.prefill = PrefillChunkPolicy::Bounded(chunk);
            }
            let peaks =
                forecast_request_memory_for_admission(&forecast).map_err(ApiError::internal)?;
            memory
                .admission
                .demand(peaks.iter().map(|(domain, bytes)| (domain, bytes)))
        }
        Err(GenerationForecastError::Generation(error)) => return Err(ApiError::invalid(error)),
        Err(GenerationForecastError::Backend(error)) => return Err(ApiError::internal(error)),
        Err(error) => {
            eprintln!("request memory forecast unavailable: {error}");
            admission::Demand::default().incomplete()
        }
    };
    peak = memory
        .admission
        .prompt_cache(peak, *prompt_cache_bytes, *speculative);
    if cancellation.is_cancelled() {
        return Ok(());
    }
    let reservation = lease.request(peak)?;
    let output = session.generate(request);
    let settled = session.model_mut().reset();
    // A failed external run may retain work on the separate assistant queue.
    // The target reset does not prove that queue has retired.
    if !session.drafting().is_external() || output.is_ok() {
        settled.map_err(ApiError::internal)?;
        reservation.settle();
    }
    let output = output.map_err(|error| match error {
        PreparedChatError::Generation(
            GenerationError::Context(_)
            | GenerationError::NoOutputPositions { .. }
            | GenerationError::RequiresCausalConditionalScores,
        ) => ApiError::invalid(error),
        _ => ApiError::internal(error),
    })?;
    if let (Some(factory), Some(started_at)) = (diagnostics, started_at) {
        log_generation(
            factory,
            &id,
            &chat.model,
            prompt_tokens,
            &output,
            started_at.elapsed(),
        );
    }
    if let Some(error) = rejection {
        return Err(ApiError::internal(error));
    }
    if let Some(validator) = validator {
        if completed_calls == 0
            && !matches!(
                output.finish_reason(),
                FinishReason::MaxTokens | FinishReason::Cancelled
            )
        {
            let value: Value = serde_json::from_str(&content).map_err(ApiError::internal)?;
            validator.validate(&value).map_err(ApiError::internal)?;
        }
    }
    let completion_tokens = output.token_ids().len();
    let cached_tokens = output.stats().cached_prompt_tokens();
    let usage = json!({"prompt_tokens":prompt_tokens,"completion_tokens":completion_tokens,
        "prompt_tokens_details":{"cached_tokens":cached_tokens},"total_tokens":prompt_tokens+completion_tokens});
    let finish_reason = if output.finish_reason() == FinishReason::MaxTokens {
        "length"
    } else if call_ids.len() != completed_calls || (required && completed_calls == 0) {
        return Err(ApiError::internal(
            "Generation ended before completing the requested tool call",
        ));
    } else if completed_calls > 0 {
        "tool_calls"
    } else {
        "stop"
    };
    if streaming {
        send_choice(json!({}), Some(finish_reason));
        if include_usage {
            send_chunk(json!([]), usage);
        }
    } else {
        let mut message = json!({"role":"assistant","content":content});
        if !calls.is_empty() {
            if content.is_empty() {
                message["content"] = Value::Null;
            }
            message["tool_calls"] = Value::Array(calls.into_values().collect());
        }
        if !reasoning.is_empty() {
            message["reasoning_content"] = Value::String(reasoning);
        }
        let _ = reply.blocking_send(Ok(json!({
            "id":id, "object":"chat.completion", "created":created, "model":chat.model,
            "choices":[{"index":0,"message":message,"finish_reason":finish_reason}],
            "usage":usage
        })));
    }
    Ok(())
}

fn log_generation(
    factory: &impl BackendInspection,
    id: &str,
    model: &str,
    prompt_tokens: usize,
    output: &GenerationOutput,
    elapsed: Duration,
) {
    let stats = output.stats();
    let cached = stats.cached_prompt_tokens();
    let first = output.timing().time_to_first_token();
    let prefill = first.map(|_| prompt_tokens.saturating_sub(cached));
    let generated = output.token_ids().len();
    let decode = generated.saturating_sub(1);
    let rate = |tokens: usize, duration: Duration| {
        if tokens == 0 || duration.is_zero() {
            None
        } else {
            Some(tokens as f64 / duration.as_secs_f64())
        }
    };
    let mut memory = factory
        .allocator_observation()
        .ok()
        .flatten()
        .map(|observation| observation.telemetry)
        .unwrap_or_default();
    memory.process_rss_bytes = oi_kit_inference_core::host_memory::process_rss_bytes();
    let record = json!({
        "event": "generation",
        "id": id,
        "model": model,
        "finish_reason": output.finish_reason(),
        "generation_seconds": elapsed.as_secs_f64(),
        "time_to_first_token_seconds": first.map(|d| d.as_secs_f64()),
        "prompt_tokens": prompt_tokens,
        "cached_prompt_tokens": cached,
        "prefill_tokens": prefill,
        "effective_prefill_tokens_per_second": prefill.zip(first).and_then(|(n, d)| rate(n, d)),
        "generated_tokens": generated,
        "decode_tokens": decode,
        "decode_tokens_per_second": first.and_then(|d| rate(decode, elapsed.saturating_sub(d))),
        "prompt_cache_retained_bytes": stats.prompt_cache.as_ref().map(|cache| cache.retained_bytes),
        "memory": memory,
    });
    eprintln!("{record}");
}
