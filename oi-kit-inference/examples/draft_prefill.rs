//! Paired on-device Send benchmark. Run with CHECKPOINT [PAIRS]. The two
//! arms recreate the same ordinary prompt-store entry before every trial.
use oi_kit_inference::{api::*, runtime::chat::ChatTemplateRequest};
use oi_kit_inference_backend_mlx::{allocator_memory, reset_allocator_peak, MlxBackendFactory};
use oi_kit_inference_core::{DevicePlan, ExecutionPlan, GenerationConfigOverrides};
use serde_json::json;
use std::{sync::Arc, time::Instant};

fn chat(text: &str) -> ChatTemplateRequest {
    ChatTemplateRequest {
        messages: vec![
            json!({"role":"system","content":"You are a concise editor. ".repeat(24)}),
            json!({"role":"user","content":text}),
        ],
        add_generation_prompt: true,
        enable_thinking: Some(false),
        ..Default::default()
    }
}

fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let pairs: usize = args.get(2).map_or(Ok(5), |s| s.parse())?;
    let plan = ExecutionPlan::fully_resident(DevicePlan::new("mlx", "metal:0")?);
    let store = Arc::new(MemoryPromptCacheStore::new(256 << 20));
    let (mut model, _) = LoadedModel::load_execution_plan_with_prompt_cache(
        &MlxBackendFactory::default(),
        args.get(1)
            .ok_or_else(|| anyhow::anyhow!("CHECKPOINT [PAIRS]"))?,
        &plan,
        None,
        store.clone(),
    )?
    .into_parts();
    let settings = PreparedChatGenerationSettings {
        overrides: GenerationConfigOverrides {
            temperature: Some(0.),
            max_new_tokens: Some(4),
            ..Default::default()
        },
        ..Default::default()
    };
    let limits = DraftPrefillLimits {
        retained_bytes: 256 << 20,
        chunk: 64.try_into()?,
        tail: 12.try_into()?,
    };
    let text = "The last train arrived late because of heavy snow. ".repeat(24);
    let original = format!("{text}Please summarize this parag");
    let appended = format!("{original}raph in five words.");
    let edited = format!("Please translate the following. {text}");
    let revised = format!(
        "{}Explain the delay.",
        "The last train arrived late because of heavy snow. ".repeat(18)
    );
    let short = "Please summarize this paragraph.";
    for (case, before, after) in [
        ("unchanged", &appended[..], &appended[..]),
        ("append", &original, &appended),
        ("rewrite", &original, &edited),
        ("delete", &original, short),
        ("rewind", &original, &revised),
        ("managed-rewind", &original, &revised),
        ("short", short, short),
        ("interrupt", &original, &appended),
    ] {
        for pair in 0..=pairs {
            let mut reference = None;
            for warm in [pair % 2 == 1, pair % 2 == 0] {
                store.clear()?;
                let prior = model.prepare_chat(chat("Hello"))?;
                model.session().generate(GenerationRequest {
                    input: PreparedChatInput::rendered_prompt(&prior),
                    settings,
                    output_mode: OutputMode::Text,
                    caller_stop_sequences: &[],
                    control_handle: None,
                    cancellation: Default::default(),
                    on_event: |_| {},
                })?;
                let initial_store = store.retained_bytes();
                anyhow::ensure!(initial_store > 0, "prior turn did not publish");
                model.synchronize()?;
                reset_allocator_peak()?;
                let base = allocator_memory()?.active_bytes();
                let mut draft = if case == "managed-rewind" {
                    model.begin_managed_draft(limits.chunk)
                } else {
                    model.begin_draft()
                };
                let mut computed = 0;
                let mut max_step = 0.;
                let start = Instant::now();
                let mut interrupted = None;
                if warm {
                    let prepared = model.prepare_chat(chat(before))?;
                    let tokens = model.encode(prepared.rendered_prompt(), false)?;
                    loop {
                        // Simulate Send on the UI thread during the second chunk.
                        let cancel = oi_kit_inference_core::GenerationCancellationToken::new();
                        let signal = (case == "interrupt" && computed > 0).then(|| {
                            let cancel = cancel.clone();
                            std::thread::spawn(move || {
                                std::thread::sleep(std::time::Duration::from_millis(5));
                                let send = Instant::now();
                                cancel.cancel();
                                send
                            })
                        });
                        let step = Instant::now();
                        let progress = model.advance_draft(
                            &mut draft,
                            PreparedChatInput::token_ids(&prepared, tokens.clone()),
                            settings,
                            limits,
                            &cancel,
                        )?;
                        max_step = f64::max(max_step, step.elapsed().as_secs_f64() * 1000.);
                        computed += progress.computed;
                        if let Some(signal) = signal {
                            interrupted = Some(signal.join().unwrap());
                            break;
                        }
                        if progress.status == DraftStatus::Ready {
                            break;
                        }
                        anyhow::ensure!(progress.status == DraftStatus::Pending, "{progress:?}");
                    }
                }
                let preparation_ms = start.elapsed().as_secs_f64() * 1000.;
                let retained = draft.retained_bytes();
                let restored = draft.positions().saturating_sub(computed);
                let ready = allocator_memory()?.active_bytes();
                anyhow::ensure!(store.retained_bytes() == initial_store);
                // Probe ownership overhead separately from Send. Keep the
                // interrupted arm free of work after its cancellation signal.
                let fork_bytes = if warm && interrupted.is_none() {
                    let sibling = model
                        .fork_draft(&draft, limits.retained_bytes)?
                        .ok_or_else(|| anyhow::anyhow!("fork refused"))?;
                    let bytes = allocator_memory()?.active_bytes().saturating_sub(ready);
                    drop(sibling);
                    Some(bytes)
                } else {
                    None
                };
                let send = interrupted.unwrap_or_else(Instant::now);
                let wait = send.elapsed();
                let submitted = model.prepare_chat(chat(after))?;
                let mut events = vec![];
                let request = GenerationRequest {
                    input: PreparedChatInput::rendered_prompt(&submitted),
                    settings,
                    output_mode: OutputMode::Text,
                    caller_stop_sequences: &[],
                    control_handle: None,
                    cancellation: Default::default(),
                    on_event: |event| events.push(event),
                };
                let render = send.elapsed();
                let output = if warm {
                    model.generate_with_draft(request, draft)?
                } else {
                    model.session().generate(request)?
                };
                let ttft = render
                    + output
                        .timing()
                        .time_to_first_token()
                        .ok_or_else(|| anyhow::anyhow!("no token"))?;
                model.synchronize()?;
                let mem = allocator_memory()?;
                let result = (output.token_ids().to_vec(), output.finish_reason(), events);
                if let Some(expected) = &reference {
                    anyhow::ensure!(
                        expected == &result,
                        "{case} divergence {expected:?} vs {result:?}"
                    )
                } else {
                    reference = Some(result)
                }
                let stats = output.stats();
                if pair > 0 {
                    println!(
                        "{}",
                        json!({
                            "case":case,"pair":pair,"wait_ms":wait.as_secs_f64()*1000.,"render_ms":(render-wait).as_secs_f64()*1000.,"draft":warm,"send_ms":ttft.as_secs_f64()*1000.,
                            "draft_ms":preparation_ms,"max_step_ms":max_step,"input":stats.prompt_cache.as_ref().map(|s|s.input_tokens),
                            "reused":stats.cached_prompt_tokens(),"computed":computed,"discarded":computed.saturating_sub(stats.draft_prefix_tokens.saturating_sub(restored)),
                            "draft_bytes":retained,"fork_extra_active":fork_bytes,"store_before":initial_store,"store_after":store.retained_bytes(),
                            "active_before":base,"active_ready":ready,"active_after":mem.active_bytes(),"peak":mem.peak_bytes(),"allocator_cache":mem.cached_bytes()
                        })
                    );
                }
            }
        }
    }
    Ok(())
}
