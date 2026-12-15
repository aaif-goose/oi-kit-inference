//! Paired on-device Send benchmark. Run with CHECKPOINT [PAIRS]. The two
//! arms recreate the same ordinary prompt-store entry before every trial.
//! Each trial continues with the generated assistant response and a follow-up.
//! The typing case replays an edit every 100 ms and excludes idle time from
//! worker time. Memory samples cover the first turn through synchronization.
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
        ("typing", &text, &appended),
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
                let mut draft = if matches!(case, "managed-rewind" | "typing") {
                    model.begin_managed_draft(limits.chunk)
                } else {
                    model.begin_draft()
                };
                let mut computed = 0;
                let mut discarded = 0;
                let mut updates = 0;
                let mut idle = std::time::Duration::ZERO;
                let mut restored = 0;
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
                        if computed == 0 {
                            restored = progress.reused;
                        }
                        computed += progress.computed;
                        discarded += progress.discarded;
                        if let Some(signal) = signal {
                            interrupted = Some(signal.join().unwrap());
                            break;
                        }
                        if progress.status == DraftStatus::Ready {
                            break;
                        }
                        anyhow::ensure!(progress.status == DraftStatus::Pending, "{progress:?}");
                    }
                    if case == "typing" {
                        // Replay ten characters per second after a paste. Skip
                        // superseded edits if the worker falls behind, and start
                        // the Send clock at the final keystroke.
                        let cadence = std::time::Duration::from_millis(100);
                        let edits: Vec<_> = after
                            .char_indices()
                            .map(|(i, _)| i)
                            .filter(|&i| i > before.len())
                            .collect();
                        let typing = Instant::now();
                        let deadline = typing + cadence * (edits.len() as u32 + 1);
                        let mut latest = 0;
                        while latest < edits.len() {
                            let wait = Instant::now();
                            let scheduled = typing + cadence * (latest as u32 + 1);
                            std::thread::sleep(scheduled.saturating_duration_since(wait));
                            let step = Instant::now();
                            idle += step.duration_since(wait);
                            let index = (step.duration_since(typing).as_millis()
                                / cadence.as_millis())
                                as usize;
                            if index > edits.len() {
                                break;
                            }
                            let offset = edits[index - 1];
                            let current = model.prepare_chat(chat(&after[..offset]))?;
                            let progress = model.advance_draft(
                                &mut draft,
                                PreparedChatInput::rendered_prompt(&current),
                                settings,
                                limits,
                                &Default::default(),
                            )?;
                            anyhow::ensure!(
                                matches!(
                                    progress.status,
                                    DraftStatus::Pending | DraftStatus::Ready
                                ),
                                "{progress:?}"
                            );
                            max_step = f64::max(max_step, step.elapsed().as_secs_f64() * 1000.);
                            computed += progress.computed;
                            discarded += progress.discarded;
                            latest = index;
                            updates += 1;
                        }
                        let wait = Instant::now();
                        std::thread::sleep(deadline.saturating_duration_since(wait));
                        idle += wait.elapsed();
                        interrupted = Some(deadline);
                    }
                }
                let preparation_ms = (start.elapsed() - idle).as_secs_f64() * 1000.;
                let retained = draft.retained_bytes();
                let prepared_positions = draft.positions();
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
                let first_elapsed = send.elapsed();
                let mem = allocator_memory()?;
                let first_store = store.retained_bytes();
                let mut next = chat(after);
                next.messages.push(
                    json!({"role":"assistant","content":model.decode(output.token_ids(),true)?}),
                );
                next.messages
                    .push(json!({"role":"user","content":"Shorter, please."}));
                let started = Instant::now();
                let next = model.prepare_chat(next)?;
                let mut next_events = vec![];
                let next_render = started.elapsed();
                let follow_up = model.session().generate(GenerationRequest {
                    input: PreparedChatInput::rendered_prompt(&next),
                    settings,
                    output_mode: OutputMode::Text,
                    caller_stop_sequences: &[],
                    control_handle: None,
                    cancellation: Default::default(),
                    on_event: |event| next_events.push(event),
                })?;
                let next_ttft = next_render
                    + follow_up
                        .timing()
                        .time_to_first_token()
                        .ok_or_else(|| anyhow::anyhow!("no follow-up token"))?;
                let result = (
                    output.token_ids().to_vec(),
                    output.finish_reason(),
                    events,
                    follow_up.token_ids().to_vec(),
                    follow_up.finish_reason(),
                    next_events,
                );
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
                            "first_turn_ms":first_elapsed.as_secs_f64()*1000.,
                            "publication_ms":stats.prompt_cache.as_ref().map(|s|s.publication_time.as_secs_f64()*1000.),
                            "next_input":follow_up.stats().prompt_cache.as_ref().map(|s|s.input_tokens),
                            "updates":updates,"imported":restored,"draft_reused":stats.draft_prefix_tokens,
                            "reused":stats.cached_prompt_tokens(),"computed":computed,
                            "discarded":computed.saturating_sub(stats.draft_prefix_tokens.saturating_sub(restored)),
                            "discarded_edits":discarded,"discarded_send":prepared_positions.saturating_sub(stats.draft_prefix_tokens),
                            "next_send_ms":next_ttft.as_secs_f64()*1000.,"next_reused":follow_up.stats().cached_prompt_tokens(),
                            "two_sends_ms":(ttft+next_ttft).as_secs_f64()*1000.,
                            "draft_bytes":retained,"fork_extra_active":fork_bytes,"store_before":initial_store,"store_after":first_store,
                            "active_before":base,"active_ready":ready,"active_after":mem.active_bytes(),"peak":mem.peak_bytes(),"allocator_cache":mem.cached_bytes()
                        })
                    );
                }
            }
        }
    }
    Ok(())
}
