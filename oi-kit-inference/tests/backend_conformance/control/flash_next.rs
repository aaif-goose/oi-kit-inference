//! Checkpoint-native protocol through the real shared facade drivers. The small
//! sequential mock chooses tokens; the pinned template and tool parser are real.
use super::*;
use oi_kit_inference::runtime::chat::{SemanticSupport, ToolChoice};
use serde_json::{json, Value};

const TEMPLATE: &str =
    include_str!("../../fixtures/chat_templates/qwen3.8-flash-next-de4b8e4d.jinja");
const VOCABULARY: u32 = 4096;

fn request(thinking: bool) -> ChatTemplateRequest {
    ChatTemplateRequest {
        messages: vec![json!({"role":"user", "content":"Find two places near Paris."})],
        tools: vec![json!({"type":"function", "function": {
            "name":"lookup", "description":"Find places", "parameters": {
                "type":"object", "properties": {
                    "query":{"type":"string"}, "limit":{"type":"integer"}
                }, "required":["query", "limit"], "additionalProperties":false
            }
        }})],
        tool_choice: ToolChoice::Auto,
        enable_thinking: Some(thinking),
        add_generation_prompt: true,
        ..Default::default()
    }
}

fn model(first: Option<u32>, pieces: &[&str]) -> LoadedModel<MockBackend, MockSession> {
    let mut vocabulary = std::iter::once(("[UNK]".to_owned(), 0))
        .chain((1..VOCABULARY).map(|i| (format!("ordinary_{i}"), i)))
        .collect::<std::collections::HashMap<_, _>>();
    let eos = first.map_or(VOCABULARY - 1, |id| id + pieces.len() as u32);
    vocabulary.retain(|_, id| *id != eos && !first.is_some_and(|first| *id >= first && *id < eos));
    if let Some(first) = first {
        for (index, piece) in pieces.iter().enumerate() {
            // The ByteLevel decoder concatenates pieces without inventing spaces.
            let encoded = piece.replace(' ', "Ġ").replace('\n', "Ċ");
            vocabulary.insert(encoded, first + index as u32);
        }
    }
    vocabulary.insert("<|im_end|>".into(), eos);
    let words = WordLevel::builder()
        .vocab(vocabulary.into_iter().collect())
        .unk_token("[UNK]".into())
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(words);
    tokenizer.with_pre_tokenizer(Some(Whitespace));
    tokenizer.with_decoder(Some(ByteLevel::default()));
    tokenizer
        .add_special_tokens([AddedToken::from("<|im_end|>", true).normalized(false)])
        .unwrap();
    // A one-token opener round trips exactly through historical rendering.
    if pieces.first() == Some(&"<tool_call>") {
        tokenizer
            .add_tokens([AddedToken::from("<tool_call>", false)])
            .unwrap();
    }
    let mut runtime = ModelRuntime::install::<MockSession>(
        MockBackend,
        fixture_prepared_model(Default::default()),
    )
    .unwrap();
    runtime.session_mut().invocation_limit = NonZeroUsize::new(VOCABULARY as usize);
    LoadedModel::from_runtime(
        runtime,
        ChatTokenizer::from_bytes(tokenizer.to_string(false).unwrap()).unwrap(),
        LoadedTextModelConfig {
            model_family: ModelKind::Qwen4Exp,
            effective_model_type: "qwen4_exp".into(),
            model_id: "flash-next-protocol-fixture".into(),
            chat_template: Some(TEMPLATE.into()),
            eos_token_ids: vec![eos],
            checkpoint_generation_config: None,
        },
    )
}

fn setup(
    request: ChatTemplateRequest,
    pieces: &[&str],
) -> (
    LoadedModel<MockBackend, MockSession>,
    PreparedChat,
    Vec<u32>,
) {
    let mut probe = model(None, pieces);
    let chat = probe.prepare_chat(request.clone()).unwrap();
    let first = probe.encode(chat.rendered_prompt(), false).unwrap().len() as u32;
    assert!(first + pieces.len() as u32 + 1 < VOCABULARY);
    let mut model = model(Some(first), pieces);
    let chat = model.prepare_chat(request).unwrap();
    assert_eq!(
        model.encode(chat.rendered_prompt(), false).unwrap().len(),
        first as usize
    );
    assert!(matches!(
        chat.semantic_support(),
        SemanticSupport::Supported
    ));
    assert!(chat.native_tool_support().is_supported());
    (model, chat, (first..=first + pieces.len() as u32).collect())
}

fn settings() -> PreparedChatGenerationSettings {
    PreparedChatGenerationSettings {
        overrides: GenerationConfigOverrides {
            max_new_tokens: Some(16),
            ..Default::default()
        },
        seed: 17,
        ..Default::default()
    }
}

fn normalized_request(thinking: bool, original: &str) -> (ChatTemplateRequest, String) {
    let mut request = request(thinking);
    request.tools[0]["function"]["name"] = json!(original);
    let mut probe = model(None, &[]);
    let chat = probe.prepare_chat(request.clone()).unwrap();
    let declaration: Value = serde_json::from_str(
        chat.rendered_prompt()
            .split("<tools>\n")
            .nth(1)
            .unwrap()
            .split("\n</tools>")
            .next()
            .unwrap(),
    )
    .unwrap();
    let wire = declaration["function"]["name"].as_str().unwrap().to_owned();
    assert_ne!(wire, original);
    (request, wire)
}

fn arguments(events: &[SemanticEvent]) -> Value {
    events
        .iter()
        .find_map(|event| match event {
            SemanticEvent::ToolCallCompleted {
                index: 0,
                arguments,
                ..
            } => Some(Value::Object(arguments.clone())),
            _ => None,
        })
        .expect("completed call")
}

#[test]
fn flash_next_tagged_tools_pause_partial_arguments_and_replay_tool_results() {
    for thinking in [false, true] {
        let original = "goose.extension.lookup";
        let (normalized_request, wire) = normalized_request(thinking, original);
        let call_open = format!("<tool_call>\n<function={wire}>\n<parameter=query>\npar");
        let mut pieces = vec![];
        if thinking {
            pieces.extend(["Check nearby places.", "\n</think>\n\n"]);
        }
        pieces.extend([
            call_open.as_str(),
            "is and nearby\n</parameter>\n<parameter=limit>\n",
            "2\n</parameter>\n</function>\n</tool_call>",
        ]);
        let partial_steps = if thinking { 3 } else { 1 };
        let (mut model, chat, ids) = setup(normalized_request.clone(), &pieces);
        let mut ordinary_events = vec![];
        let ordinary = model
            .session()
            .generate(GenerationRequest {
                output_mode: oi_kit_inference::api::OutputMode::Semantic,
                control_handle: None,
                input: PreparedChatInput::rendered_prompt(&chat),
                settings: settings(),
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                on_event: |event| ordinary_events.push(event),
            })
            .unwrap();
        // With one call allowed, closing the tagged call completes the grammar;
        // the following EOS must remain unconsumed.
        assert_eq!(ordinary.token_ids, ids[..pieces.len()]);
        assert_eq!(ordinary.finish_reason, FinishReason::GrammarComplete);
        let reasoning: String = ordinary_events
            .iter()
            .filter_map(|event| match event {
                SemanticEvent::ReasoningDelta(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            reasoning,
            if thinking { "Check nearby places." } else { "" }
        );
        let expected_arguments = json!({"query":"paris and nearby", "limit":2});
        assert_eq!(arguments(&ordinary_events), expected_arguments);
        assert_eq!(
            ordinary_events
                .iter()
                .filter(|event| matches!(event, SemanticEvent::ToolCallCompleted { .. }))
                .count(),
            1
        );
        let call_id = ordinary_events
            .iter()
            .find_map(|event| match event {
                SemanticEvent::ToolCallCompleted {
                    index: 0, id, name, ..
                } if name == original => Some(id.clone()),
                _ => None,
            })
            .unwrap();
        let prepared = model.prepare_controlled_chat(&chat, settings()).unwrap();
        let mut records = vec![];
        let mut session = model
            .start_controlled(
                prepared,
                &[],
                Default::default(),
                |record| {
                    records.push(record);
                    ControlFlow::Continue(())
                },
                oi_kit_inference::api::OutputMode::Semantic,
            )
            .unwrap();
        for _ in 0..partial_steps {
            session
                .step(|record| {
                    records.push(record);
                    ControlFlow::Continue(())
                })
                .unwrap();
        }
        assert_eq!(session.token_ids(), &ids[..partial_steps]);
        assert!(!semantic(&records)
            .iter()
            .any(|event| matches!(event, SemanticEvent::ToolCallCompleted { .. })));
        // Shared production grammars currently have no storage estimate. Keep
        // this existing typed capability gap visible, without blocking ordinary
        // controlled advancement or inventing a family-specific bypass.
        let before = (
            session.token_ids().to_vec(),
            session.next_prediction(),
            session.emitted_bytes(),
            session.output_checkpoint(),
            session.status(),
        );
        let error = session
            .enable_snapshots(SnapshotLimits {
                max_snapshots: 1,
                max_branches: 0,
                retained_bytes: 4_000_000,
                cumulative_copy_bytes: 32_000_000,
            })
            .unwrap_err();
        assert!(
            matches!(error, oi_kit_inference::api::ControlledGenerationError::Capture(
            oi_kit_inference_core::capture::CaptureError::Unsupported(reason)
        ) if reason == "complete active grammar storage estimate is unavailable")
        );
        assert!(matches!(
            session.capabilities().snapshot,
            ControlSupport::Unsupported { .. }
        ));
        assert!(session.snapshot_usage().is_none());
        assert_eq!(
            (
                session.token_ids().to_vec(),
                session.next_prediction(),
                session.emitted_bytes(),
                session.output_checkpoint(),
                session.status()
            ),
            before
        );
        session
            .run(|record| {
                records.push(record);
                ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(session.status(), GenerationStatus::Completed);
        assert_eq!(session.token_ids(), ordinary.token_ids);
        assert_eq!(semantic(&records), ordinary_events);
        drop(session);

        // Feed the emitted call back as a checkpoint-native assistant message,
        // then execute the tool-result continuation through the same drivers.
        let mut next = normalized_request;
        next.messages.extend([
            json!({"role":"assistant", "content":"", "reasoning_content":reasoning,
                "tool_calls":[{"id":call_id, "type":"function", "function":{"name":original, "arguments":expected_arguments}}]}),
            json!({"role":"tool", "tool_call_id":call_id, "content":"Found two places."}),
        ]);
        let answer = if thinking {
            vec!["Use those results.", "\n</think>\n\n", "Found two places."]
        } else {
            vec!["Found two places."]
        };
        let (mut model, chat, ids) = setup(next, &answer);
        assert!(chat
            .rendered_prompt()
            .contains("<parameter=query>\nparis and nearby\n</parameter>"));
        assert!(chat
            .rendered_prompt()
            .contains("<tool_response>\nFound two places.\n</tool_response>"));
        let mut events = vec![];
        let ordinary = model
            .session()
            .generate(GenerationRequest {
                output_mode: oi_kit_inference::api::OutputMode::Semantic,
                control_handle: None,
                input: PreparedChatInput::rendered_prompt(&chat),
                settings: settings(),
                caller_stop_sequences: &[],
                cancellation: Default::default(),
                on_event: |event| events.push(event),
            })
            .unwrap();
        assert_eq!(ordinary.token_ids, ids);
        let text: String = events
            .iter()
            .filter_map(|event| match event {
                SemanticEvent::TextDelta(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            text,
            if thinking {
                "\n\nFound two places."
            } else {
                "Found two places."
            }
        );
        assert!(!events
            .iter()
            .any(|event| matches!(event, SemanticEvent::ToolCallStart { .. })));
        let prepared = model.prepare_controlled_chat(&chat, settings()).unwrap();
        let mut records = vec![];
        let mut controlled = model
            .start_controlled(
                prepared,
                &[],
                Default::default(),
                |record| {
                    records.push(record);
                    ControlFlow::Continue(())
                },
                oi_kit_inference::api::OutputMode::Semantic,
            )
            .unwrap();
        controlled
            .run(|record| {
                records.push(record);
                ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(controlled.token_ids(), ids);
        assert_eq!(semantic(&records), events);
    }
}

#[test]
fn tool_names_restore_through_ordinary_and_controlled_speculative_visitors() {
    let original = "goose.extension.lookup";
    let (request, wire) = normalized_request(false, original);
    let opening = format!("<tool_call>\n<function={wire}>\n<parameter=query>\nparis");
    let pieces = [
        opening.as_str(),
        "unused_8",
        "unused_9",
        "unused_10",
        "\n</parameter>\n<parameter=limit>\n2\n</parameter>\n</function>\n</tool_call>",
    ];
    let mut expected = None;
    for (controlled, cancel_on_finish) in
        [(false, false), (true, false), (false, true), (true, true)]
    {
        let stop = oi_kit_inference_core::GenerationCancellationToken::new();
        let mut model = model(Some(7), &pieces);
        let chat = model.prepare_chat(request.clone()).unwrap();
        let mut events = Vec::new();
        let completed = std::cell::Cell::new(0usize);
        let request = (
            SpeculativeDraft::Embedded,
            GenerationRequest {
                output_mode: oi_kit_inference::api::OutputMode::Semantic,
                input: PreparedChatInput::rendered_prompt(&chat),
                settings: PreparedChatGenerationSettings {
                    overrides: GenerationConfigOverrides {
                        max_new_tokens: Some(2),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                caller_stop_sequences: &[],
                cancellation: stop.clone(),
                control_handle: None,
                on_event: |event| {
                    if matches!(event, SemanticEvent::ToolCallCompleted { .. }) {
                        completed.set(completed.get() + 1);
                    }
                    if cancel_on_finish && matches!(event, SemanticEvent::Finished { .. }) {
                        stop.cancel();
                    }
                    events.push(event);
                },
            },
        );
        let draft = model.begin_draft();
        let (drafting, request) = request;
        let mut plan = model.drafting_session(drafting, None);
        let (output, handoff) = if controlled {
            plan.with_controlled_retaining_draft(
                request,
                draft,
                1 << 20,
                Default::default(),
                |session| {
                    let session = session.speculative().expect("speculative executor");
                    while session.step()?.is_some() {
                        assert_eq!(
                            completed.get(),
                            usize::from(session.token_ids().contains(&11)),
                            "completion requires the committed closing token"
                        );
                    }
                    Ok(())
                },
            )
            .unwrap()
        } else {
            plan.generate_retaining_draft(request, draft, 1 << 20)
                .unwrap()
        };
        assert_eq!(output.token_ids(), &[7, 11]);
        if cancel_on_finish {
            assert_eq!(output.finish_reason(), FinishReason::MaxTokens);
            assert_eq!(&events, expected.as_ref().unwrap());
            assert_eq!(
                handoff.status(),
                oi_kit_inference::api::DraftStatus::Cancelled
            );
            assert!(matches!(
                handoff.into_tool_turn(Default::default()),
                Err(oi_kit_inference::api::ToolTurnError::NoCompletedTurn)
            ));
            continue;
        }
        let turn = handoff
            .into_tool_turn(oi_kit_inference::api::ChatInputRequest {
                messages: vec![],
                tools: vec![],
                options: Default::default(),
            })
            .unwrap();
        let [oi_kit_inference::api::ChatMessage::Assistant { tool_calls, .. }] =
            turn.history().messages.as_slice()
        else {
            panic!("expected assistant history")
        };
        assert_eq!(tool_calls[0].name, original);
        assert_eq!(json!(tool_calls[0].arguments), arguments(&events));
        assert_eq!(completed.get(), 1);
        assert!(events.iter().any(|event| matches!(event,
            SemanticEvent::ToolCallCompleted { name, .. } if name == original)));
        assert_eq!(arguments(&events), json!({"query":"paris", "limit":2}));
        if let Some(expected) = &expected {
            assert_eq!(&events, expected);
        } else {
            expected = Some(events);
        }
    }
}

#[test]
fn tool_turn_handoff_checks_revisions_against_ordinary_generation() {
    use oi_kit_inference::api::{
        ChatInputRequest, ChatMessage, ChatPart, ChatPreparationOptions, ChatToolDefinition,
        DraftPrefillLimits, DraftStatus, OutputMode, ToolResult, ToolTurnError,
    };
    let original = "goose.extension.lookup";
    let (source, wire) = normalized_request(false, original);
    let history = ChatInputRequest {
        messages: vec![ChatMessage::User(vec![ChatPart::Text(
            "Find two places near Paris.".into(),
        )])],
        tools: vec![ChatToolDefinition {
            name: original.into(),
            description: Some("Find places".into()),
            parameters: source.tools[0]["function"]["parameters"].clone(),
        }],
        options: ChatPreparationOptions {
            tool_choice: ToolChoice::Auto,
            enable_thinking: Some(false),
            add_generation_prompt: true,
            ..Default::default()
        },
    };
    let close = format!("\n<function={wire}>\n<parameter=query>\nParis\n</parameter>\n<parameter=limit>\n2\n</parameter>\n</function>\n</tool_call>");
    let pieces = ["<tool_call>", close.as_str()];
    let mut probe = model(None, &pieces);
    let first = probe
        .prepare_chat_text_input(history.clone())
        .unwrap()
        .count()
        .model_positions;
    let mut model = model(Some(first as u32), &pieces);
    let chat = model.prepare_chat_text_input(history.clone()).unwrap();
    let limits = DraftPrefillLimits {
        chunk: 32.try_into().unwrap(),
        tail: 4.try_into().unwrap(),
        retained_bytes: 1 << 20,
    };
    let mut events = vec![];
    let (output, ordinary) = model
        .generate_retaining_draft(
            GenerationRequest {
                input: PreparedChatInput::rendered_prompt(chat.chat()),
                settings: settings(),
                output_mode: OutputMode::Semantic,
                caller_stop_sequences: &[],
                control_handle: None,
                cancellation: Default::default(),
                on_event: |event| events.push(event),
            },
            model.begin_managed_draft(limits.chunk),
            limits.retained_bytes,
        )
        .unwrap();
    assert_eq!(output.finish_reason(), FinishReason::GrammarComplete);
    let id = events
        .iter()
        .find_map(|e| match e {
            SemanticEvent::ToolCallCompleted { id, name, .. } if name == original => {
                Some(id.clone())
            }
            _ => None,
        })
        .unwrap();
    let request = || GenerationRequest {
        input: PreparedChatInput::rendered_prompt(chat.chat()),
        settings: settings(),
        output_mode: OutputMode::Semantic,
        caller_stop_sequences: &[],
        control_handle: None,
        cancellation: Default::default(),
        on_event: |_| {},
    };
    let stop = oi_kit_inference_core::GenerationCancellationToken::new();
    let (finished, discarded) = model
        .generate_retaining_draft(
            GenerationRequest {
                input: request().input,
                settings: settings(),
                output_mode: OutputMode::Semantic,
                caller_stop_sequences: &[],
                control_handle: None,
                cancellation: stop.clone(),
                on_event: |event| {
                    if matches!(event, SemanticEvent::Finished { .. }) {
                        stop.cancel();
                    }
                },
            },
            model.begin_draft(),
            limits.retained_bytes,
        )
        .unwrap();
    assert_eq!(finished.token_ids(), output.token_ids());
    assert_eq!(finished.finish_reason(), output.finish_reason());
    assert_eq!(discarded.status(), DraftStatus::Cancelled);
    assert!(matches!(
        discarded.into_tool_turn(history.clone()),
        Err(ToolTurnError::NoCompletedTurn)
    ));
    let (unchanged, denied) = model
        .generate_retaining_draft(request(), model.begin_draft(), 0)
        .unwrap();
    assert_eq!(unchanged.token_ids(), output.token_ids());
    assert_eq!(denied.status(), DraftStatus::Budget);
    assert_eq!(denied.retained_bytes(), 0);
    // When only history fits the tool loop can still submit a normal request.
    let budget = ordinary.retained_bytes() - 1;
    let (_, limited) = model
        .generate_retaining_draft(request(), model.begin_draft(), budget)
        .unwrap();
    assert_eq!(limited.status(), DraftStatus::Budget);
    assert_eq!(limited.positions(), 0);
    assert!(limited.retained_bytes() <= budget);
    let history_only = limited.into_tool_turn(history.clone()).unwrap();
    assert!(history_only
        .request(&[ToolResult {
            tool_call_id: id.clone(),
            content: "Done".into(),
        }])
        .is_ok());
    let mut scoped = model.session();
    let (cancelled, discarded) = scoped
        .with_controlled_retaining_draft(
            request(),
            scoped.model().begin_draft(),
            limits.retained_bytes,
            Default::default(),
            |control| {
                control.step()?;
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(cancelled.finish_reason(), FinishReason::Cancelled);
    assert_eq!(discarded.status(), DraftStatus::Cancelled);
    assert!(matches!(
        discarded.into_tool_turn(history.clone()),
        Err(ToolTurnError::NoCompletedTurn)
    ));
    let (completed, controlled) = scoped
        .with_controlled_retaining_draft(
            request(),
            scoped.model().begin_draft(),
            limits.retained_bytes,
            Default::default(),
            |control| control.run(),
        )
        .unwrap();
    assert_eq!(completed.token_ids(), output.token_ids());

    for (handoff, edited) in [(ordinary, false), (controlled, true)] {
        assert_eq!(handoff.status(), DraftStatus::Ready);
        assert_eq!(handoff.positions(), first as usize + 1);
        let mut turn = handoff.into_tool_turn(history.clone()).unwrap();
        let mut results = [ToolResult {
            tool_call_id: "stale".into(),
            content: "Found two places. ".repeat(20),
        }];
        assert!(matches!(
            turn.request(&results),
            Err(ToolTurnError::CallMismatch { .. })
        ));
        results[0].tool_call_id = id.clone();
        let cancel = oi_kit_inference_core::GenerationCancellationToken::new();
        cancel.cancel();
        assert_eq!(
            model
                .advance_tool_turn(&mut turn, &results, settings(), limits, &cancel)
                .unwrap()
                .status,
            DraftStatus::Cancelled
        );
        let parts = [ToolResult {
            tool_call_id: id.clone(),
            content: vec![ChatPart::Text(results[0].content.clone())],
        }];
        let mut revision = turn.multimodal_revision(&parts);
        let mut retained = first as usize + 1;
        loop {
            let step = revision
                .advance(&mut model, settings(), limits, &Default::default())
                .unwrap();
            assert_eq!(step.reused, retained);
            assert!(step.computed > 0 && step.computed <= limits.chunk.get());
            retained += step.computed;
            if step.status == DraftStatus::Ready {
                break;
            }
            assert_eq!(step.status, DraftStatus::Pending);
        }
        drop(revision);
        assert!(turn.retained_bytes() <= limits.retained_bytes);
        if !edited {
            let full = model
                .prepare_chat_text_input(turn.request(&results).unwrap())
                .unwrap()
                .count()
                .model_positions as usize;
            let wider = DraftPrefillLimits {
                tail: 64.try_into().unwrap(),
                ..limits
            };
            let step = model
                .advance_tool_turn(&mut turn, &results, settings(), wider, &Default::default())
                .unwrap();
            assert!(step.discarded > 0);
            assert!(turn.positions() <= full - wider.tail.get());
            assert_eq!(step.reused + step.computed, turn.positions());
            retained = turn.positions();
        } else {
            results[0].content = "Replaced.".into();
        }
        let plain = model
            .prepare_chat_text_input(turn.request(&results).unwrap())
            .unwrap();
        let (submitted, draft) = if edited {
            let parts = [ToolResult {
                tool_call_id: id.clone(),
                content: vec![ChatPart::Text(results[0].content.clone())],
            }];
            model.finish_multimodal_tool_turn(turn, &parts).unwrap()
        } else {
            model.finish_tool_turn(turn, &results).unwrap()
        };
        let mut settings = settings();
        settings.overrides.max_new_tokens = Some(2);
        let (submitted_chat, payload) = submitted.into_parts();
        let submitted_input = payload.into_input(&model, &submitted_chat).unwrap();
        let mut events = Vec::new();
        let mut send = |input, draft| {
            let mut observed = vec![];
            let request = GenerationRequest {
                input,
                settings,
                output_mode: OutputMode::Semantic,
                caller_stop_sequences: &[],
                control_handle: None,
                cancellation: Default::default(),
                on_event: |event| observed.push(event),
            };
            let output = match draft {
                Some(draft) => model.generate_with_draft(request, draft),
                None => model.session().generate(request),
            }
            .unwrap();
            events.push(observed);
            output
        };
        let expected = send(PreparedChatInput::rendered_prompt(plain.chat()), None);
        let actual = send(submitted_input, Some(draft));
        assert_eq!(events[0], events[1]);
        assert_eq!(
            actual.stats().draft_prefix_tokens,
            if edited { 0 } else { retained }
        );
        assert_eq!(actual.token_ids(), expected.token_ids());
        assert_eq!(actual.finish_reason(), expected.finish_reason());
    }
}
