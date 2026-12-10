use anyhow::{ensure, Context, Result};
use oi_kit_inference::api::{
    inspect_artifact, ArtifactSource, ChatInputRequest, ChatMessage, ChatPart, GenerationRequest,
    OutputMode, PreparedChatGenerationSettings, PreparedChatInput, PreparedTextModel,
};
use super::backend;
use oi_kit_inference_core::{DraftingPlan, ExecutionPlan, GenerationConfigOverrides};
use std::{fs, path::Path};

pub(super) fn compare_embedded(path: &Path, max_draft_tokens: usize) -> Result<()> {
    compare(
        path,
        DraftingPlan::Embedded {
            max_draft_tokens,
            lookahead: false,
            adaptive_lookahead: false,
        },
    )
}

pub(super) fn compare_standalone_mtp(path: &Path, draft: &Path) -> Result<()> {
    use oi_kit_inference_core::{artifact::CompanionSelection, ArtifactCompanionRole};

    let role = ArtifactCompanionRole::Named("deepseek-v4-draft".into());
    for (selection, expected) in [
        (CompanionSelection::Explicit(draft.to_path_buf()), true),
        (CompanionSelection::Disabled, false),
    ] {
        let inspection =
            inspect_artifact(&ArtifactSource::new(path).with_companion(role.clone(), selection))?;
        ensure!(
            inspection
                .architecture_plan()
                .prediction_target_projection()?
                .is_some()
                == expected,
            "unexpected standalone MTP companion selection"
        );
    }
    compare_embedded(path, 1)
}

pub(super) fn compare_assistant(path: &Path, assistant: &Path) -> Result<()> {
    compare(
        path,
        DraftingPlan::External {
            model: assistant
                .to_str()
                .context("assistant path is not UTF-8")?
                .to_owned(),
            residency: Default::default(),
            placement: oi_kit_inference_core::DraftPlacementPlan::Target,
            max_draft_tokens: 3,
            lookahead: false,
            adaptive_lookahead: false,
        },
    )
}

fn compare(path: &Path, drafting: DraftingPlan) -> Result<()> {
    compare_with_prediction_source(path, drafting, None)
}

pub(super) fn compare_prediction_source(
    path: &Path,
    source: &Path,
    max_draft_tokens: usize,
) -> Result<()> {
    compare_with_prediction_source(
        path,
        DraftingPlan::Embedded {
            max_draft_tokens,
            lookahead: false,
            adaptive_lookahead: false,
        },
        Some(source),
    )
}

fn compare_with_prediction_source(
    path: &Path,
    drafting: DraftingPlan,
    source: Option<&Path>,
) -> Result<()> {
    let chat_template = path.join("chat_template.jinja");
    if path.is_dir() && !chat_template.exists() {
        fs::write(chat_template, "{{ messages[0].content }}")?;
    }
    let (device, factory) = backend::selection()?;
    let target = ExecutionPlan::fully_resident(device);
    let mut drafting = target.clone().with_drafting(drafting);
    if let Some(source) = source {
        drafting = drafting.with_prediction_source(source);
    }
    let load = |plan: &ExecutionPlan| -> Result<_> {
        let artifact = inspect_artifact(&ArtifactSource::new(path))?;
        Ok(
            PreparedTextModel::from_artifact(artifact, Default::default())?
                .select_execution_plan(&factory, plan, Default::default())?
                .load()?,
        )
    };
    let input = || ChatInputRequest {
        messages: vec![ChatMessage::User(vec![ChatPart::Text(
            "ABCDEFGHIJKLM".into(),
        )])],
        ..Default::default()
    };
    let settings = PreparedChatGenerationSettings {
        overrides: GenerationConfigOverrides {
            max_new_tokens: Some(8),
            temperature: Some(0.0),
            ..Default::default()
        },
        ..Default::default()
    };
    let prefix = || vec![1, 17, 7, 4, 17, 5, 6, 8, 41, 12, 31, 33, 14];
    let mut baseline = load(&target)?;
    let (chat, _) = baseline
        .model_mut()
        .prepare_chat_input(input())?
        .into_parts();
    let expected = baseline.generate(GenerationRequest {
        input: PreparedChatInput::token_ids(&chat, prefix()),
        output_mode: OutputMode::Text,
        settings,
        caller_stop_sequences: &[],
        cancellation: Default::default(),
        control_handle: None,
        on_event: |_| {},
    })?;
    drop(baseline);
    let mut session = load(&drafting)?;
    let (chat, _) = session
        .model_mut()
        .prepare_chat_input(input())?
        .into_parts();
    let actual = session.with_controlled(
        GenerationRequest {
            input: PreparedChatInput::token_ids(&chat, prefix()),
            output_mode: OutputMode::Text,
            settings,
            caller_stop_sequences: &[],
            cancellation: Default::default(),
            control_handle: None,
            on_event: |_| {},
        },
        Default::default(),
        |advance| {
            advance.step()?;
            advance.run()
        },
    )?;
    let stats = actual
        .stats()
        .drafting
        .as_ref()
        .context("predictor did not run")?;
    ensure!(
        stats.rounds() > 0 && stats.draft_tokens() > 0,
        "expected the target to verify at least one proposal"
    );
    ensure!(
        actual.token_ids == expected.token_ids && actual.finish_reason == expected.finish_reason,
        "greedy target output changed during draft verification"
    );
    println!(
        "compared {} speculative rounds, {} proposals",
        stats.rounds(),
        stats.draft_tokens()
    );
    Ok(())
}
