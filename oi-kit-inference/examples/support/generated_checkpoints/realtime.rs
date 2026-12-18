#[path = "audio.rs"]
mod audio;
#[path = "categorical.rs"]
mod categorical;

use audio::{lfm3, lfm3_gguf};
use categorical::moshi;

fn bind_speech(
    artifact: &oi_kit_inference::api::realtime::PreparedRealtimeArtifact,
    options: &oi_kit_inference::api::realtime::RealtimeLoadOptions,
) -> anyhow::Result<Box<dyn oi_kit_inference::api::realtime::SpeechRealtimeSession>> {
    use oi_kit_inference::api::realtime::{bind_realtime, prepare_realtime, RealtimeSession};
    let (device, factory) = backend::selection()?;
    let selected = prepare_realtime(&factory, artifact, options)?;
    let report = selected
        .speech_residency_report()
        .context("missing VoiceChat residency report")?;
    println!(
        "selected VoiceChat facade resources, {} device bytes",
        report.device_parameter_bytes
    );
    let RealtimeSession::Speech(session) = bind_realtime(selected, &device)? else {
        anyhow::bail!("VoiceChat facade did not bind a speech session");
    };
    Ok(session)
}
