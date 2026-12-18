// Backends without RealtimeContextFactory must fail these recipes explicitly.
fn unsupported_realtime<T>() -> anyhow::Result<T> {
    anyhow::bail!(
        "{} does not support realtime sessions",
        crate::selected_device()?.backend()
    )
}

fn lfm3(_root: &std::path::Path) -> Result<()> {
    unsupported_realtime()
}

fn lfm3_gguf(_root: &std::path::Path, _encoding: Encoding, _omni: bool) -> Result<()> {
    unsupported_realtime()
}

fn moshi(_root: &std::path::Path, _personaplex: bool) -> Result<()> {
    unsupported_realtime()
}

fn bind_speech(
    _artifact: &oi_kit_inference::api::realtime::PreparedRealtimeArtifact,
    _options: &oi_kit_inference::api::realtime::RealtimeLoadOptions,
) -> anyhow::Result<Box<dyn oi_kit_inference::api::realtime::SpeechRealtimeSession>> {
    unsupported_realtime()
}
