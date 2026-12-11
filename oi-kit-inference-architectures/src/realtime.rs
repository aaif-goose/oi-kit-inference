//! Architecture-owned discovery and exact artifact preparation for realtime models.
//!
//! Configuration, tokenizer assets, checkpoint admission and source retention finish
//! before a backend is selected. Prepared artifacts never require network access.

use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

use crate::lfm3::audio::{ArtifactError as AudioArtifactError, PreparedAudio};
use crate::voicechat::{
    artifact::{
        AdmissionError, AdmittedVoiceChatSource, RetainedVoiceChatArtifacts, SplitSourceDigests,
        VoiceChatArtifactPlan,
    },
    assets::{
        PreparedVoiceChatAssets, VoiceChatAssetError, VoiceChatAssetRequest, VoiceChatAssetRole,
        VOICECHAT_ASSET_REQUESTS, VOICECHAT_BASE_MODEL,
    },
    checkpoint::{Component, GgufLayout},
    config::VoiceChatConfig,
    controls::VOICECHAT_INTEGER_BUFFERS,
};
use crate::{configuration::resolve_model_identity, moshi::MoshiPreparationPlan, ModelKind};

/// Physical model sources. Split containers retain explicit component ownership.
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
#[serde(tag = "format", rename_all = "snake_case", deny_unknown_fields)]
pub enum RealtimeArtifactSource {
    /// A SafeTensors file, indexed directory, or model artifact directory.
    #[serde(rename = "safetensors")]
    SafeTensors {
        /// Exact file or directory.
        path: PathBuf,
    },
    /// One complete GGUF container.
    Gguf {
        /// Exact complete container.
        path: PathBuf,
    },
    /// Published LFM3 Audio GGUF pair.
    AudioGguf {
        /// Exact language container.
        backbone: PathBuf,
        /// Exact speech input, depth and codec decoder container.
        projector: PathBuf,
    },
    /// Published component GGUF containers and an explicit complete companion.
    SplitGguf {
        /// Perception encoder container.
        perception: PathBuf,
        /// Language backbone container.
        backbone: PathBuf,
        /// Function channel container.
        function_head: PathBuf,
        /// TTS and codec decoder container.
        tts: PathBuf,
        /// Complete source supplying absent RNNT and codec encoder components.
        companion: PathBuf,
    },
}

/// Local immutable auxiliary assets, resolved and retained during preparation.
#[derive(Debug, Clone, Default)]
pub struct RealtimeAssetDirectories {
    /// Model configuration and model-specific tokenizers. SafeTensors defaults
    /// to its directory; GGUF and split sources require this explicit directory.
    pub model: Option<PathBuf>,
    /// Referenced text backbone configuration and tokenizer snapshot.
    pub text_backbone: Option<PathBuf>,
}

/// Backend-independent input to realtime discovery and preparation.
#[derive(Debug, Clone)]
pub struct RealtimeArtifactRequest {
    /// Physical checkpoint sources.
    pub source: RealtimeArtifactSource,
    /// Auxiliary asset roots.
    pub assets: RealtimeAssetDirectories,
    /// Explicit directory and byte budget for file-backed prepared weights.
    pub prepared_checkpoint_cache:
        Option<oi_kit_inference_checkpoint::prepared_cache::PreparedCheckpointCachePolicy>,
}
impl RealtimeArtifactRequest {
    /// Prepares assets colocated with a SafeTensors model directory or file.
    pub fn safetensors(path: impl AsRef<Path>) -> Self {
        Self {
            source: RealtimeArtifactSource::SafeTensors {
                path: path.as_ref().to_owned(),
            },
            assets: RealtimeAssetDirectories::default(),
            prepared_checkpoint_cache: None,
        }
    }

    /// Prepares an exact Audio GGUF pair and its explicit publisher asset directory.
    pub fn audio_gguf(
        backbone: impl Into<PathBuf>,
        projector: impl Into<PathBuf>,
        model_assets: impl Into<PathBuf>,
    ) -> Self {
        Self {
            source: RealtimeArtifactSource::AudioGguf {
                backbone: backbone.into(),
                projector: projector.into(),
            },
            assets: RealtimeAssetDirectories {
                model: Some(model_assets.into()),
                text_backbone: None,
            },
            prepared_checkpoint_cache: None,
        }
    }
}

/// Exact architecture-owned artifacts accepted by realtime loading.
pub enum PreparedRealtimeArtifact {
    /// Moshi and PersonaPlex normalized checkpoint and binding recipes.
    Moshi(MoshiPreparationPlan),
    /// VoiceChat component stores, preprocessing and auxiliary assets.
    VoiceChat(RetainedVoiceChatArtifacts),
    /// LFM3 Audio model and retained speech synthesis sources.
    Lfm3Audio(Box<PreparedAudio>),
}
impl PreparedRealtimeArtifact {
    /// Discovered architecture identity.
    pub const fn family(&self) -> ModelKind {
        match self {
            Self::Moshi(_) => ModelKind::Moshi,
            Self::VoiceChat(_) => ModelKind::VoiceChat,
            Self::Lfm3Audio(_) => ModelKind::Lfm3Audio,
        }
    }
    /// Dispatches backend-independent preparation through an exhaustive visitor.
    pub fn visit<'a, V: RealtimeArtifactVisitor<'a>>(
        &'a self,
        visitor: V,
    ) -> Result<V::Output, V::Error> {
        match self {
            Self::Moshi(plan) => visitor.moshi(plan),
            Self::VoiceChat(artifacts) => visitor.voicechat(artifacts),
            Self::Lfm3Audio(artifact) => visitor.lfm3_audio(artifact),
        }
    }
}

/// Typed realization of an already discovered realtime architecture.
pub trait RealtimeArtifactVisitor<'a>: Sized {
    /// Common output retained by the caller.
    type Output;
    /// Caller-owned portable error.
    type Error;
    /// Uses the exact Moshi-family preparation.
    fn moshi(self, preparation: &'a MoshiPreparationPlan) -> Result<Self::Output, Self::Error>;
    /// Uses the exact Audio model, processor, tokenizer and codec sources.
    fn lfm3_audio(self, artifact: &'a PreparedAudio) -> Result<Self::Output, Self::Error>;
    /// Uses the exact VoiceChat component stores and assets.
    fn voicechat(
        self,
        artifacts: &'a RetainedVoiceChatArtifacts,
    ) -> Result<Self::Output, Self::Error>;
}

/// A realtime request rejected before native resource construction.
#[derive(Debug, thiserror::Error)]
pub enum RealtimePreparationError {
    /// A required local auxiliary source is absent.
    #[error("realtime preparation requires the {0} asset directory")]
    MissingAssetDirectory(&'static str),
    /// The discovered model uses another execution protocol.
    #[error("model family {0:?} does not use realtime execution")]
    NotRealtime(ModelKind),
    /// The selected storage layout is not declared by the discovered family.
    #[error("model family {0:?} does not admit this realtime source layout")]
    SourceLayout(ModelKind),
    /// Generic model identity or configuration admission failed.
    #[error(transparent)]
    Configuration(#[from] oi_kit_inference_core::artifact::ArtifactError),
    /// Reading a local configuration failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// Local configuration is not JSON.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// Moshi-family preparation failed.
    #[error(transparent)]
    Moshi(#[from] crate::moshi::MoshiPreparationError),
    /// VoiceChat component admission or retention failed.
    #[error(transparent)]
    VoiceChat(#[from] AdmissionError),
    /// Referenced VoiceChat auxiliary assets failed exact validation.
    #[error(transparent)]
    VoiceChatAssets(#[from] VoiceChatAssetError),
    /// LFM3 Audio checkpoint or companion admission failed.
    #[error(transparent)]
    Lfm3Audio(#[from] AudioArtifactError),
}

/// Discovers a realtime family, admits its exact sources and retains its assets.
/// Learned tensors remain lazy; bounded control and preprocessing buffers needed
/// for cold admission may be read. Construction consumes only this retained result.
pub fn prepare_realtime_model(
    request: &RealtimeArtifactRequest,
) -> Result<PreparedRealtimeArtifact, RealtimePreparationError> {
    prepare_realtime_model_with_pins(request, None, None)
}

/// Independently trusted auxiliary and control-buffer pins for a local VoiceChat snapshot.
///
/// The application supplies this policy outside the checkpoint directory. It applies
/// to the complete SafeTensors and GGUF layouts with the published VoiceChat architecture.
#[derive(Debug, Clone)]
pub struct VoiceChatArtifactManifest {
    /// Exact assets in the same role order as the published asset contract.
    pub assets: [VoiceChatAssetRequest; 7],
    /// SHA-256 digests in the same order as the published integer-buffer contract.
    pub control_sha256: [&'static str; 6],
}

/// Independently trusted auxiliary, tokenizer and control evidence for split VoiceChat.
#[derive(Debug, Clone)]
pub struct VoiceChatSplitArtifactManifest {
    /// Auxiliary and canonical control identity shared with complete checkpoints.
    pub complete: VoiceChatArtifactManifest,
    /// SHA-256 of ordered token strings, merge strings, token types, and the chat template.
    /// String sequences hash their LE u64 count followed by LE u64 lengths and UTF-8 bytes.
    /// Type sequences hash their LE u64 count followed by LE i64 values.
    pub tokenizer_sha256: [&'static str; 4],
    /// SHA-256 of split character IDs and offsets as canonical little-endian i64 values.
    pub character_sha256: [&'static str; 2],
}

/// Prepares a complete VoiceChat artifact using independently trusted local pins.
///
/// Ordinary realtime preparation uses the built-in release pins. Both entry points
/// enforce the same architecture geometry, source contracts and host asset semantics.
pub fn prepare_voicechat_model_with_manifest(
    request: &RealtimeArtifactRequest,
    manifest: &VoiceChatArtifactManifest,
) -> Result<PreparedRealtimeArtifact, RealtimePreparationError> {
    prepare_realtime_model_with_pins(request, Some(manifest), None)
}

/// Prepares all split VoiceChat components under independently trusted local pins.
pub fn prepare_voicechat_split_model_with_manifest(
    request: &RealtimeArtifactRequest,
    manifest: &VoiceChatSplitArtifactManifest,
) -> Result<PreparedRealtimeArtifact, RealtimePreparationError> {
    if !matches!(&request.source, RealtimeArtifactSource::SplitGguf { .. }) {
        return Err(RealtimePreparationError::SourceLayout(ModelKind::VoiceChat));
    }
    prepare_realtime_model_with_pins(request, Some(&manifest.complete), Some(manifest))
}

fn prepare_realtime_model_with_pins(
    request: &RealtimeArtifactRequest,
    manifest: Option<&VoiceChatArtifactManifest>,
    split_manifest: Option<&VoiceChatSplitArtifactManifest>,
) -> Result<PreparedRealtimeArtifact, RealtimePreparationError> {
    if manifest.is_some()
        && split_manifest.is_none()
        && !matches!(
            &request.source,
            RealtimeArtifactSource::SafeTensors { .. } | RealtimeArtifactSource::Gguf { .. }
        )
    {
        return Err(RealtimePreparationError::SourceLayout(ModelKind::VoiceChat));
    }
    let default_model = match &request.source {
        RealtimeArtifactSource::SafeTensors { path } => Some(if path.is_dir() {
            path.as_path()
        } else {
            path.parent().unwrap_or(Path::new("."))
        }),
        _ => None,
    };
    let model_root = request
        .assets
        .model
        .as_deref()
        .or(default_model)
        .ok_or(RealtimePreparationError::MissingAssetDirectory("model"))?;
    let config_bytes = match std::fs::read(model_root.join("config.json")) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            if let (None, RealtimeArtifactSource::SafeTensors { path }, None) =
                (manifest, &request.source, &request.assets.model)
            {
                // Released native Moshi has no configuration document. Its complete
                // strict header schema is the identity contract, not the directory name.
                return Ok(PreparedRealtimeArtifact::Moshi(
                    crate::moshi::prepare_artifact(path, None)?,
                ));
            }
            return Err(error.into());
        }
        Err(error) => return Err(error.into()),
    };
    let config: serde_json::Value = serde_json::from_slice(&config_bytes)?;
    let family = resolve_model_identity(&config)?.kind;
    if manifest.is_some() && family != ModelKind::VoiceChat {
        return Err(RealtimePreparationError::SourceLayout(family));
    }
    match family {
        ModelKind::Moshi => {
            let RealtimeArtifactSource::SafeTensors { path } = &request.source else {
                return Err(RealtimePreparationError::SourceLayout(family));
            };
            Ok(PreparedRealtimeArtifact::Moshi(
                crate::moshi::prepare_artifact(path, Some(&config))?,
            ))
        }
        ModelKind::Lfm3Audio => {
            let prepared = match &request.source {
                RealtimeArtifactSource::SafeTensors { path } => {
                    PreparedAudio::open_source(path, model_root, &config, 2)?
                }
                RealtimeArtifactSource::AudioGguf {
                    backbone,
                    projector,
                } => PreparedAudio::open_gguf_source(
                    backbone,
                    projector,
                    model_root,
                    &config,
                    2,
                    request.prepared_checkpoint_cache.as_ref(),
                )?,
                _ => return Err(RealtimePreparationError::SourceLayout(family)),
            };
            Ok(PreparedRealtimeArtifact::Lfm3Audio(Box::new(prepared)))
        }
        ModelKind::VoiceChat => {
            let architecture =
                VoiceChatConfig::from_value(&config).map_err(AdmissionError::from)?;
            let text_root = request.assets.text_backbone.as_deref().ok_or(
                RealtimePreparationError::MissingAssetDirectory("text backbone"),
            )?;
            let mut config_bytes = Some(config_bytes);
            let requests = manifest.map_or(&VOICECHAT_ASSET_REQUESTS, |pins| &pins.assets);
            let assets = PreparedVoiceChatAssets::resolve_pinned(requests, |asset| {
                if asset.role == VoiceChatAssetRole::Configuration {
                    return Ok(config_bytes.take().expect("configuration requested once"));
                }
                let root = if VOICECHAT_ASSET_REQUESTS
                    .iter()
                    .any(|role| role.role == asset.role && role.model == VOICECHAT_BASE_MODEL)
                {
                    text_root
                } else {
                    model_root
                };
                std::fs::read(root.join(asset.filename))
            })?;
            let complete = |path: &Path| {
                if path
                    .extension()
                    .is_some_and(|extension| extension == "gguf")
                {
                    AdmittedVoiceChatSource::gguf(path, &architecture, GgufLayout::Complete)
                } else {
                    AdmittedVoiceChatSource::safetensors(path, &architecture)
                }
            };
            let (sources, companion) = match &request.source {
                RealtimeArtifactSource::SafeTensors { path } => (
                    vec![AdmittedVoiceChatSource::safetensors(path, &architecture)?],
                    None,
                ),
                RealtimeArtifactSource::Gguf { path } => (
                    vec![AdmittedVoiceChatSource::gguf(
                        path,
                        &architecture,
                        GgufLayout::Complete,
                    )?],
                    None,
                ),
                RealtimeArtifactSource::AudioGguf { .. } => {
                    return Err(RealtimePreparationError::SourceLayout(family));
                }
                RealtimeArtifactSource::SplitGguf {
                    perception,
                    backbone,
                    function_head,
                    tts,
                    companion,
                } => (
                    [
                        (perception, GgufLayout::Perception),
                        (backbone, GgufLayout::Backbone),
                        (function_head, GgufLayout::FunctionHead),
                        (tts, GgufLayout::Tts),
                    ]
                    .into_iter()
                    .map(|(path, layout)| {
                        AdmittedVoiceChatSource::gguf(path, &architecture, layout)
                    })
                    .collect::<Result<Vec<_>, _>>()?,
                    Some(complete(companion)?),
                ),
            };
            let required = BTreeSet::from([
                Component::Perception,
                Component::Backbone,
                Component::FunctionHead,
                Component::Rnnt,
                Component::Tts,
                Component::CodecEncoder,
                Component::CodecDecoder,
                Component::CodecQuantizer,
                Component::Controls,
            ]);
            let mut controls = VOICECHAT_INTEGER_BUFFERS;
            if let Some(pins) = manifest {
                for (control, digest) in controls.iter_mut().zip(pins.control_sha256) {
                    control.sha256 = digest;
                }
            }
            let plan = VoiceChatArtifactPlan::new(&architecture, sources, companion, required)?;
            let reader_capacity = plan.concurrent_reader_capacity();
            let artifacts = plan.retain_with_controls(
                assets,
                reader_capacity,
                request.prepared_checkpoint_cache.as_ref(),
                &controls,
                split_manifest.map(|manifest| SplitSourceDigests {
                    tokenizer: &manifest.tokenizer_sha256,
                    character: &manifest.character_sha256,
                }),
            )?;
            Ok(PreparedRealtimeArtifact::VoiceChat(artifacts))
        }
        other => Err(RealtimePreparationError::NotRealtime(other)),
    }
}
