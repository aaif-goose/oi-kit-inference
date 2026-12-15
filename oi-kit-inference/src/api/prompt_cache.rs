//! Automatic reuse and publication for local plain-text generation.
use super::{LoadedModel, PreparedChatError};
use oi_kit_inference_core::{
    cache::{
        prompt_cache_token_fingerprint, PromptCacheDescriptor, PromptCacheModelIdentity,
        PromptCacheOptions, PromptCacheRead, PromptCacheStore, PromptCacheStoreError,
    },
    AutomaticPromptCacheSession, BackendFailure, GenerationCancellationToken, ModelRuntime,
    PrefillChunkPolicy, TextExecutionSession, TextGenerationBackend, TextGenerationConfig,
};
use std::time::{Duration, Instant};

/// Metadata for generation using a configured prompt-cache store.
#[derive(Debug, Clone, Default)]
pub struct PromptCacheStats {
    /// Complete input extent before cache reuse.
    pub input_tokens: usize,
    /// Exact prefix restored without replay.
    pub reused_tokens: usize,
    /// Time spent looking up, restoring, and publishing cache state.
    pub prefill_time: Duration,
    /// Time spent finding a compatible prefix and preparing its descriptor.
    pub lookup_time: Duration,
    /// Time spent importing a matched prefix.
    pub restore_time: Duration,
    /// Time spent estimating, reserving, exporting and publishing state.
    pub publication_time: Duration,
    /// Store bytes retained after publication.
    pub retained_bytes: u64,
    /// Estimated export cost before the store admits the exact staging reservation.
    pub capture_estimate_bytes: Option<u64>,
}
/// Retains the exact operations proved when the application attaches a store.
pub(super) struct AttachedPromptCache<B: TextGenerationBackend, S: TextExecutionSession<B>> {
    checkpoint: String,
    prefix_boundaries: bool,
    pub(super) store: Box<dyn PromptCacheStore>,
    identity: fn(&ModelRuntime<B, S>) -> Result<PromptCacheModelIdentity, BackendFailure>,
    fingerprint: fn(&ModelRuntime<B, S>, &[u32]) -> Result<String, BackendFailure>,
    restore: fn(
        &mut ModelRuntime<B, S>,
        &dyn PromptCacheRead,
        &PromptCacheDescriptor,
        &[u32],
    ) -> Result<oi_kit_inference_core::cache::PromptCacheManifest, BackendFailure>,
    estimate: fn(&ModelRuntime<B, S>) -> Result<Option<u64>, BackendFailure>,
    save: fn(
        &mut ModelRuntime<B, S>,
        &dyn PromptCacheStore,
        PromptCacheDescriptor,
        &[u32],
        &PromptCacheOptions,
    ) -> Result<oi_kit_inference_core::cache::PromptCacheManifest, BackendFailure>,
}

pub(super) type Promotion<'a, B, S> = Box<
    dyn FnOnce(
            &mut ModelRuntime<B, S>,
            &mut PromptCacheRun<'a, B, S>,
            &GenerationCancellationToken,
        ) -> Result<(), PreparedChatError>
        + 'a,
>;

pub(super) struct PromptCacheRun<'a, B: TextGenerationBackend, S: TextExecutionSession<B>> {
    attached: &'a AttachedPromptCache<B, S>,
    pub(super) stats: PromptCacheStats,
    publication: Option<(u64, Vec<u32>)>,
    pub(super) promotion: Option<Promotion<'a, B, S>>,
}

impl<B: TextGenerationBackend, S: TextExecutionSession<B>> PromptCacheRun<'_, B, S> {
    pub(super) fn needs_promotion(&self) -> bool {
        self.publication.is_none()
    }

    pub(super) fn publish_prefix(
        &mut self,
        runtime: &mut ModelRuntime<B, S>,
        cancel: &GenerationCancellationToken,
        prefix: Vec<u32>,
    ) -> Result<(), PreparedChatError> {
        self.publication = Some((0, prefix));
        self.publish(runtime, cancel)
    }

    pub(super) fn publication_due(&self, step: u64, cancel: &GenerationCancellationToken) -> bool {
        !cancel.is_cancelled()
            && self
                .publication
                .as_ref()
                .is_some_and(|(expected, _)| step == *expected)
    }

    pub(super) fn publish(
        &mut self,
        runtime: &mut ModelRuntime<B, S>,
        cancel: &GenerationCancellationToken,
    ) -> Result<(), PreparedChatError> {
        if cancel.is_cancelled() {
            return Ok(());
        }
        let Some((_, prefix)) = self.publication.take() else {
            return Ok(());
        };
        let started = Instant::now();
        self.stats.capture_estimate_bytes = (self.attached.estimate)(runtime)
            .map_err(PreparedChatError::Backend)?
            .and_then(oi_kit_inference_runtime::prompt_cache_export_allowance);
        let identity = (self.attached.identity)(runtime).map_err(PreparedChatError::Backend)?;
        let descriptor = self.attached.descriptor(runtime, identity, &prefix)?;
        let options = PromptCacheOptions::new(None, true)
            .map_err(backend)?
            .with_cancellation(cancel.clone());
        if !cancel.is_cancelled() {
            match (self.attached.save)(
                runtime,
                &*self.attached.store,
                descriptor,
                &prefix,
                &options,
            ) {
                Ok(_) => {}
                Err(error) if PromptCacheStoreError::publication_declined(&error) => {}
                Err(error) => return Err(PreparedChatError::Backend(error)),
            }
        }
        let elapsed = started.elapsed();
        self.stats.publication_time += elapsed;
        self.stats.prefill_time += elapsed;
        self.stats.retained_bytes = self.attached.store.retained_bytes();
        Ok(())
    }
}

impl<B: TextGenerationBackend, S: TextExecutionSession<B>> AttachedPromptCache<B, S> {
    pub(super) fn eligible(runtime: &ModelRuntime<B, S>, config: &TextGenerationConfig) -> bool {
        Self::live_eligible(runtime, config)
            && !runtime.session().supports_block_refinement()
            && matches!(
                config
                    .decoding_mode()
                    .unwrap_or_else(|| runtime.session().default_decoding_mode()),
                oi_kit_inference_core::decoding::DecodingMode::Autoregressive
            )
    }

    pub(super) fn live_eligible(
        runtime: &ModelRuntime<B, S>,
        config: &TextGenerationConfig,
    ) -> bool {
        (config.prefill_chunk_policy() != PrefillChunkPolicy::Unchunked
            || runtime.session().prefill_invocation_limit().is_some())
            && config.sampling().max_new_tokens != Some(0)
            && config.refinement_canvas().is_none()
            && runtime.session().active_parameter_overlay().is_none()
            && runtime.session().text_prefill_chunking_support().is_ok()
    }

    fn descriptor(
        &self,
        runtime: &ModelRuntime<B, S>,
        identity: PromptCacheModelIdentity,
        prefix: &[u32],
    ) -> Result<PromptCacheDescriptor, PreparedChatError> {
        PromptCacheDescriptor::from_model_identity(
            identity,
            &self.checkpoint,
            (self.fingerprint)(runtime, prefix).map_err(PreparedChatError::Backend)?,
            1,
        )
        .map_err(backend)
    }

    fn restore_prefix(
        &self,
        runtime: &mut ModelRuntime<B, S>,
        identity: PromptCacheModelIdentity,
        tokens: &[u32],
        stats: &mut PromptCacheStats,
        minimum: usize,
        draft_budget: Option<u64>,
    ) -> Result<usize, PreparedChatError> {
        let started = Instant::now();
        let Some(read) = self.store.open_longest(&mut |manifest| {
            let n = manifest.total_prefix_tokens;
            if manifest.checkpoint_fingerprint != self.checkpoint
                || n <= minimum
                || n >= tokens.len()
                || manifest.prefix_sha256 != prompt_cache_token_fingerprint(&tokens[..n])
            {
                return Ok(false);
            }
            // Reject oversized candidates before reading any shards. The
            // installed state is measured separately after restoration.
            if let Some(budget) = draft_budget {
                let payload = manifest
                    .blocks
                    .iter()
                    .map(|b| b.logical_bytes)
                    .chain(manifest.state_tensors.iter().map(|t| t.logical_bytes))
                    .try_fold((n as u64).saturating_mul(4), u64::checked_add);
                if payload.is_none_or(|bytes| bytes > budget) {
                    return Ok(false);
                }
            }
            let descriptor = self
                .descriptor(runtime, identity.clone(), &tokens[..n])
                .map_err(PromptCacheStoreError::from_error)?;
            Ok(manifest
                .validate_compatibility(&descriptor, &tokens[..n])
                .is_ok())
        })?
        else {
            stats.lookup_time = started.elapsed();
            return Ok(0);
        };
        let n = read.manifest().total_prefix_tokens;
        let descriptor = self.descriptor(runtime, identity, &tokens[..n])?;
        stats.lookup_time = started.elapsed();
        let started = Instant::now();
        (self.restore)(runtime, &*read, &descriptor, &tokens[..n])
            .map_err(PreparedChatError::Backend)?;
        stats.restore_time = started.elapsed();
        Ok(n)
    }

    pub(super) fn lookup(
        &self,
        runtime: &mut ModelRuntime<B, S>,
        tokens: &[u32],
        minimum: usize,
        draft_budget: Option<u64>,
        stats: &mut PromptCacheStats,
    ) -> Result<Option<usize>, PreparedChatError> {
        if !self.prefix_boundaries {
            return Ok(None);
        }
        let identity = (self.identity)(runtime).map_err(PreparedChatError::Backend)?;
        let topology = identity.topology();
        if [topology.stage(), topology.shard(), topology.addressable()]
            .into_iter()
            .flatten()
            .any(|(size, _)| size > 1)
        {
            return Ok(None);
        }
        self.restore_prefix(runtime, identity, tokens, stats, minimum, draft_budget)
            .map(Some)
    }

    pub(super) fn plan_publication(
        &self,
        runtime: &ModelRuntime<B, S>,
        config: &mut TextGenerationConfig,
        tokens: &[u32],
        reused: usize,
        stats: PromptCacheStats,
    ) -> PromptCacheRun<'_, B, S> {
        let remaining = tokens.len() - reused;
        let policy = config.prefill_chunk_policy();
        let mut limit = runtime.effective_prefill_chunk(policy, Some(remaining), reused);
        if policy.automatic_reserve_bytes().is_some() {
            // Keep the final score-producing token in the suffix. Align larger
            // captures so a re-rendered chat trailer can still match the prefix.
            let boundary = remaining.saturating_sub(1) / 64 * 64;
            let boundary = if reused == 0 && boundary == 0 {
                remaining / 2
            } else {
                boundary
            };
            if let Some(boundary) = std::num::NonZeroUsize::new(boundary) {
                limit = limit.min(boundary);
            }
        }
        *config = config
            .clone()
            .with_prefill_chunk_policy(PrefillChunkPolicy::Bounded(limit));
        let chunk = limit.get();
        let chunks = remaining.saturating_sub(1) / chunk;
        PromptCacheRun {
            attached: self,
            promotion: None,
            publication: (chunks != 0)
                .then(|| (chunks as u64, tokens[..reused + chunks * chunk].to_vec())),
            stats: PromptCacheStats {
                input_tokens: tokens.len(),
                retained_bytes: self.store.retained_bytes(),
                ..stats
            },
        }
    }
}

fn backend(error: impl std::error::Error + Send + Sync + 'static) -> PreparedChatError {
    PreparedChatError::Backend(oi_kit_inference_core::BackendFailure::from_error(error))
}
impl<B: TextGenerationBackend, S: TextExecutionSession<B> + AutomaticPromptCacheSession<B>>
    LoadedModel<B, S>
{
    /// Uses the same prompt-cache format and import/export path with any store.
    /// Attachment requires persistence in the selected session. Request it at
    /// load time with `with_prompt_cache_persistence(true)`.
    /// The fingerprint must identify the exact admitted checkpoint. It is also
    /// used for directory stores across loads; a model path alone is insufficient
    /// if its contents can change. Supply the full prompt to generation.
    /// Automatic reuse applies to local plain text with
    /// bounded autoregressive prefill and no activation capture or edits.
    pub fn set_prompt_cache_store(
        &mut self,
        checkpoint_fingerprint: impl Into<String>,
        store: Box<dyn PromptCacheStore>,
    ) -> Result<(), PreparedChatError> {
        let checkpoint = checkpoint_fingerprint.into();
        if checkpoint.trim().is_empty() {
            return Err(oi_kit_inference_core::cache::PromptCacheStoreError::Cache(
                oi_kit_inference_core::cache::PromptCacheError::Malformed(
                    "empty checkpoint fingerprint".into(),
                ),
            )
            .into());
        }
        S::require_prompt_cache_persistence(&self.runtime).map_err(PromptCacheStoreError::Cache)?;
        S::prompt_cache_model_identity(&self.runtime).map_err(PreparedChatError::Backend)?;
        self.prompt_cache_store = Some(AttachedPromptCache {
            checkpoint,
            prefix_boundaries: self.runtime.session().has_prompt_cache_prefix_boundaries(),
            store,
            identity: S::prompt_cache_model_identity,
            fingerprint: S::prompt_cache_prefix_fingerprint,
            restore: S::restore_prompt_cache,
            estimate: S::estimate_prompt_cache_state,
            save: S::save_prompt_cache,
        });
        Ok(())
    }
    /// Configured store, including its explicit capture allowance and retained bytes.
    pub fn prompt_cache_store(&self) -> Option<&dyn PromptCacheStore> {
        self.prompt_cache_store.as_ref().map(|cache| &*cache.store)
    }
    /// Disables automatic reuse and releases this model's store owner.
    pub fn remove_prompt_cache_store(&mut self) {
        self.prompt_cache_store = None;
    }
}
