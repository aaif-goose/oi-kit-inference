//! Portable external drafting cache and observer ownership.

use crate::{SpeculativeCaptureEnvelope, SpeculativeCaptureMetadata, SpeculativeIdentity};

/// Content identity of one lane boundary. Replaying a different suffix creates
/// a fresh publication even if its final input count matches an older one.
#[derive(Clone, Debug)]
pub(super) struct InputPublication(std::rc::Rc<()>);
impl InputPublication {
    fn new() -> Self {
        Self(std::rc::Rc::new(()))
    }
    pub(super) fn same(&self, other: &Self) -> bool {
        std::rc::Rc::ptr_eq(&self.0, &other.0)
    }
}

/// Portable external target-cache envelope.
///
/// The native cache remains opaque. Prepared-input ownership, the selected realization, and the
/// committed target frontier are portable lifecycle state and therefore live above every backend.
pub struct ExternalAssistantCache<C> {
    native: C,
    selected: crate::SelectedSpeculativeRealization,
    prepared_input: Option<SpeculativeIdentity>,
    frontier: u64,
    lane: InputPublication,
    publication: InputPublication,
}

impl<C> ExternalAssistantCache<C> {
    /// Couples one opaque native cache to the realization selected before materialization.
    pub fn new(native: C, selected: crate::SelectedSpeculativeRealization) -> Self {
        Self {
            native,
            selected,
            prepared_input: None,
            frontier: 0,
            lane: InputPublication::new(),
            publication: InputPublication::new(),
        }
    }

    /// Borrows opaque backend state for one native mechanism call.
    pub const fn native(&self) -> &C {
        &self.native
    }

    /// Mutably borrows opaque backend state for one native mechanism call.
    pub(super) const fn native_mut(&mut self) -> &mut C {
        &mut self.native
    }

    /// Binds one prepared semantic input to the reusable lane cache.
    pub fn bind_prepared_input(&mut self, identity: SpeculativeIdentity) -> Result<(), String> {
        match self.prepared_input.as_ref() {
            Some(bound) if bound != &identity => {
                Err("external speculative cache belongs to a different prepared input".into())
            }
            Some(_) => Ok(()),
            None => {
                self.prepared_input = Some(identity);
                Ok(())
            }
        }
    }

    /// Derives and binds the speculative identity of one portable prepared-input cache key.
    pub fn bind_prepared_input_cache_identity(
        &mut self,
        prepared: &crate::PreparedInputCacheIdentity,
    ) -> Result<(), String> {
        let identity = SpeculativeIdentity::new(format!(
            "prepared-input/{}",
            prepared.prefix_content_fingerprint()
        ))
        .map_err(|error| error.to_string())?;
        self.bind_prepared_input(identity)
    }

    /// Advances the portable committed frontier from a backend-reported native offset.
    pub(super) fn advance_frontier(&mut self, frontier: i32) -> Result<(), String> {
        let frontier = u64::try_from(frontier)
            .map_err(|_| "external target cache frontier is negative".to_owned())?;
        if frontier < self.frontier {
            return Err(format!(
                "external target cache frontier regressed from {} to {frontier}",
                self.frontier
            ));
        }
        self.frontier = frontier;
        self.publication = InputPublication::new();
        Ok(())
    }

    pub(super) fn placement(&self) -> crate::SelectedSpeculativePlacement {
        self.selected.placement()
    }

    pub(super) fn publication(&self) -> &InputPublication {
        &self.publication
    }

    /// Returns the committed target frontier.
    pub fn frontier(&self) -> Result<i32, String> {
        i32::try_from(self.frontier)
            .map_err(|_| "external target cache frontier exceeds i32".to_owned())
    }

    pub(super) fn validate_reads<T: oi_kit_inference_nn::Tensor>(
        &self,
        capture: &super::ExternalPredictionTargetCapture<T>,
    ) -> Result<(), String> {
        let (sources, bound) = self.selected.requirements().capture().attention_reads();
        let reads = &capture.reads;
        if (sources.is_empty() || self.frontier <= bound as u64)
            && self.selected.state().attention_storage().len() == sources.len()
            && reads.len() == sources.len()
            && reads
                .iter()
                .zip(sources)
                .zip(self.selected.state().attention_storage())
                .all(|(((source, read), expected), (dtype, paged))| {
                    source == expected
                        && i32::try_from(self.frontier).is_ok_and(|frontier| {
                            let row = read.row();
                            read.requires_materialization() == *paged
                                && row.element == dtype.element_type()
                                && row.batch == 1
                                && row.heads == expected.key_value_heads
                                && row.key_width == expected.head_dim
                                && row.value_width == expected.head_dim
                                && matches!(
                                    row.element,
                                    oi_kit_inference_nn::TensorElementType::F16
                                        | oi_kit_inference_nn::TensorElementType::Bf16
                                        | oi_kit_inference_nn::TensorElementType::F32
                                )
                                && expected
                                    .payload_bytes(
                                        frontier,
                                        oi_kit_inference_nn::mechanism_memory::element_bytes(
                                            row.element,
                                        ),
                                    )
                                    .is_some()
                                && read.positions() == expected.positions(frontier)
                        })
                })
        {
            Ok(())
        } else {
            let observed = reads
                .iter()
                .map(|(source, read)| {
                    (
                        source.layer,
                        read.row(),
                        read.positions(),
                        read.requires_materialization(),
                    )
                })
                .collect::<Vec<_>>();
            Err(format!(
                "target attention reads differ from the selected publishers or admitted frontier {}: expected layers and storage {:?}, observed (layer, row, range, paged) {observed:?}",
                self.frontier,
                sources
                    .iter()
                    .zip(self.selected.state().attention_storage())
                    .map(|(source, storage)| (source.layer, storage))
                    .collect::<Vec<_>>(),
            ))
        }
    }

    /// Returns architecture-declared capture paths in their validated tensor order.
    pub fn capture_paths(&self) -> Vec<&str> {
        self.selected
            .requirements()
            .capture()
            .entries()
            .iter()
            .map(|entry| entry.path().as_str())
            .collect()
    }

    /// Closes and validates one ordered architecture capture at the current frontier.
    pub fn validate_capture_shapes(&self, shapes: &[Vec<usize>]) -> Result<(), String> {
        let prepared_input = self
            .prepared_input
            .clone()
            .ok_or_else(|| "external target capture precedes prepared-input binding".to_owned())?;
        let schema = self
            .selected
            .requirements()
            .capture()
            .instantiate(shapes.iter().cloned())
            .map_err(|error| format!("{error}; received {shapes:?}"))?;
        let values = vec![(); schema.entries().len()];
        let envelope = SpeculativeCaptureEnvelope::new(
            SpeculativeCaptureMetadata::new(schema, self.frontier),
            values,
        )
        .map_err(|error| error.to_string())?;
        let lane = self.selected.lane_identity(prepared_input, self.frontier);
        self.selected
            .validate_capture(&lane, &envelope)
            .map_err(|error| error.to_string())
    }

    /// Heap and envelope storage copied with a native checkpoint.
    pub fn control_metadata_bytes(&self) -> Option<u64> {
        (std::mem::size_of::<ExternalAssistantCacheCheckpoint<C>>() as u64).checked_add(
            self.prepared_input
                .as_ref()
                .map_or(0, |id| id.as_str().len() as u64),
        )
    }

    /// Wraps one opaque native checkpoint in the exact semantic cache boundary.
    pub fn checkpoint<N>(&self, native: N) -> ExternalAssistantCacheCheckpoint<N> {
        ExternalAssistantCacheCheckpoint {
            native,
            prepared_input: self.prepared_input.clone(),
            frontier: self.frontier,
            lane: self.lane.clone(),
            publication: self.publication.clone(),
        }
    }

    pub(super) fn owns_checkpoint<N>(&self, saved: &ExternalAssistantCacheCheckpoint<N>) -> bool {
        self.lane.same(&saved.lane)
    }

    /// Restores the semantic half after its opaque native checkpoint was restored.
    pub(super) fn restore_semantics<N>(
        &mut self,
        checkpoint: &ExternalAssistantCacheCheckpoint<N>,
    ) {
        self.prepared_input.clone_from(&checkpoint.prepared_input);
        self.frontier = checkpoint.frontier;
        self.publication = checkpoint.publication.clone();
    }
}

/// Exact portable checkpoint envelope around opaque native cache storage.
pub struct ExternalAssistantCacheCheckpoint<C> {
    native: C,
    prepared_input: Option<SpeculativeIdentity>,
    frontier: u64,
    lane: InputPublication,
    publication: InputPublication,
}

impl<C> ExternalAssistantCacheCheckpoint<C> {
    pub(super) fn publication(&self) -> &InputPublication {
        &self.publication
    }

    /// Borrows the opaque backend checkpoint.
    pub const fn native(&self) -> &C {
        &self.native
    }

    /// Returns the committed frontier retained by this checkpoint.
    pub fn frontier(&self) -> Result<i32, String> {
        i32::try_from(self.frontier)
            .map_err(|_| "external target checkpoint frontier exceeds i32".to_owned())
    }
}

/// Explicit production observers for external-assistant activations and logits.
///
/// They are installed on a reusable materialized assistant and invoked by its architecture-owned
/// executor. The default is the neutral no-op observer used by ordinary generation.
pub struct ExternalAssistantObservers<T, L, E> {
    has_observers: bool,
    tensors: Box<dyn crate::ActivationObserver<T, E>>,
    logits: Box<dyn crate::ActivationObserver<L, E>>,
}

impl<T, L, E> Default for ExternalAssistantObservers<T, L, E>
where
    E: 'static,
{
    fn default() -> Self {
        Self {
            has_observers: false,
            tensors: Box::new(crate::NoopObserver),
            logits: Box::new(crate::NoopObserver),
        }
    }
}

impl<T, L, E> ExternalAssistantObservers<T, L, E> {
    /// Installs explicit typed observers used by the production executor.
    pub fn new(
        tensors: impl crate::ActivationObserver<T, E> + 'static,
        logits: impl crate::ActivationObserver<L, E> + 'static,
    ) -> Self {
        Self {
            has_observers: true,
            tensors: Box::new(tensors),
            logits: Box::new(logits),
        }
    }

    pub(super) fn has_observers(&self) -> bool {
        self.has_observers
    }

    /// Whether tensor callbacks require an explicit realization of history.
    pub fn observes_tensor(&self, path: &str) -> bool {
        self.tensors.wants_tensor(path)
    }

    /// Observes and optionally replaces one tensor activation.
    pub fn observe_tensor(&mut self, path: &str, value: &T) -> Result<T, E>
    where
        T: Clone,
    {
        crate::observe_and_intervene(self.tensors.as_mut(), path, value)
    }

    /// Observes and optionally replaces one logits value.
    pub fn observe_logits(&mut self, path: &str, value: &L) -> Result<L, E>
    where
        L: Clone,
    {
        crate::observe_and_intervene(self.logits.as_mut(), path, value)
    }
}
