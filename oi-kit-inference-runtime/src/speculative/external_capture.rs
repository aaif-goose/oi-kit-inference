//! Portable target capture and operation contracts for external drafting.

use oi_kit_inference_core::AttentionPolicy;

/// A post-rotary key and normalized value publication for retained-only attention.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommittedAttentionSource {
    /// Target decoder layer that owns this history.
    pub layer: usize,
    /// Architecture observation path for the committed keys.
    pub key_path: std::sync::Arc<str>,
    /// Observation path for values from the same publication.
    pub value_path: std::sync::Arc<str>,
    /// Full or sliding visibility for a query at the last incorporated input.
    pub policy: AttentionPolicy,
    /// Paired grouped-query geometry.
    pub key_value_heads: i32,
    /// Width of one projected key or value.
    pub head_dim: i32,
}
impl CommittedAttentionSource {
    /// Exact single-lane payload for the declared publisher at this frontier.
    pub fn payload_bytes(&self, frontier: i32, scalar_bytes: u64) -> Option<u64> {
        let rows = self.positions(frontier).len() as u64;
        rows.checked_mul(u64::try_from(self.head_dim).ok()?)?
            .checked_mul(u64::try_from(self.key_value_heads).ok()?)?
            .checked_mul(2)?
            .checked_mul(scalar_bytes)
    }

    /// Absolute half-open interval for a query at the last incorporated input.
    pub fn positions(&self, frontier: i32) -> std::ops::Range<i32> {
        let start = self.policy.window().map_or(0, |w| {
            (i64::from(frontier) - i64::from(w.get())).max(0) as i32
        });
        start..frontier
    }
}
/// Exact external-assistant capture requested from one ordinary target pass.
#[derive(Debug, Clone, Eq, PartialEq)]
#[non_exhaustive]
pub enum ExternalPredictionCaptureRequest {
    /// Final decoder hidden state and selected shared K/V classes in consumption order.
    FinalHiddenWithAttentionReads {
        /// Exact final decoder unit-output observation path.
        final_hidden_path: String,
        /// Distinct publishers in assistant consumption order.
        sources: Box<[CommittedAttentionSource]>,
    },
    /// Ordered decoder features consumed by an assistant.
    OrderedLayerOutputs {
        /// Exact zero-based decoder layers, in assistant encoder order.
        target_layers: Box<[usize]>,
        /// Exact feature observation paths in the same order.
        target_paths: Box<[String]>,
    },
}

/// Architecture-owned values captured from one committed ordinary target pass.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum ExternalPredictionTargetCapture<T> {
    /// Target hidden state plus shared attention publications.
    FinalHidden {
        /// Final decoder activation before vocabulary projection.
        hidden: T,
        /// Immutable operations bound to this same target invocation.
        reads: Vec<(
            CommittedAttentionSource,
            oi_kit_inference_nn::RetainedAttention<T>,
        )>,
    },
    /// Decoder outputs in the requested target-layer order.
    OrderedLayerOutputs {
        /// Exact ordered target-layer activations.
        target_states: Vec<T>,
    },
}

/// Target-owned static operation needed by an external assistant.
#[derive(Debug)]
#[non_exhaustive]
pub enum ExternalPredictionTargetOperation<'a, T> {
    /// Applies the ordinary target token embedding to assistant proposal IDs.
    TokenEmbeddings(&'a T),
    /// Applies the ordinary target vocabulary projection to assistant states.
    ProjectLogits(&'a T),
    /// Looks up the target token table without input normalization or scaling.
    RawTokenEmbeddings(&'a T),
    /// Applies the target vocabulary head without final normalization, scaling or capping.
    /// Tensor-parallel vocabulary shards are gathered before returning.
    RawVocabularyProjection(&'a T),
}

/// Semantic identity of a target-owned static equation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ExternalPredictionTargetOperationKind {
    /// Ordinary normalized token embeddings.
    TokenEmbeddings,
    /// Ordinary final-normalized and transformed readout.
    ProjectLogits,
    /// Raw token table lookup.
    RawTokenEmbeddings,
    /// Raw vocabulary matrix product.
    RawVocabularyProjection,
}
impl ExternalPredictionTargetOperationKind {
    /// Whether this equation consumes token IDs rather than decoder hidden states.
    pub const fn is_lookup(self) -> bool {
        matches!(self, Self::TokenEmbeddings | Self::RawTokenEmbeddings)
    }
}
impl<T> ExternalPredictionTargetOperation<'_, T> {
    /// Stable equation identity independent of native tensor representation.
    pub const fn kind(&self) -> ExternalPredictionTargetOperationKind {
        match self {
            Self::TokenEmbeddings(_) => ExternalPredictionTargetOperationKind::TokenEmbeddings,
            Self::ProjectLogits(_) => ExternalPredictionTargetOperationKind::ProjectLogits,
            Self::RawTokenEmbeddings(_) => {
                ExternalPredictionTargetOperationKind::RawTokenEmbeddings
            }
            Self::RawVocabularyProjection(_) => {
                ExternalPredictionTargetOperationKind::RawVocabularyProjection
            }
        }
    }
    /// Request tensor whose side-effect-free geometry resolves the static plan.
    pub fn input(&self) -> &T {
        match self {
            Self::TokenEmbeddings(v)
            | Self::ProjectLogits(v)
            | Self::RawTokenEmbeddings(v)
            | Self::RawVocabularyProjection(v) => v,
        }
    }
}

impl<T> Copy for ExternalPredictionTargetOperation<'_, T> {}
impl<T> Clone for ExternalPredictionTargetOperation<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
