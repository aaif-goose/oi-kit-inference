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
/// One ordered invocation-local activation with its architecture-owned identity.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct TargetActivationTap {
    /// Architecture decoder ordinal.
    pub layer: usize,
    /// Observation seam for this invocation.
    pub path: String,
}

/// Independent declarations for invocation-local features and retained-only attention.
/// Both lists use assistant consumption order. A state-only consumer leaves the taps empty.
#[derive(Debug, Clone, Default, Eq, PartialEq)]
pub struct ExternalPredictionCaptureRequest {
    /// Exact activation taps, independently optional.
    pub taps: Box<[TargetActivationTap]>,
    /// Distinct committed K/V publishers.
    pub sources: Box<[CommittedAttentionSource]>,
}

/// A retained-only attention operation and its architecture-declared publisher.
pub type PublishedAttention<T> = (
    CommittedAttentionSource,
    oi_kit_inference_nn::RetainedAttention<T>,
);

/// Values and retained operations from the same target transaction.
#[derive(Debug, Clone)]
pub struct ExternalPredictionTargetCapture<T> {
    /// Ordered invocation-local activations.
    pub target_states: Vec<T>,
    /// Immutable operations bound at the incorporated input frontier.
    pub reads: Vec<PublishedAttention<T>>,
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
