//! Architecture-neutral decoder layer schedules and attention geometry.

use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, num::NonZeroU32};

/// Attention behavior for one decoder layer.
#[derive(Debug, Clone, Copy, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttentionPolicy {
    /// Attend to the complete causal prefix.
    Full,
    /// Attend to at most `window` positions, including the current token.
    Sliding {
        /// Exact positive number of visible positions.
        window: NonZeroU32,
    },
}

impl AttentionPolicy {
    /// Creates a sliding policy from a positive window.
    pub fn sliding(window: u32) -> Result<Self, LayerScheduleError> {
        let window = NonZeroU32::new(window).ok_or(LayerScheduleError::ZeroWindow)?;
        Ok(Self::Sliding { window })
    }

    /// Converts an optional signed runtime window into an exact attention policy.
    pub fn from_sliding_window(window: Option<i32>) -> Result<Self, LayerScheduleError> {
        match window {
            None => Ok(Self::Full),
            Some(window) if window <= 0 => Err(LayerScheduleError::ZeroWindow),
            Some(window) => Self::sliding(window as u32),
        }
    }

    /// Returns the exact signed runtime window, rejecting values outside `i32`.
    pub fn sliding_window_i32(self) -> Result<Option<i32>, LayerScheduleError> {
        self.window()
            .map(|window| {
                i32::try_from(window.get()).map_err(|_| LayerScheduleError::WindowOutOfRange {
                    window: window.get(),
                })
            })
            .transpose()
    }

    /// Returns the sliding window, or `None` for full attention.
    pub const fn window(self) -> Option<NonZeroU32> {
        match self {
            Self::Full => None,
            Self::Sliding { window } => Some(window),
        }
    }
}

/// Validated, ordered policy for every decoder layer.
#[derive(Debug, Clone, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct LayerSchedule<P> {
    layers: Box<[P]>,
}

impl<P> LayerSchedule<P> {
    /// Represents a partition owning no local invocations. Whole-family
    /// construction through `new` still requires a positive layer count.
    pub fn empty() -> Self {
        Self {
            layers: Box::new([]),
        }
    }

    /// Validates an exact ordered policy list against the decoder layer count.
    pub fn new(layer_count: usize, layers: Vec<P>) -> Result<Self, LayerScheduleError> {
        if layer_count == 0 {
            return Err(LayerScheduleError::Empty);
        }
        if layers.len() != layer_count {
            return Err(LayerScheduleError::LayerCount {
                expected: layer_count,
                actual: layers.len(),
            });
        }
        Ok(Self {
            layers: layers.into_boxed_slice(),
        })
    }

    /// Returns the number of decoder layers represented by the schedule.
    pub const fn len(&self) -> usize {
        self.layers.len()
    }
    /// Returns whether the schedule contains no layers.
    pub const fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
    /// Returns one layer policy, with out-of-range indices reported as `None`.
    pub fn get(&self, layer: usize) -> Option<&P> {
        self.layers.get(layer)
    }
    /// Iterates over policies in architecture layer order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &P> + '_ {
        self.layers.iter()
    }
}

impl LayerSchedule<AttentionPolicy> {
    /// Creates an all-full attention schedule.
    pub fn all_full(layer_count: usize) -> Result<Self, LayerScheduleError> {
        Self::new(layer_count, vec![AttentionPolicy::Full; layer_count])
    }
    /// Creates an all-sliding attention schedule.
    pub fn all_sliding(layer_count: usize, window: u32) -> Result<Self, LayerScheduleError> {
        Self::new(
            layer_count,
            vec![AttentionPolicy::sliding(window)?; layer_count],
        )
    }
    /// Creates a schedule from a Boolean pattern where `true` means sliding.
    pub fn from_sliding_pattern(
        layer_count: usize,
        pattern: &[bool],
        window: Option<u32>,
    ) -> Result<Self, LayerScheduleError> {
        if pattern.len() != layer_count {
            return Err(LayerScheduleError::LayerCount {
                expected: layer_count,
                actual: pattern.len(),
            });
        }
        let policy = match (pattern.iter().any(|value| *value), window) {
            (true, Some(window)) => Some(AttentionPolicy::sliding(window)?),
            (true, None) => return Err(LayerScheduleError::MissingWindow),
            (false, _) => None,
        };
        Self::new(
            layer_count,
            pattern
                .iter()
                .map(|enabled| {
                    if *enabled {
                        policy.expect("validated")
                    } else {
                        AttentionPolicy::Full
                    }
                })
                .collect(),
        )
    }
    /// Returns the number of full-attention layers.
    pub fn full_layer_count(&self) -> usize {
        self.layers
            .iter()
            .filter(|p| matches!(p, AttentionPolicy::Full))
            .count()
    }
    /// Returns the number of sliding-attention layers.
    pub fn sliding_layer_count(&self) -> usize {
        self.len() - self.full_layer_count()
    }
    /// Counts sliding layers by exact window.
    pub fn sliding_windows(&self) -> BTreeMap<NonZeroU32, usize> {
        let mut result = BTreeMap::new();
        for window in self.iter().copied().filter_map(AttentionPolicy::window) {
            *result.entry(window).or_default() += 1;
        }
        result
    }
    /// Returns a stable representation suitable for fingerprints.
    pub fn fingerprint_component(&self) -> String {
        self.iter()
            .map(|policy| match policy {
                AttentionPolicy::Full => "f".into(),
                AttentionPolicy::Sliding { window } => format!("s{}", window.get()),
            })
            .collect::<Vec<_>>()
            .join(",")
    }
}

/// Validation error for an ordered per-layer schedule.
#[derive(Debug, Clone, Eq, PartialEq, thiserror::Error)]
pub enum LayerScheduleError {
    /// A decoder-layer schedule cannot be empty.
    #[error("layer schedule must contain at least one layer")]
    Empty,
    /// The supplied policy count differs from decoder depth.
    #[error("layer schedule has {actual} entries for {expected} decoder layers")]
    LayerCount {
        /// Decoder layer count.
        expected: usize,
        /// Supplied policy count.
        actual: usize,
    },
    /// A sliding window was zero.
    #[error("sliding attention window must be positive")]
    ZeroWindow,
    /// Sliding attention was enabled without a window.
    #[error("sliding attention is enabled for at least one layer without a window")]
    MissingWindow,
    /// A window cannot be represented by runtime cache APIs.
    #[error("sliding attention window {window} exceeds i32")]
    WindowOutOfRange {
        /// Unrepresentable window.
        window: u32,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validates_attention_schedule() {
        let schedule = LayerSchedule::new(
            3,
            vec![
                AttentionPolicy::Full,
                AttentionPolicy::sliding(8).unwrap(),
                AttentionPolicy::Full,
            ],
        )
        .unwrap();
        assert_eq!(schedule.fingerprint_component(), "f,s8,f");
        assert_eq!(schedule.sliding_layer_count(), 1);
        assert!(LayerSchedule::from_sliding_pattern(2, &[true], Some(4)).is_err());
    }
}

/// Conservative fused attention scratch per batch item and query head.
/// The score allowance covers all query rows. Partition storage bounds
/// additional simultaneously live reductions across the entire invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusedAttentionWorkspace {
    /// Bytes per query/key pair, including any padding of score tiles.
    pub score_bytes: u64,
    /// At most ceil(keys / keys_per_partition) partial reductions per head.
    pub keys_per_partition: NonZeroU32,
    /// Fixed bytes per partial reduction.
    pub partition_bytes: u64,
    /// Additional bytes per value channel in each partial reduction.
    pub value_element_bytes: u64,
}

/// Side-effect-free native facts for explicit scores and optional fused attention.
/// Copies and score bytes are conservative live-buffer allowances, not payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputScoreAttentionMechanism {
    /// Native fused scratch bound. Absent for backends using the shared
    /// score-matrix estimate and for previously serialized plans.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fused: Option<FusedAttentionWorkspace>,
    /// Query-by-key elements per head before query tiling.
    pub score_tile_elements: u64,
    /// Maximum query rows for complete-key score tiling.
    pub max_query_rows: u64,
    /// Expanded K/V and projection layouts per live key-block group, or per
    /// query tile when the backend declares no layout sharing or group limit.
    pub key_value_copies: u64,
    /// Working bytes per score element, including precision conversions.
    pub score_bytes: u64,
    /// Optional full-key layout reuse and bounded tile-graph retention. Missing
    /// facts retain the legacy per-tile copy allowance for all key lengths.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_key_tiles: Option<FullKeyAttentionTiles>,
}

impl InputScoreAttentionMechanism {
    /// Score-element bound for complete-key query tiling. Beyond the full-key
    /// coverage this returns the ordinary tiling threshold. A wider full-key
    /// tile may require exact dtype and operator support at execution time.
    pub fn query_tile_score_bound(&self, keys: u64) -> u64 {
        self.full_key_tiles
            .filter(|full| keys <= full.max_key_positions)
            .and_then(|full| full.wider_score_tile_elements)
            .unwrap_or(self.score_tile_elements)
            .max(self.score_tile_elements)
    }
}

/// Selection of a complete-key query tile and its evaluation batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryTileMode {
    /// Ordinary score-element budget and batch size.
    Ordinary,
    /// Wider score tiles with the ordinary number of outstanding tiles.
    Wide,
    /// Wider tiles sharing the ordinary batch's live score-row budget.
    WideRowLimited,
}

impl QueryTileMode {
    /// Computes query rows per tile and tiles per evaluation. Inputs are
    /// positive kernel limits. The ratio uses whole tiles, with at least one.
    pub fn geometry(
        self,
        facts: InputScoreAttentionMechanism,
        keys: u64,
        batch: u64,
    ) -> (u64, u64) {
        let rows = |budget: u64| (budget / keys.max(1)).clamp(1, facts.max_query_rows.max(1));
        let ordinary = rows(facts.score_tile_elements);
        if self == Self::Ordinary {
            return (ordinary, batch);
        }
        let wide = rows(facts.query_tile_score_bound(keys));
        let live = if self == Self::WideRowLimited {
            ((u128::from(batch) * u128::from(ordinary) / u128::from(wide)) as u64).max(1)
        } else {
            batch
        };
        (wide, live)
    }
}

/// Native storage for a full-key plain-token prefill kernel that reads strided
/// and broadcast masks without materializing them. Boolean visibility
/// and its backing, a contiguous query layout, physical K/V layouts and returned
/// tile outputs are accounted for separately from the score products.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillScoreWorkspace {
    /// Inclusive range of key positions using the declared score kernel.
    pub min_keys: u64,
    /// Last supported key position.
    pub max_keys: u64,
    /// Required alignment of each query/key head width, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key_width_multiple: Option<std::num::NonZeroU64>,
    /// Global score/probability storage per live score element. A threadgroup-
    /// local reduction can produce its output without global score storage.
    pub score_bytes: u64,
    /// Bound for auxiliary arguments and indices per live batch/head/query row.
    pub row_bytes: u64,
    /// Fixed arguments shared by all batches, heads and rows of one query tile.
    #[serde(default)]
    pub tile_bytes: u64,
}

/// Full-key selection for ordered F32 products and compatible BF16 scores.
/// Other operand combinations use ordinary tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryTileSelection {
    /// Selected ordered F32 full-key prefill with no sinks or score transform.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ordered_f32_prefill: Option<PrefillScoreWorkspace>,
    /// Prepared BF16 score and value products with fused masked softmax.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bf16_prefill: Option<PrefillScoreWorkspace>,
    /// Longest BF16 key row supported by the wider score kernel.
    pub wide_bf16_max_keys: u64,
}

impl QueryTileSelection {
    /// Selects the mode from native product and score-kernel eligibility.
    pub fn mode(self, keys: u64, ordered_f32: bool, compatible_bf16: bool) -> QueryTileMode {
        if ordered_f32 {
            QueryTileMode::WideRowLimited
        } else if compatible_bf16 && keys <= self.wide_bf16_max_keys {
            QueryTileMode::Wide
        } else {
            QueryTileMode::Ordinary
        }
    }
}

/// Native retention contract for tiles that each attend to the entire key row.
/// Beyond this limit, block facts apply when declared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FullKeyAttentionTiles {
    /// Optional synchronous scan contract for longer input-score invocations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key_blocks: Option<KeyBlockAttentionTiles>,
    /// Largest key row covered by shared preparation and bounded evaluation.
    pub max_key_positions: u64,
    /// Optional score-element bound for a wider full-key tile. The ordinary
    /// tiling threshold and the fallback key-tile limit stay independent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wider_score_tile_elements: Option<u64>,
    /// Device-selected operand dispatch. Absence retains the wider tile and
    /// maximum batch envelope for callers without kernel selection evidence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<QueryTileSelection>,
    /// Full-key preparation and products preserve the physical K/V head axis.
    /// Without this fact the planner allows replication across query heads.
    #[serde(default)]
    pub preserves_key_value_heads: bool,
    /// Shared K/V and native contiguous layouts, in physical-head payloads
    /// when declared above, otherwise in expanded query-head payloads.
    /// This is charged once per invocation rather than once per query tile.
    pub shared_key_value_copies: u64,
    /// Largest number of unevaluated query tiles retained simultaneously.
    pub max_live_query_tiles: u64,
    /// For tiled InputScores calls with more query rows than this bound, the
    /// evaluated result has independent storage. This includes the key-block
    /// path when declared. Single-tile views may retain their input backing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub independent_output_above_rows: Option<NonZeroU32>,
    /// Whole-query output payloads retained, including final concatenation.
    pub retained_output_copies: u64,
    /// When the query tile count exceeds `max_live_query_tiles`, each batch,
    /// including the last, completes synchronously and detaches evaluated input
    /// dependency graphs. This releases unowned intermediates, not owner-held
    /// residuals, state views, completed outputs, parameters or allocator cache.
    /// Absent legacy facts do not establish an upstream release boundary.
    #[serde(default)]
    pub evaluates_input_dependencies: bool,
}

/// Synchronous key-block scan above the full-key limit. A completed group releases
/// its score and layout graphs. Finishing a query tile may still return a lazy
/// reduction over its complete accumulator backing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyBlockAttentionTiles {
    /// The scan borrows the full K/V and visibility backing at their physical
    /// head counts. Broadcast, conversion and contiguous copies that need
    /// expanded storage are confined to the active key-block group.
    #[serde(default)]
    pub borrows_input_heads: bool,
    /// Maximum sum of query rows times key positions across one live group,
    /// including broadcast K/V layouts and short final groups.
    pub max_live_row_keys: u64,
    /// Retained accumulator roots, lazy reductions, cast and joined output,
    /// in bytes per output element across all completed query tiles.
    pub retained_output_bytes_per_element: u64,
}
