//! Workspace and completion facts for selected FP32 gated-delta scans.

use std::num::NonZeroU32;

use serde::{Deserialize, Serialize};

/// One state output per internal kernel. Multi-token invocations evaluate the
/// final state and concatenated sequence before returning. Decode remains lazy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkedGatedDeltaScan {
    /// Largest sequence submitted in one kernel.
    pub single_kernel_limit: u32,
    /// Largest sequence using the medium kernel length.
    pub medium_limit: u32,
    /// Kernel length above the single-kernel threshold through the medium limit.
    pub medium_chunk: NonZeroU32,
    /// Kernel length above both thresholds.
    pub long_chunk: NonZeroU32,
}

impl ChunkedGatedDeltaScan {
    /// Token stride for a nonempty native invocation.
    pub fn chunk_tokens(self, tokens: u64) -> u64 {
        if tokens <= u64::from(self.single_kernel_limit) {
            tokens
        } else if tokens <= u64::from(self.medium_limit) {
            self.medium_chunk.get().into()
        } else {
            self.long_chunk.get().into()
        }
    }

    /// Conservative temporary tensor payload across invocations up to this length.
    /// Returned sequence and installed state are accounted by their owners.
    pub fn scratch_upper_bytes(
        self,
        batch: u64,
        tokens: u64,
        heads: u64,
        key: u64,
        value: u64,
    ) -> Option<u64> {
        if tokens == 0 {
            return Some(0);
        }
        // A shorter tail can submit more kernels at the medium/long transition.
        let medium = tokens.min(u64::from(self.medium_limit));
        let chunks = tokens.div_ceil(self.chunk_tokens(tokens)).max(
            if medium > u64::from(self.single_kernel_limit) {
                medium.div_ceil(self.medium_chunk.get().into())
            } else {
                1
            },
        );
        let groups = batch.checked_mul(heads)?.checked_mul(4)?;
        let matrix = groups.checked_mul(key)?.checked_mul(value)?;
        // Intermediate states (chunks - 1), plus incoming state cast and layout copy.
        let states = matrix.checked_mul(chunks.checked_add(1)?)?;
        // Q, K, V, decay (allow per-key decay), and beta. Allow both FP32
        // conversion and contiguous layout for every operand across all chunks.
        let operands = key.checked_mul(3)?.checked_add(value)?.checked_add(1)?;
        // Chunk sequence outputs can overlap their concatenation.
        let width = operands.checked_mul(2)?.checked_add(value)?;
        states.checked_add(groups.checked_mul(tokens)?.checked_mul(width)?)
    }
}

/// Native gated-delta workspace and completion schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GatedDeltaScanWorkspace {
    /// Chunk outputs are joined and evaluated before a multi-token scan returns.
    Chunked(ChunkedGatedDeltaScan),
    /// FP32 operand copies, per-head working matrices and eager output assembly.
    Eager,
    /// FP32 operands packed for one device launch. Sequence and state share its output backing.
    Packed,
    /// Each token builds FP32 tensor operations and intermediate state versions without forcing evaluation.
    LazySteps,
}

impl GatedDeltaScanWorkspace {
    /// Temporary payload beyond the returned sequence and installed state.
    pub fn scratch_upper_bytes(
        self,
        batch: u64,
        tokens: u64,
        heads: u64,
        key: u64,
        value: u64,
    ) -> Option<u64> {
        match self {
            Self::Chunked(scan) => scan.scratch_upper_bytes(batch, tokens, heads, key, value),
            Self::Packed => {
                let lanes = batch.checked_mul(heads)?.checked_mul(4)?;
                // Expanded operands, dtype casts, packed input and contiguous launch buffers.
                let operands = key.checked_mul(3)?.checked_add(value)?.checked_add(1)?;
                let rows = tokens.checked_mul(operands)?.checked_mul(4)?;
                lanes.checked_mul(rows.checked_add(key.checked_mul(value)?.checked_mul(2)?)?)
            }
            Self::LazySteps => {
                let lanes = batch.checked_mul(heads)?.checked_mul(4)?;
                // Each unforced step can retain its gated state, both products for the
                // reductions, update product, next state and FP32 input state.
                let matrices = key.checked_mul(value)?.checked_mul(6)?;
                let vectors = key
                    .checked_mul(8)?
                    .checked_add(value.checked_mul(8)?)?
                    .checked_add(4)?;
                lanes
                    .checked_mul(tokens)?
                    .checked_mul(matrices.checked_add(vectors)?)
            }
            Self::Eager => {
                let lanes = batch.checked_mul(heads)?.checked_mul(4)?;
                // Conversions and contiguous host reads of Q, K, V, decay and beta,
                // per-head output plus assembly, initial and transposed working matrices.
                let operands = key.checked_mul(3)?.checked_add(value)?.checked_add(1)?;
                let rows = operands
                    .checked_mul(2)?
                    .checked_add(value.checked_mul(2)?)?;
                let matrices = key.checked_mul(value)?.checked_mul(3)?;
                lanes.checked_mul(
                    tokens
                        .checked_mul(rows)?
                        .checked_add(matrices)?
                        .checked_add(key)?,
                )
            }
        }
    }
}
