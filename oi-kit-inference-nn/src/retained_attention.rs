//! Attention over an immutable, absolute interval of previously projected state.

use crate::{Error, Index, NeuralBackend, Tensor};
use std::{fmt, ops::Range, rc::Rc};

/// Representation of one position in an immutable K/V publication.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttentionRow {
    /// Number of independent batch elements in the publication.
    pub batch: i32,
    /// Number of grouped key/value heads.
    pub heads: i32,
    /// Width of one key vector.
    pub key_width: i32,
    /// Width of one value vector.
    pub value_width: i32,
    /// Element representation shared by keys and values.
    pub element: crate::TensorElementType,
}

impl AttentionRow {
    /// Describes projected operands without evaluating or retaining either one.
    pub fn from_tensors<T: Tensor>(keys: &T, values: &T) -> Result<Self, Error> {
        if keys.shape().len() != 4
            || values.shape().len() != 4
            || keys.shape()[..3] != values.shape()[..3]
            || keys.element_type() != values.element_type()
        {
            return Err(Error::backend("incompatible attention publisher operands"));
        }
        let row = Self {
            batch: keys.dim(0),
            heads: keys.dim(1),
            key_width: keys.dim(3),
            value_width: values.dim(3),
            element: keys
                .element_type()
                .ok_or_else(|| Error::backend("unknown attention publisher precision"))?,
        };
        row.bytes()?;
        Ok(row)
    }

    /// Checked K/V bytes for one logical position.
    pub fn bytes(self) -> Result<u64, Error> {
        let dimensions = [self.batch, self.heads, self.key_width, self.value_width];
        if dimensions.iter().any(|&v| v <= 0) {
            return Err(Error::backend("empty attention publisher axis"));
        }
        (self.batch as u64)
            .checked_mul(self.heads as u64)
            .and_then(|n| n.checked_mul(self.key_width as u64 + self.value_width as u64))
            .and_then(|n| n.checked_mul(crate::mechanism_memory::element_bytes(self.element)))
            .ok_or_else(|| Error::backend("attention publisher extent overflow"))
    }
}

/// A storage domain that can reserve the temporary allocations of a settled handoff.
pub trait AttentionTransferPool {
    /// Holds the source compaction, host bounce and in-flight payload charges together.
    fn reserve_copy(
        &self,
        source: u64,
        host: u64,
        payload: u64,
    ) -> Result<Rc<dyn std::any::Any>, Error>;
}

/// Live source allocations for one executor, including preceding seeds held by draft work.
#[derive(Clone, Default)]
pub struct AttentionRealizationUsage(Rc<std::cell::Cell<u64>>);

impl AttentionRealizationUsage {
    /// Bytes held by all live result and staging reservations in this execution.
    pub fn live_bytes(&self) -> u64 {
        self.0.get()
    }

    /// The charge retires with its last native owner, including recovery after a failed read.
    pub fn retain(&self, bytes: u64) -> Result<impl std::any::Any, Error> {
        struct Charge {
            usage: AttentionRealizationUsage,
            bytes: u64,
        }
        impl Drop for Charge {
            fn drop(&mut self) {
                self.usage.0.set(self.usage.live_bytes() - self.bytes);
            }
        }
        self.0.set(
            self.live_bytes()
                .checked_add(bytes)
                .ok_or_else(|| Error::backend("attention workspace overflow"))?,
        );
        Ok(Charge {
            usage: self.clone(),
            bytes,
        })
    }
}

/// A storage-backed reader. The mapping and tail must remain valid independently
/// of subsequent appends, rollbacks and replacement of the source state.
pub trait AttentionHistory<T: Tensor> {
    /// Evaluates a query over this history with a mask relative to its first key.
    fn attend(
        &self,
        queries: T,
        scale: f32,
        arithmetic: crate::AttentionArithmetic,
        mask: Option<&T>,
        context: &T::Context,
    ) -> Result<T, Error>;
    /// Realizes the logical interval for an explicit transfer or tensor observation.
    fn materialize(
        &self,
        context: &T::Context,
        usage: &AttentionRealizationUsage,
    ) -> Result<DenseAttention<T>, Error>;
    /// Physical pool of the source catalog.
    fn transfer_pool(&self) -> Rc<dyn AttentionTransferPool>;
    /// Maximum operator scratch reported by this reader since acquisition.
    fn peak_scan_scratch_bytes(&self) -> Option<u64>;
    /// Retained backing and metadata covered by this read.
    fn retained_bytes(&self) -> Option<u64>;
}

/// Dense operands and any storage admission that must live through their use.
#[derive(Clone)]
pub struct DenseAttention<T> {
    keys: T,
    values: T,
    backing_bytes: u64,
    realization_peak_bytes: u64,
    _admission: Option<Rc<dyn std::any::Any>>,
    transfer_pool: Option<Rc<dyn AttentionTransferPool>>,
}

impl<T> DenseAttention<T> {
    /// Attaches an owning storage reservation to a completed realization.
    pub fn admitted(
        keys: T,
        values: T,
        bytes: u64,
        peak_bytes: u64,
        reservation: impl std::any::Any,
        transfer_pool: Option<Rc<dyn AttentionTransferPool>>,
    ) -> Self {
        Self {
            keys,
            values,
            backing_bytes: bytes,
            realization_peak_bytes: peak_bytes,
            transfer_pool,
            _admission: Some(Rc::new(reservation)),
        }
    }
    /// Source allocation peak while obtaining these operands.
    pub fn realization_peak_bytes(&self) -> u64 {
        self.realization_peak_bytes
    }

    /// Live bytes allocated for these dense operands during realization.
    pub fn realized_result_bytes(&self) -> u64 {
        if self.realization_peak_bytes == 0 {
            0
        } else {
            self.backing_bytes
        }
    }

    /// Borrows both operands without releasing the backing reservation.
    pub fn operands(&self) -> (&T, &T) {
        (&self.keys, &self.values)
    }

    /// Retains backing admission when observed or transformed tensors can alias it.
    pub fn with_operands(self, keys: T, values: T) -> Self {
        Self {
            keys,
            values,
            ..self
        }
    }
}

#[derive(Clone)]
enum Backing<T> {
    Tensors(DenseAttention<T>),
    Reader(Rc<dyn AttentionHistory<T>>, AttentionRealizationUsage),
}

/// Read-only keys and values for a fixed interval of a single publisher.
/// Clones retain that exact publication, including across branch exchange.
#[derive(Clone)]
pub struct RetainedAttention<T> {
    row: AttentionRow,
    positions: Range<i32>,
    backing: Backing<T>,
}

impl<T> fmt::Debug for RetainedAttention<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RetainedAttention")
            .field("positions", &self.positions)
            .finish_non_exhaustive()
    }
}

impl<T: Tensor> RetainedAttention<T> {
    /// Binds an immutable tensor publication ending at the absolute frontier.
    pub fn from_tensors(keys: T, values: T, end: i32) -> Result<Self, Error> {
        Self::from_dense(keys, values, end, 0)
    }

    fn from_dense(keys: T, values: T, end: i32, backing_bytes: u64) -> Result<Self, Error> {
        Self::from_dense_operands(
            DenseAttention {
                keys,
                values,
                backing_bytes,
                realization_peak_bytes: 0,
                _admission: None,
                transfer_pool: None,
            },
            end,
        )
    }

    /// Attaches complete dense operands to a committed absolute interval.
    pub fn from_dense_operands(dense: DenseAttention<T>, end: i32) -> Result<Self, Error> {
        let (keys, values) = dense.operands();
        let row = AttentionRow::from_tensors(keys, values)?;
        if keys.dim(2) <= 0 || keys.dim(2) > end {
            return Err(Error::backend(
                "attention publication differs from its committed interval",
            ));
        }
        Ok(Self {
            row,
            positions: end - keys.dim(2)..end,
            backing: Backing::Tensors(dense),
        })
    }
    /// Binds an immutable block-addressable publication.
    pub fn from_reader(
        positions: Range<i32>,
        row: AttentionRow,
        reader: Rc<dyn AttentionHistory<T>>,
    ) -> Result<Self, Error> {
        row.bytes()?;
        if positions.start < 0 || positions.is_empty() {
            return Err(Error::backend("empty or negative attention history"));
        }
        Ok(Self {
            positions,
            row,
            backing: Backing::Reader(reader, Default::default()),
        })
    }
    /// Attributes future realizations of this publication to its executor.
    pub fn bind_usage(&mut self, usage: &AttentionRealizationUsage) {
        if let Backing::Reader(_, current) = &mut self.backing {
            *current = usage.clone();
        }
    }

    /// Returns the absolute positions in the softmax domain before masking.
    pub fn positions(&self) -> Range<i32> {
        self.positions.clone()
    }
    /// Exact projected representation without payload acquisition.
    pub fn row(&self) -> AttentionRow {
        self.row
    }

    /// Whether a dense handoff needs to realize the block-addressed interval.
    pub fn requires_materialization(&self) -> bool {
        matches!(self.backing, Backing::Reader(..))
    }
    /// Retained backing charged to a snapshot holding this exact publication.
    pub fn retained_bytes(&self, bytes: impl Fn(&T) -> Option<u64>) -> Option<u64> {
        match &self.backing {
            Backing::Tensors(dense) => Some(
                bytes(&dense.keys)?
                    .checked_add(bytes(&dense.values)?)?
                    .max(dense.backing_bytes),
            ),
            Backing::Reader(reader, _) => reader.retained_bytes(),
        }
    }
    /// Peak block-scan scratch measured by a storage-backed reader.
    pub fn peak_scan_scratch_bytes(&self) -> Option<u64> {
        match &self.backing {
            Backing::Reader(reader, _) => reader.peak_scan_scratch_bytes(),
            Backing::Tensors(..) => None,
        }
    }

    /// Source admission follows a dense observation of a paged publication.
    pub fn transfer_pool(&self) -> Option<Rc<dyn AttentionTransferPool>> {
        match &self.backing {
            Backing::Tensors(dense) => dense.transfer_pool.clone(),
            Backing::Reader(reader, _) => Some(reader.transfer_pool()),
        }
    }
    /// Obtains dense operands on the publishing placement.
    pub fn materialize(&self, context: &T::Context) -> Result<DenseAttention<T>, Error> {
        match &self.backing {
            Backing::Tensors(dense) => Ok(dense.clone()),
            Backing::Reader(reader, usage) => reader.materialize(context, usage),
        }
    }
    /// Queries retained keys only. No proposal position participates as a key.
    pub fn attend<B: NeuralBackend<Tensor = T>>(
        &self,
        queries: T,
        scale: f32,
        arithmetic: crate::AttentionArithmetic,
        mask: Option<&T>,
        context: &T::Context,
    ) -> Result<T, Error> {
        if queries.shape().len() != 4 || queries.dim(2) != 1 {
            return Err(Error::backend(
                "retained-only attention requires one query position",
            ));
        }
        // F16 and BF16 also promote to F32 when mixed. Preserve the higher
        // precision query and leave K/V conversion to the bounded native operator.
        use crate::TensorElementType::{Bf16, F16, F32};
        let queries = if queries.element_type() == Some(self.row.element) {
            queries
        } else if matches!(queries.element_type(), Some(F16 | Bf16 | F32))
            && matches!(self.row.element, F16 | Bf16 | F32)
        {
            queries.cast_float(F32, context)?
        } else {
            return Err(Error::backend(
                "unsupported mixed retained attention precision",
            ));
        };
        match &self.backing {
            Backing::Tensors(dense) => B::retained_attention(
                crate::AttentionRequest {
                    queries,
                    keys: dense.keys.clone(),
                    values: dense.values.clone(),
                    scale,
                    arithmetic,
                    mask,
                    sinks: None,
                    softcap: None,
                },
                context,
            ),
            Backing::Reader(reader, _) => reader.attend(queries, scale, arithmetic, mask, context),
        }
    }

    /// Binds the suffix of an immutable append publication, retaining the backing
    /// allowance even when a short visible window aliases a larger allocation.
    pub fn from_publication(
        keys: &T,
        values: &T,
        end: i32,
        window: Option<i32>,
        backing_bytes: u64,
        context: &T::Context,
    ) -> Result<Self, Error> {
        let length = window.map_or(end, |w| w.min(end));
        if keys.shape().len() != 4
            || values.shape().len() != 4
            || keys.dim(2) != values.dim(2)
            || length <= 0
            || keys.dim(2) < length
        {
            return Err(Error::backend(
                "publisher does not cover the declared attention history",
            ));
        }
        let suffix = |t: &T| {
            if t.dim(2) == length {
                Ok(t.clone())
            } else {
                t.index(
                    &[
                        Index::Full,
                        Index::Full,
                        Index::Range(t.dim(2) - length, t.dim(2)),
                    ],
                    context,
                )
            }
        };
        Self::from_dense(suffix(keys)?, suffix(values)?, end, backing_bytes)
    }
}
