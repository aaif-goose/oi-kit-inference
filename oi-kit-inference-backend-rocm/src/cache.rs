//! Key/value cache storage on the device.
//!
//! A resident prefix owns one capacity buffer per cached tensor (per layer,
//! keys and values separately): `[batch, heads, capacity, width]`, of which
//! the first `length` positions are visible. Appends within capacity write
//! the new positions in place, the keys and values of one append in one
//! launch (`Array::copy_pairs`); attention reads strided
//! views of the buffer. Growth allocates the capacity the cache asks for,
//! copies the visible prefix on the device and writes the update; the old
//! buffer is released once its pending reads complete.
//!
//! Positions a prefix handle shows are never rewritten while that handle,
//! a clone of it, or a view taken from it lives: every handle claims its
//! length, views (and views derived from them through the tensor contract)
//! hold the claim of the handle they came from, and an append from length
//! `n` writes in place only when no live claim exceeds `n`. A truncated or
//! restored prefix therefore appends in place once the longer handles and
//! their views are dropped, which is how speculation rolls back without
//! copying; while one lives, the append copies the visible prefix into new
//! capacity instead.
//!
//! Nothing here waits on the host except the operations whose contract
//! returns host data or establishes completion: `copy_to_host`,
//! `settle_tensors`, `synchronize` and a cache copy scope's `settle`.

use std::{
    collections::{BTreeMap, HashMap},
    ops::Range,
    sync::{Arc, Mutex, OnceLock},
};

use oi_kit_inference_checkpoint::StoredDtype;
use oi_kit_inference_core::{
    cache::mechanisms::{
        CacheCopyScope, CacheCopySubmission, CacheHostBuffer, CacheHostTensor,
        CacheSnapshotTensorCosts, CacheTensorStorage, CacheTransferLane, LiveCacheAppendBackend,
        LiveCacheBackend, ResidentAppendStorage, ResidentKeyValueStorage,
    },
    BackendFailure, BackendFailureKind,
};
use oi_kit_inference_nn::{
    mechanism_memory::{MechanismInvocation, MechanismMemoryContract},
    AttentionMask, AttentionRequest, Error, Index, Tensor,
};
use saferocm::{Array, DType};

use crate::{
    attention, capture::native_failure as native, device::lock, intervention::wrap as tensor,
    into_failure, RocmContext, RocmPlacement, RocmTensor,
};

mod paged;
mod pooling;

pub use paged::RocmBlockwiseAttention;

/// Native cache mechanisms of the ROCm backend.
#[derive(Clone, Copy, Debug)]
pub struct RocmCacheStorage;

/// The device a cache transfers to and from: the ordinal of a bound
/// execution context, or none before a context is bound (the host device of
/// the cache contract; there is no host execution on ROCm).
#[derive(Clone, Debug)]
pub struct RocmCacheDevice(Option<RocmContext>);

impl RocmCacheDevice {
    fn ordinal(&self) -> Option<usize> {
        self.0.as_ref().map(|context| context.placement().ordinal())
    }
}

impl PartialEq for RocmCacheDevice {
    fn eq(&self, other: &Self) -> bool {
        self.ordinal() == other.ordinal()
    }
}

impl Eq for RocmCacheDevice {}

/// Host bytes of one cache tensor.
#[derive(Debug)]
pub struct RocmCacheBuffer {
    shape: Vec<usize>,
    dtype: StoredDtype,
    bytes: Box<[u8]>,
}

/// Completion of a cache transfer or of the work producing a page.
#[derive(Clone, Debug)]
pub struct RocmCacheEvent(saferocm::Completion);

/// A visible key or value prefix of a capacity buffer.
#[derive(Clone)]
pub struct RocmCachePrefix {
    backing: Arc<Backing>,
    length: i32,
    claim: Arc<Claim>,
}

impl std::fmt::Debug for RocmCachePrefix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RocmCachePrefix")
            .field("length", &self.length)
            .field("capacity", &self.backing.capacity)
            .finish()
    }
}

struct Backing {
    /// `[batch, heads, capacity, width]`; positions beyond every claim are
    /// unspecified.
    array: Array,
    capacity: i32,
    /// The tensor a full prefix shares, kept with whatever claim it holds.
    _shared: Option<RocmTensor>,
    /// Live prefix lengths and the number of handles claiming each.
    claims: Mutex<BTreeMap<i32, usize>>,
}

struct Claim {
    backing: Arc<Backing>,
    length: i32,
}

impl Drop for Claim {
    fn drop(&mut self) {
        let mut claims = self.backing.lock_claims();
        if let Some(count) = claims.get_mut(&self.length) {
            *count -= 1;
            if *count == 0 {
                claims.remove(&self.length);
            }
        }
    }
}

impl Backing {
    fn lock_claims(&self) -> std::sync::MutexGuard<'_, BTreeMap<i32, usize>> {
        lock(&self.claims)
    }

    /// Registers a handle of `length` positions; the caller holds the lock.
    fn claim(self: &Arc<Self>, claims: &mut BTreeMap<i32, usize>, length: i32) -> RocmCachePrefix {
        *claims.entry(length).or_insert(0) += 1;
        RocmCachePrefix {
            backing: Arc::clone(self),
            length,
            claim: Arc::new(Claim {
                backing: Arc::clone(self),
                length,
            }),
        }
    }

    fn bytes_per_position(&self) -> u64 {
        let shape = self.array.shape();
        (shape[0] * shape[1] * shape[3] * self.array.dtype().size()) as u64
    }
}

/// Whether `count` positions can be written after `length` without
/// overwriting positions a live handle shows.
fn writable(claims: &BTreeMap<i32, usize>, length: i32, count: i32, capacity: i32) -> bool {
    count >= 0
        && length.checked_add(count).is_some_and(|end| end <= capacity)
        && claims.keys().next_back().is_none_or(|&last| last <= length)
}

fn invalid(detail: impl Into<String>) -> BackendFailure {
    BackendFailure::invalid_input(detail).with_model_state_preserved(true)
}

pub(crate) fn stored_dtype(dtype: DType) -> StoredDtype {
    match dtype {
        DType::F32 => StoredDtype::F32,
        DType::F16 => StoredDtype::F16,
        DType::BF16 => StoredDtype::BF16,
        DType::F64 => StoredDtype::F64,
        DType::I8 => StoredDtype::I8,
        DType::I16 => StoredDtype::I16,
        DType::I32 => StoredDtype::I32,
        DType::I64 => StoredDtype::I64,
        DType::U8 => StoredDtype::U8,
        DType::U16 => StoredDtype::U16,
        DType::U32 => StoredDtype::U32,
        DType::U64 => StoredDtype::U64,
        DType::Bool => StoredDtype::Bool,
    }
}

fn native_dtype(dtype: &StoredDtype) -> Result<DType, BackendFailure> {
    Ok(match dtype {
        StoredDtype::F32 => DType::F32,
        StoredDtype::F16 => DType::F16,
        StoredDtype::BF16 => DType::BF16,
        StoredDtype::F64 => DType::F64,
        StoredDtype::I8 => DType::I8,
        StoredDtype::I16 => DType::I16,
        StoredDtype::I32 => DType::I32,
        StoredDtype::I64 => DType::I64,
        StoredDtype::U8 => DType::U8,
        StoredDtype::U16 => DType::U16,
        StoredDtype::U32 => DType::U32,
        StoredDtype::U64 => DType::U64,
        StoredDtype::Bool => DType::Bool,
        other => {
            return Err(BackendFailure::unsupported(format!(
                "ROCm cache tensors cannot hold {other:?}"
            )))
        }
    })
}

fn payload_bytes(tensor: &RocmTensor) -> u64 {
    let array = tensor.array();
    (array.element_count() * array.dtype().size()) as u64
}

fn token_selection(
    tensor: &RocmTensor,
    axis: usize,
    range: &Range<i32>,
) -> Result<Vec<Index>, BackendFailure> {
    let shape = tensor.shape();
    let length = *shape
        .get(axis)
        .ok_or_else(|| invalid("cache axis is out of range"))?;
    if range.start < 0 || range.end < range.start || range.end > length {
        return Err(invalid("cache interval is outside the selected axis"));
    }
    let mut indexes = vec![Index::Full; shape.len()];
    indexes[axis] = Index::Range(range.start, range.end);
    Ok(indexes)
}

fn ready_tensors<'a>(tensors: impl IntoIterator<Item = &'a RocmTensor>) -> saferocm::Completion {
    let uses: Vec<_> = tensors
        .into_iter()
        .map(|tensor| tensor.array().buffer().last_use())
        .collect();
    saferocm::Completion::join(&uses)
}

/// An independent contiguous copy, enqueued.
fn independent_copy(
    source: &RocmTensor,
    context: &RocmContext,
) -> Result<RocmTensor, BackendFailure> {
    context.check_healthy()?;
    let array = source.array();
    let mut copy = Array::empty_on(context.stream(), array.dtype(), array.shape())
        .map_err(native(context, "copy cache tensor"))?;
    array
        .copy_into(context.stream(), &mut copy)
        .map_err(native(context, "copy cache tensor"))?;
    tensor(copy)
}

impl CacheHostBuffer for RocmCacheStorage {
    type Buffer = RocmCacheBuffer;

    fn allocate(shape: &[usize], dtype: StoredDtype) -> Result<Self::Buffer, BackendFailure> {
        let width = native_dtype(&dtype)?.size();
        let length = shape
            .iter()
            .try_fold(width, |n, &dimension| n.checked_mul(dimension))
            .ok_or_else(|| invalid("cache buffer byte count overflows"))?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(length)
            .map_err(|error| BackendFailure::new(BackendFailureKind::ResourceExhausted, error))?;
        bytes.resize(length, 0);
        Ok(RocmCacheBuffer {
            shape: shape.to_vec(),
            dtype,
            bytes: bytes.into_boxed_slice(),
        })
    }

    fn bytes_mut(buffer: &mut Self::Buffer) -> Result<&mut [u8], BackendFailure> {
        Ok(&mut buffer.bytes)
    }
}

/// Process-wide auxiliary timelines of a device, by purpose.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Lane {
    Transfer(u8),
    /// Copies requested without an execution context (`fork_tensor`).
    Copy,
    /// Host reads requested without an execution context.
    Inspect,
}

/// The process-wide context that reads values of device `ordinal` when a
/// contract supplies no execution context. `saferocm` orders its reads after
/// the values' pending writes on other streams.
pub(crate) fn inspection_context(ordinal: usize) -> Result<RocmContext, BackendFailure> {
    lane_context(ordinal, Lane::Inspect)
}

/// One process-wide context per device and lane, so cache transfers
/// overlap execution instead of queueing behind it. Cross-stream ordering
/// of the buffers they share is established on the device by `saferocm`.
fn lane_context(ordinal: usize, lane: Lane) -> Result<RocmContext, BackendFailure> {
    static LANES: OnceLock<Mutex<HashMap<(usize, Lane), RocmContext>>> = OnceLock::new();
    let key = (ordinal, lane);
    let mut lanes = lock(LANES.get_or_init(Default::default));
    if let Some(context) = lanes.get(&key).filter(|context| !context.fenced()) {
        return Ok(context.clone());
    }
    let context = RocmContext::open_placement(RocmPlacement::gpu(ordinal))?;
    lanes.insert(key, context.clone());
    Ok(context)
}

impl LiveCacheBackend for RocmCacheStorage {
    type Tensor = RocmTensor;
    type Host = Arc<RocmCacheBuffer>;
    type Device = RocmCacheDevice;
    type Queue = RocmContext;
    type Event = RocmCacheEvent;

    fn shape(tensor: &RocmTensor) -> &[i32] {
        tensor.shape()
    }

    fn dtype(tensor: &RocmTensor) -> StoredDtype {
        stored_dtype(tensor.array().dtype())
    }

    fn bytes(tensor: &RocmTensor) -> u64 {
        payload_bytes(tensor)
    }

    fn copy_tensor(tensor: &RocmTensor, queue: &RocmContext) -> Result<RocmTensor, BackendFailure> {
        let _profile =
            crate::performance::Profile::in_phase(oi_kit_inference_core::performance::Phase::Cache);
        independent_copy(tensor, queue)
    }

    fn settle_tensors(tensors: &[&RocmTensor]) -> Result<(), BackendFailure> {
        ready_tensors(tensors.iter().copied())
            .wait()
            .map_err(|error| crate::error::failure(error, "settle cache tensors"))
    }

    fn device_ready(tensors: [&RocmTensor; 2]) -> Result<RocmCacheEvent, BackendFailure> {
        Ok(RocmCacheEvent(ready_tensors(tensors)))
    }

    fn device(queue: &RocmContext) -> Result<RocmCacheDevice, BackendFailure> {
        queue.check_healthy()?;
        Ok(RocmCacheDevice(Some(queue.clone())))
    }

    fn host_device() -> RocmCacheDevice {
        RocmCacheDevice(None)
    }

    fn transfer_queue(
        device: RocmCacheDevice,
        lane: CacheTransferLane,
    ) -> Result<RocmContext, BackendFailure> {
        let lane = Lane::Transfer(match lane {
            CacheTransferLane::Promotion => 0,
            CacheTransferLane::Demotion => 1,
            CacheTransferLane::Persistence => 2,
        });
        match device.0 {
            Some(context) => {
                context.check_healthy()?;
                lane_context(context.placement().ordinal(), lane)
            }
            // Reads through it follow each tensor's own device (see
            // `copy_to_host`); uploads through it land on device 0.
            None => lane_context(0, lane),
        }
    }

    fn host_capacity_bound(bytes: u64) -> Result<u64, BackendFailure> {
        Ok(bytes)
    }

    fn host_capacity(host: &Self::Host) -> Result<u64, BackendFailure> {
        Ok(host.bytes.len() as u64)
    }

    fn host_payload(host: &Self::Host) -> Result<CacheHostTensor<'_>, BackendFailure> {
        Ok(CacheHostTensor {
            shape: host.shape.clone(),
            dtype: host.dtype.clone(),
            bytes: &host.bytes,
        })
    }

    fn freeze_host(buffer: RocmCacheBuffer) -> Self::Host {
        Arc::new(buffer)
    }

    fn copy_to_host<const N: usize>(
        tensors: [&RocmTensor; N],
        queue: &RocmContext,
    ) -> Result<[Self::Host; N], BackendFailure> {
        let _profile =
            crate::performance::Profile::in_phase(oi_kit_inference_core::performance::Phase::Cache);
        queue.check_healthy()?;
        let mut outputs = Vec::with_capacity(N);
        for tensor in tensors {
            let array = tensor.array();
            let ordinal = array.device().ordinal();
            let reader = if ordinal == queue.device().ordinal() {
                queue.clone()
            } else {
                let ordinal =
                    usize::try_from(ordinal).map_err(|_| invalid("invalid device ordinal"))?;
                lane_context(ordinal, Lane::Transfer(1))?
            };
            let bytes = array
                .to_bytes(reader.stream())
                .map_err(native(&reader, "copy cache tensor to host"))?;
            outputs.push(Arc::new(RocmCacheBuffer {
                shape: array.shape().to_vec(),
                dtype: stored_dtype(array.dtype()),
                bytes: bytes.into_boxed_slice(),
            }));
        }
        outputs
            .try_into()
            .map_err(|_| invalid("cache transfer output count differs"))
    }

    fn copy_to_device<const N: usize>(
        buffers: [&Self::Host; N],
        queue: &RocmContext,
    ) -> Result<[(RocmTensor, RocmCacheEvent); N], BackendFailure> {
        let _profile =
            crate::performance::Profile::in_phase(oi_kit_inference_core::performance::Phase::Cache);
        queue.check_healthy()?;
        let mut outputs = Vec::with_capacity(N);
        for buffer in buffers {
            let array = Array::from_bytes(
                queue.stream(),
                native_dtype(&buffer.dtype)?,
                &buffer.shape,
                &buffer.bytes,
            )
            .map_err(native(queue, "copy cache tensor to the device"))?;
            let event = RocmCacheEvent(array.buffer().last_use());
            outputs.push((tensor(array)?, event));
        }
        outputs
            .try_into()
            .map_err(|_| invalid("cache transfer output count differs"))
    }

    fn wait_on(event: &RocmCacheEvent, queue: &RocmContext) -> Result<(), BackendFailure> {
        queue.check_healthy()?;
        queue
            .stream()
            .wait(&event.0)
            .map_err(native(queue, "order after a cache transfer"))
    }

    fn synchronize(event: RocmCacheEvent) -> Result<(), BackendFailure> {
        let _profile =
            crate::performance::Profile::in_phase(oi_kit_inference_core::performance::Phase::Cache);
        event
            .0
            .wait()
            .map_err(|error| crate::error::failure(error, "complete a cache transfer"))
    }
}

impl LiveCacheAppendBackend for RocmCacheStorage {
    fn slice_tokens(
        tensor: &RocmTensor,
        axis: usize,
        range: Range<i32>,
        queue: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        tensor
            .index(&token_selection(tensor, axis, &range)?, queue)
            .map_err(into_failure)
    }

    fn concatenate_tokens(
        slices: &[&RocmTensor],
        axis: usize,
        queue: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        let values: Vec<RocmTensor> = slices.iter().map(|&tensor| tensor.clone()).collect();
        let axis = i32::try_from(axis).map_err(|_| invalid("cache axis is out of range"))?;
        RocmTensor::concatenate(&values, axis, queue).map_err(into_failure)
    }

    /// A compact copy unless the tensor already is its whole allocation.
    /// The copy is enqueued; the input's allocation is released once the
    /// copy has read it, so nothing waits here.
    fn compact_tokens(
        tensor: &RocmTensor,
        queue: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        queue.check_healthy()?;
        tensor.compact(queue).map_err(into_failure)
    }
}

impl CacheTensorStorage for RocmCacheStorage {
    type Value = RocmTensor;

    fn into_value(tensor: RocmTensor) -> RocmTensor {
        tensor
    }

    fn into_storage(value: RocmTensor) -> RocmTensor {
        value
    }

    fn storage_ref(tensor: &RocmTensor) -> &RocmTensor {
        tensor
    }

    fn borrow_value(tensor: &RocmTensor) -> &RocmTensor {
        tensor
    }

    fn zeroed_cache_tensor(
        shape: &[i32],
        like: &RocmTensor,
        queue: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        let shape = shape
            .iter()
            .map(|&dim| usize::try_from(dim))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| invalid("negative cache tensor dimension"))?;
        tensor(
            Array::zeros(queue.stream(), like.array().dtype(), &shape)
                .map_err(native(queue, "allocate cache tensor"))?,
        )
    }

    fn allocate_tokens(
        like: &RocmTensor,
        axis: usize,
        capacity: i32,
        queue: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        let _profile =
            crate::performance::Profile::in_phase(oi_kit_inference_core::performance::Phase::Cache);
        let mut shape = like.shape().to_vec();
        *shape
            .get_mut(axis)
            .ok_or_else(|| invalid("cache allocation axis is out of range"))? = capacity;
        Self::zeroed_cache_tensor(&shape, like, queue)
    }

    /// Writes in place when `target` is the only handle to its allocation
    /// (no other holder can observe the change); otherwise writes into a
    /// copy that replaces `target` once the write is enqueued, so a failure
    /// leaves `target` and its aliases as they were.
    fn write_tokens(
        target: &mut RocmTensor,
        axis: usize,
        positions: Range<i32>,
        source: &RocmTensor,
        queue: &RocmContext,
    ) -> Result<(), BackendFailure> {
        let _profile =
            crate::performance::Profile::in_phase(oi_kit_inference_core::performance::Phase::Cache);
        queue.check_healthy()?;
        let selection = token_selection(target, axis, &positions)?;
        let mut expected = target.shape().to_vec();
        expected[axis] = positions.end - positions.start;
        if source.shape() != expected.as_slice() || source.array().dtype() != target.array().dtype()
        {
            return Err(invalid(
                "cache update shape or type differs from the selected interval",
            ));
        }
        let copy = if target.array().buffer().is_exclusive() {
            None
        } else {
            Some(independent_copy(target, queue)?)
        };
        let written = copy.as_ref().unwrap_or(target);
        let mut destination = written
            .index(&selection, queue)
            .map_err(into_failure)?
            .array()
            .clone();
        source
            .array()
            .copy_into(queue.stream(), &mut destination)
            .map_err(native(queue, "write cache tokens"))?;
        drop(destination);
        if let Some(copy) = copy {
            *target = copy;
        }
        Ok(())
    }

    fn snapshot_tensor_costs() -> Option<CacheSnapshotTensorCosts> {
        // The copy's size class is at most twice its payload.
        Some(CacheSnapshotTensorCosts {
            tensor_metadata: 4096,
            dimension_metadata: 16,
            copy_buffers: 3,
            floating_width: 8,
        })
    }

    fn fork_tensor(tensor: &RocmTensor) -> Result<RocmTensor, BackendFailure> {
        let ordinal = usize::try_from(tensor.array().device().ordinal())
            .map_err(|_| invalid("invalid device ordinal"))?;
        independent_copy(tensor, &lane_context(ordinal, Lane::Copy)?)
    }
}

impl RocmCacheStorage {
    fn validate_prefix_update(
        prefix: &RocmCachePrefix,
        update: &RocmTensor,
    ) -> Result<i32, BackendFailure> {
        let backing = prefix.backing.array.shape();
        let shape = update.shape();
        let matches = shape.len() == 4
            && update.array().dtype() == prefix.backing.array.dtype()
            && [0, 1, 3]
                .into_iter()
                .all(|axis| usize::try_from(shape[axis]).ok() == Some(backing[axis]));
        if !matches {
            return Err(invalid(
                "cache append geometry or dtype differs from the prefix",
            ));
        }
        Ok(shape[2])
    }

    /// A fresh capacity buffer holding `initial` (`[b, h, length, w]`).
    fn fresh_backing(
        initial: &Array,
        capacity: i32,
        queue: &RocmContext,
    ) -> Result<Arc<Backing>, BackendFailure> {
        let mut shape = initial.shape().to_vec();
        shape[2] = usize::try_from(capacity).map_err(|_| invalid("negative cache capacity"))?;
        let array = Array::empty_on(queue.stream(), initial.dtype(), &shape)
            .map_err(native(queue, "allocate cache capacity"))?;
        if initial.shape()[2] > 0 {
            let mut destination = array
                .narrow(2, 0, initial.shape()[2])
                .map_err(native(queue, "cache prefix view"))?;
            initial
                .copy_into(queue.stream(), &mut destination)
                .map_err(native(queue, "copy cache prefix"))?;
        }
        Ok(Arc::new(Backing {
            array,
            capacity,
            _shared: None,
            claims: Mutex::new(BTreeMap::new()),
        }))
    }

    fn suffix(
        backing: &Backing,
        start: i32,
        count: i32,
        queue: &RocmContext,
    ) -> Result<Array, BackendFailure> {
        backing
            .array
            .narrow(2, start as usize, count as usize)
            .map_err(native(queue, "cache suffix view"))
    }

    /// The prefix after appending `update` and, unless it is empty, the
    /// suffix view the update must be copied into: in place, or in fresh
    /// capacity holding a copy of the visible prefix.
    fn append_one(
        prefix: &RocmCachePrefix,
        update: &RocmTensor,
        capacity: i32,
        queue: &RocmContext,
    ) -> Result<(RocmCachePrefix, Option<Array>), BackendFailure> {
        let count = Self::validate_prefix_update(prefix, update)?;
        if count == 0 {
            return Ok((prefix.clone(), None));
        }
        let end = prefix
            .length
            .checked_add(count)
            .ok_or_else(|| invalid("cache append overflow"))?;
        let in_place = {
            let mut claims = prefix.backing.lock_claims();
            writable(&claims, prefix.length, count, prefix.backing.capacity)
                .then(|| prefix.backing.claim(&mut claims, end))
        };
        if let Some(appended) = in_place {
            // On failure the new claim is dropped with `appended`, so the
            // suffix becomes writable again.
            let suffix = Self::suffix(&prefix.backing, prefix.length, count, queue)?;
            return Ok((appended, Some(suffix)));
        }
        if capacity < end {
            return Err(invalid("cache append capacity below required extent"));
        }
        let visible = prefix
            .backing
            .array
            .narrow(2, 0, prefix.length as usize)
            .map_err(native(queue, "cache prefix view"))?;
        let backing = Self::fresh_backing(&visible, capacity, queue)?;
        if prefix.length > 0 {
            queue.record_prefix_copy(visible.element_count() * visible.dtype().size());
        }
        let appended = {
            let mut claims = backing.lock_claims();
            backing.claim(&mut claims, end)
        };
        let suffix = Self::suffix(&backing, prefix.length, count, queue)?;
        Ok((appended, Some(suffix)))
    }
}

impl ResidentKeyValueStorage for RocmCacheStorage {
    type Prefix = RocmCachePrefix;

    fn resident_attention(
        request: AttentionRequest<'_, RocmTensor>,
        queue: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        request.validate()?;
        attention::attention(
            &request.queries,
            &request.keys,
            &request.values,
            request.scale,
            attention::ScoreAdjustments {
                mask: request
                    .mask
                    .map_or(AttentionMask::None, AttentionMask::Tensor),
                sinks: request.sinks,
                softcap: request.softcap,
            },
            request.arithmetic,
            queue,
        )
    }

    fn describe_resident_append(
        invocation: &MechanismInvocation,
        _: ResidentAppendStorage<'_, RocmTensor>,
    ) -> Result<MechanismMemoryContract, Error> {
        MechanismMemoryContract::unknown(invocation)
    }

    fn new_prefix(
        tensor: &RocmTensor,
        capacity: i32,
        queue: &RocmContext,
    ) -> Result<RocmCachePrefix, BackendFailure> {
        queue.check_healthy()?;
        let shape = tensor.shape();
        if shape.len() != 4 {
            return Err(invalid(
                "cache prefix needs a [batch, heads, tokens, width] tensor",
            ));
        }
        let length = shape[2];
        if capacity < length {
            return Err(invalid("cache capacity cannot truncate a new prefix"));
        }
        // A full prefix has no writable suffix, so it can share the input.
        let backing = if capacity == length {
            Arc::new(Backing {
                array: tensor.array().clone(),
                capacity,
                _shared: Some(tensor.clone()),
                claims: Mutex::new(BTreeMap::new()),
            })
        } else {
            Self::fresh_backing(tensor.array(), capacity, queue)?
        };
        let mut claims = backing.lock_claims();
        Ok(backing.claim(&mut claims, length))
    }

    fn append_prefixes<const N: usize>(
        appends: [(&RocmCachePrefix, &RocmTensor); N],
        capacity: i32,
        queue: &RocmContext,
    ) -> Result<[RocmCachePrefix; N], BackendFailure> {
        let _profile =
            crate::performance::Profile::in_phase(oi_kit_inference_core::performance::Phase::Cache);
        queue.check_healthy()?;
        for (prefix, update) in appends {
            Self::validate_prefix_update(prefix, update)?;
        }
        let mut results = Vec::with_capacity(N);
        let mut writes = Vec::with_capacity(N);
        for (prefix, update) in appends {
            let (appended, suffix) = Self::append_one(prefix, update, capacity, queue)?;
            results.push(appended);
            if let Some(suffix) = suffix {
                writes.push((update.array(), suffix));
            }
        }
        // Keys and values are written in one launch.
        for chunk in writes.chunks_mut(saferocm::array::MAX_COPY_PAIRS) {
            let mut pairs: Vec<(&Array, &mut Array)> = chunk
                .iter_mut()
                .map(|(update, suffix)| (*update, suffix))
                .collect();
            Array::copy_pairs(queue.stream(), &mut pairs)
                .map_err(native(queue, "append cache tokens"))?;
        }
        results
            .try_into()
            .map_err(|_| invalid("cache append result count differs"))
    }

    fn prefix_view(
        prefix: &RocmCachePrefix,
        queue: &RocmContext,
    ) -> Result<RocmTensor, BackendFailure> {
        let view = tensor(
            prefix
                .backing
                .array
                .narrow(2, 0, prefix.length as usize)
                .map_err(native(queue, "cache prefix view"))?,
        )?;
        Ok(view.with_owner(prefix.claim.clone()))
    }

    fn truncate_prefix(
        prefix: &RocmCachePrefix,
        length: i32,
    ) -> Result<RocmCachePrefix, BackendFailure> {
        if !(0..=prefix.length).contains(&length) {
            return Err(invalid("cache truncation lies outside the visible prefix"));
        }
        let mut claims = prefix.backing.lock_claims();
        Ok(prefix.backing.claim(&mut claims, length))
    }

    fn prefix_capacity(prefix: &RocmCachePrefix) -> i32 {
        prefix.backing.capacity
    }

    fn prefix_spare_bytes(prefix: &RocmCachePrefix) -> u64 {
        prefix.backing.bytes_per_position() * (prefix.backing.capacity - prefix.length) as u64
    }

    fn can_append_prefix_without_copy(prefix: &RocmCachePrefix, count: i32) -> bool {
        writable(
            &prefix.backing.lock_claims(),
            prefix.length,
            count,
            prefix.backing.capacity,
        )
    }
}

/// Resources of a cache copy transaction, kept until its roots complete.
pub struct RocmCopyScope<R: 'static> {
    context: RocmContext,
    resources: Option<R>,
}

impl<R: 'static> CacheCopyScope<RocmTensor, R> for RocmCopyScope<R> {
    fn resources(&self) -> &R {
        self.resources
            .as_ref()
            .expect("resources live until finish")
    }

    fn resources_mut(&mut self) -> &mut R {
        self.resources
            .as_mut()
            .expect("resources live until finish")
    }

    fn settle(&mut self, roots: &[RocmTensor]) -> Result<(), BackendFailure> {
        for root in roots {
            self.context
                .check_device(root.array())
                .map_err(into_failure)?;
        }
        let completion = saferocm::Completion::join([
            &self.context.stream().completion(),
            &ready_tensors(roots),
        ]);
        completion.wait().map_err(|error| {
            // The resources stay with the failed completion forever.
            crate::retirement::after(completion.clone(), self.resources.take());
            self.context.failure(error, "settle cache copies")
        })
    }

    fn finish(self) {}
}

impl CacheCopySubmission for RocmCacheStorage {
    type CopyScope<R: 'static> = RocmCopyScope<R>;

    fn begin_copy<R: 'static>(
        queue: &RocmContext,
        resources: R,
    ) -> Result<RocmCopyScope<R>, BackendFailure> {
        queue.check_healthy()?;
        Ok(RocmCopyScope {
            context: queue.clone(),
            resources: Some(resources),
        })
    }

    /// The resources of a failed copy are retired with this thread's other
    /// owners and never become releasable, so nothing is reclaimed here.
    fn reclaim_copies() {}
}
