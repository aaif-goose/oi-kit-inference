//! Device and pinned host memory with deferred retirement.
//!
//! Every device allocation goes through the device's allocator, which keeps
//! byte accounting and a size-class cache on top of plain `hipMalloc` and
//! `hipFree`.
//!
//! Buffers are reference-counted. Each stream operation that reads or writes
//! a buffer records one event on its stream after submission and stores it
//! in the buffer as that stream's last use, replacing the stream's previous
//! event (stream order makes the earlier one redundant). When the last
//! handle is dropped, the allocation moves to the device's retirement queue
//! together with those events and becomes reusable only once every event has
//! completed. The queue is polled without blocking on each allocation and by
//! [`Device::poll_retired`]; no host callbacks are involved.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

use saferocm_sys as sys;

use crate::device::{activate, Device};
use crate::error::{add, hip_check, mul, Error, Result};
use crate::stream::{Event, Stream};
use crate::sync::lock;

/// Plain-old-data element types that may be copied to and from device
/// memory byte-for-byte.
///
/// # Safety
/// Implementors must have no padding, no invalid bit patterns and no
/// pointers or drop glue.
pub unsafe trait Pod: Copy + Send + Sync + 'static {}

macro_rules! pod {
    ($($ty:ty),*) => { $(
        // SAFETY: primitive numeric type without padding or invalid values.
        unsafe impl Pod for $ty {}
    )* };
}
pod!(
    u8,
    i8,
    u16,
    i16,
    u32,
    i32,
    u64,
    i64,
    f32,
    f64,
    half::f16,
    half::bf16
);

fn as_bytes<T: Pod>(values: &[T]) -> &[u8] {
    // SAFETY: `T: Pod` has no padding, so every byte is initialized.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

fn as_bytes_mut<T: Pod>(values: &mut [T]) -> &mut [u8] {
    // SAFETY: `T: Pod` accepts every bit pattern.
    unsafe {
        std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), std::mem::size_of_val(values))
    }
}

const MIN_CLASS: usize = 512;
const SMALL_LIMIT: usize = 1 << 20;
const LARGE_GRANULE: usize = 2 << 20;

/// The allocation size used for a request of `bytes`: powers of two from
/// 512 bytes up to 1 MiB, then multiples of 2 MiB.
pub fn size_class(bytes: usize) -> Result<usize> {
    let bytes = bytes.max(MIN_CLASS);
    if bytes <= SMALL_LIMIT {
        Ok(bytes.next_power_of_two())
    } else {
        let granules = bytes.div_ceil(LARGE_GRANULE);
        mul(granules, LARGE_GRANULE, "allocation size class")
    }
}

/// Byte accounting of one device's allocator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryStats {
    /// Size-class bytes held by live buffers.
    pub active_bytes: usize,
    /// Bytes of dropped buffers whose last use has not completed yet.
    pub retiring_bytes: usize,
    /// Bytes held in the size-class cache, ready for reuse.
    pub cached_bytes: usize,
    /// All bytes currently obtained from `hipMalloc`.
    pub reserved_bytes: usize,
    /// The maximum of `reserved_bytes` so far.
    pub peak_reserved_bytes: usize,
    /// Allocations served from the cache.
    pub cache_hits: u64,
    /// Allocations that called `hipMalloc`.
    pub cache_misses: u64,
}

struct Retiring {
    ptr: usize,
    class: usize,
    events: Vec<Arc<Event>>,
}

pub(crate) struct AllocatorState {
    ordinal: i32,
    cache: BTreeMap<usize, Vec<usize>>,
    retiring: Vec<Retiring>,
    cache_limit: Option<usize>,
    stats: MemoryStats,
}

impl AllocatorState {
    pub(crate) fn new(ordinal: i32) -> Self {
        Self {
            ordinal,
            cache: BTreeMap::new(),
            retiring: Vec::new(),
            cache_limit: None,
            stats: MemoryStats::default(),
        }
    }

    fn free(&mut self, ptr: usize, class: usize) -> Result<()> {
        let hip = activate(self.ordinal)?;
        // SAFETY: `ptr` came from `hipMalloc` on this device and no queued
        // work uses it any more.
        hip_check(unsafe { hip.hipFree(ptr as *mut _) }, "hipFree")?;
        self.stats.reserved_bytes -= class;
        Ok(())
    }

    fn release_to_cache(&mut self, ptr: usize, class: usize) -> Result<()> {
        let over_limit = self
            .cache_limit
            .is_some_and(|limit| self.stats.cached_bytes.saturating_add(class) > limit);
        if over_limit {
            self.free(ptr, class)
        } else {
            self.cache.entry(class).or_default().push(ptr);
            self.stats.cached_bytes += class;
            Ok(())
        }
    }

    /// Moves every retiring allocation whose events completed into the
    /// cache. An event error leaves the allocation retiring, so memory that
    /// may still be in use is never reused.
    fn poll(&mut self) -> Result<usize> {
        let mut retired = 0;
        let mut index = 0;
        let mut first_error = None;
        while index < self.retiring.len() {
            let mut complete = true;
            for event in &self.retiring[index].events {
                match event.is_complete() {
                    Ok(true) => {}
                    Ok(false) => {
                        complete = false;
                        break;
                    }
                    Err(error) => {
                        complete = false;
                        first_error.get_or_insert(error);
                        break;
                    }
                }
            }
            if complete {
                let entry = self.retiring.swap_remove(index);
                self.stats.retiring_bytes -= entry.class;
                self.release_to_cache(entry.ptr, entry.class)?;
                retired += 1;
            } else {
                index += 1;
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(retired),
        }
    }

    fn wait_retiring(&mut self) -> Result<()> {
        for entry in &self.retiring {
            for event in &entry.events {
                event.synchronize()?;
            }
        }
        self.poll().map(drop)
    }

    fn trim(&mut self) -> Result<usize> {
        let mut freed = 0;
        let cache = std::mem::take(&mut self.cache);
        for (class, ptrs) in cache {
            for ptr in ptrs {
                self.stats.cached_bytes -= class;
                self.free(ptr, class)?;
                freed += class;
            }
        }
        Ok(freed)
    }

    fn malloc(&mut self, class: usize) -> Result<usize> {
        let hip = activate(self.ordinal)?;
        let mut ptr = std::ptr::null_mut();
        // SAFETY: valid out-pointer.
        hip_check(unsafe { hip.hipMalloc(&mut ptr, class) }, "hipMalloc")?;
        self.stats.reserved_bytes = add(self.stats.reserved_bytes, class, "reserved bytes")?;
        self.stats.peak_reserved_bytes = self
            .stats
            .peak_reserved_bytes
            .max(self.stats.reserved_bytes);
        Ok(ptr as usize)
    }

    fn allocate(&mut self, class: usize) -> Result<usize> {
        self.poll()?;
        if let Some(ptr) = self.cache.get_mut(&class).and_then(Vec::pop) {
            self.stats.cached_bytes -= class;
            self.stats.cache_hits += 1;
            return Ok(ptr);
        }
        self.stats.cache_misses += 1;
        match self.malloc(class) {
            Err(error) if error.is_out_of_memory() => {
                // Return everything that is reclaimable to HIP, then retry.
                self.wait_retiring()?;
                self.trim()?;
                self.malloc(class)
            }
            other => other,
        }
    }
}

impl Drop for AllocatorState {
    fn drop(&mut self) {
        let _ = self.wait_retiring();
        let _ = self.trim();
    }
}

/// The last-use events of one buffer, one per stream that used it.
#[derive(Default)]
pub(crate) struct Uses(Mutex<Vec<(u64, Arc<Event>)>>);

impl Uses {
    fn lock(&self) -> MutexGuard<'_, Vec<(u64, Arc<Event>)>> {
        lock(&self.0)
    }

    pub(crate) fn record(&self, stream: u64, event: &Arc<Event>) {
        let mut uses = self.lock();
        match uses.iter_mut().find(|(id, _)| *id == stream) {
            Some(slot) => slot.1 = Arc::clone(event),
            None => uses.push((stream, Arc::clone(event))),
        }
    }

    fn take(&self) -> Vec<Arc<Event>> {
        self.lock().drain(..).map(|(_, event)| event).collect()
    }

    /// Blocks until every recorded use has completed, then forgets them.
    fn wait(&self) -> Result<()> {
        let events = self.lock().clone();
        for (_, event) in &events {
            event.synchronize()?;
        }
        let mut uses = self.lock();
        uses.retain(|(_, event)| !events.iter().any(|(_, done)| Arc::ptr_eq(done, event)));
        Ok(())
    }
}

/// Something stream work can read or write; its use is recorded so that it
/// outlives the work.
pub(crate) trait Tracked {
    fn uses(&self) -> &Uses;
}

struct BufferInner {
    device: Device,
    ptr: usize,
    len: usize,
    class: usize,
    uses: Uses,
}

impl Drop for BufferInner {
    fn drop(&mut self) {
        let events = self.uses.take();
        let mut state = lock(&self.device.inner.allocator);
        state.stats.active_bytes -= self.class;
        state.stats.retiring_bytes += self.class;
        state.retiring.push(Retiring {
            ptr: self.ptr,
            class: self.class,
            events,
        });
        // Errors here leave the allocation retiring; a later poll retries.
        let _ = state.poll();
    }
}

/// A reference-counted device allocation of `len` bytes.
///
/// Clones share the allocation. The memory returns to the allocator only
/// after the last clone is dropped and all work that used it has completed.
/// The contents are uninitialized until written.
///
/// `DeviceBuffer` is `Send` and `Sync`: it holds the device address as an
/// integer and is only accessed through stream operations.
#[derive(Clone)]
pub struct DeviceBuffer {
    inner: Arc<BufferInner>,
}

impl fmt::Debug for DeviceBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceBuffer")
            .field("device", &self.inner.device.ordinal())
            .field("len", &self.inner.len)
            .finish()
    }
}

impl DeviceBuffer {
    pub fn len(&self) -> usize {
        self.inner.len
    }

    pub fn is_empty(&self) -> bool {
        self.inner.len == 0
    }

    pub fn device(&self) -> &Device {
        &self.inner.device
    }

    /// The device address. Valid while any clone of this buffer lives and
    /// until work recorded against it completes.
    pub fn device_ptr(&self) -> usize {
        self.inner.ptr
    }

    /// Checks that `offset..offset + bytes` lies within the buffer and
    /// returns the device address of `offset`.
    pub(crate) fn range(&self, offset: usize, bytes: usize) -> Result<usize> {
        let end = add(offset, bytes, "buffer range")?;
        if end > self.inner.len {
            return Err(Error::InvalidArgument(format!(
                "range {offset}..{end} exceeds device buffer of {} bytes",
                self.inner.len
            )));
        }
        add(self.inner.ptr, offset, "device address")
    }
}

impl Tracked for DeviceBuffer {
    fn uses(&self) -> &Uses {
        &self.inner.uses
    }
}

impl Device {
    fn allocator(&self) -> MutexGuard<'_, AllocatorState> {
        lock(&self.inner.allocator)
    }

    /// Allocates `len` bytes of device memory.
    pub fn allocate(&self, len: usize) -> Result<DeviceBuffer> {
        let class = size_class(len)?;
        let mut state = self.allocator();
        let ptr = state.allocate(class)?;
        state.stats.active_bytes = add(state.stats.active_bytes, class, "active bytes")?;
        drop(state);
        Ok(DeviceBuffer {
            inner: Arc::new(BufferInner {
                device: self.clone(),
                ptr,
                len,
                class,
                uses: Uses::default(),
            }),
        })
    }

    /// Allocates room for `count` elements of `T`.
    pub fn allocate_elements<T: Pod>(&self, count: usize) -> Result<DeviceBuffer> {
        self.allocate(mul(count, std::mem::size_of::<T>(), "buffer bytes")?)
    }

    /// Current allocator accounting.
    pub fn memory_stats(&self) -> MemoryStats {
        self.allocator().stats
    }

    /// Moves completed retiring allocations into the cache without blocking
    /// and returns how many were retired.
    pub fn poll_retired(&self) -> Result<usize> {
        self.allocator().poll()
    }

    /// Frees every cached allocation and returns the bytes released.
    pub fn trim_cache(&self) -> Result<usize> {
        let mut state = self.allocator();
        state.poll()?;
        state.trim()
    }

    /// Limits the bytes kept in the cache. Allocations released beyond the
    /// limit are freed instead of cached. `None` removes the limit.
    pub fn set_cache_limit(&self, limit: Option<usize>) -> Result<()> {
        let mut state = self.allocator();
        state.cache_limit = limit;
        if limit.is_some_and(|limit| state.stats.cached_bytes > limit) {
            state.trim()?;
        }
        Ok(())
    }
}

/// Page-locked host memory from `hipHostMalloc`, the source or destination
/// of asynchronous host transfers.
///
/// Host access waits for every recorded transfer that uses the buffer, so
/// reads never observe an in-flight copy and writes never race one. Dropping
/// the buffer also waits for those transfers before freeing it.
///
/// `PinnedBuffer` is `Send` and `Sync`: it owns its memory like a `Vec<u8>`
/// and hands out host references only through `&self`/`&mut self`.
pub struct PinnedBuffer {
    device: Device,
    ptr: usize,
    len: usize,
    uses: Uses,
}

/// The number of `T` in `len` bytes at `address`, or an error when `T` is
/// zero-sized, `address` is not aligned for `T` or `len` is not a multiple
/// of its size.
fn element_count<T: Pod>(address: usize, len: usize) -> Result<usize> {
    let size = std::mem::size_of::<T>();
    if size == 0 {
        return Err(Error::InvalidArgument(
            "pinned buffers have no view of zero-sized elements".into(),
        ));
    }
    if !address.is_multiple_of(std::mem::align_of::<T>()) {
        return Err(Error::InvalidArgument(format!(
            "pinned buffer at {address:#x} is not aligned to the {}-byte alignment of the element",
            std::mem::align_of::<T>()
        )));
    }
    if !len.is_multiple_of(size) {
        return Err(Error::InvalidArgument(
            "pinned buffer length is not a multiple of the element size".into(),
        ));
    }
    Ok(len / size)
}

impl PinnedBuffer {
    /// Allocates `len` zero-initialized bytes of pinned memory, accessible
    /// from `device`.
    pub fn new(device: &Device, len: usize) -> Result<Self> {
        let hip = device.activate()?;
        let mut ptr = std::ptr::null_mut();
        // SAFETY: valid out-pointer and flags.
        hip_check(
            unsafe { hip.hipHostMalloc(&mut ptr, len.max(1), sys::hipHostMallocDefault) },
            "hipHostMalloc",
        )?;
        // SAFETY: `ptr` points to at least `len.max(1)` writable bytes.
        unsafe { std::ptr::write_bytes(ptr.cast::<u8>(), 0, len.max(1)) };
        Ok(Self {
            device: device.clone(),
            ptr: ptr as usize,
            len,
            uses: Uses::default(),
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The contents, after waiting for every recorded transfer.
    pub fn as_slice(&self) -> Result<&[u8]> {
        self.uses.wait()?;
        // SAFETY: the allocation holds `len` initialized bytes and no device
        // work writes it any more.
        Ok(unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) })
    }

    /// The contents for writing, after waiting for every recorded transfer.
    pub fn as_mut_slice(&mut self) -> Result<&mut [u8]> {
        self.uses.wait()?;
        // SAFETY: as above, and `&mut self` excludes other host references.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.len) })
    }

    /// The contents as elements of `T`. `T` must not be zero-sized, the
    /// buffer must be aligned for it and `len` must be a multiple of its
    /// size.
    pub fn as_elements<T: Pod>(&self) -> Result<&[T]> {
        let bytes = self.as_slice()?;
        let count = element_count::<T>(bytes.as_ptr() as usize, bytes.len())?;
        // SAFETY: `element_count` checked that the bytes are aligned for `T`
        // and hold `count` whole elements, and `T: Pod` accepts every bit
        // pattern.
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), count) })
    }

    /// Mutable element view, see [`Self::as_elements`].
    pub fn as_elements_mut<T: Pod>(&mut self) -> Result<&mut [T]> {
        let bytes = self.as_mut_slice()?;
        let count = element_count::<T>(bytes.as_ptr() as usize, bytes.len())?;
        // SAFETY: as in `as_elements`.
        Ok(unsafe { std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast(), count) })
    }

    fn range(&self, offset: usize, bytes: usize) -> Result<usize> {
        let end = add(offset, bytes, "pinned range")?;
        if end > self.len {
            return Err(Error::InvalidArgument(format!(
                "range {offset}..{end} exceeds pinned buffer of {} bytes",
                self.len
            )));
        }
        add(self.ptr, offset, "host address")
    }
}

impl Tracked for PinnedBuffer {
    fn uses(&self) -> &Uses {
        &self.uses
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        let _ = self.uses.wait();
        if let Ok(hip) = self.device.activate() {
            // SAFETY: `ptr` came from `hipHostMalloc` and no work uses it.
            unsafe {
                hip.hipHostFree(self.ptr as *mut _);
            }
        }
    }
}

impl Stream {
    /// Records one event after the work just submitted and stores it as the
    /// last use of every resource on this stream.
    ///
    /// If the event cannot be recorded, the stream is synchronized instead so
    /// that the resources can be released safely.
    pub(crate) fn mark_used(&self, resources: &[&dyn Tracked]) -> Result<Arc<Event>> {
        match self.record() {
            Ok(event) => {
                for resource in resources {
                    resource.uses().record(self.id(), &event);
                }
                Ok(event)
            }
            Err(error) => {
                let _ = self.synchronize();
                Err(error)
            }
        }
    }

    fn check_device(&self, buffer: &DeviceBuffer) -> Result<()> {
        self.device().same_as(buffer.device())
    }

    fn memcpy(&self, dst: usize, src: usize, bytes: usize, kind: sys::hipMemcpyKind) -> Result<()> {
        let hip = self.device().activate()?;
        // SAFETY: callers checked both ranges against live allocations, which
        // are kept alive by the use recorded right after submission.
        hip_check(
            unsafe { hip.hipMemcpyAsync(dst as *mut _, src as *const _, bytes, kind, self.raw()) },
            "hipMemcpyAsync",
        )
    }

    /// Copies `bytes` from pinned host memory into a device buffer.
    pub fn copy_host_to_device(
        &self,
        src: &PinnedBuffer,
        src_offset: usize,
        dst: &DeviceBuffer,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<Arc<Event>> {
        self.check_device(dst)?;
        let s = src.range(src_offset, bytes)?;
        let d = dst.range(dst_offset, bytes)?;
        self.memcpy(d, s, bytes, sys::hipMemcpyHostToDevice)?;
        self.mark_used(&[src, dst])
    }

    /// Copies `bytes` from a device buffer into pinned host memory.
    pub fn copy_device_to_host(
        &self,
        src: &DeviceBuffer,
        src_offset: usize,
        dst: &PinnedBuffer,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<Arc<Event>> {
        self.check_device(src)?;
        let s = src.range(src_offset, bytes)?;
        let d = dst.range(dst_offset, bytes)?;
        self.memcpy(d, s, bytes, sys::hipMemcpyDeviceToHost)?;
        self.mark_used(&[src, dst])
    }

    /// Copies `bytes` between two buffers of this stream's device.
    pub fn copy_device_to_device(
        &self,
        src: &DeviceBuffer,
        src_offset: usize,
        dst: &DeviceBuffer,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<Arc<Event>> {
        self.check_device(src)?;
        self.check_device(dst)?;
        let s = src.range(src_offset, bytes)?;
        let d = dst.range(dst_offset, bytes)?;
        self.memcpy(d, s, bytes, sys::hipMemcpyDeviceToDevice)?;
        self.mark_used(&[src, dst])
    }

    /// Sets `bytes` bytes of `dst` to `value`.
    pub fn memset(
        &self,
        dst: &DeviceBuffer,
        offset: usize,
        bytes: usize,
        value: u8,
    ) -> Result<Arc<Event>> {
        self.check_device(dst)?;
        let d = dst.range(offset, bytes)?;
        let hip = self.device().activate()?;
        // SAFETY: the range was checked and the buffer is kept alive by the
        // recorded use.
        hip_check(
            unsafe { hip.hipMemsetD8Async(d as sys::hipDeviceptr_t, value, bytes, self.raw()) },
            "hipMemsetD8Async",
        )?;
        self.mark_used(&[dst])
    }

    /// Copies `values` into `dst` from pageable memory and waits for the copy,
    /// so `values` need not outlive the call.
    pub fn upload<T: Pod>(&self, values: &[T], dst: &DeviceBuffer) -> Result<()> {
        self.check_device(dst)?;
        let bytes = as_bytes(values);
        let d = dst.range(0, bytes.len())?;
        self.memcpy(
            d,
            bytes.as_ptr() as usize,
            bytes.len(),
            sys::hipMemcpyHostToDevice,
        )?;
        let event = self.mark_used(&[dst])?;
        event.synchronize().inspect_err(|_| {
            let _ = self.synchronize();
        })
    }

    /// Copies the start of `src` into `values` and waits for the copy.
    pub fn download<T: Pod>(&self, src: &DeviceBuffer, values: &mut [T]) -> Result<()> {
        self.check_device(src)?;
        let bytes = as_bytes_mut(values);
        let s = src.range(0, bytes.len())?;
        self.memcpy(
            bytes.as_mut_ptr() as usize,
            s,
            bytes.len(),
            sys::hipMemcpyDeviceToHost,
        )?;
        let event = self.mark_used(&[src])?;
        event.synchronize().inspect_err(|_| {
            let _ = self.synchronize();
        })
    }
}
