//! ROCm placement and the native execution context.

use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex, MutexGuard,
};

use oi_kit_inference_core::{
    AutomaticPlanningError, BackendFailure, BackendFailureKind, DevicePlan, SubmissionLease,
};
use oi_kit_inference_nn::Error;
use saferocm::array::IndexStatus;

use crate::error::{classify, failure, runtime_failure};
use crate::validation::Validation;

/// An exact ROCm device selection (`rocm` backend, device `gpu:N`) that can
/// be compared without opening the device.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct RocmPlacement {
    ordinal: usize,
}

impl RocmPlacement {
    /// Validates the canonical device identity. Only the `gpu` family exists;
    /// whether the ordinal names a present device is checked when a context
    /// is opened.
    pub fn from_plan(plan: &DevicePlan) -> Result<Self, AutomaticPlanningError> {
        let (family, index) = oi_kit_inference_core::automatic::parse_indexed_device(plan, "rocm")?;
        match family {
            "gpu" if i32::try_from(index).is_ok() => Ok(Self { ordinal: index }),
            _ => Err(AutomaticPlanningError::Unsupported {
                reason: format!("ROCm does not support the placement {family}:{index}; use gpu:N"),
            }),
        }
    }

    /// The placement of device `ordinal`.
    pub const fn gpu(ordinal: usize) -> Self {
        Self { ordinal }
    }

    /// The native device ordinal.
    pub const fn ordinal(self) -> usize {
        self.ordinal
    }

    /// The shared native device of this placement, after checking that the
    /// ROCm runtime loads and the ordinal names a present device. Opens no
    /// stream.
    pub(crate) fn native_device(
        self,
        operation: &'static str,
    ) -> Result<saferocm::Device, BackendFailure> {
        self.check_present(operation)?;
        saferocm::Device::new(self.ordinal).map_err(|error| runtime_failure(error, operation))
    }

    /// Checks that the ROCm runtime loads and the ordinal names a present
    /// device, without opening it.
    pub(crate) fn check_present(self, operation: &'static str) -> Result<(), BackendFailure> {
        let count = saferocm::device_count().map_err(|error| runtime_failure(error, operation))?;
        if self.ordinal >= count {
            let present = match count {
                0 => "no ROCm device is present".to_owned(),
                1 => "the only ROCm device is gpu:0".to_owned(),
                count => format!("ROCm devices are gpu:0 to gpu:{}", count - 1),
            };
            return Err(BackendFailure::new(
                BackendFailureKind::Unsupported,
                std::io::Error::other(format!(
                    "ROCm device gpu:{} is not present; {present}",
                    self.ordinal
                )),
            )
            .with_operation(operation)
            .with_model_state_preserved(true));
        }
        Ok(())
    }

    /// The canonical device identity for this placement.
    pub fn device_plan(self) -> DevicePlan {
        DevicePlan::new("rocm", format!("gpu:{}", self.ordinal))
            .expect("a ROCm placement has a canonical identity")
    }
}

/// Summation order of a context's F16 and BF16 projections (see the
/// crate README's reproducibility section).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RocmSummationOrder {
    /// The host-reproducible matrix-vector order on every device.
    #[default]
    MatrixVector,
    /// The device's matrix instruction order where `saferocm` lists one
    /// for its processor ([`saferocm::Device::matrix_order`]), whose bits
    /// are fixed per processor; the matrix-vector order on every other
    /// device.
    MatrixInstruction,
}

/// One execution timeline on a ROCm device: the device, a stream every
/// operation of this context enqueues on, the GEMM engine and the index
/// status word that indexed operations report invalid indices to (see
/// [`crate::RocmValidationScope`] for who reports them).
///
/// Clones share the timeline. Operations return as soon as their work is
/// enqueued; only host reads and completions wait.
///
/// A failure that may have left the stream in an unknown state fences the
/// context. Fencing is checked at the observation points (host reads,
/// submissions, forks and ordering); tensor operations enqueued on a fenced
/// context fail at the stream or are never observed successfully.
#[derive(Clone)]
pub struct RocmContext {
    inner: Arc<ContextInner>,
}

struct ContextInner {
    placement: RocmPlacement,
    device: saferocm::Device,
    stream: saferocm::Stream,
    gemm: saferocm::Gemm,
    summation_order: RocmSummationOrder,
    projection_gemm: saferocm::Gemm,
    validation: Mutex<Validation>,
    fenced: AtomicBool,
    /// Device tables shared by this timeline's operators, by key.
    tables: Mutex<HashMap<TableKey, saferocm::Array>>,
    promotions: AtomicU64,
    promoted_largest: AtomicU64,
    packed_decodes: AtomicU64,
    packed_decoded_largest: AtomicU64,
    prefix_copies: AtomicU64,
    prefix_copied_bytes: AtomicU64,
    /// Submission leases of this context's sessions, each released once its
    /// completion is releasable (see [`RocmContext::retain_lease`]).
    leases: Mutex<Vec<(saferocm::Completion, SubmissionLease)>>,
    greedy: Mutex<crate::sampling::GreedyPrefetch>,
}

impl Drop for ContextInner {
    /// A model's last context handle goes after its residency owner and its
    /// units, so the leases its units retired are released here, with the
    /// model, rather than at a later reclamation.
    fn drop(&mut self) {
        crate::residency::reclaim_leases();
    }
}

/// Whole packed GGUF parameters decoded to dense F32 on demand.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PackedDecodes {
    /// Decodes so far.
    pub count: u64,
    /// Values of the largest decode so far.
    pub largest_elements: u64,
}

/// Visible key/value cache prefixes copied into fresh capacity because an
/// append could not write in place.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CachePrefixCopies {
    /// Copies so far.
    pub count: u64,
    /// Bytes copied so far.
    pub bytes: u64,
}

/// Identity of a cached device table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TableKey {
    /// One F32 zero, broadcast into parameter placeholders.
    Zero,
    /// `base^(-2 i / dims)` for `i < dims / 2`, as F32.
    RotaryFrequencies { base_bits: u32, dims: usize },
}

/// Floating operands of products and elementwise operations that were cast
/// to a wider dtype because the other operand was wider.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OperandPromotions {
    /// Operands cast so far.
    pub count: u64,
    /// Elements of the largest operand cast so far.
    pub largest_elements: u64,
}

impl std::fmt::Debug for RocmContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RocmContext")
            .field("placement", &self.inner.placement)
            .field("stream", &self.inner.stream)
            .field("fenced", &self.fenced())
            .finish()
    }
}

impl RocmContext {
    /// Opens a new execution timeline on the requested device. Missing ROCm
    /// libraries or devices are reported as `Unsupported`.
    pub fn open(plan: &DevicePlan) -> Result<Self, BackendFailure> {
        let placement = RocmPlacement::from_plan(plan)
            .map_err(|source| BackendFailure::new(BackendFailureKind::InvalidInput, source))?;
        Self::open_placement(placement)
    }

    /// [`Self::open`] for an already validated placement.
    pub fn open_placement(placement: RocmPlacement) -> Result<Self, BackendFailure> {
        Self::open_placement_ordered(placement, RocmSummationOrder::default())
    }

    /// [`Self::open_placement`] with F16 and BF16 projections in `order`.
    pub(crate) fn open_placement_ordered(
        placement: RocmPlacement,
        order: RocmSummationOrder,
    ) -> Result<Self, BackendFailure> {
        let operation = "open ROCm device";
        let device = placement.native_device(operation)?;
        Self::on_device(placement, device, order)
    }

    fn on_device(
        placement: RocmPlacement,
        device: saferocm::Device,
        summation_order: RocmSummationOrder,
    ) -> Result<Self, BackendFailure> {
        let operation = "open ROCm execution stream";
        let stream = saferocm::Stream::new(&device).map_err(|error| failure(error, operation))?;
        let status = IndexStatus::new(&stream).map_err(|error| failure(error, operation))?;
        let gemm = saferocm::Gemm::new(&device);
        let row_policy = match summation_order {
            RocmSummationOrder::MatrixInstruction => saferocm::GemmPolicy::row_invariant(&device),
            RocmSummationOrder::MatrixVector => saferocm::GemmPolicy::MatrixVectorOrder,
        };
        let projection_gemm = saferocm::Gemm::new(&device).with_policy(row_policy);
        Ok(Self {
            inner: Arc::new(ContextInner {
                placement,
                device,
                stream,
                gemm,
                summation_order,
                projection_gemm,
                validation: Mutex::new(Validation::new(status)),
                fenced: AtomicBool::new(false),
                tables: Mutex::new(HashMap::new()),
                promotions: AtomicU64::new(0),
                promoted_largest: AtomicU64::new(0),
                packed_decodes: AtomicU64::new(0),
                packed_decoded_largest: AtomicU64::new(0),
                prefix_copies: AtomicU64::new(0),
                prefix_copied_bytes: AtomicU64::new(0),
                leases: Mutex::new(Vec::new()),
                greedy: Mutex::default(),
            }),
        })
    }

    /// New timelines on the same device whose first work runs after
    /// everything enqueued on this one so far. The device does the
    /// ordering; nothing waits on the host.
    pub fn fork(&self, count: usize) -> Result<Vec<Self>, BackendFailure> {
        self.check_healthy()?;
        let tail = self.inner.stream.completion();
        (0..count)
            .map(|_| {
                let fork = Self::on_device(
                    self.inner.placement,
                    self.inner.device.clone(),
                    self.inner.summation_order,
                )?;
                fork.inner
                    .stream
                    .wait(&tail)
                    .map_err(|error| fork.failure(error, "order forked ROCm stream"))?;
                Ok(fork)
            })
            .collect()
    }

    /// Keeps `lease` unresolved until `completion` is releasable; a failed
    /// completion keeps it for the life of the context.
    ///
    /// The lease is released by [`Self::release_leases`] on the thread that
    /// next refreshes the session, not by device-wide polls of other
    /// threads: a release taken over by another thread would resolve the
    /// lease only after that thread dropped it, so the session could find
    /// itself busy after its completion was observed.
    pub(crate) fn retain_lease(&self, completion: &saferocm::Completion, lease: SubmissionLease) {
        if completion.resources_releasable() {
            return;
        }
        lock(&self.inner.leases).push((completion.clone(), lease));
    }

    /// Resolves the retained leases whose completion is releasable. Never
    /// waits.
    pub(crate) fn release_leases(&self) {
        let released: Vec<_> = {
            let mut leases = lock(&self.inner.leases);
            if leases.is_empty() {
                return;
            }
            let (released, pending) = std::mem::take(&mut *leases)
                .into_iter()
                .partition(|(completion, _)| completion.resources_releasable());
            *leases = pending;
            released
        };
        drop(released);
    }

    /// The realised placement.
    pub fn placement(&self) -> RocmPlacement {
        self.inner.placement
    }

    /// The native device; every context of one ordinal shares its allocator,
    /// kernel caches and GEMM plans.
    pub fn device(&self) -> &saferocm::Device {
        &self.inner.device
    }

    /// The stream this context enqueues on.
    pub fn stream(&self) -> &saferocm::Stream {
        &self.inner.stream
    }

    pub(crate) fn gemm(&self) -> &saferocm::Gemm {
        &self.inner.gemm
    }

    /// The order requested for this context's F16 and BF16 projections;
    /// [`Self::matrix_order`] tells which one runs.
    pub fn summation_order(&self) -> RocmSummationOrder {
        self.inner.summation_order
    }

    /// The matrix instruction order this context's F16 and BF16 projections
    /// run in: the device's under [`RocmSummationOrder::MatrixInstruction`]
    /// where it has one, `None` where they run in the matrix-vector order.
    pub fn matrix_order(&self) -> Option<saferocm::MatrixOrder> {
        match self.inner.projection_gemm.policy() {
            saferocm::GemmPolicy::MatrixInstructionOrder => self.inner.device.matrix_order(),
            _ => None,
        }
    }

    /// The GEMM of affine projections of `dtype`: for F16 and BF16 every
    /// row in the matrix-vector kernel's order or, under
    /// [`RocmSummationOrder::MatrixInstruction`], in the order of
    /// [`saferocm::GemmPolicy::row_invariant`], so a projected row has the
    /// bits of the same row projected alone (as in a one-token step)
    /// however many rows share the call; the default policy otherwise.
    pub(crate) fn projection_gemm(&self, dtype: saferocm::DType) -> &saferocm::Gemm {
        match dtype {
            saferocm::DType::F16 | saferocm::DType::BF16 => &self.inner.projection_gemm,
            _ => &self.inner.gemm,
        }
    }

    pub(crate) fn greedy_prefetch(&self) -> MutexGuard<'_, crate::sampling::GreedyPrefetch> {
        lock(&self.inner.greedy)
    }

    pub(crate) fn validation(&self) -> MutexGuard<'_, Validation> {
        lock(&self.inner.validation)
    }

    /// The device table for `key`, built by `build` on first use. Tables
    /// are immutable once built.
    pub(crate) fn table(
        &self,
        key: TableKey,
        build: impl FnOnce() -> Result<saferocm::Array, Error>,
    ) -> Result<saferocm::Array, Error> {
        let mut tables = lock(&self.inner.tables);
        if let Some(table) = tables.get(&key) {
            return Ok(table.clone());
        }
        let table = build()?;
        tables.insert(key, table.clone());
        Ok(table)
    }

    /// Operand promotions of this timeline so far. Parameters of the
    /// backend's operators are promoted only under explicit F32 projection
    /// policies with narrower stored weights.
    pub fn operand_promotions(&self) -> OperandPromotions {
        OperandPromotions {
            count: self.inner.promotions.load(Ordering::Relaxed),
            largest_elements: self.inner.promoted_largest.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn record_promotion(&self, elements: usize) {
        self.inner.promotions.fetch_add(1, Ordering::Relaxed);
        self.inner
            .promoted_largest
            .fetch_max(elements as u64, Ordering::Relaxed);
    }

    /// Whole packed GGUF parameters of this timeline decoded to dense F32
    /// so far, for operations without a packed kernel (generic tensor
    /// operations, reads and captures of a packed weight, the weighted
    /// vocabulary sum). `count` counts decodes, `largest_elements` the
    /// values of the largest one.
    pub fn packed_decodes(&self) -> PackedDecodes {
        PackedDecodes {
            count: self.inner.packed_decodes.load(Ordering::Relaxed),
            largest_elements: self.inner.packed_decoded_largest.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn record_packed_decode(&self, elements: usize) {
        self.inner.packed_decodes.fetch_add(1, Ordering::Relaxed);
        self.inner
            .packed_decoded_largest
            .fetch_max(elements as u64, Ordering::Relaxed);
    }

    /// Visible key/value cache prefixes this timeline copied into fresh
    /// capacity so far, because an append found its backing shared or full.
    /// Appends that write in place copy nothing.
    pub fn cache_prefix_copies(&self) -> CachePrefixCopies {
        CachePrefixCopies {
            count: self.inner.prefix_copies.load(Ordering::Relaxed),
            bytes: self.inner.prefix_copied_bytes.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn record_prefix_copy(&self, bytes: usize) {
        self.inner.prefix_copies.fetch_add(1, Ordering::Relaxed);
        self.inner
            .prefix_copied_bytes
            .fetch_add(bytes as u64, Ordering::Relaxed);
    }

    /// Whether `other` shares this context's timeline.
    pub fn same_context(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Whether a failure left this context unusable for further submissions.
    pub fn fenced(&self) -> bool {
        self.inner.fenced.load(Ordering::Acquire)
    }

    pub(crate) fn fence(&self) {
        self.inner.fenced.store(true, Ordering::Release);
    }

    pub(crate) fn check_healthy(&self) -> Result<(), BackendFailure> {
        if self.fenced() {
            return Err(BackendFailure::new(
                BackendFailureKind::InvalidSession,
                std::io::Error::other("ROCm context is fenced after an execution failure"),
            )
            .with_operation("use ROCm context"));
        }
        Ok(())
    }

    /// The neutral failure for `error`, fencing this context when the
    /// failure may have left its stream in an unknown state.
    pub(crate) fn failure(
        &self,
        error: saferocm::Error,
        operation: &'static str,
    ) -> BackendFailure {
        if classify(&error).fences {
            self.fence();
        }
        failure(error, operation)
    }

    /// [`Self::failure`] as a tensor operation error.
    pub(crate) fn error(&self, error: saferocm::Error, operation: &'static str) -> Error {
        Error::from(self.failure(error, operation))
    }

    /// Fails unless `array` lives on this context's device.
    pub(crate) fn check_device(&self, array: &saferocm::Array) -> Result<(), Error> {
        if array.device().ordinal() != self.inner.device.ordinal() {
            return Err(crate::error::invalid(format!(
                "tensor on ROCm device gpu:{} used with a context on gpu:{}",
                array.device().ordinal(),
                self.inner.device.ordinal()
            )));
        }
        Ok(())
    }
}

impl oi_kit_inference_core::BackendProvider for RocmContext {
    type Error = BackendFailure;

    fn descriptor(&self) -> oi_kit_inference_core::BackendDescriptor {
        oi_kit_inference_core::BackendDescriptor::new("rocm", env!("CARGO_PKG_VERSION"))
    }

    /// This context's device, with its architecture as the family and its
    /// total memory.
    fn devices(
        &self,
    ) -> Result<
        Vec<(
            oi_kit_inference_core::DeviceDescriptor,
            oi_kit_inference_core::DeviceCapabilities,
        )>,
        BackendFailure,
    > {
        let info = self.device().info();
        Ok(vec![(
            oi_kit_inference_core::DeviceDescriptor::new(
                self.placement().device_plan().device(),
                info.name.clone(),
                info.gcn_arch_name.clone(),
                u64::try_from(info.total_memory).ok(),
            ),
            oi_kit_inference_core::DeviceCapabilities::new(true, false, false),
        )])
    }

    fn session_capability_mismatch(
        &self,
        admitted: oi_kit_inference_core::SessionCapabilities,
        realized: oi_kit_inference_core::SessionCapabilities,
    ) -> BackendFailure {
        let mismatch = oi_kit_inference_core::SessionAdmission::new(admitted)
            .validate(realized)
            .expect_err("mismatch requires different session reports");
        BackendFailure::new(BackendFailureKind::InvalidSession, mismatch)
    }
}

/// Locks `mutex`, also when another thread panicked while holding it: the
/// state behind the crate's locks stays consistent between statements, so a
/// poisoned lock is used as it is.
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poison| poison.into_inner())
}
