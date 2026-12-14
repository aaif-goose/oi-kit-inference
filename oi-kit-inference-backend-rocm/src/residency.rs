//! Weight residency storage on a ROCm device and in page-locked host memory.
//!
//! The neutral residency ledger decides which copies exist; this module
//! creates and releases them. A device copy is a set of device arrays; a
//! host copy is a set of page-locked buffers, so copying it to the device is
//! one asynchronous DMA per binding without staging or waiting. Copies are
//! written on the execution stream of the context the storage was opened
//! with, so its consumers on that stream are ordered after them without
//! further work; consumers on another stream wait on the device.
//!
//! Physical sizes: a device copy holds one allocation per binding, of the
//! allocator's size class of its payload; a host copy holds its payload
//! exactly. GGUF block weights are kept packed, so every payload is the
//! encoded bytes that loading plans and the capacity bound counts; block
//! formats without device kernels are refused while loading (see
//! `quantized`).
//!
//! Host waits: a device copy acquired without a returned transfer
//! (`finish_device(submit = false)`) waits for its upload, and a host copy
//! of a checkpoint recipe waits for the recipe's device evaluation to be
//! read back, because both contracts return completed storage. Nothing else
//! here waits.

use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, BTreeSet},
    num::NonZeroUsize,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Condvar, Mutex,
    },
};

use oi_kit_inference_checkpoint::{recipe::EncodedRecipeRead, store::CheckpointSource};
use oi_kit_inference_core::{
    checkpoint_mechanisms::{ParameterReadInput, ParameterReadScope},
    residency::{
        conversion_claim::{ConversionRetentionBudget, ConversionRetentionError},
        observations::{DenseResidencyMechanisms, NativeResidencyObservations},
        parameter_binding::{physical_binding_bytes, WeightBinding},
        MemoryTier, OffloadUnitId, ParameterConversionRetentionTrimReport, RealizedResidencyCopy,
        ResidencyCopyRequest, ResidencyCopyScope, ResidencyLease, ResidencyLeaseStorage,
        ResidencyObservationBindings, ResidencyStorage, ResidencyStorageMechanisms,
        ResidencyTransferTicket, ResidentBindingAlias, TransferDirection,
    },
    resources::{
        detached::{DetachedResourceLimits, DetachedResourceObservation, DetachedResourceScan},
        ResourceCoverage, ResourceDescription, ResourceIdentity,
        RESOURCE_DESCRIPTION_SCHEMA_VERSION,
    },
    BackendFailure, Completion,
};
use oi_kit_inference_nn::{ParameterStorageLayout, Tensor};
use saferocm::{Array, DType, PinnedBuffer};

use crate::{
    checkpoint::host_import, device::lock, retirement, tensor::Encoding, RocmCompletion,
    RocmContext, RocmNeuralBackend, RocmParameterReadError, RocmTensor,
};

mod binding;
mod units;

pub use binding::RocmParameterLoan;
pub use units::{RocmResidentParameters, RocmUnitLease, RocmUnitOperations, RocmUnitScope};

type Error = RocmParameterReadError;

fn extent(id: &OffloadUnitId, detail: impl Into<String>) -> Error {
    Error::ResidencyExtent {
        id: id.clone(),
        detail: detail.into(),
    }
}

/// One parameter of a host copy: page-locked bytes laid out as the device
/// array they are copied into.
#[derive(Clone)]
pub struct RocmHostTensor {
    bytes: Arc<PinnedBuffer>,
    dtype: DType,
    shape: Arc<[i32]>,
    encoding: Option<Encoding>,
}

impl std::fmt::Debug for RocmHostTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RocmHostTensor")
            .field("dtype", &self.dtype)
            .field("shape", &self.shape)
            .field("bytes", &self.bytes.len())
            .field("encoding", &self.encoding)
            .finish()
    }
}

impl RocmHostTensor {
    /// The shape of the device array these bytes are copied into: the
    /// logical shape, except for packed GGUF blocks (`[rows, row bytes]`).
    pub fn shape(&self) -> &[i32] {
        &self.shape
    }

    /// Bytes of page-locked memory held.
    pub fn bytes(&self) -> u64 {
        self.bytes.len() as u64
    }

    /// The bytes, after any pending device write into them completed.
    pub fn contents(&self) -> Result<&[u8], BackendFailure> {
        self.bytes
            .as_slice()
            .map_err(|error| crate::error::failure(error, "read host parameter"))
    }

    /// A new device tensor holding these values, copied asynchronously on
    /// `context`'s stream.
    fn upload(&self, context: &RocmContext) -> Result<RocmTensor, Error> {
        let fail = |error| Error::Binding(context.failure(error, "copy host parameter"));
        let dims = crate::tensor::dims(&self.shape)?;
        let array = Array::empty_on(context.stream(), self.dtype, &dims).map_err(fail)?;
        context
            .stream()
            .copy_host_to_device(&self.bytes, 0, array.buffer(), 0, self.bytes.len())
            .map_err(fail)?;
        let tensor = RocmTensor::from_array(array)?;
        Ok(match self.encoding {
            Some(encoding) => tensor.with_encoding(encoding),
            None => tensor,
        })
    }
}

/// The storage of one resident copy: device tensors or host buffers by
/// binding name. Clones share the storage.
#[derive(Clone)]
pub enum RocmWeightCopy {
    /// Device arrays.
    Device(Arc<BTreeMap<String, RocmTensor>>),
    /// Page-locked host buffers.
    Host(Arc<BTreeMap<String, RocmHostTensor>>),
}

impl RocmWeightCopy {
    fn tier(&self) -> MemoryTier {
        match self {
            Self::Device(_) => MemoryTier::Device,
            Self::Host(_) => MemoryTier::Host,
        }
    }

    /// Payload bytes of the distinct device allocations or page-locked
    /// host buffers this copy holds: the bytes loading planned and the
    /// residency ledger counts. The device allocator rounds each
    /// allocation up to its size class; [`device_bytes`] counts that.
    pub fn physical_bytes(&self) -> u64 {
        match self {
            Self::Device(values) => payload_bytes(values.values()),
            Self::Host(values) => values.values().map(RocmHostTensor::bytes).sum(),
        }
    }
}

/// Distinct allocations behind `values`.
fn distinct_buffers<'a>(
    values: impl IntoIterator<Item = &'a RocmTensor>,
) -> Vec<&'a saferocm::DeviceBuffer> {
    let mut seen: Vec<&saferocm::DeviceBuffer> = Vec::new();
    for value in values {
        let buffer = value.array().buffer();
        if !seen.iter().any(|other| other.same_allocation(buffer)) {
            seen.push(buffer);
        }
    }
    seen
}

/// Requested bytes of the distinct allocations behind `values`.
fn payload_bytes<'a>(values: impl IntoIterator<Item = &'a RocmTensor>) -> u64 {
    distinct_buffers(values)
        .into_iter()
        .map(|buffer| buffer.len() as u64)
        .sum()
}

/// Size classes of the distinct allocations behind `values`: the device
/// memory they take from the allocator.
pub(crate) fn device_bytes<'a>(values: impl IntoIterator<Item = &'a RocmTensor>) -> u64 {
    distinct_buffers(values)
        .into_iter()
        .map(|buffer| saferocm::size_class(buffer.len()).unwrap_or(buffer.len()) as u64)
        .sum()
}

/// Binding names of a copy in stable order, without allocating.
pub enum RocmBindingNames<'a> {
    /// Names of a device copy.
    Device(std::collections::btree_map::Keys<'a, String, RocmTensor>),
    /// Names of a host copy.
    Host(std::collections::btree_map::Keys<'a, String, RocmHostTensor>),
}

impl<'a> Iterator for RocmBindingNames<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
        match self {
            Self::Device(names) => names.next().map(String::as_str),
            Self::Host(names) => names.next().map(String::as_str),
        }
    }
}

impl ResidencyLeaseStorage for RocmWeightCopy {
    type DeviceValue = RocmTensor;
    type HostValue = RocmHostTensor;
    type Error = Error;
    type BindingNames<'a> = RocmBindingNames<'a>;

    fn device_value<'a>(&'a self, id: &OffloadUnitId, name: &str) -> Result<&'a RocmTensor, Error> {
        match self {
            Self::Device(values) => values.get(name),
            Self::Host(_) => None,
        }
        .ok_or_else(|| Error::ResidencyBinding {
            id: id.clone(),
            tier: MemoryTier::Device,
            name: name.into(),
        })
    }

    fn host_value<'a>(
        &'a self,
        id: &OffloadUnitId,
        name: &str,
    ) -> Result<&'a RocmHostTensor, Error> {
        match self {
            Self::Host(values) => values.get(name),
            Self::Device(_) => None,
        }
        .ok_or_else(|| Error::ResidencyBinding {
            id: id.clone(),
            tier: MemoryTier::Host,
            name: name.into(),
        })
    }

    fn binding_names(&self) -> RocmBindingNames<'_> {
        match self {
            Self::Device(values) => RocmBindingNames::Device(values.keys()),
            Self::Host(values) => RocmBindingNames::Host(values.keys()),
        }
    }
}

/// Health of one residency installation: a failed transfer poisons it, as
/// its copies' contents are unknown.
#[derive(Debug, Default)]
struct Health(AtomicBool);

impl Health {
    fn fail(&self) {
        self.0.store(true, Ordering::Release);
    }

    fn check(&self) -> Result<(), Error> {
        if self.0.load(Ordering::Acquire) {
            return Err(Error::ResidencyPoisoned);
        }
        Ok(())
    }
}

/// Resident copies of one residency installation, by unit and tier.
pub struct RocmWeightStorage {
    copies: BTreeMap<OffloadUnitId, [Option<RocmWeightCopy>; 2]>,
    context: RocmContext,
    health: Arc<Health>,
}

impl std::fmt::Debug for RocmWeightStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RocmWeightStorage")
            .field("units", &self.copies.len())
            .field("context", &self.context)
            .finish()
    }
}

fn slot(tier: MemoryTier) -> Result<usize, Error> {
    match tier {
        MemoryTier::Device => Ok(0),
        MemoryTier::Host => Ok(1),
        MemoryTier::Disk => {
            Err(BackendFailure::invalid_input("the disk tier has no ROCm allocation").into())
        }
    }
}

impl RocmWeightStorage {
    /// The context copies are written on.
    pub fn context(&self) -> &RocmContext {
        &self.context
    }

    /// Bytes held by the installed copies of `tier`, as
    /// [`RocmWeightCopy::physical_bytes`] counts them.
    pub fn held_bytes(&self, tier: MemoryTier) -> u64 {
        let Ok(index) = slot(tier) else {
            return 0;
        };
        self.copies
            .values()
            .filter_map(|unit| unit[index].as_ref())
            .map(RocmWeightCopy::physical_bytes)
            .sum()
    }

    fn copy(&self, id: &OffloadUnitId, tier: MemoryTier) -> Option<&RocmWeightCopy> {
        self.copies.get(id)?[slot(tier).ok()?].as_ref()
    }

    /// The bytes of `bindings`' storage on `tier`: their encoded bytes, as
    /// loading plans them. Device allocations are rounded to size classes
    /// outside this count (see [`RocmWeightCopy::physical_bytes`]).
    fn sum_capacity(bindings: &[WeightBinding], tier: MemoryTier) -> Result<u64, Error> {
        slot(tier)?;
        physical_binding_bytes(bindings).map_err(|error| BackendFailure::from_error(error).into())
    }
}

impl ResidencyStorage for RocmWeightStorage {
    type Backend = RocmNeuralBackend;
    type Copy = RocmWeightCopy;
    type Transfer = RocmPendingTransfer;
    type Error = Error;

    fn prepare_storage(&mut self, id: &OffloadUnitId) {
        self.copies.entry(id.clone()).or_default();
    }

    fn retire_storage(&mut self, id: &OffloadUnitId) {
        self.copies.remove(id);
    }

    fn capacity(&self, bindings: &[WeightBinding], _: u64, tier: MemoryTier) -> Result<u64, Error> {
        Self::sum_capacity(bindings, tier)
    }

    fn resident_storage(
        &self,
        id: &OffloadUnitId,
        tier: MemoryTier,
    ) -> Result<RocmWeightCopy, Error> {
        self.copy(id, tier).cloned().ok_or_else(|| {
            BackendFailure::invalid_input(format!("no {tier:?} copy of residency unit {id}")).into()
        })
    }

    fn release_copy(&mut self, id: &OffloadUnitId, tier: MemoryTier) -> Result<(), Error> {
        let index = slot(tier)?;
        self.copies
            .get_mut(id)
            .and_then(|unit| unit[index].take())
            .map(drop)
            .ok_or_else(|| {
                BackendFailure::invalid_input(format!("no {tier:?} copy of residency unit {id}"))
                    .into()
            })
    }

    type Realization<'a> = RocmWeightRead<'a>;

    fn begin_realization(&self, tier: MemoryTier) -> Result<RocmWeightRead<'_>, Error> {
        slot(tier)?;
        self.health.check()?;
        self.context.check_healthy()?;
        Ok(RocmWeightRead {
            storage: self,
            context: self.context.clone(),
        })
    }

    fn retain_settlement(
        transfer: &RocmPendingTransfer,
        settlement: Box<dyn ResidencyTransferTicket<Error = Error>>,
    ) {
        let mut state = transfer.settlement.borrow_mut();
        assert!(
            state.ticket.is_none(),
            "one settlement per ROCm residency transfer"
        );
        state.ticket = Some(settlement);
    }

    fn install_copy(&mut self, id: OffloadUnitId, storage: RocmWeightCopy) {
        let index = slot(storage.tier()).expect("copies are created in memory");
        self.copies.entry(id).or_default()[index] = Some(storage);
    }
}

/// The settlement of one submitted batch: published once its upload
/// completed, by whichever comes first of an explicit settle and
/// [`retirement::reclaim`].
struct Settlement {
    completion: RocmCompletion,
    ticket: Option<Box<dyn ResidencyTransferTicket<Error = Error>>>,
    health: Arc<Health>,
    done: bool,
}

impl Settlement {
    /// Settles when the upload completed; `wait` waits for it first.
    fn advance(&mut self, wait: bool) -> Result<bool, Error> {
        if self.done {
            return Ok(true);
        }
        let outcome = if wait {
            self.completion.wait().map(|()| true)
        } else {
            self.completion.is_complete()
        };
        let succeeded = match outcome {
            Ok(false) => return Ok(false),
            Ok(true) => true,
            Err(_) => {
                self.health.fail();
                false
            }
        };
        let Some(mut ticket) = self.ticket.take() else {
            return Ok(false);
        };
        self.done = true;
        ticket.settle(succeeded)?;
        if succeeded {
            Ok(true)
        } else {
            Err(Error::ResidencyPoisoned)
        }
    }
}

struct Registered(Rc<RefCell<Settlement>>);

impl retirement::Pending for Registered {
    fn poll(&mut self) -> bool {
        let detached = Rc::strong_count(&self.0) == 1;
        let mut settlement = self.0.borrow_mut();
        match settlement.advance(false) {
            Ok(true) | Err(_) => true,
            // A transfer dropped before a ticket was attached was never
            // published, so there is nothing to settle.
            Ok(false) => {
                detached
                    && settlement.ticket.is_none()
                    && settlement.completion.resources_releasable()
            }
        }
    }

    /// Waits for the upload and settles the batch. A batch without a
    /// ticket is released once its upload completed without failure.
    fn settle(&mut self) -> bool {
        let mut settlement = self.0.borrow_mut();
        match settlement.advance(true) {
            Ok(true) | Err(_) => true,
            Ok(false) => {
                settlement.ticket.is_none() && settlement.completion.resources_releasable()
            }
        }
    }
}

/// A submitted residency batch: the completion of its uploads and the
/// settlement that publishes its copies. Not `Send`: the settlement ticket
/// is not, and it is settled on the thread that submitted it.
pub struct RocmPendingTransfer {
    settlement: Rc<RefCell<Settlement>>,
    native: saferocm::Completion,
    context: RocmContext,
}

impl RocmPendingTransfer {
    fn new(completion: RocmCompletion, health: Arc<Health>, context: &RocmContext) -> Self {
        let native = completion.native().clone();
        let settlement = Rc::new(RefCell::new(Settlement {
            completion,
            ticket: None,
            health,
            done: false,
        }));
        retirement::retire(Box::new(Registered(Rc::clone(&settlement))));
        Self {
            settlement,
            native,
            context: context.clone(),
        }
    }

    /// Whether the uploads completed, settling the batch when they did.
    pub fn is_complete(&self) -> Result<bool, Error> {
        self.settlement.borrow_mut().advance(false)
    }

    /// Waits for the uploads and settles the batch.
    pub fn wait(&self) -> Result<(), Error> {
        self.settlement.borrow_mut().advance(true).map(drop)
    }

    /// Makes later work on `queue` wait on the device for the uploads; work
    /// on the stream that wrote them is already ordered after them.
    fn order_after(&self, queue: &RocmContext) -> Result<(), Error> {
        queue.check_healthy()?;
        if self.context.same_context(queue) {
            return Ok(());
        }
        queue
            .stream()
            .wait(&self.native)
            .map_err(|error| Error::Binding(queue.failure(error, "order after residency upload")))
    }
}

/// A residency acquisition handed to its consumer: the pinned copies
/// (leases) and, when copies were uploaded, their pending transfer.
///
/// Dropping it never waits: the leases are released at the next
/// reclamation after the uploads completed, so a copy stays pinned while
/// its upload is in flight.
pub struct RocmWeightTransfer {
    leases: Vec<ResidencyLease<RocmWeightCopy>>,
    pending: Option<RocmPendingTransfer>,
}

impl RocmWeightTransfer {
    /// The acquired copies, in request order.
    pub fn leases(&self) -> &[ResidencyLease<RocmWeightCopy>] {
        &self.leases
    }

    /// Whether the acquisition uploaded copies.
    pub fn is_submitted(&self) -> bool {
        self.pending.is_some()
    }

    /// Whether the uploads completed. Never waits.
    pub fn is_complete(&self) -> Result<bool, Error> {
        self.pending
            .as_ref()
            .map_or(Ok(true), RocmPendingTransfer::is_complete)
    }

    /// Waits for the uploads and publishes the copies.
    pub fn wait(&self) -> Result<(), Error> {
        self.pending
            .as_ref()
            .map_or(Ok(()), RocmPendingTransfer::wait)
    }

    /// The device tensors of acquired unit `index`.
    pub fn unit_weights(&self, index: usize) -> Result<Vec<(String, RocmTensor)>, Error> {
        let lease = self.leases.get(index).ok_or_else(|| {
            BackendFailure::invalid_input(format!("residency transfer has no unit {index}"))
        })?;
        lease
            .binding_names()
            .map(|name| Ok((name.to_owned(), lease.device_value(name)?.clone())))
            .collect()
    }
}

impl Drop for RocmWeightTransfer {
    fn drop(&mut self) {
        let leases = std::mem::take(&mut self.leases);
        let pending = self.pending.take();
        let native = pending
            .as_ref()
            .map_or_else(saferocm::Completion::ready, |pending| {
                pending.native.clone()
            });
        retire_leases(native.clone(), leases);
        if let Some(pending) = pending {
            // Released at a reclamation, never here: the release takes the
            // residency lock.
            retirement::defer(native, pending);
        }
    }
}

type RetiredLeases = (saferocm::Completion, Vec<ResidencyLease<RocmWeightCopy>>);

/// Leases of dropped transfers, of every thread. Releasing a lease unpins
/// its copy under the residency lock, so they are released only by
/// [`reclaim_leases`], at points that hold no residency lock; their copies'
/// device memory stays allocated until then.
static RETIRED_LEASES: Mutex<Vec<RetiredLeases>> = Mutex::new(Vec::new());

fn retire_leases(completion: saferocm::Completion, leases: Vec<ResidencyLease<RocmWeightCopy>>) {
    if leases.is_empty() {
        return;
    }
    lock(&RETIRED_LEASES).push((completion, leases));
}

/// Leases taken out of [`RETIRED_LEASES`] by some thread and not yet
/// released. Counted while the list lock is held, so a reclaimer that finds
/// the list empty also sees the releases still in progress.
static RELEASING_LEASES: Mutex<usize> = Mutex::new(0);
static LEASES_RELEASED: Condvar = Condvar::new();

thread_local! {
    static RELEASING_HERE: Cell<bool> = const { Cell::new(false) };
}

/// Releases the retired leases, of any thread, whose consumers completed,
/// and returns only after releases another thread took out of the list
/// have unpinned their copies, so that the caller's own retired leases are
/// released when it returns. Call only where no residency lock is held.
/// Never waits for device work; it may wait for another thread's unpinning
/// (host bookkeeping under the residency lock).
pub(crate) fn reclaim_leases() {
    let released: Vec<RetiredLeases> = {
        let mut retired = lock(&RETIRED_LEASES);
        let (released, pending): (Vec<_>, Vec<_>) = std::mem::take(&mut *retired)
            .into_iter()
            .partition(|(completion, _)| completion.resources_releasable());
        *retired = pending;
        if !released.is_empty() {
            *lock(&RELEASING_LEASES) += 1;
        }
        released
    };
    if !released.is_empty() {
        let outer = RELEASING_HERE.with(|here| here.replace(true));
        drop(released);
        RELEASING_HERE.with(|here| here.set(outer));
        *lock(&RELEASING_LEASES) -= 1;
        LEASES_RELEASED.notify_all();
    }
    // A release in progress on this thread re-enters through lease drops;
    // waiting there would wait for itself.
    if RELEASING_HERE.with(Cell::get) {
        return;
    }
    let mut releasing = lock(&RELEASING_LEASES);
    while *releasing != 0 {
        releasing = LEASES_RELEASED
            .wait(releasing)
            .unwrap_or_else(|poison| poison.into_inner());
    }
}

impl Drop for RocmWeightStorage {
    /// The storage is dropped with its residency owner, outside the owner's
    /// lock, after which its leases release without unpinning; releasing
    /// them here returns the copies' device memory with the model.
    fn drop(&mut self) {
        reclaim_leases();
    }
}

impl oi_kit_inference_core::residency::ResidencyTransferOrdering<RocmContext>
    for RocmWeightTransfer
{
    type Error = Error;

    fn order_after(&self, queue: &RocmContext) -> Result<(), Error> {
        match &self.pending {
            Some(pending) => pending.order_after(queue),
            None => queue.check_healthy().map_err(Into::into),
        }
    }
}

/// Native resources of one residency installation: its health and the
/// context its copies are written on.
#[derive(Clone)]
pub struct RocmWeightResidency {
    health: Arc<Health>,
    context: RocmContext,
}

impl std::fmt::Debug for RocmWeightResidency {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RocmWeightResidency")
            .field("context", &self.context)
            .field("health", &self.health)
            .finish()
    }
}

impl ResidencyStorageMechanisms for RocmWeightResidency {
    type Context = RocmContext;
    type Storage = RocmWeightStorage;
    type Transfer = RocmWeightTransfer;
    type Error = Error;

    /// ROCm keeps no converted copies of parameters.
    fn register_conversion_resources(
        _: &mut RocmWeightStorage,
        _: &ConversionRetentionBudget,
    ) -> Result<(), Error> {
        Ok(())
    }

    fn trim_conversion_resources(
        _: &RocmWeightStorage,
        budget: &ConversionRetentionBudget,
    ) -> Result<ParameterConversionRetentionTrimReport, ConversionRetentionError> {
        budget.release_claims(&mut Vec::new())
    }

    fn open_storage(context: RocmContext) -> Result<(RocmWeightStorage, Self), Error> {
        context.check_healthy()?;
        let health = Arc::new(Health::default());
        Ok((
            RocmWeightStorage {
                copies: BTreeMap::new(),
                context: context.clone(),
                health: Arc::clone(&health),
            },
            Self { health, context },
        ))
    }

    /// Settles completed transfers, releases retired owners and checks that
    /// no transfer failed. Never waits.
    fn progress(&self) -> Result<(), Error> {
        retirement::reclaim();
        self.context.device().poll_retired();
        self.health.check()?;
        self.context.check_healthy().map_err(Into::into)
    }

    fn transfer(
        leases: Vec<ResidencyLease<RocmWeightCopy>>,
        submitted: Option<RocmPendingTransfer>,
    ) -> RocmWeightTransfer {
        RocmWeightTransfer {
            leases,
            pending: submitted,
        }
    }
}

impl DenseResidencyMechanisms for RocmWeightResidency {
    /// Copies are written on the storage context's execution stream, the
    /// only stream of a residency installation.
    fn transfer_stream_index(_: &RocmWeightStorage) -> Result<i32, Error> {
        Ok(0)
    }

    /// Waits for the uploads (the contract settles the transfer).
    fn settle_transfer(transfer: &mut RocmWeightTransfer) -> Result<(), Error> {
        transfer.wait()
    }

    fn allocator_memory(
        &self,
        storage: &RocmWeightStorage,
    ) -> Result<oi_kit_inference_core::AllocatorTelemetry, Error> {
        Ok(storage.context.allocator_observation().telemetry)
    }

    fn observe_residency(
        &self,
        _: &RocmWeightStorage,
        _: ResidencyObservationBindings<'_>,
    ) -> Result<NativeResidencyObservations, Error> {
        Ok(NativeResidencyObservations {
            host_storage: ResourceDescription {
                schema_version: RESOURCE_DESCRIPTION_SCHEMA_VERSION,
                scope: ResourceIdentity {
                    scope: "rocm".into(),
                    key: "host-parameters".into(),
                },
                context: Default::default(),
                horizon: Default::default(),
                coverage: ResourceCoverage::Partial {
                    reasons: vec![
                        "ROCm reports page-locked host copies through the residency ledger only"
                            .into(),
                    ],
                },
                allocations: Vec::new(),
            },
            conversions: Vec::new(),
            projection_storage: BTreeMap::new(),
            f32_normalization_gains: BTreeSet::new(),
        })
    }

    fn observe_detached(
        &self,
        _: DetachedResourceLimits,
    ) -> Result<DetachedResourceObservation, Error> {
        Ok(DetachedResourceObservation {
            source: "rocm".into(),
            inspected_nodes: 0,
            undescribed_nodes: 0,
            scan: DetachedResourceScan::Complete,
            descriptions: Vec::new(),
        })
    }
}

/// Reads of one residency batch, on the storage context.
pub struct RocmWeightRead<'a> {
    storage: &'a RocmWeightStorage,
    context: RocmContext,
}

impl ParameterReadScope for RocmWeightRead<'_> {
    type DirectRead = EncodedRecipeRead;
    type Value = RocmTensor;
    type Pending = Vec<RocmTensor>;
    type Error = Error;

    fn slots(&self) -> NonZeroUsize {
        self.context.slots()
    }

    fn direct_read(
        &self,
        source: &dyn CheckpointSource,
        binding: &WeightBinding,
    ) -> Result<Option<EncodedRecipeRead>, Error> {
        self.context.direct_read(source, binding)
    }

    fn submit_direct(
        &mut self,
        reads: Vec<(EncodedRecipeRead, ParameterStorageLayout)>,
    ) -> Result<Vec<RocmTensor>, Error> {
        self.context.submit_direct(reads)
    }

    fn submit_ordinary(
        &mut self,
        name: &str,
        input: ParameterReadInput<'_>,
    ) -> Result<Vec<RocmTensor>, Error> {
        self.context.submit_ordinary(name, input)
    }

    fn take_values(&mut self, pending: Vec<RocmTensor>) -> Result<Vec<RocmTensor>, Error> {
        Ok(pending)
    }

    fn checkpoint_capacity_exhausted(error: &Error) -> bool {
        <RocmContext as ParameterReadScope>::checkpoint_capacity_exhausted(error)
    }
}

impl RocmWeightRead<'_> {
    /// The payload `binding` must have: its encoded bytes, `None` for
    /// blocks that are not whole blocks of a format kept packed.
    fn expected_payload(binding: &WeightBinding, encoding: Option<Encoding>) -> Option<u64> {
        match encoding {
            Some(Encoding::Gguf(format)) => {
                crate::quantized::held_bytes(format, binding.expected_bytes())
            }
            Some(Encoding::BlockFp8 { .. }) | None => Some(binding.expected_bytes()),
        }
    }

    fn check_logical(request: &ResidencyCopyRequest<'_>) -> Result<(), Error> {
        let logical = request
            .bindings
            .iter()
            .filter(|binding| !binding.is_alias())
            .try_fold(0u64, |total, binding| {
                total.checked_add(binding.expected_bytes())
            });
        if logical != Some(request.logical_bytes) {
            return Err(extent(
                request.id,
                format!(
                    "bindings hold {logical:?} bytes but the unit admits {}",
                    request.logical_bytes
                ),
            ));
        }
        Ok(())
    }

    /// A host copy of a recipe's device evaluation, read back once the
    /// evaluation and its index validation completed.
    fn read_back(&self, tensor: RocmTensor) -> Result<RocmHostTensor, Error> {
        let context = &self.context;
        let fail = |error| Error::Binding(context.failure(error, "read back host parameter"));
        let array = tensor.array();
        let mut dense =
            Array::empty_on(context.stream(), array.dtype(), array.shape()).map_err(fail)?;
        array
            .copy_into(context.stream(), &mut dense)
            .map_err(fail)?;
        let len = dense.buffer().len();
        let mut bytes = PinnedBuffer::new(context.device(), len).map_err(fail)?;
        context
            .stream()
            .copy_device_to_host(dense.buffer(), 0, &mut bytes, 0, len)
            .map_err(fail)?;
        let dense = RocmTensor::from_array(dense)?;
        // The host copy contract returns completed storage.
        context
            .submit([&dense])?
            .wait()
            .map_err(crate::into_failure)?;
        Ok(RocmHostTensor {
            bytes: Arc::new(bytes),
            dtype: array.dtype(),
            // The copied array's shape: `[rows, row bytes]` for packed blocks.
            shape: dense.shape().into(),
            encoding: tensor.encoding(),
        })
    }
}

impl ResidencyCopyScope for RocmWeightRead<'_> {
    type HostValue = RocmHostTensor;
    type Copy = RocmWeightCopy;
    type Transfer = RocmPendingTransfer;

    fn has_host_copy(&self, id: &OffloadUnitId) -> bool {
        self.storage.copy(id, MemoryTier::Host).is_some()
    }

    fn host_alias(&self, alias: &ResidentBindingAlias) -> Result<RocmHostTensor, Error> {
        self.storage
            .resident_storage(&alias.owner, MemoryTier::Host)?
            .host_value(&alias.owner, &alias.binding)
            .cloned()
    }

    fn device_alias(&mut self, alias: &ResidentBindingAlias) -> Result<RocmTensor, Error> {
        self.storage
            .resident_storage(&alias.owner, MemoryTier::Device)?
            .device_value(&alias.owner, &alias.binding)
            .cloned()
    }

    fn read_host(
        &mut self,
        _: &OffloadUnitId,
        binding: &WeightBinding,
        input: ParameterReadInput<'_>,
    ) -> Result<RocmHostTensor, Error> {
        match input {
            ParameterReadInput::Lease(lease) => {
                let host = host_import(lease, &self.context)?;
                Ok(RocmHostTensor {
                    bytes: Arc::new(host.bytes),
                    dtype: host.dtype,
                    shape: host.shape.into(),
                    encoding: host.encoding,
                })
            }
            // host path: recipes are evaluated on the device and read back,
            // as ROCm has no host recipe evaluation.
            ParameterReadInput::Recipe(recipe, source) => {
                let tensor = <RocmNeuralBackend as oi_kit_inference_core::checkpoint_mechanisms::CheckpointParameterBackend>::materialize_recipe(recipe, source, &self.context)
                    .map_err(|error| {
                        Error::Tensor(error)
                    })?;
                let _ = binding;
                self.read_back(tensor)
            }
        }
    }

    /// Enqueues one copy per binding from the page-locked host copy on the
    /// storage context's stream. Never waits.
    fn copy_from_host(
        &mut self,
        id: &OffloadUnitId,
        names: &[&str],
    ) -> Result<BTreeMap<String, RocmTensor>, Error> {
        let host = self.storage.resident_storage(id, MemoryTier::Host)?;
        names
            .iter()
            .map(|&name| {
                Ok((
                    name.to_owned(),
                    host.host_value(id, name)?.upload(&self.context)?,
                ))
            })
            .collect()
    }

    fn host_owner(
        &self,
        request: &ResidencyCopyRequest<'_>,
        buffers: BTreeMap<String, RocmHostTensor>,
    ) -> Result<RealizedResidencyCopy<RocmWeightCopy>, Error> {
        Self::check_logical(request)?;
        let mut capacity = 0u64;
        for binding in request
            .bindings
            .iter()
            .filter(|binding| !binding.is_alias())
        {
            let value = buffers.get(binding.name()).ok_or_else(|| {
                extent(
                    request.id,
                    format!("binding {:?} is missing", binding.name()),
                )
            })?;
            if Some(value.bytes()) != Self::expected_payload(binding, value.encoding) {
                return Err(extent(
                    request.id,
                    format!(
                        "host binding {:?} holds {} bytes for {} admitted",
                        binding.name(),
                        value.bytes(),
                        binding.expected_bytes()
                    ),
                ));
            }
            capacity += value.bytes();
        }
        if capacity > request.reserved_capacity {
            return Err(extent(
                request.id,
                format!(
                    "host copy holds {capacity} bytes beyond its reservation of {}",
                    request.reserved_capacity
                ),
            ));
        }
        Ok(RealizedResidencyCopy {
            id: request.id.clone(),
            storage: RocmWeightCopy::Host(Arc::new(buffers)),
            capacity,
            bytes: request.logical_bytes,
            direction: TransferDirection::DiskToHost,
        })
    }

    /// Takes the device values as the copy, first compacting any value that
    /// does not own exactly its payload (a selection from a larger source),
    /// so the copy holds only its own bindings' storage.
    fn device_owner(
        &self,
        request: &ResidencyCopyRequest<'_>,
        mut arrays: BTreeMap<String, RocmTensor>,
        direction: TransferDirection,
    ) -> Result<RealizedResidencyCopy<RocmWeightCopy>, Error> {
        Self::check_logical(request)?;
        let mut owned = Vec::new();
        for binding in request
            .bindings
            .iter()
            .filter(|binding| !binding.is_alias())
        {
            let value = arrays.get_mut(binding.name()).ok_or_else(|| {
                extent(
                    request.id,
                    format!("binding {:?} is missing", binding.name()),
                )
            })?;
            let compact = value.compact(&self.context)?;
            *value = match value.encoding() {
                Some(encoding) => compact.with_encoding(encoding),
                None => compact,
            };
            let payload = value.array().element_count() as u64 * value.dtype().size() as u64;
            if Some(payload) != Self::expected_payload(binding, value.encoding()) {
                return Err(extent(
                    request.id,
                    format!(
                        "device binding {:?} holds {payload} bytes for {} admitted",
                        binding.name(),
                        binding.expected_bytes()
                    ),
                ));
            }
            owned.push(value.clone());
        }
        let capacity = payload_bytes(&owned);
        if capacity > request.reserved_capacity {
            return Err(extent(
                request.id,
                format!(
                    "device copy holds {capacity} bytes beyond its reservation of {}",
                    request.reserved_capacity
                ),
            ));
        }
        Ok(RealizedResidencyCopy {
            id: request.id.clone(),
            storage: RocmWeightCopy::Device(Arc::new(arrays)),
            capacity,
            bytes: request.logical_bytes,
            direction,
        })
    }

    /// Submits the batch's uploads. With `submit` the pending transfer is
    /// returned without waiting; without it the contract returns settled
    /// copies, so this waits for the uploads.
    fn finish_device(
        self,
        copies: &[RealizedResidencyCopy<RocmWeightCopy>],
        submit: bool,
    ) -> Result<Option<RocmPendingTransfer>, Error> {
        let roots: Vec<&RocmTensor> = copies
            .iter()
            .filter_map(|copy| match &copy.storage {
                RocmWeightCopy::Device(values) => Some(values.values()),
                RocmWeightCopy::Host(_) => None,
            })
            .flatten()
            .collect();
        let completion = self.context.submit(roots)?;
        if submit {
            return Ok(Some(RocmPendingTransfer::new(
                completion,
                Arc::clone(&self.storage.health),
                &self.context,
            )));
        }
        completion.wait()?;
        Ok(None)
    }
}
