use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, OnceLock};

use saferocm_sys as sys;

use crate::error::{c_string, hip_check, Result};
use crate::kernel::{Function, Module};
use crate::memory::{AllocatorPolicy, AllocatorState};
use crate::sync::lock;

/// Versions of the loaded ROCm libraries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeVersions {
    /// `hipRuntimeGetVersion`, e.g. `71726434` for HIP 7.17.
    pub runtime: i32,
    /// `hipDriverGetVersion`.
    pub driver: i32,
    /// `hiprtcVersion` as (major, minor), when hipRTC loads.
    pub hiprtc: Option<(i32, i32)>,
}

/// Queries library versions. Works without a device.
pub fn versions() -> Result<RuntimeVersions> {
    let hip = sys::hip()?;
    let mut runtime = 0;
    let mut driver = 0;
    // SAFETY: valid out-pointers.
    hip_check(
        unsafe { hip.hipRuntimeGetVersion(&mut runtime) },
        "hipRuntimeGetVersion",
    )?;
    // The driver version is reported as 0 when no driver is present.
    // SAFETY: valid out-pointer.
    let _ = unsafe { hip.hipDriverGetVersion(&mut driver) };
    let hiprtc = sys::hiprtc().ok().and_then(|rtc| {
        let (mut major, mut minor) = (0, 0);
        // SAFETY: valid out-pointers.
        let code = unsafe { rtc.hiprtcVersion(&mut major, &mut minor) };
        (code == sys::HIPRTC_SUCCESS).then_some((major, minor))
    });
    Ok(RuntimeVersions {
        runtime,
        driver,
        hiprtc,
    })
}

/// The number of visible devices. `hipErrorNoDevice` is reported as zero.
pub fn device_count() -> Result<usize> {
    let hip = sys::hip()?;
    let mut count = 0;
    // SAFETY: valid out-pointer.
    let code = unsafe { hip.hipGetDeviceCount(&mut count) };
    if code == sys::hipErrorNoDevice {
        return Ok(0);
    }
    hip_check(code, "hipGetDeviceCount")?;
    Ok(usize::try_from(count).unwrap_or(0))
}

/// Static facts about device `ordinal`, read without opening it: nothing is
/// selected for the calling thread and no device state is created, so other
/// devices stay untouched while one is described.
pub fn device_info(ordinal: usize) -> Result<DeviceInfo> {
    let ordinal = i32::try_from(ordinal)
        .map_err(|_| crate::Error::InvalidArgument("device ordinal".into()))?;
    query_info(ordinal)
}

fn query_info(ordinal: i32) -> Result<DeviceInfo> {
    let hip = sys::hip()?;
    let mut props = sys::hipDeviceProp_tR0600::default();
    // SAFETY: `props` is a valid, writable `hipDeviceProp_tR0600`, the
    // layout the versioned symbol fills.
    hip_check(
        unsafe { hip.hipGetDevicePropertiesR0600(&mut props, ordinal) },
        "hipGetDeviceProperties",
    )?;
    let attribute = |attribute: sys::hipDeviceAttribute_t| -> Result<i32> {
        let mut value = 0;
        // SAFETY: valid out-pointer; the attribute exists in HIP 7.14.
        hip_check(
            unsafe { hip.hipDeviceGetAttribute(&mut value, attribute, ordinal) },
            "hipDeviceGetAttribute",
        )?;
        Ok(value)
    };
    let limit = |which| attribute(which).map(|value| u32::try_from(value).unwrap_or(0));
    Ok(DeviceInfo {
        ordinal,
        // SAFETY: both arrays are NUL-terminated by HIP.
        name: unsafe { c_string(props.name.as_ptr()) },
        gcn_arch_name: unsafe { c_string(props.gcnArchName.as_ptr()) },
        total_memory: props.totalGlobalMem,
        integrated: attribute(sys::hipDeviceAttributeIntegrated)? != 0,
        warp_size: u32::try_from(attribute(sys::hipDeviceAttributeWarpSize)?).unwrap_or(0),
        multiprocessor_count: u32::try_from(attribute(sys::hipDeviceAttributeMultiprocessorCount)?)
            .unwrap_or(0),
        max_threads_per_multiprocessor: limit(sys::hipDeviceAttributeMaxThreadsPerMultiProcessor)?,
        limits: LaunchLimits {
            max_threads_per_block: limit(sys::hipDeviceAttributeMaxThreadsPerBlock)?,
            max_block: [
                limit(sys::hipDeviceAttributeMaxBlockDimX)?,
                limit(sys::hipDeviceAttributeMaxBlockDimY)?,
                limit(sys::hipDeviceAttributeMaxBlockDimZ)?,
            ],
            max_grid: [
                limit(sys::hipDeviceAttributeMaxGridDimX)?,
                limit(sys::hipDeviceAttributeMaxGridDimY)?,
                limit(sys::hipDeviceAttributeMaxGridDimZ)?,
            ],
            max_shared_memory_per_block: limit(sys::hipDeviceAttributeMaxSharedMemoryPerBlock)?,
        },
    })
}

/// Static facts about a device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub ordinal: i32,
    pub name: String,
    /// The full `gcnArchName`, e.g. `gfx1201` or `gfx90a:sramecc+:xnack-`.
    pub gcn_arch_name: String,
    pub total_memory: usize,
    pub integrated: bool,
    /// The wavefront size: 32 or 64 (checked when the
    /// device is opened), equal to the kernels' `warpSize` (checked before
    /// the first kernel is loaded).
    pub warp_size: u32,
    pub multiprocessor_count: u32,
    /// Threads one multiprocessor holds at once.
    pub max_threads_per_multiprocessor: u32,
    /// Launch limits every kernel launch is checked against.
    pub limits: LaunchLimits,
}

/// A device's queried launch limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchLimits {
    pub max_threads_per_block: u32,
    pub max_block: [u32; 3],
    pub max_grid: [u32; 3],
    /// Shared memory per block, in bytes.
    pub max_shared_memory_per_block: u32,
}

/// A documented order of F16 and BF16 matrix products that runs on a
/// matrix instruction of the device (see the crate README, "Matrix
/// instruction order"). Its bits are fixed per processor: AMD does not
/// specify the instruction's internal summation in a form a host can
/// reproduce, so a reference kernel that executes the order step by step
/// defines them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MatrixOrder {
    /// One F32 accumulator per output from `+0`, one
    /// `v_wmma_f32_16x16x16_{bf16,f16}` step per 16 values of `k` in
    /// ascending order (trailing all-zero steps leave it unchanged, so
    /// their number cannot be observed), the activation rows as operand A
    /// and the weight as operand B.
    Gfx12Wmma16,
}

impl MatrixOrder {
    /// Shared memory per block the matrix instruction kernels use; a
    /// device with less has no matrix instruction order.
    pub const SHARED_MEMORY_PER_BLOCK: usize = crate::wmma::SHARED_BYTES;

    /// The order of a processor, from its `gcnArchName` or target name:
    /// an exact table of the processors whose instruction is known to
    /// compile and whose results are recorded (the crate README's hash
    /// table), `None` for every other processor. A processor joins a
    /// variant only when it reproduces that variant's recorded hashes
    /// (otherwise it needs a variant of its own) and when the kernels'
    /// launch shapes have been timed on it.
    pub fn for_target(target: &str) -> Option<Self> {
        match target.split(':').next().unwrap_or_default().trim() {
            "gfx1201" => Some(Self::Gfx12Wmma16),
            _ => None,
        }
    }
}

/// Free and total device memory as reported by `hipMemGetInfo`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryInfo {
    pub free: usize,
    pub total: usize,
}

pub(crate) type FunctionKey = ([u8; 32], [u8; 32]);

pub(crate) struct DeviceInner {
    pub(crate) info: DeviceInfo,
    pub(crate) allocator: Mutex<AllocatorState>,
    pub(crate) staging: Mutex<crate::staging::StagingLedger<crate::completion::Completion>>,
    pub(crate) modules: Mutex<HashMap<[u8; 32], Arc<Module>>>,
    /// Loaded functions keyed by source digest and compile-options digest.
    pub(crate) functions: Mutex<HashMap<FunctionKey, Function, crate::kernel::FastBuild>>,
    /// The kernels' `warpSize`, once a probe has read it.
    pub(crate) wavefront: OnceLock<u32>,
    pub(crate) events: crate::stream::EventPool,
    failure: Mutex<Option<String>>,
}

/// A HIP device. Every `Device` for one ordinal shares one process-wide
/// state: allocator, module table and event pool. That state lives for
/// the rest of the process once a device is first opened.
///
/// Every operation that touches native state first selects this device for
/// the calling thread, so no API depends on the thread's current device.
///
/// `Device` is `Send` and `Sync`: its shared state is behind mutexes or
/// once-cells, and the HIP runtime permits any thread to select a device.
#[derive(Clone)]
pub struct Device {
    pub(crate) inner: Arc<DeviceInner>,
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Device")
            .field("ordinal", &self.inner.info.ordinal)
            .field("gcn_arch_name", &self.inner.info.gcn_arch_name)
            .finish()
    }
}

impl PartialEq for Device {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

impl Eq for Device {}

impl Device {
    /// Opens device `ordinal`. The first call for an ordinal reads its
    /// properties and creates the device's shared state; later calls return
    /// handles to that same state.
    pub fn new(ordinal: usize) -> Result<Self> {
        let ordinal = i32::try_from(ordinal)
            .map_err(|_| crate::Error::InvalidArgument("device ordinal".into()))?;
        static REGISTRY: OnceLock<Mutex<HashMap<i32, Arc<DeviceInner>>>> = OnceLock::new();
        let mut registry = lock(REGISTRY.get_or_init(Default::default));
        if let Some(inner) = registry.get(&ordinal) {
            return Ok(Self {
                inner: Arc::clone(inner),
            });
        }
        let inner = Arc::new(Self::open(ordinal)?);
        registry.insert(ordinal, Arc::clone(&inner));
        Ok(Self { inner })
    }

    fn open(ordinal: i32) -> Result<DeviceInner> {
        let hip = sys::hip()?;
        crate::teardown::register();
        // SAFETY: plain call with a value argument.
        hip_check(unsafe { hip.hipSetDevice(ordinal) }, "hipSetDevice")?;
        let info = query_info(ordinal)?;
        // Lane groups are laid out as powers of two within one wavefront,
        // and kernels shuffle within fixed groups of 32 lanes.
        if !matches!(info.warp_size, 32 | 64) {
            return Err(crate::Error::UnsupportedWavefront(info.warp_size));
        }
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: valid out-pointers; the device was selected above.
        hip_check(
            unsafe { hip.hipMemGetInfo(&mut free, &mut total) },
            "hipMemGetInfo",
        )?;
        let policy = AllocatorPolicy::for_device_memory(info.total_memory.min(total), free);
        Ok(DeviceInner {
            info,
            allocator: Mutex::new(AllocatorState::new(ordinal, policy)),
            staging: Mutex::new(Default::default()),
            modules: Mutex::new(HashMap::new()),
            functions: Mutex::new(HashMap::default()),
            wavefront: OnceLock::new(),
            events: Default::default(),
            failure: Mutex::new(None),
        })
    }

    /// Opens every visible device.
    pub fn all() -> Result<Vec<Self>> {
        (0..device_count()?).map(Self::new).collect()
    }

    pub fn ordinal(&self) -> i32 {
        self.inner.info.ordinal
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.inner.info
    }

    /// The matrix instruction order of F16 and BF16 products on this
    /// device: [`MatrixOrder::for_target`] of its processor when its
    /// wavefronts have 32 lanes, the width the order's instruction takes,
    /// and a block has [`MatrixOrder::SHARED_MEMORY_PER_BLOCK`] bytes of
    /// shared memory; `None` otherwise. A device with an order therefore
    /// runs every matrix instruction kernel.
    pub fn matrix_order(&self) -> Option<MatrixOrder> {
        let info = self.info();
        MatrixOrder::for_target(&info.gcn_arch_name).filter(|_| {
            info.warp_size == 32
                && info.limits.max_shared_memory_per_block as usize
                    >= MatrixOrder::SHARED_MEMORY_PER_BLOCK
        })
    }

    /// Selects this device for the calling thread.
    pub(crate) fn activate(&self) -> Result<&'static sys::LoadedLibrary<sys::Hip>> {
        activate(self.ordinal())
    }

    /// Current free and total memory.
    pub fn memory_info(&self) -> Result<MemoryInfo> {
        let hip = self.activate()?;
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: valid out-pointers.
        hip_check(
            unsafe { hip.hipMemGetInfo(&mut free, &mut total) },
            "hipMemGetInfo",
        )?;
        Ok(MemoryInfo { free, total })
    }

    /// Blocks until all work on this device completes.
    pub fn synchronize(&self) -> Result<()> {
        let hip = self.activate()?;
        self.count_host_wait();
        crate::profiling::record(|s| s.synchronizations += 1);
        // SAFETY: plain call.
        hip_check(
            unsafe { hip.hipDeviceSynchronize() },
            "hipDeviceSynchronize",
        )
    }

    /// The first execution failure observed on this device, if any.
    ///
    /// The state is sticky. Work whose completion failed keeps its memory
    /// and retained values quarantined, while allocation and submission to
    /// other streams continue; whether the device is still usable after a
    /// failure is the caller's decision.
    pub fn failure(&self) -> Option<String> {
        lock(&self.inner.failure).clone()
    }

    pub(crate) fn mark_failed(&self, reason: String) {
        lock(&self.inner.failure).get_or_insert(reason);
    }

    pub(crate) fn same_as(&self, other: &Device) -> Result<()> {
        if self.ordinal() == other.ordinal() {
            Ok(())
        } else {
            Err(crate::Error::DeviceMismatch(
                self.ordinal(),
                other.ordinal(),
            ))
        }
    }
}

/// Selects device `ordinal` for the calling thread.
pub(crate) fn activate(ordinal: i32) -> Result<&'static sys::LoadedLibrary<sys::Hip>> {
    let hip = sys::hip()?;
    // SAFETY: plain call with a value argument.
    hip_check(unsafe { hip.hipSetDevice(ordinal) }, "hipSetDevice")?;
    Ok(hip)
}
