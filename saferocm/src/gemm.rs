//! Row-major batched GEMM through hipBLASLt with a hipRTC fallback kernel.
//!
//! hipBLASLt is column-major. A row-major `C = A B` is the column-major
//! `Cᵀ = Bᵀ Aᵀ`, and a matrix with unit column stride read as column-major
//! is its transpose, so the operands are passed swapped. Each operand may
//! have either unit column stride (its rows are the column-major columns
//! of its transpose, operation N) or unit row stride (it is itself
//! column-major, operation T), with the other stride as the leading
//! dimension.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use crate::completion::Completion;

use saferocm_sys as sys;

use crate::device::{Device, MatrixOrder};
use crate::dtype::DType;
use crate::error::{blas_check, mul, Error, Result};
use crate::kernel::MAX_GRID_YZ;
use crate::kernels::{launch_gemm_fallback, FallbackGemm, FALLBACK_GEMM_TILE};
use crate::memory::{DeviceBuffer, Tracked};
use crate::stream::Stream;
use crate::sync::lock;
use crate::timeline::Access;

/// Workspace limit offered to the hipBLASLt heuristic.
const WORKSPACE_LIMIT: usize = 32 << 20;

/// Plans cached per stream before the cache is cleared.
const PLAN_CACHE_ENTRIES: usize = 4096;

/// Which implementation ran a GEMM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GemmPath {
    HipBlasLt,
    /// The fallback kernel, with the reason hipBLASLt was not used.
    Fallback(String),
    /// The matrix-vector kernel, with the lanes that accumulated each
    /// output (see [`GemmPolicy::Auto`] and the crate README).
    MatrixVector {
        lanes: u32,
    },
    /// The matrix instruction kernels of an F16 or BF16 product, in the
    /// device's matrix instruction order.
    MatrixInstruction {
        order: MatrixOrder,
    },
}

/// Which implementations [`Gemm`] may use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GemmPolicy {
    /// The matrix-vector kernel for products with one row on the left or
    /// one column on the right (`m == 1` or `n == 1`); otherwise as
    /// [`GemmPolicy::General`].
    #[default]
    Auto,
    /// hipBLASLt, falling back to the tiled kernel when it has no
    /// algorithm; never the matrix-vector kernel.
    General,
    /// Only hipBLASLt; its failures are returned.
    HipBlasLtOnly,
    /// Only the tiled fallback kernel.
    FallbackOnly,
    /// Only the matrix-vector kernel; other products fail with
    /// `InvalidArgument`.
    MatrixVectorOnly,
    /// Every product in the matrix-vector kernel's order: a product with
    /// one row on the left in that kernel, any other with each row of `A`
    /// folded as that kernel folds it alone, so a row of the result has
    /// the same bits however many rows share the product.
    MatrixVectorOrder,
    /// F16 and BF16 products in the device's matrix instruction order
    /// ([`Device::matrix_order`]) for any number of rows, so a row of the
    /// result has the same bits however many rows share the product; other
    /// dtypes as [`GemmPolicy::MatrixVectorOrder`]. A 16-bit product on a
    /// device without a matrix instruction order fails with
    /// `InvalidArgument`.
    MatrixInstructionOrder,
}

impl GemmPolicy {
    /// Whether a product of `m x k` by `k x n` runs the matrix-vector
    /// kernel under this policy; an error when the policy allows only that
    /// kernel and the product is outside its class.
    pub(crate) fn matrix_vector(self, m: usize, n: usize) -> Result<bool> {
        let class = crate::gemv::in_class(m, n);
        match self {
            Self::Auto => Ok(class),
            Self::MatrixVectorOnly if class => Ok(true),
            Self::MatrixVectorOrder | Self::MatrixInstructionOrder => Ok(true),
            Self::MatrixVectorOnly => Err(Error::InvalidArgument(format!(
                "the matrix-vector kernel needs m == 1 or n == 1, got m = {m}, n = {n}"
            ))),
            Self::General | Self::HipBlasLtOnly | Self::FallbackOnly => Ok(false),
        }
    }

    /// The policy under which a row of every product has the same bits
    /// however many rows share it, on `device`:
    /// [`GemmPolicy::MatrixInstructionOrder`] where the device has a
    /// matrix instruction order, [`GemmPolicy::MatrixVectorOrder`]
    /// elsewhere. The F32 result of 16-bit operands (the accumulator form)
    /// exists only under the first, so it fails on devices without a
    /// matrix instruction order.
    pub fn row_invariant(device: &Device) -> Self {
        if device.matrix_order().is_some() {
            Self::MatrixInstructionOrder
        } else {
            Self::MatrixVectorOrder
        }
    }

    /// Whether this policy runs `dtype` products on the matrix instruction
    /// kernels.
    pub(crate) fn matrix_instruction(self, dtype: DType) -> bool {
        self == Self::MatrixInstructionOrder && MATRIX_INSTRUCTION_DTYPES.contains(&dtype)
    }
}

/// The refusal of an F32 result for `dtype` operands outside
/// [`GemmPolicy::MatrixInstructionOrder`].
pub(crate) fn accumulator_form_refused(dtype: DType, out: DType) -> Error {
    Error::InvalidArgument(format!(
        "a {dtype} product with a {out} result needs GemmPolicy::MatrixInstructionOrder"
    ))
}

/// The operand dtypes of the matrix instruction kernels.
pub(crate) const MATRIX_INSTRUCTION_DTYPES: [DType; 2] = [DType::F16, DType::BF16];

/// One operand of a [`Problem`]: element `(i, j)` of batch `z` lies at
/// `offset + z * batch + i * row + j * col` elements into `buffer`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Operand<'a> {
    pub buffer: &'a DeviceBuffer,
    pub offset: usize,
    pub row: i64,
    pub col: i64,
    pub batch: i64,
}

/// A strided batched `C = alpha * A B + beta * C (+ bias)` with `A` `m x k`,
/// `B` `k x n` and `C` `m x n`.
///
/// Callers guarantee that every addressed element lies in its buffer, that
/// `m`, `n`, `k` and `batch` are positive (`k` may be 0 for the matrix
/// instruction kernels), that `C` addresses each element
/// once and overlaps neither `A`, `B` nor the bias, and that the batch
/// strides are non-negative unless the problem runs the matrix-vector or
/// matrix instruction kernels. hipBLASLt runs the problem only when `A` and
/// `B` each have a [`stored`] form and `C` has unit column stride and a row
/// stride of at least `n`; the other kernels accept any strides.
/// `bias` holds `n` contiguous elements added to every row. `C` has
/// `out`, which is `dtype` except for the accumulator form of a matrix
/// instruction product (F16 or BF16 operands, F32 `C`).
/// A grouped matrix-vector epilogue may replace the ordinary output.
/// For greedy selection `C` names a fresh candidate buffer whose size
/// is checked by the epilogue. Its matrix layout is unused.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Problem<'a> {
    pub dtype: DType,
    pub out: DType,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub batch: usize,
    pub a: Operand<'a>,
    pub b: Operand<'a>,
    pub c: Operand<'a>,
    pub alpha: f32,
    pub beta: f32,
    pub bias: Option<(&'a DeviceBuffer, usize)>,
}

/// The column-major storage of a row-major `rows x cols` operand with
/// strides `(row, col)`: `Some((false, ld))` when it is the transpose of a
/// column-major `cols x rows` matrix (unit column stride), `Some((true,
/// ld))` when it is itself a column-major `rows x cols` matrix (unit row
/// stride), `None` when neither holds with a leading dimension of at least
/// the stored row count. A single row or column needs no leading
/// dimension.
pub(crate) fn stored(rows: usize, cols: usize, row: i64, col: i64) -> Option<(bool, usize)> {
    let ld = |stride: i64, extent: usize, other: usize| -> Option<usize> {
        if other <= 1 {
            return Some(extent.max(1));
        }
        usize::try_from(stride)
            .ok()
            .filter(|&ld| ld >= extent.max(1))
    };
    if col == 1 || cols <= 1 {
        if let Some(ld) = ld(row, cols, rows) {
            return Some((false, ld));
        }
    }
    if row == 1 || rows <= 1 {
        if let Some(ld) = ld(col, rows, cols) {
            return Some((true, ld));
        }
    }
    None
}

/// Everything that determines a hipBLASLt plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PlanKey {
    dtype: DType,
    /// Operations of the column-major A' (from B) and B' (from A).
    transpose: [bool; 2],
    /// Rows, columns and leading dimension of A', B' and D.
    shapes: [[usize; 3]; 3],
    batch: usize,
    strides: [i64; 3],
    bias: bool,
    /// Whether the pointers of A', B', C/D and the bias are 16-byte
    /// aligned. hipBLASLt selects algorithms without seeing the pointers,
    /// so a plan chosen for aligned operands is never reused for
    /// misaligned ones.
    aligned: [bool; 4],
}

impl std::fmt::Display for PlanKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let op = |t: bool| if t { 'T' } else { 'N' };
        let [a, b, d] = self.shapes;
        write!(
            f,
            "{} D={}x{} ld{} = {}(A' {}x{} ld{}) {}(B' {}x{} ld{}) batch {} strides {:?}{} \
             16-byte aligned {:?}",
            self.dtype,
            d[0],
            d[1],
            d[2],
            op(self.transpose[0]),
            a[0],
            a[1],
            a[2],
            op(self.transpose[1]),
            b[0],
            b[1],
            b[2],
            self.batch,
            self.strides,
            if self.bias { " bias" } else { "" },
            self.aligned,
        )
    }
}

/// A matmul descriptor, layouts and the chosen algorithm, reused for every
/// problem with the same [`PlanKey`].
struct Plan {
    desc: Desc,
    layouts: [MatrixLayout; 3],
    heuristic: sys::hipblasLtMatmulHeuristicResult_t,
}

// SAFETY: the descriptors are opaque hipBLASLt objects usable from any
// thread; they are only read or modified while the owning handle's lock is
// held.
unsafe impl Send for Plan {}
// SAFETY: as above.
unsafe impl Sync for Plan {}

/// A cached plan, or the reason hipBLASLt cannot run the problem.
type PlanEntry = std::result::Result<Arc<Plan>, String>;

/// A hipBLASLt handle for one stream with its plan cache. Both SDKs'
/// headers state that a handle is not safe for concurrent use across
/// streams and ask for one handle per stream, so each stream creates its own
/// on first use; calls through it are serialized on the host. The handle
/// holds device memory of its own (at least [`HIPBLASLT_HANDLE_BYTES`]), outside the
/// device allocator, until the stream is dropped and its work retired.
pub(crate) struct BlasHandle {
    ordinal: i32,
    raw: Mutex<usize>,
    plans: Mutex<HashMap<PlanKey, PlanEntry>>,
}

/// The device memory hipBLASLt 1.4 and 1.5 allocate when creating a
/// handle (25 MiB and 8 MiB). They terminate the process when either
/// allocation fails instead of returning a status, so this much must be
/// free before a handle is created.
pub const HIPBLASLT_HANDLE_BYTES: usize = (25 + 8) << 20;

#[cfg(feature = "fault-injection")]
static FAILING_CREATIONS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Makes the next `count` hipBLASLt handle creations fail as if hipBLASLt
/// reported `HIPBLAS_STATUS_ALLOC_FAILED`. For tests.
#[cfg(feature = "fault-injection")]
#[doc(hidden)]
pub fn fail_next_handle_creations(count: usize) {
    FAILING_CREATIONS.store(count, std::sync::atomic::Ordering::SeqCst);
}

impl BlasHandle {
    /// Creates a handle on `device` with the loaded hipBLASLt library.
    pub(crate) fn create(device: &Device, lt: &sys::LoadedLibrary<sys::HipBlasLt>) -> Result<Self> {
        #[cfg(feature = "fault-injection")]
        {
            use std::sync::atomic::Ordering::SeqCst;
            let mut left = FAILING_CREATIONS.load(SeqCst);
            while left > 0 {
                match FAILING_CREATIONS.compare_exchange(left, left - 1, SeqCst, SeqCst) {
                    Ok(_) => {
                        return Err(Error::HipBlasLt {
                            call: "hipblasLtCreate",
                            status: sys::HIPBLAS_STATUS_ALLOC_FAILED as i32,
                        })
                    }
                    Err(now) => left = now,
                }
            }
        }
        // The allocator stays locked from the last check until the handle
        // exists, so no allocation of this process takes the checked memory.
        let _allocations = loop {
            device.ensure_free(HIPBLASLT_HANDLE_BYTES, "hipblasLtCreate")?;
            let allocations = device.allocator();
            if device.memory_info()?.free >= HIPBLASLT_HANDLE_BYTES {
                break allocations;
            }
        };
        device.activate()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: valid out-pointer with the device selected.
        blas_check(unsafe { lt.hipblasLtCreate(&mut raw) }, "hipblasLtCreate")?;
        Ok(Self {
            ordinal: device.ordinal(),
            raw: Mutex::new(raw as usize),
            plans: Mutex::new(HashMap::new()),
        })
    }
}

impl Drop for BlasHandle {
    fn drop(&mut self) {
        let Some(_open) = crate::teardown::open() else {
            return;
        };
        self.plans
            .get_mut()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        let raw = *self.raw.get_mut().unwrap_or_else(|p| p.into_inner());
        if let (Ok(_), Ok(lt)) = (crate::device::activate(self.ordinal), sys::hipblaslt()) {
            // SAFETY: the handle was created by `hipblasLtCreate` and is
            // destroyed once.
            unsafe {
                lt.hipblasLtDestroy(raw as sys::hipblasLtHandle_t);
            }
        }
    }
}

/// The stream's hipBLASLt handle, or why hipBLASLt is unavailable to the
/// process (the library did not load), which is the same for every stream.
/// A failed creation is an error, not a reason to run another kernel: the
/// stream's products would then differ in their bits from other streams'.
/// Only a successfully created handle is kept, so a failed creation is
/// retried on the next use. A handle created by a thread that loses the
/// race to store it is destroyed again.
fn handle(stream: &Stream) -> Result<std::result::Result<&BlasHandle, String>> {
    let slot = stream.inner.blas();
    if let Some(handle) = slot.get() {
        return Ok(Ok(handle));
    }
    let lt = match sys::hipblaslt() {
        Ok(lt) => lt,
        Err(error) => return Ok(Err(error.to_string())),
    };
    let created = BlasHandle::create(stream.device(), lt)?;
    Ok(Ok(slot.get_or_init(|| created)))
}

fn data_type(dtype: DType) -> Result<sys::hipDataType> {
    match dtype {
        DType::F32 => Ok(sys::HIP_R_32F),
        DType::F16 => Ok(sys::HIP_R_16F),
        DType::BF16 => Ok(sys::HIP_R_16BF),
        other => Err(Error::InvalidArgument(format!(
            "GEMM does not support {other}"
        ))),
    }
}

macro_rules! guard {
    ($name:ident, $raw:ty, $destroy:ident) => {
        struct $name($raw);
        impl Drop for $name {
            fn drop(&mut self) {
                let Some(_open) = crate::teardown::open() else {
                    return;
                };
                if let Ok(lt) = sys::hipblaslt() {
                    // SAFETY: created by the matching create call, destroyed once.
                    unsafe {
                        lt.$destroy(self.0);
                    }
                }
            }
        }
    };
}
guard!(Desc, sys::hipblasLtMatmulDesc_t, hipblasLtMatmulDescDestroy);
guard!(
    MatrixLayout,
    sys::hipblasLtMatrixLayout_t,
    hipblasLtMatrixLayoutDestroy
);
guard!(
    Preference,
    sys::hipblasLtMatmulPreference_t,
    hipblasLtMatmulPreferenceDestroy
);

fn bytes_of<T>(value: &T) -> (*const c_void, usize) {
    ((value as *const T).cast(), std::mem::size_of::<T>())
}

fn layout(
    lt: &sys::HipBlasLt,
    dtype: DType,
    [rows, cols, ld]: [usize; 3],
    batch: i32,
    stride: i64,
) -> Result<MatrixLayout> {
    let data_type = data_type(dtype)?;
    let mut raw = std::ptr::null_mut();
    let ld = i64::try_from(ld).map_err(|_| Error::Overflow("leading dimension"))?;
    // SAFETY: valid out-pointer.
    blas_check(
        unsafe {
            lt.hipblasLtMatrixLayoutCreate(&mut raw, data_type, rows as u64, cols as u64, ld)
        },
        "hipblasLtMatrixLayoutCreate",
    )?;
    let layout = MatrixLayout(raw);
    for (attribute, (ptr, size)) in [
        (sys::HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, bytes_of(&batch)),
        (
            sys::HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
            bytes_of(&stride),
        ),
    ] {
        // SAFETY: the value has the attribute's documented type and size.
        blas_check(
            unsafe { lt.hipblasLtMatrixLayoutSetAttribute(layout.0, attribute, ptr, size) },
            "hipblasLtMatrixLayoutSetAttribute",
        )?;
    }
    Ok(layout)
}

/// Sets a matmul descriptor attribute; `value` must have the attribute's
/// documented type.
fn set_desc<T>(
    lt: &sys::HipBlasLt,
    desc: &Desc,
    attribute: sys::hipblasLtMatmulDescAttributes_t,
    value: &T,
) -> Result<()> {
    let (ptr, size) = bytes_of(value);
    // SAFETY: callers pass a value of the attribute's documented type, read
    // during the call.
    blas_check(
        unsafe { lt.hipblasLtMatmulDescSetAttribute(desc.0, attribute, ptr, size) },
        "hipblasLtMatmulDescSetAttribute",
    )
}

/// Creates the descriptors for `key` and asks the heuristic for one
/// algorithm. `Ok(Err(reason))` means hipBLASLt has no algorithm.
fn create_plan(
    lt: &sys::HipBlasLt,
    raw_handle: sys::hipblasLtHandle_t,
    key: &PlanKey,
) -> Result<PlanEntry> {
    let batch = i32::try_from(key.batch).map_err(|_| Error::Overflow("GEMM batch"))?;
    let layouts = [
        layout(lt, key.dtype, key.shapes[0], batch, key.strides[0])?,
        layout(lt, key.dtype, key.shapes[1], batch, key.strides[1])?,
        layout(lt, key.dtype, key.shapes[2], batch, key.strides[2])?,
    ];
    let mut raw = std::ptr::null_mut();
    // SAFETY: valid out-pointer.
    blas_check(
        unsafe { lt.hipblasLtMatmulDescCreate(&mut raw, sys::HIPBLAS_COMPUTE_32F, sys::HIP_R_32F) },
        "hipblasLtMatmulDescCreate",
    )?;
    let desc = Desc(raw);
    let op = |transpose: bool| -> i32 {
        if transpose {
            sys::HIPBLAS_OP_T as i32
        } else {
            sys::HIPBLAS_OP_N as i32
        }
    };
    set_desc(
        lt,
        &desc,
        sys::HIPBLASLT_MATMUL_DESC_TRANSA,
        &op(key.transpose[0]),
    )?;
    set_desc(
        lt,
        &desc,
        sys::HIPBLASLT_MATMUL_DESC_TRANSB,
        &op(key.transpose[1]),
    )?;
    if key.bias {
        let epilogue: u32 = sys::HIPBLASLT_EPILOGUE_BIAS;
        set_desc(lt, &desc, sys::HIPBLASLT_MATMUL_DESC_EPILOGUE, &epilogue)?;
        let bias_type = data_type(key.dtype)? as i32;
        set_desc(
            lt,
            &desc,
            sys::HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
            &bias_type,
        )?;
    }

    let mut raw = std::ptr::null_mut();
    // SAFETY: valid out-pointer.
    blas_check(
        unsafe { lt.hipblasLtMatmulPreferenceCreate(&mut raw) },
        "hipblasLtMatmulPreferenceCreate",
    )?;
    let preference = Preference(raw);
    let limit = WORKSPACE_LIMIT as u64;
    let (ptr, size) = bytes_of(&limit);
    // SAFETY: the attribute takes a `uint64_t`.
    blas_check(
        unsafe {
            lt.hipblasLtMatmulPreferenceSetAttribute(
                preference.0,
                sys::HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                ptr,
                size,
            )
        },
        "hipblasLtMatmulPreferenceSetAttribute",
    )?;
    let mut heuristic = sys::hipblasLtMatmulHeuristicResult_t::default();
    let mut returned = 0;
    // SAFETY: live descriptors and handle; one result slot.
    let status = unsafe {
        lt.hipblasLtMatmulAlgoGetHeuristic(
            raw_handle,
            desc.0,
            layouts[0].0,
            layouts[1].0,
            layouts[2].0,
            layouts[2].0,
            preference.0,
            1,
            &mut heuristic,
            &mut returned,
        )
    };
    if status == sys::HIPBLAS_STATUS_NOT_SUPPORTED || (status == 0 && returned == 0) {
        return Ok(Err(format!(
            "no hipBLASLt algorithm ({}) for {key}",
            Error::HipBlasLt {
                call: "hipblasLtMatmulAlgoGetHeuristic",
                status: status as i32
            }
        )));
    }
    blas_check(status, "hipblasLtMatmulAlgoGetHeuristic")?;
    Ok(Ok(Arc::new(Plan {
        desc,
        layouts,
        heuristic,
    })))
}

/// `operand` advanced by `first` batches and `row` rows, as a
/// fallback-kernel argument with a byte offset.
fn shifted<'a>(
    operand: &Operand<'a>,
    first: usize,
    row: usize,
    size: usize,
) -> Result<(&'a DeviceBuffer, usize, [i64; 3])> {
    let delta = first as i128 * i128::from(operand.batch) + row as i128 * i128::from(operand.row);
    let offset = usize::try_from(operand.offset as i128 + delta)
        .map_err(|_| Error::Overflow("GEMM batch offset"))?;
    Ok((
        operand.buffer,
        mul(offset, size, "GEMM operand offset")?,
        [operand.row, operand.col, operand.batch],
    ))
}

/// Why hipBLASLt could not run a problem, distinguishing "no algorithm" from
/// genuine errors.
enum BlasOutcome {
    Ran(Completion),
    Unsupported(String),
}

/// The fallback kernel runs at most this many batches per launch (the
/// grid's z extent).
const FALLBACK_BATCH_LIMIT: usize = MAX_GRID_YZ as usize;

/// The fallback kernel covers at most this many rows per launch (one tile
/// per block in the grid's y extent).
const FALLBACK_ROW_LIMIT: usize = MAX_GRID_YZ as usize * FALLBACK_GEMM_TILE;

/// GEMM on one device.
///
/// hipBLASLt plans (descriptors, layouts and the heuristic's algorithm, or
/// the absence of one) are cached per device, keyed by dtype, operations,
/// stored shapes and leading dimensions, batch count, strides and bias,
/// so repeated problems skip the heuristic query.
pub struct Gemm {
    device: Device,
    policy: GemmPolicy,
}

impl Gemm {
    /// GEMM on `device` with the process-wide kernel compiler.
    pub fn new(device: &Device) -> Self {
        Self {
            device: device.clone(),
            policy: GemmPolicy::Auto,
        }
    }

    pub fn with_policy(mut self, policy: GemmPolicy) -> Self {
        self.policy = policy;
        self
    }

    pub fn policy(&self) -> GemmPolicy {
        self.policy
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Runs `problem` under the policy: the matrix instruction kernels for
    /// F16 and BF16 under `MatrixInstructionOrder`, the matrix-vector
    /// kernel for its class (`Auto`, `MatrixVectorOnly`, and one-row
    /// products under `MatrixVectorOrder`), the row-tiled kernel in its
    /// order for other products under `MatrixVectorOrder` (and
    /// `MatrixInstructionOrder` for other dtypes), otherwise hipBLASLt for F32, F16
    /// and BF16 (with `Auto` and `General`, the fallback kernel when
    /// hipBLASLt has no algorithm) and the fallback kernel for F64.
    pub(crate) fn run(
        &self,
        stream: &Stream,
        problem: &Problem<'_>,
    ) -> Result<(Completion, GemmPath)> {
        if self.policy.matrix_instruction(problem.dtype) {
            let (completion, order) = crate::wmma::launch(&self.device, stream, problem)?;
            return Ok((completion, GemmPath::MatrixInstruction { order }));
        }
        if problem.out != problem.dtype {
            return Err(accumulator_form_refused(problem.dtype, problem.out));
        }
        let row_order = matches!(
            self.policy,
            GemmPolicy::MatrixVectorOrder | GemmPolicy::MatrixInstructionOrder
        );
        if row_order && problem.m > 1 {
            let (completion, lanes) = crate::gemv::launch_rows(&self.device, stream, problem)?;
            return Ok((completion, GemmPath::MatrixVector { lanes }));
        }
        if self.policy.matrix_vector(problem.m, problem.n)? {
            let (completion, lanes) = crate::gemv::launch(&self.device, stream, problem)?;
            return Ok((completion, GemmPath::MatrixVector { lanes }));
        }
        let reason = match (self.policy, problem.dtype) {
            (GemmPolicy::FallbackOnly, _) => "fallback requested".to_owned(),
            (policy, DType::F64) => {
                let reason = "hipBLASLt has no F64 GEMM".to_owned();
                if policy == GemmPolicy::HipBlasLtOnly {
                    return Err(Error::InvalidArgument(reason));
                }
                reason
            }
            (policy, _) => match self.hipblaslt(stream, problem)? {
                BlasOutcome::Ran(completion) => return Ok((completion, GemmPath::HipBlasLt)),
                BlasOutcome::Unsupported(reason)
                    if matches!(policy, GemmPolicy::Auto | GemmPolicy::General) =>
                {
                    reason
                }
                BlasOutcome::Unsupported(reason) => {
                    return Err(Error::InvalidArgument(format!("hipBLASLt: {reason}")))
                }
            },
        };
        Ok((self.fallback(stream, problem)?, GemmPath::Fallback(reason)))
    }

    fn fallback(&self, stream: &Stream, problem: &Problem<'_>) -> Result<Completion> {
        let size = problem.dtype.size();
        let mut completion = Completion::ready();
        let mut first = 0;
        let bias = match problem.bias {
            Some((buffer, offset)) => Some((buffer, mul(offset, size, "bias offset")?)),
            None => None,
        };
        while first < problem.batch {
            let count = (problem.batch - first).min(FALLBACK_BATCH_LIMIT);
            let mut row = 0;
            while row < problem.m {
                let rows = (problem.m - row).min(FALLBACK_ROW_LIMIT);
                completion = launch_gemm_fallback(
                    &self.device,
                    stream,
                    FallbackGemm {
                        dtype: problem.dtype,
                        m: rows,
                        n: problem.n,
                        k: problem.k,
                        batch: count,
                        a: shifted(&problem.a, first, row, size)?,
                        b: shifted(&problem.b, first, 0, size)?,
                        c: shifted(&problem.c, first, row, size)?,
                        bias,
                        alpha: problem.alpha,
                        beta: problem.beta,
                    },
                )?;
                row += rows;
            }
            first += count;
        }
        Ok(completion)
    }

    fn plan_key(&self, problem: &Problem<'_>) -> std::result::Result<PlanKey, String> {
        let (m, n, k) = (problem.m, problem.n, problem.k);
        let (a, b, c) = (&problem.a, &problem.b, &problem.c);
        let unsupported = |what: &str| format!("{what} has no column-major form");
        // A' is B (k x n); B' is A (m x k); D is Cᵀ (n x m).
        let (tb, ldb) = stored(k, n, b.row, b.col).ok_or_else(|| unsupported("B"))?;
        let (ta, lda) = stored(m, k, a.row, a.col).ok_or_else(|| unsupported("A"))?;
        let ldc = match stored(m, n, c.row, c.col) {
            Some((false, ld)) => ld,
            _ => return Err("C has no unit column stride".into()),
        };
        let a_shape = if tb { [k, n, ldb] } else { [n, k, ldb] };
        let b_shape = if ta { [m, k, lda] } else { [k, m, lda] };
        if i32::try_from(problem.batch).is_err() {
            return Err(format!(
                "batch count {} exceeds hipBLASLt's i32 batch",
                problem.batch
            ));
        }
        let size = problem.dtype.size();
        let aligned = |buffer: &DeviceBuffer, offset: usize| {
            (buffer.device_ptr() as u128 + offset as u128 * size as u128).is_multiple_of(16)
        };
        // Every batch's matrix: the first and each batch stride.
        let operand_aligned = |operand: &Operand<'_>| {
            aligned(operand.buffer, operand.offset)
                && (problem.batch <= 1
                    || (operand.batch.unsigned_abs() as u128 * size as u128).is_multiple_of(16))
        };
        Ok(PlanKey {
            dtype: problem.dtype,
            transpose: [tb, ta],
            shapes: [a_shape, b_shape, [n, m, ldc]],
            batch: problem.batch,
            strides: [b.batch, a.batch, c.batch],
            bias: problem.bias.is_some(),
            aligned: [
                operand_aligned(b),
                operand_aligned(a),
                operand_aligned(c),
                problem
                    .bias
                    .is_none_or(|(buffer, offset)| aligned(buffer, offset)),
            ],
        })
    }

    fn hipblaslt(&self, stream: &Stream, problem: &Problem<'_>) -> Result<BlasOutcome> {
        let handle = match handle(stream)? {
            Ok(handle) => handle,
            Err(reason) => return Ok(BlasOutcome::Unsupported(reason)),
        };
        let key = match self.plan_key(problem) {
            Ok(key) => key,
            Err(reason) => return Ok(BlasOutcome::Unsupported(reason)),
        };
        let lt = sys::hipblaslt()?;
        self.device.activate()?;
        let guard = lock(&handle.raw);
        let raw_handle = *guard as sys::hipblasLtHandle_t;
        let cached = lock(&handle.plans).get(&key).cloned();
        let entry = match cached {
            Some(entry) => entry,
            None => {
                let entry = create_plan(lt, raw_handle, &key)?;
                let mut plans = lock(&handle.plans);
                if plans.len() >= PLAN_CACHE_ENTRIES {
                    plans.clear();
                }
                plans.insert(key, entry.clone());
                entry
            }
        };
        let plan = match entry {
            Ok(plan) => plan,
            Err(reason) => return Ok(BlasOutcome::Unsupported(reason)),
        };
        let size = problem.dtype.size();
        if let Some((buffer, offset)) = problem.bias {
            let address = (buffer.device_ptr() + offset * size) as u64;
            set_desc(
                lt,
                &plan.desc,
                sys::HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
                &address,
            )?;
        }
        let workspace_size = plan.heuristic.workspaceSize;
        let workspace = if workspace_size > 0 {
            Some(stream.allocate(workspace_size)?)
        } else {
            None
        };
        let mut tracked: Vec<(&dyn Tracked, Access)> = vec![
            (problem.a.buffer, Access::Read),
            (problem.b.buffer, Access::Read),
            (problem.c.buffer, Access::Write),
        ];
        if let Some((bias, _)) = problem.bias {
            tracked.push((bias, Access::Read));
        }
        if let Some(workspace) = &workspace {
            tracked.push((workspace, Access::Write));
        }
        let address = |operand: &Operand<'_>| operand.buffer.device_ptr() + operand.offset * size;
        let (alpha, beta) = (problem.alpha, problem.beta);
        let (completion, status) = stream.inner.submit(&tracked, |_, raw| {
            // SAFETY: the problem's invariants keep every addressed element
            // within its buffer and the plan describes exactly those
            // elements; the workspace holds `workspaceSize` bytes; every
            // buffer is kept alive by the recorded use. Host scalars are read
            // during the call, and the descriptor is only used under the
            // handle lock held here.
            Ok(unsafe {
                lt.hipblasLtMatmul(
                    raw_handle,
                    plan.desc.0,
                    (&alpha as *const f32).cast(),
                    address(&problem.b) as *const c_void,
                    plan.layouts[0].0,
                    address(&problem.a) as *const c_void,
                    plan.layouts[1].0,
                    (&beta as *const f32).cast(),
                    address(&problem.c) as *const c_void,
                    plan.layouts[2].0,
                    address(&problem.c) as *mut c_void,
                    plan.layouts[2].0,
                    &plan.heuristic.algo,
                    workspace
                        .as_ref()
                        .map_or(std::ptr::null_mut(), |w| w.device_ptr() as *mut c_void),
                    workspace_size,
                    raw,
                )
            })
        })?;
        drop(guard);
        if status == sys::HIPBLAS_STATUS_NOT_SUPPORTED {
            return Ok(BlasOutcome::Unsupported(format!(
                "hipblasLtMatmul returned HIPBLAS_STATUS_NOT_SUPPORTED for {key}"
            )));
        }
        blas_check(status, "hipblasLtMatmul")?;
        crate::profiling::record(|s| {
            s.products += 1;
            s.scratch(workspace_size);
        });
        Ok(BlasOutcome::Ran(completion))
    }
}
