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

use crate::device::Device;
use crate::dtype::DType;
use crate::error::{blas_check, mul, Error, Result};
use crate::kernel::check_extent;
use crate::kernels::{launch_gemm_fallback, FallbackGemm};
use crate::memory::{DeviceBuffer, Tracked};
use crate::stream::Stream;
use crate::sync::lock;

/// Workspace limit offered to the hipBLASLt heuristic.
const WORKSPACE_LIMIT: usize = 32 << 20;

/// Plans cached per device before the cache is cleared.
const PLAN_CACHE_ENTRIES: usize = 4096;

/// A row-major batched matrix product `C = alpha * op(A) * op(B) + beta * C`
/// with `float` accumulation for the dtypes in [`DType::GEMM`]. `op(A)` is `m x k`, `op(B)` is `k x n` and `C`
/// is `m x n`, all densely packed within each batch. A transposed operand is
/// stored as its transpose (`k x m` for A, `n x k` for B). All operands
/// share `dtype`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatmulSpec {
    pub dtype: DType,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub batch: usize,
    pub transpose_a: bool,
    pub transpose_b: bool,
    /// Element distance between batches; `None` means densely packed.
    pub stride_a: Option<usize>,
    pub stride_b: Option<usize>,
    pub stride_c: Option<usize>,
    pub alpha: f32,
    pub beta: f32,
}

impl MatmulSpec {
    /// `C = A * B` for one batch of untransposed operands.
    pub fn new(dtype: DType, m: usize, n: usize, k: usize) -> Self {
        Self {
            dtype,
            m,
            n,
            k,
            batch: 1,
            transpose_a: false,
            transpose_b: false,
            stride_a: None,
            stride_b: None,
            stride_c: None,
            alpha: 1.0,
            beta: 0.0,
        }
    }

    fn strides(&self) -> Result<[usize; 3]> {
        Ok([
            self.stride_a
                .map_or_else(|| mul(self.m, self.k, "A batch stride"), Ok)?,
            self.stride_b
                .map_or_else(|| mul(self.k, self.n, "B batch stride"), Ok)?,
            self.stride_c
                .map_or_else(|| mul(self.m, self.n, "C batch stride"), Ok)?,
        ])
    }

    fn validate(&self, a: &DeviceBuffer, b: &DeviceBuffer, c: &DeviceBuffer) -> Result<[usize; 3]> {
        data_type(self.dtype)?;
        if self.m == 0 || self.n == 0 || self.k == 0 || self.batch == 0 {
            return Err(Error::InvalidArgument(
                "GEMM extents must be positive".into(),
            ));
        }
        let strides = self.strides()?;
        let last = self.batch - 1;
        let size = self.dtype.size();
        for (buffer, stride, rows, cols) in [
            (a, strides[0], self.m, self.k),
            (b, strides[1], self.k, self.n),
            (c, strides[2], self.m, self.n),
        ] {
            let offset = mul(last, stride, "batch offset")?;
            check_extent(
                buffer.len(),
                offset,
                mul(rows, cols, "matrix elements")?,
                size,
            )?;
        }
        Ok(strides)
    }
}

/// Which implementation ran a GEMM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GemmPath {
    HipBlasLt,
    /// The fallback kernel, with the reason hipBLASLt was not used.
    Fallback(String),
}

/// Which implementations [`Gemm`] may use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GemmPolicy {
    /// hipBLASLt, falling back to the kernel when it has no algorithm.
    #[default]
    Auto,
    /// Only hipBLASLt; its failures are returned.
    HipBlasLtOnly,
    /// Only the fallback kernel.
    FallbackOnly,
}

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
/// `m`, `n`, `k` and `batch` are positive, that `C` addresses each element
/// once and overlaps neither `A`, `B` nor the bias, and that the batch
/// strides are non-negative. hipBLASLt runs the problem only when `A` and
/// `B` each have a [`stored`] form and `C` has unit column stride and a row
/// stride of at least `n`; the fallback kernel accepts any strides. `bias`
/// holds `n` contiguous elements added to every row.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Problem<'a> {
    pub dtype: DType,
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
}

impl std::fmt::Display for PlanKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let op = |t: bool| if t { 'T' } else { 'N' };
        let [a, b, d] = self.shapes;
        write!(
            f,
            "{} D={}x{} ld{} = {}(A' {}x{} ld{}) {}(B' {}x{} ld{}) batch {} strides {:?}{}",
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
// thread; they are only read or modified while the device's handle lock is
// held.
unsafe impl Send for Plan {}
// SAFETY: as above.
unsafe impl Sync for Plan {}

/// A cached plan, or the reason hipBLASLt cannot run the problem.
type PlanEntry = std::result::Result<Arc<Plan>, String>;

/// A hipBLASLt handle for one device with its plan cache. Calls through it
/// are serialized.
pub(crate) struct BlasHandle {
    ordinal: i32,
    raw: Mutex<usize>,
    plans: Mutex<HashMap<PlanKey, PlanEntry>>,
}

impl Drop for BlasHandle {
    fn drop(&mut self) {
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

fn handle(device: &Device) -> std::result::Result<&BlasHandle, String> {
    device
        .inner
        .blas
        .get_or_init(|| {
            let create = || -> Result<BlasHandle> {
                let lt = sys::hipblaslt()?;
                device.activate()?;
                let mut raw = std::ptr::null_mut();
                // SAFETY: valid out-pointer with the device selected.
                blas_check(unsafe { lt.hipblasLtCreate(&mut raw) }, "hipblasLtCreate")?;
                Ok(BlasHandle {
                    ordinal: device.ordinal(),
                    raw: Mutex::new(raw as usize),
                    plans: Mutex::new(HashMap::new()),
                })
            };
            create().map_err(|error| error.to_string())
        })
        .as_ref()
        .map_err(Clone::clone)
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
const FALLBACK_BATCH_LIMIT: usize = 65_535;

/// The fallback kernel covers at most this many rows per launch (65,535
/// tiles of 16 in the grid's y extent).
const FALLBACK_ROW_LIMIT: usize = 65_535 * 16;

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

    /// The hipBLASLt library version, if hipBLASLt is usable on this device.
    pub fn hipblaslt_version(&self) -> Result<i32> {
        let handle = handle(&self.device).map_err(Error::InvalidArgument)?;
        let lt = sys::hipblaslt()?;
        let raw = lock(&handle.raw);
        let mut version = 0;
        // SAFETY: live handle and valid out-pointer.
        blas_check(
            unsafe { lt.hipblasLtGetVersion(*raw as sys::hipblasLtHandle_t, &mut version) },
            "hipblasLtGetVersion",
        )?;
        Ok(version)
    }

    /// Submits `C = alpha * op(A) * op(B) + beta * C` on `stream`.
    pub fn matmul(
        &self,
        stream: &Stream,
        spec: &MatmulSpec,
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        c: &DeviceBuffer,
    ) -> Result<(Completion, GemmPath)> {
        for buffer in [a, b, c] {
            self.device.same_as(buffer.device())?;
        }
        self.device.same_as(stream.device())?;
        let strides = spec.validate(a, b, c)?;
        let to_i64 =
            |value: usize| i64::try_from(value).map_err(|_| Error::Overflow("GEMM stride"));
        let (m, n, k) = (to_i64(spec.m)?, to_i64(spec.n)?, to_i64(spec.k)?);
        let [a_row, a_col] = if spec.transpose_a { [1, m] } else { [k, 1] };
        let [b_row, b_col] = if spec.transpose_b { [1, k] } else { [n, 1] };
        let operand = |buffer, row, col, batch| Operand {
            buffer,
            offset: 0,
            row,
            col,
            batch,
        };
        let problem = Problem {
            dtype: spec.dtype,
            m: spec.m,
            n: spec.n,
            k: spec.k,
            batch: spec.batch,
            a: operand(a, a_row, a_col, to_i64(strides[0])?),
            b: operand(b, b_row, b_col, to_i64(strides[1])?),
            c: operand(c, n, 1, to_i64(strides[2])?),
            alpha: spec.alpha,
            beta: spec.beta,
            bias: None,
        };
        self.run(stream, &problem)
    }

    /// Runs `problem` under the policy: hipBLASLt for F32, F16 and BF16
    /// (with `Auto`, the fallback kernel when hipBLASLt has no algorithm),
    /// the fallback kernel for F64.
    pub(crate) fn run(
        &self,
        stream: &Stream,
        problem: &Problem<'_>,
    ) -> Result<(Completion, GemmPath)> {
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
                BlasOutcome::Unsupported(reason) if policy == GemmPolicy::Auto => reason,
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
        Ok(PlanKey {
            dtype: problem.dtype,
            transpose: [tb, ta],
            shapes: [a_shape, b_shape, [n, m, ldc]],
            batch: problem.batch,
            strides: [b.batch, a.batch, c.batch],
            bias: problem.bias.is_some(),
        })
    }

    fn hipblaslt(&self, stream: &Stream, problem: &Problem<'_>) -> Result<BlasOutcome> {
        let handle = match handle(&self.device) {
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
            Some(self.device.allocate(workspace_size)?)
        } else {
            None
        };
        let mut tracked: Vec<&dyn Tracked> =
            vec![problem.a.buffer, problem.b.buffer, problem.c.buffer];
        if let Some((bias, _)) = problem.bias {
            tracked.push(bias);
        }
        if let Some(workspace) = &workspace {
            tracked.push(workspace);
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
        Ok(BlasOutcome::Ran(completion))
    }
}
