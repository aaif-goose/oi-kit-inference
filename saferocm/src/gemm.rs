//! Row-major batched GEMM through hipBLASLt with a hipRTC fallback kernel.
//!
//! hipBLASLt is column-major. A row-major `C = op(A) op(B)` is the
//! column-major `Cᵀ = op(B)ᵀ op(A)ᵀ`, and a row-major matrix read as
//! column-major is its transpose, so the operands are passed swapped with
//! unchanged transpose flags and swapped extents.

use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use crate::completion::Completion;

use saferocm_sys as sys;

use crate::device::Device;
use crate::dtype::DType;
use crate::error::{blas_check, mul, Error, Result};
use crate::kernel::{check_extent, KernelCompiler};
use crate::kernels::{launch_gemm_fallback, FallbackGemm};
use crate::memory::{DeviceBuffer, Tracked};
use crate::stream::Stream;
use crate::sync::lock;

/// Workspace limit offered to the hipBLASLt heuristic.
pub const DEFAULT_WORKSPACE_LIMIT: usize = 32 << 20;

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

/// Which implementations [`Gemm::matmul`] may use.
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

/// A hipBLASLt handle for one device. Calls through it are serialized.
pub(crate) struct BlasHandle {
    ordinal: i32,
    raw: Mutex<usize>,
}

impl Drop for BlasHandle {
    fn drop(&mut self) {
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
    Layout,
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
    rows: usize,
    cols: usize,
    ld: usize,
    batch: i32,
    stride: i64,
) -> Result<Layout> {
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
    let layout = Layout(raw);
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

/// Why hipBLASLt could not run a problem, distinguishing "no algorithm" from
/// genuine errors.
enum BlasOutcome {
    Ran(Completion),
    Unsupported(String),
}

/// GEMM on one device.
pub struct Gemm {
    device: Device,
    compiler: Arc<KernelCompiler>,
    policy: GemmPolicy,
    workspace_limit: usize,
}

impl Gemm {
    /// GEMM on `device` with the process-wide kernel compiler.
    pub fn new(device: &Device) -> Self {
        Self::with_compiler(device, KernelCompiler::global())
    }

    pub fn with_compiler(device: &Device, compiler: Arc<KernelCompiler>) -> Self {
        Self {
            device: device.clone(),
            compiler,
            policy: GemmPolicy::Auto,
            workspace_limit: DEFAULT_WORKSPACE_LIMIT,
        }
    }

    pub fn with_policy(mut self, policy: GemmPolicy) -> Self {
        self.policy = policy;
        self
    }

    pub fn with_workspace_limit(mut self, bytes: usize) -> Self {
        self.workspace_limit = bytes;
        self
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
        let reason = match self.policy {
            GemmPolicy::FallbackOnly => "fallback requested".to_owned(),
            policy => match self.hipblaslt(stream, spec, strides, a, b, c) {
                Ok(BlasOutcome::Ran(completion)) => return Ok((completion, GemmPath::HipBlasLt)),
                Ok(BlasOutcome::Unsupported(reason)) if policy == GemmPolicy::Auto => reason,
                Ok(BlasOutcome::Unsupported(reason)) => {
                    return Err(Error::InvalidArgument(format!("hipBLASLt: {reason}")))
                }
                Err(error) => return Err(error),
            },
        };
        let to_i64 =
            |value: usize| i64::try_from(value).map_err(|_| Error::Overflow("GEMM stride"));
        let (m, n, k) = (to_i64(spec.m)?, to_i64(spec.n)?, to_i64(spec.k)?);
        let a_layout = if spec.transpose_a { [1, m] } else { [k, 1] };
        let b_layout = if spec.transpose_b { [1, k] } else { [n, 1] };
        let completion = launch_gemm_fallback(
            &self.device,
            stream,
            &self.compiler,
            FallbackGemm {
                dtype: spec.dtype,
                m: spec.m,
                n: spec.n,
                k: spec.k,
                batch: spec.batch,
                a: (a, [a_layout[0], a_layout[1], to_i64(strides[0])?]),
                b: (b, [b_layout[0], b_layout[1], to_i64(strides[1])?]),
                c: (c, to_i64(strides[2])?),
                alpha: spec.alpha,
                beta: spec.beta,
            },
        )?;
        Ok((completion, GemmPath::Fallback(reason)))
    }

    fn hipblaslt(
        &self,
        stream: &Stream,
        spec: &MatmulSpec,
        strides: [usize; 3],
        a: &DeviceBuffer,
        b: &DeviceBuffer,
        c: &DeviceBuffer,
    ) -> Result<BlasOutcome> {
        let handle = match handle(&self.device) {
            Ok(handle) => handle,
            Err(reason) => return Ok(BlasOutcome::Unsupported(reason)),
        };
        let lt = sys::hipblaslt()?;
        self.device.activate()?;
        let batch = i32::try_from(spec.batch).map_err(|_| Error::Overflow("GEMM batch"))?;
        let stride =
            |value: usize| i64::try_from(value).map_err(|_| Error::Overflow("GEMM stride"));
        let op = |transpose: bool| {
            if transpose {
                sys::HIPBLAS_OP_T as i32
            } else {
                sys::HIPBLAS_OP_N as i32
            }
        };

        // Column-major problem: m' = n, n' = m; A' is the row-major B and B'
        // is the row-major A. Layouts describe the stored matrices.
        let (a_rows, a_cols) = if spec.transpose_b {
            (spec.k, spec.n)
        } else {
            (spec.n, spec.k)
        };
        let (b_rows, b_cols) = if spec.transpose_a {
            (spec.m, spec.k)
        } else {
            (spec.k, spec.m)
        };
        let a_layout = layout(
            lt,
            spec.dtype,
            a_rows,
            a_cols,
            a_rows,
            batch,
            stride(strides[1])?,
        )?;
        let b_layout = layout(
            lt,
            spec.dtype,
            b_rows,
            b_cols,
            b_rows,
            batch,
            stride(strides[0])?,
        )?;
        let c_layout = layout(
            lt,
            spec.dtype,
            spec.n,
            spec.m,
            spec.n,
            batch,
            stride(strides[2])?,
        )?;

        let mut raw = std::ptr::null_mut();
        // SAFETY: valid out-pointer.
        blas_check(
            unsafe {
                lt.hipblasLtMatmulDescCreate(&mut raw, sys::HIPBLAS_COMPUTE_32F, sys::HIP_R_32F)
            },
            "hipblasLtMatmulDescCreate",
        )?;
        let desc = Desc(raw);
        let (op_a, op_b) = (op(spec.transpose_b), op(spec.transpose_a));
        for (attribute, value) in [
            (sys::HIPBLASLT_MATMUL_DESC_TRANSA, &op_a),
            (sys::HIPBLASLT_MATMUL_DESC_TRANSB, &op_b),
        ] {
            let (ptr, size) = bytes_of(value);
            // SAFETY: the attribute takes a 32-bit `hipblasOperation_t`.
            blas_check(
                unsafe { lt.hipblasLtMatmulDescSetAttribute(desc.0, attribute, ptr, size) },
                "hipblasLtMatmulDescSetAttribute",
            )?;
        }

        let mut raw = std::ptr::null_mut();
        // SAFETY: valid out-pointer.
        blas_check(
            unsafe { lt.hipblasLtMatmulPreferenceCreate(&mut raw) },
            "hipblasLtMatmulPreferenceCreate",
        )?;
        let preference = Preference(raw);
        let limit = self.workspace_limit as u64;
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

        let guard = lock(&handle.raw);
        let raw_handle = *guard as sys::hipblasLtHandle_t;
        let mut heuristic = sys::hipblasLtMatmulHeuristicResult_t::default();
        let mut returned = 0;
        // SAFETY: live descriptors and handle; one result slot.
        let status = unsafe {
            lt.hipblasLtMatmulAlgoGetHeuristic(
                raw_handle,
                desc.0,
                a_layout.0,
                b_layout.0,
                c_layout.0,
                c_layout.0,
                preference.0,
                1,
                &mut heuristic,
                &mut returned,
            )
        };
        if status == sys::HIPBLAS_STATUS_NOT_SUPPORTED || (status == 0 && returned == 0) {
            return Ok(BlasOutcome::Unsupported(format!(
                "no hipBLASLt algorithm ({})",
                Error::HipBlasLt {
                    call: "hipblasLtMatmulAlgoGetHeuristic",
                    status: status as i32
                }
            )));
        }
        blas_check(status, "hipblasLtMatmulAlgoGetHeuristic")?;

        let workspace = if heuristic.workspaceSize > 0 {
            Some(self.device.allocate(heuristic.workspaceSize)?)
        } else {
            None
        };
        let (alpha, beta) = (spec.alpha, spec.beta);
        let mut tracked: Vec<&dyn Tracked> = vec![a, b, c];
        if let Some(workspace) = &workspace {
            tracked.push(workspace);
        }
        let (completion, status) = stream.inner.submit(&tracked, |_, raw| {
            // SAFETY: operand extents were validated against their buffers,
            // the workspace holds `workspaceSize` bytes, and every buffer is
            // kept alive by the recorded use. Host scalars are read during
            // the call.
            Ok(unsafe {
                lt.hipblasLtMatmul(
                    raw_handle,
                    desc.0,
                    (&alpha as *const f32).cast(),
                    b.device_ptr() as *const c_void,
                    a_layout.0,
                    a.device_ptr() as *const c_void,
                    b_layout.0,
                    (&beta as *const f32).cast(),
                    c.device_ptr() as *const c_void,
                    c_layout.0,
                    c.device_ptr() as *mut c_void,
                    c_layout.0,
                    &heuristic.algo,
                    workspace
                        .as_ref()
                        .map_or(std::ptr::null_mut(), |w| w.device_ptr() as *mut c_void),
                    heuristic.workspaceSize,
                    raw,
                )
            })
        })?;
        drop(guard);
        if status == sys::HIPBLAS_STATUS_NOT_SUPPORTED {
            return Ok(BlasOutcome::Unsupported(
                "hipblasLtMatmul returned HIPBLAS_STATUS_NOT_SUPPORTED".into(),
            ));
        }
        blas_check(status, "hipblasLtMatmul")?;
        Ok(BlasOutcome::Ran(completion))
    }
}
