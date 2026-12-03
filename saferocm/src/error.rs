use std::ffi::CStr;
use std::fmt;

use saferocm_sys as sys;

/// Result alias for this crate.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// A failure reported by ROCm or by this crate's checks.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Load(#[from] sys::LoadError),
    #[error("{call} failed: {name} ({code}): {message}")]
    Hip {
        call: &'static str,
        code: i32,
        name: String,
        message: String,
    },
    #[error("{call} failed: {message} ({code})")]
    HipRtc {
        call: &'static str,
        code: i32,
        message: String,
    },
    #[error("hipRTC could not compile `{kernel}` for {arch}: {log}")]
    Compile {
        kernel: String,
        arch: String,
        log: String,
    },
    #[error("{call} failed: {}", BlasStatus(*status))]
    HipBlasLt { call: &'static str, status: i32 },
    #[error("{what} of {requested} exceeds the device's limit of {limit}")]
    LaunchLimit {
        what: &'static str,
        requested: u64,
        limit: u64,
    },
    #[error("the device reports a wavefront of {0} lanes, not 32 or 64")]
    UnsupportedWavefront(u32),
    #[error("kernels run {kernel}-lane wavefronts, but the device reports {reported}")]
    WavefrontMismatch { reported: u32, kernel: u32 },
    #[error("size or offset overflow while computing {0}")]
    Overflow(&'static str),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("submitted work failed: {0}")]
    ExecutionFailed(String),
    /// A host wait saw no event of its stream complete within the wait bound.
    #[error(
        "no work on the stream completed in {waited_secs} s of waiting: the card may be \
         stalled, as observed on Radeon AI PRO R9700 cards while processes held more \
         than 8 SDMA copy queues on one (HSA_ENABLE_SDMA=0 in every process on the card \
         avoided that), or one operation ran longer than the bound; \
         SAFEROCM_WAIT_TIMEOUT_SECS sets the bound in seconds, 0 removes it"
    )]
    WaitTimedOut { waited_secs: u64 },
    #[error("objects belong to different devices ({0} and {1})")]
    DeviceMismatch(i32, i32),
    #[error("{op}: shapes {lhs:?} and {rhs:?} are incompatible")]
    ShapeMismatch {
        op: &'static str,
        lhs: Vec<usize>,
        rhs: Vec<usize>,
    },
    #[error("{op}: expected dtype {expected}, found {found}")]
    DTypeMismatch {
        op: &'static str,
        expected: crate::DType,
        found: crate::DType,
    },
    #[error("{op} does not support dtype {dtype}")]
    UnsupportedDType {
        op: &'static str,
        dtype: crate::DType,
    },
    #[error("{op}: {reason}")]
    Layout { op: &'static str, reason: String },
    /// A device index check reported the [`crate::array::IndexStatus`] flags.
    #[error("index check failed with status flags {flags:#x}")]
    IndexCheck { flags: u32 },
    #[error("kernel cache I/O at {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
}

impl Error {
    /// The HIP error code if this is a HIP runtime error.
    pub fn hip_code(&self) -> Option<i32> {
        match self {
            Self::Hip { code, .. } => Some(*code),
            _ => None,
        }
    }

    /// Whether this error is HIP's "no device" condition.
    pub fn is_no_device(&self) -> bool {
        self.hip_code() == Some(sys::hipErrorNoDevice as i32)
    }

    /// Whether this error is a device out-of-memory condition (HIP's, or a
    /// hipBLASLt allocation failure).
    pub fn is_out_of_memory(&self) -> bool {
        match self {
            Self::HipBlasLt { status, .. } => *status == sys::HIPBLAS_STATUS_ALLOC_FAILED as i32,
            _ => self.hip_code() == Some(sys::hipErrorOutOfMemory as i32),
        }
    }
}

/// Formats a hipBLASLt status with its symbolic name.
struct BlasStatus(i32);

impl fmt::Display for BlasStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self.0 as u32 {
            sys::HIPBLAS_STATUS_SUCCESS => "HIPBLAS_STATUS_SUCCESS",
            sys::HIPBLAS_STATUS_NOT_INITIALIZED => "HIPBLAS_STATUS_NOT_INITIALIZED",
            sys::HIPBLAS_STATUS_ALLOC_FAILED => "HIPBLAS_STATUS_ALLOC_FAILED",
            sys::HIPBLAS_STATUS_INVALID_VALUE => "HIPBLAS_STATUS_INVALID_VALUE",
            sys::HIPBLAS_STATUS_MAPPING_ERROR => "HIPBLAS_STATUS_MAPPING_ERROR",
            sys::HIPBLAS_STATUS_EXECUTION_FAILED => "HIPBLAS_STATUS_EXECUTION_FAILED",
            sys::HIPBLAS_STATUS_INTERNAL_ERROR => "HIPBLAS_STATUS_INTERNAL_ERROR",
            sys::HIPBLAS_STATUS_NOT_SUPPORTED => "HIPBLAS_STATUS_NOT_SUPPORTED",
            sys::HIPBLAS_STATUS_ARCH_MISMATCH => "HIPBLAS_STATUS_ARCH_MISMATCH",
            sys::HIPBLAS_STATUS_HANDLE_IS_NULLPTR => "HIPBLAS_STATUS_HANDLE_IS_NULLPTR",
            sys::HIPBLAS_STATUS_INVALID_ENUM => "HIPBLAS_STATUS_INVALID_ENUM",
            sys::HIPBLAS_STATUS_UNKNOWN => "HIPBLAS_STATUS_UNKNOWN",
            _ => "unrecognized hipBLAS status",
        };
        write!(f, "{name} ({})", self.0)
    }
}

/// Copies a C string owned by a ROCm library.
///
/// # Safety
/// `ptr` must be null or point to a NUL-terminated string that outlives the
/// call.
pub(crate) unsafe fn c_string(ptr: *const std::os::raw::c_char) -> String {
    if ptr.is_null() {
        String::new()
    } else {
        // SAFETY: guaranteed by the caller.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }
}

/// Converts a HIP status into a result, naming the failing call.
pub(crate) fn hip_check(code: sys::hipError_t, call: &'static str) -> Result<()> {
    if code == sys::hipSuccess {
        return Ok(());
    }
    let (name, message) = match sys::hip() {
        // SAFETY: both functions return static strings for any code.
        Ok(hip) => unsafe {
            (
                c_string(hip.hipGetErrorName(code)),
                c_string(hip.hipGetErrorString(code)),
            )
        },
        Err(_) => (String::new(), String::new()),
    };
    Err(Error::Hip {
        call,
        code: code as i32,
        name,
        message,
    })
}

pub(crate) fn hiprtc_check(code: sys::hiprtcResult, call: &'static str) -> Result<()> {
    if code == sys::HIPRTC_SUCCESS {
        return Ok(());
    }
    let message = match sys::hiprtc() {
        // SAFETY: returns a static string for any code.
        Ok(rtc) => unsafe { c_string(rtc.hiprtcGetErrorString(code)) },
        Err(_) => String::new(),
    };
    Err(Error::HipRtc {
        call,
        code: code as i32,
        message,
    })
}

pub(crate) fn blas_check(status: sys::hipblasStatus_t, call: &'static str) -> Result<()> {
    if status == sys::HIPBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(Error::HipBlasLt {
            call,
            status: status as i32,
        })
    }
}

/// Checked arithmetic for sizes and offsets.
pub(crate) fn mul(a: usize, b: usize, what: &'static str) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow(what))
}

pub(crate) fn add(a: usize, b: usize, what: &'static str) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow(what))
}
