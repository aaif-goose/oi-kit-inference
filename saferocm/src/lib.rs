//! Safe runtime layer over AMD ROCm: library loading and version probing,
//! devices, streams and events, device and pinned memory with deferred
//! retirement, runtime-compiled kernels, GEMM, and strided arrays with
//! elementwise operators, matrix products and convolutions.
//!
//! Every operation enqueues on a [`Stream`] and returns a [`Completion`]
//! for its position on the stream's timeline. Every object carries its [`Device`] and selects it for the
//! calling thread before touching native state.

pub mod array;
mod completion;
mod device;
mod dtype;
mod error;
mod gemm;
mod gemv;
mod kernel;
pub mod kernels;
mod memory;
pub mod profiling;
mod staging;
mod stream;
mod sync;
mod teardown;
mod timeline;
mod wmma;

pub use array::{Array, BinaryOp, Layout, Scalar, UnaryOp};
pub use completion::Completion;
pub use device::{
    device_count, device_info, versions, Device, DeviceInfo, LaunchLimits, MatrixOrder, MemoryInfo,
    RuntimeVersions,
};
pub use dtype::{DType, Element, DEVICE_PRELUDE};
pub use error::{Error, Result};
#[cfg(feature = "fault-injection")]
pub use gemm::fail_next_handle_creations;
pub use gemm::{Gemm, GemmPath, GemmPolicy, HIPBLASLT_HANDLE_BYTES};
pub use kernel::{
    default_cache_dir, target_arch, CacheOutcome, CodeObject, Function, KernelArgs, KernelCompiler,
    KernelSource, KernelTemplate, KernelValue, LaunchConfig, TemplateArg,
    MAX_KERNEL_ARGUMENT_BYTES,
};
pub use memory::{size_class, AllocatorPolicy, DeviceBuffer, MemoryStats, PinnedBuffer, Pod};
pub use saferocm_sys as sys;
pub use stream::{EventStats, Stream};
