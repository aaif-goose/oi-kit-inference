//! Raw, runtime-loaded bindings for the AMD ROCm HIP runtime, hipRTC and
//! hipBLASLt.
//!
//! Nothing links against ROCm at build time. Each native library is opened on
//! first use by [`hip`], [`hiprtc`] or [`hipblaslt`], independently of the
//! others, and every allowlisted symbol is resolved when the library is
//! opened. A missing library or symbol is reported as a [`LoadError`].
//!
//! Applications should use `saferocm` instead of this crate.

#![allow(
    non_upper_case_globals,
    non_camel_case_types,
    non_snake_case,
    dead_code,
    clippy::all
)]

#[cfg(not(feature = "generate-bindings"))]
mod generated {
    pub mod types {
        include!("bindings/types.rs");
    }
    pub mod hip {
        use super::types::*;
        include!("bindings/hip.rs");
    }
    pub mod hiprtc {
        use super::types::*;
        include!("bindings/hiprtc.rs");
    }
    pub mod hipblaslt {
        use super::types::*;
        include!("bindings/hipblaslt.rs");
    }
}

#[cfg(feature = "generate-bindings")]
mod generated {
    pub mod types {
        include!(concat!(env!("OUT_DIR"), "/types.rs"));
    }
    pub mod hip {
        use super::types::*;
        include!(concat!(env!("OUT_DIR"), "/hip.rs"));
    }
    pub mod hiprtc {
        use super::types::*;
        include!(concat!(env!("OUT_DIR"), "/hiprtc.rs"));
    }
    pub mod hipblaslt {
        use super::types::*;
        include!(concat!(env!("OUT_DIR"), "/hipblaslt.rs"));
    }
}

mod loader;

pub use generated::hip::Hip;
pub use generated::hipblaslt::HipBlasLt;
pub use generated::hiprtc::HipRtc;
pub use generated::types::*;
pub use loader::{hip, hipblaslt, hiprtc, LoadError, LoadedLibrary, NativeLibrary};
