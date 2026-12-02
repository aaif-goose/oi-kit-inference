use std::ffi::OsString;
use std::fmt;
use std::path::PathBuf;
use std::sync::OnceLock;

use crate::{Hip, HipBlasLt, HipRtc};

/// A ROCm library this crate can load.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NativeLibrary {
    Hip,
    HipRtc,
    HipBlasLt,
}

impl NativeLibrary {
    /// The shared-object name opened for this library.
    pub const fn soname(self) -> &'static str {
        match self {
            Self::Hip => "libamdhip64.so.7",
            Self::HipRtc => "libhiprtc.so.7",
            Self::HipBlasLt => "libhipblaslt.so.1",
        }
    }
}

impl fmt::Display for NativeLibrary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.soname())
    }
}

/// Failure to open a ROCm library or to resolve one of its symbols.
#[derive(Clone, Debug)]
pub enum LoadError {
    /// No candidate path could be opened. Each attempt is listed with the
    /// loader's message.
    NotFound {
        library: NativeLibrary,
        attempts: Vec<(String, String)>,
    },
    /// The library opened but lacks an allowlisted symbol, typically because
    /// it predates the minimum supported ROCm release.
    MissingSymbol {
        library: NativeLibrary,
        path: String,
        message: String,
    },
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound { library, attempts } => {
                write!(f, "could not load {library}")?;
                for (path, message) in attempts {
                    write!(f, "; {path}: {message}")?;
                }
                Ok(())
            }
            Self::MissingSymbol {
                library,
                path,
                message,
            } => write!(f, "{library} at {path} lacks a required symbol: {message}"),
        }
    }
}

impl std::error::Error for LoadError {}

/// A loaded library together with the path it was opened from.
#[derive(Debug)]
pub struct LoadedLibrary<T> {
    pub api: T,
    pub path: String,
}

impl<T> std::ops::Deref for LoadedLibrary<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.api
    }
}

/// Candidate paths in search order: `$ROCM_PATH/lib`, `$ROCM_PATH/lib64`,
/// `$HIP_PATH/lib`, `$HIP_PATH/lib64`, then the bare soname for the default
/// dynamic-loader search.
fn candidates(library: NativeLibrary) -> Vec<OsString> {
    let mut paths = Vec::new();
    for variable in ["ROCM_PATH", "HIP_PATH"] {
        if let Some(root) = std::env::var_os(variable).filter(|root| !root.is_empty()) {
            for dir in ["lib", "lib64"] {
                let path = PathBuf::from(&root).join(dir).join(library.soname());
                if path.exists() {
                    paths.push(path.into_os_string());
                }
            }
        }
    }
    paths.push(library.soname().into());
    paths
}

fn open<T>(
    library: NativeLibrary,
    bind: impl Fn(libloading::Library) -> Result<T, libloading::Error>,
) -> Result<LoadedLibrary<T>, LoadError> {
    let mut attempts = Vec::new();
    for candidate in candidates(library) {
        let display = candidate.to_string_lossy().into_owned();
        // SAFETY: opening a ROCm library runs its initializers, which the
        // ROCm libraries permit from any thread.
        match unsafe { libloading::Library::new(&candidate) } {
            Ok(handle) => {
                return bind(handle)
                    .map(|api| LoadedLibrary {
                        api,
                        path: display.clone(),
                    })
                    .map_err(|error| LoadError::MissingSymbol {
                        library,
                        path: display,
                        message: error.to_string(),
                    });
            }
            Err(error) => attempts.push((display, error.to_string())),
        }
    }
    Err(LoadError::NotFound { library, attempts })
}

macro_rules! loader {
    ($(#[$doc:meta])* $name:ident, $ty:ty, $library:expr) => {
        $(#[$doc])*
        pub fn $name() -> Result<&'static LoadedLibrary<$ty>, LoadError> {
            static CELL: OnceLock<Result<LoadedLibrary<$ty>, LoadError>> = OnceLock::new();
            CELL.get_or_init(|| {
                // SAFETY: the generated signatures match the ROCm headers the
                // bindings were generated from; every symbol is resolved here
                // and the library stays loaded for the life of the process.
                open($library, |handle| unsafe { <$ty>::from_library(handle) })
            })
            .as_ref()
            .map_err(Clone::clone)
        }
    };
}

loader!(
    /// The HIP runtime, loaded once per process.
    hip,
    Hip,
    NativeLibrary::Hip
);
loader!(
    /// hipRTC, loaded once per process.
    hiprtc,
    HipRtc,
    NativeLibrary::HipRtc
);
loader!(
    /// hipBLASLt, loaded once per process.
    hipblaslt,
    HipBlasLt,
    NativeLibrary::HipBlasLt
);
