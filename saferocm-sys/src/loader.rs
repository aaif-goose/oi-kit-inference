use std::ffi::OsString;
use std::fmt;
use std::path::{Path, PathBuf};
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

/// Candidate paths in search order.
///
/// For every library other than the HIP runtime, the first candidate is the
/// directory the HIP runtime was loaded from, so hipRTC and hipBLASLt come
/// from the same ROCm installation as HIP whenever it provides them.
/// The remaining candidates are `$ROCM_PATH/lib`, `$ROCM_PATH/lib64`,
/// `$HIP_PATH/lib`, `$HIP_PATH/lib64`, then the bare soname for the default
/// dynamic-loader search.
fn candidates(library: NativeLibrary) -> Vec<OsString> {
    let mut paths: Vec<OsString> = Vec::new();
    if library != NativeLibrary::Hip {
        if let Some(dir) = hip()
            .ok()
            .and_then(|hip| loaded_dir(NativeLibrary::Hip, &hip.path))
        {
            let path = dir.join(library.soname());
            if path.exists() {
                paths.push(path.into_os_string());
            }
        }
    }
    for variable in ["ROCM_PATH", "HIP_PATH"] {
        if let Some(root) = std::env::var_os(variable).filter(|root| !root.is_empty()) {
            for dir in ["lib", "lib64"] {
                let path = PathBuf::from(&root).join(dir).join(library.soname());
                if path.exists() && !paths.contains(&path.clone().into_os_string()) {
                    paths.push(path.into_os_string());
                }
            }
        }
    }
    paths.push(library.soname().into());
    paths
}

/// The directory a library was loaded from. A library opened by its bare
/// soname is located through the process's memory map.
fn loaded_dir(library: NativeLibrary, path: &str) -> Option<PathBuf> {
    let path = Path::new(path);
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        return Some(parent.to_path_buf());
    }
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    let suffix = format!("/{}", library.soname());
    maps.lines()
        .filter_map(|line| line.split_whitespace().nth(5))
        .find(|mapped| mapped.ends_with(&suffix))
        .and_then(|mapped| Path::new(mapped).parent().map(Path::to_path_buf))
}

/// Opens the first candidate that loads and provides every symbol. A
/// candidate that opens but lacks a symbol is recorded and the search
/// continues; if no candidate succeeds, the first missing-symbol failure is
/// reported, otherwise every failed attempt.
fn open<T>(
    library: NativeLibrary,
    bind: impl Fn(libloading::Library) -> Result<T, libloading::Error>,
) -> Result<LoadedLibrary<T>, LoadError> {
    let mut attempts = Vec::new();
    let mut missing = None;
    for candidate in candidates(library) {
        let display = candidate.to_string_lossy().into_owned();
        // SAFETY: opening a ROCm library runs its initializers, which the
        // ROCm libraries permit from any thread.
        match unsafe { libloading::Library::new(&candidate) } {
            Ok(handle) => match bind(handle) {
                Ok(api) => {
                    return Ok(LoadedLibrary { api, path: display });
                }
                Err(error) => {
                    let message = error.to_string();
                    attempts.push((display.clone(), message.clone()));
                    missing.get_or_insert(LoadError::MissingSymbol {
                        library,
                        path: display,
                        message,
                    });
                }
            },
            Err(error) => attempts.push((display, error.to_string())),
        }
    }
    Err(missing.unwrap_or(LoadError::NotFound { library, attempts }))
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
