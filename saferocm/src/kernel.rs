//! Runtime kernel compilation, caching, loading and launching.
//!
//! Kernel sources are compiled by hipRTC for one target architecture.
//! hipRTC offers no C++ standard library, so sources must be
//! self-contained: hipRTC also provides neither `hip/hip_fp16.h` nor
//! `hip/hip_bf16.h`, so half types use the compiler's `_Float16` and
//! bfloat16 is handled as raw bits. Code objects are cached in memory
//! and on disk under a key that hashes the source, entry point, compile
//! options, target architecture, HIP runtime version and hipRTC version.

use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use saferocm_sys as sys;
use sha2::{Digest, Sha256};

use crate::completion::Completion;
use crate::device::{activate, versions, Device};
use crate::error::{add, c_string, hip_check, hiprtc_check, Error, Result};
use crate::memory::{DeviceBuffer, Tracked};
use crate::stream::Stream;
use crate::sync::lock;

/// bfloat16 as raw bits with round-to-nearest-even conversion. hipRTC
/// provides no `hip_bf16.h`, so the conversion is spelled out.
const BF16_PRELUDE: &str = r#"#define T unsigned short
__device__ inline float saferocm_bf16_to_f32(unsigned short x) {
    return __builtin_bit_cast(float, (unsigned int)x << 16);
}
__device__ inline unsigned short saferocm_f32_to_bf16(float f) {
    unsigned int bits = __builtin_bit_cast(unsigned int, f);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return (unsigned short)((bits >> 16) | 0x40u);
    }
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (unsigned short)(bits >> 16);
}
#define TO_F32(x) saferocm_bf16_to_f32(x)
#define FROM_F32(x) saferocm_f32_to_bf16(x)
"#;

/// Element types the crate's templated kernels are instantiated for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F16,
    BF16,
}

impl DType {
    pub const ALL: [DType; 3] = [DType::F32, DType::F16, DType::BF16];

    pub const fn size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
        }
    }

    /// `#define` prelude that instantiates a kernel template for this dtype:
    /// `T` is the storage type, `TO_F32(x)` and `FROM_F32(x)` convert to and
    /// from the `float` accumulation type.
    pub fn template_prelude(self) -> &'static str {
        match self {
            Self::F32 => "#define T float\n#define TO_F32(x) (x)\n#define FROM_F32(x) (x)\n",
            Self::F16 => {
                "#define T _Float16\n#define TO_F32(x) ((float)(x))\n\
                 #define FROM_F32(x) ((_Float16)(x))\n"
            }
            Self::BF16 => BF16_PRELUDE,
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A self-contained HIP kernel source with one `extern "C"` entry point.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelSource {
    entry: String,
    source: String,
}

impl KernelSource {
    pub fn new(entry: impl Into<String>, source: impl Into<String>) -> Self {
        Self {
            entry: entry.into(),
            source: source.into(),
        }
    }

    /// Instantiates a template by prepending `prelude` (typically
    /// `#define`s such as [`DType::template_prelude`]) and renaming the entry
    /// point to `<entry>_<suffix>`. The template must spell its entry point
    /// as `ENTRY`.
    pub fn instantiate(entry: &str, suffix: &str, prelude: &str, template: &str) -> Self {
        let name = format!("{entry}_{suffix}");
        Self {
            source: format!("#define ENTRY {name}\n{prelude}{template}"),
            entry: name,
        }
    }

    pub fn entry(&self) -> &str {
        &self.entry
    }

    pub fn source(&self) -> &str {
        &self.source
    }
}

/// Reduces a `gcnArchName` to a hipRTC target: the processor name followed
/// by any `sramecc`/`xnack` feature settings, dropping anything else.
pub fn target_arch(gcn_arch_name: &str) -> String {
    let mut parts = gcn_arch_name.split(':');
    let mut target = parts.next().unwrap_or_default().trim().to_owned();
    for feature in parts {
        if matches!(feature, "sramecc+" | "sramecc-" | "xnack+" | "xnack-") {
            target.push(':');
            target.push_str(feature);
        }
    }
    target
}

/// Where a code object came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheOutcome {
    Memory,
    Disk,
    Compiled(Duration),
}

/// A compiled code object for one target.
#[derive(Clone, Debug)]
pub struct CodeObject {
    pub key: [u8; 32],
    pub arch: String,
    pub bytes: Arc<[u8]>,
}

/// Compiles kernel sources and caches code objects in memory and, when a
/// directory is configured, on disk.
pub struct KernelCompiler {
    dir: Option<PathBuf>,
    options: Vec<String>,
    memory: Mutex<HashMap<[u8; 32], Arc<[u8]>>>,
}

impl fmt::Debug for KernelCompiler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KernelCompiler")
            .field("dir", &self.dir)
            .finish()
    }
}

/// The default on-disk cache: `$SAFEROCM_KERNEL_CACHE_DIR` if set, otherwise
/// `$XDG_CACHE_HOME/saferocm/kernels`, otherwise
/// `$HOME/.cache/saferocm/kernels`.
pub fn default_cache_dir() -> Option<PathBuf> {
    let non_empty = |name| std::env::var_os(name).filter(|value| !value.is_empty());
    if let Some(dir) = non_empty("SAFEROCM_KERNEL_CACHE_DIR") {
        return Some(dir.into());
    }
    let base = non_empty("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| non_empty("HOME").map(|home| Path::new(&home).join(".cache")))?;
    Some(base.join("saferocm").join("kernels"))
}

impl KernelCompiler {
    /// A compiler with an on-disk cache in `dir`, or memory-only for `None`.
    pub fn new(dir: Option<PathBuf>) -> Self {
        Self {
            dir,
            options: vec!["-O3".into(), "-std=c++17".into()],
            memory: Mutex::new(HashMap::new()),
        }
    }

    /// The process-wide compiler using [`default_cache_dir`].
    pub fn global() -> Arc<KernelCompiler> {
        static GLOBAL: OnceLock<Arc<KernelCompiler>> = OnceLock::new();
        Arc::clone(GLOBAL.get_or_init(|| Arc::new(KernelCompiler::new(default_cache_dir()))))
    }

    pub fn cache_dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    fn key(&self, source: &KernelSource, arch: &str) -> Result<[u8; 32]> {
        let versions = versions()?;
        let mut hasher = Sha256::new();
        let mut field = |bytes: &[u8]| {
            hasher.update((bytes.len() as u64).to_le_bytes());
            hasher.update(bytes);
        };
        field(b"saferocm-code-object-v1");
        field(source.entry.as_bytes());
        field(source.source.as_bytes());
        for option in &self.options {
            field(option.as_bytes());
        }
        field(arch.as_bytes());
        field(&versions.runtime.to_le_bytes());
        let (major, minor) = versions.hiprtc.unwrap_or((-1, -1));
        field(&major.to_le_bytes());
        field(&minor.to_le_bytes());
        Ok(hasher.finalize().into())
    }

    fn disk_path(&self, key: &[u8; 32]) -> Option<PathBuf> {
        let hex: String = key.iter().map(|byte| format!("{byte:02x}")).collect();
        self.dir.as_ref().map(|dir| dir.join(format!("{hex}.co")))
    }

    /// Returns the code object for `source` on target `arch` (a hipRTC
    /// `--gpu-architecture` value), compiling it if no cache holds it. Needs
    /// no device.
    pub fn compile(&self, source: &KernelSource, arch: &str) -> Result<(CodeObject, CacheOutcome)> {
        let key = self.key(source, arch)?;
        let object = |bytes| CodeObject {
            key,
            arch: arch.to_owned(),
            bytes,
        };
        let mut memory = lock(&self.memory);
        if let Some(bytes) = memory.get(&key) {
            return Ok((object(Arc::clone(bytes)), CacheOutcome::Memory));
        }
        if let Some(path) = self.disk_path(&key) {
            if let Ok(bytes) = std::fs::read(&path) {
                if !bytes.is_empty() {
                    let bytes: Arc<[u8]> = bytes.into();
                    memory.insert(key, Arc::clone(&bytes));
                    return Ok((object(bytes), CacheOutcome::Disk));
                }
            }
        }
        let started = Instant::now();
        let bytes: Arc<[u8]> = self.run_hiprtc(source, arch)?.into();
        let elapsed = started.elapsed();
        if let Some(path) = self.disk_path(&key) {
            write_atomically(&path, &bytes)?;
        }
        memory.insert(key, Arc::clone(&bytes));
        Ok((object(bytes), CacheOutcome::Compiled(elapsed)))
    }

    fn run_hiprtc(&self, source: &KernelSource, arch: &str) -> Result<Vec<u8>> {
        let rtc = sys::hiprtc()?;
        let text = CString::new(source.source.as_str())
            .map_err(|_| Error::InvalidArgument("kernel source contains NUL".into()))?;
        let name = CString::new(format!("{}.hip", source.entry))
            .map_err(|_| Error::InvalidArgument("kernel entry contains NUL".into()))?;
        let mut program = std::ptr::null_mut();
        // SAFETY: valid strings and out-pointer; no headers are supplied.
        hiprtc_check(
            unsafe {
                rtc.hiprtcCreateProgram(
                    &mut program,
                    text.as_ptr(),
                    name.as_ptr(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                )
            },
            "hiprtcCreateProgram",
        )?;
        struct Program(sys::hiprtcProgram);
        impl Drop for Program {
            fn drop(&mut self) {
                if let Ok(rtc) = sys::hiprtc() {
                    // SAFETY: the program was created and is destroyed once.
                    unsafe {
                        rtc.hiprtcDestroyProgram(&mut self.0);
                    }
                }
            }
        }
        let program = Program(program);

        let options: Vec<CString> = std::iter::once(format!("--gpu-architecture={arch}"))
            .chain(self.options.iter().cloned())
            .map(|option| {
                CString::new(option)
                    .map_err(|_| Error::InvalidArgument("compile option contains NUL".into()))
            })
            .collect::<Result<_>>()?;
        let pointers: Vec<*const std::os::raw::c_char> =
            options.iter().map(|option| option.as_ptr()).collect();
        let count = i32::try_from(pointers.len()).map_err(|_| Error::Overflow("option count"))?;
        // SAFETY: `pointers` holds `count` valid C strings for the call.
        let code = unsafe { rtc.hiprtcCompileProgram(program.0, count, pointers.as_ptr()) };
        if code != sys::HIPRTC_SUCCESS {
            let log = program_log(rtc, program.0);
            if code == sys::HIPRTC_ERROR_COMPILATION {
                return Err(Error::Compile {
                    kernel: source.entry.clone(),
                    arch: arch.to_owned(),
                    log,
                });
            }
            hiprtc_check(code, "hiprtcCompileProgram")?;
        }
        let mut size = 0usize;
        // SAFETY: valid out-pointer for a compiled program.
        hiprtc_check(
            unsafe { rtc.hiprtcGetCodeSize(program.0, &mut size) },
            "hiprtcGetCodeSize",
        )?;
        let mut code = vec![0u8; size];
        // SAFETY: `code` has room for `size` bytes.
        hiprtc_check(
            unsafe { rtc.hiprtcGetCode(program.0, code.as_mut_ptr().cast()) },
            "hiprtcGetCode",
        )?;
        Ok(code)
    }
}

fn program_log(rtc: &sys::HipRtc, program: sys::hiprtcProgram) -> String {
    let mut size = 0usize;
    // SAFETY: valid out-pointer.
    if unsafe { rtc.hiprtcGetProgramLogSize(program, &mut size) } != sys::HIPRTC_SUCCESS {
        return String::new();
    }
    let mut log = vec![0u8; size.max(1)];
    // SAFETY: `log` has room for `size` bytes including the terminator.
    if unsafe { rtc.hiprtcGetProgramLog(program, log.as_mut_ptr().cast()) } != sys::HIPRTC_SUCCESS {
        return String::new();
    }
    // SAFETY: hipRTC NUL-terminates the log within `size` bytes.
    unsafe { c_string(log.as_ptr().cast()) }
}

fn write_atomically(path: &Path, bytes: &[u8]) -> Result<()> {
    let io = |source| Error::Io {
        path: path.display().to_string(),
        source,
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(io)?;
    }
    let temporary = path.with_extension(format!("tmp.{}", std::process::id()));
    std::fs::write(&temporary, bytes).map_err(io)?;
    std::fs::rename(&temporary, path).map_err(io)
}

/// A code object loaded on one device.
pub struct Module {
    ordinal: i32,
    raw: sys::hipModule_t,
}

// SAFETY: a loaded module is immutable process-wide runtime state; HIP allows
// using and unloading it from any thread.
unsafe impl Send for Module {}
// SAFETY: as above; the handle is only read.
unsafe impl Sync for Module {}

impl Drop for Module {
    fn drop(&mut self) {
        if let Ok(hip) = activate(self.ordinal) {
            // SAFETY: the module is live and unloaded once; every `Function`
            // holds an `Arc<Module>`, so none outlives it.
            unsafe {
                hip.hipModuleUnload(self.raw);
            }
        }
    }
}

/// A kernel entry point in a loaded module.
#[derive(Clone)]
pub struct Function {
    module: Arc<Module>,
    raw: sys::hipFunction_t,
    name: String,
}

// SAFETY: function handles are immutable and owned by their module, which
// this type keeps alive; HIP permits launching from any thread.
unsafe impl Send for Function {}
// SAFETY: as above.
unsafe impl Sync for Function {}

impl fmt::Debug for Function {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Function")
            .field("name", &self.name)
            .finish()
    }
}

impl Device {
    /// The hipRTC target for this device.
    pub fn target_arch(&self) -> String {
        target_arch(&self.info().gcn_arch_name)
    }

    /// Compiles (or fetches from cache) and loads `source` on this device.
    /// Loaded modules are kept per device for reuse.
    pub fn load_kernel(
        &self,
        source: &KernelSource,
        compiler: &KernelCompiler,
    ) -> Result<(Function, CacheOutcome)> {
        let (object, outcome) = compiler.compile(source, &self.target_arch())?;
        let mut modules = lock(&self.inner.modules);
        let module = match modules.get(&object.key) {
            Some(module) => Arc::clone(module),
            None => {
                let hip = self.activate()?;
                let mut raw = std::ptr::null_mut();
                // SAFETY: `bytes` is a complete code object for this device's
                // architecture; HIP copies it during the call.
                hip_check(
                    unsafe { hip.hipModuleLoadData(&mut raw, object.bytes.as_ptr().cast()) },
                    "hipModuleLoadData",
                )?;
                let module = Arc::new(Module {
                    ordinal: self.ordinal(),
                    raw,
                });
                modules.insert(object.key, Arc::clone(&module));
                module
            }
        };
        drop(modules);
        let name = CString::new(source.entry.as_str())
            .map_err(|_| Error::InvalidArgument("kernel entry contains NUL".into()))?;
        let hip = self.activate()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: valid out-pointer, live module and C string.
        hip_check(
            unsafe { hip.hipModuleGetFunction(&mut raw, module.raw, name.as_ptr()) },
            "hipModuleGetFunction",
        )?;
        Ok((
            Function {
                module,
                raw,
                name: source.entry.clone(),
            },
            outcome,
        ))
    }
}

mod sealed {
    pub trait Sealed {}
}

/// Scalar kernel argument types.
pub trait KernelScalar: sealed::Sealed + Copy {
    #[doc(hidden)]
    fn pack(self) -> u64;
}

macro_rules! scalar {
    ($($ty:ty),*) => { $(
        impl sealed::Sealed for $ty {}
        impl KernelScalar for $ty {
            fn pack(self) -> u64 {
                let mut slot = [0u8; 8];
                let bytes = self.to_ne_bytes();
                slot[..bytes.len()].copy_from_slice(&bytes);
                u64::from_ne_bytes(slot)
            }
        }
    )* };
}
scalar!(i32, u32, i64, u64, f32);

/// Packed kernel arguments.
///
/// Each argument occupies one 8-byte-aligned slot holding its value in its
/// leading bytes, which is what `kernelParams` expects for pointers and
/// scalars of up to 8 bytes. Buffers passed as arguments are kept and marked
/// as used by the launch.
#[derive(Default)]
pub struct KernelArgs {
    slots: Vec<u64>,
    buffers: Vec<DeviceBuffer>,
}

impl KernelArgs {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a device pointer to the start of `buffer`.
    pub fn buffer(&mut self, buffer: &DeviceBuffer) -> &mut Self {
        self.slots.push(buffer.device_ptr() as u64);
        self.buffers.push(buffer.clone());
        self
    }

    /// Appends a device pointer to byte `offset` of `buffer`.
    pub fn buffer_at(&mut self, buffer: &DeviceBuffer, offset: usize) -> Result<&mut Self> {
        let address = buffer.range(offset, 0)?;
        self.slots.push(address as u64);
        self.buffers.push(buffer.clone());
        Ok(self)
    }

    /// Appends a scalar.
    pub fn scalar<T: KernelScalar>(&mut self, value: T) -> &mut Self {
        self.slots.push(value.pack());
        self
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}

/// Grid and block dimensions of a launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchConfig {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_memory_bytes: u32,
}

impl LaunchConfig {
    /// A one-dimensional launch covering `elements` with `block` threads per
    /// block.
    pub fn linear(elements: usize, block: u32) -> Result<Self> {
        let block_size = usize::try_from(block).map_err(|_| Error::Overflow("block size"))?;
        if block_size == 0 {
            return Err(Error::InvalidArgument("block size must be positive".into()));
        }
        let blocks = elements.div_ceil(block_size).max(1);
        let blocks = u32::try_from(blocks).map_err(|_| Error::Overflow("grid size"))?;
        Ok(Self {
            grid: [blocks, 1, 1],
            block: [block, 1, 1],
            shared_memory_bytes: 0,
        })
    }
}

impl Function {
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Launches the kernel on `stream` and records the use of every buffer
    /// argument.
    ///
    /// # Safety
    /// `args` must match the kernel's parameter list in count, order and
    /// type, and the kernel must only access memory within the buffers it is
    /// given.
    pub unsafe fn launch(
        &self,
        stream: &Stream,
        config: LaunchConfig,
        args: &KernelArgs,
    ) -> Result<Completion> {
        if stream.device().ordinal() != self.module.ordinal {
            return Err(Error::DeviceMismatch(
                self.module.ordinal,
                stream.device().ordinal(),
            ));
        }
        for buffer in &args.buffers {
            stream.device().same_as(buffer.device())?;
        }
        let threads = config
            .block
            .iter()
            .try_fold(1u32, |total, &dim| total.checked_mul(dim))
            .ok_or(Error::Overflow("threads per block"))?;
        if threads == 0 || config.grid.contains(&0) {
            return Err(Error::InvalidArgument("empty launch dimensions".into()));
        }
        let mut pointers: Vec<*mut c_void> = args
            .slots
            .iter()
            .map(|slot| slot as *const u64 as *mut c_void)
            .collect();
        let tracked: Vec<&dyn Tracked> = args.buffers.iter().map(|b| b as &dyn Tracked).collect();
        stream
            .inner
            .submit(&tracked, |hip, raw| {
                // SAFETY: every pointer refers to a slot in `args`, alive for
                // this call; HIP copies the argument values during the launch.
                // The argument contract is the caller's obligation.
                hip_check(
                    unsafe {
                        hip.hipModuleLaunchKernel(
                            self.raw,
                            config.grid[0],
                            config.grid[1],
                            config.grid[2],
                            config.block[0],
                            config.block[1],
                            config.block[2],
                            config.shared_memory_bytes,
                            raw,
                            pointers.as_mut_ptr(),
                            std::ptr::null_mut(),
                        )
                    },
                    "hipModuleLaunchKernel",
                )
            })
            .map(|(completion, ())| completion)
    }
}

/// Checks that `count` elements of `size` bytes, starting `offset` elements
/// into a buffer, fit in `len` bytes.
pub(crate) fn check_extent(len: usize, offset: usize, count: usize, size: usize) -> Result<()> {
    let end = add(offset, count, "element extent")?;
    let bytes = crate::error::mul(end, size, "element extent bytes")?;
    if bytes > len {
        return Err(Error::InvalidArgument(format!(
            "operand needs {bytes} bytes but the buffer holds {len}"
        )));
    }
    Ok(())
}
