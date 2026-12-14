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
use crate::device::{activate, versions, Device, FunctionKey};
use crate::dtype::{DType, DEVICE_PRELUDE};
use crate::error::{c_string, hip_check, hiprtc_check, Error, Result};
use crate::memory::{DeviceBuffer, Tracked};
use crate::stream::Stream;
use crate::sync::lock;
use crate::timeline::Access;

/// A hasher for the in-process kernel tables, whose keys are short
/// parameter lists and SHA-256 digests: a multiply-rotate mix per word
/// instead of SipHash, which costs more than the rest of a table lookup.
#[derive(Default)]
pub(crate) struct FastHasher(u64);

impl FastHasher {
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl std::hash::Hasher for FastHasher {
    fn write(&mut self, bytes: &[u8]) {
        let (words, rest) = bytes.as_chunks::<8>();
        for word in words {
            self.mix(u64::from_le_bytes(*word));
        }
        let mut tail = [0u8; 8];
        tail[..rest.len()].copy_from_slice(rest);
        self.mix(u64::from_le_bytes(tail) ^ ((rest.len() as u64) << 56));
    }

    fn write_u8(&mut self, value: u8) {
        self.mix(u64::from(value));
    }

    fn write_u32(&mut self, value: u32) {
        self.mix(u64::from(value));
    }

    fn write_u64(&mut self, value: u64) {
        self.mix(value);
    }

    fn write_usize(&mut self, value: usize) {
        self.mix(value as u64);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

pub(crate) type FastBuild = std::hash::BuildHasherDefault<FastHasher>;

/// A self-contained HIP kernel source with one `extern "C"` entry point.
///
/// The SHA-256 digest of the entry point and source is computed once at
/// construction and identifies the source in every cache.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelSource {
    entry: String,
    source: String,
    digest: [u8; 32],
}

impl KernelSource {
    pub fn new(entry: impl Into<String>, source: impl Into<String>) -> Self {
        let entry = entry.into();
        let source = source.into();
        let mut hasher = Sha256::new();
        hash_field(&mut hasher, entry.as_bytes());
        hash_field(&mut hasher, source.as_bytes());
        Self {
            entry,
            source,
            digest: hasher.finalize().into(),
        }
    }

    pub fn entry(&self) -> &str {
        &self.entry
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }
}

fn hash_field(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

/// The value of one named template parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TemplateArg {
    /// An element type. For a parameter `P`, the source gets
    /// `typedef <storage type> P;` and the macros `P_TO_F32(x)` and
    /// `P_FROM_F32(x)` from [`DEVICE_PRELUDE`].
    Type(DType),
    /// An integer constant, defined as `#define P (value)`.
    Int(i64),
}

/// A kernel template whose source refers to its entry point as `ENTRY` and
/// to named type and constant parameters.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelTemplate {
    base: String,
    body: String,
}

impl KernelTemplate {
    pub fn new(base: impl Into<String>, body: impl Into<String>) -> Self {
        Self {
            base: base.into(),
            body: body.into(),
        }
    }

    /// Instantiates the template: [`DEVICE_PRELUDE`], then `ENTRY` and each
    /// parameter's definitions, then the body. The entry point is the base
    /// name followed by every parameter value, e.g. `cast_f16_bf16_256`.
    /// Parameter names must be distinct upper-case identifiers other than
    /// `ENTRY`. Every parameter is part of the source and thus of every cache
    /// key.
    pub fn instantiate(&self, params: &[(&str, TemplateArg)]) -> Result<KernelSource> {
        let mut entry = self.base.clone();
        let mut definitions = String::new();
        for (index, (name, arg)) in params.iter().enumerate() {
            let valid = name
                .chars()
                .next()
                .is_some_and(|first| first.is_ascii_uppercase())
                && name
                    .chars()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
                && *name != "ENTRY";
            if !valid || params[..index].iter().any(|(other, _)| other == name) {
                return Err(Error::InvalidArgument(format!(
                    "invalid or repeated template parameter `{name}`"
                )));
            }
            match arg {
                TemplateArg::Type(dtype) => {
                    entry.push('_');
                    entry.push_str(dtype.name());
                    definitions.push_str(&format!(
                        "typedef {ty} {name};\n\
                         #define {name}_TO_F32(x) saferocm_{dt}_to_f32(x)\n\
                         #define {name}_FROM_F32(x) saferocm_{dt}_from_f32(x)\n",
                        ty = dtype.device_type(),
                        dt = dtype.name(),
                    ));
                }
                TemplateArg::Int(value) => {
                    entry.push('_');
                    if *value < 0 {
                        entry.push('m');
                    }
                    entry.push_str(&value.unsigned_abs().to_string());
                    definitions.push_str(&format!("#define {name} ({value}LL)\n"));
                }
            }
        }
        let source = format!(
            "{DEVICE_PRELUDE}#define ENTRY {entry}\n{definitions}{body}",
            body = self.body
        );
        Ok(KernelSource::new(entry, source))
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
    /// The device already had the loaded function.
    Loaded,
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
    options_digest: [u8; 32],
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

/// Magic of an on-disk code object file: the magic, the payload length as
/// a little-endian `u64`, the payload's SHA-256 digest, then the payload.
const CACHE_MAGIC: &[u8; 8] = b"SRCOBJ01";
const CACHE_HEADER: usize = 8 + 8 + 32;

fn encode_cached(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(CACHE_HEADER + payload.len());
    out.extend_from_slice(CACHE_MAGIC);
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&Sha256::digest(payload));
    out.extend_from_slice(payload);
    out
}

/// The payload of an on-disk code object file, or `None` if the file is
/// truncated, corrupted or not in this format; such a file is recompiled
/// and overwritten.
fn decode_cached(file: Vec<u8>) -> Option<Vec<u8>> {
    let header = file.get(..CACHE_HEADER)?;
    if &header[..8] != CACHE_MAGIC {
        return None;
    }
    let len = u64::from_le_bytes(header[8..16].try_into().ok()?);
    let payload = &file[CACHE_HEADER..];
    if len == 0 || payload.len() as u64 != len || Sha256::digest(payload)[..] != header[16..] {
        return None;
    }
    Some(payload.to_vec())
}

impl KernelCompiler {
    /// A compiler with an on-disk cache in `dir`, or memory-only for `None`.
    pub fn new(dir: Option<PathBuf>) -> Self {
        // No option flushes F32 subnormals: the E4M3 decode of block-FP8
        // kernels forms subnormal floats for exponent-0 codes.
        let options: Vec<String> = vec!["-O3".into(), "-std=c++17".into()];
        let mut hasher = Sha256::new();
        for option in &options {
            hash_field(&mut hasher, option.as_bytes());
        }
        Self {
            dir,
            options,
            options_digest: hasher.finalize().into(),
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
        hash_field(&mut hasher, b"saferocm-code-object-v2");
        hash_field(&mut hasher, &source.digest);
        hash_field(&mut hasher, &self.options_digest);
        hash_field(&mut hasher, arch.as_bytes());
        hash_field(&mut hasher, &versions.runtime.to_le_bytes());
        let (major, minor) = versions.hiprtc.unwrap_or((-1, -1));
        hash_field(&mut hasher, &major.to_le_bytes());
        hash_field(&mut hasher, &minor.to_le_bytes());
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
            if let Some(bytes) = std::fs::read(&path).ok().and_then(decode_cached) {
                let bytes: Arc<[u8]> = bytes.into();
                memory.insert(key, Arc::clone(&bytes));
                return Ok((object(bytes), CacheOutcome::Disk));
            }
        }
        let started = Instant::now();
        let bytes: Arc<[u8]> = self.run_hiprtc(source, arch)?.into();
        let elapsed = started.elapsed();
        if let Some(path) = self.disk_path(&key) {
            write_atomically(&path, &encode_cached(&bytes))?;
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
                let Some(_open) = crate::teardown::open() else {
                    return;
                };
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
pub(crate) struct Module {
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
        let Some(_open) = crate::teardown::open() else {
            return;
        };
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
    name: Arc<str>,
    static_shared_bytes: u32,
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
    /// Loaded functions are cached per device by source digest and compile
    /// options, so a repeated call neither hashes the source nor calls into
    /// HIP.
    ///
    /// Before the first kernel is loaded on a device, a probe kernel reads
    /// the kernels' `warpSize` once; a value other than the device's
    /// reported wavefront size fails every load with
    /// [`Error::WavefrontMismatch`], because lane groups laid out from the
    /// reported size would pair the wrong lanes in kernel shuffles. A probe
    /// that cannot run fails this load with its own error and runs again
    /// at the next load.
    pub fn load_kernel(
        &self,
        source: &KernelSource,
        compiler: &KernelCompiler,
    ) -> Result<(Function, CacheOutcome)> {
        let function_key = (source.digest, compiler.options_digest);
        let cached = lock(&self.inner.functions).get(&function_key).cloned();
        if let Some(function) = cached {
            return Ok((function, CacheOutcome::Loaded));
        }
        let kernel = match self.inner.wavefront.get() {
            Some(&kernel) => kernel,
            None => {
                let probed = self.probe_wavefront(compiler)?;
                *self.inner.wavefront.get_or_init(|| probed)
            }
        };
        let reported = self.info().warp_size;
        if kernel != reported {
            return Err(Error::WavefrontMismatch { reported, kernel });
        }
        self.load_unprobed(source, compiler, function_key)
    }

    /// The `warpSize` kernels see on this device, from a one-thread probe
    /// on a private stream.
    fn probe_wavefront(&self, compiler: &KernelCompiler) -> Result<u32> {
        let source = KernelSource::new(
            "saferocm_wavefront_probe",
            "extern \"C\" __global__ void saferocm_wavefront_probe(int* out) { out[0] = warpSize; }",
        );
        let key = (source.digest, compiler.options_digest);
        let (function, _) = self.load_unprobed(&source, compiler, key)?;
        // Raw memory keeps the probe out of the allocator's statistics; its
        // wait and its free are counted as host waits.
        let stream = Stream::new(self)?;
        let hip = self.activate()?;
        let mut out = std::ptr::null_mut();
        // SAFETY: valid out-pointer.
        hip_check(unsafe { hip.hipMalloc(&mut out, 4) }, "hipMalloc")?;
        let mut args = KernelArgs::new();
        args.value(out as u64);
        // On the heap, so that a copy still pending after a failed wait
        // lands in memory that is leaked rather than reused.
        let mut value = Box::new(0i32);
        // SAFETY: the probe takes one `int*` and writes its first element,
        // which `out` holds; the copy and the wait complete before `value`
        // is read and before `out` is freed.
        let result = unsafe { function.launch(&stream, LaunchConfig::linear(1, 1)?, &args) }
            .and_then(|_| {
                let hip = self.activate()?;
                hip_check(
                    unsafe {
                        hip.hipMemcpyAsync(
                            (&mut *value as *mut i32).cast(),
                            out,
                            4,
                            sys::hipMemcpyDeviceToHost,
                            stream.inner.raw(),
                        )
                    },
                    "hipMemcpyAsync",
                )?;
                self.count_host_wait();
                hip_check(
                    unsafe { hip.hipStreamSynchronize(stream.inner.raw()) },
                    "hipStreamSynchronize",
                )
            });
        if let Ok(hip) = self.activate() {
            self.count_host_wait();
            // SAFETY: allocated above; the stream that used it is drained or
            // failed, and `hipFree` waits for the device.
            unsafe {
                hip.hipFree(out);
            }
        }
        if let Err(error) = result {
            Box::leak(value);
            return Err(error);
        }
        Ok(u32::try_from(*value).unwrap_or(0))
    }

    fn load_unprobed(
        &self,
        source: &KernelSource,
        compiler: &KernelCompiler,
        function_key: FunctionKey,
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
        let mut static_shared = 0;
        // SAFETY: valid out-pointer and a function of a live module.
        hip_check(
            unsafe {
                hip.hipFuncGetAttribute(
                    &mut static_shared,
                    sys::HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                    raw,
                )
            },
            "hipFuncGetAttribute",
        )?;
        let function = Function {
            module,
            raw,
            name: source.entry.as_str().into(),
            static_shared_bytes: u32::try_from(static_shared).unwrap_or(u32::MAX),
        };
        lock(&self.inner.functions).insert(function_key, function.clone());
        Ok((function, outcome))
    }
}

/// Upper bound on the packed size of one launch's arguments.
pub const MAX_KERNEL_ARGUMENT_BYTES: usize = 4096;

/// Types that can be passed to a kernel by value.
///
/// The value is copied byte-for-byte into the argument storage, so the type
/// must have the same size, alignment and field layout as the kernel
/// parameter: primitives, [`half::f16`], [`half::bf16`] (passed as
/// `saferocm_bf16` bits), arrays of these, and `#[repr(C)]` structs of
/// these. Implementing this trait is safe: the layout match is part of
/// [`Function::launch`]'s safety contract. Alignment above 16 bytes is
/// rejected at launch.
pub trait KernelValue: Copy + Send + Sync + 'static {}

macro_rules! kernel_value {
    ($($ty:ty),*) => { $( impl KernelValue for $ty {} )* };
}
kernel_value!(
    i8,
    i16,
    i32,
    i64,
    u8,
    u16,
    u32,
    u64,
    f32,
    f64,
    half::f16,
    half::bf16
);
impl<T: KernelValue, const N: usize> KernelValue for [T; N] {}

#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Chunk([std::mem::MaybeUninit<u8>; 16]);

const CHUNK: usize = std::mem::size_of::<Chunk>();

/// Argument bytes, offsets and buffers kept inline before any heap storage
/// is used; the crate's own launches stay within these.
const INLINE_CHUNKS: usize = 32;
const INLINE_ARGS: usize = 24;
const INLINE_BUFFERS: usize = 6;

/// Owned, aligned kernel argument storage.
///
/// Each argument is copied into the storage at an offset aligned for its
/// type. Pointers to the arguments, as `kernelParams` expects them, are
/// built from the offsets just before the launch and live until
/// `hipModuleLaunchKernel` returns. Buffers passed as arguments are kept and
/// recorded as used by the launch: those passed with [`Self::input`] or
/// [`Self::input_at`] as read, all others as written. The launch is ordered
/// after other streams' pending writes of the buffers it reads and after
/// every pending use of the buffers it writes.
///
/// Up to 512 bytes, 24 arguments and 6 buffers are stored inline, so
/// packing them allocates nothing.
pub struct KernelArgs {
    inline: [Chunk; INLINE_CHUNKS],
    /// All argument bytes once they no longer fit inline.
    heap: Vec<Chunk>,
    /// Packed bytes so far.
    bytes: usize,
    offsets: [u16; INLINE_ARGS],
    more_offsets: Vec<u16>,
    count: usize,
    buffers: [Option<(DeviceBuffer, Access)>; INLINE_BUFFERS],
    more_buffers: Vec<(DeviceBuffer, Access)>,
    invalid: Option<String>,
}

impl Default for KernelArgs {
    fn default() -> Self {
        Self {
            inline: [Chunk([std::mem::MaybeUninit::uninit(); CHUNK]); INLINE_CHUNKS],
            heap: Vec::new(),
            bytes: 0,
            offsets: [0; INLINE_ARGS],
            more_offsets: Vec::new(),
            count: 0,
            buffers: Default::default(),
            more_buffers: Vec::new(),
            invalid: None,
        }
    }
}

impl KernelArgs {
    pub fn new() -> Self {
        Self::default()
    }

    fn storage(&self) -> &[Chunk] {
        if self.heap.is_empty() {
            &self.inline
        } else {
            &self.heap
        }
    }

    fn offsets(&self) -> impl Iterator<Item = usize> + '_ {
        self.offsets[..self.count.min(INLINE_ARGS)]
            .iter()
            .chain(&self.more_offsets)
            .map(|&offset| usize::from(offset))
    }

    fn buffers(&self) -> impl Iterator<Item = &(DeviceBuffer, Access)> {
        self.buffers.iter().flatten().chain(&self.more_buffers)
    }

    fn push_buffer(&mut self, buffer: &DeviceBuffer, access: Access) {
        match self.buffers.iter_mut().find(|slot| slot.is_none()) {
            Some(slot) => *slot = Some((buffer.clone(), access)),
            None => self.more_buffers.push((buffer.clone(), access)),
        }
    }

    /// Appends a value of `T`, copied into the argument storage.
    pub fn value<T: KernelValue>(&mut self, value: T) -> &mut Self {
        let size = std::mem::size_of::<T>();
        let align = std::mem::align_of::<T>();
        if align > CHUNK {
            self.invalid.get_or_insert_with(|| {
                format!("kernel argument alignment {align} exceeds {CHUNK}")
            });
            return self;
        }
        let offset = self.bytes.next_multiple_of(align);
        let end = offset + size;
        if end > MAX_KERNEL_ARGUMENT_BYTES {
            self.invalid.get_or_insert_with(|| {
                format!("kernel arguments exceed {MAX_KERNEL_ARGUMENT_BYTES} bytes")
            });
            return self;
        }
        let chunks = end.div_ceil(CHUNK);
        if chunks > INLINE_CHUNKS && self.heap.is_empty() {
            self.heap.extend_from_slice(&self.inline);
        }
        let storage: &mut [Chunk] = if self.heap.is_empty() {
            &mut self.inline
        } else {
            if self.heap.len() < chunks {
                self.heap
                    .resize(chunks, Chunk([std::mem::MaybeUninit::uninit(); CHUNK]));
            }
            &mut self.heap
        };
        // SAFETY: the storage is 16-byte aligned and holds at least `end`
        // bytes, and `offset` is a multiple of `align`, which divides 16.
        // Writing a `T` into uninitialized bytes is valid for any `Copy` type.
        unsafe {
            storage
                .as_mut_ptr()
                .cast::<u8>()
                .add(offset)
                .cast::<T>()
                .write(value);
        }
        // `offset` is below `MAX_KERNEL_ARGUMENT_BYTES`, which fits `u16`.
        let offset = offset as u16;
        if self.count < INLINE_ARGS {
            self.offsets[self.count] = offset;
        } else {
            self.more_offsets.push(offset);
        }
        self.count += 1;
        self.bytes = end;
        self
    }

    /// Appends a device pointer to the start of `buffer`, which the kernel
    /// may write.
    pub fn buffer(&mut self, buffer: &DeviceBuffer) -> &mut Self {
        self.push_buffer(buffer, Access::Write);
        self.value(buffer.device_ptr() as u64)
    }

    /// Appends a device pointer to byte `offset` of `buffer`, which the
    /// kernel may write.
    pub fn buffer_at(&mut self, buffer: &DeviceBuffer, offset: usize) -> Result<&mut Self> {
        let address = buffer.range(offset, 0)?;
        self.push_buffer(buffer, Access::Write);
        Ok(self.value(address as u64))
    }

    /// Appends a device pointer to the start of `buffer`, which the kernel
    /// only reads.
    pub fn input(&mut self, buffer: &DeviceBuffer) -> &mut Self {
        self.push_buffer(buffer, Access::Read);
        self.value(buffer.device_ptr() as u64)
    }

    /// Appends a device pointer to byte `offset` of `buffer`, which the
    /// kernel only reads.
    pub fn input_at(&mut self, buffer: &DeviceBuffer, offset: usize) -> Result<&mut Self> {
        let address = buffer.range(offset, 0)?;
        self.push_buffer(buffer, Access::Read);
        Ok(self.value(address as u64))
    }

    /// The number of arguments.
    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// The packed size in bytes, including alignment padding.
    pub fn packed_bytes(&self) -> usize {
        self.bytes
    }
}

/// The largest grid extent in the y and z dimensions.
pub(crate) const MAX_GRID_YZ: u32 = 65_535;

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

    /// The shared memory per block the kernel declares statically; a
    /// launch's dynamic shared memory comes on top of it.
    pub fn static_shared_memory_bytes(&self) -> u32 {
        self.static_shared_bytes
    }

    /// Launches the kernel on `stream` and records the use of every buffer
    /// argument, after ordering the stream behind conflicting work of other
    /// streams on those buffers (see [`KernelArgs`]).
    ///
    /// # Safety
    /// `args` must match the kernel's parameter list in count, order and
    /// type, and the kernel must only access memory within the buffers it is
    /// given and write only buffers not passed as inputs.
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
        for (buffer, _) in args.buffers() {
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
        let limits = &stream.device().info().limits;
        let exceeds = |what, requested: u32, limit: u32| {
            (requested > limit).then_some(Error::LaunchLimit {
                what,
                requested: requested.into(),
                limit: limit.into(),
            })
        };
        let checks = [
            ("block x", config.block[0], limits.max_block[0]),
            ("block y", config.block[1], limits.max_block[1]),
            ("block z", config.block[2], limits.max_block[2]),
            ("threads per block", threads, limits.max_threads_per_block),
            ("grid x", config.grid[0], limits.max_grid[0]),
            ("grid y", config.grid[1], limits.max_grid[1]),
            ("grid z", config.grid[2], limits.max_grid[2]),
            (
                "shared memory bytes",
                config
                    .shared_memory_bytes
                    .saturating_add(self.static_shared_bytes),
                limits.max_shared_memory_per_block,
            ),
        ];
        if let Some(error) = checks
            .into_iter()
            .find_map(|(what, requested, limit)| exceeds(what, requested, limit))
        {
            return Err(error);
        }
        if let Some(reason) = &args.invalid {
            return Err(Error::InvalidArgument(reason.clone()));
        }
        let base = args.storage().as_ptr().cast::<u8>();
        let mut inline_pointers = [std::ptr::null_mut::<c_void>(); INLINE_ARGS];
        let mut more_pointers = Vec::new();
        let pointers: &mut [*mut c_void] = if args.count <= INLINE_ARGS {
            &mut inline_pointers[..args.count]
        } else {
            more_pointers.resize(args.count, std::ptr::null_mut());
            &mut more_pointers
        };
        for (pointer, offset) in pointers.iter_mut().zip(args.offsets()) {
            // SAFETY: every offset lies within the storage, which `args`
            // keeps alive and unmodified until after the launch call returns.
            *pointer = unsafe { base.add(offset) }.cast_mut().cast();
        }
        let count = args.buffers().count();
        let inline_tracked: [(&dyn Tracked, Access); INLINE_BUFFERS];
        let more_tracked: Vec<(&dyn Tracked, Access)>;
        let tracked: &[(&dyn Tracked, Access)] = match args.buffers().next() {
            None => &[],
            Some((first, access)) if count <= INLINE_BUFFERS => {
                let mut slots = [(first as &dyn Tracked, *access); INLINE_BUFFERS];
                for (slot, (buffer, access)) in slots.iter_mut().zip(args.buffers()) {
                    *slot = (buffer as &dyn Tracked, *access);
                }
                inline_tracked = slots;
                &inline_tracked[..count]
            }
            Some(_) => {
                more_tracked = args
                    .buffers()
                    .map(|(buffer, access)| (buffer as &dyn Tracked, *access))
                    .collect();
                &more_tracked
            }
        };
        stream
            .inner
            .submit(tracked, |hip, raw| {
                // SAFETY: every pointer refers to an argument in `args`, alive
                // for this call; HIP copies the argument values during the
                // launch.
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
            .map(|(completion, ())| {
                crate::profiling::record(|s| s.launches += 1);
                completion
            })
    }
}
