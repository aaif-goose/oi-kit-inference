//! ROCm runtime smoke test.
//!
//! On a device it checks transfers, kernel caches, deferred retirement,
//! cross-stream waits, the submission timeline under many tiny launches,
//! retention until an aggregated completion, argument packing with a
//! by-value struct and f16/bf16 scalars, GEMM on both paths, and F32
//! products with stored F16 and BF16 weights against the same products on
//! widened copies. `--compile-only` compiles every shipped
//! kernel and the smoke kernels for the given architectures.
//!
//! ```text
//! cargo run -p saferocm --example rocm_smoke                       # device checks
//! cargo run -p saferocm --example rocm_smoke -- --compile-only gfx1201 gfx1150
//! ```
//!
//! Exit status: 0 on success, 1 on failure, 3 when no ROCm device is
//! present (device mode only). Lines starting with `SUMMARY` are what
//! `scripts/rocm-gpu-check.sh` collects into its summary. Each device check
//! is preceded by a `STEP` line; the last one names the check in progress
//! if the process hangs.

use std::process::ExitCode;
use std::time::Instant;

use half::{bf16, f16};
use saferocm::array::{GateActivation, GatedParams, RowEpilogue, RowProjection};
use saferocm::{
    kernels, sys, Array, BinaryOp, CacheOutcome, Completion, DType, Device, DeviceBuffer, Error,
    Gemm, GemmPath, GemmPolicy, KernelArgs, KernelCompiler, KernelSource, KernelTemplate,
    KernelValue, LaunchConfig, Layout, PinnedBuffer, Stream, TemplateArg,
};

type Failure = Box<dyn std::error::Error>;

const EXIT_NO_DEVICE: u8 = 3;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("--compile-only") => compile_only(&args[1..]),
        None => device_checks(),
        Some(other) => {
            Err(format!("unknown argument {other}; use --compile-only <arch>...").into())
        }
    };
    match result {
        Ok(code) => code,
        Err(error) => {
            eprintln!("FAILED: {error}");
            println!("SUMMARY result=failed error={error}");
            ExitCode::FAILURE
        }
    }
}

fn report_libraries() -> bool {
    let mut all = true;
    let mut line = |name: &str, result: Result<String, sys::LoadError>| match result {
        Ok(path) => println!("library {name}: loaded from {path}"),
        Err(error) => {
            all = false;
            println!("library {name}: unavailable: {error}");
        }
    };
    line("hip", sys::hip().map(|l| l.path.clone()));
    line("hiprtc", sys::hiprtc().map(|l| l.path.clone()));
    line("hipblaslt", sys::hipblaslt().map(|l| l.path.clone()));
    println!("SUMMARY libraries all_loaded={all}");
    all
}

fn report_versions() -> Result<(), Failure> {
    let versions = saferocm::versions()?;
    let runtime = versions.runtime;
    let (major, minor, patch) = (
        runtime / 10_000_000,
        (runtime / 100_000) % 100,
        runtime % 100_000,
    );
    println!(
        "SUMMARY versions hip_runtime={}({major}.{minor}.{patch}) driver={} hiprtc={:?}",
        versions.runtime, versions.driver, versions.hiprtc
    );
    Ok(())
}

fn describe(outcome: CacheOutcome) -> String {
    match outcome {
        CacheOutcome::Loaded => "loaded-function".into(),
        CacheOutcome::Memory => "memory-cache".into(),
        CacheOutcome::Disk => "disk-cache".into(),
        CacheOutcome::Compiled(duration) => {
            format!("compiled in {:.0} ms", duration.as_secs_f64() * 1e3)
        }
    }
}

fn compile_only(archs: &[String]) -> Result<ExitCode, Failure> {
    if archs.is_empty() {
        return Err("--compile-only needs at least one architecture".into());
    }
    report_libraries();
    report_versions()?;
    let dir = saferocm::default_cache_dir();
    println!("kernel cache: {:?}", dir);
    for arch in archs {
        let arch = saferocm::target_arch(arch);
        let first = KernelCompiler::new(dir.clone());
        let second = KernelCompiler::new(dir.clone());
        let sources = kernels::shipped_sources()?;
        let (axpy, packing) = (axpy_source()?, packing_source()?);
        for source in sources.into_iter().chain([&axpy, &packing]) {
            let (object, outcome) = first.compile(source, &arch)?;
            let (_, again) = first.compile(source, &arch)?;
            let (_, fresh) = second.compile(source, &arch)?;
            println!(
                "SUMMARY compile arch={arch} kernel={} bytes={} first={} same_process={} new_compiler={}",
                source.entry(),
                object.bytes.len(),
                describe(outcome),
                describe(again),
                describe(fresh),
            );
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn device_checks() -> Result<ExitCode, Failure> {
    if !report_libraries() && sys::hip().is_err() {
        return Err("the HIP runtime could not be loaded".into());
    }
    report_versions()?;
    let count = saferocm::device_count()?;
    println!("SUMMARY devices count={count}");
    if count == 0 {
        println!("no ROCm device");
        return Ok(ExitCode::from(EXIT_NO_DEVICE));
    }
    for device in Device::all()? {
        check_device(&device)?;
    }
    println!("SUMMARY result=passed");
    Ok(ExitCode::SUCCESS)
}

/// Announces a check before it starts, so the output of a run that a
/// watchdog had to kill names the check that did not return.
fn step(device: &Device, name: &str) {
    println!("STEP device={} check={name}", device.info().ordinal);
}

fn check_device(device: &Device) -> Result<(), Failure> {
    let info = device.info();
    let memory = device.memory_info()?;
    println!(
        "SUMMARY device ordinal={} name={:?} arch={} target={} total_memory={} free={} total={} integrated={} warp_size={} multiprocessors={}",
        info.ordinal,
        info.name,
        info.gcn_arch_name,
        device.target_arch(),
        info.total_memory,
        memory.free,
        memory.total,
        info.integrated,
        info.warp_size,
        info.multiprocessor_count
    );
    step(device, "stream");
    let stream = Stream::new(device)?;
    let axpy = axpy_source()?;

    step(device, "transfers_and_kernel");
    transfers_and_kernel(device, &stream, &axpy)?;
    step(device, "events_and_retirement");
    events_and_retirement(device, &stream)?;
    step(device, "timeline");
    timeline(device, &stream, &axpy)?;
    step(device, "retention");
    retention(device, &stream)?;
    step(device, "argument_packing");
    argument_packing(device, &stream)?;
    step(device, "gemms");
    gemms(device, &stream)?;
    step(device, "mixed_weights");
    mixed_weights(device, &stream)?;
    if let Some(failure) = device.failure() {
        return Err(format!("device reported a failure: {failure}").into());
    }
    let stats = device.memory_stats();
    println!("SUMMARY allocator {stats:?}");
    Ok(())
}

const AXPY_TEMPLATE: &str = r#"
extern "C" __global__ void ENTRY(T* y, const T* x, float a, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = T_FROM_F32(a * T_TO_F32(x[i]) + T_TO_F32(y[i]));
    }
}
"#;

/// The `y = a * x + y` kernel for F32.
fn axpy_source() -> Result<KernelSource, Failure> {
    Ok(KernelTemplate::new("saferocm_axpy", AXPY_TEMPLATE)
        .instantiate(&[("T", TemplateArg::Type(DType::F32))])?)
}

/// Computes `y[i] = a * x[i] + y[i]` for the first `n` elements with the
/// AXPY kernel loaded through `compiler`.
fn axpy_f32(
    stream: &Stream,
    compiler: &KernelCompiler,
    source: &KernelSource,
    a: f32,
    x: &DeviceBuffer,
    y: &DeviceBuffer,
    n: usize,
) -> Result<(Completion, CacheOutcome), Failure> {
    if x.len() < n * 4 || y.len() < n * 4 {
        return Err("axpy operands are too short".into());
    }
    let (function, outcome) = stream.device().load_kernel(source, compiler)?;
    let mut args = KernelArgs::new();
    args.buffer(y).input(x).value(a).value(u32::try_from(n)?);
    // SAFETY: the arguments match the kernel's parameters and both buffers
    // hold at least `n` floats, the only elements the kernel touches.
    let completion = unsafe { function.launch(stream, LaunchConfig::linear(n, 256)?, &args)? };
    Ok((completion, outcome))
}

fn transfers_and_kernel(
    device: &Device,
    stream: &Stream,
    axpy: &KernelSource,
) -> Result<(), Failure> {
    let n = 1000usize;
    let x: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let mut pinned = PinnedBuffer::new(device, n * 4)?;
    pinned
        .as_elements_mut::<f32>()?
        .iter_mut()
        .for_each(|v| *v = 1.0);
    let dx = device.allocate_elements::<f32>(n)?;
    let dy = device.allocate_elements::<f32>(n)?;
    let scratch = device.allocate_elements::<f32>(n)?;
    stream.upload(&x, &dx)?;
    stream.copy_host_to_device(&pinned, 0, &scratch, 0, n * 4)?;
    stream.copy_device_to_device(&scratch, 0, &dy, 0, n * 4)?;

    // Cold compile in an empty cache directory, then the disk and memory hits.
    let dir = std::env::temp_dir().join(format!("saferocm-smoke-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cold = KernelCompiler::new(Some(dir.clone()));
    let (_, first) = axpy_f32(stream, &cold, axpy, 2.0, &dx, &dy, n)?;
    let (_, second) = axpy_f32(stream, &cold, axpy, 2.0, &dx, &dy, n)?;
    let warm = KernelCompiler::new(Some(dir.clone()));
    let (_, third) = axpy_f32(stream, &warm, axpy, 2.0, &dx, &dy, n)?;
    let started = Instant::now();
    let (_, disk) = warm.compile(axpy, &device.target_arch())?;
    let disk_ms = started.elapsed().as_secs_f64() * 1e3;
    println!(
        "SUMMARY hiprtc first={} second={} new_compiler={} new_compiler_compile={} ({disk_ms:.1} ms)",
        describe(first),
        describe(second),
        describe(third),
        describe(disk)
    );
    if second != CacheOutcome::Loaded || disk != CacheOutcome::Disk {
        return Err("kernel caches were not hit".into());
    }
    let _ = std::fs::remove_dir_all(&dir);

    stream.copy_device_to_host(&dy, 0, &mut pinned, 0, n * 4)?;
    let out = pinned.as_elements::<f32>()?;
    let bad = (0..n).find(|&i| (out[i] - (1.0 + 6.0 * i as f32)).abs() > 1e-3);
    if let Some(i) = bad {
        return Err(format!("axpy mismatch at {i}: {}", out[i]).into());
    }
    let mut zeroed = vec![1.0f32; n];
    stream.memset(&dy, 0, n * 4, 0)?;
    stream.download(&dy, &mut zeroed)?;
    if zeroed.iter().any(|&v| v != 0.0) {
        return Err("memset did not clear the buffer".into());
    }
    println!("SUMMARY transfers+axpy+memset ok");
    Ok(())
}

fn events_and_retirement(device: &Device, stream: &Stream) -> Result<(), Failure> {
    let n = 64 << 20;
    let big = device.allocate_elements::<f32>(n)?;
    let other = device.allocate_elements::<f32>(n)?;
    for _ in 0..20 {
        stream.memset(&big, 0, n * 4, 0)?;
        stream.copy_device_to_device(&big, 0, &other, 0, n * 4)?;
    }
    let event = stream.completion();
    let pending = !event.is_complete()?;
    let class = saferocm::size_class(n * 4)?;
    let before = device.memory_stats();
    drop(big);
    let after_drop = device.memory_stats();
    event.wait()?;
    let complete = event.is_complete()?;
    device.poll_retired();
    let after_poll = device.memory_stats();
    let reused = device.allocate_elements::<f32>(n)?;
    let after_reuse = device.memory_stats();
    println!("SUMMARY events pending_before_sync={pending} complete_after_sync={complete}");
    println!(
        "SUMMARY retirement class={class} retiring_after_drop={} cached_after_poll={} cache_hit_on_realloc={}",
        after_drop.retiring_bytes,
        after_poll.cached_bytes,
        after_reuse.cache_hits > after_poll.cache_hits
    );
    if !complete || after_poll.retiring_bytes != 0 || after_reuse.cache_hits <= before.cache_hits {
        return Err("deferred retirement did not recycle the buffer".into());
    }
    drop((reused, other));

    // Cross-stream ordering: the second stream waits for the first, which
    // is still busy with large copies when the wait is enqueued.
    let second = Stream::new(device)?;
    let buffer = device.allocate_elements::<f32>(1024)?;
    let filler = device.allocate_elements::<f32>(n)?;
    let filler_copy = device.allocate_elements::<f32>(n)?;
    for _ in 0..10 {
        stream.copy_device_to_device(&filler, 0, &filler_copy, 0, n * 4)?;
    }
    stream.memset(&buffer, 0, 4096, 0x3f)?;
    let marker = stream.completion();
    second.wait(&marker)?;
    let mut values = vec![0u8; 4096];
    second.download(&buffer, &mut values)?;
    if values.iter().any(|&v| v != 0x3f) {
        return Err("hipStreamWaitEvent ordering failed".into());
    }
    println!("SUMMARY cross_stream_wait ok");
    Ok(())
}

/// Many tiny submissions: reports host submission overhead and checks that
/// the number of recorded events stays bounded.
fn timeline(device: &Device, stream: &Stream, axpy: &KernelSource) -> Result<(), Failure> {
    let launches = 20_000usize;
    let x = device.allocate_elements::<f32>(1)?;
    let y = device.allocate_elements::<f32>(1)?;
    stream.memset(&x, 0, 4, 0)?;
    stream.memset(&y, 0, 4, 0)?;
    let compiler = KernelCompiler::global();
    axpy_f32(stream, &compiler, axpy, 1.0, &x, &y, 1)?
        .0
        .wait()?;
    let before = device.event_stats();
    let started = Instant::now();
    let mut max_pending = 0;
    for i in 0..launches {
        let (completion, _) = axpy_f32(stream, &compiler, axpy, 1.0, &x, &y, 1)?;
        if i % 64 == 0 {
            // Observing a completion records an event lazily.
            completion.is_complete()?;
            max_pending = max_pending.max(stream.pending_events());
        }
        if i % 512 == 0 {
            // Dropping a used buffer also records an event for retirement.
            let scratch = device.allocate_elements::<f32>(1)?;
            stream.memset(&scratch, 0, 4, 0)?;
        }
    }
    let submit_us = started.elapsed().as_secs_f64() * 1e6 / launches as f64;
    stream.synchronize()?;
    device.poll_retired();
    let after = device.event_stats();
    println!(
        "SUMMARY timeline launches={launches} submit_us_per_launch={submit_us:.2} \
         events_created={} events_in_flight_max={max_pending} events_in_flight_after={} pooled_after={}",
        after.created - before.created,
        after.created as usize - after.pooled,
        after.pooled
    );
    // Up to 32 completion events and 32 progress events are in flight.
    if max_pending > 32 + 1 || after.created - before.created > 96 {
        return Err("event count was not bounded".into());
    }
    let stats = device.memory_stats();
    if stats.retiring_bytes != 0 {
        return Err("buffers stayed retiring after their stream completed".into());
    }
    Ok(())
}

/// Retention until an aggregated completion.
fn retention(device: &Device, stream: &Stream) -> Result<(), Failure> {
    let n = 64 << 20;
    let other = Stream::new(device)?;
    let a = device.allocate_elements::<f32>(n)?;
    let b = device.allocate_elements::<f32>(n)?;
    let c = device.allocate_elements::<f32>(n)?;
    for _ in 0..5 {
        stream.copy_device_to_device(&a, 0, &b, 0, n * 4)?;
        other.copy_device_to_device(&c, 0, &a, 0, n * 4)?;
    }
    let joined = Completion::join([&stream.completion(), &other.completion()]);
    let retained = device.allocate_elements::<f32>(n)?;
    let class = saferocm::size_class(n * 4)?;
    device.retain_until(&joined, retained);
    let while_pending = device.memory_stats();
    let releasable_early = joined.resources_releasable();
    joined.wait()?;
    let releasable_after_wait = joined.resources_releasable();
    device.poll_retired();
    let after = device.memory_stats();
    println!(
        "SUMMARY retention retained_while_pending={} releasable_early={releasable_early} \
         releasable_after_wait={releasable_after_wait} retained_after={} quarantined_values={}",
        while_pending.retained_values, after.retained_values, after.quarantined_values
    );
    if !releasable_after_wait
        || after.retained_values != 0
        || after.active_bytes + class > while_pending.active_bytes
    {
        return Err("retention did not release after the aggregated completion".into());
    }
    Ok(())
}

/// The by-value descriptor of the argument-packing kernel.
#[derive(Clone, Copy)]
#[repr(C)]
struct Descriptor {
    n: u32,
    stride: u32,
    offset: i64,
    scale: f32,
}

impl KernelValue for Descriptor {}

const PACKING_TEMPLATE: &str = r#"
struct Descriptor { unsigned int n; unsigned int stride; long long offset; float scale; };
extern "C" __global__ void ENTRY(
    const float* input, _Float16 half_bias, Descriptor desc, saferocm_bf16 bf16_bias,
    unsigned char flag, double extra, OUT* output)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < desc.n) {
        float v = input[desc.offset + (long long)i * desc.stride] * desc.scale
            + saferocm_f16_to_f32(half_bias) + saferocm_bf16_to_f32(bf16_bias)
            + (flag ? (float)extra : 0.0f);
        output[i] = OUT_FROM_F32(v);
    }
}
"#;

fn packing_source() -> Result<KernelSource, Failure> {
    Ok(
        KernelTemplate::new("saferocm_smoke_packing", PACKING_TEMPLATE)
            .instantiate(&[("OUT", TemplateArg::Type(DType::F32))])?,
    )
}

/// Arguments of mixed sizes and alignments, including a by-value struct and
/// f16 and bf16 scalars.
fn argument_packing(device: &Device, stream: &Stream) -> Result<(), Failure> {
    let n = 100usize;
    let descriptor = Descriptor {
        n: n as u32,
        stride: 3,
        offset: 7,
        scale: 0.5,
    };
    let input: Vec<f32> = (0..7 + 3 * n).map(|i| i as f32).collect();
    let din = device.allocate_elements::<f32>(input.len())?;
    let dout = device.allocate_elements::<f32>(n)?;
    stream.upload(&input, &din)?;
    let (function, _) = device.load_kernel(&packing_source()?, &KernelCompiler::global())?;
    let (half_bias, bf16_bias, extra) = (f16::from_f32(0.25), bf16::from_f32(2.0), 10.0f64);
    let mut args = KernelArgs::new();
    args.buffer(&din)
        .value(half_bias)
        .value(descriptor)
        .value(bf16_bias)
        .value(1u8)
        .value(extra)
        .buffer(&dout);
    // SAFETY: the arguments match the kernel's parameters in order, size and
    // layout, and the kernel reads `7 + 3 * n` and writes `n` floats.
    unsafe { function.launch(stream, LaunchConfig::linear(n, 64)?, &args)? };
    let mut out = vec![0f32; n];
    stream.download(&dout, &mut out)?;
    let bad = (0..n).find(|&i| {
        let expected = (7 + 3 * i) as f32 * 0.5 + 0.25 + 2.0 + 10.0;
        (out[i] - expected).abs() > 1e-4
    });
    println!(
        "SUMMARY argument_packing args={} packed_bytes={} ok={}",
        args.len(),
        args.packed_bytes(),
        bad.is_none()
    );
    if let Some(i) = bad {
        return Err(format!("argument packing mismatch at {i}: {}", out[i]).into());
    }
    Ok(())
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn upload_as(
    stream: &Stream,
    dtype: DType,
    values: &[f32],
    buffer: &DeviceBuffer,
) -> Result<Vec<f32>, Failure> {
    Ok(match dtype {
        DType::F32 => {
            stream.upload(values, buffer)?;
            values.to_vec()
        }
        DType::F16 => {
            let v: Vec<f16> = values.iter().map(|&x| f16::from_f32(x)).collect();
            stream.upload(&v, buffer)?;
            v.iter().map(|x| x.to_f32()).collect()
        }
        DType::BF16 => {
            let v: Vec<bf16> = values.iter().map(|&x| bf16::from_f32(x)).collect();
            stream.upload(&v, buffer)?;
            v.iter().map(|x| x.to_f32()).collect()
        }
        other => return Err(format!("no host conversion for {other}").into()),
    })
}

fn download_as(
    stream: &Stream,
    dtype: DType,
    buffer: &DeviceBuffer,
    count: usize,
) -> Result<Vec<f32>, Failure> {
    Ok(match dtype {
        DType::F32 => {
            let mut v = vec![0f32; count];
            stream.download(buffer, &mut v)?;
            v
        }
        DType::F16 => {
            let mut v = vec![f16::ZERO; count];
            stream.download(buffer, &mut v)?;
            v.iter().map(|x| x.to_f32()).collect()
        }
        DType::BF16 => {
            let mut v = vec![bf16::ZERO; count];
            stream.download(buffer, &mut v)?;
            v.iter().map(|x| x.to_f32()).collect()
        }
        other => return Err(format!("no host conversion for {other}").into()),
    })
}

/// One GEMM case: `C = ALPHA * op(A) * op(B) + BETA * C` with `op(A)`
/// `m x k`, `op(B)` `k x n` and `batch` batches; a transposed operand is
/// stored as its transpose.
#[derive(Clone, Copy)]
struct Case {
    m: usize,
    n: usize,
    k: usize,
    batch: usize,
    transpose_a: bool,
    transpose_b: bool,
}

const ALPHA: f32 = 0.75;
const BETA: f32 = 0.5;

fn reference(case: Case, a: &[f32], b: &[f32], c0: &[f32]) -> Vec<f32> {
    let Case { m, n, k, .. } = case;
    let mut c = c0.to_vec();
    for z in 0..case.batch {
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for p in 0..k {
                    let av = if case.transpose_a {
                        a[z * m * k + p * m + i]
                    } else {
                        a[z * m * k + i * k + p]
                    };
                    let bv = if case.transpose_b {
                        b[z * k * n + j * k + p]
                    } else {
                        b[z * k * n + p * n + j]
                    };
                    acc += f64::from(av) * f64::from(bv);
                }
                let index = z * m * n + i * n + j;
                c[index] = ALPHA * acc as f32 + BETA * c0[index];
            }
        }
    }
    c
}

/// A contiguous `[batch, rows, cols]` array over `buffer`, viewed as its
/// `[batch, cols, rows]` transpose when `transpose` is set.
fn operand(
    buffer: &DeviceBuffer,
    dtype: DType,
    [batch, rows, cols]: [usize; 3],
    transpose: bool,
) -> Result<Array, Failure> {
    let array = Array::from_buffer(
        buffer.clone(),
        dtype,
        Layout::contiguous(&[batch, rows, cols], 0)?,
    )?;
    Ok(if transpose {
        array.transpose(1, 2)?
    } else {
        array
    })
}

fn gemms(device: &Device, stream: &Stream) -> Result<(), Failure> {
    let shapes: &[(usize, usize, usize, usize, bool, bool)] = &[
        (64, 64, 64, 1, false, false),
        (128, 96, 80, 3, false, false),
        (17, 33, 9, 2, true, false),
        (31, 7, 129, 1, false, true),
        (1, 1, 1, 1, false, false),
        (1, 4096, 4096, 1, false, true),
        (3, 5, 7, 5, true, true),
    ];
    let mut failures = 0;
    let auto = Gemm::new(device);
    let fallback = Gemm::new(device).with_policy(GemmPolicy::FallbackOnly);
    let mut rng = Rng(0x5eed);
    for dtype in DType::GEMM {
        let (atol, rtol) = match dtype {
            DType::F32 => (1e-4, 1e-4),
            DType::F16 => (2e-2, 1e-2),
            _ => (1e-1, 2e-2),
        };
        for &(m, n, k, batch, ta, tb) in shapes {
            let case = Case {
                m,
                n,
                k,
                batch,
                transpose_a: ta,
                transpose_b: tb,
            };
            let a: Vec<f32> = (0..batch * m * k).map(|_| rng.next()).collect();
            let b: Vec<f32> = (0..batch * k * n).map(|_| rng.next()).collect();
            let c: Vec<f32> = (0..batch * m * n).map(|_| rng.next()).collect();
            let da = device.allocate(a.len() * dtype.size())?;
            let db = device.allocate(b.len() * dtype.size())?;
            let a = upload_as(stream, dtype, &a, &da)?;
            let b = upload_as(stream, dtype, &b, &db)?;
            let a_stored = if ta { [batch, k, m] } else { [batch, m, k] };
            let b_stored = if tb { [batch, n, k] } else { [batch, k, n] };
            let lhs = operand(&da, dtype, a_stored, ta)?;
            let rhs = operand(&db, dtype, b_stored, tb)?;
            for (label, gemm) in [("auto", &auto), ("fallback", &fallback)] {
                let dc = device.allocate(c.len() * dtype.size())?;
                let c0 = upload_as(stream, dtype, &c, &dc)?;
                let expected = reference(case, &a, &b, &c0);
                let mut out = operand(&dc, dtype, [batch, m, n], false)?;
                let started = Instant::now();
                let outcome = gemm.array_matmul_into(stream, &lhs, &rhs, &mut out, ALPHA, BETA);
                let (path, ok, worst) = match outcome {
                    Ok((event, path)) => {
                        event.wait()?;
                        let got = download_as(stream, dtype, &dc, c.len())?;
                        let mut worst = 0.0f32;
                        let mut ok = true;
                        for (g, e) in got.iter().zip(&expected) {
                            let error = (g - e).abs();
                            worst = worst.max(error);
                            if error.is_nan() || error > atol + rtol * e.abs() {
                                ok = false;
                            }
                        }
                        let path = match path {
                            GemmPath::HipBlasLt => "hipblaslt".to_owned(),
                            GemmPath::Fallback(reason) => format!("fallback({reason})"),
                            GemmPath::MatrixVector { lanes } => format!("matrix_vector({lanes})"),
                        };
                        (path, ok, worst)
                    }
                    Err(error) => (format!("error({error})"), false, f32::NAN),
                };
                if !ok {
                    failures += 1;
                }
                println!(
                    "SUMMARY gemm dtype={dtype} m={m} n={n} k={k} batch={batch} ta={ta} tb={tb} policy={label} path={path} max_abs_err={worst:.3e} ok={ok} ms={:.2}",
                    started.elapsed().as_secs_f64() * 1e3
                );
            }
        }
    }
    if failures > 0 {
        return Err(format!("{failures} GEMM cases failed").into());
    }
    Ok(())
}

/// Bit patterns of each class of F16 or BF16 value: the zeros, the
/// smallest positive and largest negative subnormal, `±1`, the largest
/// finite value, `±inf`, quiet NaNs with payloads of both signs and a
/// signalling NaN.
fn special_bits(dtype: DType) -> [u16; 12] {
    if dtype == DType::BF16 {
        [
            0x0000, 0x8000, 0x0001, 0x807f, 0x3f80, 0xbf80, 0x7f7f, 0x7f80, 0xff80, 0x7fc1, 0xffe5,
            0x7f81,
        ]
    } else {
        [
            0x0000, 0x8000, 0x0001, 0x83ff, 0x3c00, 0xbc00, 0x7bff, 0x7c00, 0xfc00, 0x7e01, 0xfe5a,
            0x7c01,
        ]
    }
}

fn bits16(dtype: DType, value: f32) -> u16 {
    if dtype == DType::BF16 {
        bf16::from_f32(value).to_bits()
    } else {
        f16::from_f32(value).to_bits()
    }
}

/// Row-major `[n, k]` weight bits: random values with one of
/// [`special_bits`] per row (only its zeros and subnormals when `finite`).
/// With three or more rows, the next-to-last row holds subnormals only and
/// the last one zeros signed so that each product with `x` is `-0`.
fn weight_bits(
    rng: &mut Rng,
    dtype: DType,
    [n, k]: [usize; 2],
    x: &[f32],
    finite: bool,
) -> Vec<u16> {
    let special = special_bits(dtype);
    let classes = if finite { 4 } else { special.len() };
    let mantissa = if dtype == DType::BF16 { 127.0 } else { 1023.0 };
    let mut bits = Vec::with_capacity(n * k);
    for j in 0..n {
        for (p, &xp) in x.iter().enumerate().take(k) {
            let value = rng.next();
            bits.push(if n >= 3 && j == n - 1 {
                if xp.is_sign_positive() {
                    0x8000
                } else {
                    0
                }
            } else if n >= 3 && j == n - 2 {
                ((value.abs() * mantissa) as u16).max(1) | if value < 0.0 { 0x8000 } else { 0 }
            } else if p == (5 * j + 1) % k {
                special[j % classes]
            } else {
                bits16(dtype, value)
            });
        }
    }
    bits
}

/// A `[n, k]` weight of `bits` that starts `offset` elements into its
/// buffer, with `pad` elements between rows, and ends at the buffer's end.
/// The buffer's other elements are signalling NaNs.
fn weight_view(
    stream: &Stream,
    dtype: DType,
    [n, k]: [usize; 2],
    bits: &[u16],
    offset: usize,
    pad: usize,
) -> Result<Array, Failure> {
    let sentinel = if dtype == DType::BF16 { 0x7fa5 } else { 0x7d5a };
    let row = k + pad;
    let mut stored = vec![sentinel; offset + (n - 1) * row + k];
    for (j, values) in bits.chunks(k).enumerate() {
        stored[offset + j * row..][..k].copy_from_slice(values);
    }
    let bytes: Vec<u8> = stored.iter().flat_map(|b| b.to_le_bytes()).collect();
    let buffer = Array::from_bytes(stream, dtype, &[stored.len()], &bytes)?;
    let layout = Layout::new(&[n, k], &[row as i64, 1], offset)?;
    Ok(Array::from_buffer(buffer.buffer().clone(), dtype, layout)?)
}

/// The 32-bit words of a result's arrays, or its error.
type Words = Result<Vec<u32>, String>;

fn words(stream: &Stream, result: saferocm::Result<Vec<Array>>) -> Result<Words, Failure> {
    let arrays = match result {
        Ok(arrays) => arrays,
        Err(error) => return Ok(Err(error.to_string())),
    };
    let mut words = Vec::new();
    for array in &arrays {
        let bytes = array.to_bytes(stream)?;
        words.extend(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&w| u32::from_le_bytes(w)),
        );
    }
    Ok(Ok(words))
}

/// Cases and differing cases per form of [`mixed_weights`].
#[derive(Default)]
struct Tally(Vec<(String, usize, usize)>);

impl Tally {
    /// Counts a case of `form`: equal when both results have the same bits
    /// (`exact`) or the same values, NaN where either is NaN.
    fn compare(&mut self, form: String, case: &str, a: &Words, b: &Words, exact: bool) {
        let same = match (a, b) {
            (Ok(a), Ok(b)) => {
                a.len() == b.len()
                    && a.iter().zip(b).all(|(&x, &y)| {
                        x == y
                            || (!exact && f32::from_bits(x).is_nan() && f32::from_bits(y).is_nan())
                    })
            }
            (Err(error), _) | (_, Err(error)) => {
                println!("SUMMARY mixed_weights form={form} {case} error={error:?}");
                false
            }
        };
        if !same {
            println!("SUMMARY mixed_weights form={form} {case} ok=false");
        }
        match self.0.iter_mut().find(|entry| entry.0 == form) {
            Some(entry) => {
                entry.1 += 1;
                entry.2 += usize::from(!same);
            }
            None => self.0.push((form, 1, usize::from(!same))),
        }
    }
}

/// Whether `result` is the refusal `expected` accepts.
fn refused<T>(
    weight: DType,
    name: &str,
    result: saferocm::Result<T>,
    expected: fn(&Error) -> bool,
) -> bool {
    let (ok, error) = match &result {
        Ok(_) => (false, "none".to_owned()),
        Err(error) => (expected(error), error.to_string()),
    };
    println!("SUMMARY mixed_weights weight={weight} refusal={name} ok={ok} error={error:?}");
    ok
}

/// F32 products with stored F16 and BF16 weights, each against the same
/// product on the weight widened by `Array::cast`, word for word. The
/// weights hold every class of 16-bit value in views that take chunk or
/// element loads and end at their buffer's end; the activations hold no
/// NaN, since which payload a product of two NaN factors keeps is not
/// specified. Products the policies do not take must fail with their typed
/// errors.
fn mixed_weights(device: &Device, stream: &Stream) -> Result<(), Failure> {
    let shapes = [(1, 1), (3, 5), (12, 4), (37, 64), (300, 131), (64, 2051)];
    let views = [
        ("contiguous", 0, 0),
        ("offset4", 4, 0),
        ("offset1", 1, 0),
        ("padded", 3, 3),
    ];
    let policies = [
        GemmPolicy::Auto,
        GemmPolicy::MatrixVectorOnly,
        GemmPolicy::MatrixVectorOrder,
    ];
    let auto = Gemm::new(device);
    let order = Gemm::new(device).with_policy(GemmPolicy::MatrixVectorOrder);
    let mut rng = Rng(0x5eed_0016);
    let mut tally = Tally::default();
    let mut refusals = 0;
    for weight in [DType::F16, DType::BF16] {
        for (n, k) in shapes {
            let x: Vec<f32> = (0..9 * k).map(|_| rng.next()).collect();
            let rows = Array::from_slice(stream, &[9, k], &x)?;
            let row = rows.narrow(0, 0, 1)?;
            let bits = weight_bits(&mut rng, weight, [n, k], &x[..k], false);
            let up_bits = weight_bits(&mut rng, weight, [n, k], &x[..k], true);
            let values: Vec<f32> = (0..2 * n).map(|_| rng.next()).collect();
            let bias = Array::from_slice(stream, &[n], &values[..n])?;
            for (view, offset, pad) in views {
                let case = format!("weight={weight} n={n} k={k} view={view}");
                let w = weight_view(stream, weight, [n, k], &bits, offset, pad)?;
                let wide = w.cast(stream, DType::F32)?;
                let mut pair =
                    |form: String, product: &dyn Fn(&Array) -> saferocm::Result<Array>| {
                        let direct = words(stream, product(&w).map(|out| vec![out]))?;
                        let widened = words(stream, product(&wide).map(|out| vec![out]))?;
                        tally.compare(form, &case, &direct, &widened, true);
                        Ok::<_, Failure>(())
                    };
                for policy in policies {
                    let gemm = Gemm::new(device).with_policy(policy);
                    pair(format!("{weight}/one_row/{policy:?}"), &|w| {
                        Ok(gemm.linear(stream, &row, w, None)?.0)
                    })?;
                }
                pair(format!("{weight}/one_row_bias"), &|w| {
                    Ok(auto.linear(stream, &row, w, Some(&bias))?.0)
                })?;
                pair(format!("{weight}/one_row_alpha_beta"), &|w| {
                    let mut c = Array::from_slice(stream, &[1, n], &values[n..])?;
                    auto.array_matmul_into(stream, &row, &w.transpose(0, 1)?, &mut c, ALPHA, BETA)?;
                    Ok(c)
                })?;
                pair(format!("{weight}/row_tiled"), &|w| {
                    Ok(order.linear(stream, &rows, w, None)?.0)
                })?;
                let up = weight_view(stream, weight, [n, k], &up_bits, offset, pad)?;
                let residual = Array::from_slice(stream, &[1, n], &values[n..])?;
                mixed_grouped(&auto, stream, &mut tally, &case, &row, [&w, &up], &residual)?;
            }
        }
        let x = Array::from_slice(stream, &[4, 16], &[0.5f32; 64])?;
        let row = x.narrow(0, 0, 1)?;
        let w = weight_view(stream, weight, [8, 16], &[bits16(weight, 0.25); 128], 0, 0)?;
        let invalid = |error: &Error| matches!(error, Error::InvalidArgument(_));
        let dtypes = |error: &Error| matches!(error, Error::DTypeMismatch { .. });
        let layout = |error: &Error| matches!(error, Error::Layout { .. });
        let column = w.narrow(0, 0, 1)?.transpose(0, 1)?;
        let bias = w.narrow(1, 0, 1)?.reshape(&[8])?;
        let mut alias = w.reinterpret(DType::F32)?.narrow(0, 0, 1)?;
        let other = if weight == DType::F16 {
            DType::BF16
        } else {
            DType::F16
        };
        let (narrow, wide) = (w.cast(stream, other)?, w.cast(stream, DType::F32)?);
        let group = |weights: [&Array; 2]| {
            let projections = weights.map(|weight| RowProjection { weight, bias: None });
            auto.linear_rows(stream, &row, &projections, RowEpilogue::Plain)
        };
        for ok in [
            refused(
                weight,
                "several_rows",
                auto.linear(stream, &x, &w, None),
                invalid,
            ),
            refused(
                weight,
                "one_column",
                auto.array_matmul(stream, &x, &column),
                invalid,
            ),
            refused(
                weight,
                "weight_dtype_bias",
                auto.linear(stream, &row, &w, Some(&bias)),
                dtypes,
            ),
            refused(
                weight,
                "output_aliases_weight",
                auto.array_matmul_into(stream, &row, &w.transpose(0, 1)?, &mut alias, 1.0, 0.0),
                layout,
            ),
            refused(
                weight,
                "group_of_f16_and_bf16",
                group([&w, &narrow]),
                dtypes,
            ),
            refused(weight, "group_then_f32", group([&w, &wide]), dtypes),
            refused(weight, "group_f32_first", group([&wide, &w]), dtypes),
        ] {
            refusals += usize::from(!ok);
        }
    }
    let mut failures = refusals;
    for (form, cases, differing) in &tally.0 {
        println!(
            "SUMMARY mixed_weights form={form} cases={cases} differing={differing} ok={}",
            *differing == 0
        );
        failures += differing;
    }
    if failures > 0 {
        return Err(format!("{failures} mixed-weight cases failed").into());
    }
    Ok(())
}

/// The grouped row projections of [`mixed_weights`] with the stored
/// weights `[gate, up]`: each epilogue against the same call on the
/// widened weights (bits) and against separate projections and epilogues
/// on them (values).
fn mixed_grouped(
    gemm: &Gemm,
    stream: &Stream,
    tally: &mut Tally,
    case: &str,
    row: &Array,
    [gate, up]: [&Array; 2],
    residual: &Array,
) -> Result<(), Failure> {
    let weight = gate.dtype();
    let (gate_wide, up_wide) = (gate.cast(stream, DType::F32)?, up.cast(stream, DType::F32)?);
    let grouped = |weights: &[&Array], epilogue| {
        let projections: Vec<_> = weights
            .iter()
            .map(|&weight| RowProjection { weight, bias: None })
            .collect();
        gemm.linear_rows(stream, row, &projections, epilogue)
    };
    let linear = |weight: &Array| -> saferocm::Result<Array> {
        Ok(gemm.linear(stream, row, weight, None)?.0)
    };
    let mut check = |form: &str,
                     direct: saferocm::Result<Vec<Array>>,
                     widened: saferocm::Result<Vec<Array>>,
                     separate: saferocm::Result<Vec<Array>>,
                     exact: bool| {
        let direct = words(stream, direct)?;
        let form = format!("{weight}/grouped_{form}");
        tally.compare(form.clone(), case, &direct, &words(stream, widened)?, true);
        let separate = words(stream, separate)?;
        tally.compare(
            format!("{form}_vs_separate"),
            case,
            &direct,
            &separate,
            exact,
        );
        Ok::<_, Failure>(())
    };
    let plain = |weights: [&Array; 2]| grouped(&weights, RowEpilogue::Plain);
    check(
        "plain",
        plain([gate, up]),
        plain([&gate_wide, &up_wide]),
        linear(&gate_wide).and_then(|g| Ok(vec![g, linear(&up_wide)?])),
        false,
    )?;
    let fused = |weight: &Array| grouped(&[weight], RowEpilogue::Residual(residual));
    check(
        "residual",
        fused(gate),
        fused(&gate_wide),
        linear(&gate_wide).and_then(|v| Ok(vec![residual.binary(stream, BinaryOp::Add, &v)?])),
        false,
    )?;
    let sigmoid = GateActivation::Sigmoid {
        multiplier: 1.702,
        multiply_first: false,
    };
    for (name, activation, bound, offset) in [
        ("gated_silu", GateActivation::Silu, None, 0.0),
        ("gated_clamped_sigmoid", sigmoid, Some(7.0), 1.0),
    ] {
        let params = GatedParams {
            activation,
            gate_upper_bound: bound,
            up_absolute_bound: bound,
            up_offset: offset,
        };
        let gated = |weights: [&Array; 2]| grouped(&weights, RowEpilogue::Gated(params));
        let separate = linear(&gate_wide).and_then(|g| {
            Ok(vec![g.gated_product(
                stream,
                &linear(&up_wide)?,
                &params,
            )?])
        });
        check(
            name,
            gated([gate, up]),
            gated([&gate_wide, &up_wide]),
            separate,
            false,
        )?;
    }
    let n = gate.shape()[0];
    for (name, [stored, widened], admitted) in [
        ("greedy_specials", [gate, &gate_wide], n),
        ("greedy_finite", [up, &up_wide], n),
        ("greedy_prefix", [up, &up_wide], n.div_ceil(2)),
    ] {
        let greedy = |weight: &Array| grouped(&[weight], RowEpilogue::Greedy { admitted });
        let separate = linear(widened)
            .and_then(|scores| Ok(vec![scores.narrow(1, 0, admitted)?.greedy_rows(stream)?]));
        check(name, greedy(stored), greedy(widened), separate, true)?;
    }
    Ok(())
}
