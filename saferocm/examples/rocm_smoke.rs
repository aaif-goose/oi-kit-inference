//! ROCm runtime smoke test.
//!
//! On a device it checks transfers, kernel caches, deferred retirement,
//! cross-stream waits, the submission timeline under many tiny launches,
//! retention until an aggregated completion, argument packing with a
//! by-value struct and f16/bf16 scalars, GEMM on both paths, and on a device
//! with a matrix instruction order, 16-bit products in that order against
//! its reference kernel and the recorded hashes. `--compile-only` compiles
//! every shipped kernel and the smoke kernels for the given architectures,
//! and the matrix instruction kernels for the processors that have them.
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
    kernels, sys, Array, BinaryOp, CacheOutcome, Completion, DType, Device, DeviceBuffer, Gemm,
    GemmPath, GemmPolicy, KernelArgs, KernelCompiler, KernelSource, KernelTemplate, KernelValue,
    LaunchConfig, Layout, MatrixOrder, PinnedBuffer, Stream, TemplateArg,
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
        let mut sources = kernels::shipped_sources()?;
        let (axpy, packing) = (axpy_source()?, packing_source()?);
        let mut references = Vec::new();
        if let Some(order) = MatrixOrder::for_target(&arch) {
            sources.extend(kernels::matrix_order_sources(order)?);
            references = reference_sources();
        }
        for source in sources
            .into_iter()
            .chain([&axpy, &packing])
            .chain(references.iter().map(|(_, source)| source))
        {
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
    step(device, "matrix_order");
    matrix_order(device, &stream)?;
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
                            GemmPath::MatrixInstruction { order } => format!("{order:?}"),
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

/// The reference kernel of the matrix instruction order, a literal
/// transcription of the order: one wavefront per 16x16 output tile, element loads,
/// one instruction step per 16 values of `k` in ascending order. It has no
/// bounds checks on columns or `k`, so it runs on zero-padded contiguous
/// copies (`[rows, in]` and `[out, in]`, `out` and `in` multiples of 16)
/// and writes an F32 `[rows, out]` result.
const REFERENCE_KERNEL: &str = r#"
extern "C" __global__ void saferocm_smoke_wmma_reference(const unsigned short* x, const unsigned short* w, float* y, int rows, int out, int in)
{
    const int lane = threadIdx.x;
    const int r0 = blockIdx.y * 16;
    const int o0 = blockIdx.x * 16;
    const int arow = r0 + lane % 16;
    const int bcol = o0 + lane % 16;
    const int half = (lane / 16) * 8;
    f8v acc = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k0 = 0; k0 < in; k0 += 16) {
        s8v a;
        s8v b;
        for (int i = 0; i < 8; ++i) {
            const int k = k0 + half + i;
            a[i] = arow < rows ? (short)(x[(long long)arow * in + k]) : (short)0;
            b[i] = (short)(w[(long long)bcol * in + k]);
        }
        acc = WMMA(a, b, acc);
    }
    for (int i = 0; i < 8; ++i) {
        const int r = r0 + half + i;
        if (r < rows) {
            y[(long long)r * out + bcol] = acc[i];
        }
    }
}
"#;

/// The reference kernel's instruction for each dtype: BF16 operands as
/// stored, F16 operands reinterpreted from their bits.
const REFERENCE_HEADS: [(DType, &str); 2] = [
    (
        DType::BF16,
        r#"
typedef short s8v __attribute__((ext_vector_type(8)));
typedef float f8v __attribute__((ext_vector_type(8)));
#define WMMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c)
"#,
    ),
    (
        DType::F16,
        r#"
typedef short s8v __attribute__((ext_vector_type(8)));
typedef _Float16 h8v __attribute__((ext_vector_type(8)));
typedef float f8v __attribute__((ext_vector_type(8)));
#define WMMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12( \
    __builtin_bit_cast(h8v, a), __builtin_bit_cast(h8v, b), c)
"#,
    ),
];

/// The reference kernel for each dtype.
fn reference_sources() -> Vec<(DType, KernelSource)> {
    REFERENCE_HEADS
        .iter()
        .map(|&(dtype, head)| {
            (
                dtype,
                KernelSource::new(
                    "saferocm_smoke_wmma_reference",
                    format!("{head}{REFERENCE_KERNEL}"),
                ),
            )
        })
        .collect()
}

/// A logical 16-bit matrix on the host: `rows x cols` element bits.
#[derive(Clone)]
struct Bits {
    dtype: DType,
    rows: usize,
    cols: usize,
    data: Vec<u16>,
}

impl Bits {
    fn random(dtype: DType, rows: usize, cols: usize, scale: f32, rng: &mut Rng) -> Self {
        let data = (0..rows * cols)
            .map(|_| to_bits(dtype, rng.next() * scale))
            .collect();
        Self {
            dtype,
            rows,
            cols,
            data,
        }
    }

    fn set(&mut self, row: usize, col: usize, value: f32) {
        self.data[row * self.cols + col] = to_bits(self.dtype, value);
    }

    fn top(&self, rows: usize) -> Self {
        Self {
            rows,
            data: self.data[..rows * self.cols].to_vec(),
            ..self.clone()
        }
    }

    /// A zero-padded contiguous copy with `rows` and `cols` rounded up to
    /// multiples of 16.
    fn padded(&self) -> (usize, usize, Vec<u16>) {
        let (rows, cols) = (
            self.rows.next_multiple_of(16),
            self.cols.next_multiple_of(16),
        );
        let mut data = vec![0u16; rows * cols];
        for r in 0..self.rows {
            data[r * cols..r * cols + self.cols]
                .copy_from_slice(&self.data[r * self.cols..(r + 1) * self.cols]);
        }
        (rows, cols, data)
    }

    fn array(&self, stream: &Stream) -> Result<Array, Failure> {
        Ok(Array::from_bytes(
            stream,
            self.dtype,
            &[self.rows, self.cols],
            &u16_bytes(&self.data),
        )?)
    }
}

fn to_bits(dtype: DType, value: f32) -> u16 {
    if dtype == DType::F16 {
        f16::from_f32(value).to_bits()
    } else {
        bf16::from_f32(value).to_bits()
    }
}

fn u16_bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_bits(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

/// FNV-1a (64 bit) of `bytes`.
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The reference kernels, by dtype.
struct Reference {
    kernels: Vec<(DType, saferocm::Function)>,
}

impl Reference {
    fn new(device: &Device) -> Result<Self, Failure> {
        let kernels = reference_sources()
            .into_iter()
            .map(|(dtype, source)| {
                Ok((
                    dtype,
                    device.load_kernel(&source, &KernelCompiler::global())?.0,
                ))
            })
            .collect::<Result<_, Failure>>()?;
        Ok(Self { kernels })
    }

    /// The order's F32 accumulators of `x` (`[m, k]`) times `wᵀ` (`w`
    /// `[n, k]`) as an `[m, n]` array, from zero-padded copies.
    fn accumulators(&self, stream: &Stream, x: &Bits, w: &Bits) -> Result<Array, Failure> {
        let function = &self
            .kernels
            .iter()
            .find(|(dtype, _)| *dtype == x.dtype)
            .ok_or("no reference kernel for the dtype")?
            .1;
        let (rows, inner, xp) = x.padded();
        let (out, inner_w, wp) = w.padded();
        if inner != inner_w || x.cols != w.cols {
            return Err("reference operands differ in k".into());
        }
        let xd = Array::from_bytes(stream, x.dtype, &[rows, inner], &u16_bytes(&xp))?;
        let wd = Array::from_bytes(stream, w.dtype, &[out, inner], &u16_bytes(&wp))?;
        let y = Array::zeros(stream, DType::F32, &[x.rows, out])?;
        let mut args = KernelArgs::new();
        args.input_at(xd.buffer(), 0)?
            .input_at(wd.buffer(), 0)?
            .buffer_at(y.buffer(), 0)?;
        args.value(i32::try_from(x.rows)?)
            .value(i32::try_from(out)?)
            .value(i32::try_from(inner)?);
        let config = LaunchConfig {
            grid: [u32::try_from(out / 16)?, u32::try_from(rows / 16)?, 1],
            block: [32, 1, 1],
            shared_memory_bytes: 0,
        };
        // SAFETY: x is a contiguous [rows, inner] array with rows >= x.rows,
        // w a contiguous [out, inner] array, y a contiguous [x.rows, out]
        // F32 array; out and inner are multiples of 16 and the kernel reads
        // rows below x.rows of x, every row of w and writes rows below
        // x.rows of y.
        unsafe { function.launch(stream, config, &args)? };
        Ok(y.narrow(1, 0, w.rows)?.contiguous(stream)?)
    }
}

/// The product under test of `x` and `w`: its F32 accumulators (the
/// accumulator form) and its 16-bit result.
fn product(stream: &Stream, gemm: &Gemm, x: &Array, w: &Array) -> Result<(Array, Array), Failure> {
    let rows = x.shape()[0];
    let mut accumulators = Array::empty_on(stream, DType::F32, &[rows, w.shape()[0]])?;
    let (_, path) = gemm.linear_into(stream, x, w, None, &mut accumulators)?;
    if !matches!(path, GemmPath::MatrixInstruction { .. }) {
        return Err(format!("the product ran on {path:?}").into());
    }
    let (result, _) = gemm.linear(stream, x, w, None)?;
    Ok((accumulators, result))
}

/// Rows of `got` whose accumulators differ from `want`'s first rows.
fn differing_rows(got: &[u32], want: &[u32], n: usize) -> Vec<usize> {
    got.chunks(n)
        .zip(want.chunks(n))
        .enumerate()
        .filter(|(_, (g, w))| g != w)
        .map(|(row, _)| row)
        .collect()
}

/// Recorded FNV-1a hashes of the order's F32 accumulators (see
/// [`hash_cases`]), from the reference kernel.
const GFX12_WMMA16_HASHES: &[(&str, u64)] = &[
    ("bf16 m=1 n=2048 k=2048", 0xb42d229bca7f0d82),
    ("bf16 m=17 n=2048 k=2048", 0x5a99509da27aec2a),
    ("bf16 m=2048 n=2048 k=2048", 0xe068ffc5c646dee6),
    ("bf16 m=1 n=130 k=1000", 0x8e87f0e8a3164515),
    ("bf16 m=17 n=130 k=1000", 0x9a6be98a8c37ca76),
    ("bf16 m=2048 n=130 k=1000", 0x3fc0142960fab4bd),
    ("bf16 special m=17 n=130 k=40", 0x36ce2a850ec28266),
    ("f16 m=1 n=2048 k=2048", 0x9292b7ad4be2b207),
    ("f16 m=17 n=2048 k=2048", 0xd5858b8f1e75e540),
    ("f16 m=2048 n=2048 k=2048", 0x2ed125c4ca27ba91),
    ("f16 m=1 n=130 k=1000", 0x5764c7c0b57247d3),
    ("f16 m=17 n=130 k=1000", 0x763b7249cff13abd),
    ("f16 m=2048 n=130 k=1000", 0x386d63570a74a273),
    ("f16 special m=17 n=130 k=40", 0xc2ec6a0ac664cb57),
];

fn recorded_hashes(order: MatrixOrder) -> &'static [(&'static str, u64)] {
    match order {
        MatrixOrder::Gfx12Wmma16 => GFX12_WMMA16_HASHES,
        _ => &[],
    }
}

/// The recorded cases: seeded operands of two shapes at 1, 17 and 2,048
/// rows, and one case of special values, for each dtype.
fn hash_cases(dtype: DType) -> Vec<(String, Bits, Bits)> {
    let mut cases = Vec::new();
    for (n, k) in [(2048, 2048), (130, 1000)] {
        let mut rng = Rng(0x5eed_0000 + (n * 10_000 + k) as u64);
        let w = Bits::random(dtype, n, k, 1.0 / (k as f32).sqrt(), &mut rng);
        let x = Bits::random(dtype, 2048, k, 1.0, &mut rng);
        for m in [1, 17, 2048] {
            cases.push((format!("{dtype} m={m} n={n} k={k}"), x.top(m), w.clone()));
        }
    }
    let (m, n, k) = (17, 130, 40);
    let mut rng = Rng(0x5eed_5bec);
    let mut x = Bits::random(dtype, m, k, 1.0, &mut rng);
    let mut w = Bits::random(dtype, n, k, 1.0 / (k as f32).sqrt(), &mut rng);
    let (largest, subnormal) = if dtype == DType::F16 {
        (65504.0, 3.0e-6)
    } else {
        (3.0e38, 2.0e-39)
    };
    x.set(0, 3, f32::NAN);
    x.set(1, 5, f32::INFINITY);
    x.set(1, 6, f32::NEG_INFINITY);
    for p in 0..k {
        x.set(2, p, -0.0);
        x.set(3, p, largest);
        x.set(4, p, subnormal);
        w.set(7, p, subnormal);
    }
    cases.push((format!("{dtype} special m={m} n={n} k={k}"), x, w));
    cases
}

/// Prints a `matrix_order` summary line and records `failure` unless `ok`.
fn report(failures: &mut Vec<String>, ok: bool, line: String, failure: String) {
    println!("SUMMARY matrix_order {line}");
    if !ok {
        failures.push(failure);
    }
}

/// Grouped row projections (`linear_rows`) under the matrix instruction
/// order: the F32 accumulators of every chain (each projection, and the
/// gate and up chains of the gated epilogue) against the reference kernel,
/// and the 16-bit results against the reference rounded by a cast followed
/// by the separate residual addition and gated product. The shapes take
/// whole and partial output tiles, `k` past whole strips of weight steps
/// and a final half step.
fn grouped_rows(
    stream: &Stream,
    gemm: &Gemm,
    reference: &Reference,
    dtype: DType,
    failures: &mut Vec<String>,
) -> Result<(), Failure> {
    let silu = GatedParams {
        activation: GateActivation::Silu,
        gate_upper_bound: None,
        up_absolute_bound: None,
        up_offset: 0.0,
    };
    for k in [2064, 1000] {
        let mut rng = Rng(0x0dde_7000 + k as u64);
        let x = Bits::random(dtype, 1, k, 1.0, &mut rng);
        let ws: Vec<Bits> = [80, 17, 1, 80]
            .iter()
            .map(|&n| Bits::random(dtype, n, k, 1.0 / (k as f32).sqrt(), &mut rng))
            .collect();
        let residual = Bits::random(dtype, 1, 80, 1.0, &mut rng).array(stream)?;
        let xd = x.array(stream)?;
        let wds = ws
            .iter()
            .map(|w| w.array(stream))
            .collect::<Result<Vec<_>, _>>()?;
        let projection = |i: usize| RowProjection {
            weight: &wds[i],
            bias: None,
        };
        let want =
            |i: usize| -> Result<Array, Failure> { reference.accumulators(stream, &x, &ws[i]) };
        let cases: [(&str, Vec<usize>, RowEpilogue<'_>); 3] = [
            ("plain", vec![0, 1, 2], RowEpilogue::Plain),
            ("residual", vec![0], RowEpilogue::Residual(&residual)),
            ("gated", vec![0, 3], RowEpilogue::Gated(silu)),
        ];
        for (label, parts, epilogue) in cases {
            let projections: Vec<RowProjection<'_>> =
                parts.iter().map(|&i| projection(i)).collect();
            let accumulators =
                gemm.linear_rows_accumulators(stream, &xd, &projections, epilogue)?;
            let mut chains = 0;
            for (acc, &i) in accumulators.iter().zip(&parts) {
                chains += usize::from(acc.to_bytes(stream)? != want(i)?.to_bytes(stream)?);
            }
            let rounded = |i: usize| -> Result<Array, Failure> {
                Ok(want(i)?.cast(stream, dtype)?.reshape(&[ws[i].rows])?)
            };
            let outputs = gemm.linear_rows(stream, &xd, &projections, epilogue)?;
            let expected: Vec<Array> = match epilogue {
                RowEpilogue::Plain => parts
                    .iter()
                    .map(|&i| rounded(i))
                    .collect::<Result<_, _>>()?,
                RowEpilogue::Residual(r) => {
                    vec![r.binary(stream, BinaryOp::Add, &rounded(0)?.reshape(&[1, 80])?)?]
                }
                RowEpilogue::Gated(params) => {
                    vec![rounded(0)?.gated_product(stream, &rounded(3)?, &params)?]
                }
                RowEpilogue::Greedy { admitted } => {
                    vec![rounded(0)?.narrow(0, 0, admitted)?.greedy_rows(stream)?]
                }
            };
            let mut results = 0;
            for (got, want) in outputs.iter().zip(&expected) {
                results += usize::from(got.to_bytes(stream)? != want.to_bytes(stream)?);
            }
            report(
                failures,
                chains == 0 && results == 0,
                format!(
                    "grouped dtype={dtype} epilogue={label} k={k} differing_chains={chains} \
                     differing_results={results}"
                ),
                format!("grouped {label} {dtype} k={k}"),
            );
        }
    }
    Ok(())
}

/// F16 and BF16 products in the device's matrix instruction order: the
/// product's F32 accumulators against the reference kernel for row counts
/// that select different kernels and tiles and for a strided, misaligned
/// input, grouped row projections (see [`grouped_rows`]), NaN and
/// infinity confined to their rows,
/// the 16-bit result against the reference rounded by a cast, and the
/// recorded hashes.
fn matrix_order(device: &Device, stream: &Stream) -> Result<(), Failure> {
    let info = device.info();
    let shared = info.limits.max_shared_memory_per_block as usize;
    let Some(order) = device.matrix_order() else {
        println!(
            "SUMMARY matrix_order none processor={} wave={} shared_memory_per_block={shared} \
             needed={}",
            info.gcn_arch_name,
            info.warp_size,
            MatrixOrder::SHARED_MEMORY_PER_BLOCK
        );
        return Ok(());
    };
    let reference = Reference::new(device)?;
    let gemm = Gemm::new(device).with_policy(GemmPolicy::MatrixInstructionOrder);
    let mut failures = Vec::new();
    report(
        &mut failures,
        shared >= MatrixOrder::SHARED_MEMORY_PER_BLOCK,
        format!(
            "shared memory per block {shared}, needed {}",
            MatrixOrder::SHARED_MEMORY_PER_BLOCK
        ),
        "a device with a matrix order lacks the kernels' shared memory".into(),
    );
    for dtype in [DType::BF16, DType::F16] {
        for (n, k) in [(130, 1000), (17, 48)] {
            let mut rng = Rng(0x0dde_0000 + (n * 10_000 + k) as u64);
            let w = Bits::random(dtype, n, k, 1.0 / (k as f32).sqrt(), &mut rng);
            let x = Bits::random(dtype, 129, k, 1.0, &mut rng);
            let want = reference.accumulators(stream, &x, &w)?;
            let want_bits = f32_bits(&want.to_bytes(stream)?);
            let want_rounded = want.cast(stream, dtype)?.to_bytes(stream)?;
            let wd = w.array(stream)?;
            let xd = x.array(stream)?;
            let wide = Bits::random(dtype, 129, k + 3, 1.0, &mut rng);
            let mut strided = x.clone();
            for r in 0..129 {
                strided.data[r * k..(r + 1) * k]
                    .copy_from_slice(&wide.data[r * (k + 3) + 1..r * (k + 3) + 1 + k]);
            }
            let want_strided = f32_bits(
                &reference
                    .accumulators(stream, &strided, &w)?
                    .to_bytes(stream)?,
            );
            let strided_view = wide.array(stream)?.narrow(1, 1, k)?;
            for m in [5, 129] {
                let (acc, _) = product(stream, &gemm, &strided_view.narrow(0, 0, m)?, &wd)?;
                let rows = differing_rows(&f32_bits(&acc.to_bytes(stream)?), &want_strided, n);
                report(
                    &mut failures,
                    rows.is_empty(),
                    format!(
                        "identity_strided dtype={dtype} m={m} n={n} k={k} differing_rows={}",
                        rows.len()
                    ),
                    format!("strided identity {dtype} m={m} n={n} k={k}"),
                );
            }
            for m in [1, 2, 5, 8, 15, 16, 17, 33, 129] {
                let (acc, result) = product(stream, &gemm, &xd.narrow(0, 0, m)?, &wd)?;
                let rows = differing_rows(&f32_bits(&acc.to_bytes(stream)?), &want_bits, n);
                let rounded = result.to_bytes(stream)? == want_rounded[..m * n * 2];
                report(
                    &mut failures,
                    rows.is_empty() && rounded,
                    format!(
                        "identity dtype={dtype} m={m} n={n} k={k} differing_rows={} \
                         result_equal={rounded}",
                        rows.len()
                    ),
                    format!("identity {dtype} m={m} n={n} k={k}"),
                );
            }
            let mut special = x.top(17);
            special.set(3, 5, f32::NAN);
            special.set(9, 7, f32::INFINITY);
            let want_special = f32_bits(
                &reference
                    .accumulators(stream, &special, &w)?
                    .to_bytes(stream)?,
            );
            let (acc, _) = product(stream, &gemm, &special.array(stream)?, &wd)?;
            let got = f32_bits(&acc.to_bytes(stream)?);
            let others: Vec<usize> = differing_rows(&got, &want_bits, n)
                .into_iter()
                .filter(|&row| row != 3 && row != 9)
                .collect();
            let row3_nan = got[3 * n..4 * n]
                .iter()
                .all(|&v| f32::from_bits(v).is_nan());
            let equal = got == want_special;
            report(
                &mut failures,
                equal && others.is_empty() && row3_nan,
                format!(
                    "nan_isolation dtype={dtype} n={n} k={k} equal={equal} \
                     other_rows_changed={} nan_row_all_nan={row3_nan}",
                    others.len()
                ),
                format!("nan isolation {dtype} n={n} k={k}"),
            );
        }
        grouped_rows(stream, &gemm, &reference, dtype, &mut failures)?;
        for (label, x, w) in hash_cases(dtype) {
            let want = fnv1a(&reference.accumulators(stream, &x, &w)?.to_bytes(stream)?);
            let (acc, _) = product(stream, &gemm, &x.array(stream)?, &w.array(stream)?)?;
            let got = fnv1a(&acc.to_bytes(stream)?);
            let recorded = recorded_hashes(order)
                .iter()
                .find(|(l, _)| *l == label)
                .map(|&(_, hash)| hash);
            report(
                &mut failures,
                want == got && recorded == Some(want),
                format!(
                    "hash case=\"{label}\" reference={want:016x} product={got:016x} recorded={}",
                    recorded.map_or("none".into(), |h| format!("{h:016x}"))
                ),
                format!("hash {label}"),
            );
        }
    }
    println!(
        "SUMMARY matrix_order order={order:?} failures={}",
        failures.len()
    );
    if !failures.is_empty() {
        return Err(format!("matrix order checks failed: {}", failures.join(", ")).into());
    }
    Ok(())
}
