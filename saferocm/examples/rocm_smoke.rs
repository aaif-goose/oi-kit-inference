//! ROCm runtime smoke test.
//!
//! ```text
//! cargo run -p saferocm --example rocm_smoke                       # device checks
//! cargo run -p saferocm --example rocm_smoke -- --compile-only gfx1201 gfx1150
//! ```
//!
//! Exit status: 0 on success, 1 on failure, 3 when no ROCm device is
//! present (device mode only). Lines starting with `SUMMARY` are what
//! `scripts/rocm-gpu-check.sh` collects into its summary.

use std::process::ExitCode;
use std::time::Instant;

use half::{bf16, f16};
use saferocm::{
    kernels, sys, CacheOutcome, DType, Device, DeviceBuffer, Gemm, GemmPath, GemmPolicy,
    KernelCompiler, MatmulSpec, PinnedBuffer, Stream,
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
        for source in kernels::shipped_sources()? {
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
    let stream = Stream::new(device)?;

    transfers_and_kernel(device, &stream)?;
    events_and_retirement(device, &stream)?;
    gemms(device, &stream)?;
    let stats = device.memory_stats();
    println!("SUMMARY allocator {stats:?}");
    Ok(())
}

fn transfers_and_kernel(device: &Device, stream: &Stream) -> Result<(), Failure> {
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
    let (_, first) = kernels::axpy_f32(stream, &cold, 2.0, &dx, &dy, n)?;
    let (_, second) = kernels::axpy_f32(stream, &cold, 2.0, &dx, &dy, n)?;
    let warm = KernelCompiler::new(Some(dir.clone()));
    let started = Instant::now();
    let (_, third) = kernels::axpy_f32(stream, &warm, 2.0, &dx, &dy, n)?;
    let disk_ms = started.elapsed().as_secs_f64() * 1e3;
    println!(
        "SUMMARY hiprtc first={} memory={} disk={} (disk load+launch {disk_ms:.1} ms)",
        describe(first),
        describe(second),
        describe(third)
    );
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

    // Cross-stream ordering: the second stream waits for the first.
    let second = Stream::new(device)?;
    let buffer = device.allocate_elements::<f32>(1024)?;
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

fn reference(spec: &MatmulSpec, a: &[f32], b: &[f32], c0: &[f32]) -> Vec<f32> {
    let (m, n, k) = (spec.m, spec.n, spec.k);
    let mut c = c0.to_vec();
    for z in 0..spec.batch {
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for p in 0..k {
                    let av = if spec.transpose_a {
                        a[z * m * k + p * m + i]
                    } else {
                        a[z * m * k + i * k + p]
                    };
                    let bv = if spec.transpose_b {
                        b[z * k * n + j * k + p]
                    } else {
                        b[z * k * n + p * n + j]
                    };
                    acc += f64::from(av) * f64::from(bv);
                }
                let index = z * m * n + i * n + j;
                c[index] = spec.alpha * acc as f32 + spec.beta * c0[index];
            }
        }
    }
    c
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
    match auto.hipblaslt_version() {
        Ok(version) => println!("SUMMARY hipblaslt version={version}"),
        Err(error) => println!("SUMMARY hipblaslt unavailable error={error}"),
    }
    let fallback = Gemm::new(device).with_policy(GemmPolicy::FallbackOnly);
    let mut rng = Rng(0x5eed);
    for dtype in DType::GEMM {
        let (atol, rtol) = match dtype {
            DType::F32 => (1e-4, 1e-4),
            DType::F16 => (2e-2, 1e-2),
            _ => (1e-1, 2e-2),
        };
        for &(m, n, k, batch, ta, tb) in shapes {
            let mut spec = MatmulSpec::new(dtype, m, n, k);
            spec.batch = batch;
            spec.transpose_a = ta;
            spec.transpose_b = tb;
            spec.alpha = 0.75;
            spec.beta = 0.5;
            let a: Vec<f32> = (0..batch * m * k).map(|_| rng.next()).collect();
            let b: Vec<f32> = (0..batch * k * n).map(|_| rng.next()).collect();
            let c: Vec<f32> = (0..batch * m * n).map(|_| rng.next()).collect();
            let da = device.allocate(a.len() * dtype.size())?;
            let db = device.allocate(b.len() * dtype.size())?;
            let a = upload_as(stream, dtype, &a, &da)?;
            let b = upload_as(stream, dtype, &b, &db)?;
            for (label, gemm) in [("auto", &auto), ("fallback", &fallback)] {
                let dc = device.allocate(c.len() * dtype.size())?;
                let c0 = upload_as(stream, dtype, &c, &dc)?;
                let expected = reference(&spec, &a, &b, &c0);
                let started = Instant::now();
                let outcome = gemm.matmul(stream, &spec, &da, &db, &dc);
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
