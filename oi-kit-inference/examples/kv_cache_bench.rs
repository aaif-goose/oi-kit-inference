//! Paired Metal benchmark. Replay identical text on a fresh paged session for
//! each encoding. Compare next-token distributions against that backend's dense run.
use anyhow::{ensure, Context, Result};
use clap::Parser;
use oi_kit_inference::api::{inspect_artifact, ArtifactSource};
use oi_kit_inference_core::{
    DevicePlan, ExecutionPlan, InputModality, KvCompression, KvEncoding::*, PagedStatePlan,
    PreparedInputPart, PreparedInputPayload,
};
use oi_kit_inference_nn::Tensor;
use oi_kit_inference_runtime::text_session_driver::{
    PreparedTextDriver, PreparedTextPrompt, TextPromptView,
};
use std::{path::PathBuf, time::Instant};

#[derive(Parser)]
struct Args {
    /// SafeTensors directory or GGUF file with tokenizer metadata.
    checkpoint: PathBuf,
    /// Maximum tokens in each contiguous prefill submission.
    #[arg(long, default_value_t = 2048)]
    chunk: usize,
    /// Select a subset of cache codecs. Dense is always measured first.
    #[arg(long,value_delimiter=',',value_parser=["int8","int4","tq4","tq3","prod4","k8v4","k8h4","k8h3","kh3","h4h3","h4","h3","k8t4","k8t3","kt3","t4t3"])]
    codecs: Vec<String>,
    /// Stage full-attention prefill until the first single-token update.
    #[arg(long)]
    defer: bool,
    #[arg(long, default_value_t = 16384)]
    budget_mib: u32,
    /// Plain UTF-8 text with enough tokens for prefill, warmup, decode and one label.
    text: PathBuf,
    #[arg(long, default_value_t = 256)]
    prefill: usize,
    #[arg(long, default_value_t = 32)]
    decode: usize,
    #[arg(long, default_value_t = 4)]
    warmup: usize,
    /// Page size override. Zero selects adaptive paging.
    #[arg(long, default_value_t = 0)]
    page: u32,
    #[arg(long, default_value_t = 3)]
    repeats: usize,
    #[arg(long, default_value = "both")]
    backend: String,
}
struct Sample {
    first_decode: f64,
    prefill_bytes: u64,
    prefill_conversions: u64,
    prefill: f64,
    decode: f64,
    rows: Vec<Vec<f32>>,
    retained: u64,
    peak: u64,
    tables: u64,
    direct: u64,
    fused: u64,
    native: u64,
    scratch: u64,
}

fn sample(args: &Args, backend: &str, ids: &[u32], compression: KvCompression) -> Result<Sample> {
    let plan = ExecutionPlan::fully_resident(DevicePlan::new(backend, "metal:0")?)
        .with_paged_state(PagedStatePlan::new(
            args.page,
            u64::from(args.budget_mib) << 20,
            0,
        )?)
        .with_kv_compression(compression)
        .with_kv_compression_schedule(if args.defer && !compression.is_dense() {
            oi_kit_inference_core::KvCompressionSchedule::AfterPrefill
        } else {
            Default::default()
        });
    let artifact = inspect_artifact(&ArtifactSource::new(&args.checkpoint))?;
    macro_rules! load {
        ($factory:expr,$driver:ty) => {{
            let factory = $factory;
            let selected = oi_kit_inference_core::select_execution_plan_target(
                &factory, &plan, artifact, None,
            )?;
            oi_kit_inference_core::realize_execution_plan_target(&factory, &plan, selected)?
                .install::<$driver>()?
        }};
    }
    macro_rules! replay {
        ($runtime:ident,$tokens:expr,$part:expr,$scores:expr) => {{
            let tokens = $tokens;
            let mut first = None;
            let mut prefill = 0.;
            for chunk in ids[..args.prefill].chunks(args.chunk) {
                let parts = [$part(tokens(chunk)?)?];
                let start = Instant::now();
                first = Some(
                    $runtime
                        .prefill(PreparedTextPrompt::from(TextPromptView::new(&parts)))?
                        .wait()?,
                );
                prefill += start.elapsed().as_secs_f64();
            }
            let first = first.context("missing prefill")?;
            let mut rows = vec![$scores(first)?];
            let before = $runtime
                .session()
                .cache_residency_report()?
                .context("missing prefill report")?;
            let mut first_decode = 0.;
            let mut elapsed = 0.;
            for (step, id) in ids[args.prefill..ids.len() - 1].iter().enumerate() {
                let input = tokens(std::slice::from_ref(id))?;
                let start = Instant::now();
                let output = $runtime.decode(input)?.wait()?;
                if step == 0 {
                    first_decode = start.elapsed().as_secs_f64();
                }
                if step >= args.warmup {
                    elapsed += start.elapsed().as_secs_f64();
                }
                rows.push($scores(output)?);
            }
            let report = $runtime
                .session()
                .cache_residency_report()?
                .context("missing paged cache report")?;
            ensure!(
                report.logical_cached_tokens == (ids.len() - 1) as u64,
                "cache frontier {} does not match replay length {}",
                report.logical_cached_tokens,
                ids.len() - 1
            );
            ensure!(report.current_device_bytes > 0, "no paged cache storage");
            ensure!(
                compression.is_dense()
                    || (report.kv_direct_blocks > 0
                        && report.kv_native_conversions > 0
                        && report.kv_host_conversions == 0),
                "expected device-only KV conversion"
            );
            Ok(Sample {
                first_decode,
                prefill_bytes: before.current_device_bytes,
                prefill_conversions: before.kv_native_conversions,
                direct: report.kv_direct_blocks,
                fused: report.kv_fused_pages,
                native: report.kv_native_conversions,
                tables: report.kv_transform_bytes,
                scratch: report.attention_scratch_peak_bytes,
                prefill,
                decode: elapsed,
                rows,
                retained: report.current_device_bytes,
                peak: report.peak_device_bytes,
            })
        }};
    }
    if backend == "candle" {
        use oi_kit_inference_backend_candle::{CandleBackendFactory, CandleContext, CandleTensor};
        let mut runtime = load!(CandleBackendFactory::for_device(plan.device())?,PreparedTextDriver<CandleContext,CandleContext>);
        let queue = runtime.backend().clone();
        replay!(
            runtime,
            |s: &[u32]| CandleTensor::from_i32_slice(
                &s.iter().map(|&x| x as i32).collect::<Vec<_>>(),
                &[1, s.len() as i32],
                &queue
            ),
            |t| PreparedInputPart::new_with_extents(
                InputModality::Text,
                PreparedInputPayload::TokenIds(t),
                [],
                []
            ),
            |x: <CandleContext as oi_kit_inference_core::backend::TextSessionNative<
                CandleContext,
            >>::Output|
             -> Result<Vec<f32>> {
                Ok(x.into_scores().context("no logits")?.to_f32_vec(&queue)?)
            }
        )
    } else {
        use oi_kit_inference_backend_mlx::{
            backend::{runtime::media::input::token_ids_part, MlxBackend},
            native::MlxSessionMechanisms,
            MlxBackendFactory,
        };
        use oi_kit_inference_core::backend::TextSessionNative;
        let mut runtime = load!(
            MlxBackendFactory::default(),
            PreparedTextDriver<MlxBackend<'static>, MlxSessionMechanisms>
        );
        let queue =
            <MlxSessionMechanisms as TextSessionNative<_>>::context(runtime.backend()).clone();
        replay!(
            runtime,
            |s: &[u32]| Ok::<_, anyhow::Error>(safemlx::Array::from_slice(s, &[1, s.len() as i32])),
            |t| token_ids_part(&t),
            |x: <MlxSessionMechanisms as TextSessionNative<MlxBackend<'static>>>::Output| -> Result<Vec<f32>> {
                Ok(x.into_scores().context("no logits")?.to_f32_vec(&queue)?)
            }
        )
    }
}

fn distribution(row: &[f32]) -> Result<(usize, Vec<f64>)> {
    ensure!(row.iter().all(|v| v.is_finite()), "nonfinite score");
    let best = (0..row.len())
        .max_by(|&a, &b| row[a].total_cmp(&row[b]))
        .context("empty vocabulary")?;
    let sum = row
        .iter()
        .map(|&x| f64::from(x - row[best]).exp())
        .sum::<f64>()
        .ln();
    Ok((
        best,
        row.iter()
            .map(|&x| f64::from(x - row[best]) - sum)
            .collect(),
    ))
}

fn main() -> Result<()> {
    let mut args = Args::parse();
    if args.page == 0 {
        args.page = PagedStatePlan::adaptive(args.prefill, u64::from(args.budget_mib) << 20, 0)?
            .block_size_tokens;
    }
    ensure!(
        matches!(args.backend.as_str(), "mlx" | "candle" | "both")
            && args.prefill > 0
            && args.chunk > 0
            && args.decode > 0
            && args.repeats > 0,
        "invalid benchmark arguments"
    );
    let tokenizer = oi_kit_inference::api::load_tokenizer(&args.checkpoint)?;
    let tokens = tokenizer
        .encode(std::fs::read_to_string(&args.text)?, false)
        .map_err(anyhow::Error::msg)?;
    let ids = tokens
        .get_ids()
        .get(..args.prefill + args.warmup + args.decode + 1)
        .context("text too short")?;
    for backend in ["mlx", "candle"] {
        if args.backend != "both" && args.backend != backend {
            continue;
        }
        let mut reference = Vec::new();
        for (name, keys, values) in [
            ("dense", Dense, Dense),
            ("int8", AffineInt8, AffineInt8),
            ("int4", AffineInt4, AffineInt4),
            ("tq4", TurboQuant4, TurboQuant4),
            ("tq3", TurboQuant3, TurboQuant3),
            ("prod4", TurboQuantProd4, TurboQuant3),
            ("k8v4", AffineInt8, AffineInt4),
            ("k8h4", AffineInt8, Hadamard4),
            ("k8h3", AffineInt8, Hadamard3),
            ("kh3", Dense, Hadamard3),
            ("h4h3", Hadamard4, Hadamard3),
            ("h4", Hadamard4, Hadamard4),
            ("h3", Hadamard3, Hadamard3),
            ("k8t4", AffineInt8, TurboQuant4),
            ("k8t3", AffineInt8, TurboQuant3),
            ("kt3", Dense, TurboQuant3),
            ("t4t3", TurboQuant4, TurboQuant3),
        ] {
            let compression = KvCompression { keys, values };
            if !compression.is_dense()
                && !args.codecs.is_empty()
                && !args.codecs.iter().any(|c| c == name)
            {
                continue;
            }
            for run in 0..args.repeats {
                let s = sample(&args, backend, ids, compression)?;
                let vocab = s.rows.last().unwrap().len();
                ensure!(vocab > 0, "missing logits");
                let mut first_kl = 0.;
                let mut first_match = 0;
                let mut kl = 0.;
                let mut matches = 0;
                let mut loss = 0.;
                for (i, (row, &label)) in s.rows.iter().zip(&ids[args.prefill..]).enumerate() {
                    ensure!(
                        row.len() >= vocab && row.len() % vocab == 0 && (label as usize) < vocab,
                        "bad vocabulary shape"
                    );
                    let (best, logp) = distribution(&row[row.len() - vocab..])?;
                    if compression.is_dense() && run == 0 {
                        reference.push((best, logp.clone()));
                    }
                    let (target, base) = &reference[i];
                    ensure!(logp.len() == base.len(), "vocabulary changed");
                    kl += base
                        .iter()
                        .zip(&logp)
                        .map(|(&p, &q)| p.exp() * (p - q))
                        .sum::<f64>();
                    matches += usize::from(best == *target);
                    if i == 0 {
                        first_kl = kl;
                        first_match = matches;
                    }
                    loss -= logp[label as usize];
                }
                let count = s.rows.len() as f64;
                println!(
                    "{}",
                    serde_json::json!({
                        "profile": name,
                        "deferred": args.defer&&!compression.is_dense(),
                        "budget_mib": args.budget_mib,
                        "prefill_cache_bytes": s.prefill_bytes,
                        "prefill_conversions": s.prefill_conversions,
                        "first_decode_ms": 1000.*s.first_decode,
                        "prefill_first_ms": 1000.*(s.prefill+s.first_decode),
                        "decode_kl": (kl-first_kl)/(count-1.),
                        "decode_matches": matches-first_match,
                        "checkpoint": args.checkpoint,
                        "chunk": args.chunk,
                        "page": args.page,
                        "warmup": args.warmup,
                        "backend": backend,
                        "encoding": compression,
                        "run": run,
                        "prefill_tokens": args.prefill,
                        "decode_tokens": args.decode,
                        "prefill_tps": args.prefill as f64/s.prefill,
                        "decode_tps": args.decode as f64/s.decode,
                        "cache_bytes": s.retained,
                        "peak_cache_bytes": s.peak,
                        "table_bytes": s.tables,
                        "direct_blocks": s.direct,"fused_pages":s.fused,
                        "native_conversions": s.native,
                        "peak_attention_scratch": s.scratch,
                        "score_rows": s.rows.len(),
                        "top1_matches": matches,
                        "mean_kl": kl/count,
                        "nll": loss/count
                    })
                );
            }
        }
    }
    Ok(())
}
