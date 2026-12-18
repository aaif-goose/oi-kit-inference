//! Run deterministic generated checkpoints on the selected native device.
#![recursion_limit = "256"]
#[cfg(any(feature = "candle", feature = "mlx", feature = "rocm"))]
use anyhow::{Context, Result};
#[cfg(any(feature = "candle", feature = "mlx", feature = "rocm"))]
use clap::{Parser, ValueEnum};
#[cfg(any(feature = "candle", feature = "mlx", feature = "rocm"))]
use oi_kit_inference_core::DevicePlan;
#[cfg(any(feature = "candle", feature = "mlx", feature = "rocm"))]
use std::sync::OnceLock;

#[cfg(feature = "candle")]
#[path = "support/generated_checkpoints/candle_backend.rs"]
mod candle_backend;
#[cfg(feature = "mlx")]
#[path = "support/generated_checkpoints/mlx_backend.rs"]
mod mlx_backend;
#[cfg(feature = "rocm")]
#[path = "support/generated_checkpoints/rocm_backend.rs"]
mod rocm_backend;

#[cfg(all(feature = "mlx", feature = "distributed"))]
#[path = "support/generated_checkpoints/ring.rs"]
mod ring;

#[cfg(feature = "candle")]
mod candle {
    use super::candle_backend as backend;
    include!("support/generated_checkpoints/realtime.rs");
    include!("support/generated_checkpoints/suite.rs");
}

#[cfg(feature = "mlx")]
mod mlx {
    use super::mlx_backend as backend;
    include!("support/generated_checkpoints/realtime.rs");
    include!("support/generated_checkpoints/suite.rs");
}

#[cfg(feature = "rocm")]
mod rocm {
    use super::rocm_backend as backend;
    include!("support/generated_checkpoints/no_realtime.rs");
    include!("support/generated_checkpoints/suite.rs");
}

#[cfg(any(feature = "candle", feature = "mlx", feature = "rocm"))]
static DEVICE: OnceLock<DevicePlan> = OnceLock::new();

#[cfg(any(feature = "candle", feature = "mlx", feature = "rocm"))]
#[derive(Clone, Copy, ValueEnum)]
enum Backend {
    Candle,
    Mlx,
    Rocm,
}

#[cfg(any(feature = "candle", feature = "mlx", feature = "rocm"))]
impl Backend {
    const fn name(self) -> &'static str {
        match self {
            Self::Candle => "candle",
            Self::Mlx => "mlx",
            Self::Rocm => "rocm",
        }
    }

    fn check(self) -> Result<()> {
        match self {
            #[cfg(feature = "candle")]
            Self::Candle => candle_backend::open_context().map(drop),
            #[cfg(not(feature = "candle"))]
            Self::Candle => anyhow::bail!("this example was built without Candle"),
            #[cfg(feature = "mlx")]
            Self::Mlx => mlx_backend::open_context().map(drop),
            #[cfg(not(feature = "mlx"))]
            Self::Mlx => anyhow::bail!("this example was built without MLX"),
            #[cfg(feature = "rocm")]
            Self::Rocm => rocm_backend::open_context().map(drop),
            #[cfg(not(feature = "rocm"))]
            Self::Rocm => anyhow::bail!("this example was built without ROCm"),
        }
    }

    fn run(self, _args: &Args) -> Result<()> {
        match self {
            #[cfg(feature = "candle")]
            Self::Candle => candle::run(_args),
            #[cfg(not(feature = "candle"))]
            Self::Candle => anyhow::bail!("this example was built without Candle"),
            #[cfg(feature = "mlx")]
            Self::Mlx => mlx::run(_args),
            #[cfg(not(feature = "mlx"))]
            Self::Mlx => anyhow::bail!("this example was built without MLX"),
            #[cfg(feature = "rocm")]
            Self::Rocm => rocm::run(_args),
            #[cfg(not(feature = "rocm"))]
            Self::Rocm => anyhow::bail!("this example was built without ROCm"),
        }
    }
}

#[cfg(any(feature = "candle", feature = "mlx", feature = "rocm"))]
#[derive(Parser)]
struct Args {
    #[arg(required_unless_present_any = ["list_families", "check_device"])]
    recipe: Option<String>,
    /// Print the registered architecture families as JSON.
    #[arg(long, conflicts_with = "recipe")]
    list_families: bool,
    /// Open the requested device before starting a batch.
    #[arg(long, conflicts_with_all = ["recipe", "list_families"])]
    check_device: bool,
    #[arg(long)]
    backend: Option<Backend>,
    #[arg(long)]
    device: Option<String>,
    #[arg(long, requires = "recipe")]
    family: Option<String>,
    #[arg(long, requires = "recipe")]
    format: Option<String>,
    #[arg(long, requires = "recipe")]
    quantization: Option<String>,
    /// Expected coverage from the catalog.
    #[arg(long, requires = "recipe")]
    workload: Option<String>,
    /// Whether the catalog selects this recipe for additional loopback execution.
    #[arg(long, requires = "recipe", action = clap::ArgAction::Set)]
    ring_eligible: Option<bool>,
    /// Whether a non-GGUF recipe also builds a GGUF target.
    #[arg(long, requires = "recipe", action = clap::ArgAction::Set)]
    gguf_target: Option<bool>,
    /// Run a compatible case across MLX Ring ranks as TENSORxPIPELINExEXPERT.
    #[cfg(all(feature = "mlx", feature = "distributed"))]
    #[arg(long, requires = "recipe")]
    ring: Option<String>,
    #[cfg(all(feature = "mlx", feature = "distributed"))]
    #[arg(long, hide = true, requires = "ring")]
    ring_workdir: Option<std::path::PathBuf>,
}

#[cfg(any(feature = "candle", feature = "mlx", feature = "rocm"))]
fn selected_device() -> Result<&'static DevicePlan> {
    DEVICE
        .get()
        .context("generated checkpoint device was not initialized")
}

#[cfg(any(feature = "candle", feature = "mlx", feature = "rocm"))]
fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Error: {error:?}");
            eprintln!("GENERATED_CHECKPOINT_FAILED");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(any(feature = "candle", feature = "mlx", feature = "rocm"))]
fn run() -> Result<()> {
    let args = Args::parse();
    if args.list_families {
        use oi_kit_inference_architectures::configuration::ModelKind;
        println!(
            "{}",
            serde_json::to_string(&ModelKind::ALL.map(ModelKind::canonical_name))?
        );
        return Ok(());
    }
    let backend = args.backend.unwrap_or(if cfg!(feature = "candle") {
        Backend::Candle
    } else if cfg!(feature = "mlx") {
        Backend::Mlx
    } else {
        Backend::Rocm
    });
    let recipe = args.recipe.as_deref().unwrap_or_default();
    let voicechat = recipe.starts_with("voicechat-facade-");
    let ring_eligible = recipe.starts_with("flash-next-dflash2-gguf-") || voicechat;
    if let Some(planned) = args.ring_eligible {
        anyhow::ensure!(
            planned == ring_eligible,
            "catalog Ring eligibility {planned} differs from recipe {ring_eligible}"
        );
    }
    #[cfg(all(feature = "mlx", feature = "distributed"))]
    if let Some(topology) = &args.ring {
        anyhow::ensure!(
            matches!(backend, Backend::Mlx) && ring_eligible,
            "Ring checkpoint execution requires an MLX Flash Next DFlash2 or VoiceChat facade case"
        );
        match &args.ring_workdir {
            Some(workdir) => ring::select_rank(topology, workdir.clone())?,
            None => return ring::launch(topology, voicechat),
        }
    }
    let device = args.device.as_deref().unwrap_or(match backend {
        Backend::Rocm => "gpu:0",
        Backend::Candle | Backend::Mlx => "cpu:0",
    });
    DEVICE
        .set(DevicePlan::new(backend.name(), device)?)
        .map_err(|_| anyhow::anyhow!("duplicate generated checkpoint device"))?;
    if args.check_device {
        return backend.check();
    }
    backend.run(&args)
}

#[cfg(any(feature = "candle", feature = "mlx", feature = "rocm"))]
fn selected_ring_rank() -> Option<oi_kit_inference_core::ParallelRankTopology> {
    #[cfg(all(feature = "mlx", feature = "distributed"))]
    return ring::rank();
    #[cfg(not(all(feature = "mlx", feature = "distributed")))]
    None
}

#[cfg(not(any(feature = "candle", feature = "mlx", feature = "rocm")))]
fn main() -> std::process::ExitCode {
    eprintln!("generated_checkpoint requires the candle, mlx or rocm feature");
    std::process::ExitCode::FAILURE
}
