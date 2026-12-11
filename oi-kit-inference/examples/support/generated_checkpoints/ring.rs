use anyhow::{ensure, Context, Result};
use oi_kit_inference_core::{ParallelRankTopology, ParallelTopology};
use std::{
    net::TcpListener,
    path::Path,
    process::{Child, Command},
    sync::OnceLock,
    time::{Duration, Instant},
};

static RANK: OnceLock<ParallelRankTopology> = OnceLock::new();

fn topology(value: &str) -> Result<ParallelTopology> {
    let axes = value
        .split('x')
        .map(str::parse)
        .collect::<Result<Vec<usize>, _>>()?;
    let [tensor, pipeline, expert] = axes.as_slice() else {
        anyhow::bail!("expected Ring topology TENSORxPIPELINExEXPERT");
    };
    let topology = ParallelTopology::new(*tensor, *pipeline, *expert, 1)?;
    ensure!(
        topology.world_size() > 1,
        "Ring requires more than one rank"
    );
    Ok(topology)
}

pub(super) fn rank() -> Option<ParallelRankTopology> {
    RANK.get().copied()
}

pub(super) fn select_rank(value: &str) -> Result<()> {
    let global_rank = std::env::var("MLX_RANK")?.parse()?;
    let rank = ParallelRankTopology::new(topology(value)?, global_rank)?;
    RANK.set(rank)
        .map_err(|_| anyhow::anyhow!("duplicate Ring rank"))
}

pub(super) fn prepare_shared(root: &Path, write: impl FnOnce() -> Result<()>) -> Result<()> {
    let Some(rank) = rank() else {
        return write();
    };
    let marker = root.join("checkpoint.ready");
    if rank.global_rank() == 0 {
        write()?;
        std::fs::write(marker, [])?;
    } else {
        let deadline = Instant::now() + Duration::from_secs(30);
        while !marker.is_file() {
            ensure!(
                Instant::now() < deadline,
                "timed out waiting for the generated checkpoint"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    Ok(())
}

struct RankProcess(Child);

impl Drop for RankProcess {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

pub(super) fn launch(value: &str) -> Result<()> {
    let ranks = topology(value)?.world_size();
    ensure!(
        safemlx::distributed::is_available(safemlx::distributed::Backend::Ring),
        "MLX Ring is unavailable"
    );
    let scratch = tempfile::tempdir()?;
    let listeners = (0..ranks)
        .map(|_| TcpListener::bind(("127.0.0.1", 0)))
        .collect::<Result<Vec<_>, _>>()?;
    let hosts = listeners
        .iter()
        .map(|listener| Ok([listener.local_addr()?.to_string()]))
        .collect::<Result<Vec<_>>>()?;
    let hostfile = scratch.path().join("hosts.json");
    std::fs::write(&hostfile, serde_json::to_vec(&hosts)?)?;
    drop(listeners);
    let executable = std::env::current_exe()?;
    let mut processes = (0..ranks)
        .map(|rank| {
            let child = Command::new(&executable)
                .args(std::env::args_os().skip(1))
                .arg("--ring-workdir")
                .arg(scratch.path())
                .env("MLX_RANK", rank.to_string())
                .env("MLX_HOSTFILE", &hostfile)
                .spawn()
                .with_context(|| format!("starting Ring rank {rank}"))?;
            Ok(RankProcess(child))
        })
        .collect::<Result<Vec<_>>>()?;
    let deadline = Instant::now() + Duration::from_secs(180);
    loop {
        let mut finished = 0;
        for (rank, child) in processes.iter_mut().enumerate() {
            if let Some(status) = child.0.try_wait()? {
                ensure!(
                    status.success(),
                    "generated checkpoint rank {rank} exited with {status}"
                );
                finished += 1;
            }
        }
        if finished == ranks {
            return Ok(());
        }
        ensure!(
            Instant::now() < deadline,
            "generated checkpoint Ring run exceeded its deadline"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}
