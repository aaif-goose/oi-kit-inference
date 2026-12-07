//! Local artifact discovery for optional automatic draft candidates.
use super::*;
use oi_kit_inference_architectures::external_assistant::registered_assistant_sidecar;
use oi_kit_inference_core::automatic::AutomaticSidecar;

pub(super) type Selection<'a> = dyn Fn(
        &TextArtifactInspection,
        &ExecutionPlan,
    ) -> std::result::Result<Option<AutomaticSidecar>, String>
    + 'a;

pub(super) fn discover(
    target: &ResolvedModel,
    artifact: &TextArtifactInspection,
    require_same_revision: bool,
) -> Result<Option<PathBuf>> {
    if artifact
        .architecture_plan()
        .external_assistant_target_profile()
        .is_none()
    {
        return Ok(None);
    }
    let cache_dir = resolve_cache_dir();
    let Some(gguf) = artifact.gguf_checkpoint() else {
        let local = registered_assistant_sidecar(&target.path)?;
        if local.is_some() || require_same_revision {
            return Ok(local);
        }
        return match &target.repository {
            Some(repo) => sibling_assistant(&cache_dir, repo),
            None => Ok(None),
        };
    };
    let parent = target.path.parent().context("missing target directory")?;
    let local = if let (Some(repo), Some(revision)) = (&target.repository, &target.commit_hash) {
        let scan = scan_repo(&cache_dir, RepoType::Model, repo)?;
        scan.repo
            .and_then(|repo| {
                repo.revisions
                    .into_iter()
                    .find(|r| r.commit_hash == *revision)
            })
            .map(|r| select_unique_cached_gguf(&r, CachedGgufRole::SpeculativeDraft))
            .transpose()?
            .flatten()
    } else {
        let paths = fs::read_dir(parent)?
            .map(|e| e.map(|e| e.path()))
            .collect::<std::io::Result<Vec<_>>>()?;
        select_unique_gguf_paths(
            paths.iter().map(PathBuf::as_path),
            CachedGgufRole::SpeculativeDraft,
        )?
    };
    if local.is_some() || require_same_revision {
        return Ok(local);
    }
    if let Some(repo) = gguf
        .metadata()
        .get("general.source.repo_url")
        .and_then(|v| v.as_str())
        .and_then(|url| url.strip_prefix("https://huggingface.co/"))
    {
        return publisher_sidecar(&cache_dir, repo.trim_end_matches('/'));
    }
    // Conversions may omit a publisher repository ID but retain its basename.
    // Search only cached repositories with that exact final component.
    let Some(name) = gguf
        .metadata()
        .get("general.basename")
        .and_then(|v| v.as_str())
    else {
        return Ok(None);
    };
    if !cache_dir.is_dir() {
        return Ok(None);
    }
    let mut found = None;
    for entry in fs::read_dir(&cache_dir)? {
        let entry = entry?;
        let filename = entry.file_name();
        let Some((owner, repo)) = filename
            .to_str()
            .and_then(|s| s.strip_prefix("models--"))
            .and_then(|s| s.split_once("--"))
        else {
            continue;
        };
        if !repo.eq_ignore_ascii_case(name) {
            continue;
        }
        if let Some(path) = publisher_sidecar(&cache_dir, &format!("{owner}/{repo}"))? {
            if found.replace(path).is_some() {
                bail!("multiple cached publisher sidecars match {name}; select one with --draft-model");
            }
        }
    }
    Ok(found)
}

fn publisher_sidecar(cache: &Path, id: &str) -> Result<Option<PathBuf>> {
    let Some(repo) = scan_repo(cache, RepoType::Model, id)?.repo else {
        return Ok(None);
    };
    let revision = select_revision(&repo.revisions, None)?;
    if let Some(sidecar) = registered_assistant_sidecar(&revision.snapshot_path)? {
        return Ok(Some(sidecar));
    }
    sibling_assistant(cache, id)
}

/// Publishers can distribute the assistant as a separate same-owner repository.
fn sibling_assistant(cache: &Path, target_repo: &str) -> Result<Option<PathBuf>> {
    let Some(repo) = scan_repo(cache, RepoType::Model, &format!("{target_repo}-assistant"))?.repo
    else {
        return Ok(None);
    };
    let snapshot = &select_revision(&repo.revisions, None)?.snapshot_path;
    Ok(snapshot
        .join("config.json")
        .is_file()
        .then(|| snapshot.clone()))
}
