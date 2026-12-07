//! Local chat checkpoints indexed by their OpenAI model identifiers.
use anyhow::{Context, Result};
use hf_cache_reader::{resolve_cache_dir, scan_cache, CachedFile, RepoType};
use oi_kit_inference::api::{inspect_artifact, ArtifactSource, PreparedTextModel};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use crate::{gguf_role_matches, strip_gguf_shard_suffix, CachedGgufRole, ResolvedModel};

pub(super) fn cached_models() -> Result<BTreeMap<String, ResolvedModel>> {
    let root = resolve_cache_dir();
    let cache = scan_cache(&root).with_context(|| format!("scanning {}", root.display()))?;
    for warning in cache.warnings {
        eprintln!(
            "Cache scan warning at {}: {}",
            warning.path.display(),
            warning.message
        );
    }
    let mut models = BTreeMap::new();
    for mut repo in cache.repos {
        if repo.repo_type != RepoType::Model {
            continue;
        }
        // A partial or unsupported snapshot must not hide a usable older copy.
        repo.revisions.sort_by_key(|r| {
            std::cmp::Reverse((r.refs.iter().any(|name| name == "main"), r.last_modified))
        });
        let mut variants = BTreeMap::new();
        for revision in repo.revisions {
            for file in revision.files {
                let Some((id, path)) = checkpoint(&repo.repo_id, &revision.snapshot_path, &file)
                else {
                    continue;
                };
                if variants.contains_key(&id) {
                    continue;
                }
                match has_chat_template(&path) {
                    Ok(true) => {
                        variants.insert(
                            id,
                            ResolvedModel {
                                path,
                                repository: Some(repo.repo_id.clone()),
                                commit_hash: Some(revision.commit_hash.clone()),
                            },
                        );
                    }
                    Ok(_) => {}
                    Err(error) => eprintln!("Skipping {}: {error}", path.display()),
                }
            }
        }
        if variants.len() == 1
            && variants
                .values()
                .next()
                .is_some_and(|model| model.path.is_file())
        {
            let (_, path) = variants.pop_first().expect("single GGUF checkpoint");
            models.insert(repo.repo_id, path);
        } else {
            models.extend(variants);
        }
    }
    Ok(models)
}

fn checkpoint(repo: &str, snapshot: &Path, file: &CachedFile) -> Option<(String, PathBuf)> {
    let relative = &file.relative_path;
    if relative.file_name()? == "config.json" {
        let folder = relative.parent()?;
        let path = snapshot.join(folder);
        if !path.join("model.safetensors").is_file()
            && !path.join("model.safetensors.index.json").is_file()
        {
            return None;
        }
        let id = if folder.as_os_str().is_empty() {
            repo.to_owned()
        } else {
            format!("{repo}#{}", folder.display())
        };
        return Some((id, path));
    }
    if !relative.extension()?.eq_ignore_ascii_case("gguf") {
        return None;
    }
    let (stem, first) = strip_gguf_shard_suffix(relative.file_stem()?.to_str()?);
    (first && gguf_role_matches(stem, CachedGgufRole::Target)).then(|| {
        (
            format!("{repo}:{}", relative.display()),
            file.snapshot_path.clone(),
        )
    })
}

fn has_chat_template(path: &Path) -> Result<bool> {
    let artifact = inspect_artifact(&ArtifactSource::new(path))?;
    let model = PreparedTextModel::from_artifact(artifact, Default::default())?;
    Ok(model.text_config().chat_template.is_some())
}
