//! Store-scoped handles for reads from immutable checkpoint shards.

use super::{AdmittedFile, StoreError, WeightStoreBackend, WeightStoreDiagnostics};
use std::{
    collections::{BTreeSet, VecDeque},
    fs::File,
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
};

#[derive(Debug)]
pub(crate) struct OpenShard {
    admitted: Arc<AdmittedFile>,
    file: File,
    cursor: Mutex<()>,
}

impl OpenShard {
    /// Positional reads on Unix leave the shared file cursor untouched.
    #[cfg(unix)]
    pub(super) fn positioned_file(&self) -> &File {
        &self.file
    }

    /// Keep a seek and the reads that depend on it together. Independent
    /// positional reads can proceed while this cursor is in use.
    pub(crate) fn with_cursor<T>(&self, read: impl FnOnce(&File) -> T) -> T {
        // Every operation seeks to its own starting offset, including after a panic.
        let _cursor = self
            .cursor
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        read(&self.file)
    }
}

#[derive(Debug, Default)]
struct FileCache {
    lru: VecDeque<Arc<OpenShard>>,
    paths: BTreeSet<PathBuf>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

#[derive(Debug)]
pub(crate) struct PayloadReads {
    maximum: usize,
    cache: Mutex<FileCache>,
    pub(crate) physical_reads: AtomicU64,
    pub(crate) physical_read_bytes: AtomicU64,
}

impl PayloadReads {
    pub(crate) fn new(maximum: usize) -> Self {
        assert!(maximum > 0);
        Self {
            maximum,
            cache: Default::default(),
            physical_reads: Default::default(),
            physical_read_bytes: Default::default(),
        }
    }

    /// The cache retains at most `maximum` handles. An in-flight operation
    /// holds its handle until completion even if another read evicts the entry.
    pub(crate) fn acquire(
        &self,
        admitted: &Arc<AdmittedFile>,
    ) -> Result<Arc<OpenShard>, StoreError> {
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| StoreError::Internal("checkpoint file cache is poisoned".into()))?;
        let file = if let Some(index) = cache
            .lru
            .iter()
            .position(|shard| Arc::ptr_eq(&shard.admitted, admitted))
        {
            cache.hits += 1;
            cache.lru.remove(index).expect("located file")
        } else {
            let file = admitted.open_validated()?;
            if cache.lru.len() == self.maximum {
                cache.lru.pop_front();
                cache.evictions += 1;
            }
            cache.misses += 1;
            cache.paths.insert(admitted.path().to_owned());
            Arc::new(OpenShard {
                admitted: admitted.clone(),
                file,
                cursor: Mutex::new(()),
            })
        };
        cache.lru.push_back(file.clone());
        Ok(file)
    }

    pub(crate) fn diagnostics(
        &self,
        backend: WeightStoreBackend,
        touched: &BTreeSet<PathBuf>,
    ) -> Result<WeightStoreDiagnostics, StoreError> {
        let cache = self
            .cache
            .lock()
            .map_err(|_| StoreError::Internal("checkpoint file cache is poisoned".into()))?;
        Ok(WeightStoreDiagnostics {
            backend,
            cache_hits: cache.hits,
            cache_misses: cache.misses,
            evictions: cache.evictions,
            currently_cached_shards: cache.lru.len(),
            touched_shard_paths: cache.paths.union(touched).cloned().collect(),
            payload_shard_paths: cache.paths.iter().cloned().collect(),
            physical_reads: self.physical_reads.load(Ordering::Relaxed),
            physical_read_bytes: self.physical_read_bytes.load(Ordering::Relaxed),
            coalesced_group_hits: 0,
        })
    }
}
