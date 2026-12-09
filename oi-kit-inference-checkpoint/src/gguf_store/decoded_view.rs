//! Dense F32 views of packed GGUF matrices read through a caller's source.

use std::collections::BTreeMap;

use oi_kit_inference_gguf::{BlockDecoder, ConvertedTensor, Endian, GgmlType};

use super::gguf_error;
use crate::recipe::RecipeInferenceCache;
use crate::store::{
    validate_selection, CheckpointLease, CheckpointSource, EncodedTensorLease, MemoryLease,
    SharedCheckpointSource, StoreError, TensorMetadata, TensorReadRequest, TensorSelection,
    WeightStoreDiagnostics,
};
use crate::{SourceTensorEncoding, StoredDtype};

/// Serves selected packed GGUF matrices of a bound source as their dense F32
/// view. A lease reads only the encoded blocks covering its selection, through
/// the bound source, and decodes them. Every other key, all provenance and the
/// source's cache policy stay those of the bound source.
pub struct GgufDecodedView {
    source: SharedCheckpointSource,
    views: BTreeMap<String, DecodedMatrix>,
    recipes: RecipeInferenceCache,
}

struct DecodedMatrix {
    metadata: TensorMetadata,
    ggml_type: GgmlType,
    endian: Endian,
    block_values: usize,
    block_bytes: usize,
}

impl GgufDecodedView {
    /// Views each of `keys`, a packed GGUF matrix of `source`, as dense F32.
    /// Reads no payload.
    pub fn new(
        source: SharedCheckpointSource,
        keys: impl IntoIterator<Item = String>,
    ) -> Result<Self, StoreError> {
        if source.preparation().is_some() {
            return Err(StoreError::Internal(
                "decoded GGUF view over a pending preparation".into(),
            ));
        }
        let mut views = BTreeMap::new();
        for key in keys {
            let packed = source.source_metadata(&key)?;
            let SourceTensorEncoding::Gguf { ggml_type, endian } =
                source.source_provenance(&key)?.source_encoding
            else {
                return Err(gguf_error(&key, "decoded view requires a GGUF tensor"));
            };
            BlockDecoder::new(ggml_type, endian).map_err(|error| gguf_error(&key, error))?;
            let (values, bytes) = ggml_type
                .block_and_bytes()
                .map_err(|error| gguf_error(&key, error))?;
            let (block_values, block_bytes) = (values as usize, bytes as usize);
            let (&[rows, row_bytes], &[physical_rows, columns]) = (
                packed.logical_shape.as_slice(),
                packed.physical_shape.as_slice(),
            ) else {
                return Err(gguf_error(&key, "decoded view requires a packed matrix"));
            };
            if packed.stored_dtype != StoredDtype::U8
                || physical_rows != rows
                || !row_bytes.is_multiple_of(block_bytes)
                || row_bytes / block_bytes * block_values != columns
            {
                return Err(gguf_error(&key, "decoded view requires packed GGUF blocks"));
            }
            let encoded_byte_len = rows
                .checked_mul(columns)
                .and_then(|elements| elements.checked_mul(4))
                .and_then(|bytes| u64::try_from(bytes).ok())
                .ok_or_else(|| StoreError::Overflow {
                    context: format!("decoded GGUF view of {key:?}"),
                })?;
            let metadata = TensorMetadata {
                name: key.clone(),
                logical_shape: vec![rows, columns],
                physical_shape: packed.physical_shape,
                stored_dtype: StoredDtype::F32,
                encoded_byte_len,
                backing_shard: packed.backing_shard,
            };
            views.insert(
                key,
                DecodedMatrix {
                    metadata,
                    ggml_type,
                    endian,
                    block_values,
                    block_bytes,
                },
            );
        }
        Ok(Self {
            source,
            views,
            recipes: RecipeInferenceCache::default(),
        })
    }

    fn decoded_lease(
        &self,
        view: &DecodedMatrix,
        request: TensorReadRequest,
    ) -> Result<CheckpointLease, StoreError> {
        let key = request.key.as_str();
        let shape = &view.metadata.logical_shape;
        let output_shape = validate_selection(key, shape, &request.selection)?;
        let elements = output_shape.iter().product::<usize>();
        let values = view.block_values;
        let block_bytes = view.block_bytes;
        // Row selections already address the same rows in packed storage.
        // On the inner axis gather whole blocks and retain the requested
        // scalar offsets within each gathered row, including duplicates.
        let (selection, row_width, offsets) = match &request.selection {
            TensorSelection::Indices { axis: 1, indices } => {
                let mut blocks = BTreeMap::new();
                let mut packed = Vec::new();
                let mut offsets = Vec::with_capacity(indices.len());
                for &column in indices {
                    let block = column / values;
                    let first = blocks.entry(block).or_insert_with(|| {
                        let offset = packed.len() / block_bytes * values;
                        packed.extend(block * block_bytes..(block + 1) * block_bytes);
                        offset
                    });
                    offsets.push(*first + column % values);
                }
                (
                    TensorSelection::Indices {
                        axis: 1,
                        indices: packed,
                    },
                    blocks.len() * values,
                    offsets,
                )
            }
            TensorSelection::Range {
                axis: 1,
                start,
                end,
            } => {
                let first = start / values;
                let limit = end.div_ceil(values);
                let offset = start % values;
                (
                    TensorSelection::Range {
                        axis: 1,
                        start: first * block_bytes,
                        end: limit * block_bytes,
                    },
                    (limit - first) * values,
                    (offset..offset + end - start).collect(),
                )
            }
            TensorSelection::Contiguous {
                offset_elements, ..
            } => {
                let first = offset_elements / values;
                let limit = (offset_elements + elements).div_ceil(values);
                (
                    TensorSelection::Contiguous {
                        offset_elements: first * block_bytes,
                        shape: vec![(limit - first) * block_bytes],
                    },
                    (limit - first) * values,
                    Vec::new(),
                )
            }
            _ => (request.selection.clone(), shape[1], Vec::new()),
        };
        let lease = self.source.acquire_lease(TensorReadRequest {
            key: request.key.clone(),
            selection,
            policy: request.policy,
        })?;
        let (encoded, endian) = encoded_blocks(key, &lease, view)?;
        let rows = if matches!(request.selection, TensorSelection::Contiguous { .. }) {
            1
        } else {
            output_shape[0]
        };
        let decoder =
            BlockDecoder::new(view.ggml_type, endian).map_err(|error| gguf_error(key, error))?;
        let decoded_len = decoder
            .output_len(encoded.len())
            .map_err(|error| gguf_error(key, error))?;
        if rows.checked_mul(row_width) != Some(decoded_len) {
            return Err(StoreError::PreparedCatalogMismatch {
                key: request.key.clone(),
            });
        }
        let mut bytes = Vec::new();
        let byte_count = elements
            .checked_mul(4)
            .ok_or_else(|| StoreError::Overflow {
                context: format!("decoded selection of {key:?}"),
            })?;
        bytes
            .try_reserve_exact(byte_count)
            .map_err(|error| StoreError::InvalidPreparation(format!("{key}: {error}")))?;
        if offsets.is_empty() && decoded_len == elements {
            bytes.resize(byte_count, 0);
            decoder
                .decode_bytes_into(&encoded, &mut bytes, Endian::Little)
                .map_err(|error| gguf_error(key, error))?;
        } else {
            let mut row = vec![0f32; row_width];
            for packed_row in encoded.chunks_exact(row_width / values * block_bytes) {
                decoder
                    .decode_into(packed_row, &mut row)
                    .map_err(|error| gguf_error(key, error))?;
                if let TensorSelection::Contiguous {
                    offset_elements, ..
                } = &request.selection
                {
                    let start = offset_elements % values;
                    for value in &row[start..start + elements] {
                        bytes.extend(value.to_le_bytes());
                    }
                } else {
                    for &offset in &offsets {
                        bytes.extend(row[offset].to_le_bytes());
                    }
                }
            }
        }
        Ok(CheckpointLease::Memory(
            MemoryLease::from_derived_selection(
                view.metadata.clone(),
                request.selection,
                output_shape,
                bytes,
                lease.bounded_read_proof().clone(),
            )?,
        ))
    }
}

/// The selected packed blocks of one lease and their byte order.
fn encoded_blocks(
    key: &str,
    lease: &CheckpointLease,
    view: &DecodedMatrix,
) -> Result<(Vec<u8>, Endian), StoreError> {
    if let CheckpointLease::Gguf(lease) = lease {
        if !lease.selection_is_materialized() {
            return Err(gguf_error(key, "read did not realize the selected blocks"));
        }
        let ConvertedTensor::IQuant(packed) = lease.materialize_portable()?.into_converted() else {
            return Err(gguf_error(key, "read did not return packed blocks"));
        };
        if packed.ggml_type != view.ggml_type {
            return Err(StoreError::PreparedCatalogMismatch { key: key.into() });
        }
        return Ok((packed.data, packed.endian));
    }
    let bytes = lease
        .encoded_bytes()
        .ok_or_else(|| gguf_error(key, "lease exposes no packed blocks"))?;
    Ok((bytes.to_vec(), view.endian))
}

impl CheckpointSource for GgufDecodedView {
    fn recipe_cache(&self) -> Option<&RecipeInferenceCache> {
        Some(&self.recipes)
    }

    fn retained_payload_bytes_upper_bound(&self) -> Option<u64> {
        self.source.retained_payload_bytes_upper_bound()
    }

    fn prepared_cache_policy(
        &self,
    ) -> Option<&crate::prepared_cache::PreparedCheckpointCachePolicy> {
        self.source.prepared_cache_policy()
    }

    fn source_keys(&self) -> Vec<String> {
        self.source.source_keys()
    }

    fn source_metadata(&self, key: &str) -> Result<TensorMetadata, StoreError> {
        match self.views.get(key) {
            Some(view) => Ok(view.metadata.clone()),
            None => self.source.source_metadata(key),
        }
    }

    fn acquire_lease(&self, request: TensorReadRequest) -> Result<CheckpointLease, StoreError> {
        match self.views.get(&request.key) {
            Some(view) => self.decoded_lease(view, request),
            None => self.source.acquire_lease(request),
        }
    }

    fn source_diagnostics(&self) -> Result<WeightStoreDiagnostics, StoreError> {
        self.source.source_diagnostics()
    }

    fn prepare_encoded_read(
        &self,
        requests: &[TensorReadRequest],
    ) -> Result<Option<crate::store::EncodedReadBatch>, StoreError> {
        if requests
            .iter()
            .any(|request| self.views.contains_key(&request.key))
        {
            return Ok(None);
        }
        self.source.prepare_encoded_read(requests)
    }

    fn source_provenance(
        &self,
        key: &str,
    ) -> Result<crate::store::TensorSourceProvenance, StoreError> {
        self.source.source_provenance(key)
    }

    fn materialized_source_keys(&self) -> Vec<String> {
        self.source.materialized_source_keys()
    }

    fn materialized_source_shards(&self) -> Vec<std::path::PathBuf> {
        self.source.materialized_source_shards()
    }

    fn unclaimed_checkpoint_keys(&self) -> Vec<String> {
        self.source.unclaimed_checkpoint_keys()
    }

    fn is_authoritative_materialized_key(&self, key: &str) -> bool {
        self.source.is_authoritative_materialized_key(key)
    }

    fn is_checkpoint_contract_resolved(&self) -> bool {
        self.source.is_checkpoint_contract_resolved()
    }
}
