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
        let (rows, columns) = (shape[0], shape[1]);
        let span = |indices: &[usize]| {
            let start = indices.iter().copied().min().unwrap_or(0);
            start..indices.iter().copied().max().map_or(start, |end| end + 1)
        };
        let (row_span, column_span) = match &request.selection {
            TensorSelection::Full => (0..rows, 0..columns),
            TensorSelection::Range { axis, start, end } if *axis == 0 => (*start..*end, 0..columns),
            TensorSelection::Range { start, end, .. } => (0..rows, *start..*end),
            TensorSelection::Indices { axis, indices } if *axis == 0 => (span(indices), 0..columns),
            TensorSelection::Indices { indices, .. } => (0..rows, span(indices)),
            TensorSelection::Contiguous {
                offset_elements,
                shape,
            } => {
                let end = offset_elements + shape.iter().product::<usize>();
                (offset_elements / columns..end.div_ceil(columns), 0..columns)
            }
        };
        let blocks =
            column_span.start / view.block_values..column_span.end.div_ceil(view.block_values);
        let (selection, row_span) = if blocks.len() * view.block_values == columns {
            if row_span.len() == rows {
                (TensorSelection::Full, 0..rows)
            } else {
                let selection = TensorSelection::Range {
                    axis: 0,
                    start: row_span.start,
                    end: row_span.end,
                };
                (selection, row_span)
            }
        } else {
            let selection = TensorSelection::Range {
                axis: 1,
                start: blocks.start * view.block_bytes,
                end: blocks.end * view.block_bytes,
            };
            (selection, 0..rows)
        };
        let lease = self.source.acquire_lease(TensorReadRequest {
            key: request.key.clone(),
            selection,
            policy: request.policy,
        })?;
        let (encoded, endian) = encoded_blocks(key, &lease, view)?;
        let width = blocks.len() * view.block_values;
        if encoded.len() != row_span.len() * blocks.len() * view.block_bytes {
            return Err(StoreError::PreparedCatalogMismatch {
                key: request.key.clone(),
            });
        }
        let mut decoded = vec![0f32; row_span.len() * width];
        BlockDecoder::new(view.ggml_type, endian)
            .and_then(|decoder| decoder.decode_into(&encoded, &mut decoded))
            .map_err(|error| gguf_error(key, error))?;
        let first_column = blocks.start * view.block_values;
        let value = |row: usize, column: usize| {
            decoded[(row - row_span.start) * width + column - first_column].to_le_bytes()
        };
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(output_shape.iter().product::<usize>() * 4)
            .map_err(|error| StoreError::InvalidPreparation(format!("{key}: {error}")))?;
        let axis_indices = |axis: usize, extent: usize| -> Vec<usize> {
            match &request.selection {
                TensorSelection::Range {
                    axis: selected,
                    start,
                    end,
                } if *selected == axis => (*start..*end).collect(),
                TensorSelection::Indices {
                    axis: selected,
                    indices,
                } if *selected == axis => indices.clone(),
                _ => (0..extent).collect(),
            }
        };
        if let TensorSelection::Contiguous {
            offset_elements, ..
        } = &request.selection
        {
            let elements = output_shape.iter().product::<usize>();
            for index in *offset_elements..offset_elements + elements {
                bytes.extend(value(index / columns, index % columns));
            }
        } else {
            let selected_columns = axis_indices(1, columns);
            for row in axis_indices(0, rows) {
                for &column in &selected_columns {
                    bytes.extend(value(row, column));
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use oi_kit_inference_gguf::{Checkpoint, QuantizedTensorRepresentation, TensorInput, Writer};

    use super::*;
    use crate::gguf_store::GgufWeightStore;
    use crate::schema::{
        CatalogPolicy, GgufCheckpointPlan, GgufTensorConstraint, GgufTypeConstraint,
        TensorOperation,
    };
    use crate::store::ReadPolicy;

    const ROWS: usize = 3;
    const BLOCKS: usize = 4;

    fn store(
        path: &std::path::Path,
        representation: QuantizedTensorRepresentation,
    ) -> GgufWeightStore {
        let checkpoint = Checkpoint::open(path)
            .unwrap()
            .into_tensor_representation(["matrix.weight".into()], representation)
            .unwrap();
        let plan = GgufCheckpointPlan::new(
            "decoded view test",
            vec![GgufTensorConstraint::required(
                "matrix.weight",
                vec![ROWS, BLOCKS * 32],
                GgufTypeConstraint::OperationClass(TensorOperation::Matrix),
            )],
            Vec::new(),
            CatalogPolicy::strict(),
        )
        .unwrap();
        let mapping = checkpoint.translated_outputs(str::to_owned).unwrap();
        GgufWeightStore::builder()
            .add_checkpoint(checkpoint, &plan, &mapping)
            .unwrap()
            .build()
            .unwrap()
    }

    fn values(lease: &CheckpointLease) -> Vec<f32> {
        let bytes = match lease {
            CheckpointLease::Gguf(lease) => {
                let ConvertedTensor::Dense(dense) =
                    lease.materialize_portable().unwrap().into_converted()
                else {
                    panic!("decoded GGUF output is not dense");
                };
                dense.data
            }
            lease => lease.encoded_bytes().unwrap().to_vec(),
        };
        bytes
            .chunks_exact(4)
            .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn view_decodes_only_the_blocks_covering_each_selection() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("view.gguf");
        let raw = (0..ROWS * BLOCKS)
            .flat_map(|block| {
                let mut bytes = vec![0, 56 + (block % 4) as u8];
                bytes.extend((0..32).map(|i| ((i * 7 + block * 13) % 255) as u8));
                bytes
            })
            .collect::<Vec<_>>();
        Writer::default()
            .write(
                std::fs::File::create(&path).unwrap(),
                &BTreeMap::new(),
                &[TensorInput {
                    name: "matrix.weight",
                    dimensions: &[(BLOCKS * 32) as u64, ROWS as u64],
                    ggml_type: GgmlType::Q8_0,
                    data: &raw,
                }],
            )
            .unwrap();
        let decoded = store(&path, QuantizedTensorRepresentation::DecodedF32);
        let full = values(&decoded.acquire_lease("matrix.weight".into()).unwrap());
        let columns = BLOCKS * 32;
        let view = GgufDecodedView::new(
            Arc::new(store(&path, QuantizedTensorRepresentation::Encoded)),
            ["matrix.weight".to_owned()],
        )
        .unwrap();
        assert_eq!(
            view.source_metadata("matrix.weight").unwrap(),
            decoded.source_metadata("matrix.weight").unwrap()
        );
        for (selection, read_blocks) in [
            (TensorSelection::Full, ROWS * BLOCKS),
            (
                TensorSelection::Range {
                    axis: 1,
                    start: 40,
                    end: 70,
                },
                ROWS * 2,
            ),
            (
                TensorSelection::Range {
                    axis: 0,
                    start: 1,
                    end: 3,
                },
                2 * BLOCKS,
            ),
            (
                TensorSelection::Indices {
                    axis: 1,
                    indices: vec![100, 3, 64],
                },
                ROWS * BLOCKS,
            ),
            (
                TensorSelection::Contiguous {
                    offset_elements: columns + 5,
                    shape: vec![20],
                },
                BLOCKS,
            ),
        ] {
            let expected = match &selection {
                TensorSelection::Full => full.clone(),
                TensorSelection::Range {
                    axis: 1,
                    start,
                    end,
                } => (0..ROWS)
                    .flat_map(|row| (*start..*end).map(move |column| (row, column)))
                    .map(|(row, column)| full[row * columns + column])
                    .collect(),
                TensorSelection::Range { start, end, .. } => {
                    full[start * columns..end * columns].to_vec()
                }
                TensorSelection::Indices { indices, .. } => (0..ROWS)
                    .flat_map(|row| indices.iter().map(move |&column| (row, column)))
                    .map(|(row, column)| full[row * columns + column])
                    .collect(),
                TensorSelection::Contiguous {
                    offset_elements,
                    shape,
                } => full[*offset_elements..offset_elements + shape[0]].to_vec(),
            };
            let lease = view
                .acquire_lease(TensorReadRequest {
                    key: "matrix.weight".into(),
                    selection: selection.clone(),
                    policy: ReadPolicy::RequireBounded,
                })
                .unwrap();
            assert_eq!(values(&lease), expected, "{selection:?}");
            assert_eq!(
                lease.bounded_read_proof().length_bytes,
                (read_blocks * 34) as u64,
                "{selection:?}"
            );
        }
    }
}
