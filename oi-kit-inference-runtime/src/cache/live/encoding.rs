//! Page-local native dispatch and portable host fallback. The catalog, truncation and spill paths retain
//! physical rows. Attention may bind device tables and consume those rows directly.
use super::*;
use oi_kit_inference_core::{KvCompression, KvEncoding};
use oi_kit_inference_nn::kv_encoding::KvRowCodec;

/// The cache pool owns the device charge for as long as a table is retained.
#[derive(Debug)]
pub(super) struct DeviceTables<T> {
    entries: HashMap<[u8; 4], (T, CachePoolReservation)>,
    pub(super) direct: u64,
    pub(super) fused: u64,
    pub(super) native: u64,
    pub(super) host: u64,
    pub(super) bytes: u64,
}
impl<T> Default for DeviceTables<T> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            direct: 0,
            fused: 0,
            native: 0,
            host: 0,
            bytes: 0,
        }
    }
}

fn invalid(error: impl std::fmt::Display) -> CacheResidencyError {
    CacheResidencyError::ArrayMismatch(error.to_string())
}

impl<M: LiveCacheBackend> CacheResidencyManager<M> {
    pub(super) fn encodings(&self, stream: &LiveCacheStream) -> [KvEncoding; 2] {
        let KvCompression { keys, values } =
            if stream.representation == CacheRepresentation::KeyValue {
                self.options().kv_compression()
            } else {
                KvCompression::default()
            };
        [keys, values]
    }

    pub(crate) fn convert_rows(
        &self,
        tensor: &M::Tensor,
        encoding: KvEncoding,
        layout: Option<(i32, &str)>,
        queue: &Queue<M>,
    ) -> Result<M::Tensor, CacheResidencyError> {
        if encoding == KvEncoding::Dense {
            return Ok(tensor.clone());
        }
        let encode = layout.is_none();
        let (width, dtype) = match layout {
            Some((width, name)) => (width, stored_dtype(name)?),
            None => (
                *M::shape(tensor)
                    .last()
                    .ok_or_else(|| invalid("missing KV dimension"))?,
                M::dtype(tensor),
            ),
        };
        let codec = self.options().codec(encoding, width as usize, dtype)?;
        {
            let mut tables = self
                .inner
                .kv_tables
                .lock()
                .map_err(|_| CacheResidencyError::ManagerPoisoned)?;
            let key = codec.header();
            let mut table = tables.entries.get(&key).map(|(tensor, _)| tensor.clone());
            let fresh = table.is_none();
            if let Some(native) = M::convert_kv_rows(tensor, &codec, encode, &mut table, queue)? {
                if let (true, Some(tensor)) = (fresh, table) {
                    let bytes = M::bytes(&tensor);
                    let charge = self.pool().reserve(CachePoolUsage {
                        device_bytes: bytes,
                        ..Default::default()
                    })?;
                    tables.entries.insert(key, (tensor, charge));
                    tables.bytes += bytes;
                }
                tables.native += 1;
                return Ok(native);
            }
            tables.host += 1;
        }
        let _read = self.pool().reserve_transfer(M::bytes(tensor))?;
        let [host] = M::copy_to_host([tensor], queue)?;
        drop(_read);
        let CacheHostTensor {
            mut shape,
            dtype,
            bytes,
        } = M::host_payload(&host)?;
        let last = shape
            .last_mut()
            .ok_or_else(|| invalid("missing KV dimension"))?;
        let physical = if encode {
            let packed = encoding
                .packed_bytes(*last)
                .map_err(invalid)?
                .ok_or_else(|| invalid("missing packed width"))?;
            *last = packed;
            StoredDtype::U8
        } else {
            if dtype != StoredDtype::U8 {
                return Err(invalid("expected packed KV bytes"));
            }
            let row = bytes
                .get(..*last)
                .ok_or_else(|| invalid("missing KV row"))?;
            let (width, logical) = KvRowCodec::layout(encoding, row).map_err(invalid)?;
            *last = width;
            logical
        };

        let (_, _, element_bytes) = cache_dtype(dtype_name(physical.clone())?)?;
        let extent = shape
            .iter()
            .try_fold(*element_bytes, |bytes, &dim| bytes.checked_mul(dim as u64))
            .ok_or_else(|| invalid("KV transfer size overflow"))?;
        let _write = self.pool().reserve_transfer(extent)?;
        let mut buffer = M::allocate(&shape, physical)?;
        let output = M::bytes_mut(&mut buffer)?;
        if encode {
            codec.encode(bytes, output)
        } else {
            codec.decode(bytes, output)
        }
        .map_err(invalid)?;
        let buffer = M::freeze_host(buffer);
        let [(result, event)] = M::copy_to_device([&buffer], queue)?;
        M::synchronize(event)?;
        Ok(result)
    }

    pub(super) fn attention_tables(
        &self,
        stream: &LiveCacheStream,
        widths: [i32; 2],
        dtype: StoredDtype,
    ) -> Result<Option<oi_kit_inference_nn::kv_encoding::PackedKv<M::Tensor>>, CacheResidencyError>
    {
        let encodings = self.encodings(stream);
        let mut headers = [None, None];
        for i in 0..2 {
            if encodings[i] != KvEncoding::Dense {
                headers[i] = Some(
                    self.options()
                        .codec(encodings[i], widths[i] as usize, dtype.clone())?
                        .header(),
                );
            }
        }
        let tables = self
            .inner
            .kv_tables
            .lock()
            .map_err(|_| CacheResidencyError::ManagerPoisoned)?;
        let mut params = [None, None];
        for (slot, key) in params.iter_mut().zip(headers) {
            if let Some(key) = key {
                let Some((table, _)) = tables.entries.get(&key) else {
                    return Ok(None);
                };
                *slot = Some(table.clone());
            }
        }
        let [keys, values] = params;
        Ok(Some(oi_kit_inference_nn::kv_encoding::PackedKv {
            key_encoding: encodings[0],
            value_encoding: encodings[1],
            rotated: std::array::from_fn(|i| {
                dtype == StoredDtype::F32 && encodings[i].uses_hadamard(widths[i] as usize)
            }),
            keys,
            values,
            widths,
            dtype,
        }))
    }

    pub(super) fn decoded_pair(
        &self,
        stream: &LiveCacheStream,
        state: &CacheStreamState<M::Tensor>,
        [k, v]: [&M::Tensor; 2],
        queue: &Queue<M>,
    ) -> Result<([M::Tensor; 2], u64), CacheResidencyError> {
        if state.deferred {
            return Ok(([k.clone(), v.clone()], 0));
        }
        let [ke, ve] = self.encodings(stream);
        let keys = self.convert_rows(k, ke, state.operand_layout(0, ke)?, queue)?;
        let values = self.convert_rows(v, ve, state.operand_layout(1, ve)?, queue)?;
        let scratch = [(ke, &keys), (ve, &values)]
            .into_iter()
            .filter(|(e, _)| *e != KvEncoding::Dense)
            .map(|(_, tensor)| M::bytes(tensor))
            .sum();
        Ok(([keys, values], scratch))
    }
}
