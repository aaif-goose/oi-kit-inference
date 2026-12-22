//! Page-shaped persistence for contiguous execution state.

use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

use oi_kit_inference_core::{
    cache::{
        mechanisms::{
            PromptCacheBlockRestore, PromptCacheExport, PromptCacheExportBlock,
            PromptCacheExportInventory, PromptCacheExportState, PromptCacheShardPayload,
            PromptCacheStateRestore, ResidentKeyValueStorage,
        },
        CacheBlockId, CacheRepresentation, PromptCacheBlock, PromptCacheStateTensor,
        StateTensorOwner, StateTensorRole,
    },
    BackendFailure, BackendFailureKind,
};

use oi_kit_inference_core::cache::mechanisms::PromptCacheTensorLayout;
use oi_kit_inference_nn::{Tensor, TensorElementType};

use super::{
    live::prompt_cache::{
        import_prompt_block, native_prompt_layout, transfer_prompt_state, CachePayload,
    },
    ResidentKeyValueCache,
};

const BLOCK_TOKENS: i32 = 128;

fn invalid(detail: &'static str) -> BackendFailure {
    BackendFailure::new(
        BackendFailureKind::InvalidInput,
        std::io::Error::other(detail),
    )
}

struct ExportPage<T> {
    tensors: [T; 2],
    fractional: Option<TensorElementType>,
}

// The manifest describes the decoded page. Defer the allocation until
// transfer so the inventory never holds a floating copy of every layer.
fn page_layout<M: ResidentKeyValueStorage>(
    tensor: &M::Tensor,
    fractional: Option<TensorElementType>,
) -> Result<PromptCacheTensorLayout, BackendFailure> {
    let Some(element) = fractional else {
        return native_prompt_layout::<M>(tensor).map_err(BackendFailure::from_error);
    };
    let dtype = match element {
        TensorElementType::F32 => "Float32",
        TensorElementType::F16 => "Float16",
        TensorElementType::Bf16 => "Bfloat16",
        TensorElementType::F64 => "Float64",
        _ => return Err(invalid("invalid fractional page precision")),
    };
    let mut shape = M::shape(tensor).to_vec();
    let width = shape
        .last_mut()
        .filter(|n| **n > 0 && **n % 20 == 0)
        .ok_or_else(|| invalid("invalid fractional page width"))?;
    *width = (*width / 20)
        .checked_mul(32)
        .ok_or_else(|| invalid("fractional page width overflow"))?;
    PromptCacheTensorLayout::new(shape, dtype.into()).map_err(BackendFailure::from_error)
}

pub(crate) struct ResidentExport<M: ResidentKeyValueStorage> {
    inventory: PromptCacheExportInventory,
    blocks: Vec<ExportPage<M::Tensor>>,
    tensors: Vec<M::Tensor>,
    queue: M::Queue,
}

impl<M: ResidentKeyValueStorage> ResidentExport<M> {
    pub(crate) fn new(queue: &M::Queue) -> Self {
        Self {
            inventory: PromptCacheExportInventory {
                block_size_tokens: BLOCK_TOKENS,
                blocks: Vec::new(),
                states: Vec::new(),
                unsealed_streams: Vec::new(),
                transfer_bytes: 0,
            },
            blocks: Vec::new(),
            tensors: Vec::new(),
            queue: queue.clone(),
        }
    }

    fn account(&mut self, bytes: u64) -> Result<(), BackendFailure> {
        let capacity = M::host_capacity_bound(bytes)?
            .checked_mul(2)
            .ok_or_else(|| invalid("resident prompt-cache transfer capacity overflows"))?;
        self.inventory.transfer_bytes = self.inventory.transfer_bytes.max(capacity);
        Ok(())
    }

    pub(crate) fn add_attention(
        &mut self,
        layer: usize,
        frontier: i32,
        cache: &mut ResidentKeyValueCache<M>,
    ) -> Result<(), BackendFailure> {
        if cache.offset() != frontier {
            return Err(invalid(
                "resident attention differs from the prefix frontier",
            ));
        }
        if let Some((element, tensors)) = cache.fractional_storage() {
            return self.add_pages(
                layer,
                CacheRepresentation::KeyValue,
                2,
                frontier - cache.length()..frontier,
                tensors,
                Some(element),
            );
        }
        let Some((keys, values)) = cache.snapshot_arrays(&self.queue)? else {
            return Ok(());
        };
        self.add_pages(
            layer,
            CacheRepresentation::KeyValue,
            2,
            frontier - cache.length()..frontier,
            [&keys, &values],
            None,
        )
    }

    pub(crate) fn add_pages(
        &mut self,
        layer: usize,
        representation: CacheRepresentation,
        token_axis: usize,
        range: std::ops::Range<i32>,
        tensors: [&M::Tensor; 2],
        fractional: Option<TensorElementType>,
    ) -> Result<(), BackendFailure> {
        let origin = range.start;
        let length = range.end - origin;
        for start in (0..length).step_by(BLOCK_TOKENS as usize) {
            let stop = start.saturating_add(BLOCK_TOKENS).min(length);
            let arrays = [
                M::slice_tokens(tensors[0], token_axis, start..stop, &self.queue)?,
                M::slice_tokens(tensors[1], token_axis, start..stop, &self.queue)?,
            ];
            let layouts = [
                page_layout::<M>(&arrays[0], fractional)?,
                page_layout::<M>(&arrays[1], fractional)?,
            ];
            self.account(
                layouts[0]
                    .bytes
                    .checked_add(layouts[1].bytes)
                    .ok_or_else(|| invalid("resident prompt-cache block bytes overflow"))?,
            )?;
            self.inventory.blocks.push(PromptCacheExportBlock {
                id: CacheBlockId {
                    session_id: 0,
                    global_layer: layer,
                    representation,
                    start: i64::from(origin + start),
                    end: i64::from(origin + stop),
                    rank: None,
                },
                tensors: layouts,
            });
            self.blocks.push(ExportPage {
                tensors: arrays,
                fractional,
            });
        }
        Ok(())
    }

    pub(crate) fn add_state(
        &mut self,
        layer: usize,
        role: StateTensorRole,
        value: &M::Value,
    ) -> Result<(), BackendFailure> {
        let array = M::storage_ref(value).clone();
        let tensor = native_prompt_layout::<M>(&array).map_err(BackendFailure::from_error)?;
        self.account(tensor.bytes)?;
        self.inventory.states.push(PromptCacheExportState {
            owner: StateTensorOwner::Layer(layer),
            role,
            tensor,
        });
        self.tensors.push(array);
        Ok(())
    }
}

impl<M: ResidentKeyValueStorage> PromptCacheExport for ResidentExport<M> {
    type Payload = CachePayload<M>;

    fn inventory(&self) -> &PromptCacheExportInventory {
        &self.inventory
    }

    fn transfer_block(&self, index: usize) -> Result<Self::Payload, BackendFailure> {
        let page = &self.blocks[index];
        let Some(element) = page.fractional else {
            return CachePayload::transfer_block(page.tensors.each_ref(), &self.queue);
        };
        let decode = |row: &M::Tensor| {
            M::into_value(row.clone())
                .unpack_fractional4(element, &self.queue)
                .map(M::into_storage)
                .map_err(BackendFailure::from_error)
        };
        let [keys, values] = &page.tensors;
        CachePayload::transfer_block([&decode(keys)?, &decode(values)?], &self.queue)
    }

    fn transfer_state(&self, index: usize) -> Result<Self::Payload, BackendFailure> {
        CachePayload::transfer_state(&self.tensors[index], &self.queue)
    }
}

/// Imports one attention layer or fixed tensor at a time into a provisional owner.
pub(crate) struct ResidentRestore<'a, M: ResidentKeyValueStorage> {
    restore: &'a super::PromptCacheRestore<'a>,
    blocks: BTreeMap<usize, Vec<&'a PromptCacheBlock>>,
    states: BTreeMap<(StateTensorOwner, StateTensorRole), &'a PromptCacheStateTensor>,
    queue: &'a M::Queue,
}

impl<'a, M: ResidentKeyValueStorage> ResidentRestore<'a, M> {
    pub(crate) fn new(restore: &'a super::PromptCacheRestore<'a>, queue: &'a M::Queue) -> Self {
        let mut blocks = BTreeMap::<usize, Vec<_>>::new();
        for block in &restore.manifest().blocks {
            blocks.entry(block.global_layer).or_default().push(block);
        }
        let states = restore
            .manifest()
            .state_tensors
            .iter()
            .map(|state| ((state.owner, state.role), state))
            .collect();
        Self {
            restore,
            blocks,
            states,
            queue,
        }
    }

    pub(crate) fn install_attention(
        &mut self,
        layer: usize,
        frontier: i32,
        cache: &mut ResidentKeyValueCache<M>,
    ) -> Result<(), BackendFailure> {
        let [keys, values] = self.restore_pages(layer, CacheRepresentation::KeyValue, 2)?;
        cache.restore_resident(keys, values, frontier)
    }

    pub(crate) fn restore_pages(
        &mut self,
        layer: usize,
        representation: CacheRepresentation,
        token_axis: usize,
    ) -> Result<[M::Tensor; 2], BackendFailure> {
        let mut blocks = self
            .blocks
            .remove(&layer)
            .ok_or_else(|| invalid("missing resident cache pages"))?;
        blocks.sort_by_key(|block| block.start);
        let mut target = ResidentTransfer::<M> {
            queue: self.queue,
            pages: Vec::with_capacity(blocks.len()),
            fixed: None,
        };
        for block in blocks {
            if block.representation != representation {
                return Err(invalid(
                    "resident cache representation differs from the selected state",
                ));
            }
            self.restore
                .restore_block(block, &mut target)
                .map_err(BackendFailure::from_error)?;
        }
        let combine = |slot: usize| {
            if let [page] = target.pages.as_slice() {
                return Ok(page[slot].clone());
            }
            let arrays = target
                .pages
                .iter()
                .map(|page| &page[slot])
                .collect::<Vec<_>>();
            M::concatenate_tokens(&arrays, token_axis, self.queue)
        };
        let (keys, values) = (combine(0)?, combine(1)?);
        M::settle_tensors(&[&keys, &values])?;
        Ok([keys, values])
    }

    pub(crate) fn install_state(
        &mut self,
        layer: usize,
        role: StateTensorRole,
    ) -> Result<M::Value, BackendFailure> {
        let state = self
            .states
            .remove(&(StateTensorOwner::Layer(layer), role))
            .ok_or_else(|| invalid("missing resident fixed tensor"))?;
        let mut target = ResidentTransfer::<M> {
            queue: self.queue,
            pages: Vec::new(),
            fixed: None,
        };
        self.restore
            .restore_state(state, &mut target)
            .map_err(BackendFailure::from_error)?;
        target
            .fixed
            .map(M::into_value)
            .ok_or_else(|| invalid("missing resident fixed tensor"))
    }

    pub(crate) fn finish(self) -> Result<(), BackendFailure> {
        if !self.blocks.is_empty() || !self.states.is_empty() {
            return Err(invalid("resident cache has unowned tensors"));
        }
        Ok(())
    }
}

struct ResidentTransfer<'a, M: ResidentKeyValueStorage> {
    queue: &'a M::Queue,
    pages: Vec<[M::Tensor; 2]>,
    fixed: Option<M::Tensor>,
}

impl<M: ResidentKeyValueStorage> PromptCacheBlockRestore for ResidentTransfer<'_, M> {
    fn retain_block(
        &mut self,
        block: &PromptCacheBlock,
        pinned: bool,
        source: Arc<dyn PromptCacheShardPayload>,
        _: PathBuf,
    ) -> Result<(), BackendFailure> {
        self.transfer_block(block, pinned, source.as_ref())
    }

    fn transfer_block(
        &mut self,
        block: &PromptCacheBlock,
        _: bool,
        source: &dyn PromptCacheShardPayload,
    ) -> Result<(), BackendFailure> {
        let arrays = import_prompt_block::<M>(block, source, self.queue)
            .map_err(BackendFailure::from_error)?;
        self.pages.push(arrays);
        Ok(())
    }
}

impl<M: ResidentKeyValueStorage> PromptCacheStateRestore for ResidentTransfer<'_, M> {
    fn transfer_state(
        &mut self,
        state: &PromptCacheStateTensor,
        source: &dyn PromptCacheShardPayload,
    ) -> Result<(), BackendFailure> {
        self.fixed = Some(
            transfer_prompt_state::<M>(state, source, self.queue)
                .map_err(BackendFailure::from_error)?,
        );
        Ok(())
    }
}
