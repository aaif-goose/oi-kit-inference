//! MLX kernels for the blocks selected by portable paged attention.

use super::MlxCacheBackend;
use crate::{
    backend::runtime::cache::kv::{BlockwiseAttentionAccumulator, KeyValueAttentionBlock},
    MlxTensor,
};
use oi_kit_inference_core::{
    cache::mechanisms::{
        AttentionScan, CacheAttentionAccumulator, PagedAttentionGeometry, PagedAttentionOperands,
        PagedKeyValueStorage,
    },
    BackendFailure,
};
use safemlx::{error::Exception, Array, Stream};

struct MlxCacheAttention {
    accumulator: BlockwiseAttentionAccumulator,
    relative: Option<crate::backend::nn::relative_attention::RelativeAttentionKernel>,
    score_bytes_per_position: u64,
    retained_read: bool,
    fused: u64,
}

impl oi_kit_inference_core::cache::mechanisms::CacheAttentionAccumulator<Array, Stream>
    for MlxCacheAttention
{
    fn bind_packed_kv(
        &mut self,
        binding: oi_kit_inference_nn::kv_encoding::PackedKv<Array>,
    ) -> bool {
        self.accumulator.bind_packed(binding)
    }

    fn scan(&self) -> AttentionScan {
        self.accumulator.scan()
    }

    fn begin_pass(&mut self, pass: usize, stream: &Stream) -> Result<(), BackendFailure> {
        self.accumulator
            .begin_pass(pass, stream)
            .map_err(BackendFailure::from_error)
    }

    fn supports_page_batch(&self) -> bool {
        !self.retained_read && self.relative.is_none()
    }

    fn fused_pages(&self) -> u64 {
        self.fused
    }
    fn accumulate_pages<L: 'static>(
        &mut self,
        pages: Vec<oi_kit_inference_core::cache::mechanisms::CacheAttentionPage<Array, L>>,
        stream: &Stream,
    ) -> Result<u64, BackendFailure> {
        let pages = std::rc::Rc::new(pages);
        super::with_cache_read(stream, pages.clone(), || {
            #[cfg(all(feature = "metal", not(feature = "cuda")))]
            if MlxCacheBackend::reserves_paged_tail(stream) {
                if let Some(bytes) = self.accumulator.flash_pages(&pages, stream)? {
                    self.fused += pages.len() as u64;
                    return Ok(bytes);
                }
            }
            let mut scratch = 0u64;
            for (index, page) in pages.iter().enumerate() {
                let [k, v] = &page.tensors;
                let block = KeyValueAttentionBlock::unleased(
                    page.positions.start,
                    page.positions.end,
                    k.clone(),
                    v.clone(),
                );
                self.accumulator.accumulate_grouped(
                    &block,
                    None,
                    index + 1 == pages.len(),
                    stream,
                )?;
                let scores = self
                    .score_bytes_per_position
                    .saturating_mul(page.positions.end.abs_diff(page.positions.start));
                scratch = scratch
                    .saturating_add(scores)
                    .saturating_add(self.accumulator.tile_workspace_peak())
                    .saturating_add(self.accumulator.ordered_workspace_bytes(scores));
            }
            Ok(scratch)
        })
    }

    fn accumulate(
        &mut self,
        source: oi_kit_inference_core::cache::mechanisms::CacheAttentionInput,
        positions: std::ops::Range<i64>,
        [keys, values]: [&Array; 2],
        stream: &Stream,
        retention: impl Sized + 'static,
    ) -> Result<u64, oi_kit_inference_core::BackendFailure> {
        use oi_kit_inference_core::cache::mechanisms::CacheAttentionInput;
        use safemlx::ops::indexing::TryIndexOp;
        let length = positions.end - positions.start;
        let tile = if self.retained_read {
            length.min(32)
        } else {
            length
        };
        if tile <= 0 {
            return Err(BackendFailure::invalid_input("empty attention block"));
        }
        let score_bytes = self.score_bytes_per_position * tile as u64;
        let mut scratch = score_bytes;
        let mut workspace_peak = 0;
        let mut accumulate = || {
            for offset in (0..length).step_by(tile as usize) {
                let end = (offset + tile).min(length);
                let select = |tensor: &Array| {
                    if tile == length {
                        Ok(tensor.clone())
                    } else {
                        tensor.try_index_device((.., .., offset as i32..end as i32, ..), stream)
                    }
                };
                let block = KeyValueAttentionBlock::unleased(
                    positions.start + offset,
                    positions.start + end,
                    select(keys)?,
                    select(values)?,
                );
                let bias = match (source, self.relative.as_ref()) {
                    (CacheAttentionInput::Transient, _) | (_, None) => None,
                    (_, Some(relative)) => {
                        let bias = relative.bias(block.start, block.end, stream)?;
                        scratch = scratch.max(relative.prepared_bytes() + 3 * bias.nbytes() as u64);
                        Some(bias)
                    }
                };
                self.accumulator
                    .accumulate_with_bias(&block, bias.as_ref(), stream)?;
                workspace_peak = workspace_peak.max(self.accumulator.tile_workspace_peak());
            }
            if source == CacheAttentionInput::SealedPage {
                self.accumulator.submit()?;
            }
            Ok(())
        };
        if source == CacheAttentionInput::SealedPage {
            super::with_cache_read(stream, retention, accumulate)?;
        } else {
            accumulate().map_err(oi_kit_inference_core::BackendFailure::from_error)?;
        }
        Ok(scratch
            .saturating_add(workspace_peak)
            .saturating_add(self.accumulator.ordered_workspace_bytes(score_bytes)))
    }

    fn finish(self, stream: &Stream) -> Result<Array, oi_kit_inference_core::BackendFailure> {
        let output = self
            .accumulator
            .finish(stream)
            .map_err(oi_kit_inference_core::BackendFailure::from_error)?;
        safemlx::transforms::eval([&output])
            .map_err(oi_kit_inference_core::BackendFailure::from_error)?;
        Ok(output)
    }
}

impl MlxCacheAttention {
    fn new(
        operands: PagedAttentionOperands<'_, Array>,
        geometry: PagedAttentionGeometry,
        stream: &Stream,
    ) -> Result<Self, Exception> {
        let queries = operands.queries;
        let mut accumulator = BlockwiseAttentionAccumulator::new(
            queries,
            operands.scale,
            operands.mask,
            geometry.query_start,
            geometry.window,
            geometry.prefix,
            operands.sinks,
            geometry.context_end,
            stream,
        )?;
        if let Some(start) = geometry.transient_context_start {
            accumulator.use_retained_context(start)?;
        }
        accumulator.set_softcap(operands.softcap)?;
        accumulator.set_arithmetic(operands.arithmetic, stream)?;
        Ok(Self {
            accumulator,
            relative: None,
            retained_read: false,
            fused: 0,
            score_bytes_per_position: queries.dim(0) as u64
                * queries.dim(1) as u64
                * queries.dim(2) as u64
                * 4,
        })
    }
}

impl oi_kit_inference_core::cache::mechanisms::BlockAttentionStorage for MlxCacheBackend {
    fn block_attention(
        operands: PagedAttentionOperands<'_, Array>,
        geometry: PagedAttentionGeometry,
        stream: &Stream,
    ) -> Result<impl CacheAttentionAccumulator<Array, Stream>, BackendFailure> {
        MlxCacheAttention::new(operands, geometry, stream).map_err(BackendFailure::from_error)
    }
    fn read_only_block_attention(
        operands: PagedAttentionOperands<'_, Array>,
        geometry: PagedAttentionGeometry,
        stream: &Stream,
    ) -> Result<impl CacheAttentionAccumulator<Array, Stream>, BackendFailure> {
        let mut kernel = MlxCacheAttention::new(operands, geometry, stream)
            .map_err(BackendFailure::from_error)?;
        kernel.retained_read = true;
        Ok(kernel)
    }
}

impl PagedKeyValueStorage for MlxCacheBackend {
    fn reserves_paged_tail(stream: &Stream) -> bool {
        cfg!(all(feature = "metal", not(feature = "cuda")))
            && stream.get_device().and_then(|d| d.get_type()).ok() == Some(safemlx::DeviceType::Gpu)
    }
    fn describe_paged_append(
        invocation: &oi_kit_inference_nn::mechanism_memory::MechanismInvocation,
    ) -> Result<
        oi_kit_inference_nn::mechanism_memory::MechanismMemoryContract,
        oi_kit_inference_nn::Error,
    > {
        crate::backend::nn::memory::describe(invocation)
    }

    fn paged_relative_attention(
        input: &oi_kit_inference_nn::RelativeAttentionInput<'_, MlxTensor>,
        geometry: PagedAttentionGeometry,
        stream: &Stream,
    ) -> Result<impl CacheAttentionAccumulator<Array, Stream>, BackendFailure> {
        let relative =
            crate::backend::nn::relative_attention::RelativeAttentionKernel::new(input, stream)
                .map_err(BackendFailure::from_error)?;
        let operands = PagedAttentionOperands {
            queries: &relative.queries,
            scale: input.scale,
            mask: None,
            sinks: input.sinks.map(MlxTensor::as_array),
            softcap: None,
            arithmetic: input.arithmetic,
        };
        let mut kernel = MlxCacheAttention::new(operands, geometry, stream)
            .map_err(BackendFailure::from_error)?;
        kernel.relative = Some(relative);
        Ok(kernel)
    }

    fn indexed_positions(
        input: &oi_kit_inference_nn::IndexedAttentionInput<'_, MlxTensor>,
        batch: i32,
        query: i32,
        stream: &Stream,
    ) -> Result<Vec<Option<i32>>, BackendFailure> {
        crate::backend::nn::attention::indexed_positions(input, batch, query, stream)
            .map_err(BackendFailure::from_error)
    }

    fn attend_indexed_row(
        input: &oi_kit_inference_nn::IndexedAttentionInput<'_, MlxTensor>,
        batch: i32,
        query: i32,
        slots: &[Option<i32>],
        gathered: Option<[Array; 2]>,
        stream: &Stream,
    ) -> Result<Array, BackendFailure> {
        crate::backend::nn::attention::attend_indexed_row(
            input, batch, query, slots, gathered, stream,
        )
        .map_err(BackendFailure::from_error)
    }
}
