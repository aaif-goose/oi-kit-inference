//! Bounded Metal reductions that preserve contiguous BF16 attention order.

use oi_kit_inference_nn::kv_encoding::PackedKv;
use safemlx::{error::Exception, ops::indexing::TryIndexOp, Array, Stream};

/// One query per head. The four FP32 chains read the original cache strides
/// and fold an incomplete quartet into chain zero before the final BF16 cast.
pub(super) fn decode_values(
    probabilities: &Array,
    values: &Array,
    banks: i32,
    stream: &Stream,
) -> Result<Array, Exception> {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        let width = values.dim(3);
        debug_assert!(width > 0);
        debug_assert_eq!(probabilities.dim(2), 1);
        let shape = [probabilities.dim(0), probabilities.dim(1), 1, width];
        let config = safemlx::fast::CustomKernelConfig::new()
            .with_template_arg_int("WIDTH", width)
            .with_grid([32, (width - 1) / 8 + 1, banks])
            .with_thread_group([32, 1, 1])
            .with_output_arg(shape, safemlx::Dtype::Bfloat16);
        decode_values_kernel::apply([probabilities, values], &config, stream)
    }
    #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
    {
        let _ = (probabilities, values, banks, stream);
        Err(unsupported())
    }
}

/// The retained normalization and value roots of a three-sweep attention scan.
#[derive(Default)]
pub(crate) struct OrderedBf16Attention {
    pub(crate) packed: Option<(Array, i32)>,
    pub(crate) mass: Option<Array>,
    pub(crate) values: Option<Array>,
}

impl OrderedBf16Attention {
    pub(crate) fn supported(stream: &Stream) -> Result<bool, Exception> {
        Ok(cfg!(all(feature = "metal", not(feature = "cuda")))
            && stream.get_device()?.get_type()? == safemlx::DeviceType::Gpu)
    }

    /// One score tile over the original K layout with the full context's reduction policy.
    pub(crate) fn strided_scores(
        queries: &Array,
        transposed_keys: &Array,
        reduction: super::matrix::BatchedDotReduction,
        stream: &Stream,
    ) -> Result<Option<Array>, Exception> {
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        {
            use safemlx::fast::CustomKernelConfig;
            let sequential = reduction == super::matrix::BatchedDotReduction::Sequential;
            if Self::supported(stream)? {
                let shape = [
                    queries.dim(0),
                    queries.dim(1),
                    queries.dim(2),
                    transposed_keys.dim(3),
                ];
                let rows = i32::try_from(queries.size() / queries.dim(3) as usize)
                    .map_err(|_| unsupported())?;
                let config = CustomKernelConfig::new()
                    .with_template_arg_int("SEQUENTIAL", i32::from(sequential))
                    .with_template_arg_int("WIDTH", queries.dim(3))
                    .with_grid([32, shape[3], rows])
                    .with_thread_group([32, 1, 1])
                    .with_output_arg(shape, safemlx::Dtype::Bfloat16);
                return scores_kernel::apply([queries, transposed_keys], &config, stream).map(Some);
            }
        }
        #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
        let _ = (queries, transposed_keys, reduction, stream);
        Ok(None)
    }

    pub(crate) fn transform(
        x: &Array,
        table: &Array,
        inverse: bool,
        stream: &Stream,
    ) -> Result<Array, Exception> {
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        {
            let threads = x.shape()[..3]
                .iter()
                .try_fold(32i32, |a, b| a.checked_mul(*b))
                .ok_or_else(unsupported)?;
            let config = safemlx::fast::CustomKernelConfig::new()
                .with_template_arg_int("INVERSE", i32::from(inverse))
                .with_grid([threads, 1, 1])
                .with_thread_group([32, 1, 1])
                .with_output_arg(x.shape(), x.dtype());
            packed_transform_kernel::apply([x, table], &config, stream)
        }
        #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
        {
            let _ = (x, table, inverse, stream);
            Err(unsupported())
        }
    }

    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    pub(crate) fn flash<'a>(
        plan: oi_kit_inference_nn::kv_encoding::FlashPages,
        q: &'a Array,
        params: [&'a Array; 2],
        normalizer: [&'a Array; 2],
        pages: &[[&'a Array; 2]],
        stream: &Stream,
    ) -> Result<Array, Exception> {
        use oi_kit_inference_nn::kv_encoding::FlashPages;
        use safemlx::fast::CustomKernelConfig;
        thread_local! {static TABLES: std::cell::RefCell<Vec<(FlashPages,Array)>>=const{std::cell::RefCell::new(Vec::new())};}
        let table = TABLES.with(|tables| {
            let mut tables = tables.borrow_mut();
            if let Some((_, a)) = tables.iter().find(|(p, _)| *p == plan) {
                return a.clone();
            }
            let data = plan.table();
            let a = Array::from_slice(&data, &[data.len() as i32]);
            if tables.len() == 16 {
                tables.remove(0);
            }
            tables.push((plan, a.clone()));
            a
        });
        let mut inputs = [q; 22];
        inputs[..6].copy_from_slice(&[
            q,
            params[0],
            params[1],
            &table,
            normalizer[0],
            normalizer[1],
        ]);
        for i in 0..8 {
            let [k, v] = pages[i % pages.len()];
            inputs[6 + i] = k;
            inputs[14 + i] = v;
        }
        let config = |i: usize, shape| {
            CustomKernelConfig::new()
                .with_grid([plan.threads[i], 1, 1])
                .with_thread_group([256, 1, 1])
                .with_output_arg(shape, safemlx::Dtype::Float32)
        };
        let partials = flash_pages_kernel::apply(inputs, &config(0, plan.shape), stream)?;
        let mut shape = plan.shape;
        shape[2] = 1;
        flash_merge_kernel::apply([&partials, &table], &config(1, shape), stream)
    }

    pub(crate) fn packed_scores(
        q: &Array,
        k: &Array,
        binding: &PackedKv<Array>,
        reduction: super::matrix::BatchedDotReduction,
        stream: &Stream,
    ) -> Result<Array, Exception> {
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        {
            let grid = oi_kit_inference_nn::kv_encoding::PackedAttentionGrid::new(
                &q.shape()[..3],
                k.shape(),
                binding.widths[1],
            )
            .ok_or_else(unsupported)?;
            let table = binding.keys.as_ref().ok_or_else(unsupported)?;
            let sequential = reduction == super::matrix::BatchedDotReduction::Sequential;
            let args = Array::from_slice(&[k.dim(2), grid.rows, i32::from(sequential)], &[3]);
            let config = safemlx::fast::CustomKernelConfig::new()
                .with_template_arg_dtype("KV", packed_dtype(binding)?)
                .with_grid([grid.score_threads, 1, 1])
                .with_thread_group([32, 1, 1])
                .with_output_arg([q.dim(0), q.dim(1), q.dim(2), k.dim(2)], q.dtype());
            packed_scores_kernel::apply([q, k, table, &args], &config, stream)
        }
        #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
        {
            let _ = (q, k, binding, reduction, stream);
            Err(unsupported())
        }
    }

    pub(crate) fn packed_product(
        p: &Array,
        v: &Array,
        binding: &PackedKv<Array>,
        stream: &Stream,
    ) -> Result<Array, Exception> {
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        {
            let features = binding.widths[1];
            let grid = oi_kit_inference_nn::kv_encoding::PackedAttentionGrid::new(
                &p.shape()[..3],
                v.shape(),
                features,
            )
            .ok_or_else(unsupported)?;
            let parallel = binding.parallel_product_threads(&grid);
            let args = Array::from_slice(&[p.dim(3), grid.rows, 1, 0, 0], &[5]);
            let config = safemlx::fast::CustomKernelConfig::new()
                .with_template_arg_dtype("KV", packed_dtype(binding)?)
                .with_template_arg_int("PARALLEL_VALUES", i32::from(parallel.is_some()))
                .with_grid([parallel.unwrap_or(grid.product_threads), 1, 1])
                .with_thread_group([256, 1, 1])
                .with_output_arg(
                    [p.dim(0), p.dim(1), p.dim(2), features],
                    safemlx::Dtype::Float32,
                );
            packed_product_kernel::apply(
                [
                    p,
                    v,
                    binding.values.as_ref().ok_or_else(unsupported)?,
                    &args,
                ],
                &config,
                stream,
            )
        }
        #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
        {
            let _ = (p, v, binding, stream);
            Err(unsupported())
        }
    }

    pub(crate) fn roots(&self) -> impl Iterator<Item = &Array> {
        self.mass.iter().chain(&self.values)
    }

    /// Owned FP32 roots and overlapping accumulator updates.
    pub(crate) fn workspace_bytes(&self) -> u64 {
        self.mass
            .as_ref()
            .map_or(0, |array| (array.nbytes() as u64).saturating_mul(2))
            .saturating_add(
                self.values
                    .as_ref()
                    .map_or(0, |array| (array.nbytes() as u64).saturating_mul(2)),
            )
    }

    pub(crate) fn accumulate_mass(
        &mut self,
        scores: &Array,
        maximum: &Array,
        start: i32,
        stream: &Stream,
    ) -> Result<(), Exception> {
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        {
            use safemlx::{fast::CustomKernelConfig, Dtype};

            let width = scores.dim(-1);
            let rows = row_count(scores)?;
            let lanes = match &self.mass {
                Some(lanes) => lanes.clone(),
                None => safemlx::ops::zeros::<f32>(&[rows, 4], stream)?,
            };
            let geometry = Array::from_slice(&[rows, width, start], &[3]);
            let threads = rows
                .checked_mul(4)
                .ok_or_else(|| Exception::custom("BF16 attention dispatch size overflows"))?;
            let config = CustomKernelConfig::new()
                .with_grid([threads, 1, 1])
                .with_thread_group([128, 1, 1])
                .with_output_arg([rows, 4], Dtype::Float32);
            self.mass = Some(mass_kernel::apply(
                [scores, maximum, &lanes, &geometry],
                &config,
                stream,
            )?);
            Ok(())
        }
        #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
        {
            let _ = (scores, maximum, start, stream);
            Err(unsupported())
        }
    }

    pub(crate) fn accumulate_values(
        &mut self,
        scores: &Array,
        maximum: &Array,
        values: &Array,
        start: i32,
        end: i32,
        stream: &Stream,
    ) -> Result<(), Exception> {
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        {
            use oi_kit_inference_nn::arithmetic::Bf16DotGeometry;
            use safemlx::{fast::CustomKernelConfig, Dtype};

            let mass = self.mass.as_ref().ok_or_else(unsupported)?;
            let rows = row_count(scores)?;
            let probability_geometry = Array::from_slice(&[rows, scores.dim(3)], &[2]);
            let threads = i32::try_from(scores.size())
                .map_err(|_| Exception::custom("BF16 probability dispatch size overflows"))?;
            let probability_config = CustomKernelConfig::new()
                .with_grid([threads, 1, 1])
                .with_thread_group([128, 1, 1])
                .with_output_arg(scores.shape(), Dtype::Bfloat16);
            let probabilities = probability_kernel::apply(
                [scores, maximum, mass, &probability_geometry],
                &probability_config,
                stream,
            )?;
            let features = self.packed.as_ref().map_or(values.dim(3), |(_, v)| *v);
            let queries = scores.dim(2);
            let reduction = Bf16DotGeometry {
                rows: u64::try_from(queries).map_err(|_| unsupported())?,
                width: u64::try_from(end).map_err(|_| unsupported())?,
                columns: u64::try_from(features).map_err(|_| unsupported())?,
            }
            .value_reduction();
            let page = reduction.page(
                u64::try_from(start).map_err(|_| unsupported())?,
                usize::try_from(scores.dim(3)).map_err(|_| unsupported())?,
            );
            let lanes = reduction.lanes() as i32;
            let shape = [scores.dim(0), scores.dim(1), queries, features, lanes];
            let previous = match &self.values {
                Some(values) => values.clone(),
                None => safemlx::ops::zeros::<f32>(&shape, stream)?,
            };
            if let Some((table, _)) = self
                .packed
                .as_ref()
                .filter(|_| values.dtype() == Dtype::Uint8)
            {
                let grid = oi_kit_inference_nn::kv_encoding::PackedAttentionGrid::new(
                    &scores.shape()[..3],
                    values.shape(),
                    features,
                )
                .ok_or_else(unsupported)?;
                let args = Array::from_slice(
                    &[
                        scores.dim(3),
                        grid.rows,
                        lanes,
                        page.first_lane as i32,
                        page.interleaved as i32,
                    ],
                    &[5],
                );
                let config = CustomKernelConfig::new()
                    .with_grid([grid.value_threads, 1, 1])
                    .with_thread_group([256, 1, 1])
                    .with_output_arg(shape, Dtype::Float32);
                self.values = Some(packed_values_kernel::apply(
                    [&probabilities, values, table, &previous, &args],
                    &config,
                    stream,
                )?);
                return Ok(());
            }
            let geometry = Array::from_slice(
                &[
                    rows,
                    scores.dim(3),
                    page.first_lane as i32,
                    page.interleaved as i32,
                    queries,
                    scores.dim(1) / values.dim(1),
                    features,
                ],
                &[7],
            );
            let config = CustomKernelConfig::new()
                .with_template_arg_int("LANES", lanes)
                .with_grid([features, rows, lanes])
                .with_thread_group([32, 4, 1])
                .with_output_arg(shape, Dtype::Float32);
            self.values = Some(values_kernel::apply(
                [&probabilities, values, &previous, &geometry],
                &config,
                stream,
            )?);
            Ok(())
        }
        #[cfg(not(all(feature = "metal", not(feature = "cuda"))))]
        {
            let _ = (scores, maximum, values, start, end, stream);
            Err(unsupported())
        }
    }

    pub(crate) fn finish(self, stream: &Stream) -> Result<Array, Exception> {
        let values = self
            .values
            .ok_or_else(|| Exception::custom("BF16 attention has no completed value sweep"))?;
        let lane = |index| values.try_index_device((.., .., .., .., index), stream);
        let mut output = lane(0)?;
        for index in 1..values.dim(-1) {
            output = output.add(lane(index)?, stream)?;
        }
        output.as_dtype(safemlx::Dtype::Bfloat16, stream)
    }
}

fn unsupported() -> Exception {
    Exception::custom("ordered BF16 attention requires a Metal scan with established normalization")
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn row_count(scores: &Array) -> Result<i32, Exception> {
    i32::try_from(scores.size() / scores.dim(-1) as usize)
        .map_err(|_| Exception::custom("BF16 attention row count overflows"))
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
macro_rules! kernel {
    (@header) => {crate::backend::nn::arithmetic::metal_arithmetic_header()};
    (@header $header:expr) => {$header};
    ($module:ident, $name:literal, $source:literal, [$($input:literal),+], $output:literal, $contiguous:literal $(,$header:expr)?) => {
        mod $module {
            use super::*;
            use safemlx::fast::{CustomKernelConfig, MetalKernel};
            use std::cell::RefCell;

            thread_local! {
                static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
            }

            pub(super) fn apply<const N: usize>(
                inputs: [&Array; N],
                config: &CustomKernelConfig,
                stream: &Stream,
            ) -> Result<Array, Exception> {
                KERNEL.with(|cell| {
                    let mut kernel = cell.borrow_mut();
                    if kernel.is_none() {
                        *kernel = Some(MetalKernel::new(
                            $name,
                            [$($input),+],
                            [$output],
                            include_str!($source),
                            kernel!(@header $($header)?),
                            $contiguous,
                            false,
                        )?);
                    }
                    kernel
                        .as_ref()
                        .expect("initialized attention kernel")
                        .apply_device(inputs, config, stream)?
                        .pop()
                        .ok_or_else(|| Exception::custom("missing ordered attention output"))
                })
            }
        }
    };
}

#[cfg(all(feature = "metal", not(feature = "cuda")))]
kernel!(
    mass_kernel,
    "paged_bf16_softmax_mass",
    "paged_bf16_mass.metal",
    ["scores", "maximum", "previous", "geometry"],
    "mass",
    true
);
#[cfg(all(feature = "metal", not(feature = "cuda")))]
kernel!(
    values_kernel,
    "paged_bf16_weighted_values",
    "paged_bf16_values.metal",
    ["probabilities", "values", "previous", "geometry"],
    "output",
    false
);

#[cfg(all(feature = "metal", not(feature = "cuda")))]
kernel!(
    probability_kernel,
    "paged_bf16_probabilities",
    "paged_bf16_probabilities.metal",
    ["scores", "maximum", "mass", "geometry"],
    "probabilities",
    true
);

#[cfg(all(feature = "metal", not(feature = "cuda")))]
kernel!(
    scores_kernel,
    "retained_bf16_scores",
    "paged_bf16_scores.metal",
    ["q", "k"],
    "scores",
    false
);

#[cfg(all(feature = "metal", not(feature = "cuda")))]
kernel!(
    decode_values_kernel,
    "bf16_decode_values",
    "bf16_decode_values.metal",
    ["probs", "v"],
    "output",
    false
);

#[cfg(all(feature = "metal", not(feature = "cuda")))]
kernel!(
    packed_scores_kernel,
    "packed_bf16_scores",
    "packed_scores.metal",
    ["q", "keys", "params", "geometry"],
    "scores",
    true,
    oi_kit_inference_nn::kv_encoding::METAL_SOURCE
);
#[cfg(all(feature = "metal", not(feature = "cuda")))]
kernel!(
    packed_values_kernel,
    "packed_bf16_values",
    "packed_values.metal",
    ["p", "values", "params", "previous", "geometry"],
    "output",
    true,
    oi_kit_inference_nn::kv_encoding::METAL_SOURCE
);

#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn packed_dtype(binding: &PackedKv<Array>) -> Result<safemlx::Dtype, Exception> {
    use oi_kit_inference_checkpoint::StoredDtype;
    match binding.dtype {
        StoredDtype::F32 => Ok(safemlx::Dtype::Float32),
        StoredDtype::F16 => Ok(safemlx::Dtype::Float16),
        StoredDtype::BF16 => Ok(safemlx::Dtype::Bfloat16),
        _ => Err(unsupported()),
    }
}
#[cfg(all(feature = "metal", not(feature = "cuda")))]
kernel!(
    packed_product_kernel,
    "packed_page_product",
    "packed_product.metal",
    ["p", "values", "params", "geometry"],
    "output",
    true,
    oi_kit_inference_nn::kv_encoding::METAL_SOURCE
);

#[cfg(all(feature = "metal", not(feature = "cuda")))]
kernel!(
    packed_transform_kernel,
    "packed_transform",
    "packed_transform.metal",
    ["x", "params"],
    "output",
    true,
    oi_kit_inference_nn::kv_encoding::METAL_SOURCE
);

#[cfg(all(feature = "metal", not(feature = "cuda")))]
kernel!(
    flash_pages_kernel,
    "flash_pages",
    "flash_pages.metal",
    [
        "query", "kt", "vt", "geometry", "maximum", "mass", "k0", "k1", "k2", "k3", "k4", "k5",
        "k6", "k7", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7"
    ],
    "output",
    true,
    oi_kit_inference_nn::kv_encoding::METAL_SOURCE
);

#[cfg(all(feature = "metal", not(feature = "cuda")))]
kernel!(
    flash_merge_kernel,
    "flash_merge",
    "flash_merge.metal",
    ["partials", "geometry"],
    "output",
    true,
    oi_kit_inference_nn::kv_encoding::METAL_SOURCE
);
