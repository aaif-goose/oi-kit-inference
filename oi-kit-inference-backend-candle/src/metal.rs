//! Shared shader compilation and dispatch for Candle Metal operators.

use candle_core::{
    backend::BackendStorage, CpuStorage, CustomOp1, CustomOp2, CustomOp3, DType, Layout,
    MetalDevice, MetalStorage, Result, Shape, Tensor,
};
use candle_metal_kernels::metal::{ComputePipeline, Library};
use objc2_metal::{MTLCompileOptions, MTLSize};
use oi_kit_inference_core::performance::{self, add};
use std::{cell::RefCell, collections::HashMap};

struct Kernels {
    library: Library,
    pipelines: HashMap<&'static str, ComputePipeline>,
}

// Keep independent caches per thread and device. An ordinary operator never
// compiles attention or ordered arithmetic, even on first use of the device.
type Cache = RefCell<Option<(candle_core::metal_backend::DeviceId, Kernels)>>;
thread_local! {
    static GENERAL: Cache = const { RefCell::new(None) };
    static KV: Cache = const { RefCell::new(None) };
    static ORDERED: Cache = const { RefCell::new(None) };
}

const PRELUDE: &str = "#include <metal_stdlib>\nusing namespace metal;\n";

fn general_source() -> String {
    [
        PRELUDE,
        oi_kit_inference_nn::arithmetic::STABLE_EXP_SOURCE,
        oi_kit_inference_nn::routing_selection::PARTITION_SOURCE,
        oi_kit_inference_nn::routing_selection::F32_ROUTING_SOURCE,
        include_str!("row_kernels/top_indices.h"),
        include_str!("row_kernels/greedy.h"),
        include_str!("grouped/routing.metal"),
        include_str!("metal_bf16.metal"),
        include_str!("metal_quantized.metal"),
        include_str!("metal_f32.metal"),
        include_str!("residual_depthwise.metal"),
        include_str!("grouped/indexed.metal"),
    ]
    .join("\n")
}

fn kv_source() -> String {
    [
        PRELUDE,
        oi_kit_inference_nn::kv_encoding::METAL_SOURCE,
        include_str!("cache/encoding.metal"),
    ]
    .join("\n")
}

fn ordered_source() -> String {
    use oi_kit_inference_nn::arithmetic::{ordered_metal as math, STABLE_EXP_SOURCE};
    [
        PRELUDE,
        STABLE_EXP_SOURCE,
        oi_kit_inference_nn::routing_selection::PARTITION_SOURCE,
        oi_kit_inference_nn::routing_selection::F32_ROUTING_SOURCE,
        math::sigmoid_header(),
        math::TANH,
        math::PAIRED_TANH,
        math::VECTOR_EXP,
        math::SOFTMAX_MASS,
        math::ROW_SUM,
        include_str!("ordered.metal"),
        include_str!("grouped/selection.metal"),
    ]
    .join("\n")
}

fn pipeline(device: &MetalDevice, name: &'static str) -> Result<ComputePipeline> {
    let (cache, source): (_, fn() -> String) = if name.starts_with("kv_") {
        (&KV, kv_source)
    } else if name.starts_with("of32_") {
        (&ORDERED, ordered_source)
    } else {
        (&GENERAL, general_source)
    };
    cache.with(|entry| {
        let mut entry = entry.borrow_mut();
        if entry.as_ref().is_none_or(|(id, _)| *id != device.id()) {
            let options = MTLCompileOptions::new();
            #[allow(deprecated)]
            options.setFastMathEnabled(false);
            let library = device
                .device()
                .new_library_with_source(&source(), Some(&options))
                .map_err(candle_core::Error::wrap)?;
            *entry = Some((
                device.id(),
                Kernels {
                    library,
                    pipelines: HashMap::new(),
                },
            ));
        }
        let (_, kernels) = entry.as_mut().unwrap();
        if let Some(pipeline) = kernels.pipelines.get(name) {
            return Ok(pipeline.clone());
        }
        let function = kernels
            .library
            .get_function(name, None)
            .map_err(candle_core::Error::wrap)?;
        let pipeline = device
            .device()
            .new_compute_pipeline_state_with_function(&function)
            .map_err(candle_core::Error::wrap)?;
        kernels.pipelines.insert(name, pipeline.clone());
        Ok(pipeline)
    })
}

/// Maps two trailing matrix dimensions and their batch axes to shader strides.
/// Callers make higher-rank flattened projection batches contiguous first.
pub(crate) fn matrix_strides(layout: &Layout) -> [usize; 4] {
    match layout.stride() {
        [batch, head, row, channel] => [*batch, *head, *row, *channel],
        [batch, row, channel] => [*batch, 0, *row, *channel],
        [row, channel] => [0, 0, *row, *channel],
        _ => {
            let dims = layout.dims();
            let columns = dims[dims.len() - 1];
            [dims[dims.len() - 2] * columns, 0, columns, 1]
        }
    }
}

pub(crate) fn size(width: usize) -> MTLSize {
    MTLSize {
        width,
        height: 1,
        depth: 1,
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Launch<'a> {
    pub(crate) kernel: &'static str,
    pub(crate) shape: &'a Shape,
    pub(crate) dtype: DType,
    pub(crate) grid: MTLSize,
    pub(crate) group: usize,
}

impl<'a> Launch<'a> {
    /// An exact two-dimensional FP32 grid. Row kernels use one SIMD group
    /// along x, while pointwise kernels use the flattened element count.
    pub(crate) fn ordered(
        kernel: &'static str,
        shape: &'a Shape,
        width: usize,
        height: usize,
    ) -> Self {
        Self {
            kernel,
            shape,
            dtype: DType::F32,
            grid: MTLSize {
                width,
                height,
                depth: 1,
            },
            group: 32,
        }
    }

    pub(crate) fn unary<const N: usize>(self, input: &Tensor, args: [u32; N]) -> Result<Tensor> {
        input.contiguous()?.apply_op1_no_bwd(&Operator {
            launch: self,
            args,
            fourth: None,
        })
    }

    pub(crate) fn unary_strided<const N: usize>(
        self,
        input: &Tensor,
        args: [u32; N],
    ) -> Result<Tensor> {
        input.apply_op1_no_bwd(&Operator {
            launch: self,
            args,
            fourth: None,
        })
    }

    pub(crate) fn binary<const N: usize>(
        self,
        lhs: &Tensor,
        rhs: &Tensor,
        args: [u32; N],
    ) -> Result<Tensor> {
        lhs.contiguous()?.apply_op2_no_bwd(
            &rhs.contiguous()?,
            &Operator {
                launch: self,
                args,
                fourth: None,
            },
        )
    }

    pub(crate) fn binary_strided<const N: usize>(
        self,
        lhs: &Tensor,
        rhs: &Tensor,
        args: [u32; N],
    ) -> Result<Tensor> {
        lhs.apply_op2_no_bwd(
            rhs,
            &Operator {
                launch: self,
                args,
                fourth: None,
            },
        )
    }

    pub(crate) fn ternary<const N: usize>(
        self,
        first: &Tensor,
        second: &Tensor,
        third: &Tensor,
        args: [u32; N],
    ) -> Result<Tensor> {
        first.contiguous()?.apply_op3_no_bwd(
            &second.contiguous()?,
            &third.contiguous()?,
            &Operator {
                launch: self,
                args,
                fourth: None,
            },
        )
    }

    /// Candle exposes at most three operator inputs. Capture the fourth
    /// read-only operand for the duration of this forward-only dispatch.
    pub(crate) fn quaternary<const N: usize>(
        self,
        [a, b, c, d]: [&Tensor; 4],
        args: [u32; N],
    ) -> Result<Tensor> {
        a.contiguous()?.apply_op3_no_bwd(
            &b.contiguous()?,
            &c.contiguous()?,
            &Operator {
                launch: self,
                args,
                fourth: Some(&d.contiguous()?),
            },
        )
    }

    /// Forward-only dispatch with two independently owned results. Bind the
    /// second output separately so retaining it never pins the first one.
    pub(crate) fn pair<const N: usize>(
        self,
        tensors: &[&Tensor],
        second: Shape,
        args: [u32; N],
    ) -> Result<(Tensor, Tensor)> {
        let guards = tensors
            .iter()
            .map(|t| t.storage_and_layout())
            .collect::<Vec<_>>();
        let mut inputs = Vec::with_capacity(guards.len());
        for (storage, layout) in &guards {
            let candle_core::Storage::Metal(storage) = &**storage else {
                candle_core::bail!("expected Metal storage")
            };
            if !layout.is_contiguous() {
                candle_core::bail!("expected contiguous Metal inputs")
            }
            inputs.push((storage, *layout));
        }
        let device = inputs[0].0.device();
        if inputs.iter().any(|(s, _)| s.device().id() != device.id()) {
            candle_core::bail!("Metal input device mismatch")
        }
        let buffer = device
            .new_buffer_builder()
            .with_size_for(second.elem_count(), self.dtype)
            .build()?;
        performance::record(|c| {
            add(&mut c.allocations, 1);
            add(
                &mut c.allocated_bytes,
                (second.elem_count() * self.dtype.size_in_bytes()) as u64,
            );
        });
        let extra = MetalStorage::new(buffer, device.clone(), second.elem_count(), self.dtype);
        let (first, shape) = self.dispatch(&inputs, args, Some(&extra))?;
        let tensor = |storage, shape| {
            Tensor::from_storage(
                candle_core::Storage::Metal(storage),
                shape,
                candle_core::op::BackpropOp::none(),
                false,
            )
        };
        Ok((tensor(first, shape), tensor(extra, second)))
    }

    pub(crate) fn run<const N: usize>(
        self,
        inputs: &[(&MetalStorage, &Layout)],
        args: [u32; N],
    ) -> Result<(MetalStorage, Shape)> {
        self.dispatch(inputs, args, None)
    }

    fn dispatch<const N: usize>(
        self,
        inputs: &[(&MetalStorage, &Layout)],
        args: [u32; N],
        extra: Option<&MetalStorage>,
    ) -> Result<(MetalStorage, Shape)> {
        let _ = u32::try_from(self.grid.width)?;
        let _ = u32::try_from(self.grid.height)?;
        let device = inputs[0].0.device();
        let count = self.shape.elem_count();
        let pipeline = pipeline(device, self.kernel)?;
        let output = device
            .new_buffer_builder()
            .with_size_for(count, self.dtype)
            .build()?;
        let command = device.command_encoder()?;
        let encoder = command.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        for (slot, (input, layout)) in inputs.iter().enumerate() {
            let offset = layout.start_offset() * input.dtype().size_in_bytes();
            encoder.set_input_buffer(slot, Some(input.buffer()), offset);
        }
        encoder.set_output_buffer(inputs.len(), Some(&output), 0);
        if let Some(extra) = extra {
            encoder.set_output_buffer(inputs.len() + 1, Some(extra.buffer()), 0);
        }
        if N != 0 {
            encoder.set_bytes(inputs.len() + 1 + usize::from(extra.is_some()), &args);
        }
        encoder.dispatch_threads(self.grid, size(self.group));
        // Only direct dispatches are observable here. Candle's internal
        // kernels, command buffer rollover and pool reuse are opaque.
        performance::record(|c| {
            add(&mut c.kernel_launches, 1);
            add(&mut c.allocations, 1);
            add(
                &mut c.allocated_bytes,
                (count * self.dtype.size_in_bytes()) as u64,
            );
        });
        performance::implementation(self.kernel);
        Ok((
            MetalStorage::new(output, device.clone(), count, self.dtype),
            self.shape.clone(),
        ))
    }
}

struct Operator<'a, const N: usize> {
    fourth: Option<&'a Tensor>,
    launch: Launch<'a>,
    args: [u32; N],
}

impl<const N: usize> CustomOp1 for Operator<'_, N> {
    fn name(&self) -> &'static str {
        self.launch.kernel
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("{} requires Metal storage", self.launch.kernel)
    }
    fn metal_fwd(&self, input: &MetalStorage, layout: &Layout) -> Result<(MetalStorage, Shape)> {
        self.launch.run(&[(input, layout)], self.args)
    }
}

impl<const N: usize> CustomOp2 for Operator<'_, N> {
    fn name(&self) -> &'static str {
        self.launch.kernel
    }
    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("{} requires Metal storage", self.launch.kernel)
    }
    fn metal_fwd(
        &self,
        lhs: &MetalStorage,
        left: &Layout,
        rhs: &MetalStorage,
        right: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        self.launch.run(&[(lhs, left), (rhs, right)], self.args)
    }
}

impl<const N: usize> CustomOp3 for Operator<'_, N> {
    fn name(&self) -> &'static str {
        self.launch.kernel
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("{} requires Metal storage", self.launch.kernel)
    }

    fn metal_fwd(
        &self,
        first: &MetalStorage,
        first_layout: &Layout,
        second: &MetalStorage,
        second_layout: &Layout,
        third: &MetalStorage,
        third_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let inputs = [
            (first, first_layout),
            (second, second_layout),
            (third, third_layout),
        ];
        if let Some(tensor) = self.fourth {
            let (storage, layout) = tensor.storage_and_layout();
            let candle_core::Storage::Metal(storage) = &*storage else {
                candle_core::bail!("expected Metal operand")
            };
            if storage.device().id() != first.device().id() {
                candle_core::bail!("Metal operand device mismatch")
            }
            self.launch.run(
                &[inputs[0], inputs[1], inputs[2], (storage, layout)],
                self.args,
            )
        } else {
            self.launch.run(&inputs, self.args)
        }
    }
}

/// Bind an ordered set of page views without concatenating their storage.
pub(crate) struct PageLaunch<'a> {
    pub launch: Launch<'a>,
    pub pages: &'a [Tensor],
}
impl CustomOp1 for PageLaunch<'_> {
    fn name(&self) -> &'static str {
        self.launch.kernel
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("Metal pages require a GPU")
    }
    fn metal_fwd(&self, input: &MetalStorage, layout: &Layout) -> Result<(MetalStorage, Shape)> {
        let guards = self
            .pages
            .iter()
            .map(Tensor::storage_and_layout)
            .collect::<Vec<_>>();
        let mut inputs = vec![(input, layout)];
        for (guard, view) in &guards {
            let candle_core::Storage::Metal(storage) = &**guard else {
                candle_core::bail!("invalid Metal page")
            };
            if storage.device().id() != input.device().id() {
                candle_core::bail!("Metal page device mismatch")
            }
            inputs.push((storage, *view));
        }
        self.launch.run(&inputs, [])
    }
}
