//! The only raw CUDA operation here submits a fixed, shape-checked row kernel.
use super::{Rows, Stage};
use candle_core::{
    cuda_backend::{
        cudarc::{
            driver::{DeviceRepr, LaunchConfig, PushKernelArg, ValidAsZeroBits},
            nvrtc::compile_ptx,
        },
        CudaDType,
    },
    CpuStorage, CudaStorage, CustomOp1, Layout, Result, Shape,
};
use oi_kit_inference_core::performance::{self, add};
use std::sync::OnceLock;

const ENTRY_POINTS: &str = r#"
#define PARAMS unsigned rows, unsigned width, unsigned stride, unsigned a, unsigned b, unsigned c, unsigned d
#define ROW unsigned row = blockIdx.x * blockDim.x + threadIdx.x; if (row >= rows) return
extern "C" __global__ void router_narrow(const long long* x, int* out, PARAMS) {
    ROW;
    for (unsigned i = 0; i < width; ++i) out[size_t(row)*stride + i] = int(x[size_t(row)*a + size_t(i)*b]);
}
extern "C" __global__ void router_widen(const int* x, long long* out, PARAMS) {
    ROW;
    for (unsigned i = 0; i < width; ++i) out[size_t(row)*stride + i] = x[size_t(row)*a + size_t(i)*b];
}
extern "C" __global__ void router_bfloat16(const float* x, unsigned short* out, PARAMS) {
    ROW; out[row] = route_bf16(x[row]);
}
extern "C" __global__ void router_softmax(const float* x, float* out, PARAMS) {
    ROW; route_softmax(x + size_t(row)*width, out + size_t(row)*stride, width);
}
extern "C" __global__ void f32_top_indices(const float* x, unsigned* ids, PARAMS) {
    ROW; top_positions(x + size_t(row)*width, ids + size_t(row)*stride, width, stride);
}
extern "C" __global__ void router_rank(const float* x, unsigned* ids, PARAMS) {
    ROW; route_rank(x + size_t(row)*width, ids + size_t(row)*stride, width, a, b, c, d != 0);
}
extern "C" __global__ void router_normalize(const float* x, float* out, PARAMS) {
    ROW; route_weights(x + size_t(row)*width, out + size_t(row)*stride, width, a != 0,
                       __uint_as_float(b), __uint_as_float(c));
}
"#;

impl Rows {
    fn launch_cuda<I: CudaDType, T: DeviceRepr + CudaDType + ValidAsZeroBits>(
        &self,
        storage: &CudaStorage,
        layout: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let shape = Shape::from((self.rows as usize, self.stride as usize));
        let start = layout.start_offset();
        let extent = if matches!(self.stage, Stage::Widen | Stage::Narrow) {
            let strides = [self.args[0] as usize, self.args[1] as usize];
            if layout.dims() != [self.rows as usize, self.width as usize]
                || layout.stride() != strides
            {
                candle_core::bail!("CUDA router index layout differs");
            }
            (self.rows as usize - 1)
                .checked_mul(strides[0])
                .and_then(|span| {
                    span.checked_add((self.width as usize - 1).checked_mul(strides[1])?)
                })
                .and_then(|span| span.checked_add(1))
        } else {
            if !layout.is_contiguous() || layout.dims() != [self.rows as usize, self.width as usize]
            {
                candle_core::bail!("CUDA routing requires contiguous score rows");
            }
            (self.rows as usize).checked_mul(self.width as usize)
        };
        let end = extent
            .and_then(|span| start.checked_add(span))
            .ok_or_else(|| candle_core::Error::Msg("CUDA router input extent overflow".into()))?;
        let input = storage
            .as_cuda_slice::<I>()?
            .try_slice(start..end)
            .ok_or_else(|| candle_core::Error::Msg("CUDA routing input exceeds storage".into()))?;
        static PTX: OnceLock<std::result::Result<String, String>> = OnceLock::new();
        let ptx = PTX
            .get_or_init(|| {
                let source = [
                    "typedef unsigned int uint;\n#define INFINITY __int_as_float(0x7f800000)\n",
                    oi_kit_inference_nn::arithmetic::STABLE_EXP_SOURCE,
                    oi_kit_inference_nn::routing_selection::PARTITION_SOURCE,
                    oi_kit_inference_nn::routing_selection::F32_ROUTING_SOURCE,
                    include_str!("top_indices.h"),
                    include_str!("greedy.h"),
                    ENTRY_POINTS,
                ]
                .join("\n");
                compile_ptx(source)
                    .map(|p| p.to_src())
                    .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| candle_core::Error::Msg(e.clone()))?;
        let dev = &storage.device;
        let func = dev.get_or_load_custom_func(self.stage.kernel(), "oi_f32_routing", ptx)?;
        let count = (self.rows as usize)
            .checked_mul(self.stride as usize)
            .filter(|&n| n.checked_mul(size_of::<T>()).is_some())
            .ok_or_else(|| candle_core::Error::Msg("CUDA router output extent overflow".into()))?;
        let mut output = dev
            .cuda_stream()
            .alloc_zeros::<T>(count)
            .map_err(candle_core::Error::wrap)?;
        let mut args = func.builder();
        args.arg(&input)
            .arg(&mut output)
            .arg(&self.rows)
            .arg(&self.width)
            .arg(&self.stride);
        for value in &self.args {
            args.arg(value);
        }
        let (blocks, threads) = if matches!(self.stage, Stage::Greedy) {
            (self.rows, 256)
        } else {
            (self.rows.div_ceil(32), 32)
        };
        // SAFETY: The private entry points take the typed, bounds-checked input, a
        // fresh output of the declared element type, and seven u32 arguments. Each
        // checked row belongs to one thread, or to one 256-thread block for
        // greedy selection (one slot per thread, lane zero writes the ID).
        // Rank reserves width IDs and two words per restricted partition.
        // The tracked views live through submission.
        #[allow(unsafe_code)]
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (blocks, 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(candle_core::Error::wrap)?;
        performance::record(|c| {
            add(&mut c.kernel_launches, 1);
            add(&mut c.allocations, 1);
            add(&mut c.allocated_bytes, (count * size_of::<T>()) as u64);
        });
        performance::implementation(self.stage.kernel());
        Ok((CudaStorage::wrap_cuda_slice(output, dev.clone()), shape))
    }
}
impl CustomOp1 for Rows {
    fn name(&self) -> &'static str {
        self.stage.kernel()
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("CUDA row operator requires CUDA storage")
    }
    fn cuda_fwd(&self, storage: &CudaStorage, layout: &Layout) -> Result<(CudaStorage, Shape)> {
        match self.stage {
            Stage::Softmax | Stage::Normalize => self.launch_cuda::<f32, f32>(storage, layout),
            Stage::Bfloat16 => self.launch_cuda::<f32, half::bf16>(storage, layout),
            Stage::Rank => self.launch_cuda::<f32, i32>(storage, layout),
            Stage::TopIndices | Stage::Greedy => self.launch_cuda::<f32, u32>(storage, layout),
            Stage::Narrow => self.launch_cuda::<i64, i32>(storage, layout),
            Stage::Widen => self.launch_cuda::<i32, i64>(storage, layout),
        }
    }
}
