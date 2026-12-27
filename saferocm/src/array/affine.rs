//! BF16 affine products in stored-row order, including incomplete reduction tiles.

use crate::error::{mul, Error, Result};
use crate::kernel::{KernelArgs, KernelCompiler, LaunchConfig};
use crate::{DType, Stream};

use super::{blocks_per_multiprocessor, Array, LinalgKernel};

pub(super) const AFFINE: &str = r#"
#pragma clang fp contract(off)
extern "C" __global__ void ENTRY(
    T* out, const T* input, const T* weights, const T* bias,
    unsigned long long count, unsigned long long width, unsigned long long columns)
{
    using index = unsigned long long;
    const unsigned lane = threadIdx.x % 32;
    const index aligned = width / 32 * 32, tail = width / 8 * 8;
    for (index i = (index(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
         i < count; i += index(gridDim.x) * blockDim.x / 32) {
        const T* x = input + (i / columns) * width;
        const T* w = weights + (i % columns) * width;
        float sum = 0.f;
        for (index k = lane; k < aligned; k += 32)
            sum += T_TO_F32(x[k]) * T_TO_F32(w[k]);
        for (int step = 16; step >= 4; step /= 2)
            sum += __shfl_down(sum, step, 32);
        const float b = __shfl(sum, 1, 32);
        const float c = __shfl(sum, 2, 32);
        const float d = __shfl(sum, 3, 32);
        if (lane == 0) {
            float result = (sum + b) + (c + d);
            float t[4] = {};
            for (index k = aligned; k < tail; ++k)
                t[k % 4] += T_TO_F32(x[k]) * T_TO_F32(w[k]);
            result += (t[0] + t[1]) + (t[2] + t[3]);
            for (index k = tail; k < width; ++k)
                result += T_TO_F32(x[k]) * T_TO_F32(w[k]);
            if (bias) result += T_TO_F32(bias[i % columns]);
            out[i] = T_FROM_F32(result);
        }
    }
}
"#;

impl Array {
    /// Multiply BF16 rows by the transpose of a BF16 weight matrix and
    /// optionally add a BF16 bias before the only output rounding. Complete
    /// 32-element groups accumulate by lane in FP32, reduce to four partial
    /// sums, then merge pairwise. The remainder uses a separate four-lane
    /// sum for groups of eight followed by scalar additions.
    pub fn bf16_row_affine(
        &self,
        stream: &Stream,
        weights: &Array,
        bias: Option<&Array>,
    ) -> Result<Self> {
        let [columns, width] = *weights.shape() else {
            return Err(Error::InvalidArgument("affine requires a matrix".into()));
        };
        if width == 0
            || self.shape().last() != Some(&width)
            || bias.is_some_and(|b| b.shape() != [columns])
        {
            return Err(Error::InvalidArgument(
                "incompatible affine dimensions".into(),
            ));
        }
        for operand in [self, weights].into_iter().chain(bias) {
            operand.check_device(stream)?;
            if operand.dtype != DType::BF16 {
                return Err(Error::DTypeMismatch {
                    op: "bf16_row_affine",
                    expected: DType::BF16,
                    found: operand.dtype,
                });
            }
        }
        let mut shape = self.shape().to_vec();
        *shape.last_mut().expect("checked feature axis") = columns;
        let output = Self::empty_on(stream, self.dtype, &shape)?;
        let count = output.element_count();
        if count == 0 {
            return Ok(output);
        }
        let input = self.contiguous(stream)?;
        let weights = weights.contiguous(stream)?;
        let bias = bias.map(|b| b.contiguous(stream)).transpose()?;
        let device = stream.device();
        let (function, _) = device.load_kernel(
            LinalgKernel::Bf16RowAffine.source()?,
            &KernelCompiler::global(),
        )?;
        let mut args = KernelArgs::new();
        args.buffer_at(&output.buffer, 0)?;
        for operand in [&input, &weights].into_iter().chain(bias.as_ref()) {
            args.input_at(
                &operand.buffer,
                mul(
                    operand.layout.offset(),
                    operand.dtype.size(),
                    "affine offset",
                )?,
            )?;
        }
        if bias.is_none() {
            args.value(0u64);
        }
        args.value(count as u64)
            .value(width as u64)
            .value(columns as u64);
        let config = LaunchConfig {
            grid: [
                count
                    .div_ceil(8)
                    .min(blocks_per_multiprocessor(device, 32) as usize) as u32,
                1,
                1,
            ],
            block: [256, 1, 1],
            shared_memory_bytes: 0,
        };
        // SAFETY: four device pointers (optional null bias) and three u64s
        // match ENTRY. The contiguous rows and bias have the checked extents.
        // Each group of 32 writes one distinct in-bounds output per iteration.
        unsafe { function.launch(stream, config, &args)? };
        Ok(output)
    }
}
