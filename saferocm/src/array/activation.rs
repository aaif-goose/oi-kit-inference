//! Elementwise activations with a parameter, in one launch.
//!
//! `softplus` with `beta` is defined by the elementary operations it is
//! composed of elsewhere in this crate, so it equals that composition bit
//! for bit for finite values (NaN results stay NaN): with `s = x * beta`, the result is `x` when `s > 20` (the
//! correction is below the compute type's resolution there and `exp` would
//! overflow sooner), otherwise `log1p(exp(s)) / beta`. Each operation is
//! one rounded operation of the compute type (`float`, `double` for F64),
//! with the same `exp` and `log1p` as the unary kernels; the result is
//! rounded once to the dtype.

use std::sync::OnceLock;

use crate::dtype::DType;
use crate::error::{mul, Error, Result};
use crate::kernel::{KernelArgs, KernelCompiler, KernelSource, LaunchConfig, TemplateArg};
use crate::kernels::{instantiated, SourceTable};
use crate::stream::Stream;

use super::{blocks_per_multiprocessor, Array};

/// The dtypes of [`Array::softplus`].
pub const ACTIVATION_DTYPES: [DType; 4] = [DType::F32, DType::F16, DType::BF16, DType::F64];

const SOFTPLUS_BODY: &str = r#"
#pragma clang fp contract(off)
#if KIND == 1
typedef double C;
#define LOAD(x) (x)
#define STORE(v) (v)
#define F(name) name
#else
typedef float C;
#define LOAD(x) T_TO_F32(x)
#define STORE(v) T_FROM_F32(v)
#define F(name) name##f
#endif
extern "C" __global__ void ENTRY(T* out, const T* in, C beta, unsigned long long n) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        const C x = LOAD(in[i]);
        const C s = x * beta;
        C y;
        if (s > (C)20) {
            y = x;
        } else {
            const C e = F(exp)(s);
            const C l = F(log1p)(e);
            y = l / beta;
        }
        out[i] = STORE(y);
    }
}
"#;

/// The softplus kernel for one dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SoftplusKernel {
    pub dtype: DType,
}

impl SoftplusKernel {
    /// The kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        if !ACTIVATION_DTYPES.contains(&self.dtype) {
            return Err(Error::UnsupportedDType {
                op: "softplus",
                dtype: self.dtype,
            });
        }
        static TABLE: OnceLock<SourceTable> = OnceLock::new();
        instantiated(
            &TABLE,
            SOFTPLUS_BODY,
            "saferocm_softplus",
            &[
                ("T", TemplateArg::Type(self.dtype)),
                (
                    "KIND",
                    TemplateArg::Int(i64::from(self.dtype == DType::F64)),
                ),
            ],
        )
    }

    /// Every instantiation, for ahead-of-time compilation.
    pub fn catalogue() -> Vec<SoftplusKernel> {
        ACTIVATION_DTYPES.map(|dtype| Self { dtype }).to_vec()
    }
}

impl Array {
    /// `softplus(x) = log1p(exp(x * beta)) / beta`, or `x` where `x * beta >
    /// 20`, elementwise as a new contiguous array of the same shape and
    /// dtype (F32, F16, BF16 or F64) in one launch (see the module
    /// documentation for the arithmetic). A non-contiguous input is first
    /// copied. `beta` must be finite and positive.
    pub fn softplus(&self, stream: &Stream, beta: f32) -> Result<Array> {
        if !beta.is_finite() || beta <= 0.0 {
            return Err(Error::InvalidArgument(format!(
                "softplus: beta must be finite and positive, got {beta}"
            )));
        }
        let kernel = SoftplusKernel { dtype: self.dtype };
        let source = kernel.source()?;
        self.check_device(stream)?;
        let compact;
        let input = if self.is_contiguous() {
            self
        } else {
            compact = self.contiguous(stream)?;
            &compact
        };
        let out = Array::empty_on(stream, self.dtype, self.shape())?;
        let n = out.element_count();
        if n == 0 {
            return Ok(out);
        }
        let device = stream.device();
        let (function, _) = device.load_kernel(source, &KernelCompiler::global())?;
        let mut args = KernelArgs::new();
        args.buffer_at(&out.buffer, 0)?.input_at(
            &input.buffer,
            mul(
                input.layout.offset(),
                input.dtype.size(),
                "softplus input offset",
            )?,
        )?;
        if self.dtype == DType::F64 {
            args.value(f64::from(beta));
        } else {
            args.value(beta);
        }
        args.value(n as u64);
        let mut config = LaunchConfig::linear(n, 256)?;
        config.grid[0] = config.grid[0].min(blocks_per_multiprocessor(device, 32));
        // SAFETY: the kernel takes (out, in, beta, n) with `beta` in the
        // compute type; it reads elements `0..n` of the contiguous input
        // from its offset and writes elements `0..n` of the fresh output.
        unsafe { function.launch(stream, config, &args)? };
        Ok(out)
    }
}
