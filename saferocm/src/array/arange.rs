//! Arithmetic sequences built on the device.

use std::sync::OnceLock;

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::kernel::{KernelArgs, KernelCompiler, KernelSource, TemplateArg};
use crate::kernels::{instantiated, SourceTable};
use crate::stream::Stream;

use super::kernels::ARRAY_PRELUDE;
use super::{launch_config, Array};

/// `KIND` 0 rounds through the round-to-odd `float` (F16, BF16), 1 converts
/// directly (F32, F64, integers), so every float result is rounded once.
const ARANGE_BODY: &str = r#"
extern "C" __global__ void ENTRY(T* out, long long start, long long step, unsigned long long n) {
    SAFEROCM_LOOP(n) {
        const long long v = (long long)((unsigned long long)start + i * (unsigned long long)step);
#if KIND == 0
        out[i] = T_FROM_F32(saferocm_i64_to_f32_odd(v));
#else
        out[i] = (T)v;
#endif
    }
}
"#;

/// The arange kernel for one output dtype (every dtype except Bool).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ArangeKernel {
    pub dtype: DType,
}

impl ArangeKernel {
    /// The kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        check_dtype(self.dtype)?;
        static TEXT: OnceLock<String> = OnceLock::new();
        static TABLE: OnceLock<SourceTable> = OnceLock::new();
        let text = TEXT
            .get_or_init(|| format!("#define NOP 1\n#define RANK 0\n{ARRAY_PRELUDE}{ARANGE_BODY}"));
        let kind = i64::from(matches!(self.dtype, DType::F16 | DType::BF16));
        instantiated(
            &TABLE,
            text,
            "saferocm_arange",
            &[
                ("T", TemplateArg::Type(self.dtype)),
                ("KIND", TemplateArg::Int(1 - kind)),
            ],
        )
    }

    /// Every instantiation, for ahead-of-time compilation.
    pub fn catalogue() -> Vec<ArangeKernel> {
        DType::ALL
            .into_iter()
            .filter(|&dtype| dtype != DType::Bool)
            .map(|dtype| Self { dtype })
            .collect()
    }
}

fn check_dtype(dtype: DType) -> Result<()> {
    if dtype == DType::Bool {
        return Err(Error::UnsupportedDType {
            op: "arange",
            dtype,
        });
    }
    Ok(())
}

impl Array {
    /// The one-dimensional contiguous array `start + i * step` for `i` in
    /// `0..len`. Each element is computed in wrapping 64-bit integer
    /// arithmetic and then converted to `dtype` by the array casting rules:
    /// integers wrap and floats are rounded once to nearest even. Bool is
    /// not supported.
    pub fn arange(
        stream: &Stream,
        dtype: DType,
        start: i64,
        step: i64,
        len: usize,
    ) -> Result<Self> {
        check_dtype(dtype)?;
        let out = Self::empty(stream.device(), dtype, &[len])?;
        if len == 0 {
            return Ok(out);
        }
        let device = stream.device();
        let (function, _) =
            device.load_kernel(ArangeKernel { dtype }.source()?, &KernelCompiler::global())?;
        let mut args = KernelArgs::new();
        args.buffer_at(&out.buffer, 0)?
            .value(start)
            .value(step)
            .value(len as u64);
        // SAFETY: the kernel takes (out, start, step, n) and writes elements
        // `0..n` of `out`, a fresh contiguous array of `n` elements.
        unsafe { function.launch(stream, launch_config(device, len)?, &args)? };
        Ok(out)
    }
}
