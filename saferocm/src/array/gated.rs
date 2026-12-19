//! The gated product `activation(gate) * up` in one elementwise launch.

use std::sync::OnceLock;

use crate::dtype::DType;
use crate::error::{mul, Error, Result};
use crate::kernel::{KernelArgs, KernelCompiler, KernelSource, KernelValue, TemplateArg};
use crate::kernels::{instantiated, SourceTable};
use crate::stream::Stream;

use super::kernels::{rank_bucket, ARRAY_PRELUDE, RANK_BUCKETS};
use super::layout::{broadcast_shapes, Collapsed};
use super::{launch_config, push_geometry, Array};

/// The dtypes of [`Array::gated_product`].
pub const GATED_DTYPES: [DType; 4] = [DType::F32, DType::F16, DType::BF16, DType::F64];

/// The activation of the gate in [`Array::gated_product`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GateActivation {
    /// `gate / (1 + exp(-gate))`.
    Silu,
    /// `gate * sigmoid(gate * multiplier)`: the product `gate *
    /// multiplier`, the sigmoid `1 / (1 + exp(-x))` and the product with
    /// the gate are each rounded to the dtype. With `multiply_first`, the
    /// output is `(gate * up) * sigmoid(...)` with `gate * up` rounded.
    Sigmoid {
        multiplier: f32,
        multiply_first: bool,
    },
    /// `0.5 * gate * (1 + erf(gate / sqrt(2)))`. For F16, the product of
    /// `0.5 * gate` and the bracket is rounded to F16 as the elementwise
    /// [`UnaryOp::GeluErf`](crate::UnaryOp::GeluErf) rounds it, not
    /// through a rounded `float`.
    GeluErf,
    /// `0.5 * gate * (1 + tanh(sqrt(2 / pi) * (gate + 0.044715 * gate³)))`,
    /// rounded for F16 as [`UnaryOp::GeluTanh`](crate::UnaryOp::GeluTanh)
    /// rounds it.
    GeluTanh,
}

/// Parameters of [`Array::gated_product`]. Bounds and the offset are
/// rounded to the dtype before use.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatedParams {
    pub activation: GateActivation,
    /// The gate is first replaced by `min(gate, bound)`.
    pub gate_upper_bound: Option<f32>,
    /// `up` is first clamped to `[-bound, bound]` by `max` then `min`.
    pub up_absolute_bound: Option<f32>,
    /// Added to the clamped `up` (and rounded) when nonzero.
    pub up_offset: f32,
}

/// The gated-product kernel for one dtype and rank bucket.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GatedKernel {
    pub dtype: DType,
    pub rank: usize,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(crate) struct GatedValues {
    gate_bound: f32,
    up_bound: f32,
    up_offset: f32,
    multiplier: f32,
    activation: i32,
    flags: i32,
}

impl KernelValue for GatedValues {}

const GATE_BOUND: i32 = 1;
const UP_BOUND: i32 = 2;
const UP_OFFSET: i32 = 4;

const GATED_BODY: &str = r#"
/* The value as a rounded `float`: the empty assembly keeps the compiler
   from converting an unrounded product straight to a 16-bit float, so
   each conversion rounds the `float` result once, as a separate kernel
   storing it would. */
__device__ inline float saferocm_float(float v) {
    __asm__ volatile("" : "+v"(v));
    return v;
}
#if KIND == 1
typedef double C;
#define LOAD(x) (x)
#define STORE(v) (v)
#define ROUND(v) (v)
#define F(name) name
#else
typedef float C;
#define LOAD(x) A_TO_F32(x)
#define STORE(v) A_FROM_F32(saferocm_float(v))
#define ROUND(v) A_TO_F32(STORE(v))
#define F(name) name##f
#endif
#define GATED_STORAGE A
"#;

/// `saferocm_gated` and `saferocm_gated_value`, the gated value of rounded
/// operands, for kernels that define `C`, `ROUND` and `F` first, and
/// `GATED_STORAGE`, the element type values are rounded to (`C` when it is
/// not defined).
pub(crate) const GATED_VALUE: &str = r#"
#ifndef GATED_STORAGE
#define GATED_STORAGE C
#endif
/* The product `a * b` of the GELU activations rounded to the storage type
   as the separate elementwise operator's store rounds it. An F16 product
   is converted without being held as a rounded `float` first, and the
   F16 value is held (the empty assembly) before it is widened again, so
   the conversion is the unary operator's store: the compiler rounds the
   exact product once to F16, with the sign of a zero product as that
   conversion gives it, where a `float` rounding first would round twice.
   Other types round the `float` product. */
template <typename S> struct saferocm_gated_product {
    __device__ static inline C round(C a, C b) { return ROUND(a * b); }
};
template <> struct saferocm_gated_product<_Float16> {
    __device__ static inline C round(C a, C b) {
        _Float16 h = (_Float16)(a * b);
        __asm__ volatile("" : "+v"(h));
        return (C)h;
    }
};
struct saferocm_gated {
    float gate_bound;
    float up_bound;
    float up_offset;
    float multiplier;
    int activation;
    int flags;
};
__device__ inline C saferocm_gated_max(C a, C b) {
    return (a != a || b != b) ? a + b : (a > b ? a : b);
}
__device__ inline C saferocm_gated_min(C a, C b) {
    return (a != a || b != b) ? a + b : (a < b ? a : b);
}
/* The gated value of a gate and `up` already rounded to the dtype, before
   its final rounding. */
__device__ inline C saferocm_gated_value(C g, C u, const saferocm_gated& p) {
    if (p.flags & 1) {
        g = ROUND(saferocm_gated_min(g, ROUND((C)p.gate_bound)));
    }
    if (p.flags & 2) {
        u = ROUND(saferocm_gated_max(u, ROUND(-(C)p.up_bound)));
        u = ROUND(saferocm_gated_min(u, ROUND((C)p.up_bound)));
    }
    if (p.flags & 4) {
        u = ROUND(u + ROUND((C)p.up_offset));
    }
    if (p.activation == 1 || p.activation == 2) {
        const C scaled = ROUND(g * ROUND((C)p.multiplier));
        const C sigmoid = ROUND((C)1 / ((C)1 + F(exp)(-scaled)));
        return p.activation == 2 ? ROUND(g * u) * sigmoid : ROUND(g * sigmoid) * u;
    }
    if (p.activation == 3) {
        const C erf_term = (C)1 + F(erf)(g * (C)0.70710678118654752440);
        return saferocm_gated_product<GATED_STORAGE>::round((C)0.5 * g, erf_term) * u;
    }
    if (p.activation == 4) {
        const C tanh_term =
            (C)1 + F(tanh)((C)0.79788456080286535588 * (g + (C)0.044715 * g * g * g));
        return saferocm_gated_product<GATED_STORAGE>::round((C)0.5 * g, tanh_term) * u;
    }
    return ROUND(g / ((C)1 + F(exp)(-g))) * u;
}
"#;

const GATED_KERNEL: &str = r#"
extern "C" __global__ void ENTRY(
    A* out, const A* gate, const A* up, saferocm_gated p,
    unsigned long long n SAFEROCM_GEOMETRY_PARAM)
{
    SAFEROCM_LOOP(n) {
        long long off[NOP];
        SAFEROCM_OFFSETS(i, off)
        out[off[0]] = STORE(saferocm_gated_value(LOAD(gate[off[1]]), LOAD(up[off[2]]), p));
    }
}
"#;

impl GatedKernel {
    /// The kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        check_dtype(self.dtype)?;
        static TEXT: OnceLock<String> = OnceLock::new();
        static TABLE: OnceLock<SourceTable> = OnceLock::new();
        let text = TEXT.get_or_init(|| {
            format!("#define NOP 3\n{ARRAY_PRELUDE}{GATED_BODY}{GATED_VALUE}{GATED_KERNEL}")
        });
        instantiated(
            &TABLE,
            text,
            "saferocm_gated",
            &[
                ("A", TemplateArg::Type(self.dtype)),
                (
                    "KIND",
                    TemplateArg::Int(i64::from(self.dtype == DType::F64)),
                ),
                ("RANK", TemplateArg::Int(self.rank as i64)),
            ],
        )
    }

    /// Every instantiation, for ahead-of-time compilation.
    pub fn catalogue() -> Vec<GatedKernel> {
        GATED_DTYPES
            .into_iter()
            .flat_map(|dtype| {
                RANK_BUCKETS
                    .into_iter()
                    .map(move |rank| Self { dtype, rank })
            })
            .collect()
    }
}

fn check_dtype(dtype: DType) -> Result<()> {
    if GATED_DTYPES.contains(&dtype) {
        Ok(())
    } else {
        Err(Error::UnsupportedDType {
            op: "gated_product",
            dtype,
        })
    }
}

fn finite(value: f32) -> Result<f32> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Error::InvalidArgument(
            "gated_product: bounds, offset and multiplier must be finite".into(),
        ))
    }
}

/// The kernel values of `params`.
pub(crate) fn gated_values(params: &GatedParams) -> Result<GatedValues> {
    let mut values = GatedValues::default();
    if let Some(bound) = params.gate_upper_bound {
        values.gate_bound = finite(bound)?;
        values.flags |= GATE_BOUND;
    }
    if let Some(bound) = params.up_absolute_bound {
        values.up_bound = finite(bound)?;
        values.flags |= UP_BOUND;
    }
    if finite(params.up_offset)? != 0.0 {
        values.up_offset = params.up_offset;
        values.flags |= UP_OFFSET;
    }
    values.activation = match params.activation {
        GateActivation::Silu => 0,
        GateActivation::Sigmoid {
            multiplier,
            multiply_first,
        } => {
            values.multiplier = finite(multiplier)?;
            if multiply_first {
                2
            } else {
                1
            }
        }
        GateActivation::GeluErf => 3,
        GateActivation::GeluTanh => 4,
    };
    Ok(values)
}

impl Array {
    /// The gated product of this gate and `up` (one float dtype: F32, F16,
    /// BF16 or F64; shapes broadcast together, any strides) as a new
    /// contiguous array, in one launch.
    ///
    /// Each step computes in `float` (`double` for F64) and rounds to the
    /// dtype, as the separate operations would: the gate bound (`min`),
    /// the up bound (`max` with `-bound`, then `min` with `bound`), the up
    /// offset, the activation (see [`GateActivation`] for its own rounding
    /// points), and the final product with `up`. `min` and `max` propagate
    /// NaN as the elementwise operators do.
    pub fn gated_product(
        &self,
        stream: &Stream,
        up: &Array,
        params: &GatedParams,
    ) -> Result<Array> {
        check_dtype(self.dtype)?;
        if up.dtype != self.dtype {
            return Err(Error::DTypeMismatch {
                op: "gated_product",
                expected: self.dtype,
                found: up.dtype,
            });
        }
        self.check_device(stream)?;
        up.check_device(stream)?;
        let values = gated_values(params)?;
        let shape = broadcast_shapes("gated_product", self.shape(), up.shape())?;
        let out = Self::empty_on(stream, self.dtype, &shape)?;
        let n = out.element_count();
        if n == 0 {
            return Ok(out);
        }
        let layouts = [
            out.layout,
            self.layout.broadcast_to(&shape)?,
            up.layout.broadcast_to(&shape)?,
        ];
        let collapsed = Collapsed::new(&shape, &layouts);
        let rank = rank_bucket(collapsed.is_flat(), collapsed.dims.len());
        let kernel = GatedKernel {
            dtype: self.dtype,
            rank,
        };
        let device = stream.device();
        let (function, _) = device.load_kernel(kernel.source()?, &KernelCompiler::global())?;
        let size = self.dtype.size();
        let mut args = KernelArgs::new();
        args.buffer_at(&out.buffer, 0)?;
        for (operand, layout) in [self, up].into_iter().zip(&layouts[1..]) {
            args.input_at(
                &operand.buffer,
                mul(layout.offset(), size, "gated_product offset")?,
            )?;
        }
        args.value(values).value(n as u64);
        match rank {
            0 => {}
            4 => push_geometry::<4, 3>(&mut args, &collapsed),
            _ => push_geometry::<8, 3>(&mut args, &collapsed),
        }
        // SAFETY: the kernel takes (out, gate, up, values, n[, geometry]).
        // It writes elements `0..n` of `out`, a fresh contiguous array of
        // the broadcast shape, and reads the gate and `up` at their
        // broadcast layouts, whose addressed elements lie within their
        // buffers (an `Array` invariant; broadcast dimensions have stride
        // 0).
        unsafe { function.launch(stream, launch_config(device, n)?, &args)? };
        Ok(out)
    }
}
