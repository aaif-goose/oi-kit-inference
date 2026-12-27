//! Rotary position encoding in one launch.

use std::sync::OnceLock;

use crate::dtype::DType;
use crate::error::{mul, Error, Result};
use crate::kernel::{KernelArgs, KernelCompiler, KernelSource, KernelValue, TemplateArg};
use crate::kernels::{instantiated, SourceTable};
use crate::stream::Stream;

use super::{launch_config, Array};

/// How the angle of pair `k` at sequence position `p` is formed. `p` is
/// `offset + s` for row `s` of the sequence axis, converted to `float`.
#[derive(Clone, Copy, Debug)]
pub enum RotaryAngles<'a> {
    /// `(p * scale) * table[k]`, with `table` an F32 array holding one
    /// inverse frequency per pair, in `float`.
    Table(&'a Array),
    /// `a_0 = p`, `a_{k+1} = a_k * step` in `float`, and the angle is
    /// `a_k * scale`: the angles advance by repeated multiplication, as a
    /// recurrent host implementation computes them.
    Recurrent {
        /// The factor between consecutive pairs' angles.
        step: f32,
    },
}

/// Rounding points of the rotation. F32 and F64 inputs round only where
/// they are stored, so the three modes coincide for them except for the
/// rounding of the cosine and sine tables to the input dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RotaryRounding {
    /// Cosine, sine, products and sums in the compute type; each output is
    /// rounded once.
    Float,
    /// Cosine and sine (times the amplitude) rounded to the input dtype,
    /// then products and sums in the compute type and one rounding.
    InputTable,
    /// Cosine and sine rounded to the input dtype, each product rounded to
    /// it, and the sum of the two products rounded once more.
    InputProducts,
}

impl RotaryRounding {
    const fn code(self) -> i64 {
        match self {
            Self::Float => 0,
            Self::InputTable => 1,
            Self::InputProducts => 2,
        }
    }
}

/// Geometry and scalars of one rotary application.
#[derive(Clone, Copy, Debug)]
pub struct RotaryParams {
    /// Rotated leading features of the last axis: even, positive and at
    /// most its length. Later features are copied unchanged.
    pub dims: usize,
    /// Pairs are adjacent features `(2k, 2k + 1)`; otherwise the halves
    /// `(k, k + dims / 2)`.
    pub adjacent: bool,
    /// Position of the first row of the sequence axis.
    pub offset: i64,
    /// Multiplier of positions.
    pub scale: f32,
    /// Multiplier of the cosine and sine.
    pub amplitude: f32,
    pub rounding: RotaryRounding,
}

/// The rotary kernel for one input dtype, angle source and rounding mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RotaryKernel {
    pub dtype: DType,
    pub recurrent: bool,
    pub rounding: RotaryRounding,
    /// Two inputs in one launch ([`Array::rotary_pair`]).
    pub pair: bool,
}

/// The dtypes of [`Array::rotary`].
pub const ROTARY_DTYPES: [DType; 4] = [DType::F32, DType::F16, DType::BF16, DType::F64];

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct RotaryGeometry {
    /// `[outer, inner, sequence, features]` and the input's strides.
    dims: [i64; 4],
    strides: [i64; 4],
    table_stride: i64,
    rotated: i64,
    offset: i64,
    adjacent: i64,
    scale: f32,
    amplitude: f32,
    step: f32,
    padding: f32,
}

impl KernelValue for RotaryGeometry {}

const ROTARY_BODY: &str = r#"
#pragma clang fp contract(off)
#if KIND == 1
typedef double C;
#define FMA(a, b, c) fma(a, b, c)
#define LOAD(x) (x)
#define STORE(v) (v)
#define ROUND(v) (v)
#else
typedef float C;
#define FMA(a, b, c) fmaf(a, b, c)
#define LOAD(x) T_TO_F32(x)
#define STORE(v) T_FROM_F32(v)
#define ROUND(v) T_TO_F32(T_FROM_F32(v))
#endif
struct saferocm_rotary {
    long long dims[4];
    long long strides[4];
    long long table_stride;
    long long rotated;
    long long offset;
    long long adjacent;
    float scale;
    float amplitude;
    float step;
    float padding;
};
__device__ inline void saferocm_rotary_element(
    T* out, const T* in, const float* table, const saferocm_rotary& g, unsigned long long i)
{
    const long long f = (long long)(i % (unsigned long long)g.dims[3]);
    unsigned long long rest = i / (unsigned long long)g.dims[3];
    const long long s = (long long)(rest % (unsigned long long)g.dims[2]);
    rest /= (unsigned long long)g.dims[2];
    const long long b = (long long)(rest % (unsigned long long)g.dims[1]);
    const long long a = (long long)(rest / (unsigned long long)g.dims[1]);
    const long long row = a * g.strides[0] + b * g.strides[1] + s * g.strides[2];
    if (f >= g.rotated) {
        out[i] = in[row + f * g.strides[3]];
        return;
    }
    const long long half = g.rotated / 2;
    long long k, partner;
    bool first;
    if (g.adjacent) {
        k = f / 2;
        first = (f % 2) == 0;
        partner = first ? f + 1 : f - 1;
    } else {
        first = f < half;
        k = first ? f : f - half;
        partner = first ? f + half : f - half;
    }
    const C x = LOAD(in[row + (first ? f : partner) * g.strides[3]]);
    const C y = LOAD(in[row + (first ? partner : f) * g.strides[3]]);
    const float position = (float)(g.offset + s);
#if RECURRENT
    float angle = position;
    for (long long j = 0; j < k; ++j) {
        angle *= g.step;
    }
    angle *= g.scale;
#else
    const float angle = (position * g.scale) * table[k * g.table_stride];
#endif
    C c = (C)(cosf(angle) * g.amplitude);
    C t = (C)(sinf(angle) * g.amplitude);
#if ROUNDING >= 1
    c = ROUND(c);
    t = ROUND(t);
#endif
    C value;
#if ROUNDING == 2
    if (first) {
        value = ROUND(x * c) - ROUND(y * t);
    } else {
        value = ROUND(x * t) + ROUND(y * c);
    }
#elif RECURRENT
    if (first) {
        value = FMA(x, c, -(y * t));
    } else {
        value = FMA(x, t, y * c);
    }
#else
    if (first) {
        value = x * c - y * t;
    } else {
        value = x * t + y * c;
    }
#endif
    out[i] = STORE(value);
}
__device__ inline unsigned long long saferocm_rotary_count(const saferocm_rotary& g) {
    return (unsigned long long)g.dims[0] * g.dims[1] * g.dims[2] * g.dims[3];
}
/* With PAIR, a second input of the same dtype, angles and rounding (its
   own geometry) follows the first in one index space. */
extern "C" __global__ void ENTRY(T* out, const T* in, const float* table, saferocm_rotary g
#if PAIR
    , T* out2, const T* in2, saferocm_rotary g2
#endif
) {
    const unsigned long long n = saferocm_rotary_count(g);
#if PAIR
    const unsigned long long total = n + saferocm_rotary_count(g2);
#else
    const unsigned long long total = n;
#endif
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (unsigned long long)gridDim.x * blockDim.x) {
#if PAIR
        if (i >= n) {
            saferocm_rotary_element(out2, in2, table, g2, i - n);
            continue;
        }
#endif
        saferocm_rotary_element(out, in, table, g, i);
    }
}
"#;

impl RotaryKernel {
    /// The kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        check_dtype(self.dtype)?;
        static TABLE: OnceLock<SourceTable> = OnceLock::new();
        instantiated(
            &TABLE,
            ROTARY_BODY,
            "saferocm_rotary",
            &[
                ("T", TemplateArg::Type(self.dtype)),
                (
                    "KIND",
                    TemplateArg::Int(i64::from(self.dtype == DType::F64)),
                ),
                ("RECURRENT", TemplateArg::Int(i64::from(self.recurrent))),
                ("ROUNDING", TemplateArg::Int(self.rounding.code())),
                ("PAIR", TemplateArg::Int(i64::from(self.pair))),
            ],
        )
    }

    /// Every instantiation, for ahead-of-time compilation.
    pub fn catalogue() -> Vec<RotaryKernel> {
        let mut kernels = Vec::new();
        for dtype in ROTARY_DTYPES {
            for recurrent in [false, true] {
                for rounding in [
                    RotaryRounding::Float,
                    RotaryRounding::InputTable,
                    RotaryRounding::InputProducts,
                ] {
                    for pair in [false, true] {
                        kernels.push(Self {
                            dtype,
                            recurrent,
                            rounding,
                            pair,
                        });
                    }
                }
            }
        }
        kernels
    }
}

fn check_dtype(dtype: DType) -> Result<()> {
    if ROTARY_DTYPES.contains(&dtype) {
        Ok(())
    } else {
        Err(Error::UnsupportedDType {
            op: "rotary",
            dtype,
        })
    }
}

fn invalid(reason: String) -> Error {
    Error::InvalidArgument(format!("rotary: {reason}"))
}

/// The leading dimensions (all but the last two) of `array` merged into at
/// most two strided dimensions, or `None` when they do not merge.
fn outer_dims(array: &Array) -> Option<[(i64, i64); 2]> {
    let rank = array.rank();
    let mut merged: Vec<(i64, i64)> = Vec::new();
    for d in 0..rank - 2 {
        let (dim, stride) = (array.shape()[d] as i64, array.strides()[d]);
        if dim == 1 {
            continue;
        }
        match merged.last_mut() {
            Some((last_dim, last_stride)) if *last_stride == stride * dim => {
                *last_dim *= dim;
                *last_stride = stride;
            }
            _ => merged.push((dim, stride)),
        }
    }
    match merged.as_slice() {
        [] => Some([(1, 0), (1, 0)]),
        [one] => Some([(1, 0), *one]),
        [a, b] => Some([*a, *b]),
        _ => None,
    }
}

/// The validated angle source: whether angles are recurrent, and the table.
fn angle_source<'a>(
    stream: &Stream,
    angles: RotaryAngles<'a>,
    pairs: usize,
) -> Result<(bool, Option<&'a Array>)> {
    match angles {
        RotaryAngles::Table(table) => {
            table.check_device(stream)?;
            if table.dtype != DType::F32 || table.shape() != [pairs] {
                return Err(invalid(format!(
                    "the frequency table must be F32 [{pairs}], got {} {:?}",
                    table.dtype,
                    table.shape()
                )));
            }
            Ok((false, Some(table)))
        }
        RotaryAngles::Recurrent { step } => {
            if !step.is_finite() {
                return Err(invalid("the angle step must be finite".into()));
            }
            Ok((true, None))
        }
    }
}

impl Array {
    /// Checks a rotary input: dtype, device, rank and rotated features.
    fn check_rotary(&self, stream: &Stream, params: &RotaryParams) -> Result<()> {
        check_dtype(self.dtype)?;
        self.check_device(stream)?;
        let rank = self.rank();
        if rank < 2 {
            return Err(invalid(format!("rank {rank} has no sequence axis")));
        }
        let features = self.shape()[rank - 1];
        if params.dims == 0 || !params.dims.is_multiple_of(2) || params.dims > features {
            return Err(invalid(format!(
                "{} rotated features of {features}",
                params.dims
            )));
        }
        if !params.scale.is_finite() || !params.amplitude.is_finite() {
            return Err(invalid("scale and amplitude must be finite".into()));
        }
        Ok(())
    }

    /// The input as the kernel reads it (copied when its leading
    /// dimensions do not merge), its geometry, and a fresh output.
    fn rotary_operand(
        &self,
        stream: &Stream,
        angles: RotaryAngles<'_>,
        table: Option<&Array>,
        params: &RotaryParams,
    ) -> Result<(Array, RotaryGeometry, Array)> {
        let rank = self.rank();
        let source = match outer_dims(self) {
            Some(_) => self.clone(),
            None => self.contiguous(stream)?,
        };
        let outer = outer_dims(&source).expect("contiguous leading dimensions merge");
        let out = Self::empty_on(stream, self.dtype, self.shape())?;
        let geometry = RotaryGeometry {
            dims: [
                outer[0].0,
                outer[1].0,
                source.shape()[rank - 2] as i64,
                self.shape()[rank - 1] as i64,
            ],
            strides: [
                outer[0].1,
                outer[1].1,
                source.strides()[rank - 2],
                source.strides()[rank - 1],
            ],
            table_stride: table.map_or(0, |table| table.strides()[0]),
            rotated: params.dims as i64,
            offset: params.offset,
            adjacent: i64::from(params.adjacent),
            scale: params.scale,
            amplitude: params.amplitude,
            step: match angles {
                RotaryAngles::Recurrent { step } => step,
                RotaryAngles::Table(_) => 0.0,
            },
            padding: 0.0,
        };
        Ok((source, geometry, out))
    }

    /// Rotary position encoding of a float array of rank two or more whose
    /// second-to-last axis is the sequence and whose last axis holds the
    /// features, as a new contiguous array of the same shape and dtype.
    ///
    /// For pair `k` of features `(i, j)` (see [`RotaryParams::adjacent`])
    /// at position `p`, with `c = cos(angle) * amplitude` and
    /// `s = sin(angle) * amplitude` computed in `float`, the outputs are
    /// `x_i * c - x_j * s` and `x_i * s + x_j * c`, rounded as
    /// `params.rounding` says. Recurrent angles combine the products with
    /// one fused multiply-add per output. Features from `params.dims` on
    /// are copied unchanged.
    pub fn rotary(
        &self,
        stream: &Stream,
        angles: RotaryAngles<'_>,
        params: &RotaryParams,
    ) -> Result<Array> {
        self.check_rotary(stream, params)?;
        let (recurrent, table) = angle_source(stream, angles, params.dims / 2)?;
        let (source, geometry, out) = self.rotary_operand(stream, angles, table, params)?;
        let n = out.element_count();
        if n == 0 {
            return Ok(out);
        }
        let kernel = RotaryKernel {
            dtype: self.dtype,
            recurrent,
            rounding: params.rounding,
            pair: false,
        };
        let device = stream.device();
        let (function, _) = device.load_kernel(kernel.source()?, &KernelCompiler::global())?;
        let size = self.dtype.size();
        let mut args = KernelArgs::new();
        args.buffer_at(&out.buffer, 0)?.input_at(
            &source.buffer,
            mul(source.layout.offset(), size, "rotary input offset")?,
        )?;
        match table {
            Some(table) => args.input_at(
                &table.buffer,
                mul(table.layout.offset(), 4, "rotary table offset")?,
            )?,
            None => args.value(0u64),
        };
        args.value(geometry);
        // SAFETY: the kernel takes (out, in, table, geometry). It writes
        // elements `0..n` of `out`, a fresh contiguous array of `n`
        // elements; it reads the input at the positions of its shape
        // through strides whose merged leading dimensions address exactly
        // the positions the input's own layout addresses (an `Array`
        // invariant), and the table at `k * stride` for `k < dims / 2`, its
        // length. A recurrent launch never reads the table.
        unsafe { function.launch(stream, launch_config(device, n)?, &args)? };
        Ok(out)
    }

    /// [`Array::rotary`] of this array and `other` (same dtype; each its
    /// own shape and strides) with the same angles and parameters, in one
    /// launch. Each output is bit-identical to its own [`Array::rotary`].
    pub fn rotary_pair(
        &self,
        stream: &Stream,
        other: &Array,
        angles: RotaryAngles<'_>,
        params: &RotaryParams,
    ) -> Result<(Array, Array)> {
        self.check_rotary(stream, params)?;
        other.check_rotary(stream, params)?;
        if other.dtype != self.dtype {
            return Err(Error::DTypeMismatch {
                op: "rotary_pair",
                expected: self.dtype,
                found: other.dtype,
            });
        }
        let (recurrent, table) = angle_source(stream, angles, params.dims / 2)?;
        let (source, geometry, out) = self.rotary_operand(stream, angles, table, params)?;
        let (source2, geometry2, out2) = other.rotary_operand(stream, angles, table, params)?;
        let n = out.element_count() + out2.element_count();
        if n == 0 {
            return Ok((out, out2));
        }
        let kernel = RotaryKernel {
            dtype: self.dtype,
            recurrent,
            rounding: params.rounding,
            pair: true,
        };
        let device = stream.device();
        let (function, _) = device.load_kernel(kernel.source()?, &KernelCompiler::global())?;
        let size = self.dtype.size();
        let mut args = KernelArgs::new();
        args.buffer_at(&out.buffer, 0)?.input_at(
            &source.buffer,
            mul(source.layout.offset(), size, "rotary input offset")?,
        )?;
        match table {
            Some(table) => args.input_at(
                &table.buffer,
                mul(table.layout.offset(), 4, "rotary table offset")?,
            )?,
            None => args.value(0u64),
        };
        args.value(geometry);
        args.buffer_at(&out2.buffer, 0)?.input_at(
            &source2.buffer,
            mul(source2.layout.offset(), size, "rotary input offset")?,
        )?;
        args.value(geometry2);
        // SAFETY: the kernel takes (out, in, table, geometry, out2, in2,
        // geometry2) and handles each input exactly as `rotary` does (see
        // its safety comment), indices below the first output's element
        // count for the first and the rest for the second. The outputs are
        // distinct fresh arrays.
        unsafe { function.launch(stream, launch_config(device, n)?, &args)? };
        Ok((out, out2))
    }
}
