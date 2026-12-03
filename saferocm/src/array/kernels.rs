//! Elementwise kernel templates and the instantiations the array layer
//! launches.
//!
//! Every family is one template, instantiated per element type (or, for
//! the movement families copy, `where` and fill, per storage width),
//! operator, value class and rank bucket. Operand 0 is the output. Rank
//! bucket 0 is the contiguous path: every operand, the output included,
//! addresses element `i` at its offset plus `i`. Buckets 4 and 8 are the
//! strided path: the shape and every operand's strides, the output's
//! first, are passed by value with unused leading dimensions padded to size
//! 1, and each thread decomposes its flat index.

use std::fmt;
use std::sync::OnceLock;

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::kernel::{KernelSource, TemplateArg};
use crate::kernels::{instantiated, SourceTable};

/// Rank buckets: 0 for the contiguous path, then the strided paths for up
/// to 4 and up to 8 collapsed dimensions.
pub const RANK_BUCKETS: [usize; 3] = [0, 4, 8];

/// The smallest rank bucket for a collapsed rank, or the contiguous path.
pub(crate) fn rank_bucket(flat: bool, rank: usize) -> usize {
    if flat {
        0
    } else if rank <= 4 {
        4
    } else {
        8
    }
}

/// Shared definitions; `NOP` (the number of operands, the output included)
/// and `RANK` are defined before it.
pub(super) const ARRAY_PRELUDE: &str = r#"
#pragma clang fp contract(off)
__device__ inline float saferocm_f64_to_f32_odd(double x) {
    float f = (float)x;
    if (x != x || (double)f == x) {
        return f;
    }
    unsigned int bits = __builtin_bit_cast(unsigned int, f);
    if (__builtin_fabs((double)f) > __builtin_fabs(x)) {
        bits -= 1u;
    }
    return __builtin_bit_cast(float, bits | 1u);
}
__device__ inline float saferocm_u64_to_f32_odd(unsigned long long m) {
    if (m < (1ull << 24)) {
        return (float)m;
    }
    const int shift = 40 - __builtin_clzll(m);
    unsigned long long kept = m >> shift;
    if ((m & ((1ull << shift) - 1ull)) != 0ull) {
        kept |= 1ull;
    }
    return (float)kept * __builtin_bit_cast(float, (unsigned int)(127 + shift) << 23);
}
__device__ inline float saferocm_i64_to_f32_odd(long long x) {
    const unsigned long long m = x < 0 ? 0ull - (unsigned long long)x : (unsigned long long)x;
    const float r = saferocm_u64_to_f32_odd(m);
    return x < 0 ? -r : r;
}
#define U64(x) ((unsigned long long)(x))
#if RANK > 0
struct saferocm_geometry {
    long long dims[RANK];
    long long strides[NOP][RANK];
};
#define SAFEROCM_GEOMETRY_PARAM , saferocm_geometry g
/* The offsets of flat index `i`. When the index and every extent fit in 32
   bits the decomposition divides in 32-bit arithmetic (64-bit division is
   a long instruction sequence); extents of 1 contribute nothing. */
#define SAFEROCM_OFFSETS(i, off) { \
    for (int k = 0; k < NOP; ++k) { off[k] = 0; } \
    bool narrow = U64(i) <= 0xffffffffull; \
    _Pragma("unroll") for (int d = 0; d < RANK; ++d) { \
        narrow = narrow && U64(g.dims[d]) <= 0xffffffffull; \
    } \
    if (narrow) { \
        unsigned int rest = (unsigned int)(i); \
        _Pragma("unroll") for (int d = RANK - 1; d >= 0; --d) { \
            const unsigned int dim = (unsigned int)g.dims[d]; \
            if (dim != 1u) { \
                const unsigned int q = rest / dim; \
                const long long idx = (long long)(rest - q * dim); \
                rest = q; \
                for (int k = 0; k < NOP; ++k) { off[k] += idx * g.strides[k][d]; } \
            } \
        } \
    } else { \
        unsigned long long rest = (i); \
        _Pragma("unroll") for (int d = RANK - 1; d >= 0; --d) { \
            const unsigned long long dim = (unsigned long long)g.dims[d]; \
            const long long idx = (long long)(rest % dim); \
            rest /= dim; \
            for (int k = 0; k < NOP; ++k) { off[k] += idx * g.strides[k][d]; } \
        } \
    } }
#else
#define SAFEROCM_GEOMETRY_PARAM
#define SAFEROCM_OFFSETS(i, off) { for (int k = 0; k < NOP; ++k) { off[k] = (long long)(i); } }
#endif
#define SAFEROCM_LOOP(n) \
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; \
         i < (n); i += (unsigned long long)gridDim.x * blockDim.x)
"#;

/// Value classes selecting the arithmetic: 16- and 32-bit floats compute in
/// `float`, `f64` in `double`, integers in their own type with wrapping.
const COMPUTE: &str = r#"
#if KIND == 0
typedef float C;
#define LOAD(x) A_TO_F32(x)
#define STORE(v) A_FROM_F32(v)
#define F(name) name##f
#elif KIND == 1
typedef double C;
#define LOAD(x) (x)
#define STORE(v) (v)
#define F(name) name
#else
typedef A C;
#define LOAD(x) (x)
#define STORE(v) ((A)(v))
#endif
#define WRAP(expr) ((A)(expr))
"#;

const UNARY_BODY: &str = r#"
__device__ inline A saferocm_apply(A raw) {
#if KIND <= 1
    const C x = LOAD(raw);
    C y;
#if OP == 0
    y = -x;
#elif OP == 1
    y = F(fabs)(x);
#elif OP == 2
    y = F(sqrt)(x);
#elif OP == 3
    y = (C)1 / F(sqrt)(x);
#elif OP == 4
    y = F(exp)(x);
#elif OP == 5
    y = F(log)(x);
#elif OP == 6
    y = F(log1p)(x);
#elif OP == 7
    y = F(tanh)(x);
#elif OP == 8
    y = (C)1 / ((C)1 + F(exp)(-x));
#elif OP == 9
    y = x / ((C)1 + F(exp)(-x));
#elif OP == 10
    y = (C)0.5 * x * ((C)1 + F(erf)(x * (C)0.70710678118654752440));
#elif OP == 11
    y = (C)0.5 * x * ((C)1 + F(tanh)((C)0.79788456080286535588 * (x + (C)0.044715 * x * x * x)));
#elif OP == 12
    y = F(sin)(x);
#elif OP == 13
    y = F(cos)(x);
#elif OP == 14
    y = x > (C)0 ? (C)1 : (x < (C)0 ? (C)-1 : x);
#elif OP == 15
    y = x * x;
#elif OP == 16
    y = (C)1 / x;
#endif
    return STORE(y);
#elif KIND == 2 || KIND == 3
    const A x = raw;
#if OP == 0
    return WRAP(0ull - U64(x));
#elif OP == 1
    return x < (A)0 ? WRAP(0ull - U64(x)) : x;
#elif OP == 14
    return x > (A)0 ? (A)1 : (x < (A)0 ? (A)-1 : (A)0);
#elif OP == 15
    return WRAP(U64(x) * U64(x));
#endif
#else
    return raw != 0 ? (A)0 : (A)1;
#endif
}
extern "C" __global__ void ENTRY(A* out, const A* a, unsigned long long n SAFEROCM_GEOMETRY_PARAM) {
    SAFEROCM_LOOP(n) {
        long long off[NOP];
        SAFEROCM_OFFSETS(i, off)
        out[off[0]] = saferocm_apply(a[off[1]]);
    }
}
"#;

const BINARY_BODY: &str = r#"
#if OP >= 7 && OP <= 14
typedef saferocm_bool R;
#else
typedef A R;
#endif
__device__ inline R saferocm_apply(A ra, A rb) {
#if OP >= 7 && OP <= 12
    const C a = LOAD(ra);
    const C b = LOAD(rb);
#if OP == 7
    return a == b ? 1 : 0;
#elif OP == 8
    return a != b ? 1 : 0;
#elif OP == 9
    return a < b ? 1 : 0;
#elif OP == 10
    return a <= b ? 1 : 0;
#elif OP == 11
    return a > b ? 1 : 0;
#else
    return a >= b ? 1 : 0;
#endif
#elif OP == 13
    return (ra != 0 && rb != 0) ? 1 : 0;
#elif OP == 14
    return (ra != 0 || rb != 0) ? 1 : 0;
#elif KIND <= 1
    const C a = LOAD(ra);
    const C b = LOAD(rb);
    C y;
#if OP == 0
    y = a + b;
#elif OP == 1
    y = a - b;
#elif OP == 2
    y = a * b;
#elif OP == 3
    y = a / b;
#elif OP == 4
    y = (a != a || b != b) ? a + b : (a > b ? a : b);
#elif OP == 5
    y = (a != a || b != b) ? a + b : (a < b ? a : b);
#elif OP == 6
    y = F(pow)(a, b);
#endif
    return STORE(y);
#else
    const A a = ra;
    const A b = rb;
#if OP == 0
    return WRAP(U64(a) + U64(b));
#elif OP == 1
    return WRAP(U64(a) - U64(b));
#elif OP == 2
    return WRAP(U64(a) * U64(b));
#elif OP == 3
    if (b == (A)0) {
        return (A)0;
    }
#if KIND == 2
    if (b == (A)-1) {
        return WRAP(0ull - U64(a));
    }
#endif
    return (A)(a / b);
#elif OP == 4
    return a > b ? a : b;
#elif OP == 5
    return a < b ? a : b;
#endif
#endif
}
extern "C" __global__ void ENTRY(
    R* out, const A* a, const A* b, A b_value, unsigned long long n SAFEROCM_GEOMETRY_PARAM)
{
    if (b == nullptr) {
        SAFEROCM_LOOP(n) {
            long long off[NOP];
            SAFEROCM_OFFSETS(i, off)
            out[off[0]] = saferocm_apply(a[off[1]], b_value);
        }
    } else {
        SAFEROCM_LOOP(n) {
            long long off[NOP];
            SAFEROCM_OFFSETS(i, off)
            out[off[0]] = saferocm_apply(a[off[1]], b[off[2]]);
        }
    }
}
"#;

const WHERE_BODY: &str = r#"
extern "C" __global__ void ENTRY(
    T* out, const saferocm_bool* c, const T* a, const T* b,
    unsigned long long n SAFEROCM_GEOMETRY_PARAM)
{
    SAFEROCM_LOOP(n) {
        long long off[NOP];
        SAFEROCM_OFFSETS(i, off)
        out[off[0]] = c[off[1]] != 0 ? a[off[2]] : b[off[3]];
    }
}
"#;

const CAST_BODY: &str = r#"
__device__ inline double saferocm_load_f64(A x) {
#if KIND_IN == 0
    return (double)A_TO_F32(x);
#else
    return (double)x;
#endif
}
__device__ inline OUT saferocm_float_to_int(double x) {
    const int bits = (int)sizeof(OUT) * 8;
    if (x != x) {
        return (OUT)0;
    }
#if KIND_OUT == 2
    const double hi = (double)(1ull << (bits - 1));
    if (x >= hi) {
        return (OUT)((1ull << (bits - 1)) - 1ull);
    }
    if (x < -hi) {
        return (OUT)(1ull << (bits - 1));
    }
    return (OUT)(long long)x;
#else
    const double hi = 2.0 * (double)(1ull << (bits - 1));
    if (x >= hi) {
        return (OUT)~0ull;
    }
    if (x < 1.0) {
        return (OUT)0;
    }
    return (OUT)(unsigned long long)x;
#endif
}
__device__ inline OUT saferocm_apply(A x) {
#if KIND_OUT == 4
#if KIND_IN == 0
    return A_TO_F32(x) != 0.0f ? 1 : 0;
#else
    return x != 0 ? 1 : 0;
#endif
#elif KIND_IN >= 2
#if KIND_OUT >= 2
    return (OUT)x;
#elif KIND_OUT == 1
    return (OUT)x;
#else
    if constexpr (sizeof(OUT) == 4) {
        return (OUT)x;
    } else {
#if KIND_IN == 2
        return OUT_FROM_F32(saferocm_i64_to_f32_odd((long long)x));
#else
        return OUT_FROM_F32(saferocm_u64_to_f32_odd((unsigned long long)x));
#endif
    }
#endif
#elif KIND_OUT >= 2
    return saferocm_float_to_int(saferocm_load_f64(x));
#elif KIND_IN == 0 && KIND_OUT == 0
    return OUT_FROM_F32(A_TO_F32(x));
#elif KIND_OUT == 1
    return (OUT)saferocm_load_f64(x);
#else
    if constexpr (sizeof(OUT) == 4) {
        return (OUT)(float)x;
    } else {
        return OUT_FROM_F32(saferocm_f64_to_f32_odd(x));
    }
#endif
}
extern "C" __global__ void ENTRY(OUT* out, const A* a, unsigned long long n SAFEROCM_GEOMETRY_PARAM) {
    SAFEROCM_LOOP(n) {
        long long off[NOP];
        SAFEROCM_OFFSETS(i, off)
        out[off[0]] = saferocm_apply(a[off[1]]);
    }
}
"#;

const IS_FINITE_BODY: &str = r#"
__device__ inline saferocm_bool saferocm_apply(A raw) {
#if KIND == 0
    return __builtin_isfinite(A_TO_F32(raw)) ? 1 : 0;
#else
    return __builtin_isfinite(raw) ? 1 : 0;
#endif
}
extern "C" __global__ void ENTRY(
    saferocm_bool* out, const A* a, unsigned long long n SAFEROCM_GEOMETRY_PARAM)
{
    SAFEROCM_LOOP(n) {
        long long off[NOP];
        SAFEROCM_OFFSETS(i, off)
        out[off[0]] = saferocm_apply(a[off[1]]);
    }
}
"#;

const COPY_BODY: &str = r#"
extern "C" __global__ void ENTRY(T* out, const T* a, unsigned long long n SAFEROCM_GEOMETRY_PARAM) {
    SAFEROCM_LOOP(n) {
        long long off[NOP];
        SAFEROCM_OFFSETS(i, off)
        out[off[0]] = a[off[1]];
    }
}
"#;

const FILL_BODY: &str = r#"
extern "C" __global__ void ENTRY(T* out, T value, unsigned long long n SAFEROCM_GEOMETRY_PARAM) {
    SAFEROCM_LOOP(n) {
        long long off[NOP];
        SAFEROCM_OFFSETS(i, off)
        out[off[0]] = value;
    }
}
"#;

/// Elementwise operators with one operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Neg,
    Abs,
    Sqrt,
    /// `1 / sqrt(x)`.
    Rsqrt,
    Exp,
    Log,
    Log1p,
    Tanh,
    /// `1 / (1 + exp(-x))`.
    Sigmoid,
    /// `x / (1 + exp(-x))`.
    Silu,
    /// `0.5 * x * (1 + erf(x / sqrt(2)))`.
    GeluErf,
    /// `0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`.
    GeluTanh,
    Sin,
    Cos,
    /// 1 for positive, -1 for negative values; zeros and NaN pass through.
    Sign,
    Square,
    /// `1 / x`.
    Recip,
    /// Logical negation of Bool.
    Not,
}

impl UnaryOp {
    pub const ALL: [UnaryOp; 18] = [
        Self::Neg,
        Self::Abs,
        Self::Sqrt,
        Self::Rsqrt,
        Self::Exp,
        Self::Log,
        Self::Log1p,
        Self::Tanh,
        Self::Sigmoid,
        Self::Silu,
        Self::GeluErf,
        Self::GeluTanh,
        Self::Sin,
        Self::Cos,
        Self::Sign,
        Self::Square,
        Self::Recip,
        Self::Not,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Neg => "neg",
            Self::Abs => "abs",
            Self::Sqrt => "sqrt",
            Self::Rsqrt => "rsqrt",
            Self::Exp => "exp",
            Self::Log => "log",
            Self::Log1p => "log1p",
            Self::Tanh => "tanh",
            Self::Sigmoid => "sigmoid",
            Self::Silu => "silu",
            Self::GeluErf => "gelu_erf",
            Self::GeluTanh => "gelu_tanh",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Sign => "sign",
            Self::Square => "square",
            Self::Recip => "recip",
            Self::Not => "not",
        }
    }

    const fn code(self) -> i64 {
        self as i64
    }

    /// Whether the operator is defined for `dtype`: `Not` for Bool only;
    /// `Neg` for floats and signed integers; `Abs`, `Sign` and `Square` for
    /// every numeric type; everything else for floats only.
    pub fn supports(self, dtype: DType) -> bool {
        match self {
            Self::Not => dtype == DType::Bool,
            Self::Neg => dtype.is_float() || value_class(dtype) == SIGNED,
            Self::Abs | Self::Sign | Self::Square => dtype != DType::Bool,
            _ => dtype.is_float(),
        }
    }

    /// [`Self::supports`] as an `UnsupportedDType` error.
    pub fn check(self, dtype: DType) -> Result<()> {
        require(self.name(), self.supports(dtype), dtype)
    }
}

impl fmt::Display for UnaryOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Elementwise operators with two operands of one dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    /// NaN if either operand is NaN.
    Max,
    /// NaN if either operand is NaN.
    Min,
    Pow,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    /// Logical and of Bool.
    And,
    /// Logical or of Bool.
    Or,
}

impl BinaryOp {
    pub const ALL: [BinaryOp; 15] = [
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::Div,
        Self::Max,
        Self::Min,
        Self::Pow,
        Self::Eq,
        Self::Ne,
        Self::Lt,
        Self::Le,
        Self::Gt,
        Self::Ge,
        Self::And,
        Self::Or,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::Max => "max",
            Self::Min => "min",
            Self::Pow => "pow",
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Gt => "gt",
            Self::Ge => "ge",
            Self::And => "and",
            Self::Or => "or",
        }
    }

    const fn code(self) -> i64 {
        self as i64
    }

    pub const fn is_comparison(self) -> bool {
        matches!(
            self,
            Self::Eq | Self::Ne | Self::Lt | Self::Le | Self::Gt | Self::Ge
        )
    }

    /// The result dtype for operands of `dtype`: Bool for comparisons and
    /// logical operators, `dtype` otherwise.
    pub fn output(self, dtype: DType) -> DType {
        if self.is_comparison() || matches!(self, Self::And | Self::Or) {
            DType::Bool
        } else {
            dtype
        }
    }

    /// Whether the operator is defined for operands of `dtype`: comparisons
    /// for every dtype, `And`/`Or` for Bool, `Pow` for floats, and the other
    /// arithmetic for every numeric type.
    pub fn supports(self, dtype: DType) -> bool {
        match self {
            _ if self.is_comparison() => true,
            Self::And | Self::Or => dtype == DType::Bool,
            Self::Pow => dtype.is_float(),
            _ => dtype != DType::Bool,
        }
    }

    /// [`Self::supports`] as an `UnsupportedDType` error.
    pub fn check(self, dtype: DType) -> Result<()> {
        require(self.name(), self.supports(dtype), dtype)
    }
}

fn require(op: &'static str, supported: bool, dtype: DType) -> Result<()> {
    if supported {
        Ok(())
    } else {
        Err(Error::UnsupportedDType { op, dtype })
    }
}

impl fmt::Display for BinaryOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

const FLOAT32: i64 = 0;
const FLOAT64: i64 = 1;
const SIGNED: i64 = 2;
const UNSIGNED: i64 = 3;
const BOOL: i64 = 4;

/// The value class a template computes in for `dtype`.
fn value_class(dtype: DType) -> i64 {
    match dtype {
        DType::F32 | DType::F16 | DType::BF16 => FLOAT32,
        DType::F64 => FLOAT64,
        DType::I8 | DType::I16 | DType::I32 | DType::I64 => SIGNED,
        DType::U8 | DType::U16 | DType::U32 | DType::U64 => UNSIGNED,
        DType::Bool => BOOL,
    }
}

/// The storage widths in bytes that the movement families are
/// instantiated for.
pub(crate) const WIDTHS: [usize; 4] = [1, 2, 4, 8];

/// The unsigned dtype of the same size, used to move elements bit-exactly.
pub(crate) fn storage_dtype(dtype: DType) -> DType {
    width_dtype(dtype.size())
}

pub(crate) fn width_dtype(width: usize) -> DType {
    match width {
        1 => DType::U8,
        2 => DType::U16,
        4 => DType::U32,
        _ => DType::U64,
    }
}

/// Whether casting `from` to `to` preserves every bit pattern, so that a
/// copy implements it: equal dtypes, integers of one width (casts between
/// them wrap), and Bool into 8-bit integers.
pub fn cast_is_copy(from: DType, to: DType) -> bool {
    let integer = |d: DType| matches!(value_class(d), SIGNED | UNSIGNED);
    from == to
        || (integer(from) && integer(to) && from.size() == to.size())
        || (from == DType::Bool && matches!(to, DType::U8 | DType::I8))
}

/// One kernel instantiation of the array layer. `rank` is a rank bucket
/// from [`RANK_BUCKETS`]; `width` is a storage width from [`WIDTHS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ElementwiseKernel {
    Unary {
        op: UnaryOp,
        dtype: DType,
        rank: usize,
    },
    /// The right operand is an array, or a value passed by value when its
    /// pointer is null.
    Binary {
        op: BinaryOp,
        dtype: DType,
        rank: usize,
    },
    /// `out = cond ? a : b`.
    Where { width: usize, rank: usize },
    /// Conversion between two dtypes for which [`cast_is_copy`] is false.
    Cast { from: DType, to: DType, rank: usize },
    /// Whether a float element is finite, as Bool.
    IsFinite { dtype: DType, rank: usize },
    /// Bit-exact element copy.
    Copy { width: usize, rank: usize },
    /// Writes one value, passed by value, to every element.
    Fill { width: usize, rank: usize },
}

impl ElementwiseKernel {
    /// The number of operands, the output included.
    pub(crate) fn operands(&self) -> usize {
        match self {
            Self::Fill { .. } => 1,
            Self::Unary { .. } | Self::Cast { .. } | Self::Copy { .. } | Self::IsFinite { .. } => 2,
            Self::Binary { .. } => 3,
            Self::Where { .. } => 4,
        }
    }
}

fn table(slot: &'static OnceLock<String>, operands: usize, body: &str) -> &'static str {
    slot.get_or_init(|| format!("#define NOP {operands}\n{ARRAY_PRELUDE}{body}"))
}

impl ElementwiseKernel {
    /// The kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        let rank = |rank: usize| ("RANK", TemplateArg::Int(rank as i64));
        let n = self.operands();
        match *self {
            Self::Unary { op, dtype, rank: r } => {
                static BODY: OnceLock<String> = OnceLock::new();
                static TABLE: OnceLock<SourceTable> = OnceLock::new();
                let body = BODY.get_or_init(|| format!("{COMPUTE}{UNARY_BODY}"));
                instantiated(
                    &TABLE,
                    table(&UNARY_TEXT, n, body),
                    "saferocm_unary",
                    &[
                        ("A", TemplateArg::Type(dtype)),
                        ("OP", TemplateArg::Int(op.code())),
                        ("KIND", TemplateArg::Int(value_class(dtype))),
                        rank(r),
                    ],
                )
            }
            Self::Binary { op, dtype, rank: r } => {
                static BODY: OnceLock<String> = OnceLock::new();
                static TABLE: OnceLock<SourceTable> = OnceLock::new();
                let body = BODY.get_or_init(|| format!("{COMPUTE}{BINARY_BODY}"));
                instantiated(
                    &TABLE,
                    table(&BINARY_TEXT, n, body),
                    "saferocm_binary",
                    &[
                        ("A", TemplateArg::Type(dtype)),
                        ("OP", TemplateArg::Int(op.code())),
                        ("KIND", TemplateArg::Int(value_class(dtype))),
                        rank(r),
                    ],
                )
            }
            Self::Where { width, rank: r } => {
                static TABLE: OnceLock<SourceTable> = OnceLock::new();
                instantiated(
                    &TABLE,
                    table(&WHERE_TEXT, n, WHERE_BODY),
                    "saferocm_where",
                    &[("T", TemplateArg::Type(width_dtype(width))), rank(r)],
                )
            }
            Self::Cast { from, to, rank: r } => {
                static TABLE: OnceLock<SourceTable> = OnceLock::new();
                instantiated(
                    &TABLE,
                    table(&CAST_TEXT, n, CAST_BODY),
                    "saferocm_cast",
                    &[
                        ("A", TemplateArg::Type(from)),
                        ("OUT", TemplateArg::Type(to)),
                        ("KIND_IN", TemplateArg::Int(value_class(from))),
                        ("KIND_OUT", TemplateArg::Int(value_class(to))),
                        rank(r),
                    ],
                )
            }
            Self::IsFinite { dtype, rank: r } => {
                static TABLE: OnceLock<SourceTable> = OnceLock::new();
                instantiated(
                    &TABLE,
                    table(&IS_FINITE_TEXT, n, IS_FINITE_BODY),
                    "saferocm_is_finite",
                    &[
                        ("A", TemplateArg::Type(dtype)),
                        ("KIND", TemplateArg::Int(value_class(dtype))),
                        rank(r),
                    ],
                )
            }
            Self::Copy { width, rank: r } => {
                static TABLE: OnceLock<SourceTable> = OnceLock::new();
                instantiated(
                    &TABLE,
                    table(&COPY_TEXT, n, COPY_BODY),
                    "saferocm_copy",
                    &[("T", TemplateArg::Type(width_dtype(width))), rank(r)],
                )
            }
            Self::Fill { width, rank: r } => {
                static TABLE: OnceLock<SourceTable> = OnceLock::new();
                instantiated(
                    &TABLE,
                    table(&FILL_TEXT, n, FILL_BODY),
                    "saferocm_fill",
                    &[("T", TemplateArg::Type(width_dtype(width))), rank(r)],
                )
            }
        }
    }

    /// Every instantiation the array layer can launch, for ahead-of-time
    /// compilation, in every rank bucket: each supported unary and binary
    /// operator and dtype, casts between dtypes that are not bit-exact
    /// copies, the finiteness test per float dtype, and copy, `where` and
    /// fill for each storage width.
    pub fn catalogue() -> Vec<ElementwiseKernel> {
        let mut kernels = Vec::new();
        for rank in RANK_BUCKETS {
            for op in UnaryOp::ALL {
                for dtype in DType::ALL.into_iter().filter(|&d| op.supports(d)) {
                    kernels.push(Self::Unary { op, dtype, rank });
                }
            }
            for op in BinaryOp::ALL {
                for dtype in DType::ALL.into_iter().filter(|&d| op.supports(d)) {
                    kernels.push(Self::Binary { op, dtype, rank });
                }
            }
            for from in DType::ALL {
                for to in DType::ALL {
                    if !cast_is_copy(from, to) {
                        kernels.push(Self::Cast { from, to, rank });
                    }
                }
            }
            for dtype in DType::ALL.into_iter().filter(|d| d.is_float()) {
                kernels.push(Self::IsFinite { dtype, rank });
            }
            for width in WIDTHS {
                kernels.push(Self::Copy { width, rank });
                kernels.push(Self::Where { width, rank });
                kernels.push(Self::Fill { width, rank });
            }
        }
        kernels
    }
}

static UNARY_TEXT: OnceLock<String> = OnceLock::new();
static BINARY_TEXT: OnceLock<String> = OnceLock::new();
static WHERE_TEXT: OnceLock<String> = OnceLock::new();
static CAST_TEXT: OnceLock<String> = OnceLock::new();
static IS_FINITE_TEXT: OnceLock<String> = OnceLock::new();
static COPY_TEXT: OnceLock<String> = OnceLock::new();
static FILL_TEXT: OnceLock<String> = OnceLock::new();
