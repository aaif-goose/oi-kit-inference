//! The neutral tensor contract over `saferocm` arrays.
//!
//! Every operation enqueues on the context's stream and returns. Host reads
//! (`to_f32_vec`, `to_i32_vec`, `require_finite`) wait for the work they
//! read, and also report invalid indices that indexed operations of the
//! context recorded since the last submission.
//!
//! Dtype rules: floating operands of different dtypes are widened to F32
//! (F64 if either is F64) for elementwise arithmetic, `clip`, `where`,
//! matrix products, linear projections and convolutions; integers are never
//! promoted. F16 and BF16 compute in F32 and round once on store.

use std::borrow::Cow;

use oi_kit_inference_checkpoint::GgmlType;
use oi_kit_inference_nn::{
    multimodal::{MaskedOutputProjectionInput, MultiAxisRotarySpec},
    AttentionMask, Error, Index, LayerNormalizationArithmetic, PadMode, Tensor, TensorElementType,
};
use saferocm::{
    array::{
        ArgOp, Conv1dParams, Conv2dParams, ConvTranspose1dParams, LayerNormForm, LayerNormParams,
        LayerNormRounding, ReduceOp, ReduceOrder, ScatterMode,
    },
    Array, BinaryOp, DType, Scalar, UnaryOp,
};

use crate::{
    completion::index_failure,
    error::{invalid, unsupported},
    RocmContext,
};

/// A strided `saferocm` array with its logical shape in the neutral
/// dimension representation. Clones and views share the device buffer.
///
/// A parameter whose bytes encode its values, and the parameter slot that
/// receives it, record the [`Encoding`], so binding can check that a slot
/// declared for one encoding receives a weight loaded in it. A parameter
/// loaded from GGUF blocks holds the packed blocks (a U8 `[rows, row
/// bytes]` array; its logical shape is `[rows, columns]` and its values
/// are F32, see `quantized`). Results of operations and views carry no
/// encoding.
///
/// A view of cache storage also holds the cache's claim on the positions it
/// shows (see `cache`), and so does every view derived from it, so the
/// cache never rewrites positions a live view can observe. Results of
/// operations are new buffers and hold nothing.
#[derive(Clone)]
pub struct RocmTensor {
    array: Array,
    shape: Box<[i32]>,
    encoding: Option<Encoding>,
    owner: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
    /// Set only on a mask built by `causal_mask`, whose values are exactly
    /// this geometry's visibility; views and results of operations on it
    /// do not carry it.
    causal: Option<crate::attention::CausalTag>,
}

/// How the bytes of a parameter encode its values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Encoding {
    /// Packed GGUF blocks of a format kept packed (see `quantized`).
    Gguf(GgmlType),
    /// E4M3 bytes `[rows, columns]` with one scale per 128 x 128 block in
    /// a separate parameter; rows form partitions of `rows_per_partition`
    /// (see `block_fp8`).
    BlockFp8 { rows_per_partition: usize },
}

impl std::fmt::Debug for RocmTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RocmTensor")
            .field("dtype", &self.array.dtype())
            .field("shape", &self.shape)
            .field("strides", &self.array.strides())
            .field("device", &self.array.device().ordinal())
            .field("encoding", &self.encoding)
            .finish()
    }
}

impl RocmTensor {
    /// Wraps an array whose dimensions fit the neutral `i32` shape.
    pub fn from_array(array: Array) -> Result<Self, Error> {
        let shape = array
            .shape()
            .iter()
            .map(|&dim| i32::try_from(dim))
            .collect::<Result<_, _>>()
            .map_err(|_| invalid(format!("array shape {:?} exceeds i32", array.shape())))?;
        Ok(Self {
            array,
            shape,
            encoding: None,
            owner: None,
            causal: None,
        })
    }

    /// This tensor keeping `owner` alive for as long as it or any view
    /// derived from it lives.
    pub(crate) fn with_owner(
        mut self,
        owner: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    ) -> Self {
        self.owner = Some(owner);
        self
    }

    /// A view of this tensor's buffer, keeping its owner.
    fn derived(&self, array: Array) -> Result<Self, Error> {
        Ok(Self {
            owner: self.owner.clone(),
            ..Self::from_array(array)?
        })
    }

    /// This tensor recorded as loaded from GGUF blocks of `format` (see
    /// [`Self::with_encoding`]).
    pub(crate) fn with_blocks(self, format: GgmlType) -> Self {
        self.with_encoding(Encoding::Gguf(format))
    }

    /// This tensor recorded as holding values in `encoding`. A rank-2 U8
    /// array of GGUF blocks is the packed blocks, whose logical shape is
    /// their rows by the values the row bytes hold.
    pub(crate) fn with_encoding(mut self, encoding: Encoding) -> Self {
        if let (Encoding::Gguf(format), DType::U8, &[rows, row_bytes]) =
            (encoding, self.array.dtype(), self.array.shape())
        {
            if let Some(columns) = crate::quantized::packed_columns(format, row_bytes) {
                if let (Ok(rows), Ok(columns)) = (i32::try_from(rows), i32::try_from(columns)) {
                    self.shape = Box::new([rows, columns]);
                }
            }
        }
        self.encoding = Some(encoding);
        self
    }

    /// This mask recorded as the visibility of `tag`.
    pub(crate) fn with_causal(mut self, tag: crate::attention::CausalTag) -> Self {
        self.causal = Some(tag);
        self
    }

    /// The causal geometry this mask holds, if it was built as one.
    pub(crate) fn causal(&self) -> Option<crate::attention::CausalTag> {
        self.causal
    }

    /// Whether this parameter holds encoded bytes rather than its values.
    pub(crate) fn is_packed(&self) -> bool {
        self.encoding.is_some() && self.array.dtype() == DType::U8
    }

    /// The encoding of this parameter or slot.
    pub(crate) fn encoding(&self) -> Option<Encoding> {
        self.encoding
    }

    /// The GGUF block format of this parameter or slot.
    pub(crate) fn blocks(&self) -> Option<GgmlType> {
        match self.encoding {
            Some(Encoding::Gguf(format)) => Some(format),
            _ => None,
        }
    }

    /// Whether this parameter holds packed GGUF blocks.
    pub(crate) fn is_packed_blocks(&self) -> bool {
        self.blocks().is_some() && self.is_packed()
    }

    /// The native array.
    pub fn array(&self) -> &Array {
        &self.array
    }

    pub(crate) fn dtype(&self) -> DType {
        self.array.dtype()
    }

    pub(crate) fn rank(&self) -> usize {
        self.shape.len()
    }

    fn axis(&self, index: i32) -> Result<usize, Error> {
        axis(index, self.rank())
    }

    /// A parameter slot of `shape` before loading: one cached F32 zero
    /// broadcast to the shape, so constructing operators allocates nothing
    /// per parameter. Loading replaces the slot.
    pub(crate) fn placeholder(shape: &[i32], context: &RocmContext) -> Result<Self, Error> {
        let zero = context.table(crate::device::TableKey::Zero, || {
            Array::zeros(context.stream(), DType::F32, &[])
                .map_err(native(context, "allocate placeholder"))
        })?;
        Self::from_array(
            zero.broadcast_to(&dims(shape)?)
                .map_err(native(context, "placeholder view"))?,
        )
    }

    /// This tensor converted to `dtype` (a clone when it already has it).
    pub(crate) fn cast_dtype(&self, dtype: DType, context: &RocmContext) -> Result<Self, Error> {
        if self.dtype() == dtype {
            return Ok(self.clone());
        }
        wrap(self.array.cast(context.stream(), dtype), context, "cast")
    }

    fn view(&self, result: saferocm::Result<Array>, context: &RocmContext) -> Result<Self, Error> {
        self.derived(result.map_err(|error| context.error(error, "tensor view"))?)
    }
}

impl RocmTensor {
    /// This tensor's logical values: a packed GGUF parameter decoded to a
    /// new dense F32 tensor (counted in [`RocmContext::packed_decodes`]),
    /// any other tensor as it is. Operations without a packed kernel go
    /// through this, so none of them reads the encoded bytes as values. A
    /// block-FP8 parameter has no values without its scales, which only
    /// its projection holds, so it is refused.
    pub(crate) fn logical(&self, context: &RocmContext) -> Result<Cow<'_, Self>, Error> {
        match self.encoding {
            Some(Encoding::Gguf(_)) if self.is_packed() => {
                crate::quantized::dequantized(self, context).map(Cow::Owned)
            }
            Some(Encoding::BlockFp8 { .. }) if self.is_packed() => Err(unsupported(
                "the ROCm backend reads block-FP8 weights only in their projection",
            )),
            _ => Ok(Cow::Borrowed(self)),
        }
    }

    fn logical_option<'a>(
        tensor: Option<&'a Self>,
        context: &RocmContext,
    ) -> Result<Option<Cow<'a, Self>>, Error> {
        tensor.map(|tensor| tensor.logical(context)).transpose()
    }
}

/// Rebinds each named operand to its logical values (see
/// [`RocmTensor::logical`]).
macro_rules! logical {
    ($context:expr; $($operand:ident),+) => {
        $( let $operand = $operand.logical($context)?; let $operand = &*$operand; )+
    };
}

/// Wraps the result of operation `operation`.
pub(crate) fn wrap(
    result: saferocm::Result<Array>,
    context: &RocmContext,
    operation: &'static str,
) -> Result<RocmTensor, Error> {
    RocmTensor::from_array(result.map_err(|error| context.error(error, operation))?)
}

pub(crate) fn native<'a>(
    context: &'a RocmContext,
    operation: &'static str,
) -> impl Fn(saferocm::Error) -> Error + 'a {
    move |error| context.error(error, operation)
}

pub(crate) fn size(value: i32) -> Result<usize, Error> {
    usize::try_from(value).map_err(|_| invalid(format!("negative size {value}")))
}

fn positive_size(value: i32) -> Result<usize, Error> {
    if value <= 0 {
        return Err(invalid(format!("expected a positive size, got {value}")));
    }
    size(value)
}

pub(crate) fn dims(shape: &[i32]) -> Result<Vec<usize>, Error> {
    if shape.len() > saferocm::array::MAX_RANK {
        return Err(invalid(format!(
            "rank {} exceeds the ROCm maximum of {}",
            shape.len(),
            saferocm::array::MAX_RANK
        )));
    }
    shape.iter().copied().map(size).collect()
}

pub(crate) fn axis(index: i32, rank: usize) -> Result<usize, Error> {
    let rank = i32::try_from(rank).map_err(|_| invalid("rank exceeds i32"))?;
    let normalized = if index < 0 { index + rank } else { index };
    if !(0..rank).contains(&normalized) {
        return Err(invalid(format!("axis {index} is outside rank {rank}")));
    }
    size(normalized)
}

pub(crate) fn element(dtype: DType) -> TensorElementType {
    match dtype {
        DType::F32 => TensorElementType::F32,
        DType::F16 => TensorElementType::F16,
        DType::BF16 => TensorElementType::Bf16,
        DType::F64 => TensorElementType::F64,
        DType::I8 => TensorElementType::I8,
        DType::I16 => TensorElementType::I16,
        DType::I32 => TensorElementType::I32,
        DType::I64 => TensorElementType::I64,
        DType::U8 => TensorElementType::U8,
        DType::U16 => TensorElementType::U16,
        DType::U32 => TensorElementType::U32,
        DType::U64 => TensorElementType::U64,
        DType::Bool => TensorElementType::Bool,
    }
}

pub(crate) fn float_dtype(element: TensorElementType) -> Result<DType, Error> {
    match element {
        TensorElementType::F16 => Ok(DType::F16),
        TensorElementType::Bf16 => Ok(DType::BF16),
        TensorElementType::F32 => Ok(DType::F32),
        TensorElementType::F64 => Ok(DType::F64),
        other => Err(invalid(format!(
            "expected F16, BF16, F32 or F64, got {other:?}"
        ))),
    }
}

pub(crate) fn require_float(tensor: &RocmTensor, operation: &str) -> Result<(), Error> {
    if tensor.dtype().is_float() {
        Ok(())
    } else {
        Err(invalid(format!(
            "{operation} requires floating input, got {}",
            tensor.dtype()
        )))
    }
}

/// The dtype both floating operands are widened to, or `None` when they
/// already agree or are not both floating.
pub(crate) fn promotion(lhs: DType, rhs: DType) -> Option<DType> {
    if lhs == rhs || !lhs.is_float() || !rhs.is_float() {
        return None;
    }
    Some(if lhs == DType::F64 || rhs == DType::F64 {
        DType::F64
    } else {
        DType::F32
    })
}

pub(crate) fn floating_operands(
    lhs: &Array,
    rhs: &Array,
    context: &RocmContext,
) -> Result<(Array, Array), Error> {
    match promotion(lhs.dtype(), rhs.dtype()) {
        None => Ok((lhs.clone(), rhs.clone())),
        Some(dtype) => {
            let cast = native(context, "promote floating operands");
            let promote = |operand: &Array| {
                if operand.dtype() == dtype {
                    return Ok(operand.clone());
                }
                context.record_promotion(operand.element_count());
                operand.cast(context.stream(), dtype).map_err(&cast)
            };
            Ok((promote(lhs)?, promote(rhs)?))
        }
    }
}

/// Whether a projection of the rows of `input` with the `[out, in]`
/// `weight` reads the weight as stored: an F16 or BF16 weight with unit
/// `in` stride of F32 rows that the projection GEMM runs in its
/// matrix-vector kernel, with the values of the weight widened to F32 (see
/// `saferocm`'s README). Other products widen the weight per call.
pub(crate) fn reads_stored_weight(input: &Array, weight: &Array, context: &RocmContext) -> bool {
    let rows = match input.shape().split_last() {
        Some((_, outer)) => outer.iter().product(),
        None => 1,
    };
    input.dtype() != weight.dtype()
        && weight.rank() == 2
        && weight.strides()[1] == 1
        && context
            .projection_gemm(input.dtype())
            .takes_weight(input.dtype(), weight.dtype(), rows)
}

/// F32 for F16, BF16 and F32, F64 for F64: the dtype F16 and BF16 values
/// are computed in.
pub(crate) fn compute_dtype(dtype: DType) -> DType {
    if dtype == DType::F64 {
        DType::F64
    } else {
        DType::F32
    }
}

/// Index operands: I32, I64 and U32 are used as they are; U8, I16 and Bool
/// are widened to I32.
fn index_operand(indexes: &RocmTensor, context: &RocmContext) -> Result<Array, Error> {
    match indexes.dtype() {
        DType::I32 | DType::I64 | DType::U32 => Ok(indexes.array.clone()),
        DType::U8 | DType::I16 | DType::Bool => indexes
            .array
            .cast(context.stream(), DType::I32)
            .map_err(native(context, "widen indices")),
        other => Err(invalid(format!("indices must be integers, got {other}"))),
    }
}

/// A Bool condition: Bool as it is, integers as `x != 0`. Floating
/// conditions are rejected.
pub(crate) fn condition(tensor: &RocmTensor, context: &RocmContext) -> Result<Array, Error> {
    if tensor.dtype() == DType::Bool {
        return Ok(tensor.array.clone());
    }
    if tensor.dtype().is_float() {
        return Err(invalid(format!(
            "a condition must be Bool or integer, got {}",
            tensor.dtype()
        )));
    }
    tensor
        .array
        .binary_scalar(context.stream(), BinaryOp::Ne, Scalar::I64(0))
        .map_err(native(context, "condition"))
}

impl RocmTensor {
    fn binary(
        &self,
        rhs: &Self,
        op: BinaryOp,
        context: &RocmContext,
        operation: &'static str,
    ) -> Result<Self, Error> {
        let lhs = self.logical(context)?;
        logical!(context; rhs);
        let (lhs, rhs) = floating_operands(&lhs.array, &rhs.array, context)?;
        wrap(lhs.binary(context.stream(), op, &rhs), context, operation)
    }

    fn unary(
        &self,
        op: UnaryOp,
        context: &RocmContext,
        operation: &'static str,
    ) -> Result<Self, Error> {
        let input = self.logical(context)?;
        wrap(input.array.unary(context.stream(), op), context, operation)
    }

    fn zeros(shape: &[i32], dtype: DType, context: &RocmContext) -> Result<Self, Error> {
        wrap(
            Array::zeros(context.stream(), dtype, &dims(shape)?),
            context,
            "allocate zeros",
        )
    }

    fn full(
        shape: &[i32],
        dtype: DType,
        value: Scalar,
        context: &RocmContext,
    ) -> Result<Self, Error> {
        wrap(
            Array::full(context.stream(), dtype, &dims(shape)?, value),
            context,
            "allocate filled tensor",
        )
    }

    /// A contiguous copy in a fresh allocation of exactly this payload.
    fn copy(&self, context: &RocmContext) -> Result<Array, Error> {
        let copy = native(context, "copy tensor");
        let mut out =
            Array::empty_on(context.stream(), self.dtype(), self.array.shape()).map_err(&copy)?;
        self.array
            .copy_into(context.stream(), &mut out)
            .map_err(&copy)?;
        Ok(out)
    }

    /// Reads the elements after waiting for the work that produces them,
    /// then reports index errors recorded on the context's stream before
    /// the read: outside a validation scope those not reported yet (and
    /// clears them), inside one the scope's so far (and keeps them).
    pub(crate) fn read<T: saferocm::Element>(
        &self,
        array: &Array,
        context: &RocmContext,
    ) -> Result<Vec<T>, Error> {
        let _profile = crate::performance::Profile::begin();
        context.check_device(array)?;
        context.check_healthy().map_err(Error::from)?;
        let operation = "read ROCm tensor";
        let probe = context
            .validation()
            .read_probe(context.stream())
            .map_err(native(context, operation))?;
        let values = array
            .to_vec::<T>(context.stream())
            .map_err(native(context, operation))?;
        oi_kit_inference_core::performance::record(|c| {
            oi_kit_inference_core::performance::add(&mut c.readbacks, 1);
            oi_kit_inference_core::performance::add(
                &mut c.readback_bytes,
                std::mem::size_of_val(values.as_slice()) as u64,
            );
        });
        match probe.flags().map_err(native(context, operation))? {
            0 => Ok(values),
            flags => Err(index_failure(flags)),
        }
    }
}

impl Tensor for RocmTensor {
    type Context = RocmContext;

    fn shape(&self) -> &[i32] {
        &self.shape
    }

    fn element_type(&self) -> Option<TensorElementType> {
        if self.is_packed() {
            return Some(TensorElementType::F32);
        }
        Some(element(self.dtype()))
    }

    fn cast_float(&self, target: TensorElementType, context: &RocmContext) -> Result<Self, Error> {
        if self.is_packed() {
            return self.logical(context)?.cast_float(target, context);
        }
        require_float(self, "cast_float")?;
        wrap(
            self.array.cast(context.stream(), float_dtype(target)?),
            context,
            "cast_float",
        )
    }

    fn unloaded_f32(shape: &[i32], context: &RocmContext) -> Result<Self, Error> {
        Self::zeros(shape, DType::F32, context)
    }

    fn unloaded_i32(shape: &[i32], context: &RocmContext) -> Result<Self, Error> {
        Self::zeros(shape, DType::I32, context)
    }

    fn unloaded_i64(shape: &[i32], context: &RocmContext) -> Result<Self, Error> {
        Self::zeros(shape, DType::I64, context)
    }

    fn zeros_float(
        shape: &[i32],
        target: TensorElementType,
        context: &RocmContext,
    ) -> Result<Self, Error> {
        Self::zeros(shape, float_dtype(target)?, context)
    }

    fn zeros_like(&self, context: &RocmContext) -> Result<Self, Error> {
        let dtype = if self.is_packed() {
            DType::F32
        } else {
            self.dtype()
        };
        Self::zeros(&self.shape, dtype, context)
    }

    fn from_f32_slice(values: &[f32], shape: &[i32], context: &RocmContext) -> Result<Self, Error> {
        wrap(
            Array::from_slice(context.stream(), &dims(shape)?, values),
            context,
            "upload F32 values",
        )
    }

    fn from_i32_slice(values: &[i32], shape: &[i32], context: &RocmContext) -> Result<Self, Error> {
        wrap(
            Array::from_slice(context.stream(), &dims(shape)?, values),
            context,
            "upload I32 values",
        )
    }

    fn to_f32_vec(&self, context: &RocmContext) -> Result<Vec<f32>, Error> {
        if self.is_packed() {
            return self.logical(context)?.to_f32_vec(context);
        }
        let values = self
            .array
            .cast(context.stream(), DType::F32)
            .map_err(native(context, "to_f32_vec"))?;
        self.read(&values, context)
    }

    fn to_i32_vec(&self, context: &RocmContext) -> Result<Vec<i32>, Error> {
        if self.is_packed() {
            return Err(invalid(
                "to_i32_vec requires I32 values, got an encoded parameter of F32 values",
            ));
        }
        if self.dtype() != DType::I32 {
            return Err(invalid(format!(
                "to_i32_vec requires I32 values, got {}",
                self.dtype()
            )));
        }
        self.read(&self.array, context)
    }

    fn full_f32(value: f32, shape: &[i32], context: &RocmContext) -> Result<Self, Error> {
        Self::full(shape, DType::F32, Scalar::from(value), context)
    }

    fn full_i32(value: i32, shape: &[i32], context: &RocmContext) -> Result<Self, Error> {
        Self::full(shape, DType::I32, Scalar::I64(i64::from(value)), context)
    }

    fn add(&self, rhs: &Self, context: &RocmContext) -> Result<Self, Error> {
        self.binary(rhs, BinaryOp::Add, context, "add")
    }

    fn subtract(&self, rhs: &Self, context: &RocmContext) -> Result<Self, Error> {
        self.binary(rhs, BinaryOp::Sub, context, "subtract")
    }

    fn multiply(&self, rhs: &Self, context: &RocmContext) -> Result<Self, Error> {
        self.binary(rhs, BinaryOp::Mul, context, "multiply")
    }

    fn divide(&self, rhs: &Self, context: &RocmContext) -> Result<Self, Error> {
        self.binary(rhs, BinaryOp::Div, context, "divide")
    }

    fn multiply_scalar(&self, rhs: f32, context: &RocmContext) -> Result<Self, Error> {
        if self.is_packed() {
            return self.logical(context)?.multiply_scalar(rhs, context);
        }
        wrap(
            self.array
                .binary_scalar(context.stream(), BinaryOp::Mul, Scalar::from(rhs)),
            context,
            "multiply_scalar",
        )
    }

    fn square(&self, context: &RocmContext) -> Result<Self, Error> {
        self.unary(UnaryOp::Square, context, "square")
    }

    fn abs(&self, context: &RocmContext) -> Result<Self, Error> {
        self.unary(UnaryOp::Abs, context, "abs")
    }

    fn sign(&self, context: &RocmContext) -> Result<Self, Error> {
        self.unary(UnaryOp::Sign, context, "sign")
    }

    fn sqrt(&self, context: &RocmContext) -> Result<Self, Error> {
        self.unary(UnaryOp::Sqrt, context, "sqrt")
    }

    fn reciprocal_sqrt(&self, context: &RocmContext) -> Result<Self, Error> {
        self.unary(UnaryOp::Rsqrt, context, "reciprocal_sqrt")
    }

    fn tanh(&self, context: &RocmContext) -> Result<Self, Error> {
        self.unary(UnaryOp::Tanh, context, "tanh")
    }

    fn log1p(&self, context: &RocmContext) -> Result<Self, Error> {
        self.unary(UnaryOp::Log1p, context, "log1p")
    }

    fn sin_cos(&self, context: &RocmContext) -> Result<(Self, Self), Error> {
        if self.is_packed() {
            return self.logical(context)?.sin_cos(context);
        }
        if self.dtype() != DType::F32 {
            return Err(invalid("sine/cosine requires F32 input"));
        }
        Ok((
            self.unary(UnaryOp::Sin, context, "sin")?,
            self.unary(UnaryOp::Cos, context, "cos")?,
        ))
    }

    fn require_finite(&self, context: &RocmContext) -> Result<(), Error> {
        if self.is_packed() {
            return self.logical(context)?.require_finite(context);
        }
        require_float(self, "finite-value admission")?;
        let operation = "require_finite";
        let all = self
            .array
            .is_finite(context.stream())
            .and_then(|finite| finite.reshape(&[finite.element_count()]))
            .and_then(|flat| flat.reduce(context.stream(), ReduceOp::All, &[0], false))
            .and_then(|all| all.cast(context.stream(), DType::U8))
            .map_err(native(context, operation))?;
        match self.read::<u8>(&all, context)?.first() {
            Some(1) => Ok(()),
            _ => Err(invalid("non-finite floating values")),
        }
    }

    fn maximum_scalar(&self, rhs: f32, context: &RocmContext) -> Result<Self, Error> {
        if self.is_packed() {
            return self.logical(context)?.maximum_scalar(rhs, context);
        }
        require_float(self, "maximum_scalar")?;
        wrap(
            self.array
                .binary_scalar(context.stream(), BinaryOp::Max, Scalar::from(rhs)),
            context,
            "maximum_scalar",
        )
    }

    fn maximum_i32(&self, rhs: i32, context: &RocmContext) -> Result<Self, Error> {
        if self.dtype() != DType::I32 {
            return Err(invalid("maximum_i32 requires I32 input"));
        }
        wrap(
            self.array
                .binary_scalar(context.stream(), BinaryOp::Max, Scalar::I64(i64::from(rhs))),
            context,
            "maximum_i32",
        )
    }

    fn clip(&self, minimum: &Self, maximum: &Self, context: &RocmContext) -> Result<Self, Error> {
        let clipped = self.binary(minimum, BinaryOp::Max, context, "clip")?;
        clipped.binary(maximum, BinaryOp::Min, context, "clip")
    }

    fn softmax_axis(
        &self,
        axis: i32,
        _precise: bool,
        context: &RocmContext,
    ) -> Result<Self, Error> {
        if self.is_packed() {
            return self.logical(context)?.softmax_axis(axis, _precise, context);
        }
        // F16 and BF16 rows are already normalized in F32 and rounded once,
        // which is what the precise variant asks for.
        let axis = self.axis(axis)?;
        wrap(
            self.array.softmax(context.stream(), axis),
            context,
            "softmax",
        )
    }

    fn reshape(&self, shape: &[i32], context: &RocmContext) -> Result<Self, Error> {
        if self.is_packed() {
            return self.logical(context)?.reshape(shape, context);
        }
        let mut resolved = shape.to_vec();
        if let Some(hole) = shape.iter().position(|&dim| dim == -1) {
            resolved[hole] = 1;
            let known = dims(&resolved)?
                .into_iter()
                .try_fold(1usize, usize::checked_mul)
                .filter(|&count| count > 0)
                .ok_or_else(|| invalid("cannot infer a dimension from this shape"))?;
            let count = self.array.element_count();
            if !count.is_multiple_of(known) {
                return Err(invalid("reshape changes the number of elements"));
            }
            resolved[hole] =
                i32::try_from(count / known).map_err(|_| invalid("dimension exceeds i32"))?;
        }
        let target = dims(&resolved)?;
        if saferocm::array::element_count(&target).ok() != Some(self.array.element_count()) {
            return Err(invalid(format!(
                "cannot reshape {:?} into {:?}",
                self.shape, resolved
            )));
        }
        match self.array.reshape(&target) {
            Ok(view) => self.derived(view),
            Err(saferocm::Error::Layout { .. }) => {
                let copy = self
                    .array
                    .contiguous(context.stream())
                    .map_err(native(context, "reshape"))?;
                Self::from_array(copy.reshape(&target).map_err(native(context, "reshape"))?)
            }
            Err(error) => Err(context.error(error, "reshape")),
        }
    }

    fn broadcast_to(&self, shape: &[i32], context: &RocmContext) -> Result<Self, Error> {
        if self.is_packed() {
            return self.logical(context)?.broadcast_to(shape, context);
        }
        self.view(self.array.broadcast_to(&dims(shape)?), context)
    }

    fn transpose_axes(&self, axes: &[i32], context: &RocmContext) -> Result<Self, Error> {
        if self.is_packed() {
            return self.logical(context)?.transpose_axes(axes, context);
        }
        let axes = axes
            .iter()
            .map(|&dim| self.axis(dim))
            .collect::<Result<Vec<_>, _>>()?;
        self.view(self.array.permute(&axes), context)
    }

    fn swap_axes(&self, left: i32, right: i32, context: &RocmContext) -> Result<Self, Error> {
        if self.is_packed() {
            return self.logical(context)?.swap_axes(left, right, context);
        }
        self.view(
            self.array.transpose(self.axis(left)?, self.axis(right)?),
            context,
        )
    }

    fn transpose(&self, context: &RocmContext) -> Result<Self, Error> {
        if self.is_packed() {
            return self.logical(context)?.transpose(context);
        }
        if self.rank() < 2 {
            return Err(invalid("transpose requires rank two or more"));
        }
        self.view(
            self.array.transpose(self.rank() - 2, self.rank() - 1),
            context,
        )
    }

    fn expand_dims(&self, dim: i32, context: &RocmContext) -> Result<Self, Error> {
        if self.is_packed() {
            return self.logical(context)?.expand_dims(dim, context);
        }
        if self.rank() >= saferocm::array::MAX_RANK {
            return Err(invalid("expand_dims exceeds the ROCm maximum rank"));
        }
        self.view(self.array.expand_dims(axis(dim, self.rank() + 1)?), context)
    }

    fn squeeze_axes(&self, axes: &[i32], context: &RocmContext) -> Result<Self, Error> {
        if self.is_packed() {
            return self.logical(context)?.squeeze_axes(axes, context);
        }
        let mut axes = axes
            .iter()
            .map(|&dim| self.axis(dim))
            .collect::<Result<Vec<_>, _>>()?;
        axes.sort_unstable();
        if axes.windows(2).any(|pair| pair[0] == pair[1])
            || axes.iter().any(|&dim| self.shape[dim] != 1)
        {
            return Err(invalid("squeeze requires distinct unit axes"));
        }
        let mut array = self.array.clone();
        for dim in axes.into_iter().rev() {
            array = array.squeeze(dim).map_err(native(context, "squeeze"))?;
        }
        self.derived(array)
    }

    fn index(&self, indexes: &[Index], context: &RocmContext) -> Result<Self, Error> {
        if self.is_packed() {
            return self.logical(context)?.index(indexes, context);
        }
        if indexes.len() > self.rank() {
            return Err(invalid("too many tensor indexes"));
        }
        let mut array = self.array.clone();
        for (dim, &index) in indexes.iter().enumerate().rev() {
            let length = self.shape[dim];
            let normalize = |index: i32| size(if index < 0 { index + length } else { index });
            let view = match index {
                Index::Full => continue,
                Index::At(index) => {
                    let at = normalize(index)?;
                    if at >= size(length)? {
                        return Err(invalid(format!(
                            "index {index} is outside axis {dim} of length {length}"
                        )));
                    }
                    array.narrow(dim, at, 1).and_then(|view| view.squeeze(dim))
                }
                Index::Range(start, end) => {
                    let start = normalize(start)?;
                    let end = normalize(end)?;
                    let count = end
                        .checked_sub(start)
                        .ok_or_else(|| invalid("reversed tensor range"))?;
                    array.narrow(dim, start, count)
                }
            };
            array = view.map_err(native(context, "index"))?;
        }
        self.derived(array)
    }

    fn compact(&self, context: &RocmContext) -> Result<Self, Error> {
        if self.is_packed() {
            // Packed parameters are whole contiguous allocations of their
            // encoded rows.
            return Ok(self.clone());
        }
        let array = &self.array;
        let bytes = array.element_count() * array.dtype().size();
        let whole =
            array.is_contiguous() && array.layout().offset() == 0 && bytes == array.buffer().len();
        if whole {
            return Ok(self.clone());
        }
        Self::from_array(self.copy(context)?)
    }

    fn take_axis(&self, indexes: &Self, axis: i32, context: &RocmContext) -> Result<Self, Error> {
        logical!(context; indexes);
        let axis = self.axis(axis)?;
        if self.is_packed() {
            return if axis == 0 && self.is_packed_blocks() {
                crate::quantized::packed_rows(self, indexes, context)
            } else {
                self.logical(context)?
                    .take_axis(indexes, axis as i32, context)
            };
        }
        let ids = index_operand(indexes, context)?;
        let mut validation = context.validation();
        wrap(
            self.array.take(
                context.stream(),
                &ids,
                axis,
                Some(validation.status_for_update()),
            ),
            context,
            "take_axis",
        )
    }

    fn ranked_topk(&self, count: i32, context: &RocmContext) -> Result<(Self, Self), Error> {
        if self.is_packed() {
            return self.logical(context)?.ranked_topk(count, context);
        }
        require_float(self, "ranked_topk")?;
        if self.rank() == 0 {
            return Err(invalid("ranked_topk requires a final axis"));
        }
        let count = size(count)?;
        let (values, indices) = self
            .array
            .topk(context.stream(), count, true, DType::I32)
            .map_err(native(context, "ranked_topk"))?;
        Ok((Self::from_array(values)?, Self::from_array(indices)?))
    }

    fn scatter_last_axis(
        &self,
        indices: &Self,
        values: &Self,
        context: &RocmContext,
    ) -> Result<Self, Error> {
        if self.is_packed() || indices.is_packed() || values.is_packed() {
            logical!(context; indices, values);
            return self
                .logical(context)?
                .scatter_last_axis(indices, values, context);
        }
        let operation = "scatter_last_axis";
        if !matches!(indices.dtype(), DType::I32 | DType::I64) {
            return Err(invalid("scatter_last_axis requires I32 or I64 indices"));
        }
        let rank = self.rank();
        if rank == 0
            || indices.shape != values.shape
            || indices.rank() != rank
            || indices.shape[..rank - 1] != self.shape[..rank - 1]
        {
            return Err(invalid(format!(
                "invalid final-axis scatter geometry: destination {:?}, indices {:?}, values {:?}",
                self.shape, indices.shape, values.shape
            )));
        }
        let stream = context.stream();
        let fail = native(context, operation);
        let length = self.array.shape()[rank - 1];
        // Negative indices are invalid here, but the array layer counts
        // them from the end; move them out of range so they are reported.
        let negative = indices
            .array
            .binary_scalar(stream, BinaryOp::Lt, Scalar::I64(0))
            .map_err(&fail)?;
        let beyond =
            Array::full(stream, indices.dtype(), &[], Scalar::U64(length as u64)).map_err(&fail)?;
        let ids = negative
            .where_select(stream, &beyond, &indices.array)
            .map_err(&fail)?;
        let values = values.array.cast(stream, self.dtype()).map_err(&fail)?;
        let mut out = self.copy(context)?;
        let mut validation = context.validation();
        out.scatter_along_axis(
            stream,
            rank - 1,
            &ids,
            &values,
            ScatterMode::Unique,
            Some(validation.status_for_update()),
        )
        .map_err(&fail)?;
        Self::from_array(out)
    }

    fn equal_i32(&self, value: i32, context: &RocmContext) -> Result<Self, Error> {
        if self.dtype() != DType::I32 {
            return Err(invalid("equal_i32 requires I32 input"));
        }
        wrap(
            self.array.binary_scalar(
                context.stream(),
                BinaryOp::Eq,
                Scalar::I64(i64::from(value)),
            ),
            context,
            "equal_i32",
        )
    }

    fn logical_or(&self, rhs: &Self, context: &RocmContext) -> Result<Self, Error> {
        if self.dtype() != DType::Bool || rhs.dtype() != DType::Bool {
            return Err(invalid("logical_or requires Bool operands"));
        }
        wrap(
            self.array
                .binary(context.stream(), BinaryOp::Or, &rhs.array),
            context,
            "logical_or",
        )
    }

    fn where_condition(
        condition_tensor: &Self,
        when_true: &Self,
        when_false: &Self,
        context: &RocmContext,
    ) -> Result<Self, Error> {
        logical!(context; condition_tensor, when_true, when_false);
        let mask = condition(condition_tensor, context)?;
        let (when_true, when_false) =
            floating_operands(&when_true.array, &when_false.array, context)?;
        wrap(
            mask.where_select(context.stream(), &when_true, &when_false),
            context,
            "where_condition",
        )
    }

    fn masked_scatter(
        &self,
        mask: &Self,
        source: &Self,
        context: &RocmContext,
    ) -> Result<Self, Error> {
        if self.is_packed() || mask.is_packed() || source.is_packed() {
            logical!(context; mask, source);
            return self.logical(context)?.masked_scatter(mask, source, context);
        }
        let [batch, tokens, width] = *self.shape else {
            return Err(invalid(
                "masked_scatter requires a [batch, tokens, width] destination",
            ));
        };
        let valid = mask.shape[..] == [batch, tokens]
            && source.rank() == 2
            && source.shape[1] == width
            && source.dtype() == self.dtype();
        if !valid {
            return Err(invalid(format!(
                "invalid row scatter geometry: destination {:?} {}, mask {:?}, source {:?} {}",
                self.shape,
                self.dtype(),
                mask.shape,
                source.shape,
                source.dtype()
            )));
        }
        let mask = condition(mask, context)?;
        let mut out = self.copy(context)?;
        let mut validation = context.validation();
        out.masked_scatter(
            context.stream(),
            &mask,
            &source.array,
            Some(validation.status_for_update()),
        )
        .map_err(native(context, "masked_scatter"))?;
        Self::from_array(out)
    }

    fn concatenate(values: &[Self], axis: i32, context: &RocmContext) -> Result<Self, Error> {
        if values.iter().any(Self::is_packed) {
            let values = values
                .iter()
                .map(|value| value.logical(context).map(Cow::into_owned))
                .collect::<Result<Vec<_>, _>>()?;
            return Self::concatenate(&values, axis, context);
        }
        let first = values
            .first()
            .ok_or_else(|| invalid("concatenate requires tensors"))?;
        let axis = first.axis(axis)?;
        let arrays: Vec<&Array> = values.iter().map(|value| &value.array).collect();
        wrap(
            Array::concatenate(context.stream(), &arrays, axis),
            context,
            "concatenate",
        )
    }

    fn stack(values: &[Self], axis: i32, context: &RocmContext) -> Result<Self, Error> {
        if values.iter().any(Self::is_packed) {
            let values = values
                .iter()
                .map(|value| value.logical(context).map(Cow::into_owned))
                .collect::<Result<Vec<_>, _>>()?;
            return Self::stack(&values, axis, context);
        }
        let first = values
            .first()
            .ok_or_else(|| invalid("stack requires tensors"))?;
        let axis = self::axis(axis, first.rank() + 1)?;
        let arrays: Vec<&Array> = values.iter().map(|value| &value.array).collect();
        wrap(
            Array::stack(context.stream(), &arrays, axis),
            context,
            "stack",
        )
    }

    fn matmul(lhs: &Self, rhs: &Self, context: &RocmContext) -> Result<Self, Error> {
        logical!(context; lhs, rhs);
        let (lhs, rhs) = floating_operands(&lhs.array, &rhs.array, context)?;
        wrap(
            context
                .gemm()
                .array_matmul(context.stream(), &lhs, &rhs)
                .map(|(product, _)| product),
            context,
            "matmul",
        )
    }

    fn sum_axis(
        value: &Self,
        axis: i32,
        keep_dims: bool,
        context: &RocmContext,
    ) -> Result<Self, Error> {
        logical!(context; value);
        let axis = value.axis(axis)?;
        wrap(
            value
                .array
                .reduce(context.stream(), ReduceOp::Sum, &[axis], keep_dims),
            context,
            "sum_axis",
        )
    }

    fn argmin_axis(
        value: &Self,
        axis: i32,
        keep_dims: bool,
        context: &RocmContext,
    ) -> Result<Self, Error> {
        logical!(context; value);
        let axis = value.axis(axis)?;
        wrap(
            value
                .array
                .arg_reduce(context.stream(), ArgOp::ArgMin, axis, keep_dims, DType::I32),
            context,
            "argmin_axis",
        )
    }

    fn rfft(&self, length: i32, axis: i32, context: &RocmContext) -> Result<(Self, Self), Error> {
        if self.is_packed() {
            return self.logical(context)?.rfft(length, axis, context);
        }
        // host fallback: no device FFT; the contract's host F32 transform.
        context.check_device(&self.array)?;
        oi_kit_inference_nn::host_fft::rfft(self, length, axis, context)
    }

    fn host_rfft(
        &self,
        length: i32,
        axis: i32,
        context: &RocmContext,
    ) -> Result<(Self, Self), Error> {
        if self.is_packed() {
            return self.logical(context)?.host_rfft(length, axis, context);
        }
        context.check_device(&self.array)?;
        oi_kit_inference_nn::host_fft::rfft(self, length, axis, context)
    }

    fn irfft(
        real: &Self,
        imaginary: &Self,
        length: i32,
        axis: i32,
        context: &RocmContext,
    ) -> Result<Self, Error> {
        logical!(context; real, imaginary);
        // host fallback: no device FFT; the contract's host F32 transform.
        context.check_device(&real.array)?;
        context.check_device(&imaginary.array)?;
        oi_kit_inference_nn::host_fft::irfft(real, imaginary, length, axis, context)
    }

    fn pad(
        value: &Self,
        widths: &[(i32, i32)],
        mode: PadMode,
        context: &RocmContext,
    ) -> Result<Self, Error> {
        logical!(context; value);
        if widths.len() != value.rank() {
            return Err(invalid("padding requires one width pair per axis"));
        }
        let widths = widths
            .iter()
            .map(|&(left, right)| Ok((size(left)?, size(right)?)))
            .collect::<Result<Vec<_>, Error>>()?;
        let mode = match mode {
            PadMode::Constant => saferocm::array::PadMode::Constant(Scalar::I64(0)),
            PadMode::Edge => saferocm::array::PadMode::Edge,
        };
        wrap(
            value.array.pad(context.stream(), &widths, mode),
            context,
            "pad",
        )
    }

    fn conv1d(
        input: &Self,
        weight: &Self,
        stride: i32,
        padding: i32,
        dilation: i32,
        groups: i32,
        context: &RocmContext,
    ) -> Result<Self, Error> {
        logical!(context; input, weight);
        let (stride, padding, dilation, groups) = (
            positive_size(stride)?,
            size(padding)?,
            positive_size(dilation)?,
            positive_size(groups)?,
        );
        let [_, sequence, channels] = rank3(input, "conv1d input")?;
        let [outputs, kernel, per_group] = rank3(weight, "conv1d weight")?;
        if kernel == 0
            || channels == 0
            || outputs == 0
            || outputs % groups != 0
            || channels % groups != 0
            || channels / groups != per_group
            || sequence + 2 * padding <= dilation * (kernel - 1)
        {
            return Err(invalid("invalid 1D convolution geometry"));
        }
        let (input, weight) = floating_operands(&input.array, &weight.array, context)?;
        wrap(
            context.gemm().conv1d(
                context.stream(),
                &input,
                &weight,
                Conv1dParams {
                    stride,
                    padding,
                    dilation,
                    groups,
                },
            ),
            context,
            "conv1d",
        )
    }

    fn conv2d(
        input: &Self,
        weight: &Self,
        stride: (i32, i32),
        padding: (i32, i32),
        dilation: (i32, i32),
        groups: i32,
        context: &RocmContext,
    ) -> Result<Self, Error> {
        logical!(context; input, weight);
        let stride = [positive_size(stride.0)?, positive_size(stride.1)?];
        let padding = [size(padding.0)?, size(padding.1)?];
        let dilation = [positive_size(dilation.0)?, positive_size(dilation.1)?];
        let groups = positive_size(groups)?;
        if input.rank() != 4 || weight.rank() != 4 {
            return Err(invalid("conv2d requires NHWC input and OHWI weight"));
        }
        let [_, height, width, channels] = [0, 1, 2, 3].map(|d| input.array.shape()[d]);
        let [outputs, kernel_h, kernel_w, per_group] =
            [0, 1, 2, 3].map(|d| weight.array.shape()[d]);
        if outputs == 0
            || outputs % groups != 0
            || channels == 0
            || channels % groups != 0
            || channels / groups != per_group
            || kernel_h == 0
            || kernel_w == 0
            || height + 2 * padding[0] <= dilation[0] * (kernel_h - 1)
            || width + 2 * padding[1] <= dilation[1] * (kernel_w - 1)
        {
            return Err(invalid("invalid 2D convolution geometry"));
        }
        let (input, weight) = floating_operands(&input.array, &weight.array, context)?;
        wrap(
            context.gemm().conv2d(
                context.stream(),
                &input,
                &weight,
                Conv2dParams {
                    stride,
                    padding,
                    dilation,
                    groups,
                },
            ),
            context,
            "conv2d",
        )
    }

    fn conv_transpose1d(
        input: &Self,
        weight: &Self,
        stride: i32,
        padding: i32,
        dilation: i32,
        output_padding: i32,
        groups: i32,
        context: &RocmContext,
    ) -> Result<Self, Error> {
        logical!(context; input, weight);
        let (stride, padding, dilation, groups) = (
            positive_size(stride)?,
            size(padding)?,
            positive_size(dilation)?,
            positive_size(groups)?,
        );
        let output_padding = size(output_padding)?;
        if groups != 1 {
            return Err(unsupported("grouped transposed convolution is unsupported"));
        }
        let [_, sequence, channels] = rank3(input, "conv_transpose1d input")?;
        let [outputs, kernel, inputs] = rank3(weight, "conv_transpose1d weight")?;
        if sequence == 0 || kernel == 0 || channels == 0 || outputs == 0 || channels != inputs {
            return Err(invalid("unsupported transposed convolution geometry"));
        }
        wrap(
            context.gemm().conv_transpose1d(
                context.stream(),
                &input.array,
                &weight.array,
                ConvTranspose1dParams {
                    stride,
                    padding,
                    dilation,
                    output_padding,
                    groups,
                },
            ),
            context,
            "conv_transpose1d",
        )
    }

    fn linear(
        input: &Self,
        weight: &Self,
        bias: Option<&Self>,
        context: &RocmContext,
    ) -> Result<Self, Error> {
        let operation = "linear";
        if weight.is_packed_blocks()
            && input.dtype() == DType::F32
            && !bias.is_some_and(Self::is_packed)
        {
            return crate::quantized::packed_projection(input, weight, bias, context);
        }
        logical!(context; input, weight);
        let bias = Self::logical_option(bias, context)?;
        let bias = bias.as_deref();
        if weight.rank() != 2 || input.rank() == 0 {
            return Err(invalid(
                "linear requires [.., in] input and [out, in] weight",
            ));
        }
        let features = weight.array.shape()[1];
        if input.array.shape()[input.rank() - 1] != features || features == 0 {
            return Err(invalid("linear input feature count differs from weight"));
        }
        let (input, weight) = if reads_stored_weight(&input.array, &weight.array, context) {
            (input.array.clone(), weight.array.clone())
        } else {
            floating_operands(&input.array, &weight.array, context)?
        };
        let stream = context.stream();
        let fail = native(context, operation);
        let gemm = context.projection_gemm(input.dtype());
        match bias {
            Some(bias) if bias.dtype() == input.dtype() => wrap(
                gemm.linear(stream, &input, &weight, Some(&bias.array))
                    .map(|(product, _)| product),
                context,
                operation,
            ),
            Some(bias) => {
                // A bias of another floating dtype widens the result, as
                // elementwise addition does.
                let (product, _) = gemm.linear(stream, &input, &weight, None).map_err(&fail)?;
                let (product, bias) = floating_operands(&product, &bias.array, context)?;
                wrap(
                    product.binary(stream, BinaryOp::Add, &bias),
                    context,
                    operation,
                )
            }
            None => wrap(
                gemm.linear(stream, &input, &weight, None)
                    .map(|(product, _)| product),
                context,
                operation,
            ),
        }
    }

    fn layer_norm(
        input: &Self,
        weight: Option<&Self>,
        bias: Option<&Self>,
        epsilon: f32,
        arithmetic: LayerNormalizationArithmetic,
        context: &RocmContext,
    ) -> Result<Self, Error> {
        // The device reduces in a fixed lane order that is not the one these
        // arithmetics specify, so they are refused rather than approximated.
        if arithmetic != LayerNormalizationArithmetic::Native {
            return Err(unsupported(format!(
                "layer normalization arithmetic {arithmetic:?} is not implemented on ROCm"
            )));
        }
        logical!(context; input);
        let (weight, bias) = (
            Self::logical_option(weight, context)?,
            Self::logical_option(bias, context)?,
        );
        let (weight, bias) = (weight.as_deref(), bias.as_deref());
        let geometry = oi_kit_inference_nn::operation_geometry::NormalizationGeometry::new(
            input.shape(),
            epsilon,
        )?;
        require_float(input, "layer_norm")?;
        let features = geometry.width();
        for affine in [weight, bias].into_iter().flatten() {
            if affine.shape[..] != [features] || !affine.dtype().is_float() {
                return Err(invalid(
                    "layer normalization gain and bias must be [features] floats",
                ));
            }
        }
        if arithmetic == LayerNormalizationArithmetic::BlockedFloat32 && features % 32 != 0 {
            return Err(invalid(
                "blocked layer normalization requires a width divisible by 32",
            ));
        }
        let dtype = input.dtype();
        let compute = compute_dtype(dtype);
        // The ordered arithmetics use a fixed lane order (four lanes for the
        // cascaded moments, sixteen for the blocked variance), so results do
        // not depend on the device. That order is not the neutral cascade,
        // so they agree with it within the accumulating tolerance only.
        let order = match arithmetic {
            LayerNormalizationArithmetic::Native => ReduceOrder::Auto,
            LayerNormalizationArithmetic::CascadedMoments => ReduceOrder::Lanes(4),
            LayerNormalizationArithmetic::BlockedFloat32 => ReduceOrder::Lanes(16),
        };
        // Cascaded moments of reduced-precision inputs form
        // `x * inverse - mean * inverse`.
        let form =
            if arithmetic == LayerNormalizationArithmetic::CascadedMoments && dtype != compute {
                LayerNormForm::Scaled
            } else {
                LayerNormForm::Centered
            };
        // Native normalization rounds to the input dtype before the affine
        // transform; the other variants keep it in F32 and round once.
        let (rounding, affine_dtype) = if arithmetic == LayerNormalizationArithmetic::Native {
            (LayerNormRounding::Input, dtype)
        } else {
            (LayerNormRounding::Float, compute)
        };
        // Gain and bias of different dtypes, or F64 ones of a narrower
        // input, are converted to the dtype the affine transform runs in.
        let convert = match (weight, bias) {
            (Some(w), Some(b)) => w.dtype() != b.dtype(),
            _ => false,
        } || [weight, bias]
            .into_iter()
            .flatten()
            .any(|affine| affine.dtype() == DType::F64 && dtype != DType::F64);
        let prepare = |affine: Option<&Self>| -> Result<Option<Self>, Error> {
            affine
                .map(|affine| {
                    if convert {
                        affine.cast_dtype(affine_dtype, context)
                    } else {
                        Ok(affine.clone())
                    }
                })
                .transpose()
        };
        let (weight, bias) = (prepare(weight)?, prepare(bias)?);
        wrap(
            input.array.layer_norm(
                context.stream(),
                weight.as_ref().map(|w| &w.array),
                bias.as_ref().map(|b| &b.array),
                &LayerNormParams {
                    epsilon,
                    order,
                    form,
                    rounding,
                },
            ),
            context,
            "layer_norm",
        )
    }

    fn gelu(input: &Self, context: &RocmContext) -> Result<Self, Error> {
        logical!(context; input);
        input.unary(UnaryOp::GeluErf, context, "gelu")
    }

    fn elu(input: &Self, alpha: f32, context: &RocmContext) -> Result<Self, Error> {
        logical!(context; input);
        require_float(input, "elu")?;
        let stream = context.stream();
        let fail = native(context, "elu");
        let dtype = input.dtype();
        let x = input
            .array
            .cast(stream, compute_dtype(dtype))
            .map_err(&fail)?;
        let positive = x
            .binary_scalar(stream, BinaryOp::Gt, Scalar::from(0.0f32))
            .map_err(&fail)?;
        let negative = x
            .unary(stream, UnaryOp::Exp)
            .and_then(|e| e.binary_scalar(stream, BinaryOp::Sub, Scalar::from(1.0f32)))
            .and_then(|e| e.binary_scalar(stream, BinaryOp::Mul, Scalar::from(alpha)))
            .map_err(&fail)?;
        wrap(
            positive
                .where_select(stream, &x, &negative)
                .and_then(|y| y.cast(stream, dtype)),
            context,
            "elu",
        )
    }

    fn rope(
        input: &Self,
        dimensions: i32,
        traditional: bool,
        base: f32,
        scale: f32,
        offset: i32,
        context: &RocmContext,
    ) -> Result<Self, Error> {
        logical!(context; input);
        crate::rotary::rope(input, dimensions, traditional, base, scale, offset, context)
    }

    fn multi_axis_rotary_embeddings(
        position_ids: &Self,
        spec: &MultiAxisRotarySpec,
        context: &RocmContext,
    ) -> Result<(Self, Self), Error> {
        let mut shape = position_ids.shape.to_vec();
        if spec.axes.is_empty()
            || shape.len() < 2
            || shape.last().copied() != Some(spec.axes.len() as i32)
        {
            return Err(invalid("invalid multi-axis position geometry"));
        }
        // host fallback: positions are read back and the tables computed by
        // the neutral reference (media inputs only).
        let ids = position_ids.to_i32_vec(context)?;
        let width = spec.dimensions()?;
        let (cosine, sine) =
            oi_kit_inference_nn::multimodal::reference_multi_axis_rotary_embeddings(
                &ids,
                ids.len() / spec.axes.len(),
                spec,
            )?;
        *shape.last_mut().expect("position axis") = width;
        Ok((
            Self::from_f32_slice(&cosine, &shape, context)?,
            Self::from_f32_slice(&sine, &shape, context)?,
        ))
    }

    fn masked_output_projection(
        input: MaskedOutputProjectionInput<'_, Self>,
        context: &RocmContext,
    ) -> Result<Self, Error> {
        input.validate()?;
        if [input.hidden, input.centroid_logits, input.token_ordering]
            .into_iter()
            .any(Self::is_packed)
        {
            return Err(invalid(
                "masked output projection takes an encoded parameter only as its output weight",
            ));
        }
        let [batch, sequence, hidden] = [0, 1, 2].map(|d| input.hidden.shape[d]);
        let vocabulary = input.output_weight.shape[0];
        let centroids = input.centroid_logits.shape[2];
        let per_centroid = vocabulary / centroids;
        let selected = input.top_centroids * per_centroid;
        let stream = context.stream();
        let fail = native(context, "masked_output_projection");
        let (_, top) = input
            .centroid_logits
            .array
            .topk(stream, size(input.top_centroids)?, true, DType::I32)
            .map_err(&fail)?;
        let top = Self::from_array(top)?.reshape(&[-1], context)?;
        let ids = input
            .token_ordering
            .reshape(&[centroids, per_centroid], context)?
            .take_axis(&top, 0, context)?
            .reshape(&[-1], context)?;
        let weights = if input.output_weight.is_packed_blocks() {
            crate::quantized::packed_rows(input.output_weight, &ids, context)?
        } else {
            input.output_weight.take_axis(&ids, 0, context)?
        };
        let weights = weights
            .reshape(&[batch, sequence, selected, hidden], context)?
            .transpose_axes(&[0, 1, 3, 2], context)?;
        let values = Self::matmul(&input.hidden.expand_dims(-2, context)?, &weights, context)?
            .squeeze_axes(&[-2], context)?;
        let ids = index_operand(
            &ids.reshape(&[batch, sequence, selected], context)?,
            context,
        )?;
        let values = values.array.cast(stream, DType::F32).map_err(&fail)?;
        let axes: Vec<usize> = (0..values.rank()).collect();
        let output_shape = dims(&[batch, sequence, vocabulary])?;
        let floor = values
            .reduce(stream, ReduceOp::Min, &axes, false)
            .and_then(|minimum| {
                minimum.binary_scalar(stream, BinaryOp::Sub, Scalar::from(input.mask_margin))
            })
            .and_then(|floor| floor.broadcast_to(&output_shape))
            .map_err(&fail)?;
        let mut output = floor.contiguous(stream).map_err(&fail)?;
        let mut validation = context.validation();
        output
            .scatter_along_axis(
                stream,
                2,
                &ids,
                &values,
                ScatterMode::Overwrite,
                Some(validation.status_for_update()),
            )
            .map_err(&fail)?;
        Self::from_array(output)
    }

    fn scaled_dot_product_attention(
        queries: &Self,
        keys: &Self,
        values: &Self,
        scale: f32,
        mask: AttentionMask<'_, Self>,
        context: &RocmContext,
    ) -> Result<Self, Error> {
        logical!(context; queries, keys, values);
        let mask_values = match mask {
            AttentionMask::Tensor(mask) => Some(mask.logical(context)?),
            _ => None,
        };
        let mask = match &mask_values {
            Some(values) => AttentionMask::Tensor(&**values),
            None => mask,
        };
        crate::attention::attention(
            queries,
            keys,
            values,
            scale,
            crate::attention::ScoreAdjustments {
                mask,
                sinks: None,
                softcap: None,
            },
            oi_kit_inference_nn::AttentionArithmetic::Fused,
            context,
        )
    }
}

fn rank3(tensor: &RocmTensor, what: &str) -> Result<[usize; 3], Error> {
    match tensor.array.shape() {
        &[a, b, c] => Ok([a, b, c]),
        shape => Err(invalid(format!("{what} must have rank 3, got {shape:?}"))),
    }
}
