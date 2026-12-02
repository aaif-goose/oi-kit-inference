//! Affine projection, embedding and RMS normalization operators.
//!
//! Parameters are never widened per call. A projection whose activation and
//! weight differ in floating dtype under native arithmetic converts the
//! activation instead: up to the weight's dtype when the weight is the wider
//! one (the same values as widening both), otherwise to the weight's dtype,
//! so the product runs on the stored weight with F32 accumulation and only
//! the activation is rounded; the result is then converted to the promoted
//! dtype of the two. Explicit F32 compute
//! policies (`Compute`, `RowMajorAffine`, `ChannelMajorAffine`) require F32
//! operands; with a narrower stored weight they widen it per call, which
//! the context counts as an operand promotion.
//!
//! Projections and embeddings declared over GGUF blocks hold the F32 weight
//! decoded at load (see `quantized`) and run the dense path on it.

use oi_kit_inference_nn::{
    operation_geometry::NormalizationGeometry, EmbeddingOperator, EmbeddingSpec, Error,
    LinearArithmetic, LinearOperator, LinearSpec, NormalizationConstructionSpec,
    NormalizationOperator, NormalizationReduction, NormalizationScale, Parameter, Parameterized,
    ProjectionInputObserver, Tensor, TensorElementType,
};
use saferocm::{
    array::{ReduceOp, ReduceOrder},
    BinaryOp, Scalar, UnaryOp,
};

use crate::{
    error::{invalid, unsupported},
    quantized::weight_blocks,
    tensor::{compute_dtype, element, native, promotion, require_float, wrap},
    RocmContext, RocmTensor,
};

/// The rank of every parameter placeholder created before loading.
fn placeholder(shape: &[i32], context: &RocmContext) -> Result<RocmTensor, Error> {
    RocmTensor::placeholder(shape, context)
}

/// The slot of a `[rows, columns]` weight stored in `format`: dense, or
/// decoded from GGUF blocks at load. Other encodings are rejected.
fn matrix_slot(
    format: &oi_kit_inference_nn::LinearFormatSpec,
    rows: i32,
    columns: i32,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    let blocks = weight_blocks(format, columns)?;
    if rows <= 0 || columns <= 0 {
        return Err(invalid("invalid native matrix geometry"));
    }
    let slot = placeholder(&[rows, columns], context)?;
    Ok(match blocks {
        Some(format) => slot.with_blocks(format),
        None => slot,
    })
}

/// `input @ weightᵀ + bias` under native arithmetic, converting only the
/// activation when its floating dtype differs from the weight's (see the
/// module documentation). The result has the promoted dtype of the two, as
/// for elementwise arithmetic.
pub(crate) fn native_projection(
    input: &RocmTensor,
    weight: &RocmTensor,
    bias: Option<&RocmTensor>,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    let (from, to) = (input.dtype(), weight.dtype());
    let Some(promoted) = promotion(from, to) else {
        return RocmTensor::linear(input, weight, bias, context);
    };
    if promoted == to {
        let input = input.cast_dtype(to, context)?;
        return RocmTensor::linear(&input, weight, bias, context);
    }
    let rounded = input.cast_dtype(to, context)?;
    let product =
        RocmTensor::linear(&rounded, weight, None, context)?.cast_dtype(promoted, context)?;
    match bias {
        Some(bias) => product.add(bias, context),
        None => Ok(product),
    }
}

/// Affine projection with dense weights or weights decoded from GGUF blocks.
#[derive(Clone, Debug, Parameterized)]
#[parameterized(tensor = "RocmTensor")]
pub struct RocmLinear {
    pub(crate) weight: Parameter<RocmTensor>,
    pub(crate) bias: Option<Parameter<RocmTensor>>,
    #[parameter(skip)]
    arithmetic: LinearArithmetic,
}

impl RocmLinear {
    pub(crate) fn new(spec: LinearSpec, context: &RocmContext) -> Result<Self, Error> {
        let weight = matrix_slot(&spec.format, spec.output, spec.input, context)?;
        let arithmetic = spec.format.arithmetic();
        if arithmetic.q8_reduction().is_some() {
            return Err(unsupported(
                "the ROCm backend does not execute Q8 block projections",
            ));
        }
        if matches!(
            arithmetic,
            LinearArithmetic::RowMajorAffine | LinearArithmetic::ChannelMajorAffine
        ) {
            return Err(unsupported(format!(
                "the ROCm backend does not execute the {arithmetic:?} reduction"
            )));
        }
        let bias = spec
            .bias
            .map(|specification| {
                placeholder(&[spec.output], context)
                    .map(|value| Parameter::new(specification, value))
            })
            .transpose()?;
        Ok(Self {
            weight: Parameter::new(spec.weight, weight),
            bias,
            arithmetic,
        })
    }

    /// The F32 or explicit element the input is converted to, or `None` for
    /// native arithmetic.
    fn compute_element(&self) -> Option<TensorElementType> {
        match self.arithmetic {
            // A GGML block-dot request is a preference: the projection keeps
            // the native packed arithmetic, on unquantised activations.
            LinearArithmetic::Native
            | LinearArithmetic::GgmlBlockDot
            | LinearArithmetic::Q8Blocks(_) => None,
            LinearArithmetic::Compute(element) => Some(element),
            // Refused by `new`.
            LinearArithmetic::RowMajorAffine | LinearArithmetic::ChannelMajorAffine => None,
        }
    }
}

impl LinearOperator<RocmTensor> for RocmLinear {
    fn parameter_element_type(&self) -> Option<TensorElementType> {
        self.weight.as_ref().element_type()
    }

    fn set_compute_element(&mut self, element: Option<TensorElementType>) -> Result<(), Error> {
        self.arithmetic = oi_kit_inference_nn::LinearFormatSpec::unscaled(
            oi_kit_inference_checkpoint::LinearFormat::Dense,
        )?
        .with_compute_element(element)?
        .arithmetic();
        Ok(())
    }

    fn forward(&mut self, input: &RocmTensor, context: &RocmContext) -> Result<RocmTensor, Error> {
        self.forward_with_input_observer(input, context, None)
    }

    fn forward_with_input_observer(
        &mut self,
        input: &RocmTensor,
        context: &RocmContext,
        observer: Option<&mut dyn ProjectionInputObserver<RocmTensor>>,
    ) -> Result<RocmTensor, Error> {
        let compute_element = self.compute_element();
        let compute = compute_element
            .map(|element| input.cast_float(element, context))
            .transpose()?;
        let source = compute.as_ref().unwrap_or(input);
        if let Some(observer) = observer {
            observer.observe(source)?;
        }
        let weight = self.weight.as_ref();
        let bias = self.bias.as_ref().map(Parameter::as_ref);
        let output = match compute_element {
            Some(_) => RocmTensor::linear(source, weight, bias, context)?,
            None => native_projection(source, weight, bias, context)?,
        };
        if compute_element.is_some() {
            output.cast_dtype(input.dtype(), context)
        } else {
            Ok(output)
        }
    }
}

/// Vocabulary embedding and tied readout with a dense weight or a weight
/// decoded from GGUF blocks.
#[derive(Clone, Debug, Parameterized)]
#[parameterized(tensor = "RocmTensor")]
pub struct RocmEmbedding {
    weight: Parameter<RocmTensor>,
}

impl RocmEmbedding {
    pub(crate) fn new(spec: EmbeddingSpec, context: &RocmContext) -> Result<Self, Error> {
        if !matches!(
            spec.format.arithmetic(),
            LinearArithmetic::Native | LinearArithmetic::GgmlBlockDot
        ) {
            return Err(invalid("embedding requires native projection arithmetic"));
        }
        Ok(Self {
            weight: Parameter::new(
                spec.weight,
                matrix_slot(&spec.format, spec.vocabulary, spec.dimensions, context)?,
            ),
        })
    }
}

impl EmbeddingOperator<RocmTensor> for RocmEmbedding {
    fn output_element_type(&self) -> Option<TensorElementType> {
        self.weight.as_ref().element_type()
    }

    fn weighted_sum(
        &mut self,
        coefficients: &RocmTensor,
        context: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        let weight = self.weight.as_ref();
        let vocabulary = weight.dim(0);
        if coefficients.shape().last() != Some(&vocabulary) || vocabulary <= 0 {
            return Err(invalid(
                "weighted embedding requires a complete vocabulary axis",
            ));
        }
        let coefficients = coefficients.cast_float(element(weight.dtype()), context)?;
        RocmTensor::matmul(&coefficients, weight, context)
    }

    fn forward(&mut self, input: &RocmTensor, context: &RocmContext) -> Result<RocmTensor, Error> {
        self.weight.as_ref().take_axis(input, 0, context)
    }

    fn as_linear(
        &mut self,
        input: &RocmTensor,
        context: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        native_projection(input, self.weight.as_ref(), None, context)
    }
}

/// How an RMS-normalized row is scaled.
#[derive(Clone, Copy)]
pub(crate) enum Gain<'a> {
    /// No scale; the normalized F32 value is rounded once.
    Unit,
    /// The normalized value is rounded to the input dtype, then multiplied
    /// by the weight in that dtype with one more rounding.
    Rounded(&'a RocmTensor),
    /// `normalized * (weight + offset)` in F32, rounded once.
    Float(&'a RocmTensor, f32),
}

/// RMS normalization over the last axis, optionally in `groups` independent
/// groups of features, with the F32 mean of squares accumulated in `order`.
pub(crate) fn rms(
    input: &RocmTensor,
    gain: Gain<'_>,
    groups: Option<i32>,
    epsilon: f32,
    order: ReduceOrder,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    let width = NormalizationGeometry::new(input.shape(), epsilon)?.width();
    require_float(input, "RMS normalization")?;
    if let Gain::Rounded(weight) | Gain::Float(weight, _) = gain {
        if weight.shape() != [width] || !weight.dtype().is_float() {
            return Err(invalid("RMS scale width differs from input"));
        }
    }
    let groups = groups.unwrap_or(1);
    if groups <= 0 || width % groups != 0 {
        return Err(invalid("RMS groups must divide the feature axis"));
    }
    let dtype = input.dtype();
    let compute = compute_dtype(dtype);
    let stream = context.stream();
    let fail = native(context, "rms_norm");
    let wide = input.cast_dtype(compute, context)?;
    let rank = input.rank();
    let mut grouped_shape = input.shape().to_vec();
    grouped_shape[rank - 1] = groups;
    grouped_shape.push(width / groups);
    let grouped = if groups == 1 {
        wide.clone()
    } else {
        wide.reshape(&grouped_shape, context)?
    };
    let last = grouped.rank() - 1;
    let normalized = grouped
        .array()
        .reduce_ordered(stream, ReduceOp::MeanSquare, &[last], true, order)
        .and_then(|mean| mean.binary_scalar(stream, BinaryOp::Add, Scalar::from(epsilon)))
        .and_then(|shifted| shifted.unary(stream, UnaryOp::Rsqrt))
        .and_then(|inverse| grouped.array().binary(stream, BinaryOp::Mul, &inverse))
        .and_then(|normalized| normalized.reshape(wide.array().shape()))
        .map_err(&fail)?;
    match gain {
        Gain::Unit => wrap(normalized.cast(stream, dtype), context, "rms_norm"),
        Gain::Rounded(weight) => {
            let rounded = normalized.cast(stream, dtype).map_err(&fail)?;
            let weight = weight.cast_dtype(dtype, context)?;
            wrap(
                rounded.binary(stream, BinaryOp::Mul, weight.array()),
                context,
                "rms_norm",
            )
        }
        Gain::Float(weight, offset) => {
            let mut scale = weight.cast_dtype(compute, context)?.array().clone();
            if offset != 0.0 {
                scale = scale
                    .binary_scalar(stream, BinaryOp::Add, Scalar::from(offset))
                    .map_err(&fail)?;
            }
            wrap(
                normalized
                    .binary(stream, BinaryOp::Mul, &scale)
                    .and_then(|scaled| scaled.cast(stream, dtype)),
                context,
                "rms_norm",
            )
        }
    }
}

/// RMS normalization of `EightLaneInputPrecision`: the neutral eight-lane
/// cascade of squares, the normalized value rounded to the input dtype and
/// multiplied by the weight in that dtype. Its validated construction has
/// no groups and no offset.
fn eight_lane_rms(
    input: &RocmTensor,
    weight: Option<&RocmTensor>,
    epsilon: f32,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    let width = NormalizationGeometry::new(input.shape(), epsilon)?.width();
    require_float(input, "RMS normalization")?;
    let weight = weight
        .map(|weight| {
            if weight.shape() != [width] || !weight.dtype().is_float() {
                return Err(invalid("RMS scale width differs from input"));
            }
            // An F64 weight of a narrower input is converted to the input
            // dtype, which the weight is applied in.
            if weight.dtype() == saferocm::DType::F64 && input.dtype() != saferocm::DType::F64 {
                weight.cast_dtype(input.dtype(), context)
            } else {
                Ok(weight.clone())
            }
        })
        .transpose()?;
    wrap(
        input.array().rms_norm_cascaded(
            context.stream(),
            weight.as_ref().map(RocmTensor::array),
            epsilon,
        ),
        context,
        "rms_norm_cascaded",
    )
}

/// RMS normalization with a learned, learned-offset, or unit scale.
///
/// The F32 mean of squares runs on the device. `EightLaneInputPrecision`
/// sums the squares in the neutral eight-lane cascade
/// (`saferocm`'s `Array::rms_norm_cascaded`), so its results equal the
/// neutral reference bit for bit. The channel-major and cascaded
/// reductions are refused at construction.
#[derive(Clone, Debug, Parameterized)]
#[parameterized(tensor = "RocmTensor")]
pub struct RocmNormalization {
    weight: Option<Parameter<RocmTensor>>,
    #[parameter(skip)]
    offset: Option<f32>,
    #[parameter(skip)]
    width: i32,
    #[parameter(skip)]
    groups: Option<i32>,
    #[parameter(skip)]
    epsilon: f32,
    #[parameter(skip)]
    reduction: NormalizationReduction,
}

impl RocmNormalization {
    pub(crate) fn new(
        spec: NormalizationConstructionSpec,
        context: &RocmContext,
    ) -> Result<Self, Error> {
        spec.validate()?;
        if matches!(
            spec.reduction,
            NormalizationReduction::ChannelMajor { .. } | NormalizationReduction::Cascaded
        ) {
            return Err(unsupported(format!(
                "the ROCm backend does not execute the {:?} RMS reduction",
                spec.reduction
            )));
        }
        let (weight, offset) = match spec.scale {
            NormalizationScale::Learned(weight) => (Some(weight), None),
            NormalizationScale::LearnedOffset { weight, offset } => (Some(weight), Some(offset)),
            NormalizationScale::Unit => (None, None),
        };
        let weight = weight
            .map(|specification| {
                placeholder(&[spec.dimensions], context)
                    .map(|value| Parameter::new(specification, value))
            })
            .transpose()?;
        Ok(Self {
            weight,
            offset,
            width: spec.dimensions,
            groups: spec.groups,
            epsilon: spec.epsilon,
            reduction: spec.reduction,
        })
    }
}

impl NormalizationOperator<RocmTensor> for RocmNormalization {
    fn forward(&mut self, input: &RocmTensor, context: &RocmContext) -> Result<RocmTensor, Error> {
        let geometry = NormalizationGeometry::new(input.shape(), self.epsilon)?;
        if geometry.width() != self.width {
            return Err(invalid("input width differs from RMS normalization width"));
        }
        if self.reduction == NormalizationReduction::EightLaneInputPrecision {
            return eight_lane_rms(
                input,
                self.weight.as_ref().map(Parameter::as_ref),
                self.epsilon,
                context,
            );
        }
        // `new` refuses the channel-major and cascaded reductions.
        let gain = match &self.weight {
            None => Gain::Unit,
            Some(weight) if self.offset.is_none() && self.groups.is_none() => {
                Gain::Rounded(weight.as_ref())
            }
            Some(weight) => Gain::Float(weight.as_ref(), self.offset.unwrap_or(0.0)),
        };
        rms(
            input,
            gain,
            self.groups,
            self.epsilon,
            ReduceOrder::Auto,
            context,
        )
    }
}
