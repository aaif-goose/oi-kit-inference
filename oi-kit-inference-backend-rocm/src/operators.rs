//! Affine projection, embedding and RMS normalization operators.
//!
//! A projection whose activation and weight differ in floating dtype under
//! native arithmetic computes in the promoted dtype of the two, as the
//! shared contract does. When the weight is the wider one the activation is
//! converted up to it (the same values as widening both); when the weight
//! is narrower, the product has the values of the weight widened to the
//! activation's dtype: rounding the activation to the weight's dtype would
//! round the activation and the product. One F32 row (a decode step)
//! reads an F16 or BF16 weight with unit `in` stride as stored, in the
//! matrix-vector kernel with the values of the widened weight (see
//! `saferocm`'s README); other products widen the weight per call, which
//! the context counts as an operand promotion. An explicit F32 compute
//! policy (`Compute`) requires F32 operands and projects a narrower
//! stored weight in the same way. Stored BF16 rows use the fixed FP32
//! reduction for unbiased dense projections and explicit row-major
//! affine arithmetic. Channel-major affine arithmetic is unsupported.
//!
//! Projections and embeddings declared over GGUF blocks hold the packed
//! blocks and run the packed kernels on them, as F32 weights (see
//! `quantized`); block formats without device kernels are refused while
//! loading. Projections declared over E4M3 block-FP8 weights hold the
//! E4M3 bytes and their scale companion and run the block-FP8 projection
//! (see `block_fp8`); block-FP8 embedding tables are refused.

use oi_kit_inference_checkpoint::LinearFormat;
use oi_kit_inference_core::performance::implementation;
use oi_kit_inference_nn::{
    operation_geometry::NormalizationGeometry, EmbeddingOperator, EmbeddingSpec, Error,
    LinearArithmetic, LinearOperator, LinearSpec, NormalizationConstructionSpec,
    NormalizationOperator, NormalizationReduction, NormalizationScale, Parameter, Parameterized,
    ProjectionInputObserver, Tensor, TensorElementType,
};
use saferocm::{
    array::{
        BlockFormat, PackedRowProjection, ReduceOrder, RmsNormParams, RmsNormScale, RowEpilogue,
        RowProjection, MAX_ROW_PROJECTIONS,
    },
    DType,
};

use crate::{
    error::{invalid, unsupported},
    quantized::{dequantized, packed_format, packed_projection, packed_rows, weight_blocks},
    tensor::{
        compute_dtype, element, native, promotion, reads_stored_weight, require_float, wrap,
        Encoding,
    },
    RocmContext, RocmTensor,
};

/// The rank of every parameter placeholder created before loading.
fn placeholder(shape: &[i32], context: &RocmContext) -> Result<RocmTensor, Error> {
    RocmTensor::placeholder(shape, context)
}

/// The slot of a `[rows, columns]` weight stored in `format`: dense,
/// loaded from GGUF blocks, or block-FP8. Other encodings are rejected.
fn matrix_slot(
    format: &oi_kit_inference_nn::LinearFormatSpec,
    rows: i32,
    columns: i32,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    let encoding = match format.encoding() {
        LinearFormat::E4M3BlockFp8(_) => Some(crate::block_fp8::encoding(format, rows)?),
        _ => weight_blocks(format, columns)?.map(Encoding::Gguf),
    };
    if rows <= 0 || columns <= 0 {
        return Err(invalid("invalid native matrix geometry"));
    }
    if format.arithmetic() == LinearArithmetic::StaticE4M3 {
        return placeholder(&[], context)?
            .cast_dtype(DType::U8, context)?
            .broadcast_to(&[rows, columns], context);
    }
    let slot = placeholder(&[rows, columns], context)?;
    Ok(match encoding {
        Some(encoding) => slot.with_encoding(encoding),
        None => slot,
    })
}

/// `input @ weightᵀ + bias` under native arithmetic, in the promoted
/// floating dtype of activation and weight (see the module documentation).
/// The result has that dtype, as for elementwise arithmetic.
pub(crate) fn native_projection(
    input: &RocmTensor,
    weight: &RocmTensor,
    bias: Option<&RocmTensor>,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    if weight.is_packed_blocks() {
        return packed_native(input, weight, bias, context);
    }
    if input.dtype() == DType::BF16 && weight.dtype() == DType::BF16 && bias.is_none() {
        return wrap(
            input
                .array()
                .bf16_row_affine(context.stream(), weight.array(), None),
            context,
            "bf16_row_affine",
        );
    }
    let (from, to) = (input.dtype(), weight.dtype());
    let Some(promoted) = promotion(from, to) else {
        return RocmTensor::linear(input, weight, bias, context);
    };
    if promoted == to {
        let input = input.cast_dtype(to, context)?;
        return RocmTensor::linear(&input, weight, bias, context);
    }
    RocmTensor::linear(input, weight, bias, context)
}

/// [`native_projection`] with a packed weight, whose values are F32. The
/// packed kernels take F32 activations, so an F64 activation, which would
/// promote the product to F64, is refused rather than narrowed.
fn packed_native(
    input: &RocmTensor,
    weight: &RocmTensor,
    bias: Option<&RocmTensor>,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    require_float(input, "packed projection")?;
    if promotion(input.dtype(), DType::F32) == Some(DType::F64) {
        return Err(unsupported(
            "packed GGUF projections take F32 or narrower activations, not F64",
        ));
    }
    packed_projection(input, weight, bias, context)
}

/// Affine projection with dense weights, weights loaded from GGUF blocks,
/// or block-FP8 weights with their scales.
#[derive(Clone, Debug, Parameterized)]
#[parameterized(tensor = "RocmTensor")]
pub struct RocmLinear {
    pub(crate) weight: Parameter<RocmTensor>,
    pub(crate) bias: Option<Parameter<RocmTensor>>,
    scales: Option<Parameter<RocmTensor>>,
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
        if arithmetic == LinearArithmetic::ChannelMajorAffine {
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
        let scales = matches!(spec.format.encoding(), LinearFormat::E4M3BlockFp8(_))
            .then(|| crate::block_fp8::scale_slot(&spec.format, spec.output, spec.input, context))
            .transpose()?;
        Ok(Self {
            weight: Parameter::new(spec.weight, weight),
            bias,
            scales,
            arithmetic,
        })
    }

    /// Only fuse exact, non-broadcast additions. A promoted result or a
    /// broadcast residual takes the ordinary elementwise operation.
    pub(crate) fn try_project_residual(
        &self,
        input: &RocmTensor,
        residual: &RocmTensor,
        context: &RocmContext,
    ) -> Result<Option<RocmTensor>, Error> {
        let Some((width, outer)) = residual.shape().split_last() else {
            return Ok(None);
        };
        if residual.dtype() != input.dtype()
            || self.weight.as_ref().shape().first() != Some(width)
            || input
                .shape()
                .split_last()
                .is_none_or(|(_, shape)| outer != shape)
        {
            return Ok(None);
        }
        let outputs = projected_rows(
            &[self],
            input,
            RowEpilogue::Residual(residual.array()),
            context,
        )?;
        if outputs.is_some() {
            implementation("rocm.residual_epilogue");
        }
        Ok(outputs.and_then(|mut values| values.pop()))
    }

    /// The F32 or explicit element the input is converted to, or `None` for
    /// native arithmetic.
    fn compute_element(&self) -> Option<TensorElementType> {
        match self.arithmetic {
            // A GGML block-dot request is a preference: the projection keeps
            // the native packed arithmetic, on unquantised activations.
            LinearArithmetic::Native
            | LinearArithmetic::GgmlBlockDot
            | LinearArithmetic::StaticE4M3
            | LinearArithmetic::Q8Blocks(_) => None,
            LinearArithmetic::Compute(element) => Some(element),
            LinearArithmetic::RowMajorAffine => Some(TensorElementType::F32),
            // Refused by `new`.
            LinearArithmetic::ChannelMajorAffine => None,
        }
    }
}

impl LinearOperator<RocmTensor> for RocmLinear {
    /// F32 for block-FP8 weights, whose values are F32.
    fn parameter_element_type(&self) -> Option<TensorElementType> {
        if self.scales.is_some() || self.arithmetic == LinearArithmetic::StaticE4M3 {
            return Some(TensorElementType::F32);
        }
        self.weight.as_ref().element_type()
    }

    fn set_compute_element(&mut self, element: Option<TensorElementType>) -> Result<(), Error> {
        if self.arithmetic == oi_kit_inference_nn::LinearArithmetic::StaticE4M3 {
            return if element.is_none()
                || element == Some(oi_kit_inference_nn::TensorElementType::F32)
            {
                Ok(())
            } else {
                Err(Error::backend("static E4M3 requires FP32 accumulation"))
            };
        }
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

    fn forward_shared<const N: usize>(
        projections: [&mut Self; N],
        input: &RocmTensor,
        context: &RocmContext,
    ) -> Result<[RocmTensor; N], Error> {
        let shared: [&Self; N] = projections.each_ref().map(|p| &**p);
        if (2..=MAX_ROW_PROJECTIONS).contains(&N) {
            if let Some(outputs) = projected_rows(&shared, input, RowEpilogue::Plain, context)? {
                return outputs
                    .try_into()
                    .map_err(|_| invalid("missing shared projection"));
            }
        }
        // The launch limit applies to each group, not the entire request.
        // Four projections can, for example, form two packed and two dense rows.
        if N >= 3
            && context
                .projection_gemm(input.dtype())
                .takes_row(input.array())
        {
            let packed = shared.map(|p| p.weight.as_ref().is_packed());
            if packed.contains(&true) && packed.contains(&false) {
                let mut outputs = [const { None }; N];
                for class in [true, false] {
                    let members: Vec<_> = (0..N).filter(|&i| packed[i] == class).collect();
                    if !(2..=MAX_ROW_PROJECTIONS).contains(&members.len()) {
                        continue;
                    }
                    let group: Vec<_> = members.iter().map(|&i| shared[i]).collect();
                    if let Some(results) =
                        projected_rows(&group, input, RowEpilogue::Plain, context)?
                    {
                        for (i, result) in members.into_iter().zip(results) {
                            outputs[i] = Some(result);
                        }
                    }
                }
                for (slot, projection) in outputs.iter_mut().zip(projections) {
                    if slot.is_none() {
                        implementation("rocm.independent_projections");
                        *slot = Some(projection.forward(input, context)?);
                    }
                }
                return Ok(outputs.map(|slot| slot.expect("one output per projection")));
            }
        }
        implementation("rocm.independent_projections");
        oi_kit_inference_nn::project_independently(projections, input, context)
    }

    fn forward_with_input_observer(
        &mut self,
        input: &RocmTensor,
        context: &RocmContext,
        observer: Option<&mut dyn ProjectionInputObserver<RocmTensor>>,
    ) -> Result<RocmTensor, Error> {
        let weight = self.weight.as_ref();
        let bias = self.bias.as_ref().map(Parameter::as_ref);
        if self.arithmetic == LinearArithmetic::RowMajorAffine
            && !weight.is_packed()
            && input.dtype() == DType::BF16
            && weight.dtype() == DType::BF16
            && bias.is_none_or(|b| b.dtype() == DType::BF16)
        {
            if let Some(observer) = observer {
                observer.observe(&input.cast_dtype(DType::F32, context)?)?;
            }
            return wrap(
                input.array().bf16_row_affine(
                    context.stream(),
                    weight.array(),
                    bias.map(RocmTensor::array),
                ),
                context,
                "bf16_row_affine",
            );
        }
        let compute_element = self.compute_element();
        let compute = compute_element
            .map(|element| input.cast_float(element, context))
            .transpose()?;
        let source = compute.as_ref().unwrap_or(input);
        if let Some(scales) = &self.scales {
            implementation("rocm.block_fp8");
            let output = crate::block_fp8::project(
                source,
                self.arithmetic,
                weight,
                scales.as_ref(),
                bias,
                observer,
                context,
            )?;
            return if compute_element.is_some() {
                output.cast_dtype(input.dtype(), context)
            } else {
                Ok(output)
            };
        }
        if let Some(observer) = observer {
            observer.observe(source)?;
        }
        if self.arithmetic == LinearArithmetic::StaticE4M3 {
            let table: [f32; 256] =
                std::array::from_fn(|i| oi_kit_inference_checkpoint::fp8::decode_e4m3(i as u8));
            let decoded = RocmTensor::from_f32_slice(&table, &[256], context)?
                .take_axis(weight, 0, context)?;
            let y = oi_kit_inference_nn::block_fp8::project_blocks(source, &decoded, context)?;
            return match bias {
                Some(bias) => y.add(bias, context),
                None => Ok(y),
            };
        }
        let output = match compute_element {
            Some(_) if weight.is_packed_blocks() => {
                if source.dtype() != DType::F32 {
                    return Err(unsupported("packed GGUF projections compute in F32 only"));
                }
                packed_projection(source, weight, bias, context)?
            }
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

/// `projections` of one input row in one launch through
/// [`saferocm::Gemm::linear_rows`], followed by `epilogue`, or `None` when
/// a projection is outside that kernel's class. Inside it (one input row,
/// dense weights and biases of the input's float dtype, or F16 or BF16
/// weights of one dtype read as stored with an F32 row, native arithmetic)
/// the native projection is exactly `Gemm::linear` on the
/// stored operands, whose values `linear_rows` reproduces bit for bit, so
/// each result equals the separate projection (and its epilogue) for
/// finite values; NaN results stay NaN. Packed weights take
/// [`packed_rows_projected`] instead.
pub(crate) fn projected_rows(
    projections: &[&RocmLinear],
    input: &RocmTensor,
    epilogue: RowEpilogue<'_>,
    context: &RocmContext,
) -> Result<Option<Vec<RocmTensor>>, Error> {
    let dtype = input.dtype();
    let gemm = context.projection_gemm(dtype);
    if !gemm.takes_row(input.array()) {
        return Ok(None);
    }
    // A gate and its companion share indexing inside the fused fold.
    // Different views or bias presence are valid independent projections.
    if let ([gate, up], RowEpilogue::Gated(_)) = (projections, epilogue) {
        let (g, u) = (gate.weight.as_ref().array(), up.weight.as_ref().array());
        if g.shape() != u.shape()
            || g.strides() != u.strides()
            || gate.bias.is_some() != up.bias.is_some()
        {
            return Ok(None);
        }
    }
    for projection in projections {
        if projection.scales.is_some()
            || !matches!(
                projection.arithmetic,
                LinearArithmetic::Native | LinearArithmetic::GgmlBlockDot
            )
            || !matches!(projection.weight.as_ref().shape(), [rows, cols] if *rows > 0 && Some(cols) == input.shape().last())
        {
            return Ok(None);
        }
    }
    let weight_dtype = projections
        .first()
        .map_or(dtype, |projection| projection.weight.as_ref().dtype());
    let in_class = |projection: &&RocmLinear| {
        let weight = projection.weight.as_ref();
        !weight.is_packed()
            && weight.dtype() == weight_dtype
            && (weight_dtype == dtype
                || reads_stored_weight(input.array(), weight.array(), context))
            && projection
                .bias
                .as_ref()
                .is_none_or(|bias| bias.as_ref().dtype() == dtype)
    };
    if !projections.iter().all(in_class) {
        return packed_rows_projected(projections, input, epilogue, context);
    }
    let rows: Vec<RowProjection<'_>> = projections
        .iter()
        .map(|projection| RowProjection {
            weight: projection.weight.as_ref().array(),
            bias: projection.bias.as_ref().map(|bias| bias.as_ref().array()),
        })
        .collect();
    let outputs = gemm
        .linear_rows(context.stream(), input.array(), &rows, epilogue)
        .map_err(native(context, "linear_rows"))?;
    implementation("rocm.dense_rows");
    outputs
        .into_iter()
        .map(|output| wrap(Ok(output), context, "linear_rows"))
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

/// [`projected_rows`] for packed weights through
/// [`saferocm::Gemm::packed_linear_rows`]: an F32 input row, packed
/// weights under native arithmetic and F32 biases, the product's values
/// being exactly those of [`packed_projection`]. Plain projections of
/// several formats run one launch per format; an epilogue needs one
/// format. `None` outside that class.
fn packed_rows_projected(
    projections: &[&RocmLinear],
    input: &RocmTensor,
    epilogue: RowEpilogue<'_>,
    context: &RocmContext,
) -> Result<Option<Vec<RocmTensor>>, Error> {
    let in_class = |projection: &&RocmLinear| {
        let weight = projection.weight.as_ref();
        weight.is_packed_blocks()
            && weight.array().layout().offset().is_multiple_of(2)
            && weight.array().strides()[0] % 2 == 0
            && projection
                .bias
                .as_ref()
                .is_none_or(|bias| bias.as_ref().dtype() == DType::F32)
    };
    if input.dtype() != DType::F32 || !projections.iter().all(in_class) {
        return Ok(None);
    }
    let formats = projections
        .iter()
        .map(|projection| packed_format(projection.weight.as_ref()))
        .collect::<Result<Vec<_>, _>>()?;
    let mut groups: Vec<(BlockFormat, Vec<usize>)> = Vec::new();
    for (index, &format) in formats.iter().enumerate() {
        match groups.iter_mut().find(|(group, _)| *group == format) {
            Some((_, members)) => members.push(index),
            None => groups.push((format, vec![index])),
        }
    }
    if groups.len() > 1 && !matches!(epilogue, RowEpilogue::Plain) {
        return Ok(None);
    }
    let mut outputs: Vec<Option<RocmTensor>> = vec![None; projections.len()];
    for (format, members) in groups {
        let matrices: Vec<PackedRowProjection<'_>> = members
            .iter()
            .map(|&index| PackedRowProjection {
                blocks: projections[index].weight.as_ref().array(),
                bias: projections[index]
                    .bias
                    .as_ref()
                    .map(|bias| bias.as_ref().array()),
            })
            .collect();
        let results = context
            .gemm()
            .packed_linear_rows(context.stream(), input.array(), format, &matrices, epilogue)
            .map_err(native(context, "packed_linear_rows"))?;
        implementation("rocm.packed_rows");
        for (&index, result) in members.iter().zip(results) {
            outputs[index] = Some(wrap(Ok(result), context, "packed_linear_rows")?);
        }
    }
    Ok(Some(outputs.into_iter().flatten().collect()))
}

/// Vocabulary embedding and tied readout with a dense weight or a weight
/// loaded from GGUF blocks.
#[derive(Clone, Debug, Parameterized)]
#[parameterized(tensor = "RocmTensor")]
pub struct RocmEmbedding {
    #[parameter(skip)]
    f32_lookup: bool,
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
        if let LinearFormat::E4M3BlockFp8(_) = spec.format.encoding() {
            return Err(unsupported(
                "the ROCm backend does not load block-FP8 embedding tables",
            ));
        }
        Ok(Self {
            f32_lookup: spec.f32_lookup,
            weight: Parameter::new(
                spec.weight,
                matrix_slot(&spec.format, spec.vocabulary, spec.dimensions, context)?,
            ),
        })
    }
}

impl EmbeddingOperator<RocmTensor> for RocmEmbedding {
    fn output_element_type(&self) -> Option<TensorElementType> {
        if self.f32_lookup {
            Some(TensorElementType::F32)
        } else {
            self.weight.as_ref().element_type()
        }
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
        if weight.is_packed() {
            // No packed kernel reads the matrix by columns; this rare path
            // decodes it into a transient F32 array.
            let coefficients = coefficients.cast_float(TensorElementType::F32, context)?;
            return RocmTensor::matmul(&coefficients, &dequantized(weight, context)?, context);
        }
        let coefficients = coefficients.cast_float(element(weight.dtype()), context)?;
        RocmTensor::matmul(&coefficients, weight, context)
    }

    fn forward(&mut self, input: &RocmTensor, context: &RocmContext) -> Result<RocmTensor, Error> {
        let weight = self.weight.as_ref();
        if weight.is_packed() {
            return packed_rows(weight, input, context);
        }
        // Promote the gathered rows only. The tied projection shares the
        // stored table and promotes its operands under native arithmetic.
        let rows = weight.take_axis(input, 0, context)?;
        if self.f32_lookup {
            rows.cast_dtype(DType::F32, context)
        } else {
            Ok(rows)
        }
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
/// groups of features, with optional residual addition in the same launch.
pub(crate) fn rms(
    input: &RocmTensor,
    branch: Option<&RocmTensor>,
    gain: Gain<'_>,
    groups: Option<i32>,
    epsilon: f32,
    context: &RocmContext,
) -> Result<(RocmTensor, Option<RocmTensor>), Error> {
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
    // An F64 weight of a narrower input is converted first, to the dtype
    // the scale is applied in.
    let converted = |weight: &RocmTensor, to: DType| {
        if weight.dtype() == DType::F64 && dtype != DType::F64 {
            weight.cast_dtype(to, context)
        } else {
            Ok(weight.clone())
        }
    };
    let weight = match gain {
        Gain::Unit => None,
        Gain::Rounded(weight) => Some(converted(weight, dtype)?),
        Gain::Float(weight, _) => Some(converted(weight, compute_dtype(dtype))?),
    };
    let scale = match (gain, &weight) {
        (Gain::Rounded(_), Some(weight)) => RmsNormScale::Rounded(weight.array()),
        (Gain::Float(_, offset), Some(weight)) => RmsNormScale::Float {
            weight: weight.array(),
            offset,
        },
        _ => RmsNormScale::Unit,
    };
    let (normalized, sum) = input
        .array()
        .rms_norm(
            context.stream(),
            branch.map(RocmTensor::array),
            scale,
            &RmsNormParams {
                epsilon,
                groups: groups as usize,
                order: ReduceOrder::Auto,
            },
        )
        .map_err(native(context, "rms_norm"))?;
    Ok((
        RocmTensor::from_array(normalized)?,
        sum.map(RocmTensor::from_array).transpose()?,
    ))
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

    fn gain(&self) -> Gain<'_> {
        match &self.weight {
            None => Gain::Unit,
            Some(weight) if self.offset.is_none() && self.groups.is_none() => {
                Gain::Rounded(weight.as_ref())
            }
            Some(weight) => Gain::Float(weight.as_ref(), self.offset.unwrap_or(0.0)),
        }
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
        Ok(rms(input, None, self.gain(), self.groups, self.epsilon, context)?.0)
    }

    fn forward_residual(
        &mut self,
        residual: &RocmTensor,
        branch: &RocmTensor,
        context: &RocmContext,
    ) -> Result<(RocmTensor, RocmTensor), Error> {
        if self.reduction != NormalizationReduction::EightLaneInputPrecision
            && residual.dtype().is_float()
            && residual.dtype() == branch.dtype()
            && residual.shape() == branch.shape()
            && residual.shape().last() == Some(&self.width)
            && branch.array().is_contiguous()
        {
            implementation("rocm.residual_rms");
            let (normalized, sum) = rms(
                residual,
                Some(branch),
                self.gain(),
                self.groups,
                self.epsilon,
                context,
            )?;
            return Ok((sum.expect("RMS with a branch produces the sum"), normalized));
        }
        implementation("rocm.separate_residual_rms");
        let sum = residual.add(branch, context)?;
        let normalized = self.forward(&sum, context)?;
        Ok((sum, normalized))
    }
}
