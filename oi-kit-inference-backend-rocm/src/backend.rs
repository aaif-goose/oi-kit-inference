//! The neutral neural operator and submission contracts on ROCm.

use std::convert::Infallible;

use oi_kit_inference_core::{performance::implementation, SubmissionBackend};
use oi_kit_inference_nn::{
    AttentionMask, AttentionRequest, EmbeddingSpec, Error, GatedProductActivation,
    GatedProductPolicy, LinearOperator, LinearSpec, NeuralBackend, NeuralOperatorCapabilities,
    NormalizationConstructionSpec, NormalizationOperator, PreparedRotarySpec,
    ProjectionInputObserver, RowParallelProjection, Tensor,
};
use saferocm::{
    array::{GateActivation, GatedParams, ReduceOrder, RowEpilogue},
    BinaryOp, DType, Scalar, UnaryOp,
};

use crate::{
    attention::{self, ScoreAdjustments},
    error::invalid,
    operators::{native_projection, projected_rows, rms, Gain},
    tensor::{native, require_float, wrap},
    RocmCompletion, RocmContext, RocmEmbedding, RocmLinear, RocmNormalization, RocmRotary,
    RocmTensor,
};

/// The ROCm implementation of the neutral neural operator and submission
/// contracts. Every operator enqueues on the context's stream and returns.
#[derive(Clone, Debug)]
pub struct RocmNeuralBackend;

impl RocmNeuralBackend {
    /// Optional operators with a device implementation (the multi-axis
    /// rotary tables and the FFTs are the contract's host fallbacks). The
    /// two ordered layer normalizations are not among them: the device runs
    /// them in a fixed lane order that agrees with the neutral equations
    /// within the accumulating tolerance, not bit for bit.
    pub const OPERATORS: NeuralOperatorCapabilities = NeuralOperatorCapabilities::GELU_APPROXIMATE
        .union(NeuralOperatorCapabilities::SEGMENTED_ATTENTION)
        .union(NeuralOperatorCapabilities::MULTI_AXIS_ROTARY_EMBEDDINGS)
        .union(NeuralOperatorCapabilities::ZEROS_LIKE)
        .union(NeuralOperatorCapabilities::LOGICAL_OR)
        .union(NeuralOperatorCapabilities::WHERE_CONDITION)
        .union(NeuralOperatorCapabilities::MASKED_SCATTER)
        .union(NeuralOperatorCapabilities::MASKED_OUTPUT_PROJECTION)
        .union(NeuralOperatorCapabilities::SIGMOID)
        .union(NeuralOperatorCapabilities::EXP)
        .union(NeuralOperatorCapabilities::OUTPUT_GATED_GROUP_RMS_NORM)
        .union(NeuralOperatorCapabilities::RMS_NORM_WITHOUT_WEIGHT)
        .union(NeuralOperatorCapabilities::UNLOADED_I32)
        .union(NeuralOperatorCapabilities::FROM_I32_SLICE)
        .union(NeuralOperatorCapabilities::TO_F32_VEC)
        .union(NeuralOperatorCapabilities::TO_I32_VEC)
        .union(NeuralOperatorCapabilities::FULL_F32)
        .union(NeuralOperatorCapabilities::FULL_I32)
        .union(NeuralOperatorCapabilities::TANH)
        .union(NeuralOperatorCapabilities::CLIP)
        .union(NeuralOperatorCapabilities::SOFTMAX_AXIS)
        .union(NeuralOperatorCapabilities::BROADCAST_TO)
        .union(NeuralOperatorCapabilities::ABS)
        .union(NeuralOperatorCapabilities::SIGN)
        .union(NeuralOperatorCapabilities::SQRT)
        .union(NeuralOperatorCapabilities::CAST_FLOAT)
        .union(NeuralOperatorCapabilities::CONV2D)
        .union(NeuralOperatorCapabilities::EQUAL_I32)
        .union(NeuralOperatorCapabilities::ATTENTION_SOFTCAP)
        .union(NeuralOperatorCapabilities::ATTENTION_SINKS)
        .union(NeuralOperatorCapabilities::RECURRENT_F32_ROTARY)
        .union(NeuralOperatorCapabilities::SOFTPLUS)
        .union(NeuralOperatorCapabilities::L2_NORMALIZE)
        .union(NeuralOperatorCapabilities::WEIGHTED_EMBEDDING)
        .union(NeuralOperatorCapabilities::SIN_COS)
        .union(NeuralOperatorCapabilities::HOST_RFFT)
        .union(NeuralOperatorCapabilities::RFFT)
        .union(NeuralOperatorCapabilities::IRFFT)
        .union(NeuralOperatorCapabilities::REQUIRE_FINITE)
        .union(NeuralOperatorCapabilities::GATED_GROUP_RMS_NORM)
        .union(NeuralOperatorCapabilities::GATED_DELTA_SCAN);
}

fn unary(input: &RocmTensor, op: UnaryOp, context: &RocmContext) -> Result<RocmTensor, Error> {
    let input = &*input.logical(context)?;
    require_float(input, "activation")?;
    wrap(
        input.array().unary(context.stream(), op),
        context,
        "activation",
    )
}

/// `input / sqrt(sum(input²) + epsilon)`, or with `floor`
/// `input / max(sqrt(sum(input²)), epsilon)`, over the last axis in the
/// compute dtype, in one launch; the sum of squares is accumulated as a
/// one-pass `Auto` reduction of the row accumulates it.
fn l2_normalize(
    input: &RocmTensor,
    epsilon: f32,
    floor: bool,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    let input = &*input.logical(context)?;
    oi_kit_inference_nn::operation_geometry::NormalizationGeometry::new(input.shape(), epsilon)?;
    require_float(input, "L2 normalization")?;
    wrap(
        input.array().l2_normalize(context.stream(), epsilon, floor),
        context,
        "l2_normalize",
    )
}

/// [`RocmNeuralBackend::causal_depthwise_convolution`] in one launch, or
/// `None` outside that kernel's class.
fn causal_conv_step(
    convolution: &oi_kit_inference_nn::CausalDepthwiseConvolution<RocmNeuralBackend>,
    input: &RocmTensor,
    history: Option<&RocmTensor>,
    context: &RocmContext,
) -> Result<Option<oi_kit_inference_nn::CausalDepthwiseConvolutionOutput<RocmTensor>>, Error> {
    let channels = convolution.channels();
    let dtype = input.dtype();
    let parameters = [
        Some(convolution.weight.as_ref()),
        convolution.bias.as_ref().map(|b| b.as_ref()),
    ];
    // With one channel conv1d uses GEMV, whose fused multiply-adds
    // differ from the separately rounded products of the direct kernel.
    if channels == 1
        || convolution.arithmetic() != oi_kit_inference_nn::ConvolutionArithmetic::Native
        || convolution.history_len() == 0
        || !saferocm::array::CAUSAL_CONV_DTYPES.contains(&dtype)
        || input.rank() != 3
        || input.shape()[0] <= 0
        || input.shape()[1] <= 0
        || input.shape()[1]
            .checked_add(convolution.history_len())
            .is_none()
        || input.shape()[2] != channels
        || input.is_packed()
        || history.is_some_and(|history| history.dtype() != dtype || history.is_packed())
        || parameters
            .iter()
            .flatten()
            .any(|parameter| parameter.dtype() != dtype || parameter.is_packed())
    {
        return Ok(None);
    }
    let input = input.logical(context)?;
    let history = history
        .map(|history| history.logical(context))
        .transpose()?;
    let weight = convolution.weight.as_ref().logical(context)?;
    let bias = convolution
        .bias
        .as_ref()
        .map(|bias| bias.as_ref().logical(context))
        .transpose()?;
    let taps = weight
        .array()
        .squeeze(1)
        .map_err(native(context, "causal_conv_step"))?;
    let (output, history) = saferocm::Array::causal_conv_step(
        context.stream(),
        &saferocm::array::CausalConvStep {
            input: input.array(),
            history: history.as_deref().map(RocmTensor::array),
            weight: &taps,
            bias: bias.as_deref().map(RocmTensor::array),
            dilation: convolution.dilation() as usize,
            silu: convolution.activation() == oi_kit_inference_nn::ConvolutionActivation::Silu,
        },
    )
    .map_err(native(context, "causal_conv_step"))?;
    Ok(Some(
        oi_kit_inference_nn::CausalDepthwiseConvolutionOutput {
            output: RocmTensor::from_array(output)?,
            history: Some(RocmTensor::from_array(history)?),
        },
    ))
}

/// The output-gated grouped RMS normalization in one launch, where it
/// equals the composition of `output_gated_group_rms_norm`: an F32, F16 or
/// BF16 input whose normalization is not rounded to a narrower dtype
/// before the gain (Float32 arithmetic, or an F32 input), and a weight and
/// gate of one of those dtypes. `None` otherwise.
#[allow(clippy::too_many_arguments)]
fn fused_output_gated_norm(
    input: &RocmTensor,
    gate: &RocmTensor,
    weight: &RocmTensor,
    groups: i32,
    epsilon: f32,
    activation: oi_kit_inference_nn::OutputGateActivation,
    arithmetic: oi_kit_inference_nn::OutputGatedNormArithmetic,
    context: &RocmContext,
) -> Result<Option<RocmTensor>, Error> {
    let narrow = |dtype: DType| matches!(dtype, DType::F32 | DType::F16 | DType::BF16);
    let rounded =
        arithmetic == oi_kit_inference_nn::OutputGatedNormArithmetic::RoundedNormalization;
    if !narrow(input.dtype())
        || (rounded && input.dtype() != DType::F32)
        || !narrow(weight.dtype())
        || !narrow(gate.dtype())
        || input.is_packed()
        || weight.is_packed()
        || gate.is_packed()
    {
        return Ok(None);
    }
    let stream = context.stream();
    let fail = native(context, "output_gated_group_rms_norm");
    // Widening to F32 is exact, so a weight and gate of different dtypes
    // meet in F32, as the composition computes them.
    let common = if weight.dtype() == gate.dtype() {
        weight.dtype()
    } else {
        DType::F32
    };
    let weight = weight.cast_dtype(common, context)?;
    let gate = gate.cast_dtype(common, context)?;
    let gate = if gate.array().is_contiguous() {
        gate.array().clone()
    } else {
        gate.array().contiguous(stream).map_err(&fail)?
    };
    let activation = match activation {
        oi_kit_inference_nn::OutputGateActivation::Silu => saferocm::array::NormGate::Silu,
        oi_kit_inference_nn::OutputGateActivation::Sigmoid => saferocm::array::NormGate::Sigmoid,
    };
    wrap(
        input.array().rms_norm_gated(
            stream,
            weight.array(),
            &gate,
            activation,
            &saferocm::array::RmsNormParams {
                epsilon,
                groups: groups as usize,
                order: ReduceOrder::Auto,
            },
        ),
        context,
        "output_gated_group_rms_norm",
    )
    .map(Some)
}

fn grouped_geometry(
    input: &RocmTensor,
    gate: &RocmTensor,
    weight: &RocmTensor,
    groups: i32,
    epsilon: f32,
) -> Result<(), Error> {
    let geometry = oi_kit_inference_nn::operation_geometry::GroupedNormalizationGeometry::new(
        input.shape(),
        gate.shape(),
        groups,
        epsilon,
    )?;
    if weight.shape() != [geometry.width()] {
        return Err(invalid("grouped RMS scale width differs from input"));
    }
    Ok(())
}

fn gated_product(
    gate: &RocmTensor,
    up: &RocmTensor,
    policy: GatedProductPolicy,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    policy.validate()?;
    let (gate, up) = (&*gate.logical(context)?, &*up.logical(context)?);
    if policy.softcaps().is_some() {
        return policy.apply_softcapped::<RocmNeuralBackend>(gate, up, context);
    }
    require_float(gate, "gated product")?;
    require_float(up, "gated product")?;
    if gate.dtype() != up.dtype() {
        return promoted_gated_product(gate, up, policy, context);
    }
    wrap(
        gate.array()
            .gated_product(context.stream(), up.array(), &gated_params(policy)?),
        context,
        "gated_product",
    )
}

/// The kernel parameters of a validated policy without softcaps.
fn gated_params(policy: GatedProductPolicy) -> Result<GatedParams, Error> {
    let activation = match policy.activation() {
        GatedProductActivation::Silu
            if policy.sigmoid_multiplier() == 1. && !policy.multiply_before_sigmoid() =>
        {
            GateActivation::Silu
        }
        GatedProductActivation::Silu => GateActivation::Sigmoid {
            multiplier: policy.sigmoid_multiplier(),
            multiply_first: policy.multiply_before_sigmoid(),
        },
        GatedProductActivation::Gelu => GateActivation::GeluErf,
        GatedProductActivation::GeluApproximate => GateActivation::GeluTanh,
        _ => {
            return Err(crate::error::unsupported(
                "the ROCm backend does not implement this gated-product activation",
            ))
        }
    };
    Ok(GatedParams {
        activation,
        gate_upper_bound: policy.gate_upper_bound(),
        up_absolute_bound: policy.up_absolute_bound(),
        up_offset: policy.up_offset(),
    })
}

/// The gated product of a gate and `up` of different float dtypes: each
/// step in its operand's dtype, the final product in the promoted one.
fn promoted_gated_product(
    gate: &RocmTensor,
    up: &RocmTensor,
    policy: GatedProductPolicy,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    let stream = context.stream();
    let fail = native(context, "gated_product");
    let mut gate = gate.array().clone();
    if let Some(bound) = policy.gate_upper_bound() {
        gate = gate
            .binary_scalar(stream, BinaryOp::Min, Scalar::from(bound))
            .map_err(&fail)?;
    }
    let mut up = up.array().clone();
    if let Some(bound) = policy.up_absolute_bound() {
        up = up
            .binary_scalar(stream, BinaryOp::Max, Scalar::from(-bound))
            .and_then(|up| up.binary_scalar(stream, BinaryOp::Min, Scalar::from(bound)))
            .map_err(&fail)?;
    }
    if policy.up_offset() != 0. {
        up = up
            .binary_scalar(stream, BinaryOp::Add, Scalar::from(policy.up_offset()))
            .map_err(&fail)?;
    }
    let up = RocmTensor::from_array(up)?;
    let gate = RocmTensor::from_array(gate)?;
    let activation = match policy.activation() {
        GatedProductActivation::Silu
            if policy.sigmoid_multiplier() == 1. && !policy.multiply_before_sigmoid() =>
        {
            unary(&gate, UnaryOp::Silu, context)?
        }
        GatedProductActivation::Silu => {
            let sigmoid = unary(
                &gate.multiply_scalar(policy.sigmoid_multiplier(), context)?,
                UnaryOp::Sigmoid,
                context,
            )?;
            if policy.multiply_before_sigmoid() {
                return gate.multiply(&up, context)?.multiply(&sigmoid, context);
            }
            gate.multiply(&sigmoid, context)?
        }
        GatedProductActivation::Gelu => unary(&gate, UnaryOp::GeluErf, context)?,
        GatedProductActivation::GeluApproximate => unary(&gate, UnaryOp::GeluTanh, context)?,
        _ => {
            return Err(crate::error::unsupported(
                "the ROCm backend does not implement this gated-product activation",
            ))
        }
    };
    activation.multiply(&up, context)
}

impl NeuralBackend for RocmNeuralBackend {
    const OPERATOR_CAPABILITIES: NeuralOperatorCapabilities = Self::OPERATORS;

    type Tensor = RocmTensor;
    type Linear = RocmLinear;
    type Embedding = RocmEmbedding;
    type Normalization = RocmNormalization;
    type Rotary = RocmRotary;
    type ParallelContext = Infallible;

    fn linear(spec: LinearSpec, context: &RocmContext) -> Result<RocmLinear, Error> {
        RocmLinear::new(spec, context)
    }

    fn embedding(spec: EmbeddingSpec, context: &RocmContext) -> Result<RocmEmbedding, Error> {
        RocmEmbedding::new(spec, context)
    }

    fn normalization(
        spec: NormalizationConstructionSpec,
        context: &RocmContext,
    ) -> Result<RocmNormalization, Error> {
        RocmNormalization::new(spec, context)
    }

    fn rotary(spec: PreparedRotarySpec, context: &RocmContext) -> Result<RocmRotary, Error> {
        RocmRotary::new(spec, context)
    }

    fn silu(input: RocmTensor, context: &RocmContext) -> Result<RocmTensor, Error> {
        unary(&input, UnaryOp::Silu, context)
    }

    fn sigmoid(input: RocmTensor, context: &RocmContext) -> Result<RocmTensor, Error> {
        unary(&input, UnaryOp::Sigmoid, context)
    }

    fn exp(input: RocmTensor, context: &RocmContext) -> Result<RocmTensor, Error> {
        unary(&input, UnaryOp::Exp, context)
    }

    fn softplus(input: RocmTensor, beta: f32, context: &RocmContext) -> Result<RocmTensor, Error> {
        if !beta.is_finite() || beta <= 0. {
            return Err(invalid("softplus beta must be positive and finite"));
        }
        let input = input.logical(context)?;
        require_float(&input, "softplus")?;
        wrap(
            input.array().softplus(context.stream(), beta),
            context,
            "softplus",
        )
    }

    fn l2_normalize(
        input: &RocmTensor,
        epsilon: f32,
        context: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        l2_normalize(input, epsilon, false, context)
    }

    fn l2_normalize_with_floor(
        input: &RocmTensor,
        epsilon: f32,
        context: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        l2_normalize(input, epsilon, true, context)
    }

    fn gated_group_rms_norm(
        input: &RocmTensor,
        gate: &RocmTensor,
        weight: &RocmTensor,
        groups: i32,
        epsilon: f32,
        context: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        grouped_geometry(input, gate, weight, groups, epsilon)?;
        require_float(input, "gated grouped RMS normalization")?;
        let dtype = input.dtype();
        let gate = Self::silu(gate.cast_dtype(DType::F32, context)?, context)?;
        let gated = input
            .cast_dtype(DType::F32, context)?
            .multiply(&gate, context)?;
        let (normalized, _) = rms(&gated, None, Gain::Unit, Some(groups), epsilon, context)?;
        let weight = weight.cast_dtype(dtype, context)?;
        normalized
            .cast_dtype(dtype, context)?
            .multiply(&weight, context)
    }

    #[allow(clippy::too_many_arguments)]
    fn output_gated_group_rms_norm(
        input: &RocmTensor,
        gate: &RocmTensor,
        weight: &RocmTensor,
        groups: i32,
        epsilon: f32,
        activation: oi_kit_inference_nn::OutputGateActivation,
        arithmetic: oi_kit_inference_nn::OutputGatedNormArithmetic,
        context: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        grouped_geometry(input, gate, weight, groups, epsilon)?;
        require_float(input, "output-gated grouped RMS normalization")?;
        if let Some(fused) = fused_output_gated_norm(
            input, gate, weight, groups, epsilon, activation, arithmetic, context,
        )? {
            return Ok(fused);
        }
        let dtype = input.dtype();
        let wide = input.cast_dtype(DType::F32, context)?;
        let (normalized, _) = rms(&wide, None, Gain::Unit, Some(groups), epsilon, context)?;
        let gain = weight.cast_dtype(DType::F32, context)?;
        let scaled = match arithmetic {
            oi_kit_inference_nn::OutputGatedNormArithmetic::Float32 => {
                normalized.multiply(&gain, context)?
            }
            oi_kit_inference_nn::OutputGatedNormArithmetic::RoundedNormalization => {
                let rounded = normalized.cast_dtype(dtype, context)?;
                if weight.dtype() == dtype {
                    rounded
                        .multiply(weight, context)?
                        .cast_dtype(DType::F32, context)?
                } else {
                    rounded
                        .cast_dtype(DType::F32, context)?
                        .multiply(&gain, context)?
                }
            }
        };
        let gate = gate.cast_dtype(DType::F32, context)?;
        let gate = match activation {
            oi_kit_inference_nn::OutputGateActivation::Silu => Self::silu(gate, context)?,
            oi_kit_inference_nn::OutputGateActivation::Sigmoid => Self::sigmoid(gate, context)?,
        };
        scaled.multiply(&gate, context)?.cast_dtype(dtype, context)
    }

    fn gated_delta_scan(
        input: oi_kit_inference_nn::GatedDeltaScanInput<'_, RocmTensor>,
        context: &RocmContext,
    ) -> Result<oi_kit_inference_nn::GatedDeltaScanOutput<RocmTensor>, Error> {
        crate::recurrent::gated_delta_scan(input, context)
    }

    /// One launch of `saferocm`'s causal convolution step for multiple
    /// channels with native arithmetic and one F32, F16 or BF16 dtype, with the
    /// values of the composition for finite values (NaN results stay NaN);
    /// the composition otherwise.
    fn causal_depthwise_convolution(
        convolution: &oi_kit_inference_nn::CausalDepthwiseConvolution<Self>,
        input: &RocmTensor,
        history: Option<&RocmTensor>,
        context: &RocmContext,
    ) -> Result<oi_kit_inference_nn::CausalDepthwiseConvolutionOutput<RocmTensor>, Error> {
        if let Some(output) = causal_conv_step(convolution, input, history, context)? {
            return Ok(output);
        }
        convolution.forward(input, history, context)
    }

    /// One launch, or two for longer sequences (see
    /// [`crate::recurrent::projected_gated_delta_scan`]); outside that
    /// kernel's class, the composition.
    fn projected_gated_delta_scan(
        input: oi_kit_inference_nn::ProjectedGatedDeltaScanInput<'_, RocmTensor>,
        context: &RocmContext,
    ) -> Result<oi_kit_inference_nn::GatedDeltaScanOutput<RocmTensor>, Error> {
        match crate::recurrent::projected_gated_delta_scan(&input, context)? {
            Some(output) => Ok(output),
            None => oi_kit_inference_nn::compose_projected_gated_delta_scan::<Self>(input, context),
        }
    }

    fn gelu_approximate(input: RocmTensor, context: &RocmContext) -> Result<RocmTensor, Error> {
        unary(&input, UnaryOp::GeluTanh, context)
    }

    fn rms_norm_without_weight(
        input: &RocmTensor,
        epsilon: f32,
        context: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        Ok(rms(input, None, Gain::Unit, None, epsilon, context)?.0)
    }

    fn rms_norm_with_weight(
        input: &RocmTensor,
        weight: &RocmTensor,
        epsilon: f32,
        context: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        let (input, weight) = (&*input.logical(context)?, &*weight.logical(context)?);
        Ok(rms(input, None, Gain::Rounded(weight), None, epsilon, context)?.0)
    }

    fn gated_product(
        gate: RocmTensor,
        up: RocmTensor,
        policy: GatedProductPolicy,
        context: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        gated_product(&gate, &up, policy, context)
    }

    /// Keep the full projection width for choosing the fold. Each block
    /// emits one key for the admitted prefix after output rounding. Only
    /// the device index or error word survives the final reduction.
    fn project_greedy(
        projection: &mut RocmLinear,
        input: &RocmTensor,
        admitted: std::num::NonZeroUsize,
        context: &RocmContext,
    ) -> Result<Option<RocmTensor>, Error> {
        let [width, _] = projection.weight.as_ref().shape() else {
            return Ok(None);
        };
        if !matches!(input.shape(), [1, 1, _])
            || *width <= 0
            || !saferocm::array::GreedyKernel::supported(context.device())
        {
            return Ok(None);
        }
        let admitted = admitted.get().min(*width as usize);
        let outputs = projected_rows(
            &[projection],
            input,
            RowEpilogue::Greedy { admitted },
            context,
        )?;
        let Some(word) = outputs.and_then(|mut values| values.pop()) else {
            implementation("rocm.separate_greedy");
            return Ok(None);
        };
        implementation("rocm.greedy_epilogue");
        word.reshape(&[1, 1, 1], context).map(Some)
    }

    /// The addition runs in the projection's store when the projection is
    /// in the native single-row class and the residual has its dtype and
    /// shape: the rounded projection plus the residual, rounded once, as
    /// the separate addition computes it.
    fn project_residual(
        projection: &mut RocmLinear,
        input: &RocmTensor,
        residual: &RocmTensor,
        context: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        if let Some(sum) = projection.try_project_residual(input, residual, context)? {
            return Ok(sum);
        }
        implementation("rocm.separate_residual");
        residual.add(&projection.forward(input, context)?, context)
    }

    fn project_residual_normalized(
        projection: &mut RocmLinear,
        input: &RocmTensor,
        residual: &RocmTensor,
        normalization: &mut RocmNormalization,
        context: &RocmContext,
    ) -> Result<(RocmTensor, RocmTensor), Error> {
        if let Some(sum) = projection.try_project_residual(input, residual, context)? {
            let normalized = normalization.forward(&sum, context)?;
            return Ok((sum, normalized));
        }
        normalization.forward_residual(residual, &projection.forward(input, context)?, context)
    }

    /// The gate and up projections and the gated product in one launch
    /// when both projections are in the native single-row class and the
    /// policy has no softcaps; each projection is rounded before the
    /// gated product, as in the separate operations.
    fn project_gated_product(
        gate: &mut RocmLinear,
        up: &mut RocmLinear,
        input: &RocmTensor,
        policy: GatedProductPolicy,
        context: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        policy.validate()?;
        if policy.softcaps().is_none() {
            if let Ok(params) = gated_params(policy) {
                if let Some(mut outputs) =
                    projected_rows(&[gate, up], input, RowEpilogue::Gated(params), context)?
                {
                    implementation("rocm.gated_epilogue");
                    return Ok(outputs.remove(0));
                }
            }
        }
        implementation("rocm.separate_gated_product");
        let [gate, up] = RocmLinear::forward_shared([gate, up], input, context)?;
        gated_product(&gate, &up, policy, context)
    }

    fn attention(
        queries: RocmTensor,
        keys: RocmTensor,
        values: RocmTensor,
        scale: f32,
        mask: Option<&RocmTensor>,
        context: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        Self::attention_with_sinks(
            AttentionRequest {
                queries,
                keys,
                values,
                scale,
                mask,
                sinks: None,
                softcap: None,
                arithmetic: oi_kit_inference_nn::AttentionArithmetic::Fused,
            },
            context,
        )
    }

    fn attention_with_sinks(
        request: AttentionRequest<'_, RocmTensor>,
        context: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        request.validate()?;
        attention::attention(
            &request.queries,
            &request.keys,
            &request.values,
            request.scale,
            ScoreAdjustments {
                mask: request
                    .mask
                    .map_or(AttentionMask::None, AttentionMask::Tensor),
                sinks: request.sinks,
                softcap: request.softcap,
            },
            request.arithmetic,
            context,
        )
    }

    fn sliding_window_attention(
        queries: RocmTensor,
        keys: RocmTensor,
        values: RocmTensor,
        scale: f32,
        window: i32,
        position_offset: i32,
        context: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        attention::sliding_window(
            AttentionRequest {
                queries,
                keys,
                values,
                scale,
                mask: None,
                sinks: None,
                softcap: None,
                arithmetic: oi_kit_inference_nn::AttentionArithmetic::Fused,
            },
            window,
            position_offset,
            context,
        )
    }

    fn sliding_window_attention_with_sinks(
        request: AttentionRequest<'_, RocmTensor>,
        window: i32,
        position_offset: i32,
        context: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        attention::sliding_window(request, window, position_offset, context)
    }

    fn segmented_attention(
        input: oi_kit_inference_nn::SegmentedAttentionInput<'_, RocmTensor>,
        context: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        attention::segmented(input, context)
    }

    fn causal_mask(
        sequence: i32,
        offset: i32,
        window: Option<i32>,
        context: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        attention::causal_mask(sequence, offset, window, context)
    }

    fn prepare_row_parallel_linear(
        linear: &mut RocmLinear,
        input: &RocmTensor,
        context: &RocmContext,
        observer: Option<&mut dyn ProjectionInputObserver<RocmTensor>>,
    ) -> Result<RowParallelProjection<RocmTensor>, Error> {
        if let Some(observer) = observer {
            observer.observe(input)?;
        }
        Ok(RowParallelProjection {
            partial: native_projection(input, linear.weight.as_ref(), None, context)?,
            bias: linear.bias.as_ref().map(|bias| bias.as_ref().clone()),
            output_cast: None,
        })
    }

    fn reduce_parallel_sum(
        _: RocmTensor,
        parallel: &Infallible,
        _: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        match *parallel {}
    }
}

impl SubmissionBackend for RocmNeuralBackend {
    type Executor = RocmContext;
    type OwnedExecutor = RocmContext;
    type Completion = RocmCompletion;

    /// One executor returns a clone of this timeline; more create new
    /// timelines on the same device, each ordered after everything enqueued
    /// here so far.
    fn fork_executors(executor: &RocmContext, count: usize) -> Result<Vec<RocmContext>, Error> {
        if count <= 1 {
            executor.check_healthy().map_err(Error::from)?;
            return Ok(vec![executor.clone(); count]);
        }
        executor.fork(count).map_err(Error::from)
    }

    fn submit<'a, I>(executor: &RocmContext, values: I) -> Result<RocmCompletion, Error>
    where
        RocmTensor: 'a,
        I: IntoIterator<Item = &'a RocmTensor>,
    {
        executor.submit(values).map_err(Error::from)
    }

    fn order_after(completion: &RocmCompletion, executor: &RocmContext) -> Result<(), Error> {
        executor.order_after(completion).map_err(Error::from)
    }

    fn retain_until_complete<T: Send + 'static>(
        executor: &RocmContext,
        completion: &RocmCompletion,
        value: T,
    ) -> Result<(), Error> {
        executor.check_healthy().map_err(Error::from)?;
        executor.retain_until(completion, value);
        Ok(())
    }
}

impl oi_kit_inference_nn::HyperNeuralBackend for RocmNeuralBackend {
    type HyperConnection = oi_kit_inference_nn::hyper::PortableHyperConnection<Self>;
    type HyperHead = oi_kit_inference_nn::hyper::PortableHyperHead<Self>;

    fn hyper_connection(
        spec: oi_kit_inference_nn::HyperConnectionSpec,
        context: &RocmContext,
    ) -> Result<Self::HyperConnection, Error> {
        Self::HyperConnection::new(spec, context)
    }

    fn hyper_head(
        spec: oi_kit_inference_nn::HyperHeadSpec,
        context: &RocmContext,
    ) -> Result<Self::HyperHead, Error> {
        Self::HyperHead::new(spec, context)
    }
}
