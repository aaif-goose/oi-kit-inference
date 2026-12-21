use std::convert::Infallible;

use candle_core::{DType, Tensor as NativeTensor};
use oi_kit_inference_core::{eager_completion::EagerCompletion, SubmissionBackend};
use oi_kit_inference_nn::{
    AttentionMask, EmbeddingSpec, Error, GatedProductPolicy, Index, LinearSpec, NeuralBackend,
    NeuralOperatorCapabilities, NormalizationConstructionSpec, PreparedRotarySpec,
    ProjectionInputObserver, RowParallelProjection, Tensor,
};

use crate::{
    operators, CandleContext, CandleEmbedding, CandleLinear, CandleNormalization, CandleRotary,
    CandleTensor,
};

/// Candle implementation of the neutral neural operator contract.
#[derive(Clone, Debug)]
pub struct CandleNeuralBackend;

fn l2_normalize(input: &CandleTensor, epsilon: f32, floor: bool) -> Result<CandleTensor, Error> {
    oi_kit_inference_nn::operation_geometry::NormalizationGeometry::new(input.shape(), epsilon)?;
    let dtype = input.value.dtype();
    CandleTensor::wrap((|| {
        let wide = input.value.to_dtype(DType::F32)?;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if wide.device().is_metal() {
            return crate::metal_f32::l2_normalize(&wide, epsilon, floor)?.to_dtype(dtype);
        }
        if !wide.device().is_cpu() {
            let sum = wide
                .sqr()?
                .to_dtype(DType::F64)?
                .sum_keepdim(candle_core::D::Minus1)?
                .to_dtype(DType::F32)?;
            let norm = if floor {
                sum.sqrt()?.maximum(epsilon)?
            } else {
                sum.affine(1., epsilon.into())?.sqrt()?
            };
            return wide.broadcast_mul(&norm.recip()?)?.to_dtype(dtype);
        }
        crate::float_cpu::map_rows(&wide, |row| {
            let sum = row.iter().map(|x| f64::from(x * x)).sum::<f64>() as f32;
            let scale = if floor {
                sum.sqrt().max(epsilon)
            } else {
                (sum + epsilon).sqrt()
            }
            .recip();
            for x in row {
                *x *= scale;
            }
        })?
        .to_dtype(dtype)
    })())
}

impl CandleNeuralBackend {
    pub(crate) const TEXT_OPERATORS: NeuralOperatorCapabilities =
        NeuralOperatorCapabilities::GELU_APPROXIMATE
            .union(NeuralOperatorCapabilities::SEGMENTED_ATTENTION)
            .union(NeuralOperatorCapabilities::ATTENTION_SOFTCAP)
            .union(NeuralOperatorCapabilities::ATTENTION_SINKS)
            .union(NeuralOperatorCapabilities::INDEXED_ATTENTION)
            .union(NeuralOperatorCapabilities::POOLED_ATTENTION)
            .union(NeuralOperatorCapabilities::POOLED_POSITION_SELECTION)
            .union(NeuralOperatorCapabilities::POOLED_MASK_GATHER)
            .union(NeuralOperatorCapabilities::ROPE_WITH_FREQUENCIES)
            .union(NeuralOperatorCapabilities::WEIGHTED_EMBEDDING)
            .union(NeuralOperatorCapabilities::SOFTPLUS)
            .union(NeuralOperatorCapabilities::L2_NORMALIZE)
            .union(NeuralOperatorCapabilities::GATED_DELTA_SCAN)
            .union(NeuralOperatorCapabilities::GROUPED_LINEAR)
            .union(NeuralOperatorCapabilities::GELU_APPROXIMATE_F16)
            .union(NeuralOperatorCapabilities::FUSED_F16_PROJECTION)
            .union(NeuralOperatorCapabilities::CHANNEL_MAJOR_RMS)
            .union(NeuralOperatorCapabilities::JOINT_GROUP_SELECTION)
            .union(NeuralOperatorCapabilities::RELATIVE_ATTENTION)
            .union(NeuralOperatorCapabilities::BLOCKED_LAYER_NORM)
            .union(NeuralOperatorCapabilities::MULTI_AXIS_ROTARY_EMBEDDINGS)
            .union(NeuralOperatorCapabilities::ZEROS_LIKE)
            .union(NeuralOperatorCapabilities::LOGICAL_OR)
            .union(NeuralOperatorCapabilities::WHERE_CONDITION)
            .union(NeuralOperatorCapabilities::MASKED_SCATTER)
            .union(NeuralOperatorCapabilities::MASKED_OUTPUT_PROJECTION)
            .union(NeuralOperatorCapabilities::SIGMOID)
            .union(NeuralOperatorCapabilities::LOG1P)
            .union(NeuralOperatorCapabilities::ROUND_TO_I32)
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
            .union(NeuralOperatorCapabilities::CASCADED_RMS)
            .union(NeuralOperatorCapabilities::CASCADED_LAYER_NORM)
            .union(NeuralOperatorCapabilities::CONV2D)
            .union(NeuralOperatorCapabilities::EQUAL_I32)
            .union(NeuralOperatorCapabilities::RECURRENT_F32_ROTARY)
            .union(NeuralOperatorCapabilities::RANKED_TOPK)
            .union(NeuralOperatorCapabilities::SCATTER_LAST_AXIS)
            .union(NeuralOperatorCapabilities::SELECTIVE_STATE_SPACE_SCAN)
            .union(NeuralOperatorCapabilities::GATED_GROUP_RMS_NORM);

    pub(crate) const REALTIME_OPERATORS: NeuralOperatorCapabilities =
        NeuralOperatorCapabilities::SIN_COS
            .union(NeuralOperatorCapabilities::HOST_RFFT)
            .union(NeuralOperatorCapabilities::RFFT)
            .union(NeuralOperatorCapabilities::IRFFT)
            .union(NeuralOperatorCapabilities::REQUIRE_FINITE);
}

impl NeuralBackend for CandleNeuralBackend {
    const OPERATOR_CAPABILITIES: NeuralOperatorCapabilities =
        Self::TEXT_OPERATORS.union(Self::REALTIME_OPERATORS);

    type Tensor = CandleTensor;
    type Linear = CandleLinear;
    type Embedding = CandleEmbedding;
    type Normalization = CandleNormalization;
    type Rotary = CandleRotary;
    type ParallelContext = Infallible;

    fn ordered_f32_projection(
        input: &CandleTensor,
        weights: &CandleTensor,
        context: &CandleContext,
    ) -> Result<CandleTensor, Error> {
        use oi_kit_inference_nn::arithmetic::ordered_f32;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if input.value.device().is_metal() && input.value.elem_count() != 0 {
            let shape = oi_kit_inference_nn::arithmetic::f32_projection_shape(input, weights)?;
            let matrix = ordered_f32::uses_matrix_dot(input.shape(), weights.dim(0));
            let shape =
                candle_core::Shape::from(shape.into_iter().map(|n| n as usize).collect::<Vec<_>>());
            let columns = weights.dim(1);
            return CandleTensor::wrap(
                crate::metal::Launch::ordered(
                    "of32_project",
                    &shape,
                    weights.dim(0) as usize,
                    input.value.elem_count() / columns as usize,
                )
                .binary(
                    &input.value,
                    &weights.value,
                    [columns as u32, matrix as u32],
                ),
            );
        }
        ordered_f32::project_rows(input, weights, context)
    }

    fn linear(spec: LinearSpec, context: &CandleContext) -> Result<CandleLinear, Error> {
        CandleLinear::new(spec, context)
    }

    fn embedding(spec: EmbeddingSpec, context: &CandleContext) -> Result<CandleEmbedding, Error> {
        CandleEmbedding::new(spec, context)
    }

    fn normalization(
        spec: NormalizationConstructionSpec,
        context: &CandleContext,
    ) -> Result<CandleNormalization, Error> {
        CandleNormalization::new(spec, context)
    }

    fn rotary(spec: PreparedRotarySpec, _: &CandleContext) -> Result<CandleRotary, Error> {
        CandleRotary::new(spec)
    }

    fn silu(input: CandleTensor, _: &CandleContext) -> Result<CandleTensor, Error> {
        CandleTensor::wrap(operators::silu(&input.value))
    }

    fn sigmoid(input: CandleTensor, _: &CandleContext) -> Result<CandleTensor, Error> {
        #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
        if crate::metal_f32::applies(&input.value) {
            return CandleTensor::wrap(crate::metal_f32::sigmoid(&input.value));
        }
        if input.value.dtype() == DType::F32 && input.value.device().is_cpu() {
            return CandleTensor::wrap(crate::float_cpu::map_rows(&input.value, |row| {
                for x in row {
                    *x = 1. / (1. + (-*x).exp());
                }
            }));
        }
        CandleTensor::wrap(candle_nn::ops::sigmoid(&input.value))
    }

    fn exp(input: CandleTensor, _: &CandleContext) -> Result<CandleTensor, Error> {
        CandleTensor::wrap(input.value.exp())
    }

    fn softplus(input: CandleTensor, beta: f32, _: &CandleContext) -> Result<CandleTensor, Error> {
        if !beta.is_finite() || beta <= 0. {
            return Err(Error::backend("softplus beta must be positive and finite"));
        }
        let dtype = input.value.dtype();
        CandleTensor::wrap((|| {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            if input.value.device().is_metal() {
                return crate::metal_f32::softplus(&input.value.to_dtype(DType::F32)?, beta)?
                    .to_dtype(dtype);
            }
            if !input.value.device().is_cpu() {
                let scaled = input.value.to_dtype(DType::F32)?.affine(beta.into(), 0.)?;
                let small = scaled.abs()?.neg()?.exp()?;
                let log = small.affine(1., 1.)?.log()?;
                // In the small tail the quadratic correction is near FP32
                // rounding precision. Preserve the tail before adding one.
                let log = scaled.lt(-16f32)?.where_cond(&small, &log)?;
                let output = scaled
                    .maximum(0f32)?
                    .add(&log)?
                    .affine(1. / f64::from(beta), 0.)?;
                return output.to_dtype(dtype);
            }
            crate::float_cpu::map_rows(&input.value.to_dtype(DType::F32)?, |row| {
                for x in row {
                    let scaled = beta * *x;
                    *x = if scaled > 20. {
                        *x
                    } else {
                        scaled.exp().ln_1p() / beta
                    };
                }
            })?
            .to_dtype(dtype)
        })())
    }

    fn l2_normalize(
        input: &CandleTensor,
        epsilon: f32,
        _: &CandleContext,
    ) -> Result<CandleTensor, Error> {
        l2_normalize(input, epsilon, false)
    }

    fn l2_normalize_with_floor(
        input: &CandleTensor,
        epsilon: f32,
        _: &CandleContext,
    ) -> Result<CandleTensor, Error> {
        l2_normalize(input, epsilon, true)
    }

    fn gated_group_rms_norm(
        input: &CandleTensor,
        gate: &CandleTensor,
        weight: &CandleTensor,
        groups: i32,
        epsilon: f32,
        context: &CandleContext,
    ) -> Result<CandleTensor, Error> {
        let geometry = oi_kit_inference_nn::operation_geometry::GroupedNormalizationGeometry::new(
            input.shape(),
            gate.shape(),
            groups,
            epsilon,
        )?;
        if weight.shape() != [geometry.width()] {
            return Err(Error::backend("gated RMS scale width differs from input"));
        }
        let dtype = input.value.dtype();
        let gate = CandleTensor::wrap(gate.value.to_dtype(DType::F32))?;
        let gate = Self::silu(gate, context)?;
        let gated = CandleTensor::wrap(
            input
                .value
                .to_dtype(DType::F32)
                .and_then(|value| value.mul(&gate.value)),
        )?;
        let normalized = operators::rms_norm(&gated, None, None, Some(groups), epsilon)?;
        CandleTensor::wrap(crate::tensor::rounded_bf16_binary(
            &normalized
                .value
                .to_dtype(dtype)
                .map_err(Error::other_source)?,
            &weight.value,
            NativeTensor::broadcast_mul,
        ))
    }

    fn selective_state_space_scan(
        input: oi_kit_inference_nn::SelectiveStateSpaceScanInput<'_, CandleTensor>,
        context: &CandleContext,
    ) -> Result<oi_kit_inference_nn::SelectiveStateSpaceScanOutput<CandleTensor>, Error> {
        crate::recurrent::selective_state_space_scan(input, context)
    }

    fn output_gated_group_rms_norm(
        input: &CandleTensor,
        gate: &CandleTensor,
        weight: &CandleTensor,
        groups: i32,
        epsilon: f32,
        activation: oi_kit_inference_nn::OutputGateActivation,
        arithmetic: oi_kit_inference_nn::OutputGatedNormArithmetic,
        _: &CandleContext,
    ) -> Result<CandleTensor, Error> {
        let geometry = oi_kit_inference_nn::operation_geometry::GroupedNormalizationGeometry::new(
            input.shape(),
            gate.shape(),
            groups,
            epsilon,
        )?;
        if weight.shape() != [geometry.width()] {
            return Err(Error::backend(
                "invalid output-gated RMS normalization weights",
            ));
        }
        let dtype = input.value.dtype();
        let wide = CandleTensor::wrap(input.value.to_dtype(DType::F32))?;
        let normalized = operators::rms_norm(&wide, None, None, Some(groups), epsilon)?;
        CandleTensor::wrap((|| {
            let gain = weight.value.to_dtype(DType::F32)?;
            let scaled = match arithmetic {
                oi_kit_inference_nn::OutputGatedNormArithmetic::Float32 => {
                    normalized.value.broadcast_mul(&gain)?
                }
                oi_kit_inference_nn::OutputGatedNormArithmetic::RoundedNormalization => {
                    let rounded = normalized.value.to_dtype(dtype)?;
                    if weight.value.dtype() == dtype {
                        crate::tensor::rounded_bf16_binary(
                            &rounded,
                            &weight.value,
                            NativeTensor::broadcast_mul,
                        )?
                        .to_dtype(DType::F32)?
                    } else {
                        rounded.to_dtype(DType::F32)?.broadcast_mul(&gain)?
                    }
                }
            };
            let gate = gate.value.to_dtype(DType::F32)?;
            let gate = match activation {
                oi_kit_inference_nn::OutputGateActivation::Silu => operators::silu(&gate)?,
                oi_kit_inference_nn::OutputGateActivation::Sigmoid => {
                    candle_nn::ops::sigmoid(&gate)?
                }
            };
            scaled.broadcast_mul(&gate)?.to_dtype(dtype)
        })())
    }

    fn gated_delta_scan(
        input: oi_kit_inference_nn::GatedDeltaScanInput<'_, CandleTensor>,
        context: &CandleContext,
    ) -> Result<oi_kit_inference_nn::GatedDeltaScanOutput<CandleTensor>, Error> {
        let heads = |tensor: &CandleTensor| {
            tensor
                .shape()
                .get(2)
                .copied()
                .ok_or_else(|| Error::backend("gated-delta input lacks a head axis"))
        };
        let expansion = oi_kit_inference_nn::HeadExpansion {
            axis: 2,
            source_heads: heads(input.query)?,
            target_heads: heads(input.value)?,
        };
        let query = Self::expand_heads(input.query, expansion, context)?;
        let key = Self::expand_heads(input.key, expansion, context)?;
        crate::recurrent::gated_delta_scan(oi_kit_inference_nn::GatedDeltaScanInput {
            query: &query,
            key: &key,
            ..input
        })
    }

    fn gelu_approximate(input: CandleTensor, _: &CandleContext) -> Result<CandleTensor, Error> {
        CandleTensor::wrap(operators::gelu_approximate(&input.value))
    }

    fn gelu_approximate_f16(input: CandleTensor, _: &CandleContext) -> Result<CandleTensor, Error> {
        CandleTensor::wrap(operators::gelu_approximate_f16(&input.value))
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn try_tanh_gated_rms(
        input: &CandleTensor,
        message: &CandleTensor,
        gates: &CandleTensor,
        gains: &[CandleTensor],
        epsilon: f32,
        profile: oi_kit_inference_nn::arithmetic::GatedRmsArithmetic,
        context: &CandleContext,
    ) -> Result<Option<CandleTensor>, Error> {
        use oi_kit_inference_nn::arithmetic::GatedRmsArithmetic;
        let [banks, batch, tokens, width] = *input.shape() else {
            return Ok(None);
        };
        if profile != GatedRmsArithmetic::PairedF32
            || !context.placement().is_metal()
            || input.value.elem_count() == 0
            || message.shape() != input.shape()
            || banks > i32::MAX / 2
            || gates.shape() != [2 * banks, batch, tokens, width]
            || [input, message, gates].iter().any(|x| {
                x.value.dtype() != DType::F32 || !x.value.device().same_device(&context.device)
            })
            || gains.len() != banks as usize
            || gains.iter().any(|g| {
                g.shape() != [width]
                    || !g.value.device().same_device(&context.device)
                    || !matches!(g.value.dtype(), DType::F32 | DType::BF16 | DType::F16)
            })
        {
            return Ok(None);
        }
        // Merge both gate banks in one pass. Normalize all rows together
        // using the same wide FP32 inverse as ordinary weighted RMS.
        let merged = CandleTensor::wrap(
            crate::metal::Launch::ordered(
                "of32_paired_merge",
                input.value.shape(),
                input.value.elem_count(),
                1,
            )
            .ternary(&input.value, &message.value, &gates.value, []),
        )?;
        let normalized = Self::rms_norm_without_weight(&merged, epsilon, context)?;
        let gains = gains
            .iter()
            .map(|g| g.value.to_dtype(DType::F32))
            .collect::<candle_core::Result<Vec<_>>>()
            .map_err(Error::other_source)?;
        CandleTensor::wrap(
            NativeTensor::stack(&gains, 0)
                .and_then(|gain| gain.reshape((banks as usize, 1, 1, width as usize)))
                .and_then(|gain| normalized.value.broadcast_mul(&gain)),
        )
        .map(Some)
    }

    fn rms_norm_without_weight(
        input: &CandleTensor,
        epsilon: f32,
        _: &CandleContext,
    ) -> Result<CandleTensor, Error> {
        operators::rms_norm(input, None, None, None, epsilon)
    }

    fn rms_norm_with_weight(
        input: &CandleTensor,
        weight: &CandleTensor,
        epsilon: f32,
        _: &CandleContext,
    ) -> Result<CandleTensor, Error> {
        operators::rms_norm(input, Some(weight), None, None, epsilon)
    }

    fn gated_product(
        gate: CandleTensor,
        up: CandleTensor,
        policy: GatedProductPolicy,
        context: &CandleContext,
    ) -> Result<CandleTensor, Error> {
        operators::gated_product(&gate, &up, policy, context)
    }

    fn attention(
        queries: CandleTensor,
        keys: CandleTensor,
        values: CandleTensor,
        scale: f32,
        mask: Option<&CandleTensor>,
        context: &CandleContext,
    ) -> Result<CandleTensor, Error> {
        Self::attention_with_sinks(
            oi_kit_inference_nn::AttentionRequest {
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

    fn retained_attention(
        request: oi_kit_inference_nn::AttentionRequest<'_, CandleTensor>,
        context: &CandleContext,
        scratch: &oi_kit_inference_nn::AttentionScanScratch,
    ) -> Result<CandleTensor, Error> {
        crate::cache::paged::resident_retained_attention(request, context, scratch)
    }

    fn attention_with_sinks(
        request: oi_kit_inference_nn::AttentionRequest<'_, CandleTensor>,
        context: &CandleContext,
    ) -> Result<CandleTensor, Error> {
        request.validate()?;
        use crate::tensor::ScoreAdjustments;
        let mask = request
            .mask
            .map_or(AttentionMask::None, AttentionMask::Tensor);
        crate::tensor::attention(
            &request.queries,
            &request.keys,
            &request.values,
            request.scale,
            ScoreAdjustments {
                mask,
                sinks: request.sinks,
                softcap: request.softcap,
            },
            request.arithmetic,
            context,
        )
    }

    fn relative_attention(
        input: oi_kit_inference_nn::RelativeAttentionInput<'_, CandleTensor>,
        context: &CandleContext,
    ) -> Result<CandleTensor, Error> {
        let values = crate::cache::paged::resident_relative_attention(&input, context)?;
        input.apply_output_gate(values, context)
    }

    fn indexed_attention(
        input: oi_kit_inference_nn::IndexedAttentionInput<'_, CandleTensor>,
        context: &CandleContext,
    ) -> Result<CandleTensor, Error> {
        crate::attention::resident_indexed_attention(&input, context)
    }

    fn pooled_attention(
        input: oi_kit_inference_nn::PooledAttentionInput<'_, CandleTensor>,
        context: &CandleContext,
    ) -> Result<CandleTensor, Error> {
        if let Some(output) = crate::attention::compacted_pooled_attention(&input, context)? {
            return Ok(output);
        }
        let local = input.local.expand_dims(1, context)?;
        let pooled = input.pooled.expand_dims(1, context)?;
        let keys = CandleTensor::concatenate(&[local, pooled], 2, context)?;
        let mask = crate::attention::pooled_mask(&input)?;
        Self::attention_with_sinks(
            oi_kit_inference_nn::AttentionRequest {
                queries: input.queries.clone(),
                values: keys.clone(),
                keys,
                scale: input.scale,
                mask: mask.as_ref(),
                sinks: input.sinks,
                softcap: None,
                arithmetic: oi_kit_inference_nn::AttentionArithmetic::Fused,
            },
            context,
        )
    }

    fn select_pooled_positions(
        input: oi_kit_inference_nn::PooledPositionInput<'_, CandleTensor>,
        _: &CandleContext,
    ) -> Result<CandleTensor, Error> {
        crate::attention::select_pooled_positions(&input)
    }

    fn gather_pooled_mask(
        mask: &CandleTensor,
        selected_positions: &CandleTensor,
        _: &CandleContext,
    ) -> Result<CandleTensor, Error> {
        crate::attention::gather_pooled_mask(mask, selected_positions)
    }

    fn sliding_window_attention(
        queries: CandleTensor,
        keys: CandleTensor,
        values: CandleTensor,
        scale: f32,
        window: i32,
        position_offset: i32,
        context: &CandleContext,
    ) -> Result<CandleTensor, Error> {
        Self::sliding_window_attention_with_sinks(
            oi_kit_inference_nn::AttentionRequest {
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
        request: oi_kit_inference_nn::AttentionRequest<'_, CandleTensor>,
        window: i32,
        position_offset: i32,
        context: &CandleContext,
    ) -> Result<CandleTensor, Error> {
        request.validate()?;
        let oi_kit_inference_nn::AttentionRequest {
            queries,
            keys,
            values,
            scale,
            mask,
            sinks,
            softcap,
            arithmetic,
        } = request;
        let [batch, heads, query_len, _] = *queries.shape() else {
            return Err(Error::backend(
                "sliding attention requires rank-four queries",
            ));
        };
        let key_len = keys.dim(2);
        let geometry = oi_kit_inference_nn::operation_geometry::CausalMaskGeometry::new(
            query_len,
            position_offset,
            window.checked_sub(1),
        )?;
        if window <= 0 || key_len < query_len || geometry.keys() < key_len {
            return Err(Error::backend("invalid sliding attention geometry"));
        }
        let mask = mask
            .map(|mask| {
                CandleTensor::wrap(mask.value.broadcast_as((
                    batch as usize,
                    heads as usize,
                    query_len as usize,
                    key_len as usize,
                )))
            })
            .transpose()?;
        let mut rows = Vec::with_capacity(query_len as usize);
        for row in 0..query_len {
            let end = key_len - query_len + row + 1;
            let start = (end - window).max(0);
            let key_slice = [Index::Full, Index::Full, Index::Range(start, end)];
            let query_slice = [Index::Full, Index::Full, Index::Range(row, row + 1)];
            let mask =
                mask.as_ref()
                    .map(|mask| {
                        CandleTensor::wrap(mask.value.narrow(2, row as usize, 1).and_then(|mask| {
                            mask.narrow(3, start as usize, (end - start) as usize)
                        }))
                    })
                    .transpose()?;
            rows.push(Self::attention_with_sinks(
                oi_kit_inference_nn::AttentionRequest {
                    queries: queries.index(&query_slice, context)?,
                    keys: keys.index(&key_slice, context)?,
                    values: values.index(&key_slice, context)?,
                    scale,
                    mask: mask.as_ref(),
                    sinks,
                    softcap,
                    arithmetic,
                },
                context,
            )?);
        }
        CandleTensor::concatenate(&rows, 2, context)?
            .transpose_axes(&[0, 2, 1, 3], context)?
            .reshape(&[batch, query_len, -1], context)
    }

    fn segmented_attention(
        input: oi_kit_inference_nn::SegmentedAttentionInput<'_, CandleTensor>,
        context: &CandleContext,
    ) -> Result<CandleTensor, Error> {
        input.validate()?;
        let mut offset = 0;
        let mut outputs = Vec::with_capacity(input.segment_lengths.len());
        for &length in input.segment_lengths {
            let segment = |tensor: &CandleTensor| {
                CandleTensor::wrap(
                    tensor
                        .value
                        .narrow(0, offset, length as usize)
                        .and_then(|t| t.transpose(0, 1))
                        .and_then(|t| t.unsqueeze(0)),
                )
            };
            let result = CandleTensor::scaled_dot_product_attention(
                &segment(input.queries)?,
                &segment(input.keys)?,
                &segment(input.values)?,
                input.scale,
                AttentionMask::None,
                context,
            )?;
            outputs.push(CandleTensor::wrap(
                result.value.squeeze(0).and_then(|t| t.transpose(0, 1)),
            )?);
            offset += length as usize;
        }
        CandleTensor::concatenate(&outputs, 0, context)
    }

    fn causal_mask(
        sequence: i32,
        offset: i32,
        window: Option<i32>,
        context: &CandleContext,
    ) -> Result<CandleTensor, Error> {
        operators::causal_mask(sequence, offset, window, context)
    }

    fn prepare_row_parallel_linear(
        linear: &mut CandleLinear,
        input: &CandleTensor,
        context: &CandleContext,
        observer: Option<&mut dyn ProjectionInputObserver<CandleTensor>>,
    ) -> Result<RowParallelProjection<CandleTensor>, Error> {
        if let Some(observer) = observer {
            observer.observe(input)?;
        }
        Ok(RowParallelProjection {
            partial: CandleTensor::linear(input, linear.weight.as_ref(), None, context)?,
            bias: linear.bias.as_ref().map(|bias| bias.as_ref().clone()),
            output_cast: None,
        })
    }

    fn reduce_parallel_sum(
        _: CandleTensor,
        parallel: &Infallible,
        _: &CandleContext,
    ) -> Result<CandleTensor, Error> {
        match *parallel {}
    }
}

impl SubmissionBackend for CandleNeuralBackend {
    type Executor = CandleContext;
    type OwnedExecutor = CandleContext;
    type Completion = EagerCompletion<Error>;

    fn fork_executors(executor: &CandleContext, count: usize) -> Result<Vec<CandleContext>, Error> {
        executor.check_healthy().map_err(Error::from)?;
        Ok(vec![executor.clone(); count])
    }

    fn submit<'a, I>(executor: &CandleContext, values: I) -> Result<Self::Completion, Error>
    where
        I: IntoIterator<Item = &'a CandleTensor>,
    {
        executor.check_healthy().map_err(Error::from)?;
        let roots: Vec<_> = values.into_iter().collect();
        for value in &roots {
            executor
                .validate_tensor_device(value)
                .map_err(Error::from)?;
        }
        if let Err(error) = executor.synchronize() {
            executor.quarantine(roots.into_iter().cloned().collect::<Vec<_>>());
            return Err(Error::from(error));
        }
        Ok(EagerCompletion::completed())
    }

    fn order_after(_: &Self::Completion, executor: &CandleContext) -> Result<(), Error> {
        executor.check_healthy().map_err(Error::from)
    }

    fn retain_until_complete<T: Send + 'static>(
        executor: &CandleContext,
        _: &Self::Completion,
        _: T,
    ) -> Result<(), Error> {
        executor.check_healthy().map_err(Error::from)
    }
}

impl oi_kit_inference_nn::HyperNeuralBackend for CandleNeuralBackend {
    type HyperConnection = oi_kit_inference_nn::hyper::PortableHyperConnection<Self>;
    type HyperHead = oi_kit_inference_nn::hyper::PortableHyperHead<Self>;

    fn hyper_connection(
        spec: oi_kit_inference_nn::HyperConnectionSpec,
        context: &CandleContext,
    ) -> Result<Self::HyperConnection, oi_kit_inference_nn::Error> {
        Self::HyperConnection::new(spec, context)
    }

    fn hyper_head(
        spec: oi_kit_inference_nn::HyperHeadSpec,
        context: &CandleContext,
    ) -> Result<Self::HyperHead, oi_kit_inference_nn::Error> {
        Self::HyperHead::new(spec, context)
    }
}
