//! The gated-delta recurrent scan of the neutral operator contract.
//!
//! Every call is one launch of `saferocm`'s scan kernel (see the `saferocm`
//! README, "Gated-delta scan"), whatever the sequence length: decode is a
//! sequence of one position and prefill passes run over all their positions
//! in the same launch, so step-by-step decode, chunked prefill and one call
//! over a whole sequence agree bit for bit. Inputs are read through their
//! strides in their own dtypes (F32, F16 or BF16), and nothing is converted
//! first. Queries and keys with fewer heads than the values (adjacent value
//! heads share one query/key head) are expanded to the value heads before
//! the launch, as the backend's head expansion composes it; equal head
//! counts are read as given. The kernel
//! writes a new F32 state (a strided view of key-minor storage, which the
//! next call reads in whole lines) and a new output of the query's dtype;
//! the incoming state is only read, so a state handle retained by a
//! snapshot or transaction stays valid and unchanged. The call enqueues and returns
//! without waiting, and it records no index status.
//!
//! A geometry with a zero dimension is rejected as invalid input, as the
//! shared memory description and Candle reject it. Key widths above the
//! kernel's register budget, and element types other than F32, F16 and
//! BF16, are unsupported.

use std::num::NonZeroU32;

use oi_kit_inference_core::recurrent::ChunkedGatedDeltaScan;
use oi_kit_inference_nn::{
    Error, GatedDeltaScanArithmetic, GatedDeltaScanInput, GatedDeltaScanOutput, HeadExpansion,
    NeuralBackend, ProjectedGatedDeltaScanInput, Tensor,
};
use saferocm::{
    array::{
        GatedDeltaKernel, GatedDeltaScan, ProjectedGatedDeltaArithmetic, ProjectedGatedDeltaKernel,
        ProjectedGatedDeltaScan, GATED_DELTA_DTYPES,
    },
    Array, DType,
};

use crate::{
    error::{invalid, unsupported},
    tensor::native,
    RocmContext, RocmNeuralBackend, RocmTensor,
};

/// The scan's chunk schedule: one kernel for every admitted sequence. The
/// kernel needs no intermediate state. Besides the returned state and
/// output, a projected scan of two or more positions holds its prepared
/// rows until the call returns.
pub(crate) const SCAN: ChunkedGatedDeltaScan = ChunkedGatedDeltaScan {
    single_kernel_limit: u32::MAX,
    medium_limit: u32::MAX,
    medium_chunk: NonZeroU32::MAX,
    long_chunk: NonZeroU32::MAX,
};

pub(crate) fn gated_delta_scan(
    input: GatedDeltaScanInput<'_, RocmTensor>,
    context: &RocmContext,
) -> Result<GatedDeltaScanOutput<RocmTensor>, Error> {
    let GatedDeltaScanInput {
        query,
        key,
        value,
        log_decay,
        beta,
        initial_state,
    } = input;
    let (query, key, value) = (
        query.logical(context)?,
        key.logical(context)?,
        value.logical(context)?,
    );
    let (log_decay, beta) = (log_decay.logical(context)?, beta.logical(context)?);
    let [query, key, value, log_decay, beta] = [&*query, &*key, &*value, &*log_decay, &*beta];
    let state = initial_state
        .map(|state| state.logical(context))
        .transpose()?;
    let shape = query.array().shape();
    if shape.len() != 4 || value.rank() != 4 {
        return Err(invalid(format!(
            "gated-delta scan expects rank-four query and value, got {:?} and {:?}",
            query.array().shape(),
            value.array().shape()
        )));
    }
    if shape.contains(&0) || value.array().shape().contains(&0) {
        return Err(invalid(format!(
            "gated-delta scan requires nonzero dimensions, got query {:?} and value {:?}",
            shape,
            value.array().shape()
        )));
    }
    let expanded = expand_query_heads(query, key, value, context)?;
    let (query, key) = match &expanded {
        Some((query, key)) => (query, key),
        None => (query, key),
    };
    let shape = query.array().shape();
    for operand in [query, key, value, log_decay, beta] {
        if !matches!(operand.dtype(), DType::F32 | DType::F16 | DType::BF16) {
            return Err(unsupported(format!(
                "the ROCm gated-delta scan reads F32, F16 and BF16 inputs, got {}",
                operand.dtype()
            )));
        }
    }
    let lanes = context.device().info().warp_size;
    let vector_decay = log_decay.array().shape() == shape;
    GatedDeltaKernel::for_shape(lanes, shape[3], vector_decay)
        .map_err(|error| unsupported(format!("the ROCm gated-delta scan: {error}")))?;
    let (state, output) = Array::gated_delta_scan(
        context.stream(),
        &GatedDeltaScan {
            query: query.array(),
            key: key.array(),
            value: value.array(),
            log_decay: log_decay.array(),
            beta: beta.array(),
            state: state.as_deref().map(RocmTensor::array),
        },
    )
    .map_err(native(context, "gated_delta_scan"))?;
    Ok(GatedDeltaScanOutput {
        state: RocmTensor::from_array(state)?,
        output: RocmTensor::from_array(output)?,
    })
}

/// Queries and keys of a grouped scan (fewer query/key heads than value
/// heads; adjacent value heads share one query/key head) expanded to the
/// value heads with [`NeuralBackend::expand_heads`], so the kernel reads
/// equal head axes; `None` when the head counts are already equal.
fn expand_query_heads(
    query: &RocmTensor,
    key: &RocmTensor,
    value: &RocmTensor,
    context: &RocmContext,
) -> Result<Option<(RocmTensor, RocmTensor)>, Error> {
    let heads = |tensor: &RocmTensor| tensor.shape().get(2).copied().unwrap_or(0);
    let (source_heads, target_heads) = (heads(query), heads(value));
    if source_heads == target_heads {
        return Ok(None);
    }
    if key.shape() != query.shape() {
        return Err(invalid(format!(
            "gated-delta scan expects keys shaped as the queries, got {:?} and {:?}",
            key.shape(),
            query.shape()
        )));
    }
    let expansion = HeadExpansion {
        axis: 2,
        source_heads,
        target_heads,
    };
    Ok(Some((
        RocmNeuralBackend::expand_heads(query, expansion, context)?,
        RocmNeuralBackend::expand_heads(key, expansion, context)?,
    )))
}

/// [`oi_kit_inference_nn::NeuralBackend::projected_gated_delta_scan`] through
/// `saferocm`'s projected scan (one launch, two for longer sequences), whose
/// values are those of
/// the composition's launches for finite values, NaN results staying NaN
/// (see [`Array::projected_gated_delta_scan`]);
/// `None` outside its class: inputs other than F32, F16 or BF16, key widths
/// above the kernel's register budget, or an L2 normalization whose lanes
/// exceed a wavefront.
pub(crate) fn projected_gated_delta_scan(
    input: &ProjectedGatedDeltaScanInput<'_, RocmTensor>,
    context: &RocmContext,
) -> Result<Option<GatedDeltaScanOutput<RocmTensor>>, Error> {
    let geometry = input.geometry;
    let operands = [
        input.mixed.logical(context)?,
        input.update.logical(context)?,
        input.decay.logical(context)?,
        input.decay_bias.logical(context)?,
        input.transition.logical(context)?,
    ];
    if operands
        .iter()
        .any(|operand| !GATED_DELTA_DTYPES.contains(&operand.dtype()))
    {
        return Ok(None);
    }
    let [mixed, update, decay, decay_bias, transition] = &operands;
    let state = input
        .initial_state
        .map(|state| state.logical(context))
        .transpose()?;
    let lanes = context.device().info().warp_size;
    let (key_dim, value_dim) = (
        geometry.key_dimensions() as usize,
        geometry.value_dimensions() as usize,
    );
    if ProjectedGatedDeltaKernel::for_shape(lanes, key_dim, value_dim).is_err() {
        return Ok(None);
    }
    let scan = Array::projected_gated_delta_scan(
        context.stream(),
        &ProjectedGatedDeltaScan {
            mixed: mixed.array(),
            update: update.array(),
            decay: decay.array(),
            decay_bias: decay_bias.array(),
            transition: transition.array(),
            state: state.as_deref().map(RocmTensor::array),
            key_heads: geometry.key_heads() as usize,
            key_dim,
            value_heads: geometry.value_heads() as usize,
            value_dim,
            epsilon: input.l2_epsilon,
            arithmetic: match input.arithmetic {
                GatedDeltaScanArithmetic::LogTransition => {
                    ProjectedGatedDeltaArithmetic::LogTransition
                }
                GatedDeltaScanArithmetic::NegativeTransition => {
                    ProjectedGatedDeltaArithmetic::NegativeTransition
                }
            },
        },
    )
    .map_err(native(context, "projected_gated_delta_scan"))?;
    scan.map(|(state, output)| {
        Ok(GatedDeltaScanOutput {
            state: RocmTensor::from_array(state)?,
            output: RocmTensor::from_array(output)?,
        })
    })
    .transpose()
}
