//! The gated-delta scan from projected and convolved mixer inputs.

use crate::{
    Error, GatedDeltaHeadGeometry, GatedDeltaScanInput, GatedDeltaScanOutput, Index, NeuralBackend,
    Tensor, TensorElementType,
};

/// Normalization, transition and scaling convention of a projected
/// gated-delta scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GatedDeltaScanArithmetic {
    /// Queries and keys divided by `sqrt(sum of squares + epsilon)`, the
    /// query scaled before the scan, and the transition stored as a log
    /// magnitude, used as `-exp(transition)`.
    LogTransition,
    /// Queries and keys RMS-normalized without a weight, with the epsilon
    /// divided by the key dimensions, then scaled: `x / sqrt(sum of squares
    /// plus epsilon)` in two FP32 steps. The scan output is scaled, and the
    /// transition is stored as the negative value it is used as.
    NegativeTransition,
}

/// Inputs of [`NeuralBackend::projected_gated_delta_scan`].
#[derive(Debug, Clone, Copy)]
pub struct ProjectedGatedDeltaScanInput<'a, T> {
    /// Convolved component-major projection `[batch, sequence, qkv width]`:
    /// queries, keys, then values of `geometry`. Batch and sequence must be nonempty.
    pub mixed: &'a T,
    /// Update projection `[batch, sequence, value heads]`, before the
    /// sigmoid.
    pub update: &'a T,
    /// Decay projection `[batch, sequence, value heads]`, before the bias
    /// and softplus.
    pub decay: &'a T,
    /// Per-value-head decay bias.
    pub decay_bias: &'a T,
    /// Per-value-head transition in the convention of `arithmetic`.
    pub transition: &'a T,
    /// Optional FP32 recurrent state.
    pub initial_state: Option<&'a T>,
    /// Query/key and value head axes of `mixed`.
    pub geometry: GatedDeltaHeadGeometry,
    /// Finite, positive normalization epsilon. It must remain positive after
    /// division by the key dimension for `NegativeTransition`.
    pub l2_epsilon: f32,
    /// Normalization, transition and scaling convention.
    pub arithmetic: GatedDeltaScanArithmetic,
}

/// The composition [`NeuralBackend::projected_gated_delta_scan`] stands for:
/// queries and keys are sliced from `mixed`, widened to FP32, normalized as
/// `arithmetic` states and keep their own head axis (adjacent value heads
/// share one query/key head, as [`GatedDeltaScanInput`] states); the update passes
/// through a sigmoid; the decay is widened to FP32, biased, passed through
/// softplus and multiplied by the transition; then
/// [`NeuralBackend::gated_delta_scan`] runs, and its output is scaled under
/// [`GatedDeltaScanArithmetic::NegativeTransition`]. The scale is
/// `1 / sqrt(key dimensions)`.
pub fn compose_projected_gated_delta_scan<B: NeuralBackend>(
    input: ProjectedGatedDeltaScanInput<'_, B::Tensor>,
    context: &<B::Tensor as Tensor>::Context,
) -> Result<GatedDeltaScanOutput<B::Tensor>, Error> {
    let ProjectedGatedDeltaScanInput {
        mixed,
        update,
        decay,
        decay_bias,
        transition,
        initial_state,
        geometry,
        l2_epsilon,
        arithmetic,
    } = input;
    let shape = mixed.shape();
    if shape.len() != 3 || shape[0] <= 0 || shape[1] <= 0 || shape[2] != geometry.qkv_width()? {
        return Err(Error::backend(format!(
            "projected gated-delta scan expects nonempty [batch, sequence, {}], got {shape:?}",
            geometry.qkv_width()?
        )));
    }
    let (batch, sequence) = (shape[0], shape[1]);
    let (key_width, value_width) = (geometry.key_width(), geometry.value_width());
    let slice = |start: i32, end: i32| {
        mixed.index(
            &[Index::Full, Index::Full, Index::Range(start, end)],
            context,
        )
    };
    let key_heads = [
        batch,
        sequence,
        geometry.key_heads(),
        geometry.key_dimensions(),
    ];
    let head_dim = geometry.key_dimensions() as f32;
    let epsilon = match arithmetic {
        GatedDeltaScanArithmetic::LogTransition => l2_epsilon,
        GatedDeltaScanArithmetic::NegativeTransition => l2_epsilon / head_dim,
    };
    crate::operation_geometry::NormalizationGeometry::new(&key_heads, epsilon)?;
    let query = slice(0, key_width)?
        .reshape(&key_heads, context)?
        .cast_float(TensorElementType::F32, context)?;
    let key = slice(key_width, 2 * key_width)?
        .reshape(&key_heads, context)?
        .cast_float(TensorElementType::F32, context)?;
    let value = slice(2 * key_width, 2 * key_width + value_width)?.reshape(
        &[
            batch,
            sequence,
            geometry.value_heads(),
            geometry.value_dimensions(),
        ],
        context,
    )?;
    let scale = head_dim.sqrt().recip();
    let normalize = |value| match arithmetic {
        GatedDeltaScanArithmetic::LogTransition => B::l2_normalize(value, epsilon, context),
        GatedDeltaScanArithmetic::NegativeTransition => {
            B::rms_norm_without_weight(value, epsilon, context)?.multiply_scalar(scale, context)
        }
    };
    let query = normalize(&query)?;
    let query = match arithmetic {
        GatedDeltaScanArithmetic::LogTransition => query.multiply_scalar(scale, context)?,
        GatedDeltaScanArithmetic::NegativeTransition => query,
    };
    let key = normalize(&key)?;
    let beta = B::sigmoid(update.clone(), context)?;
    let decay_bias = decay_bias
        .cast_float(TensorElementType::F32, context)?
        .reshape(&[1, 1, geometry.value_heads()], context)?;
    let transition = transition.cast_float(TensorElementType::F32, context)?;
    let transition = match arithmetic {
        GatedDeltaScanArithmetic::LogTransition => {
            B::exp(transition, context)?.multiply_scalar(-1.0, context)?
        }
        GatedDeltaScanArithmetic::NegativeTransition => transition,
    };
    let decay = B::softplus(
        decay
            .cast_float(TensorElementType::F32, context)?
            .add(&decay_bias, context)?,
        1.0,
        context,
    )?
    .multiply(&transition, context)?;
    let scan = B::gated_delta_scan(
        GatedDeltaScanInput {
            query: &query,
            key: &key,
            value: &value,
            log_decay: &decay,
            beta: &beta,
            initial_state,
        },
        context,
    )?;
    let output = match arithmetic {
        GatedDeltaScanArithmetic::LogTransition => scan.output,
        GatedDeltaScanArithmetic::NegativeTransition => {
            scan.output.multiply_scalar(scale, context)?
        }
    };
    Ok(GatedDeltaScanOutput {
        state: scan.state,
        output,
    })
}
