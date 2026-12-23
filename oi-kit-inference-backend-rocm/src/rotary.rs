//! Rotary position encoding.
//!
//! Offsets run the fused `saferocm` kernel: one launch, angles formed on the
//! device from the position and an inverse-frequency table that is uploaded
//! once (per operator for explicit frequencies, per context for generated
//! ones). Explicit cosine and sine tables are applied by elementwise
//! composition.
//!
//! Arithmetic mapping: `RecurrentFloat32` advances F32 angles by repeated
//! multiplication exactly as the neutral recurrent tables do and fuses each
//! update; `RecurrentFloat32Paired` runs the same kernel, as this path has no
//! paired platform sine and cosine; `Native` forms each angle directly from
//! the F32 table and computes F32 products with one rounding;
//! `Float32Products`, `InputTableFloat32Products` and `InputProducts` round
//! tables and products as their names say.

use oi_kit_inference_nn::{
    Error, Index, Parameterized, PreparedRotaryAlgorithm, PreparedRotarySpec, RotaryArithmetic,
    RotaryOperator, RotaryPosition, Tensor,
};
use saferocm::{
    array::{RotaryAngles, RotaryParams, RotaryRounding},
    Array,
};

use crate::{
    device::TableKey,
    error::invalid,
    tensor::{compute_dtype, native, require_float, size, wrap},
    RocmContext, RocmTensor,
};

/// The generated inverse frequencies `base^(-2 i / dims)` of `dims`
/// rotated features, cached per context.
fn generated_table(base: f32, dims: usize, context: &RocmContext) -> Result<Array, Error> {
    let key = TableKey::RotaryFrequencies {
        base_bits: base.to_bits(),
        dims,
    };
    context.table(key, || {
        let table: Vec<f32> = (0..dims / 2)
            .map(|i| base.powf(-2. * i as f32 / dims as f32))
            .collect();
        Array::from_slice(context.stream(), &[dims / 2], &table)
            .map_err(native(context, "upload rotary frequencies"))
    })
}

/// How [`apply`] forms angles.
enum Angles<'a> {
    Table(&'a Array),
    Recurrent { base: f32 },
}

struct Application {
    dims: i32,
    adjacent: bool,
    scale: f32,
    amplitude: f32,
    rounding: RotaryRounding,
}

fn params(
    input: &RocmTensor,
    angles: Angles<'_>,
    application: &Application,
    offset: i32,
) -> Result<(RotaryParams, Option<f32>), Error> {
    require_float(input, "rotary position encoding")?;
    let dims = size(application.dims)?;
    let rank = input.rank();
    if rank < 2 || dims == 0 || dims % 2 != 0 || dims > input.array().shape()[rank - 1] {
        return Err(invalid("invalid rotary tensor geometry"));
    }
    if !application.scale.is_finite() {
        return Err(invalid("invalid rotary base or position scale"));
    }
    let step = match angles {
        Angles::Table(_) => None,
        Angles::Recurrent { base } => Some(base.powf(-2. / dims as f32)),
    };
    Ok((
        RotaryParams {
            dims,
            adjacent: application.adjacent,
            offset: i64::from(offset),
            scale: application.scale,
            amplitude: application.amplitude,
            rounding: application.rounding,
        },
        step,
    ))
}

fn device_angles<'a>(angles: &Angles<'a>, step: Option<f32>) -> RotaryAngles<'a> {
    match (angles, step) {
        (Angles::Table(table), _) => RotaryAngles::Table(table),
        (Angles::Recurrent { .. }, step) => RotaryAngles::Recurrent {
            step: step.unwrap_or(0.0),
        },
    }
}

fn apply(
    input: &RocmTensor,
    angles: Angles<'_>,
    application: &Application,
    offset: i32,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    let (params, step) = params(input, angles_ref(&angles), application, offset)?;
    wrap(
        input
            .array()
            .rotary(context.stream(), device_angles(&angles, step), &params),
        context,
        "rotary position encoding",
    )
}

/// [`apply`] to two inputs of one dtype in one launch.
fn apply_pair(
    first: &RocmTensor,
    second: &RocmTensor,
    angles: Angles<'_>,
    application: &Application,
    offset: i32,
    context: &RocmContext,
) -> Result<(RocmTensor, RocmTensor), Error> {
    let (params, step) = params(first, angles_ref(&angles), application, offset)?;
    self::params(second, angles_ref(&angles), application, offset)?;
    let (a, b) = first
        .array()
        .rotary_pair(
            context.stream(),
            second.array(),
            device_angles(&angles, step),
            &params,
        )
        .map_err(native(context, "rotary position encoding"))?;
    Ok((
        wrap(Ok(a), context, "rotary position encoding")?,
        wrap(Ok(b), context, "rotary position encoding")?,
    ))
}

fn angles_ref<'a>(angles: &Angles<'a>) -> Angles<'a> {
    match angles {
        Angles::Table(table) => Angles::Table(table),
        Angles::Recurrent { base } => Angles::Recurrent { base: *base },
    }
}

/// The `Tensor::rope` contract: generated frequencies, native arithmetic.
pub(crate) fn rope(
    input: &RocmTensor,
    dimensions: i32,
    traditional: bool,
    base: f32,
    scale: f32,
    offset: i32,
    context: &RocmContext,
) -> Result<RocmTensor, Error> {
    if !base.is_finite() || base <= 0. || !scale.is_finite() {
        return Err(invalid("invalid rotary base or position scale"));
    }
    let application = Application {
        dims: dimensions,
        adjacent: traditional,
        scale,
        amplitude: 1.0,
        rounding: RotaryRounding::Float,
    };
    let table = generated_table(base, size(dimensions)?, context)?;
    apply(input, Angles::Table(&table), &application, offset, context)
}

/// The model's rotary-position operator.
#[derive(Clone, Debug, Parameterized)]
#[parameterized(tensor = "RocmTensor")]
pub struct RocmRotary {
    #[parameter(skip)]
    spec: PreparedRotarySpec,
    #[parameter(skip)]
    scale: f32,
    #[parameter(skip)]
    amplitude: f32,
    /// Explicit inverse frequencies on the device; `None` for the generated
    /// schedule.
    #[parameter(skip)]
    table: Option<Array>,
}

impl RocmRotary {
    pub(crate) fn new(spec: PreparedRotarySpec, context: &RocmContext) -> Result<Self, Error> {
        let frequencies = spec.frequencies()?;
        let amplitude = match spec.algorithm {
            PreparedRotaryAlgorithm::Yarn { amplitude, .. } => amplitude,
            _ => 1.0,
        };
        let table = frequencies
            .inverse_frequencies
            .map(|table| {
                Array::from_slice(context.stream(), &[table.len()], &table)
                    .map_err(native(context, "upload rotary frequencies"))
            })
            .transpose()?;
        if table.is_none() {
            generated_table(spec.base, size(spec.dimensions)?, context)?;
        }
        Ok(Self {
            spec,
            scale: frequencies.position_scale,
            amplitude,
            table,
        })
    }

    fn offset(
        &self,
        input: &RocmTensor,
        offset: i32,
        context: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        self.offset_with(input, None, offset, context)
            .map(|(output, _)| output)
    }

    /// The offset rotation of `input` and, in the same launch, of `second`.
    fn offset_with(
        &self,
        input: &RocmTensor,
        second: Option<&RocmTensor>,
        offset: i32,
        context: &RocmContext,
    ) -> Result<(RocmTensor, Option<RocmTensor>), Error> {
        let spec = &self.spec;
        let recurrent = spec.arithmetic.is_recurrent();
        let rounding = match spec.arithmetic {
            RotaryArithmetic::InputProducts | RotaryArithmetic::VectorInputProducts => {
                RotaryRounding::InputProducts
            }
            RotaryArithmetic::InputTableFloat32Products => RotaryRounding::InputTable,
            RotaryArithmetic::Native
            | RotaryArithmetic::Float32Products
            | RotaryArithmetic::RecurrentFloat32
            | RotaryArithmetic::RecurrentFloat32Paired => RotaryRounding::Float,
        };
        let application = Application {
            dims: spec.dimensions,
            adjacent: spec.traditional,
            scale: self.scale,
            amplitude: self.amplitude,
            rounding,
        };
        let generated;
        let angles = if recurrent {
            Angles::Recurrent { base: spec.base }
        } else {
            Angles::Table(match &self.table {
                Some(table) => table,
                None => {
                    generated = generated_table(spec.base, size(spec.dimensions)?, context)?;
                    &generated
                }
            })
        };
        match second {
            None => Ok((apply(input, angles, &application, offset, context)?, None)),
            Some(second) => {
                let (a, b) = apply_pair(input, second, angles, &application, offset, context)?;
                Ok((a, Some(b)))
            }
        }
    }

    /// Explicit cosine and sine tables `[tokens, dims]` or
    /// `[batch, tokens, dims]` for an input `[batch, heads, tokens, width]`.
    fn embeddings(
        &self,
        input: &RocmTensor,
        cosine: &RocmTensor,
        sine: &RocmTensor,
        context: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        require_float(input, "rotary position encoding")?;
        let &[batch, _, tokens, width] = input.shape() else {
            return Err(invalid("explicit rotary requires a rank-four input"));
        };
        let dims = self.spec.dimensions;
        if dims <= 0 || dims % 2 != 0 || dims > width {
            return Err(invalid("invalid explicit rotary width"));
        }
        let table = |value: &RocmTensor| -> Result<RocmTensor, Error> {
            let value = match *value.shape() {
                [n, d] if n == tokens && d == dims => value.reshape(&[1, tokens, dims], context)?,
                [b, n, d] if (b == 1 || b == batch) && n == tokens && d == dims => value.clone(),
                _ => return Err(invalid("invalid explicit rotary embedding geometry")),
            };
            value.expand_dims(1, context)
        };
        let (cosine, sine) = (table(cosine)?, table(sine)?);
        let dtype = input.dtype();
        let compute = compute_dtype(dtype);
        let arithmetic = self.spec.arithmetic;
        let round_table = matches!(
            arithmetic,
            RotaryArithmetic::InputProducts
                | RotaryArithmetic::VectorInputProducts
                | RotaryArithmetic::InputTableFloat32Products
        );
        let prepare = |value: &RocmTensor| -> Result<RocmTensor, Error> {
            let value = if round_table {
                value.cast_dtype(dtype, context)?
            } else {
                value.clone()
            };
            value.cast_dtype(compute, context)
        };
        let (cosine, sine) = (prepare(&cosine)?, prepare(&sine)?);
        let rotated = input
            .index(
                &[Index::Full, Index::Full, Index::Full, Index::Range(0, dims)],
                context,
            )?
            .cast_dtype(compute, context)?;
        let (first, second) = if self.spec.traditional {
            let pairs = rotated.reshape(&[batch, input.dim(1), tokens, dims / 2, 2], context)?;
            (
                pairs.index(
                    &[
                        Index::Full,
                        Index::Full,
                        Index::Full,
                        Index::Full,
                        Index::At(0),
                    ],
                    context,
                )?,
                pairs.index(
                    &[
                        Index::Full,
                        Index::Full,
                        Index::Full,
                        Index::Full,
                        Index::At(1),
                    ],
                    context,
                )?,
            )
        } else {
            let half = dims / 2;
            (
                rotated.index(
                    &[Index::Full, Index::Full, Index::Full, Index::Range(0, half)],
                    context,
                )?,
                rotated.index(
                    &[
                        Index::Full,
                        Index::Full,
                        Index::Full,
                        Index::Range(half, dims),
                    ],
                    context,
                )?,
            )
        };
        let negated = second.multiply_scalar(-1.0, context)?;
        let partner = if self.spec.traditional {
            RocmTensor::stack(&[negated, first], -1, context)?.reshape(rotated.shape(), context)?
        } else {
            RocmTensor::concatenate(&[negated, first], -1, context)?
        };
        let product = |x: &RocmTensor, table: &RocmTensor| -> Result<RocmTensor, Error> {
            let value = x.multiply(table, context)?;
            if arithmetic.rounds_input_products() {
                value
                    .cast_dtype(dtype, context)?
                    .cast_dtype(compute, context)
            } else {
                Ok(value)
            }
        };
        let sum = product(&rotated, &cosine)?.add(&product(&partner, &sine)?, context)?;
        let sum = sum.cast_dtype(dtype, context)?;
        if dims == width {
            return Ok(sum);
        }
        let tail = input.index(
            &[
                Index::Full,
                Index::Full,
                Index::Full,
                Index::Range(dims, width),
            ],
            context,
        )?;
        RocmTensor::concatenate(&[sum, tail], -1, context)
    }
}

impl RotaryOperator<RocmTensor> for RocmRotary {
    fn forward(
        &mut self,
        input: &RocmTensor,
        position: RotaryPosition<'_, RocmTensor>,
        context: &RocmContext,
    ) -> Result<RocmTensor, Error> {
        match position {
            RotaryPosition::Offset(offset) => self.offset(input, offset, context),
            RotaryPosition::Embeddings { .. } if self.spec.arithmetic.is_recurrent() => {
                Err(invalid("recurrent rotary requires an absolute offset"))
            }
            RotaryPosition::Embeddings { cosine, sine } => {
                self.embeddings(input, cosine, sine, context)
            }
        }
    }
    /// One launch for both at an offset when they share a float dtype;
    /// each output equals its own rotation.
    fn forward_pair(
        &mut self,
        queries: &RocmTensor,
        keys: &RocmTensor,
        position: RotaryPosition<'_, RocmTensor>,
        context: &RocmContext,
    ) -> Result<(RocmTensor, RocmTensor), Error> {
        match position {
            RotaryPosition::Offset(offset)
                if queries.dtype() == keys.dtype() && queries.dtype().is_float() =>
            {
                let (queries, keys) = self.offset_with(queries, Some(keys), offset, context)?;
                Ok((queries, keys.expect("a second rotation was requested")))
            }
            _ => Ok((
                self.forward(queries, position, context)?,
                self.forward(keys, position, context)?,
            )),
        }
    }
}
