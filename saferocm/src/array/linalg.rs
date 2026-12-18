//! Matrix products on arrays: batched `matmul` with broadcast batch
//! dimensions and `linear` projections, mapped onto [`Gemm`].
//!
//! The last two dimensions are the matrices (`A` is `[..., m, k]`, `B` is
//! `[..., k, n]`, `C` is `[..., m, n]`); the leading dimensions broadcast
//! between `A` and `B` and must equal `C`'s. Batch dimensions are merged
//! where every operand's strides allow it; the innermost merged batch
//! dimension becomes the strided batch of one GEMM call (stride 0 for a
//! broadcast operand) and any remaining outer batch dimensions are looped
//! with one call each. See the crate README for which layouts are copied.

use crate::completion::Completion;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::gemm::{
    accumulator_form_refused, stored, Gemm, GemmPath, Operand, Problem, MATRIX_INSTRUCTION_DTYPES,
};
use crate::gemv::GroupEpilogue;
use crate::stream::Stream;

use super::{
    broadcast_shapes, check_disjoint, element_count, gated_values, Array, BinaryOp, GatedParams,
    Layout, Scalar, LINALG_DTYPES,
};

impl Array {
    /// The batched matrix product of this `[..., m, k]` array with `rhs`
    /// (`[..., k, n]`), with broadcast batch dimensions, using
    /// [`Gemm::new`]'s default policy.
    pub fn matmul(&self, stream: &Stream, rhs: &Array) -> Result<Array> {
        Ok(Gemm::new(stream.device())
            .array_matmul(stream, self, rhs)?
            .0)
    }

    /// Writes `alpha * self @ rhs + beta * dst` into `dst` with
    /// [`Gemm::new`]'s default policy; see [`Gemm::array_matmul_into`].
    pub fn matmul_into(
        &self,
        stream: &Stream,
        rhs: &Array,
        dst: &mut Array,
        alpha: f32,
        beta: f32,
    ) -> Result<Completion> {
        Ok(Gemm::new(stream.device())
            .array_matmul_into(stream, self, rhs, dst, alpha, beta)?
            .0)
    }

    /// `self @ weightᵀ + bias` with [`Gemm::new`]'s default policy; see
    /// [`Gemm::linear`].
    pub fn linear(&self, stream: &Stream, weight: &Array, bias: Option<&Array>) -> Result<Array> {
        Ok(Gemm::new(stream.device())
            .linear(stream, self, weight, bias)?
            .0)
    }
}

impl Gemm {
    /// The batched matrix product `a @ b` as a new contiguous array of shape
    /// `[broadcast batch..., m, n]`. Operands have rank 2 or more and one of
    /// the dtypes in [`LINALG_DTYPES`].
    pub fn array_matmul(&self, stream: &Stream, a: &Array, b: &Array) -> Result<(Array, GemmPath)> {
        let shape = product_shape(a, b)?;
        let mut out = Array::empty_on(stream, a.dtype, &shape)?;
        let (_, path) = self.array_matmul_into(stream, a, b, &mut out, 1.0, 0.0)?;
        Ok((out, path))
    }

    /// Writes `alpha * a @ b + beta * c` into `c`, which may be any
    /// non-overlapping strided view and must not share bytes with `a` or
    /// `b`. With `beta == 0`, `c` is not read (NaN in `c` does not
    /// propagate). When hipBLASLt runs on more than one call (outer batch
    /// dimensions that do not merge), the returned path is the fallback
    /// if any call fell back. Under [`GemmPolicy::MatrixInstructionOrder`]
    /// an F16 or BF16 product may write an F32 `c`: the accumulator form,
    /// which stores `alpha * acc + beta * c + bias` without rounding it to
    /// the operands' dtype.
    ///
    /// [`GemmPolicy::MatrixInstructionOrder`]: crate::GemmPolicy::MatrixInstructionOrder
    pub fn array_matmul_into(
        &self,
        stream: &Stream,
        a: &Array,
        b: &Array,
        c: &mut Array,
        alpha: f32,
        beta: f32,
    ) -> Result<(Completion, GemmPath)> {
        self.product(stream, a, b, c, alpha, beta, None)
    }

    /// The affine projection `input @ weightᵀ + bias` for `input`
    /// `[..., in]`, `weight` `[out, in]` and `bias` `[out]`, as a new
    /// contiguous `[..., out]` array. hipBLASLt adds the bias in its
    /// epilogue, the fallback kernel in its store; either rounds once.
    pub fn linear(
        &self,
        stream: &Stream,
        input: &Array,
        weight: &Array,
        bias: Option<&Array>,
    ) -> Result<(Array, GemmPath)> {
        let (lhs, rhs, bias, shape) = linear_operands(stream, input, weight, bias)?;
        let out = Array::empty_on(stream, input.dtype, &shape)?;
        let mut target = out.reshape(&product_shape(&lhs, &rhs)?)?;
        let (_, path) = self.product(stream, &lhs, &rhs, &mut target, 1.0, 0.0, bias.as_ref())?;
        Ok((out, path))
    }

    /// Writes [`Gemm::linear`]'s projection into `out` (`[..., out]`, a view
    /// that can take the product's shape), of the input's dtype or, as the
    /// accumulator form of [`Gemm::array_matmul_into`], F32.
    pub fn linear_into(
        &self,
        stream: &Stream,
        input: &Array,
        weight: &Array,
        bias: Option<&Array>,
        out: &mut Array,
    ) -> Result<(Completion, GemmPath)> {
        let (lhs, rhs, bias, shape) = linear_operands(stream, input, weight, bias)?;
        if out.shape() != shape.as_slice() {
            return Err(Error::ShapeMismatch {
                op: "linear output",
                lhs: out.shape().to_vec(),
                rhs: shape,
            });
        }
        let mut target = out.reshape(&product_shape(&lhs, &rhs)?).map_err(|_| {
            Error::InvalidArgument(
                "linear_into: the output view cannot take the product's shape".into(),
            )
        })?;
        self.product(stream, &lhs, &rhs, &mut target, 1.0, 0.0, bias.as_ref())
    }

    #[allow(clippy::too_many_arguments)]
    fn product(
        &self,
        stream: &Stream,
        a: &Array,
        b: &Array,
        c: &mut Array,
        alpha: f32,
        beta: f32,
        bias: Option<&Array>,
    ) -> Result<(Completion, GemmPath)> {
        let dtype = a.dtype;
        if !LINALG_DTYPES.contains(&dtype) {
            return Err(Error::UnsupportedDType {
                op: "matmul",
                dtype,
            });
        }
        expect_dtype("matmul", dtype, b.dtype)?;
        let accumulator_form = c.dtype == DType::F32 && MATRIX_INSTRUCTION_DTYPES.contains(&dtype);
        if accumulator_form && !self.policy().matrix_instruction(dtype) {
            return Err(accumulator_form_refused(dtype, c.dtype));
        }
        if !accumulator_form {
            expect_dtype("matmul", dtype, c.dtype)?;
        }
        for array in [a, b, &*c].into_iter().chain(bias) {
            array.check_device(stream)?;
        }
        self.device().same_as(stream.device())?;
        let shape = product_shape(a, b)?;
        if c.shape() != shape.as_slice() {
            return Err(Error::ShapeMismatch {
                op: "matmul output",
                lhs: c.shape().to_vec(),
                rhs: shape,
            });
        }
        check_disjoint(
            "matmul",
            c,
            &[a, b].into_iter().chain(bias).collect::<Vec<_>>(),
        )?;
        let rank = shape.len();
        let (m, n, k) = (shape[rank - 2], shape[rank - 1], a.shape()[a.rank() - 1]);
        let matrix_instruction = self.policy().matrix_instruction(dtype);
        if matrix_instruction {
            crate::wmma::order(self.device())?;
        }
        if c.element_count() == 0 {
            return Ok((Completion::ready(), empty_path()));
        }
        // The matrix instruction kernels run an empty reduction as zero
        // steps, so their epilogue computes it in the documented order.
        if k == 0 && !matrix_instruction {
            return self.empty_reduction(stream, c, beta, bias);
        }

        if self.policy().matrix_vector(m, n)? {
            // The matrix-vector kernel reads every operand through its own
            // strides and writes `c` in place.
            let view = |array: &Array, rows: usize, cols: usize| -> Result<Array> {
                Ok(array.with_layout(
                    array
                        .layout
                        .broadcast_to(&operand_shape(&shape, rows, cols))?,
                ))
            };
            let (a, b) = (view(a, m, k)?, view(b, k, n)?);
            let c_view = c.clone();
            return self.launch(stream, &a, &b, &c_view, alpha, beta, bias);
        }
        let canonical = |array: &Array, rows: usize, cols: usize| -> Result<Array> {
            let layout = array
                .layout
                .broadcast_to(&operand_shape(&shape, rows, cols))?;
            if has_form(&layout, false) {
                Ok(array.with_layout(layout))
            } else {
                let copy = array.contiguous(stream)?;
                Ok(copy.with_layout(
                    copy.layout
                        .broadcast_to(&operand_shape(&shape, rows, cols))?,
                ))
            }
        };
        let a = canonical(a, m, k)?;
        let b = canonical(b, k, n)?;
        if has_form(&c.layout, true) {
            let c_view = c.clone();
            return self.launch(stream, &a, &b, &c_view, alpha, beta, bias);
        }
        if bias.is_none() {
            let swapped = |array: &Array| array.layout.swap_axes(rank - 2, rank - 1);
            let ct = swapped(c)?;
            if has_form(&ct, true) {
                let (bt, at) = (b.with_layout(swapped(&b)?), a.with_layout(swapped(&a)?));
                return self.launch(stream, &bt, &at, &c.with_layout(ct), alpha, beta, None);
            }
        }
        let mut temp = Array::empty_on(stream, dtype, c.shape())?;
        if beta != 0.0 {
            c.copy_into(stream, &mut temp)?;
        }
        let (_, path) = self.launch(stream, &a, &b, &temp, alpha, beta, bias)?;
        Ok((temp.copy_into(stream, c)?, path))
    }

    /// `c = beta * c (+ bias)` for an empty reduction dimension.
    fn empty_reduction(
        &self,
        stream: &Stream,
        c: &mut Array,
        beta: f32,
        bias: Option<&Array>,
    ) -> Result<(Completion, GemmPath)> {
        let mut completion = if beta == 0.0 {
            c.fill(stream, Scalar::F64(0.0))?
        } else {
            let source = c.clone();
            source.binary_scalar_into(stream, BinaryOp::Mul, Scalar::F64(f64::from(beta)), c)?
        };
        if let Some(bias) = bias {
            let source = c.clone();
            completion = source.binary_into(stream, BinaryOp::Add, bias, c)?;
        }
        Ok((completion, empty_path()))
    }

    /// Issues the GEMM calls for operands already broadcast to the product
    /// shape: for the matrix-vector kernel with any strides, otherwise `a`
    /// and `b` with a column-major form and non-negative batch strides, and
    /// `c` with unit column stride.
    #[allow(clippy::too_many_arguments)]
    fn launch(
        &self,
        stream: &Stream,
        a: &Array,
        b: &Array,
        c: &Array,
        alpha: f32,
        beta: f32,
        bias: Option<&Array>,
    ) -> Result<(Completion, GemmPath)> {
        let shape = c.shape();
        let rank = shape.len();
        let (m, n, k) = (shape[rank - 2], shape[rank - 1], a.shape()[rank - 1]);
        let layouts = [a.layout, b.layout, c.layout];
        let (dims, strides) = merge_batch(&shape[..rank - 2], &layouts);
        let (inner, inner_strides) = match dims.last() {
            Some(&dim) => (
                dim,
                [
                    strides[0][dims.len() - 1],
                    strides[1][dims.len() - 1],
                    strides[2][dims.len() - 1],
                ],
            ),
            None => (1, [0; 3]),
        };
        let outer = &dims[..dims.len().saturating_sub(1)];
        let count: usize = outer.iter().product();
        let mut completion = Completion::ready();
        let mut result: Option<GemmPath> = None;
        let mut index = vec![0usize; outer.len()];
        for _ in 0..count {
            let offset = |operand: usize| -> usize {
                let base = layouts[operand].offset() as i64;
                let shift: i64 = index
                    .iter()
                    .zip(&strides[operand])
                    .map(|(&i, &s)| i as i64 * s)
                    .sum();
                (base + shift) as usize
            };
            let problem = Problem {
                dtype: a.dtype,
                out: c.dtype,
                m,
                n,
                k,
                batch: inner,
                a: operand(a, offset(0), inner_strides[0]),
                b: operand(b, offset(1), inner_strides[1]),
                c: operand(c, offset(2), inner_strides[2]),
                alpha,
                beta,
                bias: bias.map(|bias| (&bias.buffer, bias.layout.offset())),
            };
            let (done, path) = self.run(stream, &problem)?;
            completion = done;
            if result.is_none() || result == Some(GemmPath::HipBlasLt) {
                result = Some(path);
            }
            for d in (0..index.len()).rev() {
                index[d] += 1;
                if index[d] < outer[d] {
                    break;
                }
                index[d] = 0;
            }
        }
        Ok((completion, result.unwrap_or(GemmPath::HipBlasLt)))
    }
}

/// The operands of [`Gemm::linear`]: the input as rows (flattened where
/// its layout allows), the transposed weight, the contiguous bias and the
/// output shape.
fn linear_operands(
    stream: &Stream,
    input: &Array,
    weight: &Array,
    bias: Option<&Array>,
) -> Result<(Array, Array, Option<Array>, Vec<usize>)> {
    if input.rank() == 0 || weight.rank() != 2 {
        return Err(Error::ShapeMismatch {
            op: "linear",
            lhs: input.shape().to_vec(),
            rhs: weight.shape().to_vec(),
        });
    }
    let features = weight.shape()[0];
    let mut shape = input.shape().to_vec();
    *shape.last_mut().expect("rank checked") = features;
    let bias = match bias {
        Some(bias) => {
            if bias.shape() != [features] {
                return Err(Error::ShapeMismatch {
                    op: "linear bias",
                    lhs: bias.shape().to_vec(),
                    rhs: vec![features],
                });
            }
            expect_dtype("linear bias", input.dtype, bias.dtype)?;
            Some(bias.contiguous(stream)?)
        }
        None => None,
    };
    let inner = input.shape()[input.rank() - 1];
    let rows = element_count(&shape[..shape.len() - 1])?;
    let lhs = match input.reshape(&[rows, inner]) {
        Ok(flat) => flat,
        Err(_) => input.clone(),
    };
    let rhs = weight.transpose(0, 1)?;
    Ok((lhs, rhs, bias, shape))
}

/// The GEMM operand for `array`'s last two dimensions at element
/// `offset` with batch stride `batch`.
fn operand(array: &Array, offset: usize, batch: i64) -> Operand<'_> {
    let strides = array.layout.strides();
    let rank = strides.len();
    Operand {
        buffer: &array.buffer,
        offset,
        row: strides[rank - 2],
        col: strides[rank - 1],
        batch,
    }
}

fn empty_path() -> GemmPath {
    GemmPath::Fallback("empty product".into())
}

fn expect_dtype(op: &'static str, expected: DType, found: DType) -> Result<()> {
    if expected != found {
        return Err(Error::DTypeMismatch {
            op,
            expected,
            found,
        });
    }
    Ok(())
}

/// The shape of `a @ b`: broadcast batch dimensions, then `[m, n]`.
fn product_shape(a: &Array, b: &Array) -> Result<Vec<usize>> {
    let mismatch = || Error::ShapeMismatch {
        op: "matmul",
        lhs: a.shape().to_vec(),
        rhs: b.shape().to_vec(),
    };
    if a.rank() < 2 || b.rank() < 2 {
        return Err(mismatch());
    }
    let (ar, br) = (a.rank(), b.rank());
    if a.shape()[ar - 1] != b.shape()[br - 2] {
        return Err(mismatch());
    }
    let mut shape = broadcast_shapes("matmul", &a.shape()[..ar - 2], &b.shape()[..br - 2])?;
    shape.extend([a.shape()[ar - 2], b.shape()[br - 1]]);
    Ok(shape)
}

fn operand_shape(product: &[usize], rows: usize, cols: usize) -> Vec<usize> {
    let mut shape = product[..product.len() - 2].to_vec();
    shape.extend([rows, cols]);
    shape
}

/// Whether hipBLASLt can address the layout's matrices without a copy:
/// non-negative batch strides and a column-major form ([`stored`]); for an
/// output (`output`), the form must have unit column stride.
fn has_form(layout: &Layout, output: bool) -> bool {
    let rank = layout.rank();
    let (shape, strides) = (layout.shape(), layout.strides());
    let batch_ok = shape[..rank - 2]
        .iter()
        .zip(strides)
        .all(|(&dim, &stride)| dim <= 1 || stride >= 0);
    let form = stored(
        shape[rank - 2],
        shape[rank - 1],
        strides[rank - 2],
        strides[rank - 1],
    );
    batch_ok
        && match form {
            Some((transposed, _)) => !(output && transposed),
            None => false,
        }
}

/// Batch dimensions with size-1 dimensions dropped and adjacent dimensions
/// merged where all three operands allow it, with each operand's strides.
fn merge_batch(shape: &[usize], layouts: &[Layout; 3]) -> (Vec<usize>, [Vec<i64>; 3]) {
    let mut dims: Vec<usize> = Vec::new();
    let mut strides: [Vec<i64>; 3] = Default::default();
    for (d, &dim) in shape.iter().enumerate() {
        if dim == 1 {
            continue;
        }
        let mergeable = !dims.is_empty()
            && layouts.iter().enumerate().all(|(o, layout)| {
                strides[o].last() == Some(&layout.strides()[d].saturating_mul(dim as i64))
            });
        if mergeable {
            *dims.last_mut().expect("non-empty") *= dim;
            for (o, layout) in layouts.iter().enumerate() {
                *strides[o].last_mut().expect("non-empty") = layout.strides()[d];
            }
        } else {
            dims.push(dim);
            for (o, layout) in layouts.iter().enumerate() {
                strides[o].push(layout.strides()[d]);
            }
        }
    }
    (dims, strides)
}

/// One projection of [`Gemm::linear_rows`]: an `[out, in]` weight and an
/// optional `[out]` bias of the input's dtype.
#[derive(Clone, Copy, Debug)]
pub struct RowProjection<'a> {
    pub weight: &'a Array,
    pub bias: Option<&'a Array>,
}

/// What [`Gemm::linear_rows`] stores.
#[derive(Clone, Copy, Debug)]
pub enum RowEpilogue<'a> {
    /// Each projection's `input @ weightᵀ + bias`, one array per
    /// projection (at most [`MAX_ROW_PROJECTIONS`]).
    Plain,
    /// `residual + (input @ weightᵀ + bias)` for one projection, the
    /// projection rounded to the dtype before the addition and the sum
    /// rounded once: the values of a separate projection followed by an
    /// elementwise addition. `residual` has the output's shape and dtype.
    Residual(&'a Array),
    /// The gated product (see [`Array::gated_product`]) of a gate and an up
    /// projection with equal geometry, each rounded to the dtype first: the
    /// values of two separate projections followed by the gated product.
    Gated(GatedParams),
    /// Select among the first `admitted` outputs of one projection. The
    /// result is one [`Array::greedy_rows`] word in a U32 array of shape
    /// `[1]`. Matrix-vector kernels store one key per block. Matrix
    /// instruction kernels project the admitted rows and reduce their
    /// rounded scores on the same stream.
    Greedy { admitted: usize },
}

/// The most projections [`Gemm::linear_rows`] runs in one launch.
pub const MAX_ROW_PROJECTIONS: usize = crate::gemv::MAX_GROUPS;

impl Gemm {
    /// Whether [`Gemm::linear_rows`] takes `input` (one row: every
    /// dimension but the last has extent 1) under this policy.
    pub fn takes_row(&self, input: &Array) -> bool {
        let rank = input.rank();
        rank > 0
            && input.shape()[..rank - 1].iter().all(|&extent| extent == 1)
            && input.shape()[rank - 1] > 0
            && crate::kernels::FALLBACK_GEMM_DTYPES.contains(&input.dtype)
            && self.policy().matrix_vector(1, 2).unwrap_or(false)
    }

    /// Affine projections `input @ weightᵀ + bias` of one input row (see
    /// [`Gemm::takes_row`]) in one launch, each output `[..., out]` as a
    /// new contiguous array, followed by the epilogue. Every projection
    /// keeps the order of its own launch ([`Gemm::linear`] of the same
    /// operands under this policy), so each projected value is
    /// bit-identical to that call's: the matrix-vector kernel's
    /// decomposition and fold, or under
    /// [`GemmPolicy::MatrixInstructionOrder`] for F16 and BF16 the matrix
    /// instruction order.
    ///
    /// [`GemmPolicy::MatrixInstructionOrder`]: crate::GemmPolicy::MatrixInstructionOrder
    pub fn linear_rows(
        &self,
        stream: &Stream,
        input: &Array,
        projections: &[RowProjection<'_>],
        epilogue: RowEpilogue<'_>,
    ) -> Result<Vec<Array>> {
        self.rows_launch(stream, input, projections, epilogue, false)
    }

    /// The F32 accumulators of [`Gemm::linear_rows`]' projections, from the
    /// same launch with the epilogue replaced by a store of each
    /// accumulator: one F32 array per projection (gate and up separately
    /// for [`RowEpilogue::Gated`]; the epilogue selects the launch, its
    /// residual is not read). Only F16 and BF16 rows under
    /// [`GemmPolicy::MatrixInstructionOrder`], for checks of the order.
    ///
    /// [`GemmPolicy::MatrixInstructionOrder`]: crate::GemmPolicy::MatrixInstructionOrder
    #[cfg(feature = "row-accumulators")]
    pub fn linear_rows_accumulators(
        &self,
        stream: &Stream,
        input: &Array,
        projections: &[RowProjection<'_>],
        epilogue: RowEpilogue<'_>,
    ) -> Result<Vec<Array>> {
        self.rows_launch(stream, input, projections, epilogue, true)
    }

    fn rows_launch(
        &self,
        stream: &Stream,
        input: &Array,
        projections: &[RowProjection<'_>],
        epilogue: RowEpilogue<'_>,
        accumulators: bool,
    ) -> Result<Vec<Array>> {
        let invalid = |reason: &str| Error::InvalidArgument(format!("linear_rows: {reason}"));
        if accumulators && !self.policy().matrix_instruction(input.dtype) {
            return Err(invalid(
                "accumulators need F16 or BF16 rows under GemmPolicy::MatrixInstructionOrder",
            ));
        }
        if !self.takes_row(input) {
            return Err(invalid("the input is not one row of a matrix-vector dtype"));
        }
        let expected = match epilogue {
            RowEpilogue::Plain => 1..=MAX_ROW_PROJECTIONS,
            RowEpilogue::Residual(_) | RowEpilogue::Greedy { .. } => 1..=1,
            RowEpilogue::Gated(_) => 2..=2,
        };
        if !expected.contains(&projections.len()) {
            return Err(invalid("wrong number of projections for the epilogue"));
        }
        let dtype = input.dtype;
        let inner = input.shape()[input.rank() - 1];
        input.check_device(stream)?;
        self.device().same_as(stream.device())?;
        let lhs = input.reshape(&[1, inner])?;
        for projection in projections {
            let weight = projection.weight;
            if weight.rank() != 2 || weight.shape()[1] != inner || weight.shape()[0] == 0 {
                return Err(Error::ShapeMismatch {
                    op: "linear_rows",
                    lhs: input.shape().to_vec(),
                    rhs: weight.shape().to_vec(),
                });
            }
            expect_dtype("linear_rows", dtype, weight.dtype)?;
            weight.check_device(stream)?;
            if let Some(bias) = projection.bias {
                if bias.shape() != [weight.shape()[0]] {
                    return Err(Error::ShapeMismatch {
                        op: "linear_rows bias",
                        lhs: bias.shape().to_vec(),
                        rhs: vec![weight.shape()[0]],
                    });
                }
                expect_dtype("linear_rows bias", dtype, bias.dtype)?;
                bias.check_device(stream)?;
            }
        }
        // The matrix-vector candidate kernel has a different summation
        // order. Project the prefix in the selected order, then reduce
        // its rounded scores. Accumulator diagnostics keep the full row.
        let epilogue = match epilogue {
            RowEpilogue::Greedy { admitted } if self.policy().matrix_instruction(dtype) => {
                let projection = &projections[0];
                if admitted == 0 || admitted > projection.weight.shape()[0] {
                    return Err(invalid("invalid greedy prefix"));
                }
                if !accumulators {
                    let weight = projection.weight.narrow(0, 0, admitted)?;
                    let bias = projection
                        .bias
                        .map(|b| b.narrow(0, 0, admitted))
                        .transpose()?;
                    let (scores, _) = self.linear(stream, &lhs, &weight, bias.as_ref())?;
                    return Ok(vec![scores.greedy_rows(stream)?]);
                }
                RowEpilogue::Plain
            }
            other => other,
        };
        let output_shape = |weight: &Array| {
            let mut shape = input.shape().to_vec();
            *shape.last_mut().expect("rank checked") = weight.shape()[0];
            shape
        };
        if let RowEpilogue::Gated(params) = epilogue {
            if projections[0].weight.shape() != projections[1].weight.shape()
                || projections[0].bias.is_some() != projections[1].bias.is_some()
            {
                return Err(invalid("gate and up projections differ in geometry"));
            }
            gated_values(&params)?;
        }
        if let RowEpilogue::Residual(residual) = epilogue {
            let shape = output_shape(projections[0].weight);
            if residual.shape() != shape.as_slice() {
                return Err(Error::ShapeMismatch {
                    op: "linear_rows residual",
                    lhs: residual.shape().to_vec(),
                    rhs: shape,
                });
            }
            expect_dtype("linear_rows residual", dtype, residual.dtype)?;
            residual.check_device(stream)?;
        }
        let mut weights = Vec::with_capacity(projections.len());
        let mut biases = Vec::with_capacity(projections.len());
        let mut outputs = Vec::with_capacity(projections.len());
        for projection in projections {
            weights.push(projection.weight.transpose(0, 1)?);
            biases.push(
                projection
                    .bias
                    .map(|bias| bias.contiguous(stream))
                    .transpose()?,
            );
            // The gated epilogue emits a single result. Only diagnostics allocate
            // storage for the second projected activation.
            if let RowEpilogue::Greedy { admitted } = epilogue {
                outputs.push(super::greedy::candidates(stream, admitted)?);
            } else if accumulators
                || outputs.is_empty()
                || !matches!(epilogue, RowEpilogue::Gated(_))
            {
                outputs.push(Array::empty_on(
                    stream,
                    if accumulators { DType::F32 } else { dtype },
                    &output_shape(projection.weight),
                )?);
            }
        }
        let residual = match epilogue {
            RowEpilogue::Residual(residual) if !accumulators => Some(residual.contiguous(stream)?),
            _ => None,
        };
        let targets = outputs
            .iter()
            .map(|output| output.reshape(&[1, output.shape()[output.rank() - 1]]))
            .collect::<Result<Vec<_>>>()?;
        let problems = weights
            .iter()
            .zip(&biases)
            .enumerate()
            .map(|(index, (rhs, bias))| {
                let target = &targets[index.min(targets.len() - 1)];
                Problem {
                    dtype,
                    out: target.dtype,
                    m: 1,
                    n: rhs.shape()[1],
                    k: inner,
                    batch: 1,
                    a: operand(&lhs, lhs.layout.offset(), 0),
                    b: operand(rhs, rhs.layout.offset(), 0),
                    c: operand(target, target.layout.offset(), 0),
                    alpha: 1.0,
                    beta: 0.0,
                    bias: bias
                        .as_ref()
                        .map(|bias| (&bias.buffer, bias.layout.offset())),
                }
            })
            .collect::<Vec<_>>();
        let group_epilogue = match (epilogue, &residual) {
            (RowEpilogue::Greedy { admitted }, _) => GroupEpilogue::Greedy { admitted },
            (RowEpilogue::Residual(_), Some(residual)) => {
                GroupEpilogue::Residual(&residual.buffer, residual.layout.offset())
            }
            (RowEpilogue::Gated(params), _) => GroupEpilogue::Gated(gated_values(&params)?),
            _ => GroupEpilogue::Plain,
        };
        if self.policy().matrix_instruction(dtype) {
            crate::wmma::launch_grouped(self.device(), stream, &problems, group_epilogue)?;
        } else {
            crate::gemv::launch_grouped(self.device(), stream, &problems, group_epilogue)?;
        }
        if matches!(epilogue, RowEpilogue::Greedy { .. }) {
            outputs[0] = outputs[0].reduce_candidates(stream)?;
        }
        Ok(outputs)
    }
}
