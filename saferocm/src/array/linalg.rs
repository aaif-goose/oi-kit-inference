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
use crate::gemm::{stored, Gemm, GemmPath, Operand, Problem};
use crate::stream::Stream;

use super::{broadcast_shapes, element_count, Array, BinaryOp, Layout, Scalar, LINALG_DTYPES};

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
        let mut out = Array::empty(stream.device(), a.dtype, &shape)?;
        let (_, path) = self.array_matmul_into(stream, a, b, &mut out, 1.0, 0.0)?;
        Ok((out, path))
    }

    /// Writes `alpha * a @ b + beta * c` into `c`, which may be any
    /// non-overlapping strided view and must not share bytes with `a` or
    /// `b`. With `beta == 0`, `c` is not read (NaN in `c` does not
    /// propagate). When hipBLASLt runs on more than one call (outer batch
    /// dimensions that do not merge), the returned path is the fallback
    /// if any call fell back.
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
        let out = Array::empty(stream.device(), input.dtype, &shape)?;
        let mut target = out.reshape(&product_shape(&lhs, &rhs)?)?;
        let (_, path) = self.product(stream, &lhs, &rhs, &mut target, 1.0, 0.0, bias.as_ref())?;
        Ok((out, path))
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
        expect_dtype("matmul", dtype, c.dtype)?;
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
        check_output(c, &[a, b].into_iter().chain(bias).collect::<Vec<_>>())?;
        let rank = shape.len();
        let (m, n, k) = (shape[rank - 2], shape[rank - 1], a.shape()[a.rank() - 1]);
        if c.element_count() == 0 {
            return Ok((Completion::ready(), empty_path()));
        }
        if k == 0 {
            return self.empty_reduction(stream, c, beta, bias);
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
        let mut temp = Array::empty(stream.device(), dtype, c.shape())?;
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
    /// shape, `a` and `b` with a column-major form and non-negative batch
    /// strides, and `c` with unit column stride.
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
        let mut result = GemmPath::HipBlasLt;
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
                dtype: c.dtype,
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
            if path != GemmPath::HipBlasLt && result == GemmPath::HipBlasLt {
                result = path;
            }
            for d in (0..index.len()).rev() {
                index[d] += 1;
                if index[d] < outer[d] {
                    break;
                }
                index[d] = 0;
            }
        }
        Ok((completion, result))
    }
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

/// The output addresses each element once and shares no bytes with an
/// input in the same allocation.
fn check_output(c: &Array, inputs: &[&Array]) -> Result<()> {
    if !c.layout.is_non_overlapping() {
        return Err(Error::Layout {
            op: "matmul",
            reason: format!(
                "destination {:?} addresses some element more than once",
                c.layout
            ),
        });
    }
    let Some((low, high)) = c.byte_span()? else {
        return Ok(());
    };
    for input in inputs {
        if !input.buffer.same_allocation(&c.buffer) {
            continue;
        }
        if let Some((l, h)) = input.byte_span()? {
            if l < high && low < h {
                return Err(Error::Layout {
                    op: "matmul",
                    reason: "an input overlaps the destination".into(),
                });
            }
        }
    }
    Ok(())
}
