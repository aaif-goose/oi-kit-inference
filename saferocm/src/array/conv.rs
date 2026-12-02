//! Convolutions over channels-last arrays.
//!
//! Inputs are NLC (`[batch, length, channels]`) for one-dimensional and
//! NHWC for two-dimensional convolutions, with any strides. Weights are
//! `[out, k, in / groups]` (OKI) and `[out, kh, kw, in / groups]` (OHWI);
//! transposed one-dimensional weights are `[out / groups, k, in]`. Outputs
//! are new contiguous arrays in the input's layout convention.
//!
//! Convolutions with one input channel per group and more than one group
//! (depthwise, optionally with a channel multiplier) run a direct kernel.
//! Pointwise convolutions (one tap, unit stride, no padding, one group)
//! are a single GEMM on the input viewed as `[positions, channels]`.
//! Everything else, transposed convolutions included, runs im2col into a
//! workspace from the device allocator followed by one strided batched
//! GEMM over the groups; the workspace is bounded by
//! [`CONV_WORKSPACE_LIMIT`] by processing output positions in chunks.
//! A transposed convolution's im2col gathers, for every output position
//! and tap, the input position that reaches it (zero where the stride
//! skips it), so its result is also rounded once.

use crate::dtype::DType;
use crate::error::{add, mul, Error, Result};
use crate::gemm::Gemm;
use crate::kernel::{KernelArgs, KernelCompiler};
use crate::stream::Stream;

use super::linalg_kernels::{ConvGeometry, LinalgKernel, LINALG_DTYPES};
use super::{element_count, launch_config, Array};

/// The im2col workspace of one convolution is at most this many bytes,
/// unless a single output position needs more.
pub const CONV_WORKSPACE_LIMIT: usize = 64 << 20;

/// Parameters of a one-dimensional convolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv1dParams {
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub groups: usize,
}

impl Default for Conv1dParams {
    fn default() -> Self {
        Self {
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: 1,
        }
    }
}

/// Parameters of a one-dimensional transposed convolution. The output
/// length is `(length - 1) * stride - 2 * padding + dilation * (k - 1) +
/// output_padding + 1`; `output_padding` must be below `stride` or
/// `dilation`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvTranspose1dParams {
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub output_padding: usize,
    pub groups: usize,
}

impl Default for ConvTranspose1dParams {
    fn default() -> Self {
        Self {
            stride: 1,
            padding: 0,
            dilation: 1,
            output_padding: 0,
            groups: 1,
        }
    }
}

/// Parameters of a two-dimensional convolution, `[height, width]` each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv2dParams {
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
}

impl Default for Conv2dParams {
    fn default() -> Self {
        Self {
            stride: [1, 1],
            padding: [0, 0],
            dilation: [1, 1],
            groups: 1,
        }
    }
}

fn invalid(op: &'static str, reason: impl Into<String>) -> Error {
    Error::InvalidArgument(format!("{op}: {}", reason.into()))
}

fn to_i64(value: usize) -> Result<i64> {
    i64::try_from(value).map_err(|_| Error::Overflow("convolution geometry"))
}

/// A reshaped view, or a reshaped contiguous copy when the strides cannot
/// express the shape.
fn view_or_copy(array: &Array, stream: &Stream, shape: &[usize]) -> Result<Array> {
    match array.reshape(shape) {
        Ok(view) => Ok(view),
        Err(_) => array.contiguous(stream)?.reshape(shape),
    }
}

/// A validated convolution over an `[n, h, w, c]` input.
struct Conv {
    dtype: DType,
    input: Array,
    /// `[groups, outputs per group, kh * kw * channels per group]`, or the
    /// OHWI weight for the direct kernel.
    weight: Array,
    geometry: ConvGeometry,
    outputs: usize,
}

impl Conv {
    fn out_shape(&self) -> [usize; 4] {
        let g = &self.geometry;
        [
            g.dims[0] as usize,
            g.out[0] as usize,
            g.out[1] as usize,
            self.outputs,
        ]
    }
}

fn check_dtypes(op: &'static str, input: &Array, weight: &Array) -> Result<DType> {
    let dtype = input.dtype;
    if !LINALG_DTYPES.contains(&dtype) {
        return Err(Error::UnsupportedDType { op, dtype });
    }
    if weight.dtype != dtype {
        return Err(Error::DTypeMismatch {
            op,
            expected: dtype,
            found: weight.dtype,
        });
    }
    Ok(dtype)
}

fn check_rank(op: &'static str, array: &Array, rank: usize) -> Result<()> {
    if array.rank() != rank {
        return Err(invalid(
            op,
            format!("expected rank {rank}, found shape {:?}", array.shape()),
        ));
    }
    Ok(())
}

impl Gemm {
    /// One-dimensional convolution of an NLC `input` `[n, length, in]` with
    /// an OKI `weight` `[out, k, in / groups]`, giving `[n, out_length,
    /// out]` with `out_length = (length + 2 * padding - dilation * (k - 1)
    /// - 1) / stride + 1`.
    pub fn conv1d(
        &self,
        stream: &Stream,
        input: &Array,
        weight: &Array,
        params: Conv1dParams,
    ) -> Result<Array> {
        check_rank("conv1d", input, 3)?;
        check_rank("conv1d", weight, 3)?;
        let out = self.conv2d(
            stream,
            &input.expand_dims(1)?,
            &weight.expand_dims(1)?,
            Conv2dParams {
                stride: [1, params.stride],
                padding: [0, params.padding],
                dilation: [1, params.dilation],
                groups: params.groups,
            },
        )?;
        out.squeeze(1)
    }

    /// Two-dimensional convolution of an NHWC `input` with an OHWI
    /// `weight` `[out, kh, kw, in / groups]`, giving `[n, out_h, out_w,
    /// out]`.
    pub fn conv2d(
        &self,
        stream: &Stream,
        input: &Array,
        weight: &Array,
        params: Conv2dParams,
    ) -> Result<Array> {
        let op = "conv2d";
        check_rank(op, input, 4)?;
        check_rank(op, weight, 4)?;
        let dtype = check_dtypes(op, input, weight)?;
        let [n, h, w, c] = [
            input.shape()[0],
            input.shape()[1],
            input.shape()[2],
            input.shape()[3],
        ];
        let [o, kh, kw, cg] = [
            weight.shape()[0],
            weight.shape()[1],
            weight.shape()[2],
            weight.shape()[3],
        ];
        let groups = params.groups;
        if groups == 0 || c % groups != 0 || o % groups != 0 || c / groups != cg {
            return Err(invalid(
                op,
                format!(
                    "input {:?}, weight {:?} and {groups} groups do not match",
                    input.shape(),
                    weight.shape()
                ),
            ));
        }
        if params.stride.contains(&0) || params.dilation.contains(&0) || kh == 0 || kw == 0 {
            return Err(invalid(
                op,
                "stride, dilation and kernel extents must be positive",
            ));
        }
        let mut out = [0usize; 2];
        for (d, (&extent, &k)) in [h, w].iter().zip(&[kh, kw]).enumerate() {
            let padded = add(
                extent,
                mul(2, params.padding[d], "conv padding")?,
                "conv padded extent",
            )?;
            let span = add(mul(params.dilation[d], k - 1, "conv span")?, 1, "conv span")?;
            if padded < span {
                return Err(invalid(
                    op,
                    format!("kernel span {span} exceeds padded extent {padded}"),
                ));
            }
            out[d] = (padded - span) / params.stride[d] + 1;
        }
        let mut geometry = conv_geometry(
            input,
            out,
            [kh, kw],
            params.stride,
            params.padding,
            params.dilation,
            groups,
        )?;
        if cg == 1 && groups > 1 {
            geometry.weight_strides = [
                weight.strides()[0],
                weight.strides()[1],
                weight.strides()[2],
                weight.strides()[3],
            ];
            geometry.outputs_per_group = to_i64(o / groups)?;
            geometry.outputs = to_i64(o)?;
            return self.direct(
                stream,
                &Conv {
                    dtype,
                    input: input.clone(),
                    weight: weight.clone(),
                    geometry,
                    outputs: o,
                },
            );
        }
        let pointwise = kh == 1
            && kw == 1
            && params.stride == [1, 1]
            && params.padding == [0, 0]
            && groups == 1;
        if pointwise {
            let rows = element_count(&[n, h, w])?;
            let lhs = view_or_copy(input, stream, &[rows, c])?;
            let rhs = view_or_copy(weight, stream, &[o, c])?.transpose(0, 1)?;
            let mut result = Array::empty(stream.device(), dtype, &[n, h, w, o])?;
            let mut target = result.reshape(&[rows, o])?;
            self.array_matmul_into(stream, &lhs, &rhs, &mut target, 1.0, 0.0)?;
            result = result.reshape(&[n, h, w, o])?;
            return Ok(result);
        }
        let patch = mul(mul(kh, kw, "conv patch")?, cg, "conv patch")?;
        let weight = view_or_copy(weight, stream, &[groups, o / groups, patch])?;
        self.im2col_gemm(
            stream,
            &Conv {
                dtype,
                input: input.clone(),
                weight,
                geometry,
                outputs: o,
            },
        )
    }

    /// One-dimensional transposed convolution of an NLC `input` `[n,
    /// length, in]` with `weight` `[out / groups, k, in]`, giving `[n,
    /// out_length, out]` (see [`ConvTranspose1dParams`]).
    pub fn conv_transpose1d(
        &self,
        stream: &Stream,
        input: &Array,
        weight: &Array,
        params: ConvTranspose1dParams,
    ) -> Result<Array> {
        let op = "conv_transpose1d";
        check_rank(op, input, 3)?;
        check_rank(op, weight, 3)?;
        let dtype = check_dtypes(op, input, weight)?;
        let [_, length, c] = [input.shape()[0], input.shape()[1], input.shape()[2]];
        let [og, k, cw] = [weight.shape()[0], weight.shape()[1], weight.shape()[2]];
        let groups = params.groups;
        if groups == 0 || c % groups != 0 || cw != c {
            return Err(invalid(
                op,
                format!(
                    "input {:?}, weight {:?} and {groups} groups do not match",
                    input.shape(),
                    weight.shape()
                ),
            ));
        }
        if params.stride == 0 || params.dilation == 0 || k == 0 {
            return Err(invalid(
                op,
                "stride, dilation and kernel extent must be positive",
            ));
        }
        if params.output_padding >= params.stride && params.output_padding >= params.dilation {
            return Err(invalid(
                op,
                "output padding must be below stride or dilation",
            ));
        }
        let full = (|| {
            (length.max(1) as i128 - 1)
                .checked_mul(params.stride as i128)?
                .checked_add((params.dilation as i128).checked_mul(k as i128 - 1)?)?
                .checked_add(params.output_padding as i128 + 1)?
                .checked_sub(2 * params.padding as i128)
        })()
        .ok_or(Error::Overflow("output length"))?;
        if length == 0 || full <= 0 {
            return Err(invalid(op, format!("output length {full} is not positive")));
        }
        let out_length = usize::try_from(full).map_err(|_| Error::Overflow("output length"))?;
        let cg = c / groups;
        let patch = mul(k, cg, "conv patch")?;
        let outputs = mul(og, groups, "conv outputs")?;
        let input4 = input.expand_dims(1)?;
        let mut geometry = conv_geometry(
            &input4,
            [1, out_length],
            [1, k],
            [1, params.stride],
            [0, params.padding],
            [1, params.dilation],
            groups,
        )?;
        geometry.transposed = 1;
        let per_group = weight
            .reshape(&[og, k, groups, cg])
            .and_then(|w| w.permute(&[2, 0, 1, 3]));
        let weight = match per_group {
            Ok(view) => view_or_copy(&view, stream, &[groups, og, patch])?,
            Err(_) => view_or_copy(
                &weight
                    .contiguous(stream)?
                    .reshape(&[og, k, groups, cg])?
                    .permute(&[2, 0, 1, 3])?,
                stream,
                &[groups, og, patch],
            )?,
        };
        let out = self.im2col_gemm(
            stream,
            &Conv {
                dtype,
                input: input4,
                weight,
                geometry,
                outputs,
            },
        )?;
        out.squeeze(1)
    }

    fn direct(&self, stream: &Stream, conv: &Conv) -> Result<Array> {
        let out = Array::empty(stream.device(), conv.dtype, &conv.out_shape())?;
        let total = out.element_count();
        if total == 0 {
            return Ok(out);
        }
        let size = conv.dtype.size();
        let mut args = KernelArgs::new();
        args.buffer_at(&out.buffer, 0)?
            .buffer_at(
                &conv.input.buffer,
                mul(conv.input.layout.offset(), size, "input offset")?,
            )?
            .buffer_at(
                &conv.weight.buffer,
                mul(conv.weight.layout.offset(), size, "weight offset")?,
            )?
            .value(conv.geometry);
        // SAFETY: the kernel takes (out, in, w, geometry); it writes each
        // element of the fresh contiguous output once and reads input and
        // weight elements only at indices within their shapes, which lie in
        // their buffers (an `Array` invariant).
        unsafe {
            launch(
                stream,
                LinalgKernel::Direct { dtype: conv.dtype },
                total,
                &args,
            )?
        };
        Ok(out)
    }

    fn im2col_gemm(&self, stream: &Stream, conv: &Conv) -> Result<Array> {
        let shape = conv.out_shape();
        let out = Array::empty(stream.device(), conv.dtype, &shape)?;
        let rows = element_count(&shape[..3])?;
        if out.element_count() == 0 {
            return Ok(out);
        }
        let groups = conv.geometry.groups as usize;
        let per_group = conv.weight.shape()[2];
        let per_row = mul(groups, per_group, "im2col row")?;
        if per_row == 0 {
            let mut out = out;
            out.fill(stream, crate::array::Scalar::F64(0.0))?;
            return Ok(out);
        }
        let row_bytes = mul(per_row, conv.dtype.size(), "im2col row bytes")?;
        let chunk = (CONV_WORKSPACE_LIMIT / row_bytes).clamp(1, rows);
        let col = Array::empty(stream.device(), conv.dtype, &[chunk, groups, per_group])?;
        let rhs = conv.weight.transpose(1, 2)?;
        let target = out.reshape(&[rows, groups, shape[3] / groups])?;
        let size = conv.dtype.size();
        let mut row0 = 0;
        while row0 < rows {
            let count = chunk.min(rows - row0);
            let mut geometry = conv.geometry;
            geometry.row0 = to_i64(row0)?;
            geometry.rows = to_i64(count)?;
            let mut args = KernelArgs::new();
            args.buffer_at(&col.buffer, 0)?
                .buffer_at(
                    &conv.input.buffer,
                    mul(conv.input.layout.offset(), size, "input offset")?,
                )?
                .value(geometry);
            let total = mul(count, per_row, "im2col elements")?;
            // SAFETY: the kernel takes (col, in, geometry); it writes
            // `rows * per_row` contiguous elements, which `col` holds, and
            // reads input elements only at indices within the input's shape,
            // which lie in its buffer (an `Array` invariant).
            unsafe {
                launch(
                    stream,
                    LinalgKernel::Im2col { dtype: conv.dtype },
                    total,
                    &args,
                )?
            };
            let lhs = col.narrow(0, 0, count)?.permute(&[1, 0, 2])?;
            let mut dst = target.narrow(0, row0, count)?.permute(&[1, 0, 2])?;
            self.array_matmul_into(stream, &lhs, &rhs, &mut dst, 1.0, 0.0)?;
            row0 += count;
        }
        Ok(out)
    }
}

/// The geometry fields shared by every convolution kernel.
fn conv_geometry(
    input: &Array,
    out: [usize; 2],
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
) -> Result<ConvGeometry> {
    let pair = |v: [usize; 2]| -> Result<[i64; 2]> { Ok([to_i64(v[0])?, to_i64(v[1])?]) };
    let shape = input.shape();
    Ok(ConvGeometry {
        dims: [
            to_i64(shape[0])?,
            to_i64(shape[1])?,
            to_i64(shape[2])?,
            to_i64(shape[3])?,
        ],
        strides: [
            input.strides()[0],
            input.strides()[1],
            input.strides()[2],
            input.strides()[3],
        ],
        out: pair(out)?,
        kernel: pair(kernel)?,
        stride: pair(stride)?,
        padding: pair(padding)?,
        dilation: pair(dilation)?,
        groups: to_i64(groups)?,
        ..ConvGeometry::default()
    })
}

/// Loads `kernel` and launches it over `n` elements with a grid-stride
/// loop.
///
/// # Safety
/// `args` must match the kernel's parameters, and the kernel must stay
/// within the buffers for `n` elements.
unsafe fn launch(stream: &Stream, kernel: LinalgKernel, n: usize, args: &KernelArgs) -> Result<()> {
    let device = stream.device();
    let (function, _) = device.load_kernel(kernel.source()?, &KernelCompiler::global())?;
    // SAFETY: forwarded from the caller.
    unsafe { function.launch(stream, launch_config(device, n)?, args)? };
    Ok(())
}
