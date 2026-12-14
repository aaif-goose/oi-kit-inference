//! Strided device arrays, their elementwise operators, reductions,
//! softmax and ranking.
//!
//! An [`Array`] is a [`DeviceBuffer`] with a dtype and a [`Layout`]. Views
//! share the buffer, so every use recorded by any view keeps the one
//! allocation alive until that work completes.
//!
//! Operators come in two forms. The value form (`unary`, `binary`, `cast`,
//! ...) allocates a new contiguous output. The write form (`copy_into`,
//! `cast_into`, `unary_into`, `binary_into`, `binary_scalar_into`,
//! `where_into`, `fill`) writes into an existing destination array, which
//! may be any strided view, for example a token range of a larger cache
//! buffer; the inputs broadcast to the destination's shape.
//!
//! # Aliasing contract for writes
//!
//! A write takes the destination as `&mut Array`, so the destination handle
//! is exclusively borrowed and cannot also be passed as an input. Other
//! handles and views of the same buffer may exist and may be read or
//! written by other operations: a write changes exactly the elements its
//! destination layout addresses, and every view addressing those elements
//! observes the new values once the write has executed. Before anything is
//! enqueued, a write fails with a `Layout` error if
//!
//! - the destination addresses some element more than once (a broadcast
//!   view, or strides that fold onto each other), or
//! - an input lies in the same allocation, its byte span overlaps the
//!   destination's, and it does not read, for every index, exactly the
//!   element written at that index with the same element size. Reading the
//!   destination's own elements in place (`a.unary_into(op, &mut a_view)`
//!   through two handles of one layout) is allowed; any other overlap,
//!   including interleaved views whose spans overlap but whose elements are
//!   disjoint, is rejected conservatively.
//!
//! Work on one stream executes in submission order, so a read enqueued
//! before a write on the same stream sees the old values and one enqueued
//! after sees the new ones. Across streams the order of submission is kept
//! automatically: an operation on stream B that reads a buffer with a
//! pending write on stream A, or writes a buffer with any pending use on A,
//! is ordered on the device after that work (see the crate README). The
//! tracking is per buffer, not per element, so disjoint regions of one
//! buffer written on different streams are ordered as well. Buffer lifetime
//! does not depend on this ordering: every use on every stream keeps the
//! allocation alive.
//!
//! Every operation enqueues on the given [`Stream`] and returns without
//! waiting, except readbacks to the host. Shape, dtype, aliasing and device
//! checks happen before anything is enqueued.

mod activation;
mod affine;
mod arange;
mod attention;
mod block_fp8;
mod conv;
mod copy_pairs;
mod gated;
mod gated_delta;
pub(crate) mod greedy;
mod indexing;
mod kernels;
mod layout;
mod linalg;
mod linalg_kernels;
mod norm;
mod packed;
mod rank;
mod reduce;
mod reduce_kernels;
mod rms_cascade;
mod rotary;
mod scalar;

use crate::completion::Completion;
use crate::device::Device;
use crate::dtype::{DType, Element};
use crate::error::{mul, Error, Result};
use crate::kernel::{KernelArgs, KernelCompiler, KernelValue, LaunchConfig};
use crate::memory::{as_bytes, as_bytes_mut, DeviceBuffer};
use crate::stream::Stream;

pub use indexing::{
    IndexKernel, IndexStatus, PadMode, ScatterMode, StatusObservation, WordMailbox, INDEX_DTYPES,
    INDEX_RANKS,
};
pub use kernels::{cast_is_copy, BinaryOp, ElementwiseKernel, UnaryOp, RANK_BUCKETS};
use layout::broadcast_shapes;
pub use layout::{element_count, Layout, MAX_RANK};
pub use rank::RankKernel;
pub use reduce::{ReduceOrder, AUTO_LANES, AUTO_ROW, AUTO_SEGMENT, AUTO_SEGMENTS, MAX_LANES};
pub use reduce_kernels::{
    accumulator_dtype, ArgOp, ReduceKernel, ReduceKind, ReduceOp, ARG_INDEX_DTYPES, REDUCED_BUCKETS,
};
pub use rms_cascade::{CascadedRmsKernel, CASCADED_RMS_DTYPES};
pub use rotary::{RotaryAngles, RotaryKernel, RotaryParams, RotaryRounding, ROTARY_DTYPES};
pub use scalar::Scalar;

pub use activation::{SoftplusKernel, ACTIVATION_DTYPES};
pub use arange::ArangeKernel;
pub use attention::{
    select_form, AttentionForm, AttentionKernel, AttentionTree, DecodeAttentionParams,
    DecodeAttentionScratch, PromptAttentionKernel, PromptAttentionParams, PromptAttentionTiling,
    ATTENTION_DTYPES, KEY_CHUNK, MAX_CHUNKS, MAX_CHUNK_SCALE, PROMPT_ROWS, ROWS_FORM_BYTES,
    SCORE_LANES, SUM_LANES,
};
pub(crate) use block_fp8::E4M3_DEVICE;
pub use block_fp8::{
    BlockFp8Kernel, BlockFp8Matrix, BLOCK_FP8_EDGE, BLOCK_FP8_INPUT_DTYPES, BLOCK_FP8_MAX_BLOCK,
    BLOCK_FP8_SCALE_DTYPES,
};
pub use conv::{
    CausalConvKernel, CausalConvStep, Conv1dParams, Conv2dParams, ConvTranspose1dParams,
    CAUSAL_CONV_DTYPES, CONV_WORKSPACE_LIMIT,
};
pub use copy_pairs::{CopyPairsKernel, MAX_COPY_PAIRS};
pub(crate) use gated::{gated_values, GatedValues, GATED_VALUE};
pub use gated::{GateActivation, GatedKernel, GatedParams, GATED_DTYPES};
pub use gated_delta::{
    GatedDeltaKernel, GatedDeltaScan, ProjectedGatedDeltaArithmetic, ProjectedGatedDeltaKernel,
    ProjectedGatedDeltaScan, GATED_DELTA_DTYPES, GATED_DELTA_MAX_HELD,
};
pub use greedy::{GreedyKernel, GREEDY_DTYPES, GREEDY_EMPTY, GREEDY_MAX_ROW, GREEDY_NON_FINITE};
pub(crate) use indexing::poll_status_slabs;
pub use linalg::{RowEpilogue, RowProjection, MAX_ROW_PROJECTIONS};
pub use linalg_kernels::{LinalgKernel, LINALG_DTYPES};
pub use norm::{
    norm_affine_dtypes, GatedRmsNormKernel, L2NormKernel, LayerNormForm, LayerNormKernel,
    LayerNormParams, LayerNormRounding, NormGate, RmsNormKernel, RmsNormParams, RmsNormScale,
    RmsScaleMode, NORM_DTYPES,
};
pub use packed::{
    BlockFormat, PackedKernel, PackedPath, PackedRowProjection, DEQUANTIZED_TILE_BYTES,
    DIRECT_LANES, DIRECT_ROWS,
};

use layout::Collapsed;

/// A strided view of elements of one dtype in a device buffer.
///
/// Clones and views share the buffer. Every element the layout addresses
/// lies within the buffer; constructors check this once and view
/// operations preserve it.
#[derive(Clone)]
pub struct Array {
    buffer: DeviceBuffer,
    dtype: DType,
    layout: Layout,
}

impl std::fmt::Debug for Array {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Array")
            .field("dtype", &self.dtype)
            .field("layout", &self.layout)
            .field("device", &self.buffer.device().ordinal())
            .finish()
    }
}

impl Array {
    /// An array over `buffer`. Fails if the layout addresses elements
    /// outside the buffer, or if an empty layout's offset lies beyond it.
    pub fn from_buffer(buffer: DeviceBuffer, dtype: DType, layout: Layout) -> Result<Self> {
        let end = layout.span()?.map_or(layout.offset(), |(_, end)| end);
        let bytes = mul(end, dtype.size(), "array extent")?;
        if bytes > buffer.len() {
            return Err(Error::Layout {
                op: "from_buffer",
                reason: format!(
                    "layout needs {bytes} bytes but the buffer holds {}",
                    buffer.len()
                ),
            });
        }
        Ok(Self {
            buffer,
            dtype,
            layout,
        })
    }

    /// An array over `buffer` whose layout starts `byte_offset` bytes into
    /// it: the layout's element offset counts from there. `byte_offset`
    /// must be a multiple of the element size, so every element is aligned
    /// (allocations are aligned to at least 256 bytes). Fails like
    /// [`Self::from_buffer`] otherwise.
    pub fn from_buffer_at(
        buffer: DeviceBuffer,
        byte_offset: usize,
        dtype: DType,
        layout: Layout,
    ) -> Result<Self> {
        if !byte_offset.is_multiple_of(dtype.size()) {
            return Err(Error::Layout {
                op: "from_buffer_at",
                reason: format!(
                    "byte offset {byte_offset} is not aligned to {dtype} elements of {} bytes",
                    dtype.size()
                ),
            });
        }
        let base = byte_offset / dtype.size();
        let offset = base
            .checked_add(layout.offset())
            .ok_or(Error::Overflow("array offset"))?;
        let layout = Layout::new(layout.shape(), layout.strides(), offset)?;
        Self::from_buffer(buffer, dtype, layout)
    }

    /// A new contiguous array with uninitialized contents.
    pub fn empty(device: &Device, dtype: DType, shape: &[usize]) -> Result<Self> {
        let layout = Layout::contiguous(shape, 0)?;
        let bytes = mul(layout.element_count(), dtype.size(), "array bytes")?;
        Self::from_buffer(device.allocate(bytes)?, dtype, layout)
    }

    /// A new uninitialized contiguous array for work on `stream`, allocated
    /// with [`Stream::allocate`]. Every value-form operator allocates its
    /// output and scratch this way on the stream it is given.
    pub fn empty_on(stream: &Stream, dtype: DType, shape: &[usize]) -> Result<Self> {
        let layout = Layout::contiguous(shape, 0)?;
        let bytes = mul(layout.element_count(), dtype.size(), "array bytes")?;
        Self::from_buffer(stream.allocate(bytes)?, dtype, layout)
    }

    /// A new array of zeros.
    pub fn zeros(stream: &Stream, dtype: DType, shape: &[usize]) -> Result<Self> {
        let array = Self::empty_on(stream, dtype, shape)?;
        let bytes = array.byte_len()?;
        if bytes > 0 {
            stream.memset(&array.buffer, 0, bytes, 0)?;
        }
        Ok(array)
    }

    /// A new array with every element `value` cast to `dtype`.
    pub fn full(stream: &Stream, dtype: DType, shape: &[usize], value: Scalar) -> Result<Self> {
        let mut array = Self::empty_on(stream, dtype, shape)?;
        array.fill(stream, value)?;
        Ok(array)
    }

    /// A new array from raw element bytes in row-major order. Bool bytes
    /// must be 0 or 1.
    ///
    /// The bytes are copied into the device's pinned staging pool before
    /// this returns and uploaded asynchronously, so `bytes` need not
    /// outlive the call; the host waits only while the pool is at its cap
    /// (see [`Device::set_staging_limits`]).
    pub fn from_bytes(
        stream: &Stream,
        dtype: DType,
        shape: &[usize],
        bytes: &[u8],
    ) -> Result<Self> {
        let array = Self::empty_on(stream, dtype, shape)?;
        let len = array.byte_len()?;
        if bytes.len() != len {
            return Err(Error::InvalidArgument(format!(
                "{} bytes for {len} bytes of {dtype} elements",
                bytes.len()
            )));
        }
        if dtype == DType::Bool && bytes.iter().any(|&b| b > 1) {
            return Err(Error::InvalidArgument(
                "Bool elements must be 0 or 1".into(),
            ));
        }
        stream.upload_staged(bytes, &array.buffer, 0)?;
        Ok(array)
    }

    /// A new array from host elements in row-major order.
    pub fn from_slice<T: Element>(stream: &Stream, shape: &[usize], values: &[T]) -> Result<Self> {
        Self::from_bytes(stream, T::DTYPE, shape, as_bytes(values))
    }

    /// A new Bool array.
    pub fn from_bools(stream: &Stream, shape: &[usize], values: &[bool]) -> Result<Self> {
        let bytes: Vec<u8> = values.iter().map(|&b| u8::from(b)).collect();
        Self::from_bytes(stream, DType::Bool, shape, &bytes)
    }

    /// The elements' bytes in row-major order. Enqueues the copies through
    /// the pinned staging pool, then waits for them and everything before
    /// them on `stream`.
    pub fn to_bytes(&self, stream: &Stream) -> Result<Vec<u8>> {
        if self.element_count() == 0 {
            return Ok(Vec::new());
        }
        let source = self.contiguous(stream)?;
        let len = source.byte_len()?;
        let offset = mul(source.layout.offset(), self.dtype.size(), "array offset")?;
        stream.read_staged(&source.buffer, offset, len)
    }

    /// The elements in row-major order; `T` must match the dtype.
    pub fn to_vec<T: Element>(&self, stream: &Stream) -> Result<Vec<T>> {
        self.expect_dtype("to_vec", T::DTYPE)?;
        let bytes = self.to_bytes(stream)?;
        let mut values = vec![zeroed::<T>(); self.element_count()];
        as_bytes_mut(&mut values).copy_from_slice(&bytes);
        Ok(values)
    }

    /// The elements of a Bool array in row-major order.
    pub fn to_bools(&self, stream: &Stream) -> Result<Vec<bool>> {
        self.expect_dtype("to_bools", DType::Bool)?;
        Ok(self.to_bytes(stream)?.into_iter().map(|b| b != 0).collect())
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub fn shape(&self) -> &[usize] {
        self.layout.shape()
    }

    pub fn strides(&self) -> &[i64] {
        self.layout.strides()
    }

    pub fn rank(&self) -> usize {
        self.layout.rank()
    }

    pub fn element_count(&self) -> usize {
        self.layout.element_count()
    }

    /// The shared buffer this array views.
    pub fn buffer(&self) -> &DeviceBuffer {
        &self.buffer
    }

    pub fn device(&self) -> &Device {
        self.buffer.device()
    }

    pub fn is_contiguous(&self) -> bool {
        self.layout.is_contiguous()
    }

    fn byte_len(&self) -> Result<usize> {
        mul(self.element_count(), self.dtype.size(), "array bytes")
    }

    fn expect_dtype(&self, op: &'static str, expected: DType) -> Result<()> {
        if self.dtype != expected {
            return Err(Error::DTypeMismatch {
                op,
                expected,
                found: self.dtype,
            });
        }
        Ok(())
    }

    fn with_layout(&self, layout: Layout) -> Self {
        Self {
            buffer: self.buffer.clone(),
            dtype: self.dtype,
            layout,
        }
    }

    /// A view with shape `shape`; fails when the strides cannot express it.
    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        Ok(self.with_layout(self.layout.reshape(shape)?))
    }

    /// A view of the same bytes as elements of `dtype` (a bitcast). With a
    /// different element size the innermost dimension is rescaled; this
    /// needs rank 1 or more, an innermost stride of 1 (or a single
    /// innermost element), and an offset, innermost extent and outer
    /// strides whose byte counts are multiples of the new element size.
    /// Viewing non-Bool elements as Bool is rejected, because Bool bytes
    /// must be 0 or 1.
    pub fn reinterpret(&self, dtype: DType) -> Result<Self> {
        if dtype == DType::Bool && self.dtype != DType::Bool {
            return Err(Error::UnsupportedDType {
                op: "reinterpret as Bool",
                dtype: self.dtype,
            });
        }
        let layout = self.layout.reinterpret(self.dtype.size(), dtype.size())?;
        Ok(Self {
            buffer: self.buffer.clone(),
            dtype,
            layout,
        })
    }

    /// A view with axis `d` taken from axis `axes[d]`.
    pub fn permute(&self, axes: &[usize]) -> Result<Self> {
        Ok(self.with_layout(self.layout.permute(axes)?))
    }

    /// A view with axes `a` and `b` exchanged.
    pub fn transpose(&self, a: usize, b: usize) -> Result<Self> {
        Ok(self.with_layout(self.layout.swap_axes(a, b)?))
    }

    /// A view of `start..end` with `step` along `axis`.
    pub fn slice(&self, axis: usize, start: usize, end: usize, step: usize) -> Result<Self> {
        Ok(self.with_layout(self.layout.slice(axis, start, end, step)?))
    }

    /// A view of `len` elements from `start` along `axis`.
    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> Result<Self> {
        Ok(self.with_layout(self.layout.narrow(axis, start, len)?))
    }

    /// A view with the elements of `axis` in reverse order.
    pub fn flip(&self, axis: usize) -> Result<Self> {
        Ok(self.with_layout(self.layout.flip(axis)?))
    }

    pub fn expand_dims(&self, axis: usize) -> Result<Self> {
        Ok(self.with_layout(self.layout.expand_dims(axis)?))
    }

    pub fn squeeze(&self, axis: usize) -> Result<Self> {
        Ok(self.with_layout(self.layout.squeeze(axis)?))
    }

    /// A view repeating size-1 and missing leading dimensions with stride 0.
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self> {
        Ok(self.with_layout(self.layout.broadcast_to(shape)?))
    }

    /// This array if it is contiguous, otherwise a contiguous copy.
    pub fn contiguous(&self, stream: &Stream) -> Result<Self> {
        if self.is_contiguous() {
            return Ok(self.clone());
        }
        let mut out = Self::empty_on(stream, self.dtype, self.shape())?;
        self.copy_into(stream, &mut out)?;
        Ok(out)
    }

    /// The elements converted to `dtype` (see the casting rules in the
    /// crate README). Casting to the same dtype returns this array.
    pub fn cast(&self, stream: &Stream, dtype: DType) -> Result<Self> {
        if dtype == self.dtype {
            return Ok(self.clone());
        }
        let mut out = Self::empty_on(stream, dtype, self.shape())?;
        self.cast_into(stream, &mut out)?;
        Ok(out)
    }

    /// `op` applied to every element.
    pub fn unary(&self, stream: &Stream, op: UnaryOp) -> Result<Self> {
        op.check(self.dtype)?;
        let mut out = Self::empty_on(stream, self.dtype, self.shape())?;
        self.unary_into(stream, op, &mut out)?;
        Ok(out)
    }

    /// Whether each element of a float array is finite (neither infinite
    /// nor NaN), as a Bool array.
    pub fn is_finite(&self, stream: &Stream) -> Result<Self> {
        self.check_is_finite()?;
        let mut out = Self::empty_on(stream, DType::Bool, self.shape())?;
        self.is_finite_into(stream, &mut out)?;
        Ok(out)
    }

    /// Writes [`Self::is_finite`], broadcast to `dst`'s shape, into the
    /// Bool array `dst`.
    pub fn is_finite_into(&self, stream: &Stream, dst: &mut Array) -> Result<Completion> {
        self.check_is_finite()?;
        expect("is_finite", DType::Bool, dst.dtype)?;
        let dtype = self.dtype;
        write(stream, "is_finite", dst, &[self], None, |rank| {
            ElementwiseKernel::IsFinite { dtype, rank }
        })
    }

    fn check_is_finite(&self) -> Result<()> {
        if self.dtype.is_float() {
            Ok(())
        } else {
            Err(Error::UnsupportedDType {
                op: "is_finite",
                dtype: self.dtype,
            })
        }
    }

    /// `op` applied to broadcast pairs of elements. Both operands must have
    /// the same dtype.
    pub fn binary(&self, stream: &Stream, op: BinaryOp, rhs: &Array) -> Result<Self> {
        self.check_binary(op, rhs)?;
        let shape = broadcast_shapes(op.name(), self.shape(), rhs.shape())?;
        let mut out = Self::empty_on(stream, op.output(self.dtype), &shape)?;
        self.binary_into(stream, op, rhs, &mut out)?;
        Ok(out)
    }

    /// `op` with `value`, cast to this array's dtype, as the right operand.
    /// The value is passed to the kernel by value.
    pub fn binary_scalar(&self, stream: &Stream, op: BinaryOp, value: Scalar) -> Result<Self> {
        op.check(self.dtype)?;
        let mut out = Self::empty_on(stream, op.output(self.dtype), self.shape())?;
        self.binary_scalar_into(stream, op, value, &mut out)?;
        Ok(out)
    }

    /// Elements of `on_true` where this Bool array is true, else of
    /// `on_false`, with all three broadcast together. `on_true` and
    /// `on_false` must have the same dtype.
    pub fn where_select(&self, stream: &Stream, on_true: &Array, on_false: &Array) -> Result<Self> {
        self.check_where(on_true, on_false)?;
        let shape = broadcast_shapes("where", self.shape(), on_true.shape())?;
        let shape = broadcast_shapes("where", &shape, on_false.shape())?;
        let mut out = Self::empty_on(stream, on_true.dtype, &shape)?;
        self.where_into(stream, on_true, on_false, &mut out)?;
        Ok(out)
    }

    /// Writes this array, broadcast to `dst`'s shape, into `dst`. Both must
    /// have the same dtype. See the module documentation for the aliasing
    /// contract.
    pub fn copy_into(&self, stream: &Stream, dst: &mut Array) -> Result<Completion> {
        self.expect_dtype_of("copy_into", dst.dtype)?;
        let width = self.dtype.size();
        write(stream, "copy_into", dst, &[self], None, |rank| {
            ElementwiseKernel::Copy { width, rank }
        })
    }

    /// Writes this array converted to `dst`'s dtype, broadcast to `dst`'s
    /// shape, into `dst`.
    pub fn cast_into(&self, stream: &Stream, dst: &mut Array) -> Result<Completion> {
        let (from, to) = (self.dtype, dst.dtype);
        write(stream, "cast_into", dst, &[self], None, |rank| {
            if cast_is_copy(from, to) {
                ElementwiseKernel::Copy {
                    width: from.size(),
                    rank,
                }
            } else {
                ElementwiseKernel::Cast { from, to, rank }
            }
        })
    }

    /// Writes `op` of every element, broadcast to `dst`'s shape, into
    /// `dst`, which must have this array's dtype.
    pub fn unary_into(&self, stream: &Stream, op: UnaryOp, dst: &mut Array) -> Result<Completion> {
        op.check(self.dtype)?;
        self.expect_dtype_of(op.name(), dst.dtype)?;
        let dtype = self.dtype;
        write(stream, op.name(), dst, &[self], None, |rank| {
            ElementwiseKernel::Unary { op, dtype, rank }
        })
    }

    /// Writes `op` of broadcast pairs into `dst`, whose dtype must be
    /// `op.output` of the operands' dtype.
    pub fn binary_into(
        &self,
        stream: &Stream,
        op: BinaryOp,
        rhs: &Array,
        dst: &mut Array,
    ) -> Result<Completion> {
        self.check_binary(op, rhs)?;
        expect(op.name(), op.output(self.dtype), dst.dtype)?;
        let dtype = self.dtype;
        write(stream, op.name(), dst, &[self, rhs], Some(None), |rank| {
            ElementwiseKernel::Binary { op, dtype, rank }
        })
    }

    /// [`Self::binary_into`] with `value`, cast to this array's dtype, as
    /// the right operand, passed to the kernel by value.
    pub fn binary_scalar_into(
        &self,
        stream: &Stream,
        op: BinaryOp,
        value: Scalar,
        dst: &mut Array,
    ) -> Result<Completion> {
        op.check(self.dtype)?;
        expect(op.name(), op.output(self.dtype), dst.dtype)?;
        let dtype = self.dtype;
        let bits = value.to_bits(dtype);
        write(stream, op.name(), dst, &[self], Some(Some(bits)), |rank| {
            ElementwiseKernel::Binary { op, dtype, rank }
        })
    }

    /// Writes the selection of [`Self::where_select`], broadcast to
    /// `dst`'s shape, into `dst`, which must have the branches' dtype.
    pub fn where_into(
        &self,
        stream: &Stream,
        on_true: &Array,
        on_false: &Array,
        dst: &mut Array,
    ) -> Result<Completion> {
        self.check_where(on_true, on_false)?;
        on_true.expect_dtype_of("where", dst.dtype)?;
        let width = on_true.dtype.size();
        write(
            stream,
            "where",
            dst,
            &[self, on_true, on_false],
            None,
            |rank| ElementwiseKernel::Where { width, rank },
        )
    }

    /// Writes `value`, cast to this array's dtype, to every element of
    /// this array.
    pub fn fill(&mut self, stream: &Stream, value: Scalar) -> Result<Completion> {
        let width = self.dtype.size();
        let bits = value.to_bits(self.dtype);
        write(stream, "fill", self, &[], Some(Some(bits)), |rank| {
            ElementwiseKernel::Fill { width, rank }
        })
    }

    fn check_binary(&self, op: BinaryOp, rhs: &Array) -> Result<()> {
        self.expect_dtype_of(op.name(), rhs.dtype)?;
        op.check(self.dtype)
    }

    fn check_where(&self, on_true: &Array, on_false: &Array) -> Result<()> {
        self.expect_dtype("where", DType::Bool)?;
        on_true.expect_dtype_of("where", on_false.dtype)
    }

    /// Fails unless `other` equals this array's dtype.
    fn expect_dtype_of(&self, op: &'static str, other: DType) -> Result<()> {
        expect(op, self.dtype, other)
    }

    fn check_device(&self, stream: &Stream) -> Result<()> {
        stream.device().same_as(self.device())
    }

    /// The lowest and one-past-highest byte addressed, or `None` if empty.
    fn byte_span(&self) -> Result<Option<(usize, usize)>> {
        let size = self.dtype.size();
        Ok(match self.layout.span()? {
            Some((low, high)) => Some((
                mul(low, size, "array span")?,
                mul(high, size, "array span")?,
            )),
            None => None,
        })
    }
}

fn expect(op: &'static str, expected: DType, found: DType) -> Result<()> {
    if expected != found {
        return Err(Error::DTypeMismatch {
            op,
            expected,
            found,
        });
    }
    Ok(())
}

fn zeroed<T: Element>() -> T {
    // SAFETY: `T: Pod` accepts the all-zero bit pattern.
    unsafe { std::mem::zeroed() }
}

/// Checks the aliasing contract for a write of `inputs` into `dst`: the
/// destination addresses every element at most once, and an input in the
/// same allocation either does not overlap the destination's byte span or
/// reads, for every index, exactly the element written at that index.
pub(super) fn check_write(op: &'static str, dst: &Array, inputs: &[&Array]) -> Result<()> {
    if !dst.layout.is_non_overlapping() {
        return Err(Error::Layout {
            op,
            reason: format!(
                "destination {:?} addresses some element more than once",
                dst.layout
            ),
        });
    }
    for input in inputs {
        if !spans_overlap(input, dst)? {
            continue;
        }
        let in_place = input.dtype.size() == dst.dtype.size()
            && input
                .layout
                .broadcast_to(dst.shape())
                .is_ok_and(|layout| layout.same_positions(&dst.layout));
        if !in_place {
            return Err(Error::Layout {
                op,
                reason: "an input overlaps the destination in the same buffer without \
                         reading exactly the elements written"
                    .into(),
            });
        }
    }
    Ok(())
}

/// The aliasing check for writes whose inputs are read at positions other
/// than the element written: the destination addresses each element once,
/// and no input in the same allocation overlaps its byte span.
pub(super) fn check_disjoint(op: &'static str, dst: &Array, inputs: &[&Array]) -> Result<()> {
    check_write(op, dst, &[])?;
    for input in inputs {
        if spans_overlap(input, dst)? {
            return Err(Error::Layout {
                op,
                reason: "an input overlaps the destination in the same buffer".into(),
            });
        }
    }
    Ok(())
}

/// Whether `a` and `b` lie in one allocation with intersecting byte spans.
pub(super) fn spans_overlap(a: &Array, b: &Array) -> Result<bool> {
    if !a.buffer.same_allocation(&b.buffer) {
        return Ok(false);
    }
    Ok(match (a.byte_span()?, b.byte_span()?) {
        (Some((al, ah)), Some((bl, bh))) => al < bh && bl < ah,
        _ => false,
    })
}

/// Launches one elementwise kernel writing `dst` from `inputs` broadcast to
/// its shape. `right` is `Some` for kernels taking a trailing
/// (pointer-or-null, value) pair: `Some(None)` pairs the last input's
/// pointer with a zero value, `Some(Some(bits))` passes a null pointer (or
/// no pointer for fill) with `bits` by value.
fn write(
    stream: &Stream,
    op: &'static str,
    dst: &mut Array,
    inputs: &[&Array],
    right: Option<Option<u64>>,
    kernel: impl Fn(usize) -> ElementwiseKernel,
) -> Result<Completion> {
    match prepare_write(stream, op, dst, inputs, right, kernel)? {
        Some(prepared) => prepared.run(stream),
        None => Ok(Completion::ready()),
    }
}

/// A kernel launch whose operands, arguments and launch shape are resolved
/// and whose function is loaded, so running it only enqueues. Operations
/// that enqueue several launches prepare every one before running the
/// first, so a failure leaves nothing enqueued.
pub(crate) struct PreparedLaunch {
    function: crate::kernel::Function,
    config: LaunchConfig,
    args: KernelArgs,
}

impl PreparedLaunch {
    /// # Safety
    /// `args` must match the kernel's parameters, and the kernel must stay
    /// within the buffers for the launch shape `config`.
    pub(crate) unsafe fn new(
        function: crate::kernel::Function,
        config: LaunchConfig,
        args: KernelArgs,
    ) -> Self {
        Self {
            function,
            config,
            args,
        }
    }

    pub(crate) fn run(&self, stream: &Stream) -> Result<Completion> {
        // SAFETY: established by the caller of `PreparedLaunch::new`.
        unsafe { self.function.launch(stream, self.config, &self.args) }
    }
}

impl Array {
    /// [`Self::copy_into`], prepared without enqueuing; `None` when there is
    /// nothing to copy.
    pub(crate) fn prepare_copy(
        &self,
        stream: &Stream,
        dst: &mut Array,
    ) -> Result<Option<PreparedLaunch>> {
        self.expect_dtype_of("copy_into", dst.dtype)?;
        let width = self.dtype.size();
        prepare_write(stream, "copy_into", dst, &[self], None, |rank| {
            ElementwiseKernel::Copy { width, rank }
        })
    }
}

fn prepare_write(
    stream: &Stream,
    op: &'static str,
    dst: &mut Array,
    inputs: &[&Array],
    right: Option<Option<u64>>,
    kernel: impl Fn(usize) -> ElementwiseKernel,
) -> Result<Option<PreparedLaunch>> {
    dst.check_device(stream)?;
    for input in inputs {
        input.check_device(stream)?;
    }
    let mut layouts = [dst.layout; layout::MAX_OPERANDS];
    let operand_count = 1 + inputs.len();
    for (layout, input) in layouts[1..].iter_mut().zip(inputs) {
        *layout = input.layout.broadcast_to(dst.shape())?;
    }
    let layouts = &layouts[..operand_count];
    check_write(op, dst, inputs)?;
    let n = dst.element_count();
    if n == 0 {
        return Ok(None);
    }
    let collapsed = Collapsed::new(dst.shape(), layouts);
    let rank = kernels::rank_bucket(collapsed.is_flat(), collapsed.dims.len());
    let kernel = kernel(rank);
    let mut args = KernelArgs::new();
    let operands = std::iter::once(&*dst).chain(inputs.iter().copied());
    for (index, (operand, layout)) in operands.zip(layouts).enumerate() {
        let offset = mul(layout.offset(), operand.dtype.size(), "operand offset")?;
        if index == 0 {
            args.buffer_at(&operand.buffer, offset)?;
        } else {
            args.input_at(&operand.buffer, offset)?;
        }
    }
    let value_width = inputs.first().map_or(dst.dtype, |a| a.dtype).size();
    match right {
        None => {}
        Some(None) => push_bits(&mut args, 0, value_width),
        Some(Some(bits)) => {
            if !inputs.is_empty() {
                args.value(0u64);
            }
            push_bits(&mut args, bits, value_width);
        }
    }
    args.value(n as u64);
    match (rank, kernel.operands()) {
        (0, _) => {}
        (4, 1) => push_geometry::<4, 1>(&mut args, &collapsed),
        (4, 2) => push_geometry::<4, 2>(&mut args, &collapsed),
        (4, 3) => push_geometry::<4, 3>(&mut args, &collapsed),
        (4, 4) => push_geometry::<4, 4>(&mut args, &collapsed),
        (8, 1) => push_geometry::<8, 1>(&mut args, &collapsed),
        (8, 2) => push_geometry::<8, 2>(&mut args, &collapsed),
        (8, 3) => push_geometry::<8, 3>(&mut args, &collapsed),
        (8, 4) => push_geometry::<8, 4>(&mut args, &collapsed),
        _ => unreachable!("rank buckets and operand counts are fixed"),
    }
    // SAFETY: every family takes (out, inputs..., [right pointer, value,]
    // u64 n[, geometry]) in this order with matching element types; a
    // binary kernel reads its value only when the right pointer is null.
    // Every element the output and broadcast input layouts address lies
    // within its buffer (an `Array` invariant), geometry operands without a
    // layout have zero strides, and `check_write` rejected destinations that
    // address an element twice and inputs that overlap it other than in
    // place, so no thread reads an element another thread writes.
    unsafe { prepare(stream, kernel, n, args) }.map(Some)
}

fn push_bits(args: &mut KernelArgs, bits: u64, width: usize) {
    match width {
        1 => args.value(bits as u8),
        2 => args.value(bits as u16),
        4 => args.value(bits as u32),
        _ => args.value(bits),
    };
}

/// Shape and per-operand strides (the output's first) for the strided
/// path, with unused leading dimensions of size 1. Operands beyond the
/// collapsed ones keep zero strides.
#[derive(Clone, Copy)]
#[repr(C)]
struct Geometry<const R: usize, const N: usize> {
    dims: [i64; R],
    strides: [[i64; R]; N],
}

impl<const R: usize, const N: usize> KernelValue for Geometry<R, N> {}

fn push_geometry<const R: usize, const N: usize>(args: &mut KernelArgs, collapsed: &Collapsed) {
    let mut geometry = Geometry::<R, N> {
        dims: [1; R],
        strides: [[0; R]; N],
    };
    let lead = R - collapsed.dims.len();
    for (d, &dim) in collapsed.dims.iter().enumerate() {
        geometry.dims[lead + d] = dim as i64;
        for (k, strides) in collapsed.strides.iter().enumerate().take(N) {
            geometry.strides[k][lead + d] = strides[d];
        }
    }
    args.value(geometry);
}

/// Loads `kernel` on the stream's device and prepares its launch over `n`
/// elements with a grid-stride loop.
///
/// # Safety
/// `args` must match the kernel's parameters, and the kernel must stay
/// within the buffers for `n` elements.
unsafe fn prepare(
    stream: &Stream,
    kernel: ElementwiseKernel,
    n: usize,
    args: KernelArgs,
) -> Result<PreparedLaunch> {
    let device = stream.device();
    let (function, _) = device.load_kernel(kernel.source()?, &KernelCompiler::global())?;
    let config = launch_config(device, n)?;
    // SAFETY: forwarded from the caller.
    Ok(unsafe { PreparedLaunch::new(function, config, args) })
}

/// Eight wavefronts per block, using the device's wavefront size (32 on
/// RDNA, 64 on CDNA), and at most 32 blocks per multiprocessor; the
/// kernels loop over any remaining elements.
pub(super) fn launch_config(device: &Device, n: usize) -> Result<LaunchConfig> {
    let mut config = LaunchConfig::linear(n, eight_wavefronts(device))?;
    let limit = blocks_per_multiprocessor(device, 32);
    config.grid[0] = config.grid[0].min(limit);
    Ok(config)
}

/// Eight wavefronts of the device's wavefront size, clamped to 1..=64 and
/// rounded to a power of two.
pub(super) fn eight_wavefronts(device: &Device) -> u32 {
    device.info().warp_size.clamp(1, 64).next_power_of_two() * 8
}

/// `per_multiprocessor` blocks on each of the device's multiprocessors.
pub(super) fn blocks_per_multiprocessor(device: &Device, per_multiprocessor: u32) -> u32 {
    device
        .info()
        .multiprocessor_count
        .max(1)
        .saturating_mul(per_multiprocessor)
}

/// Fails unless `dtype` is one of the `allowed` index dtypes.
pub(super) fn check_index_dtype(op: &'static str, dtype: DType, allowed: &[DType]) -> Result<()> {
    if allowed.contains(&dtype) {
        Ok(())
    } else {
        Err(Error::UnsupportedDType { op, dtype })
    }
}
