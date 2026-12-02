//! Strided device arrays and their elementwise operators.
//!
//! An [`Array`] is a [`DeviceBuffer`] with a dtype and a [`Layout`]. Views
//! share the buffer, so every use recorded by any view keeps the one
//! allocation alive until that work completes. Arrays are immutable
//! values: every operator writes a new contiguous array, so views never
//! observe writes.
//!
//! Every operation enqueues on the given [`Stream`] and returns without
//! waiting, except readbacks to the host. Work on different streams is
//! ordered by the caller with [`Stream::wait`]. Shape, dtype and device
//! checks happen before anything is enqueued.

mod kernels;
mod layout;
mod scalar;

use crate::device::Device;
use crate::dtype::{DType, Element};
use crate::error::{mul, Error, Result};
use crate::kernel::{KernelArgs, KernelCompiler, KernelValue, LaunchConfig};
use crate::memory::{as_bytes, as_bytes_mut, DeviceBuffer, PinnedBuffer};
use crate::stream::Stream;

pub use kernels::{storage_dtype, BinaryOp, ElementwiseKernel, UnaryOp, RANK_BUCKETS};
pub use layout::{broadcast_shapes, element_count, Layout, MAX_RANK};
pub use scalar::Scalar;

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
    /// outside the buffer.
    pub fn from_buffer(buffer: DeviceBuffer, dtype: DType, layout: Layout) -> Result<Self> {
        if let Some((_, end)) = layout.span()? {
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
        }
        Ok(Self {
            buffer,
            dtype,
            layout,
        })
    }

    /// A new contiguous array with uninitialized contents.
    pub fn empty(device: &Device, dtype: DType, shape: &[usize]) -> Result<Self> {
        let layout = Layout::contiguous(shape, 0)?;
        let bytes = mul(layout.element_count(), dtype.size(), "array bytes")?;
        Self::from_buffer(device.allocate(bytes)?, dtype, layout)
    }

    /// A new array of zeros.
    pub fn zeros(stream: &Stream, dtype: DType, shape: &[usize]) -> Result<Self> {
        let array = Self::empty(stream.device(), dtype, shape)?;
        let bytes = array.byte_len()?;
        if bytes > 0 {
            stream.memset(&array.buffer, 0, bytes, 0)?;
        }
        Ok(array)
    }

    /// A new array with every element `value` cast to `dtype`.
    pub fn full(stream: &Stream, dtype: DType, shape: &[usize], value: Scalar) -> Result<Self> {
        let array = Self::empty(stream.device(), dtype, shape)?;
        let n = array.element_count();
        if n == 0 {
            return Ok(array);
        }
        let bits = value.to_bits(dtype);
        let storage = storage_dtype(dtype);
        let mut args = KernelArgs::new();
        args.buffer(&array.buffer);
        match storage {
            DType::U8 => args.value(bits as u8),
            DType::U16 => args.value(bits as u16),
            DType::U32 => args.value(bits as u32),
            _ => args.value(bits),
        };
        args.value(n as u64);
        // SAFETY: the fill kernel takes (T* out, T value, u64 n) and writes
        // `n` elements of the freshly allocated output.
        unsafe { launch(stream, ElementwiseKernel::Fill { storage }, n, &args)? };
        Ok(array)
    }

    /// A new array from raw element bytes in row-major order. Bool bytes
    /// must be 0 or 1.
    ///
    /// The bytes are staged in a pinned buffer and copied asynchronously, so
    /// `bytes` need not outlive the call and the host does not wait for the
    /// copy; the pinned buffer is released once the copy completes.
    pub fn from_bytes(
        stream: &Stream,
        dtype: DType,
        shape: &[usize],
        bytes: &[u8],
    ) -> Result<Self> {
        let array = Self::empty(stream.device(), dtype, shape)?;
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
        if len > 0 {
            let mut staging = PinnedBuffer::new(stream.device(), len)?;
            staging.as_mut_slice()?.copy_from_slice(bytes);
            stream.copy_host_to_device(&staging, 0, &array.buffer, 0, len)?;
        }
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

    /// The elements' bytes in row-major order. Enqueues a copy, then waits
    /// for it and everything before it on `stream`.
    pub fn to_bytes(&self, stream: &Stream) -> Result<Vec<u8>> {
        let source = self.contiguous(stream)?;
        let len = source.byte_len()?;
        if len == 0 {
            return Ok(Vec::new());
        }
        let offset = mul(source.layout.offset(), self.dtype.size(), "array offset")?;
        let mut staging = PinnedBuffer::new(stream.device(), len)?;
        stream.copy_device_to_host(&source.buffer, offset, &mut staging, 0, len)?;
        Ok(staging.as_slice()?.to_vec())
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
        let storage = storage_dtype(self.dtype);
        let out = elementwise(stream, "contiguous", self.dtype, &[self], |rank| {
            ElementwiseKernel::Cast {
                from: storage,
                to: storage,
                rank,
            }
        })?;
        Ok(out)
    }

    /// The elements converted to `dtype` (see the casting rules in the
    /// crate README). Casting to the same dtype returns this array.
    pub fn cast(&self, stream: &Stream, dtype: DType) -> Result<Self> {
        if dtype == self.dtype {
            return Ok(self.clone());
        }
        let from = self.dtype;
        elementwise(stream, "cast", dtype, &[self], |rank| {
            ElementwiseKernel::Cast {
                from,
                to: dtype,
                rank,
            }
        })
    }

    /// `op` applied to every element.
    pub fn unary(&self, stream: &Stream, op: UnaryOp) -> Result<Self> {
        if !op.supports(self.dtype) {
            return Err(Error::UnsupportedDType {
                op: op.name(),
                dtype: self.dtype,
            });
        }
        let dtype = self.dtype;
        elementwise(stream, op.name(), dtype, &[self], |rank| {
            ElementwiseKernel::Unary { op, dtype, rank }
        })
    }

    /// `op` applied to broadcast pairs of elements. Both operands must have
    /// the same dtype.
    pub fn binary(&self, stream: &Stream, op: BinaryOp, rhs: &Array) -> Result<Self> {
        if rhs.dtype != self.dtype {
            return Err(Error::DTypeMismatch {
                op: op.name(),
                expected: self.dtype,
                found: rhs.dtype,
            });
        }
        if !op.supports(self.dtype) {
            return Err(Error::UnsupportedDType {
                op: op.name(),
                dtype: self.dtype,
            });
        }
        let dtype = self.dtype;
        elementwise(stream, op.name(), op.output(dtype), &[self, rhs], |rank| {
            ElementwiseKernel::Binary { op, dtype, rank }
        })
    }

    /// `op` with `value`, cast to this array's dtype, as the right operand.
    pub fn binary_scalar(&self, stream: &Stream, op: BinaryOp, value: Scalar) -> Result<Self> {
        if !op.supports(self.dtype) {
            return Err(Error::UnsupportedDType {
                op: op.name(),
                dtype: self.dtype,
            });
        }
        self.check_device(stream)?;
        let rhs = Self::full(stream, self.dtype, &[], value)?;
        self.binary(stream, op, &rhs)
    }

    /// Elements of `on_true` where this Bool array is true, else of
    /// `on_false`, with all three broadcast together. `on_true` and
    /// `on_false` must have the same dtype.
    pub fn where_select(&self, stream: &Stream, on_true: &Array, on_false: &Array) -> Result<Self> {
        self.expect_dtype("where", DType::Bool)?;
        if on_true.dtype != on_false.dtype {
            return Err(Error::DTypeMismatch {
                op: "where",
                expected: on_true.dtype,
                found: on_false.dtype,
            });
        }
        let storage = storage_dtype(on_true.dtype);
        elementwise(
            stream,
            "where",
            on_true.dtype,
            &[self, on_true, on_false],
            |rank| ElementwiseKernel::Where { storage, rank },
        )
    }

    fn check_device(&self, stream: &Stream) -> Result<()> {
        stream.device().same_as(self.device())
    }
}

fn zeroed<T: Element>() -> T {
    // SAFETY: `T: Pod` accepts the all-zero bit pattern.
    unsafe { std::mem::zeroed() }
}

/// Broadcast shape, strides and launch of one elementwise kernel over
/// `inputs`, writing a new contiguous array of `out_dtype`.
fn elementwise(
    stream: &Stream,
    op: &'static str,
    out_dtype: DType,
    inputs: &[&Array],
    kernel: impl Fn(usize) -> ElementwiseKernel,
) -> Result<Array> {
    for input in inputs {
        input.check_device(stream)?;
    }
    let mut shape = inputs[0].shape().to_vec();
    for input in &inputs[1..] {
        shape = broadcast_shapes(op, &shape, input.shape())?;
    }
    if shape.len() > MAX_RANK {
        return Err(Error::Layout {
            op,
            reason: format!("rank {} exceeds {MAX_RANK}", shape.len()),
        });
    }
    let layouts: Vec<Layout> = inputs
        .iter()
        .map(|input| input.layout.broadcast_to(&shape))
        .collect::<Result<_>>()?;
    let out = Array::empty(stream.device(), out_dtype, &shape)?;
    let n = out.element_count();
    if n == 0 {
        return Ok(out);
    }
    let collapsed = Collapsed::new(&shape, &layouts);
    let rank = kernels::rank_bucket(collapsed.is_flat(), collapsed.dims.len());
    let mut args = KernelArgs::new();
    args.buffer(&out.buffer);
    for (input, layout) in inputs.iter().zip(&layouts) {
        let offset = mul(layout.offset(), input.dtype.size(), "operand offset")?;
        args.buffer_at(&input.buffer, offset)?;
    }
    args.value(n as u64);
    match (rank, inputs.len()) {
        (0, _) => {}
        (4, 1) => push_geometry::<4, 1>(&mut args, &collapsed),
        (4, 2) => push_geometry::<4, 2>(&mut args, &collapsed),
        (4, 3) => push_geometry::<4, 3>(&mut args, &collapsed),
        (8, 1) => push_geometry::<8, 1>(&mut args, &collapsed),
        (8, 2) => push_geometry::<8, 2>(&mut args, &collapsed),
        (8, 3) => push_geometry::<8, 3>(&mut args, &collapsed),
        _ => unreachable!("rank buckets and operand counts are fixed"),
    }
    // SAFETY: every family takes (out, inputs..., u64 n[, geometry]) in this
    // order with matching element types, and every input element the
    // broadcast layouts address lies within its buffer (an `Array`
    // invariant), as does every output element below `n`.
    unsafe { launch(stream, kernel(rank), n, &args)? };
    Ok(out)
}

/// Output shape and per-operand strides for the strided path, with unused
/// leading dimensions of size 1.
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
        for k in 0..N {
            geometry.strides[k][lead + d] = collapsed.strides[k][d];
        }
    }
    args.value(geometry);
}

/// Loads `kernel` on the stream's device and launches it over `n`
/// elements with a grid-stride loop.
///
/// # Safety
/// `args` must match the kernel's parameters, and the kernel must stay
/// within the buffers for `n` elements.
unsafe fn launch(
    stream: &Stream,
    kernel: ElementwiseKernel,
    n: usize,
    args: &KernelArgs,
) -> Result<()> {
    let device = stream.device();
    let compiler = KernelCompiler::global();
    let (function, _) = device.load_kernel(kernel.source()?, &compiler)?;
    // SAFETY: forwarded from the caller.
    unsafe { function.launch(stream, launch_config(device, n)?, args)? };
    Ok(())
}

/// Eight wavefronts per block, using the device's wavefront size (32 on
/// RDNA, 64 on CDNA), and at most 32 blocks per multiprocessor; the
/// kernels loop over any remaining elements.
fn launch_config(device: &Device, n: usize) -> Result<LaunchConfig> {
    let info = device.info();
    let block = info.warp_size.clamp(1, 64) * 8;
    let mut config = LaunchConfig::linear(n, block)?;
    let limit = info.multiprocessor_count.max(1).saturating_mul(32);
    config.grid[0] = config.grid[0].min(limit);
    Ok(config)
}
