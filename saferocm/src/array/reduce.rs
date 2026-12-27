//! Reductions over axes, arg reductions, moments, max/sum-exp and softmax.
//!
//! The reduced axes are split from the kept ones: each output position is
//! a row of the reduced elements. See [`super::reduce_kernels`] for the
//! kernel and [`ReduceOrder`] for the accumulation order.

use crate::completion::Completion;
use crate::device::Device;
use crate::dtype::DType;
use crate::error::{mul, Error, Result};
use crate::kernel::{KernelArgs, KernelCompiler, KernelValue, LaunchConfig};
use crate::memory::DeviceBuffer;
use crate::stream::Stream;

use super::layout::{Collapsed, InlineVec};
use super::reduce_kernels::{
    accumulator_dtype, ArgOp, ReduceKernel, ReduceKind, ReduceOp, ARG_INDEX_DTYPES, STATE_BYTES,
};
use super::{
    blocks_per_multiprocessor, check_index_dtype, check_write, eight_wavefronts, expect,
    spans_overlap, Array, MAX_RANK,
};

/// The accumulation order of float reductions.
///
/// Integer, Bool, max/min and arg reductions are exact, so their result
/// does not depend on the order. Float sums, products, means, moments and
/// softmax normalizers do.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum ReduceOrder {
    /// An order fixed by the row length `n` alone, the same on every
    /// device: rows of at most [`AUTO_ROW`] elements reduce as `Lanes(l)`
    /// with `l = min(2^ceil(log2(ceil(n / 4))), AUTO_LANES)`; longer rows
    /// are cut into segments of `s = max(AUTO_SEGMENT, 2^ceil(log2(ceil(n /
    /// AUTO_SEGMENTS))))` elements (the last one shorter), each reduced as
    /// `Lanes(AUTO_LANES)` counted from the segment's first element, and
    /// the segment results reduce as `Lanes(m)` in segment order with `m =
    /// min(2^ceil(log2(ceil(segments / 4))), AUTO_LANES)`. The device
    /// decides only whether a row's segments run in parallel blocks or one
    /// after another in one group.
    #[default]
    Auto,
    /// A fixed order on every device: element `j` of a row goes to lane
    /// `j % lanes`, each lane accumulates its elements in ascending `j`
    /// starting from the identity (`-0` for sums), and the lanes merge
    /// pairwise, lane `i` taking lane `i + s` for `s = lanes / 2, ..., 1`.
    /// `lanes` is a power of two from 1 (a sequential left fold) to 1024.
    /// One pass, one group of `lanes` threads per row.
    Lanes(u32),
}

/// The largest supported [`ReduceOrder::Lanes`] count.
pub const MAX_LANES: u32 = 1024;

/// The most lanes of a [`ReduceOrder::Auto`] row or segment: a block of
/// eight 32-wide wavefronts, the smallest such block of any HIP device.
pub const AUTO_LANES: u32 = 256;

/// The longest [`ReduceOrder::Auto`] row reduced without segments: sixteen
/// elements per lane of [`AUTO_LANES`].
pub const AUTO_ROW: u64 = 4096;

/// The shortest segment of a long [`ReduceOrder::Auto`] row: four elements
/// per lane of [`AUTO_LANES`].
pub const AUTO_SEGMENT: u64 = 1024;

/// Segments a long [`ReduceOrder::Auto`] row is cut into at most: enough
/// blocks for one row to spread over a device; longer rows take longer
/// segments.
pub const AUTO_SEGMENTS: u64 = 128;

/// Launch geometry of one reduction: rows of kept positions, `n` reduced
/// elements per row, and the lanes, segments and block size per stage.
struct Plan {
    rows: u64,
    n: u64,
    block: u32,
    group: u32,
    segs: u64,
    seg_len: u64,
    merge_group: u32,
}

fn block_size(device: &Device) -> u32 {
    eight_wavefronts(device).next_power_of_two()
}

/// The lanes of an [`ReduceOrder::Auto`] fold of `n` elements.
fn auto_lanes(n: u64) -> u32 {
    n.div_ceil(4)
        .max(1)
        .next_power_of_two()
        .min(u64::from(AUTO_LANES)) as u32
}

/// The lanes per row and the block size of a one-pass reduction of rows of
/// `n` elements in `order`: the given lanes, or for `Auto` the lanes of a
/// row of at most [`AUTO_ROW`] elements.
pub(super) fn single_pass_lanes(device: &Device, n: u64, order: ReduceOrder) -> Result<(u32, u32)> {
    let base = block_size(device);
    let lanes = match order {
        ReduceOrder::Lanes(lanes) => {
            if !lanes.is_power_of_two() || lanes > MAX_LANES {
                return Err(Error::InvalidArgument(format!(
                    "reduction lanes {lanes} must be a power of two up to {MAX_LANES}"
                )));
            }
            lanes
        }
        ReduceOrder::Auto => auto_lanes(n),
    };
    Ok((lanes, base.max(lanes)))
}

fn plan(device: &Device, rows: u64, n: u64, order: ReduceOrder) -> Result<Plan> {
    let (group, block) = single_pass_lanes(device, n, order)?;
    let seg_len = match order {
        ReduceOrder::Auto if n > AUTO_ROW => {
            AUTO_SEGMENT.max(n.div_ceil(AUTO_SEGMENTS).next_power_of_two())
        }
        _ => n.max(1),
    };
    let segs = if n == 0 { 1 } else { n.div_ceil(seg_len) };
    let merge_group = auto_lanes(segs);
    Ok(Plan {
        rows,
        n,
        block,
        group,
        segs,
        seg_len: if n == 0 { 0 } else { seg_len },
        merge_group,
    })
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Geometry<const RD: usize> {
    kdims: [i64; 8],
    kin: [i64; 8],
    kout0: [i64; 8],
    kout1: [i64; 8],
    rdims: [i64; RD],
    rin: [i64; RD],
    rout: [i64; RD],
}

impl<const RD: usize> KernelValue for Geometry<RD> {}

/// Dimensions or strides over at most [`MAX_RANK`] axes, stored inline.
type Dims = InlineVec<usize, MAX_RANK>;
type Strides = InlineVec<i64, MAX_RANK>;

/// The split of an input's axes into kept rows and reduced elements, with
/// the strides of the input and up to two outputs (kept: input, out0, out1;
/// reduced: input, element output), each collapsed.
struct Split {
    kept: Collapsed,
    reduced: Collapsed,
    rows: u64,
    n: u64,
}

impl Split {
    fn reduced_bucket(&self) -> usize {
        if self.reduced.dims.len() <= 1 {
            1
        } else {
            8
        }
    }

    fn geometry<const RD: usize>(&self) -> Geometry<RD> {
        let mut g = Geometry::<RD> {
            kdims: [1; 8],
            kin: [0; 8],
            kout0: [0; 8],
            kout1: [0; 8],
            rdims: [1; RD],
            rin: [0; RD],
            rout: [0; RD],
        };
        let (dims, strides) = (&self.kept.dims, &self.kept.strides);
        let lead = 8 - dims.len();
        for (d, &dim) in dims.iter().enumerate() {
            g.kdims[lead + d] = dim as i64;
            g.kin[lead + d] = strides[0][d];
            g.kout0[lead + d] = strides[1][d];
            g.kout1[lead + d] = strides[2][d];
        }
        let (dims, strides) = (&self.reduced.dims, &self.reduced.strides);
        let lead = RD - dims.len();
        for (d, &dim) in dims.iter().enumerate() {
            g.rdims[lead + d] = dim as i64;
            g.rin[lead + d] = strides[0][d];
            g.rout[lead + d] = strides[1][d];
        }
        g
    }
}

/// Validates `axes` against `rank`: non-empty, distinct and in range.
fn reduced_mask(op: &'static str, rank: usize, axes: &[usize]) -> Result<[bool; 8]> {
    let mut mask = [false; 8];
    if axes.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "{op} needs at least one axis"
        )));
    }
    for &axis in axes {
        if axis >= rank || mask[axis] {
            return Err(Error::Layout {
                op,
                reason: format!("axes {axes:?} are not distinct axes of rank {rank}"),
            });
        }
        mask[axis] = true;
    }
    Ok(mask)
}

/// The output shape of reducing `shape` over the `mask` axes.
fn reduced_shape(shape: &[usize], mask: &[bool; 8], keep_dims: bool) -> Dims {
    shape
        .iter()
        .enumerate()
        .filter_map(|(d, &dim)| match (mask[d], keep_dims) {
            (false, _) => Some(dim),
            (true, true) => Some(1),
            (true, false) => None,
        })
        .collect()
}

/// The strides of `dst` for each input axis: its own strides when it kept
/// the reduced axes, otherwise its strides for the kept axes in order and
/// 0 for the reduced ones.
fn output_strides(
    op: &'static str,
    shape: &[usize],
    mask: &[bool; 8],
    dst: &Array,
) -> Result<Strides> {
    let rank = shape.len();
    let keep = reduced_shape(shape, mask, true);
    let drop = reduced_shape(shape, mask, false);
    if dst.rank() == rank && dst.shape() == &*keep {
        Ok((0..rank)
            .map(|d| if mask[d] { 0 } else { dst.strides()[d] })
            .collect())
    } else if dst.shape() == &*drop {
        let mut kept = dst.strides().iter();
        Ok((0..rank)
            .map(|d| {
                if mask[d] {
                    0
                } else {
                    *kept.next().expect("kept axes match")
                }
            })
            .collect())
    } else {
        Err(Error::ShapeMismatch {
            op,
            lhs: keep.to_vec(),
            rhs: dst.shape().to_vec(),
        })
    }
}

fn split(
    input: &Array,
    mask: &[bool; 8],
    out0: &[i64],
    out1: &[i64],
    element_out: Option<&[i64]>,
) -> Split {
    let rank = input.rank();
    let mut kept_dims = Dims::new();
    let mut kept_strides = [Strides::new(); 3];
    let mut red_dims = Dims::new();
    let mut red_strides = [Strides::new(); 2];
    for d in 0..rank {
        let dim = input.shape()[d];
        if mask[d] {
            red_dims.push(dim);
            red_strides[0].push(input.strides()[d]);
            red_strides[1].push(element_out.map_or(0, |s| s[d]));
        } else {
            kept_dims.push(dim);
            kept_strides[0].push(input.strides()[d]);
            kept_strides[1].push(out0[d]);
            kept_strides[2].push(out1[d]);
        }
    }
    let rows = kept_dims.iter().product::<usize>() as u64;
    let n = red_dims.iter().product::<usize>() as u64;
    Split {
        kept: Collapsed::from_strides(
            &kept_dims,
            &[&kept_strides[0], &kept_strides[1], &kept_strides[2]],
        ),
        reduced: Collapsed::from_strides(&red_dims, &[&red_strides[0], &red_strides[1]]),
        rows,
        n,
    }
}

/// Fails if the two outputs share bytes of one allocation.
fn check_disjoint_outputs(op: &'static str, a: &Array, b: &Array) -> Result<()> {
    if spans_overlap(a, b)? {
        return Err(Error::Layout {
            op,
            reason: "the two outputs overlap in the same buffer".into(),
        });
    }
    Ok(())
}

/// The operand pointers of a reduction launch.
struct Operands<'a> {
    input: &'a Array,
    out0: &'a Array,
    out1: Option<&'a Array>,
}

fn push_pointer(args: &mut KernelArgs, array: Option<&Array>) -> Result<()> {
    match array {
        Some(array) => {
            let offset = mul(array.layout.offset(), array.dtype.size(), "operand offset")?;
            args.buffer_at(&array.buffer, offset)?;
        }
        None => {
            args.value(0u64);
        }
    }
    Ok(())
}

fn push_scratch(args: &mut KernelArgs, buffer: Option<&DeviceBuffer>) {
    match buffer {
        Some(buffer) => {
            args.buffer(buffer);
        }
        None => {
            args.value(0u64);
        }
    }
}

/// Runs the stages of one reduction: whole rows, or segments then their
/// merge, and for softmax the final element pass.
fn run(
    stream: &Stream,
    kernel: ReduceKernel,
    operands: Operands<'_>,
    split: &Split,
    plan: &Plan,
) -> Result<Completion> {
    let device = stream.device();
    let softmax = matches!(kernel.kind, ReduceKind::Softmax | ReduceKind::LogSoftmax);
    // Segmented rows run their two stages in one pass when the rows alone
    // give every multiprocessor several groups; the order is the same.
    let row_groups = plan.rows / u64::from(plan.block / plan.group);
    let one_pass = row_groups >= u64::from(blocks_per_multiprocessor(device, 4));
    let part = if plan.segs > 1 && !one_pass {
        let states = mul(plan.rows as usize, plan.segs as usize, "partial states")?;
        Some(stream.allocate(mul(states, STATE_BYTES, "partial bytes")?)?)
    } else {
        None
    };
    let fin = if softmax {
        Some(stream.allocate(mul(plan.rows as usize, STATE_BYTES, "row states")?)?)
    } else {
        None
    };
    crate::profiling::record(|s| {
        s.scratch(
            part.as_ref().map_or(0, DeviceBuffer::len) + fin.as_ref().map_or(0, DeviceBuffer::len),
        );
    });
    let (function, _) = device.load_kernel(kernel.source()?, &KernelCompiler::global())?;
    let launch = |stage: i32, group: u32, segs: u64, seg_len: u64| -> Result<Completion> {
        let mut args = KernelArgs::new();
        let input = operands.input;
        args.input_at(
            &input.buffer,
            mul(input.layout.offset(), input.dtype.size(), "operand offset")?,
        )?;
        push_pointer(&mut args, Some(operands.out0))?;
        push_pointer(&mut args, operands.out1)?;
        push_scratch(&mut args, part.as_ref());
        push_scratch(&mut args, fin.as_ref());
        args.value(plan.rows as i64)
            .value(plan.n as i64)
            .value(segs as i64)
            .value(seg_len as i64)
            .value(stage)
            .value(group as i32)
            .value(plan.merge_group as i32);
        match split.reduced_bucket() {
            1 => args.value(split.geometry::<1>()),
            _ => args.value(split.geometry::<8>()),
        };
        let virt = if stage == 2 || stage == 4 {
            plan.rows
        } else {
            plan.rows * segs
        };
        let per_block = u64::from(plan.block / group);
        let limit = u64::from(blocks_per_multiprocessor(device, 32));
        let blocks = virt.div_ceil(per_block).clamp(1, limit);
        let config = LaunchConfig {
            grid: [blocks as u32, 1, 1],
            block: [plan.block, 1, 1],
            shared_memory_bytes: plan.block * STATE_BYTES as u32,
        };
        // SAFETY: the arguments follow the template's parameter list. Every
        // input element a row addresses lies within the input (an `Array`
        // invariant over the same shape and strides), every output position
        // within its output, and the partial and row-state buffers hold
        // `rows * segs` and `rows` states (stage 4 uses no partial states).
        // The merge group is at most the block size. Outputs were checked not to
        // overlap the input other than in place for softmax, where each
        // element is read and written by the same thread.
        unsafe { function.launch(stream, config, &args) }
    };
    let mut last = if plan.segs > 1 && one_pass {
        launch(4, plan.group, plan.segs, plan.seg_len)?
    } else if plan.segs > 1 {
        launch(1, plan.group, plan.segs, plan.seg_len)?;
        launch(2, plan.merge_group, plan.segs, plan.seg_len)?
    } else {
        launch(0, plan.group, 1, plan.n)?
    };
    if softmax {
        last = launch(3, plan.group, plan.segs, plan.seg_len)?;
    }
    Ok(last)
}

impl Array {
    /// `op` over `axes`, in [`ReduceOrder::Auto`]. The output drops the
    /// reduced axes, or keeps them with size 1 when `keep_dims` is set.
    /// See the crate README for identities, NaN and rounding rules.
    pub fn reduce(
        &self,
        stream: &Stream,
        op: ReduceOp,
        axes: &[usize],
        keep_dims: bool,
    ) -> Result<Array> {
        self.reduce_ordered(stream, op, axes, keep_dims, ReduceOrder::Auto)
    }

    /// [`Self::reduce`] in the given accumulation order.
    pub fn reduce_ordered(
        &self,
        stream: &Stream,
        op: ReduceOp,
        axes: &[usize],
        keep_dims: bool,
        order: ReduceOrder,
    ) -> Result<Array> {
        let mask = reduced_mask(op.name(), self.rank(), axes)?;
        self.check_reduce(op)?;
        let shape = reduced_shape(self.shape(), &mask, keep_dims);
        let mut out = Array::empty_on(stream, op.output(self.dtype), &shape)?;
        self.reduce_into(stream, op, axes, order, &mut out)?;
        Ok(out)
    }

    /// Writes `op` over `axes` into `dst`, whose shape is the reduced
    /// shape with or without the reduced axes and whose dtype is
    /// `op.output`. `dst` must not overlap this array.
    pub fn reduce_into(
        &self,
        stream: &Stream,
        op: ReduceOp,
        axes: &[usize],
        order: ReduceOrder,
        dst: &mut Array,
    ) -> Result<Completion> {
        self.check_reduce(op)?;
        expect(op.name(), op.output(self.dtype), dst.dtype)?;
        let kind = ReduceKind::Value(op);
        self.reduction(stream, kind, axes, order, dst, None, op.needs_elements())
    }

    fn check_reduce(&self, op: ReduceOp) -> Result<()> {
        if op.supports(self.dtype) {
            Ok(())
        } else {
            Err(Error::UnsupportedDType {
                op: op.name(),
                dtype: self.dtype,
            })
        }
    }

    /// The index of the largest (`ArgMax`) or smallest (`ArgMin`) element
    /// along `axis` as `index` (I32 or I64): the first NaN if there is one,
    /// otherwise the first occurrence of the extreme value. An empty axis
    /// is an error.
    pub fn arg_reduce(
        &self,
        stream: &Stream,
        op: ArgOp,
        axis: usize,
        keep_dims: bool,
        index: DType,
    ) -> Result<Array> {
        let mask = reduced_mask(op.name(), self.rank(), &[axis])?;
        let shape = reduced_shape(self.shape(), &mask, keep_dims);
        let mut out = Array::empty_on(stream, index, &shape)?;
        self.arg_reduce_into(stream, op, axis, &mut out)?;
        Ok(out)
    }

    /// Writes [`Self::arg_reduce`] into `dst`, whose dtype selects the
    /// index dtype.
    pub fn arg_reduce_into(
        &self,
        stream: &Stream,
        op: ArgOp,
        axis: usize,
        dst: &mut Array,
    ) -> Result<Completion> {
        check_index_dtype(op.name(), dst.dtype, &ARG_INDEX_DTYPES)?;
        if let Some(&extent) = self.shape().get(axis) {
            let limit = if dst.dtype == DType::I32 {
                i32::MAX as usize
            } else {
                i64::MAX as usize
            };
            if extent > limit.saturating_add(1) {
                return Err(Error::Overflow("arg reduction index"));
            }
        }
        self.reduction(
            stream,
            ReduceKind::Arg(op),
            &[axis],
            ReduceOrder::Auto,
            dst,
            None,
            true,
        )
    }

    /// The mean and population variance over `axes` of a float array, in
    /// the accumulator dtype (F32, or F64 for F64). Each lane uses
    /// Welford's update and lanes merge with Chan's formula. An empty
    /// reduction gives NaN; rows with non-finite elements give unspecified
    /// values.
    pub fn moments(
        &self,
        stream: &Stream,
        axes: &[usize],
        keep_dims: bool,
    ) -> Result<(Array, Array)> {
        let mask = reduced_mask("moments", self.rank(), axes)?;
        let shape = reduced_shape(self.shape(), &mask, keep_dims);
        let acc = accumulator_dtype(self.dtype);
        let mut mean = Array::empty_on(stream, acc, &shape)?;
        let mut variance = Array::empty_on(stream, acc, &shape)?;
        self.moments_into(stream, axes, ReduceOrder::Auto, &mut mean, &mut variance)?;
        Ok((mean, variance))
    }

    /// Writes [`Self::moments`] into `mean` and `variance`, which must not
    /// overlap each other or this array.
    pub fn moments_into(
        &self,
        stream: &Stream,
        axes: &[usize],
        order: ReduceOrder,
        mean: &mut Array,
        variance: &mut Array,
    ) -> Result<Completion> {
        self.check_float("moments")?;
        let acc = accumulator_dtype(self.dtype);
        expect("moments", acc, mean.dtype)?;
        expect("moments", acc, variance.dtype)?;
        self.reduction(
            stream,
            ReduceKind::Moments,
            axes,
            order,
            mean,
            Some(variance),
            false,
        )
    }

    /// The maximum along `axis` and the sum of `exp(x - max)`, in the
    /// accumulator dtype: the per-row state of an online softmax. Lanes
    /// keep a running maximum and rescale their sums when it grows. The
    /// sum is NaN when the maximum is not finite (a NaN or `+inf` element,
    /// or only `-inf` elements); an empty axis gives `-inf` and NaN.
    pub fn max_sum_exp(
        &self,
        stream: &Stream,
        axis: usize,
        keep_dims: bool,
    ) -> Result<(Array, Array)> {
        let mask = reduced_mask("max_sum_exp", self.rank(), &[axis])?;
        let shape = reduced_shape(self.shape(), &mask, keep_dims);
        let acc = accumulator_dtype(self.dtype);
        let mut max = Array::empty_on(stream, acc, &shape)?;
        let mut sum = Array::empty_on(stream, acc, &shape)?;
        self.max_sum_exp_into(stream, axis, ReduceOrder::Auto, &mut max, &mut sum)?;
        Ok((max, sum))
    }

    /// Writes [`Self::max_sum_exp`] into `max` and `sum`.
    pub fn max_sum_exp_into(
        &self,
        stream: &Stream,
        axis: usize,
        order: ReduceOrder,
        max: &mut Array,
        sum: &mut Array,
    ) -> Result<Completion> {
        self.check_float("max_sum_exp")?;
        let acc = accumulator_dtype(self.dtype);
        expect("max_sum_exp", acc, max.dtype)?;
        expect("max_sum_exp", acc, sum.dtype)?;
        self.reduction(
            stream,
            ReduceKind::MaxSumExp,
            &[axis],
            order,
            max,
            Some(sum),
            false,
        )
    }

    /// `exp(x - max) / sum(exp(x - max))` along `axis` of a float array,
    /// computed from [`Self::max_sum_exp`]'s row state and rounded once to
    /// this dtype. Rows whose maximum is not finite are NaN.
    pub fn softmax(&self, stream: &Stream, axis: usize) -> Result<Array> {
        let mut out = Array::empty_on(stream, self.dtype, self.shape())?;
        self.softmax_into(stream, axis, false, ReduceOrder::Auto, &mut out)?;
        Ok(out)
    }

    /// `(x - max) - log(sum(exp(x - max)))` along `axis`, like
    /// [`Self::softmax`].
    pub fn log_softmax(&self, stream: &Stream, axis: usize) -> Result<Array> {
        let mut out = Array::empty_on(stream, self.dtype, self.shape())?;
        self.softmax_into(stream, axis, true, ReduceOrder::Auto, &mut out)?;
        Ok(out)
    }

    /// Writes [`Self::softmax`] (or [`Self::log_softmax`] when `log`) into
    /// `dst`, which has this array's shape and dtype. Writing in place is
    /// allowed.
    pub fn softmax_into(
        &self,
        stream: &Stream,
        axis: usize,
        log: bool,
        order: ReduceOrder,
        dst: &mut Array,
    ) -> Result<Completion> {
        let kind = if log {
            ReduceKind::LogSoftmax
        } else {
            ReduceKind::Softmax
        };
        self.check_float(kind.name())?;
        expect(kind.name(), self.dtype, dst.dtype)?;
        if dst.shape() != self.shape() {
            return Err(Error::ShapeMismatch {
                op: kind.name(),
                lhs: self.shape().to_vec(),
                rhs: dst.shape().to_vec(),
            });
        }
        self.reduction(stream, kind, &[axis], order, dst, None, false)
    }

    fn check_float(&self, op: &'static str) -> Result<()> {
        if self.dtype.is_float() {
            Ok(())
        } else {
            Err(Error::UnsupportedDType {
                op,
                dtype: self.dtype,
            })
        }
    }

    /// Validates and launches one reduction of `kind` writing `dst` (and
    /// `second` for two-output kinds).
    #[allow(clippy::too_many_arguments)]
    fn reduction(
        &self,
        stream: &Stream,
        kind: ReduceKind,
        axes: &[usize],
        order: ReduceOrder,
        dst: &mut Array,
        second: Option<&mut Array>,
        needs_elements: bool,
    ) -> Result<Completion> {
        let op = kind.name();
        self.check_device(stream)?;
        dst.check_device(stream)?;
        let mask = reduced_mask(op, self.rank(), axes)?;
        let softmax = matches!(kind, ReduceKind::Softmax | ReduceKind::LogSoftmax);
        let (out0, element_out) = if softmax {
            let strides: Strides = (0..self.rank())
                .map(|d| if mask[d] { 0 } else { dst.strides()[d] })
                .collect();
            let element: Strides = (0..self.rank())
                .map(|d| if mask[d] { dst.strides()[d] } else { 0 })
                .collect();
            (strides, Some(element))
        } else {
            (output_strides(op, self.shape(), &mask, dst)?, None)
        };
        check_write(op, dst, &[self])?;
        let out1 = match &second {
            Some(second) => {
                second.check_device(stream)?;
                if second.shape() != dst.shape() {
                    return Err(Error::ShapeMismatch {
                        op,
                        lhs: dst.shape().to_vec(),
                        rhs: second.shape().to_vec(),
                    });
                }
                check_write(op, second, &[self])?;
                check_disjoint_outputs(op, dst, second)?;
                output_strides(op, self.shape(), &mask, second)?
            }
            None => (0..self.rank()).map(|_| 0).collect(),
        };
        let split = split(self, &mask, &out0, &out1, element_out.as_deref());
        if needs_elements && split.n == 0 {
            return Err(Error::InvalidArgument(format!(
                "{op} of an empty axis has no value"
            )));
        }
        if split.rows == 0 || (softmax && split.n == 0) {
            return Ok(Completion::ready());
        }
        let kernel = ReduceKernel {
            kind,
            dtype: self.dtype,
            output: dst.dtype,
            reduced: split.reduced_bucket(),
        };
        let plan = plan(stream.device(), split.rows, split.n, order)?;
        let operands = Operands {
            input: self,
            out0: dst,
            out1: second.as_deref(),
        };
        run(stream, kernel, operands, &split, &plan)
    }
}
