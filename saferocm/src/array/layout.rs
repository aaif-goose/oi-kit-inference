//! Strided layouts: shape, strides and element offset, and the view
//! transformations over them.

use std::fmt;

use crate::error::{Error, Result};

/// The largest supported rank.
pub const MAX_RANK: usize = 8;

/// The position of an array's elements in its buffer: element `index` lives
/// at `offset + sum(index[d] * strides[d])`, all in elements.
///
/// Strides are signed: [`Layout::flip`] produces descending addresses. A
/// stride of 0 repeats an element (broadcasting).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Layout {
    rank: usize,
    dims: [usize; MAX_RANK],
    strides: [i64; MAX_RANK],
    offset: usize,
}

impl fmt::Debug for Layout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Layout")
            .field("shape", &self.shape())
            .field("strides", &self.strides())
            .field("offset", &self.offset)
            .finish()
    }
}

fn layout_error(op: &'static str, reason: impl Into<String>) -> Error {
    Error::Layout {
        op,
        reason: reason.into(),
    }
}

pub(super) fn to_i64(value: usize, what: &'static str) -> Result<i64> {
    i64::try_from(value).map_err(|_| Error::Overflow(what))
}

/// The number of elements of `shape`, with overflow checking.
pub fn element_count(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |total, &dim| {
        total
            .checked_mul(dim)
            .ok_or(Error::Overflow("element count"))
    })
}

/// The shape both operands broadcast to: dimensions are aligned at the
/// end, and each pair must be equal or contain a 1.
pub(crate) fn broadcast_shapes(
    op: &'static str,
    lhs: &[usize],
    rhs: &[usize],
) -> Result<Vec<usize>> {
    let rank = lhs.len().max(rhs.len());
    let mut shape = vec![0; rank];
    for (d, out) in shape.iter_mut().enumerate() {
        let pick = |s: &[usize]| {
            let lead = rank - s.len();
            if d < lead {
                1
            } else {
                s[d - lead]
            }
        };
        let (a, b) = (pick(lhs), pick(rhs));
        *out = match (a, b) {
            (a, b) if a == b => a,
            (1, b) => b,
            (a, 1) => a,
            _ => {
                return Err(Error::ShapeMismatch {
                    op,
                    lhs: lhs.to_vec(),
                    rhs: rhs.to_vec(),
                })
            }
        };
    }
    Ok(shape)
}

impl Layout {
    /// A row-major contiguous layout of `shape` at element `offset`.
    pub fn contiguous(shape: &[usize], offset: usize) -> Result<Self> {
        if shape.len() > MAX_RANK {
            return Err(layout_error(
                "layout",
                format!("rank {} exceeds {MAX_RANK}", shape.len()),
            ));
        }
        element_count(shape)?;
        let mut layout = Self {
            rank: shape.len(),
            dims: [1; MAX_RANK],
            strides: [0; MAX_RANK],
            offset,
        };
        let mut stride = 1usize;
        for d in (0..shape.len()).rev() {
            layout.dims[d] = shape[d];
            layout.strides[d] = to_i64(stride, "stride")?;
            stride = stride.saturating_mul(shape[d].max(1));
        }
        Ok(layout)
    }

    /// A layout from explicit parts. Fails if the rank exceeds
    /// [`MAX_RANK`], the parts differ in length, or the element count
    /// overflows.
    pub fn new(shape: &[usize], strides: &[i64], offset: usize) -> Result<Self> {
        if shape.len() != strides.len() {
            return Err(layout_error("layout", "shape and strides differ in length"));
        }
        if shape.len() > MAX_RANK {
            return Err(layout_error(
                "layout",
                format!("rank {} exceeds {MAX_RANK}", shape.len()),
            ));
        }
        element_count(shape)?;
        let mut layout = Self {
            rank: shape.len(),
            dims: [1; MAX_RANK],
            strides: [0; MAX_RANK],
            offset,
        };
        layout.dims[..shape.len()].copy_from_slice(shape);
        layout.strides[..strides.len()].copy_from_slice(strides);
        layout.span()?;
        Ok(layout)
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn shape(&self) -> &[usize] {
        &self.dims[..self.rank]
    }

    pub fn strides(&self) -> &[i64] {
        &self.strides[..self.rank]
    }

    /// The element offset of index zero.
    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn element_count(&self) -> usize {
        // Checked at construction; views never grow the count beyond what
        // a checked constructor or broadcast accepted.
        self.shape().iter().product()
    }

    /// The lowest and one-past-highest element positions addressed, or
    /// `None` for an empty layout.
    pub fn span(&self) -> Result<Option<(usize, usize)>> {
        if self.shape().contains(&0) {
            return Ok(None);
        }
        let mut low = i128::try_from(self.offset).map_err(|_| Error::Overflow("offset"))?;
        let mut high = low;
        for (&dim, &stride) in self.shape().iter().zip(self.strides()) {
            let reach = i128::from(stride) * (dim as i128 - 1);
            if reach < 0 {
                low += reach;
            } else {
                high += reach;
            }
        }
        let low = usize::try_from(low)
            .map_err(|_| layout_error("layout", "layout addresses before its buffer"))?;
        let high = usize::try_from(high + 1).map_err(|_| Error::Overflow("layout extent"))?;
        Ok(Some((low, high)))
    }

    /// Whether the elements are stored row-major without gaps. Dimensions
    /// of size 1 are ignored, and an empty layout is contiguous.
    pub fn is_contiguous(&self) -> bool {
        if self.shape().contains(&0) {
            return true;
        }
        let mut expected = 1i64;
        for d in (0..self.rank).rev() {
            if self.dims[d] == 1 {
                continue;
            }
            if self.strides[d] != expected {
                return false;
            }
            expected = expected.saturating_mul(self.dims[d] as i64);
        }
        true
    }

    /// Whether no two indices address the same element. Checks the
    /// sufficient condition that, ordered by magnitude, every stride
    /// exceeds the reach of the smaller ones, which holds for every layout
    /// built from a contiguous one by views other than broadcasting.
    pub fn is_non_overlapping(&self) -> bool {
        if self.shape().contains(&0) {
            return true;
        }
        let mut axes: Vec<(u128, u128)> = self
            .shape()
            .iter()
            .zip(self.strides())
            .filter(|(&dim, _)| dim > 1)
            .map(|(&dim, &stride)| (u128::from(stride.unsigned_abs()), dim as u128))
            .collect();
        axes.sort_unstable();
        let mut reach = 0u128;
        for (stride, dim) in axes {
            if stride <= reach {
                return false;
            }
            reach += stride * (dim - 1);
        }
        true
    }

    /// Whether `self` and `other` address the same position for every
    /// index: equal shapes and offsets, and equal strides wherever the
    /// dimension has more than one element.
    pub(crate) fn same_positions(&self, other: &Layout) -> bool {
        self.shape() == other.shape()
            && (self.element_count() == 0
                || (self.offset == other.offset
                    && self
                        .shape()
                        .iter()
                        .zip(self.strides().iter().zip(other.strides()))
                        .all(|(&dim, (a, b))| dim <= 1 || a == b)))
    }

    /// The same bytes viewed as elements of `to` bytes instead of `from`
    /// bytes. Sizes that differ require a rank of at least 1, a unit
    /// innermost stride (or a single innermost element), and that the
    /// offset, the innermost extent and every other stride, in bytes, are
    /// multiples of the new element size. The innermost dimension is
    /// rescaled. An empty layout only needs the innermost extent to divide.
    pub fn reinterpret(&self, from: usize, to: usize) -> Result<Self> {
        if from == to {
            return Ok(*self);
        }
        let fail = |reason: String| layout_error("reinterpret", reason);
        if self.rank == 0 {
            return Err(fail(format!(
                "a rank-0 element of {from} bytes cannot be viewed as {to}-byte elements"
            )));
        }
        let last = self.rank - 1;
        let scale = |elements: i128, what: &str| -> Result<i128> {
            let bytes = elements * from as i128;
            if bytes % to as i128 != 0 {
                return Err(fail(format!(
                    "{what} of {bytes} bytes is not a multiple of {to}"
                )));
            }
            Ok(bytes / to as i128)
        };
        if self.element_count() == 0 {
            let mut shape = self.shape().to_vec();
            shape[last] = usize::try_from(scale(self.dims[last] as i128, "innermost extent")?)
                .map_err(|_| Error::Overflow("reinterpret extent"))?;
            return Self::contiguous(&shape, 0);
        }
        if self.dims[last] > 1 && self.strides[last] != 1 {
            return Err(fail(format!(
                "innermost stride {} is not 1",
                self.strides[last]
            )));
        }
        let mut layout = *self;
        layout.offset = usize::try_from(scale(self.offset as i128, "offset")?)
            .map_err(|_| Error::Overflow("reinterpret offset"))?;
        layout.dims[last] = usize::try_from(scale(self.dims[last] as i128, "innermost extent")?)
            .map_err(|_| Error::Overflow("reinterpret extent"))?;
        layout.strides[last] = 1;
        for d in 0..last {
            if self.dims[d] > 1 {
                layout.strides[d] = i64::try_from(scale(i128::from(self.strides[d]), "stride")?)
                    .map_err(|_| Error::Overflow("reinterpret stride"))?;
            }
        }
        element_count(layout.shape())?;
        layout.span()?;
        Ok(layout)
    }

    /// The same elements with shape `shape`, without moving data. Fails when
    /// the strides cannot express the new shape; the caller then makes the
    /// array contiguous first.
    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        let count = element_count(shape)?;
        if count != self.element_count() {
            return Err(Error::ShapeMismatch {
                op: "reshape",
                lhs: self.shape().to_vec(),
                rhs: shape.to_vec(),
            });
        }
        if shape.len() > MAX_RANK {
            return Err(layout_error(
                "reshape",
                format!("rank {} exceeds {MAX_RANK}", shape.len()),
            ));
        }
        if count == 0 || self.is_contiguous() {
            return Self::contiguous(shape, self.offset);
        }
        // Splits and merges dimensions within chunks of the old layout that
        // are themselves contiguous.
        let old_shape = self.shape();
        let old_strides = self.strides();
        let mut new_strides = [0i64; MAX_RANK];
        let mut view_d = shape.len() as isize - 1;
        // Counts are bounded by the element count and strides are i64, so
        // their products fit in i128.
        let mut chunk_base = i128::from(old_strides[old_strides.len() - 1]);
        let mut tensor_count: i128 = 1;
        let mut view_count: i128 = 1;
        for tensor_d in (0..old_shape.len()).rev() {
            tensor_count *= old_shape[tensor_d] as i128;
            let chunk_ends = tensor_d == 0
                || (old_shape[tensor_d - 1] != 1
                    && i128::from(old_strides[tensor_d - 1]) != tensor_count * chunk_base);
            if chunk_ends {
                while view_d >= 0 && (view_count < tensor_count || shape[view_d as usize] == 1) {
                    new_strides[view_d as usize] = i64::try_from(view_count * chunk_base)
                        .map_err(|_| Error::Overflow("reshape stride"))?;
                    view_count *= shape[view_d as usize] as i128;
                    view_d -= 1;
                }
                if view_count != tensor_count {
                    return Err(layout_error(
                        "reshape",
                        format!(
                            "shape {:?} with strides {:?} cannot be viewed as {shape:?}",
                            self.shape(),
                            self.strides()
                        ),
                    ));
                }
                if tensor_d > 0 {
                    chunk_base = i128::from(old_strides[tensor_d - 1]);
                    tensor_count = 1;
                    view_count = 1;
                }
            }
        }
        if view_d != -1 {
            return Err(layout_error(
                "reshape",
                format!("cannot view {:?} as {shape:?}", self.shape()),
            ));
        }
        Self::new(shape, &new_strides[..shape.len()], self.offset)
    }

    /// Reorders the axes: axis `d` of the result is axis `axes[d]` of `self`.
    pub fn permute(&self, axes: &[usize]) -> Result<Self> {
        if axes.len() != self.rank {
            return Err(layout_error(
                "permute",
                format!("{} axes for rank {}", axes.len(), self.rank),
            ));
        }
        let mut seen = [false; MAX_RANK];
        let mut layout = *self;
        for (d, &axis) in axes.iter().enumerate() {
            if axis >= self.rank || seen[axis] {
                return Err(layout_error(
                    "permute",
                    format!("{axes:?} is not a permutation of 0..{}", self.rank),
                ));
            }
            seen[axis] = true;
            layout.dims[d] = self.dims[axis];
            layout.strides[d] = self.strides[axis];
        }
        Ok(layout)
    }

    fn check_axis(&self, op: &'static str, axis: usize) -> Result<()> {
        if axis >= self.rank {
            return Err(layout_error(
                op,
                format!("axis {axis} out of range for rank {}", self.rank),
            ));
        }
        Ok(())
    }

    /// Exchanges axes `a` and `b`.
    pub fn swap_axes(&self, a: usize, b: usize) -> Result<Self> {
        self.check_axis("swap_axes", a)?;
        self.check_axis("swap_axes", b)?;
        let mut layout = *self;
        layout.dims.swap(a, b);
        layout.strides.swap(a, b);
        Ok(layout)
    }

    /// Elements `start, start + step, ...` below `end` along `axis`.
    pub fn slice(&self, axis: usize, start: usize, end: usize, step: usize) -> Result<Self> {
        self.check_axis("slice", axis)?;
        if step == 0 || start > end || end > self.dims[axis] {
            return Err(layout_error(
                "slice",
                format!(
                    "{start}..{end} step {step} is invalid for axis {axis} of size {}",
                    self.dims[axis]
                ),
            ));
        }
        let mut layout = *self;
        let len = (end - start).div_ceil(step);
        layout.dims[axis] = len;
        // An empty layout addresses nothing and keeps its offset, which
        // stays within the buffer.
        if layout.element_count() > 0 {
            let shift = i128::from(self.strides[axis]) * start as i128;
            layout.offset = usize::try_from(self.offset as i128 + shift)
                .map_err(|_| Error::Overflow("slice offset"))?;
            layout.strides[axis] = self.strides[axis]
                .checked_mul(to_i64(step, "slice step")?)
                .ok_or(Error::Overflow("slice stride"))?;
        }
        Ok(layout)
    }

    /// The elements of `axis` in reverse order, with a negated stride.
    pub fn flip(&self, axis: usize) -> Result<Self> {
        self.check_axis("flip", axis)?;
        let mut layout = *self;
        if self.dims[axis] > 1 && self.element_count() > 0 {
            let shift = i128::from(self.strides[axis]) * (self.dims[axis] as i128 - 1);
            layout.offset = usize::try_from(self.offset as i128 + shift)
                .map_err(|_| Error::Overflow("flip offset"))?;
            layout.strides[axis] = self.strides[axis]
                .checked_neg()
                .ok_or(Error::Overflow("flip stride"))?;
        }
        Ok(layout)
    }

    /// `len` elements from `start` along `axis`.
    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> Result<Self> {
        let end = start
            .checked_add(len)
            .ok_or(Error::Overflow("narrow end"))?;
        self.slice(axis, start, end, 1)
    }

    /// Inserts a dimension of size 1 before `axis` (`axis == rank` appends).
    pub fn expand_dims(&self, axis: usize) -> Result<Self> {
        if axis > self.rank || self.rank == MAX_RANK {
            return Err(layout_error(
                "expand_dims",
                format!("cannot insert axis {axis} into rank {}", self.rank),
            ));
        }
        let mut layout = *self;
        for d in (axis..self.rank).rev() {
            layout.dims[d + 1] = self.dims[d];
            layout.strides[d + 1] = self.strides[d];
        }
        layout.dims[axis] = 1;
        layout.strides[axis] = 0;
        layout.rank += 1;
        Ok(layout)
    }

    /// Removes `axis`, which must have size 1.
    pub fn squeeze(&self, axis: usize) -> Result<Self> {
        self.check_axis("squeeze", axis)?;
        if self.dims[axis] != 1 {
            return Err(layout_error(
                "squeeze",
                format!("axis {axis} has size {}", self.dims[axis]),
            ));
        }
        let mut layout = *self;
        for d in axis..self.rank - 1 {
            layout.dims[d] = self.dims[d + 1];
            layout.strides[d] = self.strides[d + 1];
        }
        layout.rank -= 1;
        layout.dims[layout.rank] = 1;
        layout.strides[layout.rank] = 0;
        Ok(layout)
    }

    /// Repeats size-1 and missing leading dimensions to `shape` with stride 0.
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self> {
        let mismatch = || Error::ShapeMismatch {
            op: "broadcast_to",
            lhs: self.shape().to_vec(),
            rhs: shape.to_vec(),
        };
        if shape.len() < self.rank {
            return Err(mismatch());
        }
        let mut layout = Self::contiguous(shape, self.offset)?;
        let lead = shape.len() - self.rank;
        for d in 0..shape.len() {
            layout.strides[d] = if d < lead {
                0
            } else if self.dims[d - lead] == shape[d] {
                self.strides[d - lead]
            } else if self.dims[d - lead] == 1 {
                0
            } else {
                return Err(mismatch());
            };
        }
        Ok(layout)
    }
}

/// A vector of at most `N` copyable elements stored inline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InlineVec<T: Copy, const N: usize> {
    items: [T; N],
    len: usize,
}

impl<T: Copy + Default, const N: usize> InlineVec<T, N> {
    pub fn new() -> Self {
        Self {
            items: [T::default(); N],
            len: 0,
        }
    }

    pub fn as_slice(&self) -> &[T] {
        self
    }

    /// Appends `item`; panics beyond `N` elements.
    pub fn push(&mut self, item: T) {
        self.items[self.len] = item;
        self.len += 1;
    }
}

impl<T: Copy + Default, const N: usize> FromIterator<T> for InlineVec<T, N> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut out = Self::new();
        for item in iter {
            out.push(item);
        }
        out
    }
}

impl<T: Copy, const N: usize> std::ops::Deref for InlineVec<T, N> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.items[..self.len]
    }
}

impl<T: Copy, const N: usize> std::ops::DerefMut for InlineVec<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.items[..self.len]
    }
}

/// The most operands of one collapsed launch geometry.
pub(crate) const MAX_OPERANDS: usize = 4;

/// Element geometry shared by the operands of one elementwise launch:
/// broadcast output shape and per-operand strides, with dimensions of size
/// 1 dropped and dimensions merged where every operand allows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Collapsed {
    pub dims: InlineVec<usize, MAX_RANK>,
    /// `strides[k][d]` for operand `k`.
    pub strides: InlineVec<InlineVec<i64, MAX_RANK>, MAX_OPERANDS>,
}

impl Default for InlineVec<i64, MAX_RANK> {
    fn default() -> Self {
        Self::new()
    }
}

impl Collapsed {
    /// `layouts` must all have `shape`; at most [`MAX_OPERANDS`] of them.
    pub fn new(shape: &[usize], layouts: &[Layout]) -> Self {
        let mut strides: InlineVec<&[i64], MAX_OPERANDS> = InlineVec {
            items: [&[]; MAX_OPERANDS],
            len: 0,
        };
        for layout in layouts {
            strides.push(layout.strides());
        }
        Self::from_strides(shape, &strides)
    }

    /// [`Self::new`] for operands given by their strides over `shape`.
    pub fn from_strides(shape: &[usize], operands: &[&[i64]]) -> Self {
        let mut dims = InlineVec::<usize, MAX_RANK>::new();
        let mut strides = InlineVec::<InlineVec<i64, MAX_RANK>, MAX_OPERANDS>::new();
        for _ in operands {
            strides.push(InlineVec::new());
        }
        for (d, &dim) in shape.iter().enumerate() {
            if dim == 1 {
                continue;
            }
            let mergeable = dims.last().is_some_and(|_| {
                operands.iter().enumerate().all(|(k, operand)| {
                    let previous = *strides[k].last().unwrap_or(&0);
                    previous == operand[d].saturating_mul(dim as i64)
                })
            });
            if mergeable {
                *dims.last_mut().expect("checked non-empty") *= dim;
                for (k, operand) in operands.iter().enumerate() {
                    *strides[k].last_mut().expect("same length as dims") = operand[d];
                }
            } else {
                dims.push(dim);
                for (k, operand) in operands.iter().enumerate() {
                    strides[k].push(operand[d]);
                }
            }
        }
        Self { dims, strides }
    }

    /// Whether every operand reads element `i` at its offset plus `i`.
    pub fn is_flat(&self) -> bool {
        self.dims.len() <= 1 && self.strides.iter().all(|s| s.iter().all(|&x| x == 1))
    }
}
