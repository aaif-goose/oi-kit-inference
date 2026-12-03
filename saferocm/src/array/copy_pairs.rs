//! Several independent copies in one launch.

use std::sync::OnceLock;

use crate::completion::Completion;
use crate::error::{mul, Error, Result};
use crate::kernel::{KernelArgs, KernelCompiler, KernelSource, KernelValue, TemplateArg};
use crate::kernels::{instantiated, SourceTable};
use crate::stream::Stream;

use super::layout::Collapsed;
use super::{check_write, launch_config, spans_overlap, Array};

/// The most pairs [`Array::copy_pairs`] copies in one launch.
pub const MAX_COPY_PAIRS: usize = 4;

/// Dimensions of each pair after merging (see [`Array::copy_pairs`]).
const PAIR_RANK: usize = 4;

/// The pair copy kernel for one element width in bytes (1, 2, 4 or 8).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CopyPairsKernel {
    pub width: usize,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct Geometry {
    count: [i64; MAX_COPY_PAIRS],
    dims: [[i64; PAIR_RANK]; MAX_COPY_PAIRS],
    src: [[i64; PAIR_RANK]; MAX_COPY_PAIRS],
    dst: [[i64; PAIR_RANK]; MAX_COPY_PAIRS],
}

impl KernelValue for Geometry {}

const COPY_PAIRS_BODY: &str = r#"
#if WIDTH == 1
typedef unsigned char U;
#elif WIDTH == 2
typedef unsigned short U;
#elif WIDTH == 4
typedef unsigned int U;
#else
typedef unsigned long long U;
#endif
struct saferocm_copy_pairs {
    long long count[4];
    long long dims[4][4];
    long long src[4][4];
    long long dst[4][4];
};
extern "C" __global__ void ENTRY(
    U* d0, const U* s0, U* d1, const U* s1, U* d2, const U* s2, U* d3, const U* s3,
    saferocm_copy_pairs g)
{
    const long long total = g.count[0] + g.count[1] + g.count[2] + g.count[3];
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        int p = 0;
        long long e = i;
        while (e >= g.count[p]) {
            e -= g.count[p];
            ++p;
        }
        long long so = 0;
        long long dof = 0;
        for (int d = 3; d >= 0; --d) {
            const long long k = e % g.dims[p][d];
            e /= g.dims[p][d];
            so += k * g.src[p][d];
            dof += k * g.dst[p][d];
        }
        U* dst = p == 0 ? d0 : p == 1 ? d1 : p == 2 ? d2 : d3;
        const U* src = p == 0 ? s0 : p == 1 ? s1 : p == 2 ? s2 : s3;
        dst[dof] = src[so];
    }
}
"#;

impl CopyPairsKernel {
    /// The kernel source, instantiated once per process.
    pub fn source(&self) -> Result<&'static KernelSource> {
        if ![1, 2, 4, 8].contains(&self.width) {
            return Err(Error::InvalidArgument(format!(
                "copy_pairs: no kernel for {}-byte elements",
                self.width
            )));
        }
        static TABLE: OnceLock<SourceTable> = OnceLock::new();
        instantiated(
            &TABLE,
            COPY_PAIRS_BODY,
            "saferocm_copy_pairs",
            &[("WIDTH", TemplateArg::Int(self.width as i64))],
        )
    }

    /// Every instantiation, for ahead-of-time compilation.
    pub fn catalogue() -> Vec<CopyPairsKernel> {
        [1, 2, 4, 8].map(|width| Self { width }).to_vec()
    }
}

impl Array {
    /// Copies each source into its destination, as [`Self::copy_into`]
    /// does without broadcasting, in one launch: up to [`MAX_COPY_PAIRS`]
    /// pairs, each of equal shapes and one dtype, with one element size
    /// across the pairs. Every destination follows `copy_into`'s rules
    /// against its own source and shares no bytes with another pair's
    /// source, and destinations must not share bytes. Each
    /// pair's dimensions are merged where its two layouts allow; a pair
    /// that keeps more than four dimensions makes the call copy pair by
    /// pair instead (one launch each). Empty pairs copy nothing.
    pub fn copy_pairs(stream: &Stream, pairs: &mut [(&Array, &mut Array)]) -> Result<Completion> {
        const OP: &str = "copy_pairs";
        if pairs.is_empty() || pairs.len() > MAX_COPY_PAIRS {
            return Err(Error::InvalidArgument(format!(
                "copy_pairs: {} pairs, expected 1 to {MAX_COPY_PAIRS}",
                pairs.len()
            )));
        }
        let width = pairs[0].0.dtype.size();
        let sources: Vec<&Array> = pairs.iter().map(|(source, _)| *source).collect();
        for (index, (source, destination)) in pairs.iter().enumerate() {
            source.check_device(stream)?;
            destination.check_device(stream)?;
            source.expect_dtype_of(OP, destination.dtype)?;
            if source.dtype.size() != width {
                return Err(Error::InvalidArgument(format!(
                    "copy_pairs: elements of {} and {width} bytes in one call",
                    source.dtype.size()
                )));
            }
            if source.shape() != destination.shape() {
                return Err(Error::ShapeMismatch {
                    op: OP,
                    lhs: source.shape().to_vec(),
                    rhs: destination.shape().to_vec(),
                });
            }
            // Threads of one launch read one pair's source while others
            // write another pair's destination, so only a pair's own source
            // may share its destination's elements.
            check_write(OP, destination, &[*source])?;
            for (other, other_source) in sources.iter().enumerate() {
                if other != index && spans_overlap(other_source, destination)? {
                    return Err(Error::Layout {
                        op: OP,
                        reason: "a destination shares bytes with another pair's source".into(),
                    });
                }
            }
            for (_, other) in &pairs[..index] {
                if spans_overlap(destination, other)? {
                    return Err(Error::Layout {
                        op: OP,
                        reason: "two destinations share bytes".into(),
                    });
                }
            }
        }
        let collapsed: Vec<Collapsed> = pairs
            .iter()
            .map(|(source, destination)| {
                Collapsed::new(destination.shape(), &[destination.layout, source.layout])
            })
            .collect();
        if collapsed.iter().any(|c| c.dims.len() > PAIR_RANK) {
            let mut completions = Vec::with_capacity(pairs.len());
            for (source, destination) in pairs.iter_mut() {
                completions.push(source.copy_into(stream, destination)?);
            }
            return Ok(Completion::join(&completions));
        }
        let mut geometry = Geometry::default();
        let mut total = 0usize;
        for (p, c) in collapsed.iter().enumerate() {
            let count = pairs[p].1.element_count();
            geometry.count[p] = count as i64;
            total += count;
            let lead = PAIR_RANK - c.dims.len();
            for d in 0..PAIR_RANK {
                let (dim, dst, src) = if d < lead {
                    (1, 0, 0)
                } else {
                    let k = d - lead;
                    (c.dims[k] as i64, c.strides[0][k], c.strides[1][k])
                };
                geometry.dims[p][d] = dim;
                geometry.dst[p][d] = dst;
                geometry.src[p][d] = src;
            }
        }
        for dims in &mut geometry.dims[pairs.len()..] {
            *dims = [1; PAIR_RANK];
        }
        if total == 0 {
            return Ok(Completion::ready());
        }
        let device = stream.device();
        let (function, _) = device.load_kernel(
            CopyPairsKernel { width }.source()?,
            &KernelCompiler::global(),
        )?;
        let mut args = KernelArgs::new();
        for p in 0..MAX_COPY_PAIRS {
            match pairs.get(p) {
                Some((source, destination)) => {
                    args.buffer_at(
                        &destination.buffer,
                        mul(destination.layout.offset(), width, "copy_pairs offset")?,
                    )?
                    .input_at(
                        &source.buffer,
                        mul(source.layout.offset(), width, "copy_pairs offset")?,
                    )?;
                }
                None => {
                    args.value(0u64).value(0u64);
                }
            }
        }
        args.value(geometry);
        // SAFETY: the kernel takes four (destination, source) pointer pairs
        // and the geometry. Element `e < count[p]` of pair `p` is decomposed
        // over its merged dimensions, which address exactly the positions of
        // the pair's two layouts (equal shapes), all within their buffers
        // (an `Array` invariant); pairs beyond the given ones have no
        // elements, so their null pointers are never dereferenced. Every
        // destination writes each element once and overlaps no source except
        // by reading the element it writes, and no other destination.
        unsafe { function.launch(stream, launch_config(device, total)?, &args) }
    }
}
