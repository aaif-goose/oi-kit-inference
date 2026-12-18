//! Host F32 real FFT over sample slices and row-major tensor values.
//!
//! Tensor values cross to the host through [`Tensor::to_f32_vec`] and return through
//! [`Tensor::from_f32_slice`], so the caller's tensor backend owns placement
//! and completion. Each lane along the selected axis transforms independently.

mod real;

use rayon::prelude::*;
use rustfft::{num_complex::Complex32, FftPlanner};
use std::sync::Arc;

use crate::{
    operation_geometry::{InverseRealFftGeometry, RealFftGeometry},
    Error, Tensor, TensorElementType,
};

/// Reusable one-sided, unnormalized FP32 transform of real host samples.
/// The plan shares coefficients across streams. Each worker owns a workspace.
#[derive(Clone)]
pub struct RealFftPlan {
    length: usize,
    algorithm: Algorithm,
}

#[derive(Clone)]
enum Algorithm {
    Real(Arc<[Complex32]>),
    Complex(Arc<dyn rustfft::Fft<f32>>),
}

/// Working storage for a single stream of independent real frames.
pub struct RealFft<'a> {
    plan: &'a RealFftPlan,
    spectrum: Vec<Complex32>,
    scratch: Vec<Complex32>,
}

impl RealFftPlan {
    /// Uses real butterflies with explicit FP32 rotations for lengths
    /// `b * 4^k` with `b` in `{1, 2, 3, 5, 25}`. Other lengths use RustFFT's
    /// host planner, which can select a target-specific SIMD factorization.
    pub fn new(length: usize) -> Result<Self, Error> {
        if length == 0 || length > isize::MAX as usize / size_of::<Complex32>() {
            return Err(Error::backend("invalid real FFT length"));
        }
        let algorithm = match real::roots(length) {
            Some(roots) => Algorithm::Real(roots),
            None => Algorithm::Complex(FftPlanner::new().plan_fft_forward(length)),
        };
        Ok(Self { length, algorithm })
    }

    /// Allocates reusable storage once, independently of the frame count.
    pub fn workspace(&self) -> RealFft<'_> {
        let scratch = match &self.algorithm {
            Algorithm::Real(_) => self.length,
            Algorithm::Complex(plan) => plan.get_inplace_scratch_len(),
        };
        RealFft {
            plan: self,
            spectrum: vec![Complex32::default(); self.length],
            scratch: vec![Complex32::default(); scratch],
        }
    }
}

impl RealFft<'_> {
    /// Transforms one frame. Returns the first `length / 2 + 1` frequency bins.
    pub fn forward(&mut self, input: &[f32]) -> Result<&[Complex32], Error> {
        if input.len() != self.plan.length {
            return Err(Error::backend("input length differs from FFT plan"));
        }
        match &self.plan.algorithm {
            Algorithm::Real(roots) => {
                real::transform(input, 1, &mut self.spectrum, &mut self.scratch, roots)
            }
            Algorithm::Complex(plan) => {
                for (value, &sample) in self.spectrum.iter_mut().zip(input) {
                    *value = Complex32::new(sample, 0.0);
                }
                plan.process_with_scratch(&mut self.spectrum, &mut self.scratch);
            }
        }
        Ok(&self.spectrum[..self.plan.length / 2 + 1])
    }
}

/// Unnormalized one-sided real FFT with the contract of [`Tensor::host_rfft`].
pub fn rfft<T: Tensor>(
    input: &T,
    length: i32,
    axis: i32,
    context: &T::Context,
) -> Result<(T, T), Error> {
    let geometry = RealFftGeometry::new(input.shape(), length, axis)?;
    let axis = geometry.axis();
    let shape = input.shape();
    let last = shape.len() as i32 - 1;
    let input = f32_lanes(input, axis, last, context)?;
    let length = length as usize;
    let bins = length / 2 + 1;
    let plan = RealFftPlan::new(length)?;
    let rows = input.len() / length;
    let count = rows * bins;
    // Each span of independent frames has one workspace and borrows the
    // same plan. Avoid starting the host pool for small or streaming inputs.
    let tasks = if rows >= 64 && input.len() >= 65_536 {
        rayon::current_num_threads().min(4)
    } else {
        1
    };
    let (real, imaginary) = if tasks == 1 {
        let mut fft = plan.workspace();
        let (mut real, mut imaginary) = (Vec::with_capacity(count), Vec::with_capacity(count));
        for row in input.chunks_exact(length) {
            let lane = fft.forward(row)?;
            real.extend(lane.iter().map(|value| value.re));
            imaginary.extend(lane.iter().map(|value| value.im));
        }
        (real, imaginary)
    } else {
        let span = rows.div_ceil(tasks);
        let mut real = vec![0.0; count];
        let mut imaginary = vec![0.0; count];
        input
            .par_chunks(span * length)
            .zip(real.par_chunks_mut(span * bins))
            .zip(imaginary.par_chunks_mut(span * bins))
            .try_for_each(|((samples, re), im)| {
                let mut fft = plan.workspace();
                for ((row, real), imaginary) in samples
                    .chunks_exact(length)
                    .zip(re.chunks_exact_mut(bins))
                    .zip(im.chunks_exact_mut(bins))
                {
                    for ((re, im), z) in real.iter_mut().zip(imaginary).zip(fft.forward(row)?) {
                        *re = z.re;
                        *im = z.im;
                    }
                }
                Ok::<(), Error>(())
            })?;
        (real, imaginary)
    };
    Ok((
        restore_axis(&real, shape, axis, last, bins as i32, context)?,
        restore_axis(&imaginary, shape, axis, last, bins as i32, context)?,
    ))
}

/// Inverse real FFT with the contract of [`Tensor::irfft`].
pub fn irfft<T: Tensor>(
    real: &T,
    imaginary: &T,
    length: i32,
    axis: i32,
    context: &T::Context,
) -> Result<T, Error> {
    let geometry = InverseRealFftGeometry::new(real.shape(), imaginary.shape(), length, axis)?;
    let axis = geometry.axis();
    let shape = real.shape();
    let last = shape.len() as i32 - 1;
    let real = f32_lanes(real, axis, last, context)?;
    let imaginary = f32_lanes(imaginary, axis, last, context)?;
    let length = length as usize;
    let bins = length / 2 + 1;
    let plan = FftPlanner::new().plan_fft_inverse(length);
    let mut scratch = vec![Complex32::default(); plan.get_inplace_scratch_len()];
    let mut lane = vec![Complex32::default(); length];
    let mut output = Vec::with_capacity(real.len() / bins * length);
    for (real, imaginary) in real.chunks_exact(bins).zip(imaginary.chunks_exact(bins)) {
        lane[0] = Complex32::new(real[0], 0.0);
        for bin in 1..bins {
            if length - bin == bin {
                lane[bin] = Complex32::new(real[bin], 0.0);
            } else {
                let value = Complex32::new(real[bin], imaginary[bin]);
                lane[bin] = value;
                lane[length - bin] = value.conj();
            }
        }
        plan.process_with_scratch(&mut lane, &mut scratch);
        output.extend(lane.iter().map(|value| value.re / length as f32));
    }
    restore_axis(&output, shape, axis, last, length as i32, context)
}

fn f32_lanes<T: Tensor>(
    tensor: &T,
    axis: i32,
    last: i32,
    context: &T::Context,
) -> Result<Vec<f32>, Error> {
    if tensor.element_type() != Some(TensorElementType::F32) {
        return Err(Error::backend("real FFT requires F32 tensors"));
    }
    tensor.swap_axes(axis, last, context)?.to_f32_vec(context)
}

fn restore_axis<T: Tensor>(
    values: &[f32],
    shape: &[i32],
    axis: i32,
    last: i32,
    width: i32,
    context: &T::Context,
) -> Result<T, Error> {
    let mut shape = shape.to_vec();
    shape.swap(axis as usize, last as usize);
    shape[last as usize] = width;
    T::from_f32_slice(values, &shape, context)?.swap_axes(axis, last, context)
}
