//! One-sided real Cooley–Tukey transform with radix-four stages.
//!
//! The order of the F32 operations matters for phase features. Normalizing
//! a quiet bin can amplify a one-ULP difference in a large intermediate.
//! Use real butterflies, conjugate symmetry and explicit fused products
//! instead of transforming complex inputs with a zero imaginary part.

use rustfft::num_complex::Complex32;

pub(super) struct RadixFour {
    roots: Vec<Complex32>,
    scratch: Vec<Complex32>,
}

impl RadixFour {
    pub(super) fn plan(length: usize) -> Option<Self> {
        let mut base = length;
        while base >= 4 && base.is_multiple_of(4) {
            base /= 4;
        }
        if !matches!(base, 1 | 2 | 3 | 5) {
            return None;
        }
        let roots = (0..=length / 2)
            .map(|i| {
                let angle = std::f64::consts::TAU * i as f64 / length as f64;
                let (sin, cos) = angle.sin_cos();
                Complex32::new(cos as f32, -sin as f32)
            })
            .collect();
        Some(Self {
            roots,
            scratch: vec![Complex32::default(); length],
        })
    }

    pub(super) fn transform(&mut self, input: &[f32], output: &mut [Complex32]) {
        transform(input, 1, output, &mut self.scratch, &self.roots);
    }
}

// Split the real sequence into four interleaved transforms. Alternating
// the two buffers keeps workspace linear and avoids per-frame allocations.
fn transform(
    input: &[f32],
    stride: usize,
    output: &mut [Complex32],
    scratch: &mut [Complex32],
    roots: &[Complex32],
) {
    let n = output.len();
    if n < 4 || n == 5 {
        real_base(input, stride, output, roots);
        return;
    }
    let m = n / 4;
    for (j, (sub, work)) in scratch
        .chunks_exact_mut(m)
        .zip(output.chunks_exact_mut(m))
        .enumerate()
    {
        transform(&input[j * stride..], stride * 4, sub, work, roots);
    }
    let (a, bcd) = scratch.split_at(m);
    let (b, cd) = bcd.split_at(m);
    let (c, d) = cd.split_at(m);
    for k in 0..m.div_ceil(2) {
        let rotate = |x: Complex32, harmonic: usize| {
            let w = roots[k * stride * harmonic];
            Complex32::new(
                w.re.mul_add(x.re, -w.im * x.im),
                w.re.mul_add(x.im, w.im * x.re),
            )
        };
        let (a, b, c, d) = (a[k], rotate(b[k], 1), rotate(c[k], 2), rotate(d[k], 3));
        let even = a + c;
        let odd = b + d;
        let skew = Complex32::new(b.im - d.im, d.re - b.re);
        output[k] = even + odd;
        output[m + k] = (a - c) + skew;
        output[2 * m - k] = (even - odd).conj();
        if k != 0 {
            output[m - k] = ((a - c) - skew).conj();
        }
    }

    // The subtransforms' Nyquist bins are real. Pair the two diagonal
    // contributions before the common rotation by pi/4.
    if m.is_multiple_of(2) {
        let k = m / 2;
        let re = std::f32::consts::FRAC_1_SQRT_2 * (b[k].re - d[k].re);
        let im = -std::f32::consts::FRAC_1_SQRT_2 * (b[k].re + d[k].re);
        output[k] = Complex32::new(a[k].re + re, im - c[k].re);
        output[m + k] = Complex32::new(a[k].re - re, im + c[k].re);
    }
}

fn real_base(input: &[f32], stride: usize, output: &mut [Complex32], roots: &[Complex32]) {
    let x = |i: usize| input[i * stride];
    match output.len() {
        1 => output[0] = x(0).into(),
        2 => {
            output[0] = (x(0) + x(1)).into();
            output[1] = (x(0) - x(1)).into();
        }
        3 => {
            let pair = x(1) + x(2);
            let root = roots[stride];
            output[0] = (x(0) + pair).into();
            output[1] = Complex32::new(root.re.mul_add(pair, x(0)), root.im * (x(1) - x(2)));
        }
        5 => {
            let (a, b) = (x(1) + x(4), x(2) + x(3));
            let (c, d) = (x(1) - x(4), x(2) - x(3));
            let (p, q) = (roots[stride], roots[2 * stride]);
            output[0] = (x(0) + a + b).into();
            output[1] = Complex32::new(
                q.re.mul_add(b, p.re.mul_add(a, x(0))),
                p.im.mul_add(c, q.im * d),
            );
            output[2] = Complex32::new(
                p.re.mul_add(b, q.re.mul_add(a, x(0))),
                q.im.mul_add(c, -p.im * d),
            );
        }
        _ => unreachable!("plan selects a supported real base"),
    }
}
