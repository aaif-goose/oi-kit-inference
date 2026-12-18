//! One-sided real Cooley–Tukey transform with radix-four stages.
//!
//! The order of the F32 operations matters for phase features. Normalizing
//! a quiet bin can amplify a one-ULP difference in a large intermediate.
//! Use real butterflies, conjugate symmetry and explicit fused products
//! instead of transforming complex inputs with a zero imaginary part.

use rustfft::num_complex::Complex32;

pub(super) fn roots(length: usize) -> Option<std::sync::Arc<[Complex32]>> {
    let mut base = length;
    while base >= 4 && base.is_multiple_of(4) {
        base /= 4;
    }
    if !matches!(base, 1 | 2 | 3 | 5 | 25) {
        return None;
    }
    let roots = (0..=length / 2)
        .map(|i| {
            let angle = std::f64::consts::TAU * i as f64 / length as f64;
            let (sin, cos) = libm::sincos(angle);
            Complex32::new(cos as f32, -sin as f32)
        })
        .collect();
    Some(roots)
}

// Split the real sequence into four interleaved transforms. Alternating
// the two buffers keeps workspace linear and avoids per-frame allocations.
pub(super) fn transform(
    input: &[f32],
    stride: usize,
    output: &mut [Complex32],
    scratch: &mut [Complex32],
    roots: &[Complex32],
) {
    // Generic x86-64 binaries otherwise call libm for each fused rotation.
    // Dispatch a whole stage so its explicit mul_add operations can use
    // hardware FMA without changing the order of the butterflies.
    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    if let Some(simd) = pulp::x86::V3::try_new() {
        return simd.vectorize(|| stage(input, stride, output, scratch, roots));
    }
    stage(input, stride, output, scratch, roots)
}

#[inline(always)]
fn stage(
    input: &[f32],
    stride: usize,
    output: &mut [Complex32],
    scratch: &mut [Complex32],
    roots: &[Complex32],
) {
    match output.len() {
        1..=3 | 5 => return real_base(input, stride, output, roots),
        8 => return real_eight(input, stride, output),
        25 => return real_twenty_five(input, stride, output, scratch, roots),
        _ => (),
    }
    let m = output.len() / 4;
    for j in 0..4 {
        let sub = &mut scratch[j * m..(j + 1) * m];
        let input = &input[j * stride..];
        if m == 8 {
            real_eight(input, stride * 4, sub);
        } else {
            transform(
                input,
                stride * 4,
                sub,
                &mut output[j * m..(j + 1) * m],
                roots,
            );
        }
    }
    // Expose fixed bounds for the common power-of-two stages so the
    // compiler can unroll the butterflies and eliminate bounds checks.
    match output.len() {
        32 => combine(&mut output[..32], &scratch[..32], roots, stride),
        128 => combine(&mut output[..128], &scratch[..128], roots, stride),
        512 => combine(&mut output[..512], &scratch[..512], roots, stride),
        _ => combine(output, scratch, roots, stride),
    }
}

#[inline(always)]
fn combine(output: &mut [Complex32], scratch: &[Complex32], roots: &[Complex32], stride: usize) {
    let m = output.len() / 4;
    let (a, bcd) = scratch.split_at(m);
    let (b, cd) = bcd.split_at(m);
    let (c, d) = cd.split_at(m);
    let [a0, b0, c0, d0] = [a[0].re, b[0].re, c[0].re, d[0].re];
    let even = a0 + c0;
    let odd = b0 + d0;
    output[0] = (even + odd).into();
    output[m] = Complex32::new(a0 - c0, d0 - b0);
    output[2 * m] = (even - odd).into();
    for k in 1..m.div_ceil(2) {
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
        output[m - k] = ((a - c) - skew).conj();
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

#[inline(always)]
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

// Two radix-five stages. Combine the two conjugate pairs with the
// roots at 2π/5 and 4π/5. Each pair supplies both k and -k.
#[cfg_attr(target_arch = "x86_64", inline(always))]
fn real_twenty_five(
    input: &[f32],
    stride: usize,
    out: &mut [Complex32],
    work: &mut [Complex32],
    roots: &[Complex32],
) {
    const M: usize = 5;
    for j in 0..5 {
        let sub = &mut work[j * M..(j + 1) * M];
        real_base(&input[j * stride..], stride * 5, sub, roots);
    }
    let p = roots[stride * M];
    let q = roots[2 * stride * M];
    for k in 0..=M / 2 {
        let term = |j: usize| {
            let w = roots[k * stride * j];
            let x = work[j * M + k];
            Complex32::new(
                w.re.mul_add(x.re, -w.im * x.im),
                w.re.mul_add(x.im, w.im * x.re),
            )
        };
        let (x, b, c, d, e) = (work[k], term(1), term(2), term(3), term(4));
        let (a, t, u, v) = (b + e, c + d, b - e, c - d);
        let pair = |r: Complex32, s: Complex32, sign: f32| {
            let f = |x: f32, a: f32, t: f32| s.re.mul_add(t, r.re.mul_add(a, x));
            let g = |u: f32, v: f32| r.im.mul_add(u, sign * s.im * v);
            (
                Complex32::new(f(x.re, a.re, t.re), f(x.im, a.im, t.im)),
                Complex32::new(-g(u.im, v.im), g(u.re, v.re)),
            )
        };
        let (a1, b1) = pair(p, q, 1.0);
        let (a2, b2) = pair(q, p, -1.0);
        out[k] = x + a + t;
        out[M + k] = a1 + b1;
        out[2 * M + k] = a2 + b2;
        if k != 0 {
            out[M - k] = (a1 - b1).conj();
            out[2 * M - k] = (a2 - b2).conj();
        }
    }
}

#[inline(always)]
fn real_eight(input: &[f32], stride: usize, out: &mut [Complex32]) {
    let a = |i: usize| input[i * stride] + input[(i + 4) * stride];
    let b = |i: usize| input[i * stride] - input[(i + 4) * stride];
    let even = a(0) + a(2);
    let odd = a(1) + a(3);
    out[0] = (even + odd).into();
    out[2] = Complex32::new(a(0) - a(2), a(3) - a(1));
    out[4] = (even - odd).into();
    let re = std::f32::consts::FRAC_1_SQRT_2 * (b(1) - b(3));
    let im = -std::f32::consts::FRAC_1_SQRT_2 * (b(1) + b(3));
    out[1] = Complex32::new(b(0) + re, im - b(2));
    out[3] = Complex32::new(b(0) - re, im + b(2));
}
