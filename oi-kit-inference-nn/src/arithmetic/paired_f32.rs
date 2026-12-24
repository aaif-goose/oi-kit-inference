//! Hyperbolic tangent and rotary tables with two-component binary32 intermediate arithmetic.
// Adapted from SLEEF xtanhf, expk2f and df.h at revision
// 5a1d179df9cf652951b59010a2d2075372d67f68. See THIRD-PARTY-NOTICES.

#[derive(Clone, Copy)]
struct Pair(f32, f32);

impl Pair {
    fn sum(self, rhs: Self) -> Self {
        let high = self.0 + rhs.0;
        let carried = high - self.0;
        let low = (self.0 - (high - carried)) + (rhs.0 - carried);
        Self(high, low + (self.1 + rhs.1))
    }
    fn ordered_sum(self, rhs: Self) -> Self {
        let high = self.0 + rhs.0;
        let error = (self.0 - high) + rhs.0;
        Self(high, (error + self.1) + rhs.1)
    }
    fn mul(self, rhs: Self) -> Self {
        let high = self.0 * rhs.0;
        let error = self.0.mul_add(rhs.0, -high);
        Self(high, self.0.mul_add(rhs.1, self.1.mul_add(rhs.0, error)))
    }
    fn square(self) -> Self {
        let high = self.0 * self.0;
        Self(
            high,
            (self.0 + self.0).mul_add(self.1, self.0.mul_add(self.0, -high)),
        )
    }
    fn reciprocal(self) -> Self {
        let high = self.0.recip();
        let error = (-self.1).mul_add(high, (-self.0).mul_add(high, 1.0));
        Self(high, high * error)
    }
    fn divide(self, rhs: Self) -> f32 {
        let inverse = rhs.0.recip();
        let quotient = self.0 * inverse;
        let quotient_error = self.0.mul_add(inverse, -quotient);
        let inverse_error = (-rhs.1).mul_add(inverse, (-rhs.0).mul_add(inverse, 1.0));
        quotient + quotient.mul_add(inverse_error, self.1.mul_add(inverse, quotient_error))
    }
}

fn paired_exp(x: f32) -> Pair {
    let exponent = (x * std::f32::consts::LOG2_E).round_ties_even() as i32;
    let multiple = exponent as f32;
    let reduced = Pair(x, 0.0)
        .sum(Pair(multiple * -0.693_145_75, 0.0))
        .sum(Pair(multiple * -1.428_606_8e-6, 0.0));
    let polynomial = 0.000_198_096_02_f32
        .mul_add(reduced.0, 0.001_394_256_5)
        .mul_add(reduced.0, 0.008_333_457)
        .mul_add(reduced.0, 0.041_666_374);
    let tail = reduced
        .mul(Pair(polynomial, 0.0))
        .sum(Pair(0.166_666_66, 0.0));
    let tail = reduced.mul(tail).sum(Pair(0.5, 0.0));
    let fraction = reduced.sum(reduced.square().mul(tail));
    let Pair(hi, lo) = Pair(1.0, 0.0).ordered_sum(fraction);
    let scale = f32::from_bits(((127 + exponent) as u32) << 23);
    Pair(hi * scale, lo * scale)
}

pub fn tanh(value: f32) -> f32 {
    if value.is_nan() {
        return value;
    }
    if value.abs() > 8.664_34 {
        return 1.0f32.copysign(value);
    }
    let exponential = paired_exp(value.abs());
    let inverse = exponential.reciprocal();
    let difference = exponential.ordered_sum(Pair(-inverse.0, -inverse.1));
    difference
        .divide(exponential.ordered_sum(inverse))
        .copysign(value)
}

// Adapted from SLEEF xsinf_u1 and xcosf_u1 at the revision above.
fn reduced_sine(angle: f32, quadrant: f32) -> f32 {
    // Split pi/2 keeps cancellation near multiples of pi/2 in the low word.
    let t = Pair(angle, 0.0)
        .sum(Pair(quadrant * -1.570_739_7, 0.0))
        .sum(Pair(quadrant * -5.657_971e-5, 0.0))
        .sum(Pair(quadrant * -9.920_936e-10, 0.0));
    let square = t.square();
    let poly = 2.608_316e-6_f32
        .mul_add(square.0, -0.000_198_106_91)
        .mul_add(square.0, 0.008_333_079);
    let tail = Pair(-0.166_666_6, 0.0).ordered_sum(Pair(poly * square.0, 0.0));
    let factor = Pair(1.0, 0.0).ordered_sum(tail.mul(square));
    t.0.mul_add(factor.0, t.1.mul_add(factor.0, t.0 * factor.1))
}

/// Reciprocal rotary power for eager FP32 tables. The power rounds to
/// binary32 before division. Preserve the low word during range reduction
/// and reconstruction, with the vector expkf polynomial evaluated in FP32.
pub fn rotary_inverse_frequency(base: f32, exponent: f32) -> f32 {
    let value = f64::from(base).ln() * f64::from(exponent);
    let power = (value * std::f64::consts::LOG2_E).round_ties_even();
    if !(-126.0..=127.0).contains(&power) {
        return base.powf(exponent).recip();
    }
    let reduced = value - power * std::f64::consts::LN_2;
    let x = reduced as f32;
    // Adapted from SLEEF expkf at the revision above.
    let polynomial = 0.001_363_246_5_f32
        .mul_add(x, 0.008_365_969)
        .mul_add(x, 0.041_671_082)
        .mul_add(x, 0.166_665_52)
        .mul_add(x, 0.499_999_85);
    let fraction = (1.0 + (reduced + reduced * reduced * f64::from(polynomial))) as f32;
    let scale = f32::from_bits(((127 + power as i32) as u32) << 23);
    (fraction * scale).recip()
}

/// Evaluates FP32 rotary tables with paired range reduction for small angles.
pub fn sin_cos(angle: f32) -> (f32, f32) {
    if angle.abs() >= 256.0 || !angle.is_finite() {
        return angle.sin_cos();
    }
    let half_turn = angle * std::f32::consts::FRAC_1_PI;
    let even = 2.0 * half_turn.round_ties_even();
    let odd = 2.0 * (half_turn - 0.5).round_ties_even() + 1.0;
    let sin = reduced_sine(angle, even);
    let cos = reduced_sine(angle, odd);
    (
        if even as i32 & 2 == 0 { sin } else { -sin },
        if odd as i32 & 2 == 0 { -cos } else { cos },
    )
}
