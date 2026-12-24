//! Shared source fragments for devices implementing ordered FP32 arithmetic.
//! The caller supplies the Metal prelude, stable exponential and launch geometry.

/// Shared two-component FP32 arithmetic.
pub const PAIRED_F32: &str = include_str!("ordered_metal/paired_f32.metal");

/// Paired FP32 range reduction and scalar sigmoid with a split exponential table.
pub fn sigmoid_header() -> &'static str {
    static HEADER: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    HEADER.get_or_init(|| {
        let mut header = String::from(PAIRED_F32);
        header.push_str("constant float2 sigmoid_exp2_table[128] = {\n");
        for index in 0..128 {
            let power = (f64::from(index) / 128.0).exp2();
            let high = power as f32;
            let low = (power - f64::from(high)) as f32;
            header.push_str(&format!("float2({high:.9e}f, {low:.9e}f),\n"));
        }
        header.push_str("};\n");
        header.push_str(include_str!("ordered_metal/ordered_f32_sigmoid.metal"));
        header
    })
}

/// Scalar tanh using the paired sigmoid header.
pub const TANH: &str = include_str!("ordered_metal/ordered_f32_tanh.metal");
/// Two-component FP32 tanh for `ScalarF32Activation::PairedTanh`.
/// Include after `sigmoid_header()` for the shared pair operations.
pub const PAIRED_TANH: &str = include_str!("ordered_metal/paired_f32_tanh.metal");
/// Vector exponential with a stable scalar fallback.
pub const VECTOR_EXP: &str = include_str!("ordered_metal/exp_vector_f32.metal");
/// Blocked reduction for rows or squared rows.
pub const ROW_SUM: &str = include_str!("ordered_metal/ordered_f32_sum_last.metal");
/// Compensated normalizer for ordered softmax.
pub const SOFTMAX_MASS: &str = include_str!("ordered_metal/softmax_mass.metal");
