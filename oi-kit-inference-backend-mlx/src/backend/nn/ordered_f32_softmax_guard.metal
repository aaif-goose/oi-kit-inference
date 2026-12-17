// One SIMD group sums the already rounded four-element masses. A negative
// result asks the caller to replay the ordered compensated reduction.
inline float certified_sink_inverse(threadgroup const float* masses,
                                    uint groups, float sink, uint lane) {
    // At most 2049 nonnegative terms, each <= 4. Truncation loses less
    // than 2049 * 2^-44. Split the exact sum so neither SIMD sum wraps.
    ulong units = 0;
    bool valid = true;
    for (uint i = lane; i <= groups; i += 32) {
        float x = i == groups ? sink : masses[i];
        valid &= x >= 0.0f && x <= 4.0f;
        if (valid) units += ulong(x * 0x1p44f);
    }
    if (!simd_all(valid)) return -1.0f;
    units = (ulong(simd_sum(uint(units >> 27))) << 27)
          + ulong(simd_sum(uint(units & 0x7ffffffu)));
    if (units < (1ul << 44)) return -1.0f;

    // Retain the signed remainder of the FP32 high part. The split
    // rounds only the remainder, with relative error below 4u^2 in
    // the total (u = 2^-24). The max term guarantees a total >= 1.
    float high = float(units) * 0x1p-44f;
    float low = float(long(units) - long(high * 0x1p44f)) * 0x1p-44f;
    float q = softmax_inverse(high, low);
    float residual = fma(-q, high, 1.0f) - q * low;

    // TwoSum and FastTwoSum in add_softmax_mass leave only the addition
    // of the two low terms inexact, at most 4u^2 of the total per step.
    // The corrected quotient before final rounding, the residual above
    // and the spacing test each operate on O(u) corrections (allow
    // 256u^2 combined). Together with truncation the relative error is
    // below 2^-32. Accept only strictly inside q's rounding interval,
    // using the smaller spacing at a power of two.
    float spacing = q - as_type<float>(as_type<uint>(q) - 1u);
    return abs(residual) + 0x1p-32f < (0.5f * spacing) * high ? q : -1.0f;
}
