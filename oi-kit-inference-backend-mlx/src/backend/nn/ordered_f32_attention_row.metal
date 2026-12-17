// Normalize the logical slot sequence, including an optional zero-valued sink.
// The score reader can refer to an existing device array or workgroup storage.
template <uint THREADS, bool ZERO_SINK, typename ScoreAt>
inline void normalize_attention_row(uint score_positions, uint tid, ScoreAt score_at,
    threadgroup float* probabilities, threadgroup float* masses,
    threadgroup float* group_maxima, threadgroup float* row_inverse) {
    float peak = ZERO_SINK ? 0.0f : -INFINITY;
    for (uint i = tid; i < score_positions; i += THREADS) peak = max(peak, score_at(i));
    peak = simd_max(peak);
    if (tid % 32 == 0) group_maxima[tid / 32] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = group_maxima[0];
    for (uint group = 1; group < THREADS / 32; ++group) peak = max(peak, group_maxima[group]);

    uint groups = (score_positions + 3) / 4;
    for (uint i = tid; i < groups * 4; i += THREADS) {
        float x = i < score_positions ? vector_exp_f32(score_at(i) - peak) : 0.0f;
        if (i < score_positions) probabilities[i] = x;
        float y = simd_shuffle_down(x, 1);
        float z = simd_shuffle_down(x, 2);
        float w = simd_shuffle_down(x, 3);
        if (i % 4 == 0) masses[i / 4] = softmax_mass(float4(x, y, z, w));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float sink = ZERO_SINK ? ordered_exp_f32(-peak) : 0.0f;
        float inverse = ZERO_SINK && groups >= 32 && groups <= 2048
            ? certified_sink_inverse(masses, groups, sink, tid) : -1.0f;
        if (tid == 0) {
            if (inverse < 0.0f) {
                float high = 0.0f, low = 0.0f;
                for (uint group = 0; group < groups; ++group)
                    add_softmax_mass(masses[group], high, low);
                if (ZERO_SINK) add_softmax_mass(sink, high, low);
                inverse = softmax_inverse(high, low);
            }
            *row_inverse = inverse;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < score_positions; i += THREADS) probabilities[i] *= *row_inverse;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
