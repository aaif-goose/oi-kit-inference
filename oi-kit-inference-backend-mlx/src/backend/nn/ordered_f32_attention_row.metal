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
    for (uint group = tid; group < groups; group += THREADS) {
        uint i = group * 4;
        float4 exps = 0.0f;
        for (uint j = 0; j < 4 && i + j < score_positions; ++j) {
            exps[j] = vector_exp_f32(score_at(i + j) - peak);
            probabilities[i + j] = exps[j];
        }
        masses[group] = softmax_mass(exps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float high = 0.0f, low = 0.0f;
        for (uint group = 0; group < groups; ++group) add_softmax_mass(masses[group], high, low);
        if (ZERO_SINK) add_softmax_mass(ordered_exp_f32(-peak), high, low);
        *row_inverse = softmax_inverse(high, low);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < score_positions; i += THREADS) probabilities[i] *= *row_inverse;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
