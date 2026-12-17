// Each group consumes its own value columns. Short rows also normalize their
// scores locally. Long rows share a previously normalized probability row.
uint tid = thread_position_in_threadgroup.x;
uint row = threadgroup_position_in_grid.y;
uint heads = shape[0], kv_heads = shape[3], outputs = shape[5];
uint positions = ZERO_SINK ? values_shape[2] : shape[4];
uint leading = ZERO_SINK ? shape[11] : 0;
uint score_positions = positions + leading;
uint query_rows = shape[1], head = (row / query_rows) % heads;
uint batch = (row / query_rows) / heads, kv_head = head / (heads / kv_heads);
size_t score_base = size_t(row) * (ZERO_SINK ? shape[10] : positions);
threadgroup float probabilities[CAPACITY];
threadgroup float masses[CAPACITY / 4];
threadgroup float group_maxima[THREADS / 32];
threadgroup float row_inverse;
threadgroup float partials[ZERO_SINK ? THREADS / 2 : 1];

if (!NORMALIZED) {
    normalize_attention_row<THREADS, ZERO_SINK>(score_positions, tid,
        [&](uint i) { return attention_rows[score_base + i]; },
        probabilities, masses, group_maxima, &row_inverse);
}

if (ZERO_SINK) {
    // One thread per ordered value chain and output column. The two
    // halves of each SIMD group pair chains eight positions apart.
    uint channel = tid % 16;
    uint residue = tid / 32 + ((tid % 32) / 16) * 8;
    uint column = threadgroup_position_in_grid.z * 16 + channel;
    size_t base = batch * values_strides[0] + kv_head * values_strides[1]
                + column * values_strides[3];
    float sum = 0.0f;
    if (column < outputs) {
        #pragma clang loop unroll_count(8)
        for (uint i = (residue - leading) & 15; i < positions; i += 16) {
            float p = NORMALIZED ? attention_rows[score_base + i + leading] : probabilities[i + leading];
            sum = fma(p, values[base + i * values_strides[2]], sum);
        }
    }
    sum += simd_shuffle_down(sum, 16);
    if (residue < 8) partials[residue * 16 + channel] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (residue == 0 && column < outputs) {
        float terms[4];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uint index = channel + j * 16;
            terms[j] = partials[index] + partials[index + 64];
        }
        float value = (terms[0] + terms[1]) + (terms[2] + terms[3]);
        if (GATED) {
            size_t gate_index = batch * gate_logits_strides[0]
                + head * gate_logits_strides[1] + (row % query_rows) * gate_logits_strides[2]
                + column * gate_logits_strides[3];
            value = ordered_sigmoid_product(gate_logits[gate_index], value);
        }
        out[size_t(row) * outputs + column] = value;
    }
    return;
}

// Interleave two value columns so adjacent lanes load adjacent channels.
// The sixteen independent accumulators keep the separate product's order.
uint lane = (tid % 32) / 2;
uint column = threadgroup_position_in_grid.z * (THREADS / 16) + (tid / 32) * 2 + tid % 2;
if (column < outputs) {
    size_t value = batch * values_strides[0] + kv_head * values_strides[1]
                 + column * values_strides[2];
    float sum = 0.0f;
    for (uint i = lane; i < positions; i += 16) {
        float probability = NORMALIZED ? attention_rows[score_base + i] : probabilities[i];
        sum = fma(probability, values[value + i * values_strides[3]], sum);
    }
    sum += simd_shuffle_down(sum, 16);
    sum += simd_shuffle_down(sum, 8);
    float pair = simd_shuffle_down(sum, 2);
    float third = simd_shuffle_down(sum, 4);
    float fourth = simd_shuffle_down(sum, 6);
    if (lane == 0) out[size_t(row) * outputs + column] = (sum + pair) + (third + fourth);
}
