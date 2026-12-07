// The slot index, including its padding, determines every arithmetic lane.
uint tid = thread_index_in_threadgroup, lane = tid % 32;
uint row = threadgroup_position_in_grid.y, bank = threadgroup_position_in_grid.z;
uint heads = query_shape[1], rows = query_shape[2], width = query_shape[3];
uint batch = bank / heads, head = bank % heads;
uint kv_head = head / (heads / uint(keys_shape[1])), slots = positions_shape[2];
uint outputs = values_shape[3];
size_t qb = batch * query_strides[0] + head * query_strides[1] + row * query_strides[2];
size_t kb = batch * keys_strides[0] + kv_head * keys_strides[1];
size_t vb = batch * values_strides[0] + kv_head * values_strides[1];
size_t pb = batch * positions_strides[0] + row * positions_strides[1];
size_t dest = (size_t(bank) * rows + row) * outputs;
threadgroup int indices[CAPACITY];
threadgroup float scores[CAPACITY], masses[CAPACITY / 4];
threadgroup uint flags[THREADS / 32];
threadgroup float peaks[THREADS / 32], inverse;

constexpr uint present_slot = 1u, invalid_slot = 2u, nonfinite_query = 4u;
uint status = 0;
for (uint i = tid; i < slots; i += THREADS) {
    int pos = positions[pb + i * positions_strides[2]];
    long index = long(pos) - offset;
    bool present = index >= 0 && index < keys_shape[2];
    indices[i] = present ? int(index) : -1;
    status |= present ? present_slot : (pos == -1 ? 0u : invalid_slot);
}
for (uint c = tid; c < width; c += THREADS)
    if (!isfinite(query[qb + c * query_strides[3]])) status |= nonfinite_query;
status = simd_or(status);
if (lane == 0) flags[tid / 32] = status;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = 0; i < THREADS / 32; ++i) status |= flags[i];
if (head == 0 && tid == 0) invalid[size_t(batch) * rows + row] = (status & invalid_slot) != 0;
if (!(status & present_slot)) {
    for (uint c = tid; c < outputs; c += THREADS) out[dest + c] = 0.0f;
    return;
}

uint chain = tid % 16;
for (uint slot = tid / 16; slot < slots; slot += THREADS / 16) {
    int index = indices[slot];
    if (index < 0) {
        // A padded zero key dotted with a nonfinite query still produces NaN.
        if (chain == 0) scores[slot] = (status & nonfinite_query) ? NAN : -INFINITY;
        continue;
    }
    size_t k = kb + uint(index) * keys_strides[2];
    float sum = 0.0f;
    uint end = width / 16 * 16;
    for (uint c = chain; c < end; c += 16)
        sum = fma(query[qb + c * query_strides[3]], keys[k + c * keys_strides[3]], sum);
    sum += simd_shuffle_down(sum, 8);
    sum += simd_shuffle_down(sum, 4);
    float b = simd_shuffle_down(sum, 1), c = simd_shuffle_down(sum, 2), d = simd_shuffle_down(sum, 3);
    if (chain == 0) {
        float dot = (sum + b) + (c + d);
        for (uint j = end; j < width; ++j)
            dot = fma(query[qb + j * query_strides[3]], keys[k + j * keys_strides[3]], dot);
        scores[slot] = dot * scale;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
normalize_attention_row<THREADS, false>(slots, tid, [&](uint i) { return scores[i]; },
    scores, masses, peaks, &inverse);

// Adjacent lanes read adjacent value channels along each of the 16 slot chains.
threadgroup float partials[THREADS];
uint residue = tid / 32;
for (uint col = 0; col < outputs; col += 32) {
    float4 sums = 0.0f;
    if (col + lane < outputs) {
        size_t v = vb + (col + lane) * values_strides[3];
        for (uint i = residue; i < slots; i += 4) {
            int index = indices[i];
            float value = index < 0 ? 0.0f : values[v + uint(index) * values_strides[2]];
            uint k = (i / 4) % 4;
            sums[k] = fma(scores[i], value, sums[k]);
        }
    }
    partials[tid] = (sums.x + sums.z) + (sums.y + sums.w);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (residue == 0 && col + lane < outputs)
        out[dest + col + lane] = (partials[lane] + partials[lane+32]) + (partials[lane+64] + partials[lane+96]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
