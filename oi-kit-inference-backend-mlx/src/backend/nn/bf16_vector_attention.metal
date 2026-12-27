// Each workgroup shares grouped K/V loads across consecutive queries.
#pragma clang fp reassociate(off)
uint tid = thread_index_in_threadgroup;
uint bank = threadgroup_position_in_grid.z;
uint heads = q_shape[1], rows = q_shape[2], batch = bank / heads, head = bank % heads;
uint kv_head = head / (heads / uint(k_shape[1]));
uint positions = k_shape[2];
uint first_output = threadgroup_position_in_grid.y * QUERY_TILE;
// The last partial tile overlaps its predecessor and writes only its newly owned rows.
uint first = min(first_output, rows - uint(QUERY_TILE));
size_t qb = batch * q_strides[0] + head * q_strides[1] + first * q_strides[2];
size_t kb = batch * k_strides[0] + kv_head * k_strides[1];
size_t vb = batch * v_strides[0] + kv_head * v_strides[1];
uint begin = 0, end = positions;
#ifndef UNMASKED
size_t pb = batch * profiles_strides[0] + head * profiles_strides[1] + first * profiles_strides[2];
size_t sb = batch * sinks_strides[0] + head * sinks_strides[1] + first * sinks_strides[2];
int relative = offsets[0] + int(first) - offsets[1];
// Preserve the original four key lanes, including the sink's absolute lane.
if (QUERY_TILE > 1) {
    begin = uint(clamp(long(relative) + 1 - offsets[2], 0L, long(positions))) & ~3u;
    end = uint(clamp(long(relative) + QUERY_TILE, 0L, long(positions)));
}
#endif
uint span = end - begin;
threadgroup float scores[QUERY_TILE][CAPACITY];

auto load_four = [](device const bfloat16_t* base, size_t stride) {
    if (stride == 1) {
        return as_type<float4>(uint4(ushort4(*reinterpret_cast<device const packed_ushort4*>(base))) << 16);
    }
    return float4(float(base[0]), float(base[stride]), float(base[2*stride]), float(base[3*stride]));
};
uint feature = (tid % 8) * 4;
float4 query[QUERY_TILE][WIDTH/32];
#pragma unroll
for (uint r = 0; r < QUERY_TILE; ++r) {
    #pragma unroll
    for (uint z = 0; z < WIDTH/32; ++z)
        query[r][z] = load_four(q + qb + r*q_strides[2] + (z*32+feature)*q_strides[3], q_strides[3]);
}
for (uint i = tid / 8; i < span; i += THREADS / 8) {
    uint t = begin + i;
    float4 sums[QUERY_TILE] = {};
    #pragma unroll
    for (uint z = 0; z < WIDTH/32; ++z) {
        float4 key = load_four(k + kb + t*k_strides[2] + (z*32+feature)*k_strides[3], k_strides[3]);
        #pragma unroll
        for (uint r = 0; r < QUERY_TILE; ++r) sums[r] += query[r][z] * key;
    }
    #pragma unroll
    for (uint r = 0; r < QUERY_TILE; ++r) {
        float4 s = sums[r];
        s += simd_shuffle_down(s,4);
        s += simd_shuffle_down(s,2);
        s += simd_shuffle_down(s,1);
        if (tid % 8 == 0) {
            float dot = float(bfloat16_t((s.x+s.y)+(s.z+s.w)));
            float score = float(bfloat16_t(dot * scale[0]));
#ifndef UNMASKED
            int lag = relative + int(r) - int(t);
            if (lag >= 0 && lag < offsets[2]) {
                float bias = lag < profiles_shape[3]
                    ? float(profiles[pb + r*profiles_strides[2] + lag*profiles_strides[3]]) : 0.0f;
                score = float(bfloat16_t(score + bias));
            } else {
                score = -INFINITY;
            }
#endif
            scores[r][i] = score;
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
// A single long decode row has enough work for all SIMD groups in
// the threadgroup. Only the four ordered denominator chains are serial.
if constexpr (PUBLISH_PROBABILITIES) {
    threadgroup float partial[THREADS / 32];
    uint simd = tid / 32;
    uint lane = tid % 32;
#ifdef UNMASKED
    float peak = -INFINITY;
#else
    float sink = float(sinks[sb]);
    float peak = sink;
#endif
    bool has_nan = isnan(peak);
    for (uint t = tid; t < positions; t += THREADS) {
        float score = scores[0][t];
        peak = max(peak, score);
        has_nan |= isnan(score);
    }
    peak = simd_any(has_nan) ? NAN : simd_max(peak);
    if (lane == 0) partial[simd] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = lane < THREADS / 32 ? partial[lane] : -INFINITY;
    peak = simd_any(isnan(peak)) ? NAN : simd_max(peak);
    for (uint t = tid; t < positions; t += THREADS)
        scores[0][t] = stable_exp_f32(scores[0][t] - peak);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float normalization;
    if (simd == 0) {
        float mass = 0.0f;
        if (lane < 4) {
            #pragma clang loop unroll_count(16)
            for (uint t = lane; t < positions; t += 4) mass += scores[0][t];
#ifndef UNMASKED
            if (lane == positions % 4) mass += stable_exp_f32(sink - peak);
#endif
        }
        float inverse = bf16_softmax_inverse(simd_shuffle(mass,0), simd_shuffle(mass,1),
                                             simd_shuffle(mass,2), simd_shuffle(mass,3));
        if (lane == 0) normalization = inverse;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = tid; t < positions; t += THREADS)
        output[size_t(bank) * positions + t] = bfloat16_t(scores[0][t] * normalization);
    return;
}

// Each SIMD group normalizes a row in place. The sink is appended to its
// original chain after the last key, even when the visible span is cropped.
uint lane = tid % 32;
for (uint r = tid/32; r < QUERY_TILE; r += THREADS/32) {
#ifdef UNMASKED
    float sink = -INFINITY;
#else
    float sink = float(sinks[sb + r*sinks_strides[2]]);
#endif
    float peak = sink;
    bool has_nan = isnan(sink);
    for (uint i = lane; i < span; i += 32) {
        peak = max(peak, scores[r][i]);
        has_nan |= isnan(scores[r][i]);
    }
    peak = simd_any(has_nan) ? NAN : simd_max(peak);
    for (uint i = lane; i < span; i += 32) scores[r][i] = stable_exp_f32(scores[r][i] - peak);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float mass = 0.0f;
    if (lane < 4) {
        for (uint i = lane; i < span; i += 4) mass += scores[r][i];
#ifndef UNMASKED
        if (lane == positions%4) mass += stable_exp_f32(sink - peak);
#endif
    }
    float inverse = bf16_softmax_inverse(simd_shuffle(mass,0), simd_shuffle(mass,1),
                                         simd_shuffle(mass,2), simd_shuffle(mass,3));
    for (uint i = lane; i < span; i += 32) scores[r][i] = float(bfloat16_t(scores[r][i]*inverse));
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Four lanes own the four position chains for a group of four channels.
uint chain = tid % 4;
for (uint col = (tid/4)*4; col < WIDTH; col += THREADS) {
    device const bfloat16_t* value = v + vb + col*v_strides[3];
    float4 sums[QUERY_TILE] = {};
    uint interleaved = min(end, positions & ~3u);
    for (uint t = begin + chain; t < interleaved; t += 4) {
        float4 x = load_four(value + t*v_strides[2], v_strides[3]);
        #pragma unroll
        for (uint r = 0; r < QUERY_TILE; ++r) sums[r] += scores[r][t-begin] * x;
    }
    // The original cache's incomplete quartet feeds chain zero.
    if (chain == 0) {
        for (uint t = max(begin, interleaved); t < end; ++t) {
            float4 x = load_four(value + t*v_strides[2], v_strides[3]);
            #pragma unroll
            for (uint r = 0; r < QUERY_TILE; ++r) sums[r] += scores[r][t-begin] * x;
        }
    }
    // A masked probability still multiplies its value by zero.
    bool4 masked_nonfinite = false;
#ifndef UNMASKED
    if (QUERY_TILE > 1 && chain == 0 && !finite_banks[batch*finite_banks_strides[0] + kv_head*finite_banks_strides[1]]) {
        for (uint t = 0; t < begin; ++t) masked_nonfinite |= !isfinite(load_four(value + t*v_strides[2], v_strides[3]));
        for (uint t = end; t < positions; ++t) masked_nonfinite |= !isfinite(load_four(value + t*v_strides[2], v_strides[3]));
    }
#endif
    #pragma unroll
    for (uint r = 0; r < QUERY_TILE; ++r) {
        float4 s = sums[r];
        float4 result = ((s + simd_shuffle_down(s,1)) + simd_shuffle_down(s,2)) + simd_shuffle_down(s,3);
        if (chain == 0 && first+r >= first_output) {
            bool4 invalid = masked_nonfinite;
#ifndef UNMASKED
            invalid |= span == 0 && !isfinite(float(sinks[sb + r*sinks_strides[2]]));
#endif
            size_t dest = (size_t(bank)*rows + first+r)*WIDTH + col;
            #pragma unroll
            for (uint j = 0; j < 4; ++j)
                output[dest+j] = bfloat16_t(invalid[j] ? NAN : result[j]);
        }
    }
}
