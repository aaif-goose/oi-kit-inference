// Fixed order matches the portable binary32 reductions. Only explicit fma
// calls fuse products. A row mixture rounds complete four-wide tail groups.
#pragma clang fp contract(off)
inline float of32_reduce(thread float* sums, uint lanes) {
    for (uint step = lanes / 2; step >= 4; step /= 2)
        for (uint j = 0; j < step; ++j) sums[j] += sums[j + step];
    return (sums[0] + sums[1]) + (sums[2] + sums[3]);
}

template<typename Weights>
inline float of32_dot(device const float* values, Weights weights, uint width,
                      uint stride, uint lanes, bool round_groups) {
    float sums[16] = {};
    uint i = 0;
    for (; i + lanes <= width; i += lanes)
        for (uint j = 0; j < lanes; ++j)
            sums[j] = fma(values[size_t(i+j)*stride], weights[i+j], sums[j]);
    float sum = of32_reduce(sums, lanes);
    if (round_groups)
        for (; i < width / 4 * 4; ++i) sum += values[size_t(i)*stride] * weights[i];
    for (; i < width; ++i) sum = fma(values[size_t(i)*stride], weights[i], sum);
    return sum;
}

kernel void of32_project(device const float* input, device const float* weight,
    device float* out, constant uint2& spec, uint2 id [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]]) {
    device const float* x = input + size_t(id.y) * spec.x;
    device const float* w = weight + size_t(id.x) * spec.x;
    float sum = 0.0f;
    if (spec.y) {
        for (uint i = 0; i < spec.x; ++i) sum = fma(x[i], w[i], sum);
    } else {
        sum = of32_dot(x, w, spec.x, 1, 16, false);
    }
    out[size_t(id.y)*grid.x + id.x] = sum;
}

kernel void of32_softcap(device const float* gate, device const float* up,
    device float* out, constant float4& caps, uint i [[thread_position_in_grid]]) {
    const float g = ordered_tanh_f32(gate[i]*caps.z)*caps.x;
    const float u = ordered_tanh_f32(up[i]*caps.w)*caps.y;
    out[i] = (g * ordered_sigmoid_f32(gate[i])) * u;
}

kernel void of32_activation(device const float* input, device float* out,
    constant uint& sigmoid, uint i [[thread_position_in_grid]]) {
    out[i] = sigmoid ? ordered_sigmoid_f32(input[i]) : ordered_tanh_f32(input[i]);
}

kernel void of32_paired_tanh(device const float* input, device float* out,
    uint i [[thread_position_in_grid]]) {
    out[i] = paired_tanh_f32(input[i]);
}

// Forget and update gates are consecutive banks. Keep subtraction and
// multiplication separate for the paired FP32 residual equation.
kernel void of32_paired_merge(device const float* input, device const float* message,
    device const float* gates, device float* out, uint i [[thread_position_in_grid]],
    uint count [[threads_per_grid]]) {
    float forget = paired_tanh_f32(gates[i]);
    float update = paired_tanh_f32(gates[size_t(count) + i]);
    out[i] = (1.f - forget) * input[i] + update * message[i];
}

kernel void of32_sum(device const float* input, device float* out,
    constant uint& width, uint row [[thread_position_in_grid]]) {
    out[row] = ordered_row_sum<false>(input + size_t(row)*width, width);
}

// One SIMD group per row, retaining the exact order of the scalar,
// four-accumulator and blocked reductions.
kernel void of32_clip(device const float* input, device float* out, constant uint4& spec,
    uint lane [[thread_index_in_simdgroup]], uint2 id [[thread_position_in_grid]]) {
    const uint width = spec.x;
    const size_t base = size_t(id.y)*width;
    device const float* x = input + base;
    float sum = 0.0f;
    if (spec.y == 1) {
        if (lane < 4)
            for (uint i = lane; i < width / 4 * 4; i += 4) sum += x[i]*x[i];
        float b = simd_shuffle(sum, 1), c = simd_shuffle(sum, 2), d = simd_shuffle(sum, 3);
        if (!lane) {
            sum = ((sum + b) + c) + d;
            for (uint i = width / 4 * 4; i < width; ++i) sum += x[i]*x[i];
        }
    } else if (!lane) {
        if (spec.y == 2) sum = ordered_row_sum<true>(x, width);
        else for (uint i = 0; i < width; ++i) sum += x[i]*x[i];
    }
    float factor = 0.0f;
    if (!lane) {
        float norm = precise::sqrt(sum) + as_type<float>(spec.w);
        float threshold = as_type<float>(spec.z);
        float ratio = spec.y == 2 ? precise::divide(threshold, norm)
                                  : precise::divide(1.0f, norm) * threshold;
        factor = isnan(ratio) ? ratio : clamp(ratio, 0.0f, 1.0f);
    }
    factor = simd_shuffle(factor, 0);
    for (uint i = lane; i < width; i += 32) out[base+i] = x[i]*factor;
}

// Each group shares the probabilities for a single (position, query).
kernel void of32_mix(device const float* values, device const float* queries,
    device float* out, constant uint4& spec, uint2 id [[thread_position_in_grid]]) {
    const uint entries = spec.x, width = spec.y, count = spec.z;
    const uint lanes = count >= 4 && entries % 4 == 0 && width % 4 == 0 ? 4 : 16;
    device const float* bank = values + size_t(id.y / count)*entries*width;
    device const float* query = queries + size_t(id.y % count)*width;
    threadgroup float p[256];
    for (uint i = id.x; i < entries; i += 32)
        p[i] = of32_dot(bank + size_t(i)*width, query, width, 1, lanes, true) * as_type<float>(spec.w);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!id.x) {
        float peak = -INFINITY, high = 0.0f, low = 0.0f;
        for (uint i = 0; i < entries; ++i) peak = max(peak, p[i]);
        uint i = 0;
        for (; i + 4 <= entries; i += 4) {
            float4 block;
            for (uint j = 0; j < 4; ++j) {
                block[j] = vector_exp_f32(p[i+j] - peak);
                p[i+j] = block[j];
            }
            add_softmax_mass(softmax_mass(block), high, low);
        }
        for (; i < entries; ++i) {
            p[i] = ordered_exp_f32(p[i] - peak);
            add_softmax_mass(p[i], high, low);
        }
        const float inverse = softmax_inverse(high, low);
        for (uint j = 0; j < entries; ++j) p[j] *= inverse;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = id.x; i < width; i += 32)
        out[size_t(id.y)*width+i] = of32_dot(bank+i, p, entries, width, lanes, true);
}

kernel void of32_divided_tanh(device const float* input, device float* out,
    constant float& bound, uint i [[thread_position_in_grid]]) {
    out[i] = ordered_tanh_f32(precise::divide(input[i], bound)) * bound;
}
