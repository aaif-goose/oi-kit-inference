// One output row per selected slot. Gate/up reuses a token for all its
// slots, while down receives one activated row per slot.
struct IndexedBank {
    uint columns, repeat, format, width, bytes, groups;
};

kernel void indexed_bf16(device const bfloat* input, device const bfloat* weights,
    device const uint* ids, device const uint* counts, device bfloat* output,
    constant IndexedBank& bank, uint2 id [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint group = ids[id.y];
    if (group >= bank.groups) return;
    const uint outputs = grid.x / 32, column = id.x / 32;
    weights += (size_t(group) * outputs + column) * bank.columns;
    input += size_t(id.y / bank.repeat) * bank.columns;
    bf16_stored_row(input, weights, output, size_t(id.y) * outputs + column,
                    bank.columns, 1, 1, bank.width, bank.bytes, lane);
}

kernel void indexed_dense(device const float* input, device const uchar* weights,
    device const uint* ids, device const uint* counts, device float* output,
    constant IndexedBank& bank, uint2 id [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]]) {
    const uint group = ids[id.y];
    if (group >= bank.groups) return;
    const uint lanes = counts[group] >= 4 && !bank.width ? 4 : 16;
    const uint end = bank.columns - bank.columns % lanes;
    input += size_t(id.y / bank.repeat) * bank.columns;
    const size_t base = (size_t(group) * grid.x + id.x) * bank.columns;
    const device bfloat* narrow = reinterpret_cast<const device bfloat*>(weights);
    const device float* wide = reinterpret_cast<const device float*>(weights);
    float sums[16] = {};
    for (uint i = 0; i < end; ++i) {
        float w = bank.format ? float(narrow[base+i]) : wide[base+i];
        sums[i % lanes] = fma(input[i], w, sums[i % lanes]);
    }
    if (lanes == 16) {
        for (uint i = 0; i < 8; ++i) sums[i] += sums[i+8];
        for (uint i = 0; i < 4; ++i) sums[i] += sums[i+4];
    }
    float sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    for (uint i = end; i < bank.columns; ++i) {
        float w = bank.format ? float(narrow[base+i]) : wide[base+i];
        sum = fma(input[i], w, sum);
    }
    output[size_t(id.y) * grid.x + id.x] = sum;
}

kernel void indexed_iq4(device const float* input, device const uchar* weights,
    device const uint* ids, device const uint* counts, device float* output,
    constant IndexedBank& bank, uint2 id [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]]) {
    const uint group = ids[id.y];
    if (group >= bank.groups) return;
    const size_t row = size_t(group) * grid.x + id.x;
    weights += row * (bank.columns / bank.width) * bank.bytes;
    input += size_t(id.y / bank.repeat) * bank.columns;
    float sum = 0.f;
    for (uint i = 0; i < bank.columns; ++i) {
        float w = packed_weight(weights + (i / bank.width) * bank.bytes, i % bank.width, bank.format);
        sum = fma(input[i], w, sum);
    }
    output[size_t(id.y) * grid.x + id.x] = sum;
}

kernel void indexed_packed(device const float* input, device const uchar* weights,
    device const uint* ids, device const uint* counts, device float* output,
    constant IndexedBank& bank, uint2 id [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]]) {
    const uint group = ids[id.y];
    if (group >= bank.groups) return;
    const uint columns = grid.x / 32, lane = id.x % 32, col = id.x / 32;
    weights += (size_t(group) * columns + col) * (bank.columns / bank.width) * bank.bytes;
    input += size_t(id.y / bank.repeat) * bank.columns;
    float sum = 0.f;
    for (uint i = lane; i < bank.columns; i += 32) {
        float w = packed_weight(weights + (i / bank.width) * bank.bytes, i % bank.width, bank.format);
        sum += input[i] * w;
    }
    sum = simd_sum(sum);
    if (!lane) output[size_t(id.y) * columns + col] = sum;
}

kernel void indexed_combine(device const float* products, device const float* coefficients,
    device const uint* ids, device float* output, constant uint* spec,
    uint2 id [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
    const size_t base = size_t(id.y) * spec[0];
    uint order[16];
    for (uint j = 0; j < spec[0]; ++j) {
        uint at = j;
        while (spec[1] && at && ids[base+j] < ids[base+order[at-1]]) {
            order[at] = order[at-1];
            --at;
        }
        order[at] = j;
    }
    float sum = 0.f;
    for (uint j = 0; j < spec[0]; ++j) {
        size_t row = base + order[j];
        float value = route_product(products[row * grid.x + id.x], coefficients[row], false);
        sum = router_round(route_add(sum, router_round(value, spec[2])), spec[2]);
    }
    output[size_t(id.y) * grid.x + id.x] = sum;
}
