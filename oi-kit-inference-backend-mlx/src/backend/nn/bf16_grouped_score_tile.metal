// Each eight-lane subgroup reuses one key across four queries. The feature
// width is fixed by the model. Both sequence lengths come from the input shapes.
#pragma clang fp reassociate(off)
uint lane = thread_position_in_threadgroup.x % 8;
uint key = thread_position_in_grid.y * 4 + thread_position_in_threadgroup.x / 8;
uint rows = q_shape[2];
uint keys = k_shape[2];
uint head = thread_position_in_grid.z;
uint first = threadgroup_position_in_grid.x * 4;
uint valid = min(4u, rows - first);
uint kv_head = head / REPEATS;
constexpr uint vectors = WIDTH / 4;
size_t qi = (size_t(head) * rows + first) * vectors;
size_t ki = (size_t(kv_head) * keys + min(key, keys - 1)) * vectors;
auto queries = reinterpret_cast<const device packed_ushort4*>(q);
auto weights = reinterpret_cast<const device packed_ushort4*>(k);
float4 sums[4] = {};
#pragma clang loop unroll_count(2)
for (uint channel = lane; channel < vectors; channel += 8) {
    float4 w = as_type<float4>(uint4(ushort4(weights[ki + channel])) << 16);
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        size_t index = qi + min(r, valid - 1) * vectors + channel;
        sums[r] += as_type<float4>(uint4(ushort4(queries[index])) << 16) * w;
    }
}
// Reproduce the 32-chain row dot including its final pairwise merge.
#pragma unroll
for (uint r = 0; r < 4; ++r) {
    float4 sum = sums[r];
    sum += simd_shuffle_down(sum, 4);
    sum += simd_shuffle_down(sum, 2);
    sum += simd_shuffle_down(sum, 1);
    if (lane == 0 && r < valid && key < keys)
        output[(size_t(head) * rows + first + r) * keys + key] =
            bfloat16_t((sum.x + sum.y) + (sum.z + sum.w));
}
