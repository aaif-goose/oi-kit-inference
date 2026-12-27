// Eight neighboring channels share the four interleaved position chains in one
// SIMD group. The original incomplete quartet belongs entirely to chain zero.
#pragma clang fp reassociate(off)
uint bank = threadgroup_position_in_grid.z;
uint heads = probs_shape[1];
uint batch = bank / heads;
uint kv_head = (bank % heads) / (heads / uint(v_shape[1]));
uint positions = v_shape[2];
uint lane = thread_position_in_threadgroup.x;
uint chain = lane / 8;
uint column = threadgroup_position_in_grid.y * 8 + lane % 8;
// Keep all four chains active for the shuffles in a partial channel group.
uint source = WIDTH % 8 == 0 ? column : min(column, uint(WIDTH - 1));
size_t base = batch * v_strides[0] + kv_head * v_strides[1] + source * v_strides[3];
auto probability = probs + size_t(batch) * probs_strides[0] + (bank % heads) * probs_strides[1];
size_t step = probs_strides[3];
uint end = positions & ~3u;
float sum = 0.0f;
// Issue independent strided loads ahead of the ordered accumulator.
#pragma clang loop unroll_count(16)
for (uint t = chain; t < end; t += 4)
    sum += float(probability[t * step]) * float(v[base + t * v_strides[2]]);
if (chain == 0) {
    for (uint t = end; t < positions; ++t)
        sum += float(probability[t * step]) * float(v[base + t * v_strides[2]]);
}
float b = simd_shuffle_down(sum, 8);
float c = simd_shuffle_down(sum, 16);
float d = simd_shuffle_down(sum, 24);
if (chain == 0 && (WIDTH % 8 == 0 || column < WIDTH))
    output[size_t(bank) * WIDTH + column] = bfloat16_t(((sum + b) + c) + d);
