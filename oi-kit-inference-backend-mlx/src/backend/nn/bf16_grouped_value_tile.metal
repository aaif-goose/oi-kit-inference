// Adjacent lanes read adjacent value channels. Context and query lengths come
// from the views so the same pipeline handles growing caches and tile tails.
#pragma clang fp reassociate(off)
uint column = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
uint head = thread_position_in_grid.z;
uint positions = input_shape[3];
size_t row_index = size_t(head) * input_shape[2] + row;
size_t input_base = row_index * positions;
size_t values_base = size_t(head / REPEATS) * positions * OUTPUTS + column;
uint full = SEQUENTIAL ? 0u : (positions & ~3u);
float4 sum = 0.0f;

#pragma clang loop unroll_count(4)
for (uint i = 0; i < full; i += 4) {
    size_t vi = values_base + size_t(i) * OUTPUTS;
    size_t pi = input_base + i;
    float4 v = float4(float(values[vi]), float(values[vi + OUTPUTS]),
                      float(values[vi + 2 * OUTPUTS]), float(values[vi + 3 * OUTPUTS]));
    float4 p = float4(float(input[pi]), float(input[pi + 1]),
                      float(input[pi + 2]), float(input[pi + 3]));
    sum += p * v;
}
// The incomplete quartet belongs to chain zero. Tiny products accumulate
// the entire dot sequentially in this chain.
for (uint i = full; i < positions; ++i)
    sum.x += float(input[input_base + i]) * float(values[values_base + size_t(i) * OUTPUTS]);
output[row_index * OUTPUTS + column] =
    bfloat16_t(SEQUENTIAL ? sum.x : ((sum.x + sum.y) + sum.z) + sum.w);
