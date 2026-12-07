// Each SIMD group computes eight tokens by eight output columns. Its four
// integer subdots and separate even/odd FP32 chains match the paired Q8 dot.
#pragma clang fp reassociate(off)
uint lane = thread_index_in_simdgroup;
uint quad = lane / 4;
uint row = (quad & 4) + (lane / 2) % 4;
uint col = (quad & 2) * 2 + (lane % 2) * 2;
uint first_column = threadgroup_position_in_grid.y * 32 + simdgroup_index_in_threadgroup * 8;
if (first_column >= OUTPUTS) return;
uint token = threadgroup_position_in_grid.z * 8 + row;
uint column = first_column + col;

// Inactive matrix lanes read an in-bounds row. Only their stores are masked.
size_t activation = size_t(min(token, uint(ROWS - 1))) * BLOCKS;
auto weight_row = [&](uint c) {
    return weights + (size_t(ROW_START) + min(c, uint(OUTPUTS - 1))) * BLOCKS * 34;
};
auto first_weight = weight_row(column), second_weight = weight_row(column + 1);
float2 chains[2][4] = {};
float2 tail_dot = 0, tail_scale = 0;
for (uint block = 0; block < BLOCKS; ++block) {
    auto x = codes + (activation + block) * 32;
    auto first = first_weight + block * 34, second = second_weight + block * 34;
    float2 scale = scales[activation + block] * float2(*reinterpret_cast<const device half*>(first),
                                                        *reinterpret_cast<const device half*>(second));
    bool tail = (BLOCKS % 2) && block == BLOCKS - 1;
    #pragma unroll
    for (uint group = 0; group < 4; ++group) {
        // Each eight-term subdot combines four codes from each half of a block.
        uint input_index = group * 4 + col % 4 + (col / 4) * 16;
        uint weight_index = 2 + group * 4 + row % 4 + (row / 4) * 16;
        simdgroup_half8x8 left, right;
        left.thread_elements()[0] = half(x[input_index]);
        left.thread_elements()[1] = half(x[input_index + 1]);
        right.thread_elements()[0] = half(as_type<char>(first[weight_index]));
        right.thread_elements()[1] = half(as_type<char>(second[weight_index]));
        simdgroup_float8x8 dot;
        dot.thread_elements()[0] = dot.thread_elements()[1] = 0.0f;
        simdgroup_multiply_accumulate(dot, left, right, dot);
        float2 subdot(dot.thread_elements()[0], dot.thread_elements()[1]);
        if (tail) {
            tail_dot += subdot;
        } else {
            auto& chain = chains[block % 2][group];
            chain = fma(subdot, scale, chain);
        }
    }
    if (tail) tail_scale = scale;
}
float2 even = (chains[0][0] + chains[0][1]) + (chains[0][2] + chains[0][3]);
float2 odd = (chains[1][0] + chains[1][1]) + (chains[1][2] + chains[1][3]);
float2 result = even + odd;
if (BLOCKS % 2) result = fma(tail_dot, tail_scale, result);
if (token < ROWS && column < OUTPUTS) {
    size_t dst = size_t(token) * OUTPUTS + column;
    out[dst] = result.x;
    if (column + 1 < OUTPUTS) out[dst + 1] = result.y;
}
