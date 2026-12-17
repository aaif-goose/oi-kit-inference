// Each SIMD group shares an eight-row activation fragment across two
// eight-column weight fragments. Both integer dots stay in matrix registers.
constexpr uint fragment_width = 8;
constexpr uint block_width = 32;
constexpr uint block_bytes = 34;
uint lane = thread_index_in_threadgroup % 32;
uint simd = simdgroup_index_in_threadgroup;
uint tile = threadgroup_position_in_grid.z;
uint first_row = tile * fragment_width;
uint row_count = min(fragment_width, uint(ROWS) - first_row);
uint first_column = threadgroup_position_in_grid.y * TILE_COLUMNS + simd * fragment_width * 2;
if (first_column >= OUTPUTS) return;

// Apple SIMD matrix fragments own two adjacent columns in a single row.
// This is the layout used by MLX Steel's MMAFrag.
uint quad = lane / 4;
uint row = (quad & 4) + (lane / 2) % 4;
uint pair_column = (quad & 2) * 2 + (lane % 2) * 2;
uint column0 = first_column + pair_column;
uint column1 = column0 + fragment_width;

bool live_row = row < row_count;
uint source = first_row + row;
// Inactive fragment lanes borrow an in-bounds row or column. Each matrix
// result is independent, so only the output store needs to mask these lanes.
size_t activation_base = size_t(live_row ? source : 0) * BLOCKS;
float2 sum0 = 0.0f;
float2 sum1 = 0.0f;
{
    size_t bank = size_t(ROW_START) * BLOCKS;
    uint last_column = OUTPUTS - 1;
    auto weight_row = [&](uint col) {
        return weights + (bank + size_t(min(col, last_column)) * BLOCKS) * block_bytes;
    };
    auto first_weights0 = weight_row(column0), second_weights0 = weight_row(column0 + 1);
    auto first_weights1 = weight_row(column1), second_weights1 = weight_row(column1 + 1);
    auto activation = codes + activation_base * block_width + pair_column * 4;
    #pragma clang loop unroll_count(2)
    for (uint block = 0; block < BLOCKS; ++block) {
        auto input = reinterpret_cast<const device vec<Code, 4>*>(activation + block * block_width);
        half4 lower = half4(input[0]), upper = half4(input[1]);
        half2 input_pairs[] = {lower.xy, lower.zw, upper.xy, upper.zw};
        auto first_weight0 = first_weights0 + block * block_bytes;
        auto second_weight0 = second_weights0 + block * block_bytes;
        simdgroup_float8x8 dot_block0;
        dot_block0.thread_elements()[0] = dot_block0.thread_elements()[1] = 0.0f;
        auto first_weight1 = first_weights1 + block * block_bytes;
        auto second_weight1 = second_weights1 + block * block_bytes;
        simdgroup_float8x8 dot_block1;
        dot_block1.thread_elements()[0] = dot_block1.thread_elements()[1] = 0.0f;
        #pragma unroll
        for (uint k = 0; k < block_width; k += fragment_width) {
            simdgroup_half8x8 left;
            half2 inputs = input_pairs[k / fragment_width];
            left.thread_elements()[0] = inputs.x;
            left.thread_elements()[1] = inputs.y;
            auto right_fragment = [&](const device uchar* first, const device uchar* second) {
                simdgroup_half8x8 right;
                uint byte = 2 + row + k;
                right.thread_elements()[0] = half(as_type<char>(first[byte]));
                right.thread_elements()[1] = half(as_type<char>(second[byte]));
                return right;
            };
            auto right0 = right_fragment(first_weight0, second_weight0);
            auto right1 = right_fragment(first_weight1, second_weight1);
            simdgroup_multiply_accumulate(dot_block0, left, right0, dot_block0);
            simdgroup_multiply_accumulate(dot_block1, left, right1, dot_block1);
        }
        // The integer block dot is exact in FP32. Scale and accumulate
        // each block in the same order as the packed scalar projection.
        float scale = scales[activation_base + block];
        sum0[0] = fma(dot_block0.thread_elements()[0], scale * packed_half(first_weight0), sum0[0]);
        sum0[1] = fma(dot_block0.thread_elements()[1], scale * packed_half(second_weight0), sum0[1]);
        sum1[0] = fma(dot_block1.thread_elements()[0], scale * packed_half(first_weight1), sum1[0]);
        sum1[1] = fma(dot_block1.thread_elements()[1], scale * packed_half(second_weight1), sum1[1]);
    }
}
if (live_row) {
    size_t offset0 = size_t(first_row + row) * OUTPUTS + column0;
    if (column0 < OUTPUTS) out[offset0] = sum0[0];
    if (column0 + 1 < OUTPUTS) out[offset0 + 1] = sum0[1];
    size_t offset1 = size_t(first_row + row) * OUTPUTS + column1;
    if (column1 < OUTPUTS) out[offset1] = sum1[0];
    if (column1 + 1 < OUTPUTS) out[offset1 + 1] = sum1[1];
}
