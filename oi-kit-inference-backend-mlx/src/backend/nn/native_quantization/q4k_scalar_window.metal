uint lane = thread_position_in_grid.x;
uint output_pair = thread_position_in_grid.y;
uint first_out = output_pair * ROWS_PER_SIMD;
uint part = lane % 8u;
float sums[ROWS_PER_SIMD][TOKENS] = {};
for (uint block = lane / 8u; block < BLOCKS; block += 4u) {
    for (uint row = 0; row < ROWS_PER_SIMD; ++row) {
        uint out_col = first_out + row;
        if (out_col >= OUT_DIM) continue;
        float4 values[8];
        size_t physical_row = ROW_START + out_col;
        qk_vector_block<false>(weight + (physical_row * BLOCKS + block) * 144u, part, values);
        for (uint token = 0; token < TOKENS; ++token) {
            sums[row][token] += qk_vector_dot(input + (token * BLOCKS + block) * 256u, part, values);
        }
    }
}
for (uint row = 0; row < ROWS_PER_SIMD; ++row) {
 uint out_col = first_out + row;
 for (uint token = 0; token < TOKENS; ++token) {
  float total = simd_sum(sums[row][token]);
  if (lane == 0u && out_col < OUT_DIM) out[token * OUT_DIM + out_col] = T(total);
 }
}
