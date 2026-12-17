uint first_out = output_pair * ROWS_PER_SIMD;
uint part = lane % 8u;
float sums[ROWS_PER_SIMD] = {};
for (uint block = lane / 8u; block < BLOCKS; block += 4u) {
    for (uint row = 0; row < ROWS_PER_SIMD; ++row) {
        uint out_col = first_out + row;
        if (out_col >= OUT_DIM) continue;
        size_t physical_row = size_t(group) * PHYSICAL_ROWS + ROW_START + out_col;
        float4 values[8];
        qk_vector_block<false>(weight + (physical_row * BLOCKS + block) * 144u, part, values);
        sums[row] += qk_vector_dot(input + (size_t(route) * BLOCKS + block) * 256u, part, values);
    }
}
