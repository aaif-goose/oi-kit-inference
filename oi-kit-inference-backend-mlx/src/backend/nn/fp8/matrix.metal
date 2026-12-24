// Each SIMD group computes a 16x16 tile. E4M3 operands are exact in
// half. The four FP32 fragments are reset at every 128-feature boundary.
uint lane = thread_index_in_threadgroup % 32;
uint first_row = threadgroup_position_in_grid.z * 16;
uint first_col = threadgroup_position_in_grid.y * 64 + simdgroup_index_in_threadgroup * 16;
if (first_col >= N) return;
uint rows = x_shape[0];
// MLX Steel lane layout, shared with the packed matrix kernels.
uint quad = lane / 4;
uint r = (quad & 4) + (lane / 2) % 4;
uint c = (quad & 2) * 2 + (lane % 2) * 2;
float2 sums[4] = {0,0,0,0};
for (uint base = 0; base < K; base += 128) {
    simdgroup_float8x8 accum[4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        accum[i].thread_elements()[0] = accum[i].thread_elements()[1] = 0.0f;
    #pragma clang loop unroll_count(2)
    for (uint k = base; k < min(base + 128, uint(K)); k += 8) {
        simdgroup_half8x8 a[2], b[2];
        #pragma unroll
        for (uint i = 0; i < 2; ++i) {
            uint row = first_row + i * 8 + r;
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                uint col = first_col + i * 8 + c + j;
                a[i].thread_elements()[j] = row < rows && k+c+j < K ? half(x[size_t(row)*K+k+c+j]) : 0.0h;
                b[i].thread_elements()[j] = col < N && k+r < K ? half(fp8_e4m3_to_float(weight[size_t(col)*K+k+r])) : 0.0h;
            }
        }
        #pragma unroll
        for (uint i = 0; i < 4; ++i)
            simdgroup_multiply_accumulate(accum[i], a[i/2], b[i%2], accum[i]);
    }
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        sums[i] += float2(accum[i].thread_elements()[0],accum[i].thread_elements()[1]);
}
#pragma unroll
for (uint i = 0; i < 4; ++i) {
    uint row = first_row + r + (i/2)*8;
    uint col = first_col + c + (i%2)*8;
    float2 v = sums[i];
    if (SCALED) v = (v * act_scale) * weight_scale;
    if (row < rows && col < N) {
        out[size_t(row)*N+col] = v.x;
        if (col+1 < N) out[size_t(row)*N+col+1] = v.y;
    }
}
