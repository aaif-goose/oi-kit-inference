// One SIMD group keeps the native GEMV partials in registers and folds
// them in partition order. Routing other tokens never changes the dot.
#pragma clang fp reassociate(off)
const uint slot = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint simd = simdgroup_index_in_threadgroup;
const uint first = 4 * ((threadgroup_position_in_grid.x * BM + simd) * (32 / SN) + lane / SN);
const uint expert = ids[slot];
const size_t row = size_t(expert) * OUTPUTS + first;
float outer = factors[row / PART_ROWS];
float total[4] = {0};
#pragma unroll
for (uint phase = 0; phase < BN; ++phase) {
    float sums[4] = {0};
    for (uint col = (phase * SN + lane % SN) * 4; col < WIDTH; col += 4 * SN * BN) {
        float4 x = *reinterpret_cast<const device packed_float4*>(input + size_t(SHARED_INPUT ? 0 : slot) * WIDTH + col);
        #pragma unroll
        for (uint r = 0; r < 4; ++r) {
            size_t index = (row + r) * WIDTH + col;
            ushort bits = reinterpret_cast<const device ushort*>(packed)[index / 4];
            uchar scale = scales[index / 16];
            // Align E4M3 and E2M1 fields with binary16 for exact widening.
            // Their bias adjustments (8 and 14) combine into one power of
            // two. Both weight products and the dot are evaluated in FP32.
            float block = float(as_type<half>(ushort(scale << 7))) * 0x1p22f;
            ushort4 codes = ushort4(bits) >> ushort4(0,4,8,12);
            ushort4 halves = ((codes & 7) << 9) | ((codes & 8) << 12);
            float4 w = (float4(as_type<half4>(halves)) * block) * outer;
            #pragma unroll
            for (uint i = 0; i < 4; ++i) sums[r] += w[i] * x[i];
        }
    }
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        #pragma unroll
        for (ushort offset = SN / 2; offset > 0; offset >>= 1)
            sums[r] += simd_shuffle_down(sums[r], offset);
    }
    #pragma unroll
    for (uint r = 0; r < 4; ++r)
        total[r] = phase == 0 ? sums[r] : total[r] + sums[r];
}
if (lane % SN == 0) {
    for (uint r = 0; r < 4; ++r) output[size_t(slot) * OUTPUTS + first + r] = total[r];
}
