// Eight lanes share a 256-value block. A lane reads four adjacent code
// bytes from each half, reusing each byte for four 32-column stripes.
// The scale subgroups are 16 columns wide, so each stripe has two scales.
uint first_out = output_pair * ROWS_PER_SIMD;
uint start = (lane % 8u) * 4u;
uint parity = start / 16u;
float4 partial[ROWS_PER_SIMD] = {};
if (group < MATRIX_COUNT) {
    size_t first_row = size_t(group) * PHYSICAL_ROWS + ROW_START + first_out;
    for (uint block = lane / 8u; block < BLOCKS; block += 4u) {
        auto x = input + (size_t(route) * BLOCKS + block) * 256u + start;
        for (uint r = 0; r < ROWS_PER_SIMD; ++r) {
            if (first_out + r >= OUT_DIM) continue;
            auto p = weight + ((first_row + r) * BLOCKS + block) * BLOCK_BYTES;
            for (uint j = 0; j < 2; ++j) {
                float4 scale, minimum;
                if (THREE_BIT) {
                    // Signed six-bit scales have separate four- and two-bit planes.
                    auto a = p + 96u + parity;
                    uint4 lo(a[0], a[2], a[4], a[6]);
                    uint high = uint(a[8]) | (uint(a[10]) << 8u);
                    uint4 hi = uint4(high) >> (uint4(0, 8, 2, 10) + 4u * j);
                    int4 code = int4(((lo >> (4u * j)) & 15u) | ((hi & 3u) << 4u));
                    scale = float(*reinterpret_cast<device const half*>(p + 108)) * float4(code - 32);
                    minimum = 0.0f;
                } else {
                    auto a = p + j * 8u + parity;
                    uint4 sc(a[0], a[2], a[4], a[6]);
                    scale = float(*reinterpret_cast<device const half*>(p + 80)) * float4(sc & 15u);
                    minimum = float(*reinterpret_cast<device const half*>(p + 82)) * float4(sc >> 4u);
                }
                for (uint t = 0; t < 4; ++t) {
                    auto src = x + j * 128u + t;
                    float4 act = float4(float(src[0]), float(src[32]), float(src[64]), float(src[96]));
                    uint bits = p[(THREE_BIT ? 32u : 16u) + j * 32u + start + t];
                    int4 q = int4((uint4(bits) >> uint4(0, 2, 4, 6)) & 3u);
                    if (THREE_BIT) {
                        uint4 signs = uint4(p[start + t]) >> (uint4(0, 1, 2, 3) + 4u * j);
                        q -= int4((~signs & 1u) << 2u);
                    }
                    partial[r] = fma(act, fma(scale, float4(q), -minimum), partial[r]);
                }
            }
        }
    }
}
float sums[ROWS_PER_SIMD];
for (uint r = 0; r < ROWS_PER_SIMD; ++r) {
    sums[r] = (partial[r].x + partial[r].y) + (partial[r].z + partial[r].w);
}
