// Each lane decodes eight values from each of four 32-element groups.
// Apply the minimum before multiplying by the input. Subtracting separately
// accumulated dot products can lose even exact zeros through cancellation.
template <bool Fifth>
inline void qk_vector_block(device const uchar* block, uint part, thread float4* values) {
    const uint pair = part / 4u;
    const uint start = 8u * (part % 4u);
    const device uchar* scales = block + 4u;
    const uint i = 2u * pair;
    const uint2 a(scales[i], scales[i+1]);
    const uint2 b(scales[4u+i], scales[5u+i]);
    const uint2 c(scales[8u+i], scales[9u+i]);
    const float d = float(*reinterpret_cast<device const half*>(block));
    const float m = float(*reinterpret_cast<device const half*>(block + 2u));
    const float4 scale = d * float4(uint4(a & 63u, (c & 15u) | ((a >> 6u) << 4u)));
    const float4 minimum = m * float4(uint4(b & 63u, (c >> 4u) | ((b >> 6u) << 4u)));
    const device uchar* codes = block + (Fifth ? 48u : 16u) + 32u * pair + start;
    for (uint j = 0; j < 8u; ++j) {
        const uint low = codes[j], high = codes[64u + j];
        uint4 q(low & 15u, low >> 4u, high & 15u, high >> 4u);
        if (Fifth) {
            const uint bits = block[16u + start + j] >> i;
            q |= (uint4(bits, bits >> 1u, bits >> 4u, bits >> 5u) & 1u) << 4u;
        }
        values[j] = fma(scale, float4(q), -minimum);
    }
}

template <typename Element>
inline float qk_vector_dot(device const Element* input, uint part, thread const float4* values) {
    const uint start = 64u * (part / 4u) + 8u * (part % 4u);
    float4 acc = 0.0f;
    for (uint j = 0; j < 8u; ++j) {
        const device Element* x = input + start + j;
        acc = fma(float4(float(x[0]), float(x[32]), float(x[128]), float(x[160])), values[j], acc);
    }
    return (acc.x + acc.y) + (acc.z + acc.w);
}
