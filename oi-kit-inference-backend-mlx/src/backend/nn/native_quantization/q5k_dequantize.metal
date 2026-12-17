uint group = chunk_in_block / 2;
uint scale, minimum;
if (group < 4) {
    scale = weight[base + 4 + group] & 63u;
    minimum = weight[base + 8 + group] & 63u;
} else {
    uint packed = weight[base + 8 + group];
    scale = (packed & 15u) | ((weight[base + group] >> 6) << 4);
    minimum = (packed >> 4) | ((weight[base + 4 + group] >> 6) << 4);
}
float d = qk_half(weight, base) * float(scale);
float m = qk_half(weight, base + 2) * float(minimum);
// Both 16-value halves use the same subblock scale and minimum.
// The fifth bits share a byte across the eight 32-value subblocks.
uint offset = (chunk_in_block % 2) * 16;
auto low = reinterpret_cast<device const packed_uchar4*>(weight + base + 48 + (group / 2) * 32 + offset);
auto high = reinterpret_cast<device const packed_uchar4*>(weight + base + 16 + offset);
#pragma unroll
for (uint i = 0; i < 4; ++i) {
    uint4 nibble = (uint4(uchar4(low[i])) >> (4 * (group % 2))) & 15u;
    uint4 fifth = (uint4(uchar4(high[i])) >> group) & 1u;
    qk_element4 decoded = qk_element4(d * float4(nibble | (fifth << 4)) - m);
    #pragma unroll
    for (uint j = 0; j < 4; ++j) values[i * 4 + j] = decoded[j];
}
