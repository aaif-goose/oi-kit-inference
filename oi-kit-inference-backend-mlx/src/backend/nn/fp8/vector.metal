// Four lanes own one output. Keep the reduction order of each FP32
// matrix-vector panel before adding the next 128-feature partial.
#pragma clang fp reassociate(off)
uint tid = thread_position_in_threadgroup.x;
uint col = threadgroup_position_in_grid.y * 32 + tid / 4;
uint lane = tid % 4;
if (col >= N) return;
auto w = weight + size_t(col) * K;
auto product = [&](uint k) {
    uchar4 raw = *reinterpret_cast<const device uchar4*>(w + k);
    ushort4 codes = ushort4(raw);
    ushort4 bits = ((codes & ushort(127)) << 7) | ((codes & ushort(128)) << 8);
    half4 values = as_type<half4>(bits) * 256.0h;
    values = select(values, half4(NAN), (codes & ushort(127)) == ushort(127));
    return float4(values) * *reinterpret_cast<const device float4*>(x + k);
};
float sum = 0.0f;
for (uint base = 0; base < K; base += 128) {
    float4 v = 0;
    // The short ARM FP32 projection uses sixteen chains through 721
    // outputs for a 128-feature dot. The first column in each group of
    // eight consumes the upper half of each 32-feature panel first.
    if constexpr (N >= 32 && N <= 721) {
        uint swap = col % 8 == 0 ? 16 : 0;
        #pragma unroll
        for (uint j = 0; j < 128; j += 16)
            v += product(base + (j ^ swap) + lane * 4);
        v += simd_shuffle_down(v, 2);
        v += simd_shuffle_down(v, 1);
        sum += (v.x + v.z) + (v.y + v.w);
        continue;
    }
    #pragma unroll
    for (uint j = 0; j < 64; j += 16) {
        uint k = base + j + lane * 4;
        v += product(k) + product(k + 64);
    }
    float part = ((v.x + v.y) + v.z) + v.w;
    float b = simd_shuffle_down(part, 1);
    float c = simd_shuffle_down(part, 2);
    float d = simd_shuffle_down(part, 3);
    sum += ((part + b) + c) + d;
}
if (lane == 0) {
    if (SCALED) sum = (sum * act_scale) * weight_scale;
    out[col] = sum;
}
