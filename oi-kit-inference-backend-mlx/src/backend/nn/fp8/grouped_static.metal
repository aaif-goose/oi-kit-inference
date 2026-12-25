// A sorted group with several rows uses matrix accumulation. A singleton
// uses the four-lane vector reduction. Both retain independent gate/up scales.
#pragma clang fp reassociate(off)
uint route = threadgroup_position_in_grid.z;
uint tid = thread_position_in_threadgroup.x;

uint expert = uint(experts[route]);
bool matrix = (route && uint(experts[route-1]) == expert) ||
              (route+1 < uint(experts_shape[0]) && uint(experts[route+1]) == expert);
if (matrix && tid >= 32) return;
uint col = threadgroup_position_in_grid.y * 32 + (matrix ? tid : tid / 4);
uint lane = tid % 4;
uint token = GATHER ? uint(indices[route]) : route;
if (col >= N || expert >= GROUPS || token >= TOKENS) return;
uint pair = scales[expert * (N / PART_ROWS) + col / PART_ROWS];
float act = as_type<float>(pair << 16);
float multiplier = as_type<float>(pair & 0xffff0000u);
auto w = weight + (size_t(expert) * N + col) * K;
auto unpack = [&](uint k) {
    ushort4 codes = ushort4(*reinterpret_cast<const device uchar4*>(w+k));
    ushort4 bits = ((codes & ushort(127)) << 7) | ((codes & ushort(128)) << 8);
    half4 values = as_type<half4>(bits) * 256.0h;
    values = select(values, half4(NAN), (codes & ushort(127)) == ushort(127));
    return float4(values);
};
auto rounded_input = [&](uint k) {
    float4 operands;
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        float v = metal::precise::divide(float(x[size_t(token) * K + k + j]), act);
        float a = min(abs(v), 448.0f);
        uint u = as_type<uint>(a);
        uint rounded = (u + 0x7ffffu + ((u >> 20) & 1u)) & 0xfff00000u;
        operands[j] = copysign(a < 0.015625f ? rint(a * 512.0f) / 512.0f : as_type<float>(rounded), v);
    }
    return operands;
};
float sum = 0.0f;
for (uint base = 0; base < K; base += 128) {
    // Round one activation panel per SIMD group and broadcast it to
    // columns sharing a scale. Short partitions may straddle a group.
    bool shared_scale = PART_ROWS % (matrix ? 32 : 8) == 0;
    float4 panel = shared_scale ? rounded_input(base + (tid % 32) * 4) : float4(0);
    auto product = [&](uint offset) {
        float4 x4 = shared_scale ? simd_shuffle(panel, ushort(offset / 4))
                                 : rounded_input(base + offset);
        return unpack(base + offset) * x4;
    };
    if (matrix) {
        float block = 0;
        #pragma clang loop unroll_count(4)
        for (uint j = 0; j < 128; j += 4) {
            float4 v = product(j);
            block = (((block + v.x) + v.y) + v.z) + v.w;
        }
        sum += block;
        continue;
    }
    float4 v = 0;
    #pragma unroll
    for (uint j = 0; j < 64; j += 16) {
        uint k = j + lane * 4;
        v += product(k) + product(k + 64);
    }
    float part = ((v.x + v.y) + v.z) + v.w;
    float b = simd_shuffle_down(part, 1);
    float c = simd_shuffle_down(part, 2);
    float d = simd_shuffle_down(part, 3);
    sum += ((part + b) + c) + d;
}
if (matrix || lane == 0) out[size_t(route)*N+col] = (sum * act) * multiplier;
