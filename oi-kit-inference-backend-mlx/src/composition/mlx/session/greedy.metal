// One group reduces the admitted prefix. Integer ordering also preserves
// subnormals on devices that flush floating arithmetic to zero.
uint lane = thread_position_in_threadgroup.x;
uint key = 0;
uint id = ~0u;
for (uint i = lane; i < uint(row_shape[1]); i += 512) {
    uint bits = as_type<uint>(float(row[i * row_strides[1]]));
    uint magnitude = bits & 0x7fffffffu;
    if (bits == 0xff800000u) continue;
    if (magnitude >= 0x7f800000u) {
        key = ~0u;
        id = ~1u;
        break;
    }
    // Both signs of zero have the same key. All finite keys are strictly
    // between the empty and invalid sentinels.
    uint candidate = magnitude == 0 ? 0x80000000u :
        ((bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u));
    if (candidate > key) {
        key = candidate;
        id = i;
    }
}
threadgroup uint maxima[16];
threadgroup uint winners[16];
uint maximum = simd_max(key);
uint winner = simd_min(key == maximum ? id : ~0u);
if ((lane & 31u) == 0) {
    maxima[lane / 32] = maximum;
    winners[lane / 32] = winner;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane < 32) {
    key = lane < 16 ? maxima[lane] : 0;
    id = lane < 16 ? winners[lane] : ~0u;
    maximum = simd_max(key);
    winner = simd_min(key == maximum ? id : ~0u);
    if (lane == 0) token[0] = winner;
}
