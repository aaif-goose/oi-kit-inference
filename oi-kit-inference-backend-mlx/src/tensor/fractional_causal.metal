// One threadgroup owns a query row. Four SIMD groups scan disjoint
// positions, keeping a normalized-exponential sum and numerator per lane.
uint lane = thread_position_in_grid.x % 32;
uint part = thread_position_in_grid.x / 32;
uint token = thread_position_in_grid.y;
uint bank = thread_position_in_grid.z;
uint length = k_shape[2];
uint visible = length - q_shape[2] + token + 1;
size_t kv = size_t(bank / (q_shape[1] / k_shape[1])) * length;
size_t row = (size_t(bank) * q_shape[2] + token) * GROUPS * 32;
float query[GROUPS], acc[GROUPS] = {};
for (uint g = 0; g < GROUPS; g++) query[g] = q[row + g*32 + lane];
float peak = -INFINITY, denom = 0;
for (uint pos = part; pos < visible; pos += 4) {
    size_t base = (kv + pos) * GROUPS * 20;
    float dot = 0;
    for (uint g = 0; g < GROUPS; g++) {
        float key = fractional_lane(k + base + g*20, lane);
        dot = fma(query[g], key, dot);
    }
    float score = simd_sum(dot) * scale;
    float next = max(peak, score);
    float keep = exp(peak - next);
    float add = exp(score - next);
    denom = fma(denom, keep, add);
    for (uint g = 0; g < GROUPS; g++) {
        float value = fractional_lane(v + base + g*20, lane);
        acc[g] = fma(add, value, keep * acc[g]);
    }
    peak = next;
}
threadgroup float peaks[4], sums[4], partial[4*GROUPS*32];
if (lane == 0) { peaks[part] = peak; sums[part] = denom; }
for (uint g = 0; g < GROUPS; g++)
    partial[(part*GROUPS + g)*32 + lane] = acc[g];
threadgroup_barrier(mem_flags::mem_threadgroup);
if (part == 0) {
    float maximum = max(max(peaks[0], peaks[1]), max(peaks[2], peaks[3]));
    float weight[4], total = 0;
    for (uint i = 0; i < 4; i++) {
        weight[i] = exp(peaks[i] - maximum);
        total = fma(sums[i], weight[i], total);
    }
    for (uint g = 0; g < GROUPS; g++) {
        float numerator = 0;
        for (uint i = 0; i < 4; i++)
            numerator = fma(weight[i], partial[(i*GROUPS + g)*32 + lane], numerator);
        out[row + g*32 + lane] = numerator / total;
    }
}
