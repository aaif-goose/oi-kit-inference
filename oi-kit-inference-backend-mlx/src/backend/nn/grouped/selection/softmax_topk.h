// One SIMD group per row. The sums use the same four interleaved lanes as
// the scalar contract. Ranking and gathering reuse the on-chip probabilities.
#ifdef __CUDACC__
uint lane = threadIdx.x, row = blockIdx.y;
#define ROUTE_SHARED __shared__
#define ROUTE_SYNC() __syncwarp()
#else
uint lane = thread_position_in_threadgroup.x, row = threadgroup_position_in_grid.y;
#define ROUTE_SHARED threadgroup
#define ROUTE_SYNC() simdgroup_barrier(mem_flags::mem_threadgroup)
#endif
ROUTE_SHARED float values[WIDTH];
ROUTE_SHARED uint ids[WIDTH];
ROUTE_SHARED float sums[4];
size_t base = size_t(row) * WIDTH;
float peak = -INFINITY;
for (int i = lane; i < WIDTH; i += 32) peak = fmax(peak, float(x[base+i]));
#ifdef __CUDACC__
for (int offset = 16; offset; offset /= 2)
    peak = fmax(peak, __shfl_xor_sync(0xffffffffu, peak, offset));
#else
peak = simd_max(peak);
#endif
for (int i = lane; i < WIDTH; i += 32) values[i] = route_exp(float(x[base+i]) - peak);
ROUTE_SYNC();
if (lane < 4) {
    float sum = 0.f;
    for (int i = lane; i < WIDTH; i += 4) sum += values[i];
    sums[lane] = sum;
}
ROUTE_SYNC();
float inverse = ROUTE_DIV(1.f, route_lane_sum(sums[0], sums[1], sums[2], sums[3], WIDTH));
for (int i = lane; i < WIDTH; i += 32) values[i] = route_product(values[i], inverse, false);
ROUTE_SYNC();
#ifndef __CUDACC__
    constexpr bool cooperative = WIDTH >= 64 && WIDTH <= 256 && WIDTH % 32 == 0;
    threadgroup uint left[cooperative ? WIDTH / 2 : 1], right[cooperative ? WIDTH / 2 : 1];
    threadgroup uint pivot, changed;
    if constexpr (cooperative) {
        for (int i = lane; i < WIDTH; i += 32) ids[i] = i;
        ROUTE_SYNC();
        RouteKeys<threadgroup float*, threadgroup uint*> keys{values, ids, 0};
        route_cooperative<WIDTH, COUNT>(keys, ids, left, right, pivot, changed, lane);
        if (lane == 0 && RANKED) {
            for (int i = 1; i < COUNT; ++i) {
                uint id = ids[i];
                int j = i;
                while (j && keys[id] < keys[ids[j-1]]) { ids[j] = ids[j-1]; --j; }
                ids[j] = id;
            }
        }
    } else
#endif
    if (lane == 0) route_rank(values, ids, WIDTH, COUNT, 1, 1, RANKED);

ROUTE_SYNC();
size_t dst = size_t(row) * COUNT;
if (lane < COUNT) {
    uint id = ids[lane];
    indices[dst + lane] = id;
    selected[dst + lane] = values[id];
}
if (NORM && lane < 4) {
    // At least one selected probability is >= 1/WIDTH. Subnormal partial
    // sums cannot change the rounded denominator for an unrestricted top-k.
    float sum = 0.f;
    for (int i = lane; i < COUNT; i += 4) sum += values[ids[i]];
    sums[lane] = sum;
}
ROUTE_SYNC();
if (lane < COUNT) {
    float v = values[ids[lane]];
    if (NORM) {
        float sum = route_selected_sum(sums[0], sums[1], sums[2], sums[3], COUNT, !RANKED);
        float denom = sum + ROUTE_FLOAT(uint(EPS));
        v = route_product(v, denom, true);
    }
    if (SCALE != 0x3f800000) v = route_product(v, ROUTE_FLOAT(uint(SCALE)), false);
    if constexpr (BF16_WEIGHTS) weights[dst + lane] = route_bf16(v);
    else weights[dst + lane] = v;
}
