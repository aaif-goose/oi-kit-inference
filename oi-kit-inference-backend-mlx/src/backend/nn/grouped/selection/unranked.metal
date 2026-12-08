// One SIMD group collaborates on the two scans of a single value-only
// partition. Each exchange pairs the same two positions as the serial scan.
threadgroup uint ids[COOPERATIVE ? WIDTH : 1];
threadgroup float values[COOPERATIVE ? WIDTH : 1];
threadgroup uint left[COOPERATIVE ? WIDTH / 2 : 1], right[COOPERATIVE ? WIDTH / 2 : 1];
threadgroup uint pivot_position, changed;

if constexpr (!COOPERATIVE) {
    uint row = thread_position_in_grid.x;
    thread uint local_ids[WIDTH];
    for (int i = 0; i < WIDTH; ++i) local_ids[i] = i;
    route_partition(scores + row * WIDTH, local_ids, COUNT - 1, WIDTH);
    for (int i = 0; i < COUNT; ++i) out[row * COUNT + i] = local_ids[i];
} else {
    uint lane = thread_position_in_grid.x;
    for (uint i = lane; i < WIDTH; i += 32) {
        ids[i] = i;
        values[i] = scores[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    route_cooperative<WIDTH, COUNT>(values, ids, left, right, pivot_position, changed, lane);
    if (lane < COUNT) out[lane] = ids[lane];
}
