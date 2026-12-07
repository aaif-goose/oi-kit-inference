uint row = thread_position_in_grid.x;
// A cutoff tie switches the complete batch to the value-only partition.
bool repair = false;
for (uint r = 0; r < threads_per_grid.x; ++r) {
    uint base = r * WIDTH;
    repair |= scores[base + sorted[base + COUNT - 1]] == scores[base + sorted[base + COUNT]];
}
if (!repair) {
    for (uint i = 0; i < COUNT; ++i) out[row * COUNT + i] = sorted[row * WIDTH + i];
    return;
}
auto values = scores + row * WIDTH;
thread uint ids[WIDTH];
for (uint i = 0; i < WIDTH; ++i) ids[i] = i;
route_partition(values, ids, COUNT - 1, WIDTH);
// Keep the partition order of equal scores when ranking the selected IDs.
auto selected = out + row * COUNT;
for (int i = 0; i < COUNT; ++i) selected[i] = ids[i];
for (int i = 1; i < COUNT; ++i) {
    uint id = selected[i];
    int j = i;
    while (j > 0 && route_less(values, id, selected[j - 1])) {
        selected[j] = selected[j - 1];
        --j;
    }
    selected[j] = id;
}
