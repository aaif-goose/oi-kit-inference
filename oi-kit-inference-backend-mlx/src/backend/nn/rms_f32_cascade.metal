#pragma clang fp contract(off)
uint row = threadgroup_position_in_grid.y;
uint lane = thread_position_in_threadgroup.x;
size_t base = size_t(row) * WIDTH;
auto squared = squared_rms_rows(input + base);
uint chunk = thread_position_in_threadgroup.z;
threadgroup float partial[CHUNKS > 1 ? CHUNKS * LANES * 4 : 1];
float sum;
if constexpr (CHUNKS > 1) {
    sum = chunked_cascade_sum_f32<LANES, CHUNKS>(squared, partial, lane, chunk);
} else {
    sum = parallel_cascade_sum_f32<LANES>(squared, WIDTH, lane);
}
float variance = sum / float(WIDTH);
float inverse = 1.0f / metal::precise::sqrt(variance + epsilon[0]);
uint first = chunk * 32 + lane;
uint step = CHUNKS * 32;
for (uint i = first; i < WIDTH; i += step) {
    float normalized = float(input[base + i]) * inverse;
    output[base + i] = Output(WEIGHTED ? normalized * float(gain[i]) : normalized);
}
