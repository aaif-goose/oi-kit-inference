uint channel = thread_position_in_grid.x;
int row = int(thread_position_in_grid.y) * ROWS_PER_THREAD;
uint batch = thread_position_in_grid.z;
int rows = input_shape[1];
constexpr int history_len = (TAPS - 1) * DILATION;
size_t input_base = batch * input_strides[0] + channel * input_strides[2];
size_t history_base = batch * history_strides[0] + channel * history_strides[2];
size_t weight_base = channel * weight_strides[0];

auto read_row = [&](int source) -> T {
    if (source >= 0)
        return input[input_base + source * input_strides[1]];
    if constexpr (HAS_HISTORY)
        return history[history_base + (history_len + source) * history_strides[1]];
    return T(0);
};

// Adjacent undilated outputs share most of their input samples. For a single
// output, read only its taps even when dilation skips intervening rows.
constexpr int sample_count = TAPS + ROWS_PER_THREAD - 1;
float samples[sample_count];
#pragma unroll
for (int i = 0; i < sample_count; ++i) {
    int pos = row - history_len + i * DILATION;
    samples[i] = pos < rows ? float(read_row(pos)) : 0.0f;
}
float sums[ROWS_PER_THREAD] = {};
#pragma unroll
for (int tap = 0; tap < TAPS; ++tap) {
    float w = float(weight[weight_base + tap * weight_strides[2]]);
    #pragma unroll
    for (int i = 0; i < ROWS_PER_THREAD; ++i)
        sums[i] = metal::fma(samples[tap + i], w, sums[i]);
}
#pragma unroll
for (int i = 0; i < ROWS_PER_THREAD; ++i) {
    if (row + i < rows)
        output[(size_t(batch) * rows + row + i) * threads_per_grid.x + channel] = T(sums[i]);
}
for (uint h = thread_position_in_grid.y; h < history_len; h += threads_per_grid.y) {
    next_history[(size_t(batch) * history_len + h) * threads_per_grid.x + channel] =
        read_row(rows - history_len + int(h));
}
