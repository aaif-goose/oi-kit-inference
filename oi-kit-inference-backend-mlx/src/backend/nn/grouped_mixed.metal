// Sorted gather_mm uses FP32 matrix fragments. Load only the selected
// bank's narrow coefficients and widen them in the fragment registers.
const uint first = threadgroup_position_in_grid.y;
auto expert = [&](uint i) { return ids[i * ids_strides[0]]; };
const uint group = expert(first);
if (first % 8 != 0 && expert(first - 1) == group) return;
const uint lane = thread_index_in_simdgroup;
const uint row = ((lane / 4) & 4) + (lane / 2) % 4;
const uint col = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
const uint slot = first + row;
const uint column = threadgroup_position_in_grid.x * 32 + simdgroup_index_in_threadgroup * 8 + col;
bool live = slot < uint(input_shape[0]) && slot / 8 == first / 8;
for (uint i = first + 1; live && i <= slot; ++i) live = expert(i) == group;
const size_t base = group * weight_strides[0] + column * weight_strides[2];
simdgroup_float8x8 sum = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
for (uint k = 0; k < WIDTH; k += 8) {
    simdgroup_float8x8 x, w;
    const size_t offset = (live ? slot : first) * input_strides[0] + (k + col) * input_strides[1];
    x.thread_elements()[0] = input[offset];
    x.thread_elements()[1] = input[offset + input_strides[1]];
    const size_t index = base + (k + row) * weight_strides[1];
    if constexpr (FP8) {
        size_t scale = group * scales_strides[0] + column * scales_strides[1] + (k / 32) * scales_strides[2];
        w.thread_elements()[0] = fp8_e4m3_to_float(weight[index]) * scales[scale];
        w.thread_elements()[1] = fp8_e4m3_to_float(weight[index + weight_strides[2]]) * scales[scale + scales_strides[1]];
    } else {
        w.thread_elements()[0] = float(weight[index]);
        w.thread_elements()[1] = float(weight[index + weight_strides[2]]);
    }
    simdgroup_multiply_accumulate(sum, x, w, sum);
}
if (live) {
    size_t dst = size_t(slot) * OUTPUTS + column;
    output[dst] = sum.thread_elements()[0];
    output[dst + 1] = sum.thread_elements()[1];
}
