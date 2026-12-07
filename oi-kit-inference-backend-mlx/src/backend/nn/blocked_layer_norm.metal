#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
uint row = threadgroup_position_in_grid.y;
uint lane = thread_index_in_simdgroup;
uint i = lane % 16;
uint width = input_shape[input_ndim - 1];
size_t base = elem_to_loc<size_t>(row, input_shape, input_strides, input_ndim - 1);
auto read = [&](uint col) { return float(input[base + col * input_strides[input_ndim - 1]]); };

// Preserve the head/tail accumulation and the four-lane merge of the blocked
// FP32 reference. Both halves of the SIMD group share the resulting moments.
float mean = 0.0f;
float inverse = 0.0f;
for (uint pass = 0; pass < 2; ++pass) {
    bool squared = pass == 1;
    float x = read(i) - mean;
    float y = read(i + 16) - mean;
    float head;
    if (width == 32) {
        head = squared ? fma(y, y, x * x) : x;
    } else {
        head = squared ? x * x : x + y;
        float tail = squared ? y * y : 0.0f;
        for (uint col = 32; col < width - 32; col += 32) {
            x = read(col + i) - mean;
            y = read(col + i + 16) - mean;
            head = squared ? fma(x, x, head) : head + x;
            tail = squared ? fma(y, y, tail) : tail + y;
        }
        x = read(width - 32 + i) - mean;
        y = read(width - 16 + i) - mean;
        head = squared ? fma(x, x, head) + tail : (head + tail) + x;
        head = squared ? fma(y, y, head) : head + y;
    }
    float sum = head + simd_shuffle_xor(head, 8);
    sum += simd_shuffle_xor(sum, 4);
    if (width == 32 && !squared) {
        for (uint col = 16; col < 32; col += 4) sum += read(col + lane % 4);
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 2);
    float average = metal::precise::divide(simd_shuffle(sum, 0), float(width));
    if (squared) inverse = metal::precise::divide(1.0f, metal::precise::sqrt(average + epsilon[0]));
    else mean = average;
}
for (uint col = lane; col < width; col += 32) {
    float z = (read(col) - mean) * inverse;
    if constexpr (WEIGHTED) z *= float(weight[col * weight_strides[0]]);
    if constexpr (BIASED) z += float(bias[col * bias_strides[0]]);
    output[size_t(row) * width + col] = Output(z);
}
