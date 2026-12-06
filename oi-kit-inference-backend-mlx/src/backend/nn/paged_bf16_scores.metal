// Each SIMD group computes one ordered dot over the retained key view.
#pragma clang fp reassociate(off)
uint lane = thread_position_in_grid.x;
uint key = thread_position_in_grid.y;
uint row = thread_position_in_grid.z;
uint head = row / q_shape[2] % q_shape[1];
uint batch = row / q_shape[2] / q_shape[1];
size_t qi = size_t(batch) * q_strides[0] + size_t(head) * q_strides[1]
    + size_t(row % q_shape[2]) * q_strides[2];
size_t ki = size_t(batch) * k_strides[0] + size_t(head / (q_shape[1] / k_shape[1])) * k_strides[1]
    + size_t(key) * k_strides[3];
float sum = 0.0f;
if (SEQUENTIAL && lane != 0) return;
for (uint channel = lane; channel < uint(q_shape[3]); channel += SEQUENTIAL ? 1 : 32) {
    sum += float(q[qi + size_t(channel) * q_strides[3]]) * float(k[ki + size_t(channel) * k_strides[2]]);
}
if (!SEQUENTIAL) {
    sum += simd_shuffle_down(sum, 16);
    sum += simd_shuffle_down(sum, 8);
    sum += simd_shuffle_down(sum, 4);
    float s1 = simd_shuffle(sum, 1), s2 = simd_shuffle(sum, 2), s3 = simd_shuffle(sum, 3);
    sum = (sum + s1) + (s2 + s3);
}
if (lane == 0) scores[size_t(row) * k_shape[3] + key] = bfloat16_t(sum);
