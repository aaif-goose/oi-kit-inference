#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
uint col = thread_position_in_grid.x;
uint token = thread_position_in_grid.y;
uint batch = thread_position_in_grid.z;
uint width = threads_per_grid.x;
auto gates = logits + batch * logits_strides[0] + token * logits_strides[1];
auto row = values + batch * values_strides[0] + token * values_strides[1];
T sum = T(0);
for (uint stream = 0; stream < STREAMS; ++stream) {
    uint feature = stream * width + col;
    float x = float(gates[feature * logits_strides[2]]);
    T gate = T(metal::precise::divide(1.0f, 1.0f + stable_exp_f32(-x)));
    T product = T(float(gate) * float(row[feature * values_strides[2]]));
    sum = T(float(sum) + float(product));
}
out[(size_t(batch) * threads_per_grid.y + token) * width + col] =
    T(metal::precise::divide(float(sum), float(STREAMS)));
