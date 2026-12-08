kernel void router_softmax(device const float* x, device float* out, constant uint* args,
                          uint row [[thread_position_in_grid]]) {
    size_t base = size_t(row) * args[0];
    route_softmax(x + base, out + base, args[0]);
}
kernel void router_rank(device const float* x, device uint* ids, constant uint* args,
                       uint row [[thread_position_in_grid]]) {
    route_rank(x + size_t(row) * args[0], ids + size_t(row) * args[1],
               args[0], args[2], args[3], args[4], args[5] != 0);
}
kernel void router_normalize(device const float* x, device float* out, constant uint* args,
                            uint row [[thread_position_in_grid]]) {
    size_t base = size_t(row) * args[0];
    route_weights(x + base, out + base, args[0], args[2] != 0,
                  as_type<float>(args[3]), as_type<float>(args[4]));
}

kernel void router_binary(device const float* lhs, device const float* rhs, device float* out,
                          constant uint* args, uint i [[thread_position_in_grid]]) {
    out[i] = args[0] ? route_product(lhs[i], rhs[i], false) : route_add(lhs[i], rhs[i]);
}

kernel void router_sign(device const float* values, device float* signs, uint i [[thread_position_in_grid]]) {
    uint bits = as_type<uint>(values[i]);
    signs[i] = (bits << 1) == 0 ? 0.f : (bits >> 31 ? -1.f : 1.f);
}


kernel void router_bfloat16(device const float* values, device ushort* out, constant uint* args,
                           uint i [[thread_position_in_grid]]) {
    out[i] = route_bf16(values[i]);
}
