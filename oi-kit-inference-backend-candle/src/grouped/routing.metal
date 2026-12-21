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

// Route pairs map accumulation order to (expert output, coefficient) rows.
// Preserve the separate product and addition even when no narrowing is needed.
inline float router_round(float value, uint mode) {
    if (mode == 1) return float(half(value));
    if (mode == 2) return as_type<float>(uint(route_bf16(value)) << 16);
    return value;
}

kernel void router_combine(device const float* products, device const float* coefficients,
                           device const uint2* routes, device float* out, constant uint2& spec,
                           uint2 id [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
    float sum = 0.0f;
    for (uint j = 0; j < spec.x; ++j) {
        uint2 route = routes[size_t(id.y) * spec.x + j];
        float product = route_product(products[size_t(route.x) * grid.x + id.x],
                                      coefficients[route.y], false);
        sum = router_round(route_add(sum, router_round(product, spec.y)), spec.y);
    }
    out[size_t(id.y) * grid.x + id.x] = sum;
}
