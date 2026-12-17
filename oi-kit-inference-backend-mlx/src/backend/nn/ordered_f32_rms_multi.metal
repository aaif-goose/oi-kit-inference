#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
uint row = threadgroup_position_in_grid.y;
#ifdef PAIRED_GATE
uint bank = threadgroup_position_in_grid.z;
row += bank * threads_per_grid.y;
size_t gate_stride = size_t(threads_per_grid.z) * threads_per_grid.y * WIDTH;
threadgroup float merged[WIDTH];
#endif
uint lane = thread_position_in_threadgroup.x;
uint simd_lane = lane % 32;
uint simd_group = lane / 32;
constexpr uint lanes = 32 * SIMD_GROUPS;
size_t offset = size_t(row) * WIDTH;
threadgroup float squares[WIDTH];
threadgroup uint exponents[SIMD_GROUPS];
threadgroup uint invalid[SIMD_GROUPS];
threadgroup ulong sums[SIMD_GROUPS];
threadgroup float shared_inverse;

uint largest_exponent = 0;
bool admissible = true;
for (uint i = lane; i < WIDTH; i += lanes) {
    float x = input[offset + i];
#ifdef PAIRED_GATE
    float forget = paired_tanh_f32(gates[offset + i]);
    float update = paired_tanh_f32(gates[gate_stride + offset + i]);
    x = (1.0f - forget) * x + update * message[offset + i];
    merged[i] = x;
#endif
    float square = x * x;
    squares[i] = square;
    uint bits = as_type<uint>(square);
    uint exponent = bits >> 23;
    largest_exponent = max(largest_exponent, exponent);
    admissible &= (bits == 0 || (exponent >= 40 && exponent <= 220));
}
largest_exponent = simd_max(largest_exponent);
admissible = simd_all(admissible);
if (simd_lane == 0) {
    exponents[simd_group] = largest_exponent;
    invalid[simd_group] = uint(!admissible);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Each lane reads one group summary. All groups agree on the units
// and on whether the ordered fallback is required.
static_assert(SIMD_GROUPS <= 32, "RMS summaries must fit in one SIMD group");
largest_exponent = simd_max(simd_lane < SIMD_GROUPS ? exponents[simd_lane] : 0u);
admissible = simd_all(simd_lane >= SIMD_GROUPS || invalid[simd_lane] == 0);
ulong local = 0;
if (admissible && largest_exponent != 0) {
    for (uint i = lane; i < WIDTH; i += lanes) {
        local += rms_square_units(as_type<uint>(squares[i]), largest_exponent);
    }
    ulong units = sum_rms_lane_units(local);
    if (simd_lane == 0) sums[simd_group] = units;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (simd_group == 0) {
    float mean = -1.0f;
    if (admissible) {
        if (largest_exponent == 0) {
            mean = 0.0f;
        } else {
            // Every group uses the same fixed-point units. The disjoint
            // partial sums combine exactly before the rounding check.
            ulong units = sum_rms_lane_units(simd_lane < SIMD_GROUPS ? sums[simd_lane] : 0ul);
            mean = certify_rms_units(units, WIDTH, largest_exponent);
        }
    }
    if (simd_lane == 0) {
        if (mean < 0.0f) mean = ordered_rms_mean_from_squares(squares, WIDTH);
        shared_inverse = metal::precise::divide(1.0f, metal::precise::sqrt(mean + epsilon[0]));
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = lane; i < WIDTH; i += lanes) {
#ifdef PAIRED_GATE
    out[offset + i] = (merged[i] * shared_inverse) * float(gain[size_t(bank) * WIDTH + i]);
#else
    float normalized = input[offset + i] * shared_inverse;
    out[offset + i] = WEIGHTED ? normalized * gain[i] : normalized;
#endif
}
