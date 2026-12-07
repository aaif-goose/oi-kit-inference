uint elem = thread_position_in_grid.x;
uint vd = elem % VD;
uint group = elem / VD;
uint h = group % H;
uint b = group / H;
uint state_base = group * KD * VD + vd;
// Each thread owns one value column for the entire chunk. Bound its private
// storage for wide keys, which use the output buffer between tokens.
constexpr bool keep_local = KD > 0 && KD <= 256;
float memory[keep_local ? KD : 1];
if constexpr (keep_local) {
    for (uint kd = 0; kd < KD; ++kd) {
        memory[kd] = float(state[state_base + kd * VD]);
    }
}
for (uint t = 0; t < L; ++t) {
    uint gh = (b * L + t) * H + h;
    uint vec_base = (gh / REPEATS) * KD;
    uint value_base = gh * VD;
    // A SIMD group covers adjacent columns of one head. Keep one coordinate
    // of each 32-wide slice per lane and broadcast it in the original dot order.
    constexpr bool share_head = keep_local && KD % 32 == 0 && VD % 32 == 0 && L >= 8;
    constexpr uint slices = share_head ? KD / 32 : 1;
    float keys[slices], queries[slices], gates[slices];
    if constexpr (share_head) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < slices; ++i) {
            uint kd = i * 32 + thread_index_in_simdgroup;
            keys[i] = float(key[vec_base + kd]);
            queries[i] = float(query[vec_base + kd]);
            gates[i] = metal::exp(float(g[VECTOR_DECAY ? gh * KD + kd : gh]));
        }
    }
    auto visit_keys = [&](auto visit) {
        if constexpr (share_head) {
            for (uint i = 0; i < slices; ++i) {
                #pragma clang loop unroll(full)
                for (uint lane = 0; lane < 32; ++lane) {
                    float gate = VECTOR_DECAY ? simd_shuffle(gates[i], lane) : gates[i];
                    visit(32 * i + lane, simd_shuffle(keys[i], lane),
                          simd_shuffle(queries[i], lane), gate);
                }
            }
        } else {
            for (uint kd = 0; kd < KD; ++kd) {
                float gate = metal::exp(float(g[VECTOR_DECAY ? gh * KD + kd : gh]));
                visit(kd, float(key[vec_base + kd]), float(query[vec_base + kd]), gate);
            }
        }
    };
    float kv_mem = 0.0f;
    visit_keys([&](uint kd, float k, float, float gate) {
        uint index = state_base + kd * VD;
        float prev = keep_local ? memory[kd] : (t == 0 ? float(state[index]) : state_out[index]);
        kv_mem += prev * gate * k;
    });
    float delta = (float(value[value_base + vd]) - kv_mem) * float(beta[gh]);
    float acc = 0.0f;
    visit_keys([&](uint kd, float k, float q, float gate) {
        uint index = state_base + kd * VD;
        float prev = keep_local ? memory[kd] : (t == 0 ? float(state[index]) : state_out[index]);
        float updated = prev * gate + k * delta;
        if constexpr (keep_local) {
            memory[kd] = updated;
        } else {
            state_out[index] = updated;
        }
        acc += updated * q;
    });
    out[value_base + vd] = OutT(acc);
}
if constexpr (keep_local) {
    for (uint kd = 0; kd < KD; ++kd) {
        state_out[state_base + kd * VD] = memory[kd];
    }
}
