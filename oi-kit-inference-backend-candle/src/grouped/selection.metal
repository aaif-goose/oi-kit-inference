// One thread per token. Scores precede rank bias.
kernel void of32_select(device const float* logits, device const float* bias,
    device float* out, constant uint* args, uint row [[thread_position_in_grid]],
    uint rows [[threads_per_grid]]) {
    const uint width = args[0], k = args[1];
    const bool ordered = args[2], ranked = args[3];
    const size_t plane = size_t(rows) * k;
    out += size_t(row) * k;
    float scores[256];
    uint keys[256], ids[256];
    for (uint j = 0; j < width; ++j) {
        float x = logits[size_t(row) * width + j];
        float score;
        if (ordered || x >= 0.0f) {
            score = ordered_sigmoid_f32(x);
        } else {
            float e = ordered_exp_f32(x);
            score = route_product(e, 1.0f + e, true);
        }
        scores[j] = score;
        float value = args[4] ? route_add(score, bias[j]) : score;
        if (isnan(value) || value == INFINITY) {
            for (uint i = 0; i < k; ++i) {
                out[i] = -1.0f;
                out[plane+i] = out[2*plane+i] = NAN;
            }
            return;
        }
        // Descending total order, including the sign of zero.
        uint bits = as_type<uint>(value);
        keys[j] = ranked ? (bits >> 31 ? bits : ~(bits ^ 0x80000000u)) : route_key(value);
        ids[j] = j;
    }
    if (ranked) {
        // Stable insertion keeps the lower group ID first at equal scores.
        for (uint j = 1; j < width; ++j) {
            uint at = min(j, k);
            while (at && keys[j] < keys[ids[at-1]]) {
                if (at < k) ids[at] = ids[at-1];
                --at;
            }
            if (at < k) ids[at] = j;
        }
    } else {
        route_partition(keys, ids, int(k)-1, int(width));
    }
    float selected[16];
    for (uint j = 0; j < k; ++j) selected[j] = scores[ids[j]];
    float denom = 1.0f;
    if (args[5]) {
        float sum = 0.0f;
        if (ordered) {
            sum = ordered_row_sum<false>(selected, k);
        } else {
            float4 lanes = 0.0f;
            uint i = 0;
            for (; i+4 <= k; i += 4)
                for (uint j = 0; j < 4; ++j) lanes[j] += selected[i+j];
            sum = (lanes.x + lanes.y) + (lanes.z + lanes.w);
            for (; i < k; ++i) sum += selected[i];
        }
        denom = sum + as_type<float>(args[6]);
        if (!isfinite(denom) || denom <= 0.0f) {
            for (uint i = 0; i < k; ++i) {
                out[i] = -1.0f;
                out[plane+i] = out[2*plane+i] = NAN;
            }
            return;
        }
    }
    for (uint j = 0; j < k; ++j) {
        out[j] = float(ids[j]);
        out[plane+j] = selected[j];
        float normalized = route_product(selected[j], denom, true);
        out[2*plane+j] = route_product(normalized, as_type<float>(args[7]), false);
    }
}

// A projection uses four lanes for groups with at least four rows and
// sixteen otherwise. Saturation avoids a histogram or per-output scans.
kernel void of32_route_info(device const float* selected, device const int* previous,
    device int* info, constant uint2& spec, uint i [[thread_position_in_grid]]) {
    if (i > spec.x) {
        info[i] = max(0, int(selected[i - spec.x - 1]));
    } else if (i == 0) {
        int invalid = previous[0];
        for (uint j = 0; j < spec.y && !invalid; ++j) invalid = selected[j] < 0.f;
        info[0] = invalid;
    } else {
        int count = 0;
        for (uint j = 0; j < spec.y && count < 4; ++j)
            count += int(selected[j]) == int(i - 1);
        info[i] = count;
    }
}
