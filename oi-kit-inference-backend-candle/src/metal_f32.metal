inline void recurrent_rotation(
    device const float* input, device const float2* tables, device float* output,
    uint2 config, uint2 index, uint pairs)
{
    const uint pair = index.x;
    const uint row = index.y;
    const bool adjacent = config.x != 0;
    const float2 trig = tables[size_t(row % config.y) * pairs + pair];
    const size_t base = size_t(row) * (2 * pairs);
    const size_t a = base + (adjacent ? 2 * pair : pair);
    const size_t b = adjacent ? a + 1 : a + pairs;
    const float x = input[a];
    const float y = input[b];
    output[a] = fma(x, trig.y, -(y * trig.x));
    output[b] = fma(x, trig.x, y * trig.y);
}

kernel void recurrent_rotary(
    device const float* input [[buffer(0)]],
    device const float2* tables [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint2& config [[buffer(3)]],
    uint2 index [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]])
{
    recurrent_rotation(input, tables, output, config, index, grid.x);
}

kernel void recurrent_rotary_pair(
    device const float* queries [[buffer(0)]],
    device const float* keys [[buffer(1)]],
    device const float2* tables [[buffer(2)]],
    device float* q_out [[buffer(3)]],
    device float* k_out [[buffer(4)]],
    constant uint* args [[buffer(5)]],
    uint2 index [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]])
{
    const uint2 config = uint2(args[0], args[1]);
    if (index.y < args[2]) {
        recurrent_rotation(queries, tables, q_out, config, index, grid.x);
    } else {
        index.y -= args[2];
        recurrent_rotation(keys, tables, k_out, config, index, grid.x);
    }
}

inline float rotary_round(float value, uint rounding) {
    if (rounding == 1) return float(half(value));
    if (rounding != 2 || !isfinite(value)) return value;
    const uint bits = as_type<uint>(value);
    return as_type<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}

kernel void explicit_rotary(
    device const float* source [[buffer(0)]],
    device const float2* table [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint* args [[buffer(3)]],
    uint2 index [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]])
{
    const uint tokens = args[0];
    const uint heads = args[1];
    const uint dimensions = args[2];
    const bool adjacent = args[3] != 0;
    const uint rounding = args[4];
    const size_t start = size_t(index.y) * grid.x;
    const float current = source[start + index.x];
    if (index.x >= dimensions) {
        output[start + index.x] = current;
        return;
    }
    const uint half_width = dimensions / 2;
    const bool first = adjacent ? (index.x % 2 == 0) : (index.x < half_width);
    const uint other = adjacent ? (index.x ^ 1u) :
        (first ? index.x + half_width : index.x - half_width);
    const float neighbor = source[start + other];
    const size_t table_row = size_t(index.y / (heads * tokens)) * tokens + index.y % tokens;
    const float2 trig = table[table_row * dimensions + index.x];
    if (rounding != 0) {
        const float x = rotary_round(current * rotary_round(trig.x, rounding), rounding);
        const float y = rotary_round((first ? -neighbor : neighbor) * rotary_round(trig.y, rounding), rounding);
        output[start + index.x] = x + y;
    } else {
        output[start + index.x] = first ? fma(current, trig.x, -neighbor * trig.y) :
            fma(neighbor, trig.y, current * trig.x);
    }
}

// Port of the FP32 vector exponential used by the CPU mechanism.
// See THIRD-PARTY-NOTICES for Arm Optimized Routines and ggml attribution.
inline float vector_exp_f32(float x) {
    const float biased = fma(x, 0x1.715476p0f, 12582912.f);
    const float n = biased - 12582912.f;
    if (!isfinite(x) || abs(n) > 126.f) return ordered_exp(x);
    const float b = fma(-n, as_type<float>(0x35bfbe8eu),
                        fma(-n, as_type<float>(0x3f317200u), x));
    const float scale = as_type<float>((as_type<uint>(biased) << 23) + 0x3f800000u);
    const float b2 = b * b;
    const float lo = fma(b, as_type<float>(0x3e2aaf33u), as_type<float>(0x3efffedbu));
    const float hi = fma(b, as_type<float>(0x3c072010u), as_type<float>(0x3d2b9f17u));
    const float adjustment = fma(fma(hi, b2, lo), b2, as_type<float>(0x3f7ffff6u) * b);
    return fma(scale, adjustment, scale);
}

inline float divide_wide(float numerator, WideFloat x) {
    const float quotient = numerator / x.high;
    // Recover the residual lost when rounding the denominator to float.
    const float error = fma(-quotient, x.high, numerator) - quotient * x.low;
    return quotient + error / x.high;
}

kernel void f32_sigmoid(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    uint index [[thread_position_in_grid]])
{
    output[index] = precise::divide(1.f, 1.f + ordered_exp(-input[index]));
}

inline float f32_silu_value(float x, uint index, uint width) {
    const float exp_value = (index % width) < (width / 4) * 4 ?
        vector_exp_f32(-x) : ordered_exp(-x);
    return precise::divide(x, 1.f + exp_value);
}

kernel void f32_silu(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& width [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    output[index] = f32_silu_value(input[index], index, width);
}

kernel void f32_swiglu(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    output[index] = f32_silu_value(gate[index], index, width) * up[index];
}

kernel void f32_rms_inverse(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint2& args [[buffer(2)]],
    uint row [[thread_position_in_grid]])
{
    const uint width = args.x;
    input += size_t(row) * width;
    WideFloat sum = {0.f, 0.f};
    for (uint i = 0; i < width; ++i) {
        const float x = input[i];
        sum = add_wide(sum, {x * x, 0.f});
    }
    const float rounded = sum.high / float(width);
    const float error = fma(-rounded, float(width), sum.high) + sum.low;
    const float mean = rounded + error / float(width);
    output[row] = 1.f / precise::sqrt(mean + as_type<float>(args.y));
}

kernel void f32_attention_softmax(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& width [[buffer(2)]],
    uint row [[thread_position_in_grid]])
{
    input += size_t(row) * width;
    output += size_t(row) * width;
    float peak = -INFINITY;
    for (uint i = 0; i < width; ++i) peak = max(peak, input[i]);
    WideFloat mass = {0.f, 0.f};
    for (uint i = 0; i < width; i += 4) {
        float4 values = 0.f;
        for (uint j = 0; j < 4 && i + j < width; ++j) {
            values[j] = vector_exp_f32(input[i + j] - peak);
            output[i + j] = values[j];
        }
        mass = add_wide(mass, {(values.x + values.y) + (values.z + values.w), 0.f});
    }
    const float inverse = divide_wide(1.f, mass);
    for (uint i = 0; i < width; ++i) output[i] *= inverse;
}

// One SIMD group per long score row. Exponentials and normalization run
// independently. Merge four-value partials in the same column order as
// f32_attention_softmax, preserving its two-component accumulator.
kernel void f32_decode_softmax(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& width [[buffer(2)]],
    uint index [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const size_t start = size_t(index / 32) * width;
    input += start;
    output += start;
    float peak = -INFINITY;
    for (uint i = lane; i < width; i += 32) peak = max(peak, input[i]);
    peak = simd_max(peak);
    WideFloat mass = {0.f, 0.f};
    for (uint base = 0; base < width; base += 128) {
        const uint i = base + lane * 4;
        float4 values = 0.f;
        for (uint j = 0; j < 4 && i + j < width; ++j) {
            values[j] = vector_exp_f32(input[i + j] - peak);
            output[i + j] = values[j];
        }
        const float partial = (values.x + values.y) + (values.z + values.w);
        const uint count = min(32u, (width - base + 3u) / 4u);
        for (uint j = 0; j < count; ++j) {
            mass = add_wide(mass, {simd_shuffle(partial, j), 0.f});
        }
    }
    const float inverse = divide_wide(1.f, mass);
    for (uint i = 4 * lane; i < width; i += 128)
        for (uint j = 0; j < 4 && i + j < width; ++j) output[i + j] *= inverse;
}

struct FloatProduct {
    uint rows;
    uint width;
    uint columns;
    uint strided_rhs;
    uint lanes;
    uint pad;
    uint heads, lb, lh, lr, lc, rb, rh, rr, rc;
};

kernel void f32_dot(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant FloatProduct& shape [[buffer(3)]],
    uint2 index [[thread_position_in_grid]])
{
    const uint row = index.y;
    const uint column = index.x;
    const uint batch = row / shape.rows;
    const size_t sample = batch / shape.heads, head = batch % shape.heads;
    left += sample * shape.lb + head * shape.lh + size_t(row % shape.rows) * shape.lr;
    right += sample * shape.rb + head * shape.rh + size_t(column) * (shape.strided_rhs ? shape.rc : shape.rr);
    const uint stride = shape.strided_rhs ? shape.rr : shape.rc;
    const uint end = shape.pad ? shape.width : (shape.width / shape.lanes) * shape.lanes;
    float lanes[16] = {};
    for (uint i = 0; i < end; ++i) {
        const uint lane = i % shape.lanes;
        lanes[lane] = fma(left[size_t(i) * shape.lc], right[size_t(i) * stride], lanes[lane]);
    }
    if (shape.lanes == 16) {
        for (uint i = 0; i < 8; ++i) lanes[i] += lanes[i + 8];
        for (uint i = 0; i < 4; ++i) lanes[i] += lanes[i + 4];
    }
    float result = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (uint i = end; i < shape.width; ++i) {
        result = fma(left[size_t(i) * shape.lc], right[size_t(i) * stride], result);
    }
    output[size_t(row) * shape.columns + column] = result;
}

inline float merge_dot_lanes(float sum, uint lanes) {
    if (lanes == 16) {
        sum += simd_shuffle_xor(sum, 8);
        sum += simd_shuffle_xor(sum, 4);
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 2);
    return sum;
}

// The padded value contraction for one query always uses sixteen FMA
// chains, including at a partial final block. Assign each chain a lane.
kernel void f32_decode_values(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant FloatProduct& shape [[buffer(3)]],
    uint2 index [[thread_position_in_grid]])
{
    const uint column = index.x / 16;
    const uint lane = index.x % 16;
    const size_t sample = index.y / shape.heads, head = index.y % shape.heads;
    left += sample * shape.lb + head * shape.lh;
    right += sample * shape.rb + head * shape.rh + size_t(column) * shape.rc;
    float sum = 0.f;
    for (uint i = lane; i < shape.width; i += 16) {
        sum = fma(left[size_t(i) * shape.lc], right[size_t(i) * shape.rr], sum);
    }
    sum = merge_dot_lanes(sum, 16);
    if (lane == 0) output[size_t(index.y) * shape.columns + column] = sum;
}

// One complete group of four or sixteen threads owns a dot. Preserve
// the dense FP32 lane order, then append any remaining features in order.
kernel void f32_bf16_projection(
    device const float* input [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint* shape [[buffer(3)]],
    uint2 index [[thread_position_in_grid]])
{
    const uint width = shape[0], columns = shape[1], lanes = shape[2];
    const uint column = index.x / lanes, lane = index.x % lanes;
    input += size_t(index.y) * width;
    weight += size_t(column) * width;
    const uint end = width - width % lanes;
    float sum = 0.f;
    for (uint i = lane; i < end; i += lanes) {
        sum = fma(input[i], float(weight[i]), sum);
    }
    if (lanes == 1) {
        output[size_t(index.y) * columns + column] = sum;
        return;
    }
    sum = merge_dot_lanes(sum, lanes);
    if (lane == 0) {
        for (uint i = end; i < width; ++i) {
            sum = fma(input[i], float(weight[i]), sum);
        }
        output[size_t(index.y) * columns + column] = sum;
    }
}

// With four complete token rows, reuse each weight for all four.
kernel void f32_bf16_projection_batched(
    device const float* input [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint* shape [[buffer(3)]],
    uint2 index [[thread_position_in_grid]])
{
    const size_t width = shape[0], columns = shape[1];
    const uint column = index.x / 4, lane = index.x % 4;
    input += size_t(index.y) * width * 4;
    weight += size_t(column) * width;
    float4 sum = 0.f;
    for (size_t i = lane; i < width; i += 4) {
        const float4 v(input[i], input[i + width], input[i + 2 * width], input[i + 3 * width]);
        sum = fma(v, float4(float(weight[i])), sum);
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 2);
    if (lane == 0) {
        for (uint i = 0; i < 4; ++i) {
            output[(size_t(index.y) * 4 + i) * columns + column] = sum[i];
        }
    }
}

kernel void gelu_half_table(device const float* input [[buffer(0)]],
                            device const float* table [[buffer(1)]],
                            device float* out [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
    float x = input[i];
    out[i] = x <= -10.f ? 0.f : (x < 10.f ? table[as_type<ushort>(half(x))] : x);
}

inline float fused_half(float x, float y, float acc) {
    float product = x * y;
    float sum = product + acc;
    float part = sum - product;
    float residual = (product - (sum - part)) + (acc - part);
    uint bits = as_type<uint>(sum);
    if (isfinite(sum) && !(bits & 1) && residual != 0.f) {
        bits = (sum < 0.f) == (residual < 0.f) ? bits + 1 : bits - 1;
    }
    return float(half(as_type<float>(bits)));
}

kernel void binary16_projection(device const half* input [[buffer(0)]],
                                device const half* weight [[buffer(1)]],
                                device float* out [[buffer(2)]],
                                constant uint2& args [[buffer(3)]],
                                uint2 pos [[thread_position_in_grid]]) {
    uint width = args.x, outputs = args.y;
    device const half* a = input + size_t(pos.y) * width;
    device const half* b = weight + size_t(pos.x) * width;
    float lane[8] = {};
    for (uint i = 0; i < width; ++i) {
        lane[i % 8] = fused_half(float(a[i]), float(b[i]), lane[i % 8]);
    }
    float4 m = float4(lane[0], lane[1], lane[2], lane[3]) +
               float4(lane[4], lane[5], lane[6], lane[7]);
    out[size_t(pos.y) * outputs + pos.x] = (m.x + m.y) + (m.z + m.w);
}

inline float blocked_moment(device const float* row, uint width, float center, bool squared) {
    float4 sums = 0.f;
    if (width == 32) {
        for (uint lane = 0; lane < 4; ++lane) {
            float terms[4];
            for (uint group = 0; group < 4; ++group) {
                float x = row[4 * group + lane];
                float y = row[4 * (group + 4) + lane];
                terms[group] = squared ? fma(y - center, y - center, (x - center) * (x - center)) : x;
            }
            sums[lane] = (terms[0] + terms[2]) + (terms[1] + terms[3]);
            if (!squared) {
                for (uint group = 4; group < 8; ++group) sums[lane] += row[4 * group + lane];
            }
        }
    } else {
        float head[16];
        for (uint lane = 0; lane < 16; ++lane) {
            float x = row[lane], y = row[16 + lane];
            float a = squared ? (x - center) * (x - center) : x + y;
            float b = squared ? (y - center) * (y - center) : 0.f;
            for (uint block = 32; block + 32 < width; block += 32) {
                x = row[block + lane];
                y = row[block + 16 + lane];
                a = squared ? fma(x - center, x - center, a) : a + x;
                b = squared ? fma(y - center, y - center, b) : b + y;
            }
            x = row[width - 32 + lane];
            y = row[width - 16 + lane];
            head[lane] = squared ? fma(y - center, y - center, fma(x - center, x - center, a) + b)
                                 : ((a + b) + x) + y;
        }
        for (uint i = 0; i < 4; ++i) {
            sums[i] = (head[i] + head[i + 8]) + (head[i + 4] + head[i + 12]);
        }
    }
    return (sums.x + sums.y) + (sums.z + sums.w);
}

kernel void blocked_layer_norm(device const float* input [[buffer(0)]],
                               device float* out [[buffer(1)]],
                               constant uint2& args [[buffer(2)]],
                               uint i [[thread_position_in_grid]]) {
    uint width = args.x;
    input += size_t(i) * width;
    out += size_t(i) * width;
    float mean = precise::divide(blocked_moment(input, width, 0.f, false), float(width));
    float variance = precise::divide(blocked_moment(input, width, mean, true), float(width));
    float inv = precise::divide(1.f, precise::sqrt(variance + as_type<float>(args.y)));
    for (uint j = 0; j < width; ++j) out[j] = (input[j] - mean) * inv;
}

kernel void f32_softplus(device const float* input [[buffer(0)]],
                         device float* out [[buffer(1)]],
                         constant uint& beta_bits [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    float beta = as_type<float>(beta_bits);
    float value = input[i];
    float scaled = value * beta;
    if (scaled > 20.f) {
        out[i] = value;
        return;
    }
    // Compensate for rounding in 1 + x when evaluating log1p(x).
    float x = precise::exp(scaled);
    float sum = 1.f + x;
    float log1p_x = sum == 1.f ? x : precise::log(sum) * precise::divide(x, sum - 1.f);
    out[i] = precise::divide(log1p_x, beta);
}

kernel void ordered_l2_norm(device const float* input [[buffer(0)]],
                            device float* out [[buffer(1)]],
                            constant uint* args [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
    uint width = args[0];
    float epsilon = as_type<float>(args[1]);
    input += size_t(i) * width;
    out += size_t(i) * width;
    WideFloat sum = {0.f, 0.f};
    for (uint j = 0; j < width; ++j) sum = add_wide(sum, {input[j] * input[j], 0.f});
    float squared = sum.high + sum.low;
    float norm = args[2] ? max(precise::sqrt(squared), epsilon) : precise::sqrt(squared + epsilon);
    float inverse = precise::divide(1.f, norm);
    for (uint j = 0; j < width; ++j) out[j] = input[j] * inverse;
}

inline float gated_delta_dot(device const float* state, uint stride, device const float* vector, uint width) {
    uint aligned = width / 16 * 16;
    float lanes[16] = {};
    for (uint i = 0; i < aligned; ++i) lanes[i % 16] = fma(state[i * stride], vector[i], lanes[i % 16]);
    for (uint i = 0; i < 8; ++i) lanes[i] += lanes[i + 8];
    for (uint i = 0; i < 4; ++i) lanes[i] += lanes[i + 4];
    float result = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (uint i = aligned; i < width; ++i) result = fma(state[i * stride], vector[i], result);
    return result;
}

kernel void gated_delta_scan(device const float* data [[buffer(0)]],
                              device const float* initial [[buffer(1)]],
                              device float* result [[buffer(2)]],
                              constant uint* args [[buffer(3)]],
                              uint2 pos [[thread_position_in_grid]]) {
    uint sequence = args[0], heads = args[1], keys = args[2], values = args[3];
    uint decay_width = args[4];
    uint batch_head = pos.y, channel = pos.x;
    uint features = keys * 2 + values + decay_width + 1;
    size_t column = size_t(batch_head) * keys * values + channel;
    device float* state = result + column;
    for (uint key = 0; key < keys; ++key) state[key * values] = initial[column + key * values];
    device float* output = result + size_t(args[5]);
    for (uint token = 0; token < sequence; ++token) {
        size_t group = (size_t(batch_head / heads) * sequence + token) * heads + batch_head % heads;
        device const float* query = data + group * features;
        device const float* key = query + keys;
        device const float* value = key + keys;
        device const float* decay = value + values;
        float beta = decay[decay_width];
        if (decay_width == 1) {
            float factor = precise::exp(decay[0]);
            for (uint i = 0; i < keys; ++i) state[i * values] *= factor;
        } else {
            for (uint i = 0; i < keys; ++i) state[i * values] *= precise::exp(decay[i]);
        }
        float delta = (value[channel] - gated_delta_dot(state, values, key, keys)) * beta;
        for (uint i = 0; i < keys; ++i) state[i * values] = fma(key[i], delta, state[i * values]);
        output[group * values + channel] = gated_delta_dot(state, values, query, keys);
    }
}

inline size_t integer_view_index(uint index, constant uint* args) {
    size_t offset = 0;
    for (uint axis = args[1]; axis > 0; --axis) {
        const uint width = args[2 * axis];
        offset += size_t(index % width) * args[2 * axis + 1];
        index /= width;
    }
    return offset;
}

kernel void equal_i32(
    device const int* input [[buffer(0)]],
    device uchar* output [[buffer(1)]],
    constant uint* args [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    output[index] = uchar(input[integer_view_index(index, args)] == as_type<int>(args[0]));
}

kernel void maximum_i32(
    device const int* input [[buffer(0)]],
    device int* output [[buffer(1)]],
    constant uint* args [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    output[index] = max(input[integer_view_index(index, args)], as_type<int>(args[0]));
}

kernel void widen_i32(
    device const int* input [[buffer(0)]],
    device long* output [[buffer(1)]],
    constant uint* args [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    output[index] = long(input[integer_view_index(index, args)]);
}

kernel void narrow_i64(device const long* input [[buffer(0)]],
                       device int* out [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    out[i] = int(input[i]);
}

kernel void rounded_operand_projection(
    device const float* input [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    uint2 index [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]])
{
    input += size_t(index.y) * width;
    weights += size_t(index.x) * width;
    WideFloat sum = {0.f, 0.f};
    for (uint i = 0; i < width; ++i) {
        sum = add_wide(sum, {input[i] * weights[i], 0.f});
    }
    output[size_t(index.y) * grid.x + index.x] = sum.high;
}

kernel void f32_depthwise_convolution(
    device const float* input [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint* args [[buffer(3)]],
    uint2 index [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]])
{
    const uint sequence = args[0];
    const uint length = args[1];
    const uint taps = args[2];
    const uint dilation = args[3];
    const uint separate_products = args[4];
    const size_t row = size_t(index.y / length) * sequence + index.y % length;
    input += row * grid.x + index.x;
    weights += size_t(index.x) * taps;
    float sum = 0.f;
    for (uint tap = 0; tap < taps; ++tap) {
        const float x = input[size_t(tap) * dilation * grid.x];
        sum = tap < separate_products ? sum + x * weights[tap] : fma(x, weights[tap], sum);
    }
    output[size_t(index.y) * grid.x + index.x] = sum;
}

kernel void f32_top_indices(
    device const float* scores [[buffer(0)]],
    device uint* output [[buffer(1)]],
    constant uint* args [[buffer(2)]],
    uint row [[thread_position_in_grid]])
{
    top_positions(scores + size_t(row) * args[0], output + size_t(row) * args[1], args[0], args[1]);
}

// Sort (descending FP32 key, ascending position) pairs in threadgroup
// memory. For a long row the lower half holds the best 512 seen so far.
// The upper half is sorted in reverse before the final bitonic merge.
kernel void f32_top_indices_tiled(
    device const float* scores [[buffer(0)]],
    device uint* output [[buffer(1)]],
    constant uint* args [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint2 dimensions [[threads_per_threadgroup]])
{
    const uint threads = dimensions.x;
    const uint width = args[0];
    const uint count = args[1];
    const uint size = width > 512 ? 1024 : 2 * threads;
    const uint pairs = size / 2;
    scores += size_t(group.y) * width;
    output += size_t(group.y) * count;
    threadgroup uint2 keys[1024];
    for (uint base = 0; ; base += pairs) {
        const uint fresh = base == 0 ? 0 : pairs;
        for (uint i = fresh + lane; i < size; i += threads) {
            uint id = base + i;
            keys[i] = id < width ? uint2(position_key(scores[id]), id) : uint2(0xffffffffu);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint span = 2; span <= size; span *= 2) {
            const uint first = span == size ? 0 : fresh / 2;
            for (uint step = span / 2; step; step /= 2) {
                for (uint pair = first + lane; pair < pairs; pair += threads) {
                    // Insert a zero bit at the comparison distance.
                    uint i = 2 * pair - (pair & (step - 1));
                    uint j = i + step;
                    uint2 a = keys[i], b = keys[j];
                    bool earlier = b.x < a.x || (b.x == a.x && b.y < a.y);
                    bool swap = earlier != ((i & span) != 0);
                    keys[i] = swap ? b : a;
                    keys[j] = swap ? a : b;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (width - base <= size) break;
    }
    for (uint i = lane; i < count; i += threads) output[i] = keys[i].y;
}
