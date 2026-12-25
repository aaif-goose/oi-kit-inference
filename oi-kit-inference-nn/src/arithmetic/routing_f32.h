// FP32 row operations shared by accelerator selectors. A subnormal is stored
// as its binary32 payload. Arithmetic near zero works in units of 2^-149,
// so devices that flush floating operands still round at the FP32 boundaries.
#ifdef __CUDACC__
#define ROUTE_FREXP(x, e) frexpf(x, &e)
#define ROUTE_BITS(x) __float_as_uint(x)
#define ROUTE_FLOAT(x) __uint_as_float(x)
#define ROUTE_DIV(x, y) __fdiv_rn(x, y)
#else
#define ROUTE_FREXP(x, e) frexp(x, e)
#define ROUTE_BITS(x) as_type<uint>(x)
#define ROUTE_FLOAT(x) as_type<float>(x)
#define ROUTE_DIV(x, y) metal::precise::divide(x, y)
#endif

// Round the binary32 representation to BF16, including subnormal results.
ROUTE_INLINE unsigned short route_bf16(float value) {
    uint bits = ROUTE_BITS(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return (bits >> 16) | 0x40u;
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

ROUTE_INLINE float route_pack(float value, int shift, float residual = 0.f) {
    if (value == 0.f || !isfinite(value)) return value;
    int e;
    float m = ROUTE_FREXP(value, e);
    e += shift;
    if (e >= -125) return ldexp(m, e);
    if (e < -149) return copysign(0.f, m);
    float units = ldexp(fabs(m), e + 149);
    float lower = floor(units);
    // A rounded mantissa can land exactly halfway in subnormal units. Its
    // FMA residual distinguishes the two sides before the final rounding.
    float direction = value < 0.f ? -residual : residual;
    uint bits = units - lower == 0.5f && direction != 0.f
        ? uint(lower) + uint(direction > 0.f) : uint(rint(units));
    return ROUTE_FLOAT(bits | (ROUTE_BITS(m) & 0x80000000u));
}

ROUTE_INLINE bool route_tiny(float x) { return (ROUTE_BITS(x) & 0x7fffffffu) < 0x00800000u; }

// Scaling by 2^32 maps every nonzero subnormal into the normal range.
ROUTE_INLINE float route_widen(float x) {
    uint bits = ROUTE_BITS(x);
    uint mag = bits & 0x7fffffffu;
    if (mag >= 0x00800000u) return x * 0x1p32f;
    float wide = float(mag) * 0x1p-117f;
    return bits >> 31 ? -wide : wide;
}

ROUTE_INLINE float route_add(float a, float b) {
    // At larger magnitudes a subnormal operand cannot affect the rounded sum.
    if ((ROUTE_BITS(a) & 0x7fffffffu) < 0x0d800000u &&
        (ROUTE_BITS(b) & 0x7fffffffu) < 0x0d800000u)
        return route_pack(route_widen(a) + route_widen(b), -32);
    return a + b;
}

ROUTE_INLINE float route_product(float a, float b, bool divide) {
    float ordinary = divide ? ROUTE_DIV(a, b) : a * b;
    if (!route_tiny(a) && !route_tiny(b) && !route_tiny(ordinary)) return ordinary;
    int ae = 0, be = 0;
    float am = ROUTE_FREXP(route_tiny(a) ? route_widen(a) : a, ae);
    float bm = ROUTE_FREXP(route_tiny(b) ? route_widen(b) : b, be);
    if (route_tiny(a)) ae -= 32;
    if (route_tiny(b)) be -= 32;
    if (divide) {
        float quotient = ROUTE_DIV(am, bm);
        float remainder = fma(-quotient, bm, am);
        return route_pack(quotient, ae - be, bm < 0.f ? -remainder : remainder);
    }
    float product = am * bm;
    return route_pack(product, ae + be, fma(am, bm, -product));
}

ROUTE_INLINE float route_exp(float centered) {
    if (centered < -104.f) return 0.f;
    if (centered >= -87.f || !isfinite(centered)) return stable_exp_f32(centered);
    int q = int(rint(centered * 1.44269504088896340736f));
    return route_pack(stable_exp_mantissa(centered, q), q);
}

ROUTE_INLINE float route_lane_sum(float a, float b, float c, float d, int width) {
    return width < 4 ? (a + b) + c : (a + c) + (b + d);
}

template <typename Input, typename Output>
ROUTE_INLINE void route_softmax(Input x, Output out, int width) {
    float peak = -INFINITY;
    for (int i = 0; i < width; ++i) peak = fmax(peak, float(x[i]));
    float sums[4] = {};
    for (int i = 0; i < width; ++i) {
        float e = route_exp(float(x[i]) - peak);
        out[i] = e;
        sums[i % 4] += e;
    }
    float inv = ROUTE_DIV(1.f, route_lane_sum(sums[0], sums[1], sums[2], sums[3], width));
    for (int i = 0; i < width; ++i) out[i] = route_product(out[i], inv, false);
}

// Ascending integer keys order all finite scores from largest to smallest.
ROUTE_INLINE uint route_key(float value) {
    uint bits = ROUTE_BITS(value);
    if ((bits << 1) == 0) bits = 0;
    return bits >> 31 ? bits : ~(bits ^ 0x80000000u);
}

template <typename Scores, typename Mask>
struct RouteKeys {
    Scores scores;
    Mask mask;
    int partition_width;
    ROUTE_INLINE uint operator[](uint i) const {
        return partition_width && !mask[i / partition_width]
            ? route_key(-INFINITY) : route_key(scores[i]);
    }
};

template <typename Scores, typename Ids>
ROUTE_INLINE void route_rank(Scores scores, Ids ids, int width, int count,
                            int partitions, int selected, bool ranked) {
    auto mask = ids + width;
    int group_width = width / partitions;
    if (partitions != selected) {
        auto sums = mask + partitions;
        for (int g = 0; g < partitions; ++g) {
            float a = -INFINITY, b = -INFINITY;
            for (int j = 0; j < group_width; ++j) {
                float v = scores[g * group_width + j];
                if (route_key(v) < route_key(a)) { b = a; a = v; }
                else if (route_key(v) < route_key(b)) b = v;
            }
            sums[g] = route_key(group_width == 1 ? a : route_add(a, b));
        }
        for (int g = 0; g < partitions; ++g) {
            int before = 0;
            for (int j = 0; j < partitions; ++j)
                before += sums[j] < sums[g] || (sums[j] == sums[g] && j < g);
            mask[g] = before < selected;
        }
    }
    RouteKeys<Scores, Ids> keys{scores, mask, partitions == selected ? 0 : group_width};
    for (int i = 0; i < width; ++i) ids[i] = i;
    route_partition(keys, ids, count - 1, width);
    if (ranked) {
        for (int i = 1; i < count; ++i) {
            uint id = ids[i];
            int j = i;
            while (j && keys[id] < keys[ids[j-1]]) { ids[j] = ids[j-1]; --j; }
            ids[j] = id;
        }
    }
}

// A partitioned four-score row is normalized in selection order, distinct
// from the four interleaved chains of the full softmax reduction.
ROUTE_INLINE float route_selected_sum(float a, float b, float c, float d, int count, bool partition) {
    if (count < 4) return route_add(route_add(a, b), c);
    if (partition && count == 4) return route_add(route_add(route_add(a, b), c), d);
    return route_add(route_add(a, c), route_add(b, d));
}

template <typename Scores, typename Output>
ROUTE_INLINE void route_weights(Scores scores, Output weights, int count,
                               bool normalize, float epsilon, float scale, bool partition = false) {
    float denominator = 1.f;
    if (normalize) {
        float sums[4] = {};
        for (int i = 0; i < count; ++i) sums[i%4] = route_add(sums[i%4], scores[i]);
        float sum = route_selected_sum(sums[0], sums[1], sums[2], sums[3], count, partition);
        denominator = route_add(sum, epsilon);
    }
    for (int i = 0; i < count; ++i) {
        float v = normalize ? route_product(scores[i], denominator, true) : scores[i];
        weights[i] = scale == 1.f ? v : route_product(v, scale, false);
    }
}
