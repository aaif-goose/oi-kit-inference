inline float softmax_mass(float4 values) {
    return (values.x + values.y) + (values.z + values.w);
}
inline void add_softmax_mass(float mass, thread float& high, thread float& low) {
    float sum = high + mass;
    float split = sum - high;
    float error = (high - (sum - split)) + (mass - split) + low;
    high = sum + error;
    low = error - (high - sum);
}
inline float softmax_inverse(float high, float low) {
    float quotient = metal::precise::divide(1.0f, high);
    float error = fma(-quotient, high, 1.0f) - quotient * low;
    return quotient + metal::precise::divide(error, high);
}
