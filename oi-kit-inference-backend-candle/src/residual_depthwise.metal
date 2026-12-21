// Each thread filters one channel. The last row also publishes that channel's
// replacement history, including any prefix retained from a short block.
kernel void residual_depthwise(
    device const float* input [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device const float* history [[buffer(2)]],
    device const float* offsets [[buffer(3)]],
    device float* output [[buffer(4)]],
    device float* next [[buffer(5)]],
    constant uint* args [[buffer(6)]],
    uint i [[thread_position_in_grid]])
{
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    const uint rows = args[0], channels = args[1], taps = args[2], groups = args[3];
    const uint mode = args[4], tail = taps - 1;
    const uint channel = i % channels, row = (i / channels) % rows;
    const size_t batch = (i / channels) / rows;
    const size_t h = batch * tail * channels + channel;
    const size_t x = batch * rows * channels + channel;
    const size_t w = size_t(channel) * taps;
    const auto signal = [&](uint position) {
        if (position < tail)
            return args[5] ? history[h + size_t(position) * channels] : 0.0f;
        return input[x + size_t(position - tail) * channels];
    };
    float sum = 0.0f;
    if (mode != 1) {
        for (uint tap = 0; tap < taps; ++tap)
            sum += signal(row + tap) * weights[w + tap];
    }
    if (mode != 0) {
        // Offsets are newest first. AddProducts accumulates after the static sum.
        const size_t base = ((batch * rows + row) * groups + channel / (channels / groups)) * taps;
        for (uint lag = 0; lag < taps; ++lag) {
            const uint tap = tail - lag;
            float gain = offsets[base + lag];
            if (mode == 1) gain += weights[w + tap];
            const float term = signal(row + tap) * gain;
            sum = mode == 1 && lag == 0 ? term : sum + term;
        }
    }
    const float residual = input[i] + sum, scale = as_type<float>(args[6]);
    output[i] = args[7] ? metal::precise::divide(residual, scale) : residual * scale;
    if (row + 1 == rows) {
        for (uint tap = 0; tap < tail; ++tap)
            next[h + size_t(tap) * channels] = signal(rows + tap);
    }
}
