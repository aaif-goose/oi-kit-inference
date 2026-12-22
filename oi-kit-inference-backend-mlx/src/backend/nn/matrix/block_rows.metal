// Each lane owns an output, preserving the row-major FP32 FMA order.
// Share a decoded weight across four consecutive query positions.
uint x = thread_position_in_grid.x;
uint token = thread_position_in_grid.y * (LOOKUP ? 1 : 4);
uint row = LOOKUP ? min(uint(operand[token]), uint(ROWS - 1)) : x;
constexpr uint channels = (PACKET - 4) * 2;
size_t base = size_t(row) * (WIDTH / channels) * PACKET;
float sum[4] = {};
for (uint c = LOOKUP ? x : 0; c < WIDTH; c += LOOKUP ? WIDTH : 1) {
    size_t packet = base + (c / channels) * PACKET;
    uint q = (codes[packet + (c % channels) / 2] >> ((c & 1) * 4)) & 15;
    size_t meta = packet + PACKET - 4;
    ushort lo = ushort(codes[meta]) | (ushort(codes[meta + 1]) << 8);
    ushort hi = ushort(codes[meta + 2]) | (ushort(codes[meta + 3]) << 8);
    float w;
    if (PACKET == 12) {
        constexpr float fp4[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
        float scale = as_type<float>(uint(lo) | (uint(hi) << 16));
        w = ((q & 8) ? -fp4[q & 7] : fp4[q & 7]) * scale;
    } else {
        w = (float(q) + float(as_type<half>(hi))) * float(as_type<half>(lo));
    }
    // Round finite weights to BF16, ties to even, before FP32 arithmetic.
    uint bits = as_type<uint>(w);
    w = as_type<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
    size_t index = size_t(token) * WIDTH + c;
    if (LOOKUP) out[index] = w;
    else {
        for (uint t = 0; t < 4 && token + t < uint(operand_shape[0]); t++)
            sum[t] = fma(float(operand[index + t * WIDTH]), w, sum[t]);
    }
}
if (!LOOKUP) {
    for (uint t = 0; t < 4 && token + t < uint(operand_shape[0]); t++)
        out[size_t(token + t) * ROWS + row] = sum[t];
}
