#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
uint i = thread_position_in_grid.x;
uint rows = x_shape[2], columns = y_shape[VALUES ? 3 : 2];
uint row = (i / columns) % rows, col = i % columns;
uint head_row = (i / columns) / rows;
uint head = head_row % x_shape[1], batch = head_row / x_shape[1];
uint kv_head = head / (x_shape[1] / y_shape[1]);
auto left = x + batch*x_strides[0] + head*x_strides[1] + row*x_strides[2];
auto right = y + batch*y_strides[0] + kv_head*y_strides[1] + col*y_strides[VALUES ? 3 : 2];
auto product = [&](uint k, float sum) {
    return fma(left[k*x_strides[3]], right[k*y_strides[VALUES ? 2 : 3]], sum);
};

float acc = 0.0f;
uint width = x_shape[3];
// A wide matrix-vector product has sixteen accumulation chains. The
// leading column of each eight-column panel consumes the high half first.
if (!VALUES && DECODE && columns >= 32 && width % 32 == 0) {
    float4 lanes[4] = {0,0,0,0};
    uint swap = col % 8 == 0 ? 16 : 0;
    for (uint k = 0; k < width; k += 16) {
        #pragma unroll
        for (uint j = 0; j < 16; ++j)
            lanes[j/4][j%4] = product((k ^ swap) + j, lanes[j/4][j%4]);
    }
    float4 sum = (lanes[0]+lanes[2]) + (lanes[1]+lanes[3]);
    out[i] = (sum.x+sum.z) + (sum.y+sum.w);
    return;
}
// A transposed dot over a short panel uses independent accumulators.
// Keep the row remainder in the vector layout used for single queries.
if (!VALUES && width >= 128 && rows < 16 && (columns < 16 || DECODE) && width % 4 == 0) {
    bool vector = row >= rows / 2 * 2;
    if (vector || (rows < 6 && col < columns / 4 * 4)) {
        float4 lanes = 0;
        for (uint k = 0; k < width; k += 4) {
            for (uint j = 0; j < 4; ++j) {
                uint p = k + j;
                if (vector && k + 4 == width)
                    lanes[j] += left[p*x_strides[3]] * right[p*y_strides[3]];
                else lanes[j] = product(p, lanes[j]);
            }
        }
        out[i] = vector && col >= columns / 2 * 2
            ? (lanes.x + lanes.z) + (lanes.y + lanes.w)
            : (lanes.x + lanes.y) + (lanes.z + lanes.w);
        return;
    }
    if (rows >= 8 && col < columns / 8 * 8) {
        for (uint base = 0; base < width; base += 64) {
            float odd = 0;
            for (uint k = base; k < min(base + 64, width); k += 2) {
                acc = product(k, acc);
                odd = product(k+1, odd);
            }
            acc += odd;
        }
        out[i] = acc;
        return;
    }
}
for (uint k = 0; k < width; ++k) acc = product(k, acc);
out[i] = acc;
