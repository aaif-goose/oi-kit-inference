uint channel = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
uint frame = 0;
if constexpr (!UNIFORM) {
    uint end = geometry_shape[0];
    while (end - frame > 1) {
        uint mid = frame + (end - frame) / 2;
        if (row < uint(geometry[size_t(mid) * 3 + 2])) end = mid;
        else frame = mid;
    }
}
auto descriptor = geometry + size_t(frame) * 3;
uint width = descriptor[0], height = descriptor[1];
// Tiles and the patches within each tile are both in raster order.
uint local_row = UNIFORM ? row % (width * height) : row - uint(descriptor[2]);
uint tile_index = local_row / (TILE * TILE);
uint tiles_per_row = width / TILE;
int y = int(tile_index / tiles_per_row * TILE + local_row / TILE % TILE);
int x = int(tile_index % tiles_per_row * TILE + local_row % TILE);
size_t frame_start = row - local_row;
size_t weight_base = channel * weight_strides[0];
size_t channel_offset = channel * projected_strides[1];
size_t gate_stride = size_t(threads_per_grid.x) * projected_strides[1];
float sum = 0.0f;
#pragma clang loop unroll(full)
for (int ky = 0; ky < 3; ++ky) {
    #pragma clang loop unroll(full)
    for (int kx = 0; kx < 3; ++kx) {
        uint yy = uint(y + (ky - 1)), xx = uint(x + (kx - 1));
        float value = 0.0f;
        if (yy < height && xx < width) {
            uint tile_index_in_frame = yy / TILE * tiles_per_row + xx / TILE;
            uint patch = (tile_index_in_frame * TILE + yy % TILE) * TILE + xx % TILE;
            size_t base = (frame_start + patch) * projected_strides[0] + channel_offset;
            // The input gate rounds before the FP32 convolution.
            value = float(T(float(projected[base]) * float(projected[base + 2 * gate_stride])));
        }
        size_t tap = weight_base + ky * weight_strides[1] + kx * weight_strides[2];
        sum = metal::fma(value, float(weight[tap]), sum);
    }
}
// Round the convolution result before applying the output gate.
float gate = float(projected[size_t(row) * projected_strides[0] + channel_offset + gate_stride]);
output[size_t(row) * threads_per_grid.x + channel] = T(gate * float(T(sum)));
