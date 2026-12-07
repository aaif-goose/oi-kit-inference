uint tile = threadgroup_position_in_grid.z;
uint column = threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup;
if (tile >= uint(tiles[0]) || column >= OUT_DIM) return;
uint lane = thread_index_in_simdgroup;
device const int* descriptor = tiles + 3 * (tile + 1);
int expert = descriptor[0];
uint first = uint(descriptor[1]), count = uint(descriptor[2]);
float acc[TILE_ROWS] = {};
if (expert >= 0) {
    size_t matrix_row = size_t(expert) * PHYSICAL_ROWS + ROW_START + column;
    device const uchar* packed = weight + matrix_row * ROW_BYTES;
    size_t offsets[TILE_ROWS];
    for (uint r = 0; r < TILE_ROWS; ++r) {
        uint row = first + min(r, count - 1);
        uint source = INDEXED ? min(uint(row_ids[row]), uint(input_shape[0]) - 1) : row;
        offsets[r] = size_t(source) * IN_DIM;
    }
    for (uint col = lane; col < IN_DIM; col += 32) {
        float w = iq_value(packed, 0, col);
        for (uint r = 0; r < TILE_ROWS; ++r) {
            acc[r] += float(input[offsets[r] + col]) * w;
        }
    }
}
for (uint r = 0; r < count; ++r) {
    float result = simd_sum(acc[r]);
    if (lane == 0) {
        if (INDEXED && uint(row_ids[first + r]) >= uint(input_shape[0])) result = 0.0f;
        out[size_t(first + r) * OUT_DIM + column] = T(result);
    }
}
