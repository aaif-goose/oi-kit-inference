// One group of 256 lanes scans one nonempty row. Keys use the bit order
// of finite FP32 scores, including subnormals on flush-to-zero hardware.
// IDs beyond the signed row extent encode empty and invalid rows, plus
// a sticky Metal routing failure when the selector supplies one.
#ifdef __CUDACC__
extern "C" __global__ void f32_greedy(const float* x, uint* ids, unsigned rows,
    unsigned width, unsigned stride, unsigned a, unsigned b, unsigned c, unsigned d) {
    const uint row = blockIdx.x;
    const uint lane = threadIdx.x;
    __shared__ uint keys[256], indices[256];
#define GREEDY_BARRIER __syncthreads()
#else
kernel void f32_greedy(device const float* x, device const int* status,
                       device uint* ids, constant uint* args,
                       uint2 index [[thread_position_in_grid]]) {
    const uint row = index.y;
    const uint lane = index.x;
    const uint width = args[0];
    threadgroup uint keys[256], indices[256];
#define GREEDY_BARRIER threadgroup_barrier(mem_flags::mem_threadgroup)
#endif
    x += size_t(row) * width;
    uint key = ~0u;
    uint token = ~0u;
    for (uint i = lane; i < width; i += 256) {
        const float value = x[i];
        const uint bits = ROUTE_BITS(value);
        if (bits == 0xff800000u) continue;
        if ((bits & 0x7fffffffu) >= 0x7f800000u) {
            key = 0;
            token = ~1u;
            break;
        }
        const uint candidate = route_key(value);
        if (candidate < key) {
            key = candidate;
            token = i;
        }
    }
    keys[lane] = key;
    indices[lane] = token;
    for (uint n = 128; n; n >>= 1) {
        GREEDY_BARRIER;
        if (lane < n) {
            const uint other = keys[lane + n];
            const uint id = indices[lane + n];
            if (other < key || (other == key && id < token)) {
                keys[lane] = key = other;
                indices[lane] = token = id;
            }
        }
    }
    if (lane == 0) {
#ifndef __CUDACC__
        if (args[1] && status[0] != 0) token = ~2u;
#endif
        ids[row] = token;
    }
}
#undef GREEDY_BARRIER
