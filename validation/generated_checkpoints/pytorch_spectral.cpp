// Bind PyTorch's non-MKL CPU operators for the pinned Linux wheel.
// The caller supplies contiguous FP32 frames and complex64 output.
#define POCKETFFT_NO_MULTITHREADING
#include <pocketfft_hdronly.h>
#include <algorithm>
#include <cstring>

using Float8 = float __attribute__((vector_size(32)));
extern "C" Float8 Sleef_cosf8_u35avx2(Float8);

extern "C" void cosine(float* data, size_t count) {
    for (size_t i = 0; i < count; i += 8) {
        Float8 v = {};
        const auto bytes = std::min<size_t>(8, count - i) * sizeof(float);
        std::memcpy(&v, data + i, bytes);
        v = Sleef_cosf8_u35avx2(v);
        std::memcpy(data + i, &v, bytes);
    }
}

extern "C" int rfft(size_t rows, size_t width, const float* input, std::complex<float>* output) {
    // aten/src/ATen/native/mkl/SpectralOps.cpp, _fft_r2c_mkl, one
    // unnormalized, one-sided transform per contiguous real frame.
    using stride = pocketfft::stride_t::value_type;
    constexpr stride src = sizeof(float);
    constexpr stride dst = sizeof(std::complex<float>);
    try {
        pocketfft::r2c<float>(
            {rows, width}, {stride(width) * src, src}, {stride(width / 2 + 1) * dst, dst},
            pocketfft::shape_t{1}, true, input, output, 1.0f);
        return 0;
    } catch (...) {
        return -1;
    }
}
