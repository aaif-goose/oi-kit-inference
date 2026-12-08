#include "mlx/c/cpu_rows.h"
#include "mlx/c/error.h"
#include "mlx/c/private/mlx.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

#include <cstring>
#include <limits>
#include <memory>

namespace {
using namespace mlx::core;

class CpuRows final : public UnaryPrimitive {
 public:
  CpuRows(Stream stream, std::shared_ptr<void> context, mlx_cpu_row_fn apply)
      : UnaryPrimitive(stream), context_(std::move(context)), apply_(apply) {}

  const char* name() const override { return "CpuRows"; }

  void eval_cpu(const std::vector<array>& inputs, array& out) override {
    out.set_data(allocator::malloc(out.nbytes()));
    if (out.size() == 0) return;
    auto& encoder = cpu::get_command_encoder(stream());
    encoder.set_input_array(inputs.front());
    encoder.set_output_array(out);
    encoder.dispatch([input = array::unsafe_weak_copy(inputs.front()),
                      output = array::unsafe_weak_copy(out),
                      context = context_, apply = apply_]() mutable {
      const auto width = size_t(input.shape(1));
      const auto columns = size_t(output.shape(1));
      const auto* src = input.data<float>();
      auto* dst = output.data<uint8_t>();
      std::memset(dst, 0, output.nbytes());
      for (int i = 0; i < input.shape(0); ++i) {
        size_t length = 0;
        if (const char* error = apply(context.get(), src, width, dst, columns, &length)) {
          throw std::runtime_error(std::string(error, length));
        }
        src += width;
        dst += columns * output.itemsize();
      }
    });
  }

  void eval_gpu(const std::vector<array>&, array&) override {
    throw std::invalid_argument("CpuRows requires a CPU stream");
  }

 private:
  std::shared_ptr<void> context_;
  mlx_cpu_row_fn apply_;
};
}

extern "C" int mlx_map_cpu_rows(mlx_array* result, mlx_array input, int output_width,
    mlx_dtype dtype, mlx_stream stream, void* context, mlx_cpu_row_fn apply,
    void (*release)(void*)) {
  try {
    std::shared_ptr<void> owner(context, release);
    const auto& x = mlx_array_get_(input);
    const auto s = mlx_stream_get_(stream);
    if (s.device.type != Device::cpu || x.ndim() != 2 || x.dtype() != float32 ||
        x.shape(1) <= 0 || output_width <= 0 || !apply) {
      throw std::invalid_argument("CpuRows requires F32 matrix input, positive widths and a CPU stream");
    }
    if (static_cast<unsigned>(dtype) > MLX_COMPLEX64) {
      throw std::invalid_argument("invalid CpuRows output dtype");
    }
    const auto type = mlx_dtype_to_cpp(dtype);
    constexpr size_t limit = std::numeric_limits<ptrdiff_t>::max();
    const auto rows = size_t(x.shape(0));
    if (rows > limit / sizeof(float) / x.shape(1) ||
        rows > limit / type.size() / output_width) {
      throw std::overflow_error("CpuRows matrix size overflow");
    }
    mlx_array_set_(*result, array({x.shape(0), output_width}, type,
        std::make_shared<CpuRows>(s, std::move(owner), apply), {contiguous(x, false, s)}));
    return 0;
  } catch (const std::exception& e) {
    mlx_error("%s", e.what());
    return 1;
  }
}
