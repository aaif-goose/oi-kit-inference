#ifndef MLX_CPU_ROWS_H
#define MLX_CPU_ROWS_H

#include "mlx/c/array.h"
#include "mlx/c/stream.h"

#ifdef __cplusplus
extern "C" {
#endif

/* A callback receives one contiguous F32 row and an independent zeroed output
 * row of the declared dtype. Return NULL on success or static UTF-8 error bytes
 * with their length. */
typedef const char* (*mlx_cpu_row_fn)(
    const void* context, const float* input, size_t width,
    void* output, size_t output_width, size_t* error_len);

/* Takes ownership of context on entry, including when construction fails.
 * The primitive and any queued CPU work share its lifetime. Both callbacks
 * must be nonnull. */
int mlx_map_cpu_rows(mlx_array* result, mlx_array input, int output_width,
    mlx_dtype dtype, mlx_stream stream, void* context, mlx_cpu_row_fn apply,
    void (*release)(void*));

#ifdef __cplusplus
}
#endif
#endif
