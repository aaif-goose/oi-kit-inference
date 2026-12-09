#pragma once

#include "mlx/c/stream.h"
#include "mlx/c/vector.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Private one-use append. The caller must exclusively reserve an initialized
 * suffix outside all published views, including after failure. */

int _mlx_prefix_append_group(mlx_vector_array* result,
    mlx_vector_array bindings, const int* axes, const int* starts,
    size_t count, mlx_stream stream);

int mlx_record_fixed_shape_graph(
    void** result,
    mlx_vector_array inputs,
    mlx_vector_array outputs,
    mlx_stream stream,
    const char* const* kernel_names,
    size_t num_kernel_names,
    const int* dynamic_axes,
    const int* max_extents);

int mlx_apply_fixed_shape_graph(
    mlx_vector_array* output,
    bool* matched,
    const void* tape_ptr,
    mlx_vector_array inputs,
    mlx_stream stream);

size_t mlx_fixed_shape_graph_operations(const void* tape);

void mlx_free_fixed_shape_graph(void* tape);

bool mlx_prepared_metal_regions_available(void);

void mlx_prepared_metal_region_activity(
    uint64_t* encoded, uint64_t* scratch_bytes, uint64_t* join_deferrals);

int mlx_exact_row_mix_f32(
    mlx_array* result, mlx_array values, mlx_array queries, int query_count,
    float scale, mlx_stream host, mlx_stream output);

int mlx_exact_softcapped_silu_f32(
    mlx_array* result, mlx_array gate, mlx_array up, float gate_cap,
    float up_cap, mlx_stream host);

int mlx_unmasked_attention_f32(
    mlx_array* result, mlx_array queries, mlx_array keys, mlx_array values,
    float scale, mlx_stream host, mlx_stream output);

int mlx_scalar_erf_gelu_f32(
    mlx_array* result, mlx_array input, mlx_stream host, mlx_stream output);

#ifdef __cplusplus
}
#endif
