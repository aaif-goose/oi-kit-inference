# Changelog

## 0.4.0

Raw MLX bindings change distributed queries, compilation caches and reductions. Use `mlx_distributed_group_get_rank` and `mlx_distributed_group_get_size` with output pointers, pass the compile cache explicitly and use the axis-specific cumulative functions for axis reductions.

## 0.3.1

Adds raw bindings for classified errors, exact Metal array storage, unmasked attention, and scalar GELU.
