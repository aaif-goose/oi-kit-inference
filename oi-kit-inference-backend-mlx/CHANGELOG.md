# Changelog

## 0.4.1

Metal reuses BF16 attention pipelines across query and cache lengths and reads strided cache views during single-token decode. The backend requires core 0.4.1.

## 0.4.0

Implements revised attention, routing and checkpoint contracts. Use SafeMLX 0.6 for native values and core 0.4 and nn 0.3 for backend traits.

## 0.3.0

Implements the revised core and neural backend contracts with SafeMLX 0.5. Metal prefill reuses quantized weight tiles and retained attention data.

## 0.2.0

The MLX backend implements the 0.2 core planning contracts and reports gated-delta scan workspace and decision host capacity.
