# Changelog

## 0.4.1

The Candle backend now requires core 0.4.1. Existing backend implementations and callers need no API changes.

## 0.4.0

Implements multi-pass attention and CUDA routing with the revised neural and core traits. Use nn 0.3 and core 0.4 when supplying operator and execution plans.

## 0.3.0

Implements the revised core and neural backend contracts and updates GGUF projection and attention reductions on AVX2 CPUs.

## 0.2.0

The Candle backend implements the 0.2 core contracts and supplies decision planning capacity facts.
