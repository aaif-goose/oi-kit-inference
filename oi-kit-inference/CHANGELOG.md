# Changelog

## 0.5.0

Adds token sessions and per-pool memory admission forecasts. Match `LoadedModelLoadError::Load` and inspect the nested core 0.4 `ModelLoadError` for artifact, selection and backend failures.

## 0.4.0

Planned models can retain settled speculative prompt prefixes and report reused tokens in controlled and uninterrupted generation. Public inspection, planning and execution interfaces use architecture and runtime 0.4 types.

## 0.3.0

Public model, planning and execution APIs use the revised core contracts. Model loading supports shared prompt caches and retained artifact inspection.

## 0.2.0

The facade exposes workload-aware decision planning and reusable loaded decision models. Generation reads embedded GGUF sampling defaults when the generation sidecar is absent. Public planning and backend interfaces use the 0.2 contracts.

## 0.1.1

Text model loading uses less debug stack during plan selection. The MLX selection path runs on a 2 MiB worker in the subprocess regression test. [#87](https://github.com/aaif-goose/oi-kit-inference/pull/87)
