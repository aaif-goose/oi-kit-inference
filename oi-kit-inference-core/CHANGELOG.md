# Changelog

## 0.4.1

Adds optional session hooks for draft prefill, media prefix matching and export of settled speculative state. Existing implementations can use the defaults. An empty observation plan accepts a cached prompt whose remaining suffix is shorter than the full request.

## 0.4.0

Adds attention and expert workspace capabilities. Handle `ModelLoadError` from plan installation in place of `ExecutionPlanTargetLoadError` and use `GatedDeltaScanWorkspace` for scan sizing.

## 0.3.1

Speculative prefill and generation statistics report the number of prompt tokens restored from a settled prefix. Existing constructors and decomposition methods retain their signatures.

## 0.3.0

Planning, scheduling, and residency reports carry draft budgets, adaptive fallback, and copy accounting. Callers constructing these records must supply the new fields.

## 0.2.0

Planning reports expose separate loading and generation peaks for each memory pool. Migrate users of `execution_bytes` and `separate_host_bytes` to `execution` and `separate_host`. The core contracts also describe decision planning, gated-delta scan workspace and periodic state copies.

## 0.1.1

Model selection retains target preparation and external drafting payloads on the heap, reducing debug stack usage during loading. [#87](https://github.com/aaif-goose/oi-kit-inference/pull/87)
