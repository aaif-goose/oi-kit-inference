# Changelog

## Unreleased

Qwen4 tensor ranks are selected before binding checkpoint sources. This removes
`PreparedTarget::tensor_partition`, `PreparedPrediction::tensor_partition` and
`PreparedTensorPrediction`. For partitioned loads, attach any prediction head
to the `TargetPreparationPlan` with `with_prediction` or `with_prediction_source`,
then call `partition`, `select` and `bind`. The resulting `PreparedTargetPartition`
exposes `tensor_target()` and `prediction_partition()`.

## 0.6.0

Partitioned decoders support chunked text prefill. Processors identify when a draft can reuse the media prefix after edits to the final text. Qwen4 resumes plain text at the committed decoder position. Use runtime and codec 0.6 types for family plans and execution.

## 0.5.0

Shares MLA and expert execution across DeepSeek-V3/R1 and GLM-4.7-Flash. Replace `deepseek::v3` and `V3Args` with `deepseek::mla_moe` and `MlaMoeArgs`. Family plans use runtime 0.5.

## 0.4.0

Family execution and construction use runtime and codec 0.4. Update runtime and codec dependencies used alongside architecture plans and speculative execution traits.

## 0.3.0

Family construction uses the revised operator and planning contracts. Assistant admission supports architecture-declared committed target state.

## 0.2.0

Decision planning derives residency requirements from the requested workload. Memory estimates include selected parameter staging and Inkling 2 Mini routing. Public architecture APIs use core and runtime 0.2 types.

## 0.1.1

Model inspection borrows the cached prediction projection when checking embedded drafting capacity, avoiding a large clone on the loading stack. [#87](https://github.com/aaif-goose/oi-kit-inference/pull/87)
