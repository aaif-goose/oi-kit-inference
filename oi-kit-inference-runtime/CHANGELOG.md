# Changelog

## 0.6.0

Draft prefill retains settled causal and speculative prefixes and coordinates their reuse across ranks. Implementations of `AutoregressiveMechanisms` must use `Clone + 'static` logits. Use owned or reference-counted values for scores that outlive a request. For automatic prompt caching with `TextSessionDriver`, use `TextPromptFor<B>` as the prefill input.

`DriveControlledSpeculation` is no longer `Send` or `Sync`. Construct and run it on the same thread as the session.

## 0.5.0

Updates memory planning for attention and expert execution. Construction errors retain classified sources. Remove the backend error parameter from `PreparedExecutionError` and use core 0.4 contracts.

## 0.4.0

Speculative prefill can retain and restore settled target and draft prefixes. Implementations of `AutoregressiveMechanisms` must supply a `Clone + 'static` checkpoint. Store owned data or shared ownership in checkpoints that previously borrowed request state.

## 0.3.0

Execution and cache interfaces use the 0.3 core contracts. Prefix reuse supports bounded multi-entry storage and incremental prefill checkpoints.

## 0.2.0

Forecasts account for relative routing, periodic copies, and separate generation staging. Consumers constructing forecast inputs must populate the new fields. Component parameter geometry supports bounded decision workloads.
