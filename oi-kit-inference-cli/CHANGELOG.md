# Changelog

## 0.5.1

The command line and server use the 0.6 inference and runtime libraries. Flags and defaults are unchanged.

## 0.5.0

The server admits workers against per-pool memory budgets. Completion requests default to 1,024 tokens and larger requests are rejected by default. Set `serve --max-completion-tokens` to change both the default and the ceiling.

## 0.4.0

Automatic server planning sizes the prompt cache from per-model memory headroom. Pass `--prompt-cache-bytes 268435456` to retain the previous 256 MiB ceiling. Speculative requests can reuse settled prefixes, and `serve --verbose` reports per-request generation statistics.

## 0.3.0

Automatic planning can select a compatible cached draft sidecar and budget it with the target. Pass --speculative-draft-tokens 0 to disable drafting. The openai-server feature adds a local chat completions server.

## 0.2.0

Generation chooses a random seed when `--seed` is omitted. Pass `--seed 0` to reproduce the previous default. Planning reports show per-pool loading and generation estimates.
