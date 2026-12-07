# Changelog

## 0.4.0

Automatic server planning sizes the prompt cache from per-model memory headroom. Pass `--prompt-cache-bytes 268435456` to retain the previous 256 MiB ceiling. Speculative requests can reuse settled prefixes, and `serve --verbose` reports per-request generation statistics.

## 0.3.0

Automatic planning can select a compatible cached draft sidecar and budget it with the target. Pass --speculative-draft-tokens 0 to disable drafting. The openai-server feature adds a local chat completions server.

## 0.2.0

Generation chooses a random seed when `--seed` is omitted. Pass `--seed 0` to reproduce the previous default. Planning reports show per-pool loading and generation estimates.
