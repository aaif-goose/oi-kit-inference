# Changelog

## 0.3.0

Automatic planning can select a compatible cached draft sidecar and budget it with the target. Pass --speculative-draft-tokens 0 to disable drafting. The openai-server feature adds a local chat completions server.

## 0.2.0

Generation chooses a random seed when `--seed` is omitted. Pass `--seed 0` to reproduce the previous default. Planning reports show per-pool loading and generation estimates.
