# ROCm acceptance

The ROCm backend (`oi-kit-inference-backend-rocm`) is validated against the
Candle CPU backend: both load the same checkpoint through the facade's
planned loading, run the same token sequence, and their greedy tokens and
complete score rows are compared. Candle CPU is itself accepted against
independent references in [Candle CPU and Metal acceptance](candle-cpu-validation.md),
which pins the SmolLM2 and Qwen3 artifacts used here.

Every result below was measured with the code of the commit that adds
this document (the chunk-boundary results with the commit that adds
their test), on two AMD Radeon AI PRO R9700 cards (gfx1201, wavefront
size 32) under Linux 7.3.4 (Debian's 7.3.4-1~bpo13+1 source and
configuration, built with `CONFIG_HSA_AMD_P2P` enabled), once with each
of the ROCm SDK releases 10.2.0 and 7.14.0. Both cards are the same
model, so the device independence the backend README claims for its own
kernels follows from their construction and is not measured on a second
architecture.

## Checkpoints

| Checkpoint | Source and revision | File | SHA-256 |
| --- | --- | --- | --- |
| SmolLM2-135M-Instruct BF16 | `HuggingFaceTB/SmolLM2-135M-Instruct` `12fd25f77366fa6b3b4b768ec3050bf629380bac` | `model.safetensors` | `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c` |
| SmolLM2-135M-Instruct F32 | the BF16 checkpoint with every BF16 tensor widened exactly to F32 and `torch_dtype` set to `float32` | `model.safetensors` | `17744516b485acc871c038f3f0f79c105fa6062f8eb4cf72f6f368d6b54d6f20` |
| SmolLM2-135M-Instruct Q8_0 | `bartowski/SmolLM2-135M-Instruct-GGUF` `9a7c2ed64ce7d8d00f566e812975521e17b2909d` | `SmolLM2-135M-Instruct-Q8_0.gguf` | `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83` |
| SmolLM2-135M-Instruct Q4_K_M | `bartowski/SmolLM2-135M-Instruct-GGUF` `c6f2d396a5faa22c9722908d47e8da81a5d8cebc` | `SmolLM2-135M-Instruct-Q4_K_M.gguf` | `2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d` |
| Qwen3-0.6B Q4_K_M | `bartowski/Qwen_Qwen3-0.6B-GGUF` `7bcae0bc7b0606f1e948f8cdb31b98a2c10635db` | `Qwen_Qwen3-0.6B-Q4_K_M.gguf` | `9acfc1e001311f34b4252001b626f2e466d592a42065f66571bff3790d4e1b14` |
| MiniCPM5-1B BF16 | `openbmb/MiniCPM5-1B` `ac83f813ba7da263c51a9f3ec37c2072597e54af` | `model-00000-of-00001.safetensors` | `7ab8fd86563125929be78aeec8cb3969c7ed2ead3be1ab9d3ec0a9fa69c8660d` |
| MiniCPM5-1B F32 | widened exactly as for SmolLM2 | `model.safetensors` | `f592c54eef27d135c03e3ba369b11eb3f1e16cd5c3ffecd68ccf80f4672d7ac5` |

The SmolLM2 prompts are the chat-templated user messages "What is the
capital of France?" (37 tokens) and "Write one short sentence about the
ocean." (38 tokens), with the IDs given in the Candle document; the Qwen3
prompts are its chat-templated "What is the capital of France?" (15
tokens) and "Write one short sentence about the ocean." with an empty
thinking block (20 tokens). MiniCPM5-1B is given a 30-token plain-text
passage without a template:
`608,4894,304,6918,357,8181,555,861,9114,376,285,9205,94115,316,357,2837,374,836,44283,516,836,3301,316,285,21901,5973,374,285,1782,5744`.

## Criteria

Limits are declared per class of model file before measuring and are not
fitted to measured values afterwards; a measured value beyond its limit is
a failed criterion and is reported as such. Greedy tokens and argmax
agreement are reported, not gated: two computations within any limit can
still pick different winners where the two best scores are within the
limit of each other.

Two comparisons are made. Against Candle CPU, `model.logits` is captured as
a full tensor at every prefill position and after every cached decode
input of a greedy controlled generation on both backends, and the rows are
compared position by position:

| Class | Declared per-row limit against Candle | Result |
| --- | --- | --- |
| F32 SafeTensors | maximum absolute difference `5e-4` (the repository's F32 tolerance) | met |
| BF16 SafeTensors | relative L2 `0.02`, cosine `0.999`, top-five overlap 4 (the repository's BF16 limits) | not met: 14 to 26 of 30 to 40 rows |
| Packed GGUF | none: the two backends run different arithmetics (below) | reported only |

Within ROCm, the same prefix is scored through different prompt chunkings
on one card with one SDK; F32 and packed GGUF files are gated on declared
limits, BF16 files are measured and reported without a bound. Limits and
results are in [Chunk boundaries](#chunk-boundaries).

## Greedy tokens

The ten greedy cases of the Candle document (SmolLM2 BF16, F32, Q8_0 and
Q4_K_M with the France and ocean prompts, Qwen3-0.6B Q4_K_M with both of
its prompts; four tokens each) produce Candle's IDs on both cards with
both SDKs, 10 of 10 on each of the four combinations, for example
`[504, 3575, 282, 4649]` and `[504, 5065, 314, 253]` for SmolLM2 and
`[151667, 198, 32313, 11]` and `[785, 17951, 374, 264]` for Qwen3. The
score runs below also generate Candle's tokens.

## Score rows

Each row holds for both cards: the two cards produced bit-identical
score dumps for every checkpoint and SDK.

| Checkpoint | SDK | Rows | Max abs | Max rel L2 | Mean rel L2 | Min cosine | Min top-5 | Argmax equal | Rows within limits | Tokens equal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| SmolLM2-135M BF16 | 10.2.0 | 40 | 1.09 | 0.174 | 0.0318 | 0.985874 | 4 | 38/40 | 14/40 | yes |
| SmolLM2-135M BF16 | 7.14.0 | 40 | 1.27 | 0.0728 | 0.0288 | 0.997795 | 4 | 37/40 | 14/40 | yes |
| SmolLM2-135M F32 | 10.2.0 | 40 | 0.000147 | 1.30e-05 | 3.70e-06 | 1.000000 | 5 | 40/40 | 40/40 | yes |
| SmolLM2-135M F32 | 7.14.0 | 40 | 0.000132 | 8.59e-06 | 2.50e-06 | 1.000000 | 5 | 40/40 | 40/40 | yes |
| SmolLM2-135M Q8_0 | 10.2.0 | 40 | 3.65 | 0.301 | 0.0514 | 0.956648 | 4 | 39/40 | 4/40 | yes |
| SmolLM2-135M Q8_0 | 7.14.0 | 40 | 3.65 | 0.301 | 0.0514 | 0.956651 | 4 | 39/40 | 4/40 | yes |
| SmolLM2-135M Q4_K_M | 10.2.0 | 40 | 2.01 | 0.153 | 0.0551 | 0.988974 | 3 | 37/40 | 3/40 | yes |
| SmolLM2-135M Q4_K_M | 7.14.0 | 40 | 2.01 | 0.153 | 0.0551 | 0.988973 | 3 | 37/40 | 3/40 | yes |
| Qwen3-0.6B Q4_K_M | 10.2.0 | 18 | 2.64 | 0.171 | 0.0891 | 0.986039 | 4 | 17/18 | 0/18 | yes |
| Qwen3-0.6B Q4_K_M | 7.14.0 | 18 | 2.64 | 0.171 | 0.0891 | 0.986039 | 4 | 17/18 | 0/18 | yes |
| MiniCPM5-1B BF16 | 10.2.0 | 30 | 0.391 | 0.0337 | 0.0152 | 0.999473 | 4 | 30/30 | 24/30 | yes |
| MiniCPM5-1B BF16 | 7.14.0 | 30 | 0.414 | 0.0354 | 0.0142 | 0.999427 | 4 | 29/30 | 26/30 | yes |
| MiniCPM5-1B F32 | 10.2.0 | 30 | 8.61e-05 | 7.25e-06 | 2.54e-06 | 1.000000 | 5 | 30/30 | 30/30 | yes |
| MiniCPM5-1B F32 | 7.14.0 | 30 | 0.000122 | 1.09e-05 | 3.33e-06 | 1.000000 | 5 | 30/30 | 30/30 | yes |

F32 checkpoints meet the `5e-4` tolerance with every row and every argmax
equal. BF16 checkpoints do not meet the fixed BF16 limits against Candle's
BF16 run: BF16 rounds after every operation, so any two summation orders
drift apart with depth, and Candle's BF16 run does not meet them against
the F32 model either (next section). GGUF checkpoints differ from Candle
by more than summation order: Candle CPU multiplies Q8_0, Q5_0, Q4_K, Q5_K
and Q6_K blocks with activations first quantized to 8-bit blocks, as
llama.cpp does (on x86-64 with AVX2 the Q4_K and Q6_K products also sum
in llama.cpp's order), while ROCm multiplies the F32 activations with the
exactly decoded weights. Their rows are therefore reported without a
limit; their greedy tokens are equal.

## BF16 against the widened F32 model

Three limits derived from Candle's own BF16 error against the exactly
widened F32 model were proposed for BF16 after the fixed limits above had
been measured, and are therefore reported, not gated: per layer, ROCm's
relative error against the F32 model at most 1.1 times Candle's; the mean
score-row error at most 1.5 times Candle's; the argmax equal to the F32
model's wherever its margin between the two best scores exceeds two BF16
steps. Score rows of the BF16 checkpoint on ROCm and on Candle, each
against Candle's run of the exactly widened F32 checkpoint on the same
token sequence:

| Model | SDK | Rows | Candle BF16 mean rel L2 | ROCm BF16 mean rel L2 | Ratio | Rows with F32 margin above two BF16 steps | ROCm argmax equal there |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M | 10.2.0 | 40 | 0.0272 | 0.0353 | 1.30 | 34 | 34/34 |
| SmolLM2-135M | 7.14.0 | 40 | 0.0272 | 0.0312 | 1.15 | 34 | 34/34 |
| MiniCPM5-1B | 10.2.0 | 30 | 0.0124 | 0.0122 | 0.99 | 28 | 28/28 |
| MiniCPM5-1B | 7.14.0 | 30 | 0.0124 | 0.0114 | 0.92 | 28 | 28/28 |

Relative error of every decoder layer's output (the residual stream after
the feed-forward block) over the prefill, ROCm BF16 and Candle BF16 each
against Candle F32, as the ratio ROCm / Candle; the last column gives the
largest ratio over all captured points (attention and feed-forward
inputs, outputs and residuals):

| Model | SDK | Layers | Largest layer-output ratio | Mean layer-output ratio | Largest ratio at any point |
| --- | --- | ---: | ---: | ---: | --- |
| SmolLM2-135M | 10.2.0 | 30 | 1.020 | 0.989 | `model.layers.23.attention.output` 1.47 |
| SmolLM2-135M | 7.14.0 | 30 | 7.338 | 2.138 | `model.layers.11.feed_forward.residual` 7.34 |
| MiniCPM5-1B | 10.2.0 | 24 | 1.002 | 0.981 | `logits` 1.06 |
| MiniCPM5-1B | 7.14.0 | 24 | 1.002 | 0.975 | `model.layers.5.feed_forward.residual` 1.00 |

The proposed mean score-row limit (at most 1.5 times Candle's error) and
the argmax rule hold on both models with both SDKs. The proposed
per-layer limit (at most 1.1 times Candle's error) holds for every layer
output of MiniCPM5-1B with both SDKs and of SmolLM2-135M with SDK 10.2.0,
but not for SmolLM2-135M with SDK 7.14.0: from layer 11 on, Candle's BF16
layer outputs come within 7e-4 to 9e-3 of the F32 model while ROCm's stay
near 5e-3 to 6.5e-2, ratios of 1.27 to 7.3 for layers 11 to 29 (and
1.10 at layer 3); the logits' ratio is 1.28. Single intermediate points
also exceed 1.1 where Candle's own error is small. The per-layer limit is
therefore not met as proposed.

The SmolLM2-135M difference between the SDKs comes from hipBLASLt, whose
summation order is not documented (see the backend README): the two
SDKs' products sum in different orders, which moves individual BF16
results by one step where the exact sum lies at a rounding midpoint.
With the backend's own fallback product forced, every tensor examined is
bit-identical across the SDKs, and so are the device `exp`, the SiLU
activation and the gated product, the math examined (over 2.1 million
inputs). With SDK 7.14.0, one such flip at layer 11 lands in a single
very large activation of the first token's row (about 26,000, where BF16
steps are 128 apart). That element carries about 99% of the residual
stream's squared norm from layer 11 to layer 27, so the whole layer's
error there is the error of that one element (128 / 26,145 = 4.9e-3).
Given identical inputs, both SDKs compute layer 11 identically; the
difference is in its input, and Candle's BF16 run came within 0.0009 of
the same midpoint. A per-layer ratio against the reference's own BF16
error is therefore not a sound acceptance criterion for models with very
large activations (ordinary rounding alone spreads it by about 30%), and
it is recorded here for information only. Absolute errors of
SmolLM2-135M layer outputs against the F32 model (L2 norm over the
prefill):

| Layer | ROCm BF16, SDK 10.2.0 | ROCm BF16, SDK 7.14.0 | Candle BF16 |
| ---: | ---: | ---: | ---: |
| 10 | 10.5 | 10.3 | 12.2 |
| 11 | 16.9 | 131.8 | 18.0 |
| 20 | 110.4 | 235.2 | 110.5 |
| 29 | 358.6 | 449.3 | 353.9 |

## Chunk boundaries

ROCm's results depend on how many rows an invocation processes: products
of two or more rows run in hipBLASLt, whose summation order depends on the
row count, one-row products and one-query attention (decode steps) sum
differently from many-row products and composed attention (prompt
chunks), and packed GGUF products of 1 to 8 rows run a direct kernel
while products of more rows decode the weight and run hipBLASLt. The same
prefix therefore gets different scores under different prompt chunkings,
and `PrefillChunkPolicy::Automatic` chooses the chunk from free memory, so
a caller who leaves the setting alone is exposed to the difference too.

The ignored test `oi-kit-inference/tests/rocm_chunk_boundaries.rs`
measures it through the facade. It encodes a fixed English passage with
the model's tokenizer, takes its first 40 tokens as the prefix and the
next 4 as a continuation, and scores the prefix under five schedules, each
from a reset session: one prompt pass; chunks of 9 (9, 9, 9, 9, 4 rows);
chunks of 8; chunks of 1; and a 36-token prompt pass whose last four
prefix tokens are then fed as cached one-token steps. The continuation is
then forced through every schedule's cache. Every schedule thus yields
`model.logits` rows for the same 43 positions, and the test asserts the
row count of every invocation from the capture geometry. All five
schedules are compared pairwise, position by position, over the complete
vocabulary. Separately, 16 free-running greedy tokens are generated after
each schedule's prefix; greedy agreement, argmax agreement at the 43
positions and the top-two margins wherever the winner differs are
printed, not asserted.

Limits per row, for any two schedules on one card with one SDK, fixed in
the test before the first measurement:

| Class | Limit | Derivation |
| --- | --- | --- |
| F32 SafeTensors | maximum absolute difference `5e-4` | Only the order of F32 sums differs. Reordering a sum of `K` terms changes it by about `sqrt(K) * 2^-24` times the sum of the terms' magnitudes (`K` at most 4,608 here, about `4e-6` relative) and errors propagate through the layers, so no finite worst case applies; the repository's F32 tolerance for implementations that differ in summation order is used. |
| BF16 SafeTensors | none declared; reported against relative L2 `0.02`, cosine `0.999`, top-five overlap 4 | Every operation rounds to BF16 (one step is `2^-8` = 0.4% relative); a changed order moves a result by one step where it lies near a rounding boundary. The repository's BF16 limits (about five steps over the whole row) were declared first and are not met (below), so the test reports rows against them and gates only the row counts and positions. |
| Packed GGUF | maximum absolute difference `5e-4` | Every packed weight is decoded exactly to F32 and multiplied with F32 activations, so the arithmetic is F32 and only the order differs, as for F32. |

The limits are for the backend's one arithmetic; the test takes the
arithmetic as a parameter, so a second arithmetic gets its own declared
limits. Results, the largest difference over the ten pairs of schedules
and 43 positions; the two cards gave identical results for every
checkpoint and SDK; the margin is the limit divided by the measured
maximum:

| Checkpoint | SDK | Max abs | Max rel L2 | Min cosine | Min top-5 | Row pairs beyond limit | Margin | Argmax equal | Greedy tokens equal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M F32 | 10.2.0 | 1.77e-04 | 1.15e-05 | 1.000000 | 5 | 0/430 | 2.8 | 43/43 | 16/16 |
| SmolLM2-135M F32 | 7.14.0 | 9.82e-05 | 1.06e-05 | 1.000000 | 5 | 0/430 | 5.1 | 43/43 | 16/16 |
| MiniCPM5-1B F32 | 10.2.0 | 7.15e-05 | 3.61e-06 | 1.000000 | 5 | 0/430 | 7.0 | 43/43 | 16/16 |
| MiniCPM5-1B F32 | 7.14.0 | 1.20e-04 | 9.17e-06 | 1.000000 | 5 | 0/430 | 4.2 | 43/43 | 16/16 |
| SmolLM2-135M BF16 | 10.2.0 | 0.938 | 0.102 | 0.995162 | 4 | 138/430 | reported | 39/43 | 9/16 |
| SmolLM2-135M BF16 | 7.14.0 | 0.781 | 0.0912 | 0.996114 | 4 | 111/430 | reported | 41/43 | 9/16 |
| MiniCPM5-1B BF16 | 10.2.0 | 0.500 | 0.0434 | 0.999453 | 4 | 8/430 | reported | 41/43 | 0/16 |
| MiniCPM5-1B BF16 | 7.14.0 | 0.406 | 0.0273 | 0.999752 | 4 | 16/430 | reported | 41/43 | 0/16 |
| SmolLM2-135M Q8_0 | 10.2.0 | 1.07e-04 | 6.43e-06 | 1.000000 | 5 | 0/430 | 4.7 | 43/43 | 16/16 |
| SmolLM2-135M Q8_0 | 7.14.0 | 8.58e-05 | 8.39e-06 | 1.000000 | 5 | 0/430 | 5.8 | 43/43 | 16/16 |
| SmolLM2-135M Q4_K_M | 10.2.0 | 8.20e-05 | 4.04e-06 | 1.000000 | 5 | 0/430 | 6.1 | 43/43 | 16/16 |
| SmolLM2-135M Q4_K_M | 7.14.0 | 2.40e-04 | 1.38e-05 | 1.000000 | 5 | 0/430 | 2.1 | 43/43 | 16/16 |
| Qwen3-0.6B Q4_K_M | 10.2.0 | 7.20e-05 | 4.09e-06 | 1.000000 | 5 | 0/430 | 6.9 | 43/43 | 16/16 |
| Qwen3-0.6B Q4_K_M | 7.14.0 | 1.13e-04 | 7.65e-06 | 1.000000 | 5 | 0/430 | 4.4 | 43/43 | 16/16 |

Argmax and greedy columns give the smallest count over the pairs; for
BF16 the row-pair column counts rows beyond the repository's BF16 limits.
F32 and packed GGUF files meet their limit with every argmax and every
greedy token equal.

BF16 files do not meet the repository's BF16 limits across prompt
schedules. The differences do not arise at the eight-row product
threshold: chunks of 9 and of 8 gave bit-identical rows in all cases but
one (MiniCPM5-1B with SDK 10.2.0, relative L2 up to `0.0167`). They arise
between a pass over many rows and passes over few: the 40-row prompt pass
against chunks of 9 or 8 (relative L2 up to `0.062`), and most of all
against one-token steps (up to `0.10` for chunks of 1). Every changed
argmax is at a tie within two BF16 steps (one schedule's two best scores
equal or one step apart, the other's at most `0.125` apart), and greedy
output differs between schedules, on MiniCPM5-1B from the first generated
token. The cause is not yet established; the likely one is the BF16
residual stream, which rounds the differently ordered sums of each layer
and carries the differences forward (upstream issue #213 proposes an F32
residual stream). Which bound across schedules is appropriate for BF16 is
an open question, so BF16 rows are reported and not gated.

## Execution control

On SmolLM2 BF16 with the France prompt, eight greedy tokens and twelve
tokens of each of the four seeded sampling cases of the Candle document
(Standard and Mirostat V2, seeds 12 and 949) are generated ordinarily,
again as a fresh request, as a controlled run that steps twice, pauses
and resumes, as a run restored from a snapshot, cancelled after two
tokens, and as a request after the cancellation. On card 0 with both
SDKs all six runs of every case produce the same tokens and the cancelled
run keeps exactly its first two.

A plain greedy request and the same request observed with a logits
capture (which reads every score row) produce the same tokens on the
SmolLM2 BF16, F32, Q8_0 and Q4_K_M and Qwen3-0.6B Q4_K_M checkpoints,
three prompts each with up to 64 tokens, in 15 of 15 cases on each
card with each SDK.

Target-only speculative batches (`SpeculativeDraft::Target` on these
models, which have no speculative mechanism, so every step runs the
verification path and settles it with the backend's
`settle_verification`) were run through the facade on SmolLM2 BF16, F32
and Q8_0 with the France prompt and on Qwen3-0.6B Q4_K_M with its France
prompt, four tokens: a batch of three lanes (the prompt, the prompt
without its first token, the prompt without its last three tokens) in
which one lane requests a pause, which the batch scheduler does not act
on, and another lane cancels the third; one lane stepped through the
controlled source API and held after two steps; and one lane cancelled
after two steps. The token IDs, finish reasons and every step's status
and committed tokens equal Candle's line by line, the uncancelled lanes
equal ordinary generation and the cancelled ones are prefixes of it, on
both cards with both SDKs.

Decoder layers and caches are also compared with Candle on generated and
released inputs: when each of SmolLM2's 30 layers receives Candle's input
of that layer, through 64 cached decode steps with resident and with
16-position paged caches, every layer output stays within relative L2
`1.48e-3` and cosine `0.9999989` of Candle's in BF16 and within
`4.3e-7` relative L2 in F32, on both cards with both SDKs. Randomised
programs of tensor operations, operators, decoder layers, checkpoint
recipes, activation captures and interventions, cache operations and
transactions (2,000 programs per family and seed, seeds 1 to 3) match
Candle or a host reference within their per-operation bounds, and the
fixed scenarios (submission, residency, checkpoint loading, capture at
every observation point of real layers) pass; every run passed on both
cards with both SDKs. SmolLM2-135M BF16 and Q8_0 also produce the greedy
tokens host-layerwise and disk-streamed with the smallest device budget
loading admits, on both cards with both SDKs.

## Not validated

- Speculative decoding with a draft (an external draft model, embedded
  or shared-backbone mechanisms), block refinement (diffusion decoding),
  media inputs, grouped expert operators and distributed placement: ROCm
  rejects them with a typed error (see
  [execution control](execution-control.md#rocm-local-execution)), so
  nothing about them is validated. Target-only speculative batches run
  and are covered above.
- Device independence: the backend's own kernels sum in orders fixed by
  shapes, dtypes and formats, but only one GPU architecture (gfx1201,
  wavefront 32) was available. Products that run in hipBLASLt (prompt
  processing) depend on the device and the library version by design.
- Context length: the score comparisons cover prompts of up to 37 tokens
  (the greedy cases up to 38, the chunk boundaries 40) and four generated
  tokens. Longer contexts are covered only by
  comparisons of single operators, decoder layers and caches with Candle
  on generated inputs, not by released checkpoints.
- Formats: the released GGUF files here hold Q8_0, Q5_0, Q4_K and Q6_K
  blocks. Q4_0, Q4_1, Q5_1, Q2_K, Q3_K and Q5_K are compared with a
  host reference decoder and product on generated blocks only.
  GGUF files with IQ, MXFP4 or NVFP4 tensors are refused (see the backend
  README); only the refusal is checked, on a SmolLM2-135M file with IQ4_NL
  projections in all three weight residency modes.
- Failure kinds through the facade: only device out-of-memory was
  provoked, inside a forward (during prefill) and while a model loads
  (weights placed on a filled card, resident and host-layerwise); both
  reach facade callers as `ResourceExhausted` (see the backend README).
- hipBLASLt can end the process if device memory is taken between the
  backend's free-memory check and handle creation (see the backend
  README); this window is not exercised.
- Concurrent processes: a card stalls for every process once more than
  8 SDMA copy queues are open on it (see the `saferocm` README). The
  bounded host wait that turns such a stall into a failed stream was
  exercised with a kernel spinning past a one-second bound, not with a
  real stall.
- Chunk boundaries: one 40-token prefix per checkpoint and chunks of 1, 8,
  9 and the whole prompt; the schedules are compared with each other, and
  only the whole-prompt schedule with Candle (above).
- BF16 across prompt schedules: no bound is declared and the repository's
  BF16 limits are not met (see [Chunk boundaries](#chunk-boundaries)); the
  cause is not established.
- Performance is not part of this acceptance.

## Reproduce

Widen a BF16 SafeTensors checkpoint exactly by converting every BF16
tensor to F32 and setting `torch_dtype` to `float32` in `config.json`;
leave every other tensor and file unchanged.

Build with the `rocm` feature on a host with ROCm 7.14 or later
(`ROCM_PATH` set to the SDK), and with the `candle` feature for the
reference. For each checkpoint, load it once with a `gpu:N` and once with
a `cpu` execution plan through `PreparedTextModel::load_on` with
`ModelLoadFacts`, start a controlled greedy generation of four tokens
after the prompt IDs above (one token for MiniCPM5-1B), and observe
`model.logits` with a `FullTensor` capture at the prefill and at every
decode step. Compare the generated IDs and every captured row with the
limits above; for BF16 checkpoints repeat the Candle run on the widened
checkpoint and compare both BF16 runs with it.

The chunk-boundary measurement is the ignored test above; each variable
names one checkpoint of its class (a directory for SafeTensors, the file
for GGUF), and a test whose variable is unset reports the skip and
passes:

```sh
ROCM_PATH=/opt/rocm OI_KIT_INFERENCE_ROCM_DEVICE=gpu:0 \
OI_KIT_INFERENCE_ROCM_F32_CHECKPOINT=SmolLM2-135M-Instruct-F32 \
OI_KIT_INFERENCE_ROCM_BF16_CHECKPOINT=SmolLM2-135M-Instruct \
OI_KIT_INFERENCE_ROCM_GGUF_CHECKPOINT=SmolLM2-135M-Instruct-Q4_K_M.gguf \
cargo test --release -p oi-kit-inference --no-default-features \
  --features rocm,tensor-capture --test rocm_chunk_boundaries \
  -- --ignored --test-threads=1 --nocapture
```
