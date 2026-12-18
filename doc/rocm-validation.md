# ROCm acceptance

The ROCm backend (`oi-kit-inference-backend-rocm`) is validated against the
Candle CPU backend: both load the same checkpoint through the facade's
planned loading, run the same token sequence, and their greedy tokens and
complete score rows are compared. Candle CPU is itself accepted against
independent references in [Candle CPU and Metal acceptance](candle-cpu-validation.md),
which pins the SmolLM2 and Qwen3 artifacts used here.

Every result below was measured with the code of the commit that adds
this document (the chunk-boundary results and every BF16 result with the
commit that adds the chunk-boundary test, the 300-token chunk-boundary
results and every result of the matrix instruction order with the commit
that adds that order, except its speed table, see there), on two AMD Radeon AI PRO R9700 cards (gfx1201, wavefront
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
| MiniCPM5-2B BF16 | `openbmb/MiniCPM5-2B` `42433e90dad95123ab87729fd7011e7110629556` | `model-00000-of-00001.safetensors` | `14fb8e7f0a18d53d1f239773758bf581cee7e456a4523a54622c3a245b64402c` |
| Yi-1.5-6B-Chat BF16 | `01-ai/Yi-1.5-6B-Chat` `771924d1c83d67527d665913415d7086f11ea9c0` | `model-00001-of-00003.safetensors`, `-00002-`, `-00003-` | `06a0be87eecc260b09e73f5afff1f050792baa706956c13931078c9ff0169abb`, `3c6d2c5eb6283ee9ce45bbd3f28a7a235a3465f7c4d499d75aa0eeec1cdba8cb`, `1f4dc74469af0b834e4ccdecd71419c411fc36eacbf9be3dd37ebfd05e28bfa0` |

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
| BF16 SafeTensors | relative L2 `0.02`, cosine `0.999`, top-five overlap 4 (the repository's BF16 limits) | not met: 17 of 40 and 27 of 30 rows within |
| Packed GGUF | none: the two backends run different arithmetics (below) | reported only |

Within ROCm, the same prefix is scored through different prompt chunkings
on one card with one SDK, and every class is gated on a declared limit,
BF16 files on the repository's BF16 limits. Limits and results are in
[Chunk boundaries](#chunk-boundaries).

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
| SmolLM2-135M BF16 | 10.2.0 | 40 | 0.906 | 0.0719 | 0.0270 | 0.997414 | 4 | 39/40 | 17/40 | yes |
| SmolLM2-135M BF16 | 7.14.0 | 40 | 0.906 | 0.0719 | 0.0270 | 0.997414 | 4 | 39/40 | 17/40 | yes |
| SmolLM2-135M F32 | 10.2.0 | 40 | 0.000147 | 1.30e-05 | 3.70e-06 | 1.000000 | 5 | 40/40 | 40/40 | yes |
| SmolLM2-135M F32 | 7.14.0 | 40 | 0.000132 | 8.59e-06 | 2.50e-06 | 1.000000 | 5 | 40/40 | 40/40 | yes |
| SmolLM2-135M Q8_0 | 10.2.0 | 40 | 3.65 | 0.301 | 0.0514 | 0.956648 | 4 | 39/40 | 4/40 | yes |
| SmolLM2-135M Q8_0 | 7.14.0 | 40 | 3.65 | 0.301 | 0.0514 | 0.956651 | 4 | 39/40 | 4/40 | yes |
| SmolLM2-135M Q4_K_M | 10.2.0 | 40 | 2.01 | 0.153 | 0.0551 | 0.988974 | 3 | 37/40 | 3/40 | yes |
| SmolLM2-135M Q4_K_M | 7.14.0 | 40 | 2.01 | 0.153 | 0.0551 | 0.988973 | 3 | 37/40 | 3/40 | yes |
| Qwen3-0.6B Q4_K_M | 10.2.0 | 18 | 2.64 | 0.171 | 0.0891 | 0.986039 | 4 | 17/18 | 0/18 | yes |
| Qwen3-0.6B Q4_K_M | 7.14.0 | 18 | 2.64 | 0.171 | 0.0891 | 0.986039 | 4 | 17/18 | 0/18 | yes |
| MiniCPM5-1B BF16 | 10.2.0 | 30 | 0.516 | 0.0443 | 0.0163 | 0.999324 | 4 | 29/30 | 27/30 | yes |
| MiniCPM5-1B BF16 | 7.14.0 | 30 | 0.516 | 0.0443 | 0.0163 | 0.999324 | 4 | 29/30 | 27/30 | yes |
| MiniCPM5-1B F32 | 10.2.0 | 30 | 8.61e-05 | 7.25e-06 | 2.54e-06 | 1.000000 | 5 | 30/30 | 30/30 | yes |
| MiniCPM5-1B F32 | 7.14.0 | 30 | 0.000122 | 1.09e-05 | 3.33e-06 | 1.000000 | 5 | 30/30 | 30/30 | yes |

F32 checkpoints meet the `5e-4` tolerance with every row and every argmax
equal. The BF16 score dumps are identical with both SDKs: no BF16 product
runs in hipBLASLt. BF16 checkpoints do not meet the fixed BF16 limits against Candle's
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
| SmolLM2-135M | 10.2.0 | 40 | 0.0272 | 0.0311 | 1.14 | 34 | 34/34 |
| SmolLM2-135M | 7.14.0 | 40 | 0.0272 | 0.0311 | 1.14 | 34 | 34/34 |
| MiniCPM5-1B | 10.2.0 | 30 | 0.0124 | 0.0142 | 1.15 | 28 | 28/28 |
| MiniCPM5-1B | 7.14.0 | 30 | 0.0124 | 0.0142 | 1.15 | 28 | 28/28 |

Relative error of every decoder layer's output (the residual stream after
the feed-forward block) over the prefill, ROCm BF16 and Candle BF16 each
against Candle F32, as the ratio ROCm / Candle; the last column gives the
largest ratio over all captured points (attention and feed-forward
inputs, outputs and residuals):

| Model | SDK | Layers | Largest layer-output ratio | Mean layer-output ratio | Largest ratio at any point |
| --- | --- | ---: | ---: | ---: | --- |
| SmolLM2-135M | 10.2.0 | 30 | 1.003 | 0.999 | `model.layers.23.attention.output` 1.14 |
| SmolLM2-135M | 7.14.0 | 30 | 1.003 | 0.999 | `model.layers.23.attention.output` 1.14 |
| MiniCPM5-1B | 10.2.0 | 24 | 1.006 | 0.984 | `logits` 1.33 |
| MiniCPM5-1B | 7.14.0 | 24 | 1.006 | 0.984 | `logits` 1.33 |

The proposed mean score-row limit (at most 1.5 times Candle's error) and
the argmax rule hold on both models with both SDKs, and so does the
proposed per-layer limit (at most 1.1 times Candle's error) for every
layer output. Single intermediate points exceed 1.1 where Candle's own
error is small (MiniCPM5-1B's logits 1.33, SmolLM2-135M's layer 23
attention output 1.14), so the limits stay recorded for information only.

Both SDKs give identical BF16 results. Before the BF16 prompt rows took the
one-token order (see [Chunk boundaries](#chunk-boundaries)), their
products ran in hipBLASLt, whose summation order differs between the SDKs;
with SDK 7.14.0 one changed rounding at layer 11 of SmolLM2-135M landed in
a single very large activation of the first token's row (about 26,000,
where BF16 steps are 128 apart), which carries about 99% of the residual
stream's squared norm from layer 11 to layer 27, and raised that SDK's
layer ratios to 7.3. A per-layer ratio against the reference's own BF16
error is therefore not a sound acceptance criterion for models with very
large activations. Absolute errors of SmolLM2-135M layer outputs against
the F32 model (L2 norm over the prefill):

| Layer | ROCm BF16, SDK 10.2.0 and 7.14.0 | Candle BF16 |
| ---: | ---: | ---: |
| 10 | 12.1 | 12.2 |
| 11 | 17.9 | 18.0 |
| 20 | 110.3 | 110.5 |
| 29 | 355.1 | 353.9 |

## Chunk boundaries

ROCm's F32 and packed GGUF results depend on how many rows an invocation
processes: products of two or more rows run in hipBLASLt, whose summation
order depends on the row count, one-row products and one-query attention
(decode steps) sum differently from many-row products and composed
attention (prompt chunks), and packed GGUF products of 1 to 8 rows run a
direct kernel while products of more rows decode the weight and run
hipBLASLt. The same prefix therefore gets different F32 and GGUF scores
under different prompt chunkings, and `PrefillChunkPolicy::Automatic`
chooses the chunk from free memory, so a caller who leaves the setting
alone is exposed to the difference too. BF16 and F16 prompt rows instead
take the one-token path's order (see the backend README): projections of
several rows run in the context's summation order for every row count
(by default each row folded as the matrix-vector kernel folds it alone),
and causal attention gives every query row the decode attention kernel's
result over its own keys, so their scores do not depend on the chunking
by construction.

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
vocabulary. A second, longer passage gives a 300-token prefix, scored in
one prompt pass, in chunks of 129 (129, 129, 42 rows) and as a 296-token
prompt pass followed by four cached one-token steps (303 positions), so
prompt products span more than one 128-row tile. Both prefixes run under
both summation orders of the context (`RocmSummationOrder::MatrixVector`,
the default, and `MatrixInstruction`, which runs only where the device has
a matrix instruction order and is skipped elsewhere). Where it runs, the
context must report that order (`RocmContext::matrix_order`), the one-pass
BF16 rows of the two orders must differ, and those of F32 and packed GGUF
files must be bit-identical. Separately,
16 free-running greedy tokens are generated after each schedule's prefix;
greedy agreement, argmax agreement and the top-two margins wherever the
winner differs are printed, not asserted.

Limits per row, for any two schedules on one card with one SDK, fixed in
the test before the first measurement:

| Class | Limit | Derivation |
| --- | --- | --- |
| F32 SafeTensors | maximum absolute difference `5e-4` | Only the order of F32 sums differs. Reordering a sum of `K` terms changes it by about `sqrt(K) * 2^-24` times the sum of the terms' magnitudes (`K` at most 4,608 here, about `4e-6` relative) and errors propagate through the layers, so no finite worst case applies; the repository's F32 tolerance for implementations that differ in summation order is used. |
| BF16 SafeTensors | every score bit-identical | Every row is computed in one order for every row count (above), in both summation orders, so a differing bit is a defect. A changed order instead moves a result by one BF16 step (`2^-8` = 0.4% relative) where it lies near a rounding boundary, and the residual stream carries such a step through the layers until two orders differ about as much as two independent BF16 computations: the repository's BF16 limits (relative L2 `0.02`, cosine `0.999`, top-five overlap 4) do not separate one order from two (below). |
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
| SmolLM2-135M BF16 | 10.2.0 | 0 | 0 | 1.000000 | 5 | 0/430 | bit-identical | 43/43 | 16/16 |
| SmolLM2-135M BF16 | 7.14.0 | 0 | 0 | 1.000000 | 5 | 0/430 | bit-identical | 43/43 | 16/16 |
| MiniCPM5-1B BF16 | 10.2.0 | 0 | 0 | 1.000000 | 5 | 0/430 | bit-identical | 43/43 | 16/16 |
| MiniCPM5-1B BF16 | 7.14.0 | 0 | 0 | 1.000000 | 5 | 0/430 | bit-identical | 43/43 | 16/16 |
| SmolLM2-135M Q8_0 | 10.2.0 | 1.07e-04 | 6.43e-06 | 1.000000 | 5 | 0/430 | 4.7 | 43/43 | 16/16 |
| SmolLM2-135M Q8_0 | 7.14.0 | 8.58e-05 | 8.39e-06 | 1.000000 | 5 | 0/430 | 5.8 | 43/43 | 16/16 |
| SmolLM2-135M Q4_K_M | 10.2.0 | 8.20e-05 | 4.04e-06 | 1.000000 | 5 | 0/430 | 6.1 | 43/43 | 16/16 |
| SmolLM2-135M Q4_K_M | 7.14.0 | 2.40e-04 | 1.38e-05 | 1.000000 | 5 | 0/430 | 2.1 | 43/43 | 16/16 |
| Qwen3-0.6B Q4_K_M | 10.2.0 | 7.20e-05 | 4.09e-06 | 1.000000 | 5 | 0/430 | 6.9 | 43/43 | 16/16 |
| Qwen3-0.6B Q4_K_M | 7.14.0 | 1.13e-04 | 7.65e-06 | 1.000000 | 5 | 0/430 | 4.4 | 43/43 | 16/16 |

Argmax and greedy columns give the smallest count over the pairs. Every
file meets its limit with every argmax and every greedy token equal, and
the BF16 rows of all five schedules are bit-identical; the F32 and packed
GGUF rows are byte for byte those measured before BF16 prompt rows took
the one-token order. The table gives the 40-token prefix in the default
summation order.

The 300-token prefix (three pairs of schedules, 303 positions) and the
matrix instruction order, card 1:

| Checkpoint | SDK | Order | Prefix | Max abs | Max rel L2 | Row pairs beyond limit | Argmax equal | Greedy tokens equal |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M F32 | 10.2.0 / 7.14.0 | both | 300 | 9.68e-05 / 8.44e-05 | 8.75e-06 / 1.04e-05 | 0/909 | 303/303 | 16/16 |
| MiniCPM5-1B F32 | 10.2.0 / 7.14.0 | both | 300 | 1.07e-04 / 1.84e-04 | 7.15e-06 / 1.35e-05 | 0/909 | 303/303 | 16/16 |
| SmolLM2-135M Q8_0 | 10.2.0 / 7.14.0 | both | 300 | 1.11e-04 / 1.14e-04 | 1.09e-05 / 9.34e-06 | 0/909 | 303/303 | 16/16 |
| SmolLM2-135M Q4_K_M | 10.2.0 / 7.14.0 | both | 300 | 9.73e-05 / 9.56e-05 | 1.01e-05 / 8.46e-06 | 0/909 | 303/303 | 16/16 |
| Qwen3-0.6B Q4_K_M | 10.2.0 / 7.14.0 | both | 300 | 1.65e-04 / 1.49e-04 | 1.80e-05 / 1.12e-05 | 0/909 | 303/303 | 16/16 |
| SmolLM2-135M BF16 | 10.2.0 / 7.14.0 | matrix-vector | 300 | 0 | 0 | 0/909 | 303/303 | 16/16 |
| MiniCPM5-1B BF16 | 10.2.0 / 7.14.0 | matrix-vector | 300 | 0 | 0 | 0/909 | 303/303 | 16/16 |
| SmolLM2-135M BF16 | 10.2.0 / 7.14.0 | matrix instruction | 40 and 300 | 0 | 0 | 0/430, 0/909 | 43/43, 303/303 | 16/16 |
| MiniCPM5-1B BF16 | 10.2.0 / 7.14.0 | matrix instruction | 40 and 300 | 0 | 0 | 0/430, 0/909 | 43/43, 303/303 | 16/16 |

F32 and packed GGUF rows are bit-identical between the two orders. The
BF16 rows are bit-identical across every schedule in both orders; on
card 0 the BF16 runs printed the same lines as on card 1 with both SDKs,
and with SDK 10.2.0 they printed the same lines as with 7.14.0. The two
orders give different BF16 rows (every position differs).

The identity limit fails where the orders are mixed. With the decode
rows' projections left on the matrix-vector order while prompt rows use
the matrix instruction order, 189 (SmolLM2-135M) and 193 (MiniCPM5-1B)
of 430 row pairs of the 40-token prefix differ, up to relative L2
`0.058` and `0.037`; with prompt products of 2 to 8 rows left on the
matrix-vector order, 193 row pairs differ in both checkpoints, up to
relative L2 `0.081` and `0.028`. With the factory dropping the requested
order, or the context running the matrix-vector order while it is
requested, the test fails because the context does not report the
device's order; with a context that reports the order but runs the
matrix-vector one, it fails because the BF16 rows of the two orders are
equal.

Before BF16 prompt rows took the one-token order, BF16 files did not
meet these limits (same test, fixtures, cards and SDKs): up to relative
L2 `0.102` (SmolLM2-135M, SDK 10.2.0, 138 of 430 row pairs beyond the
limits) and `0.0434` (MiniCPM5-1B, SDK 10.2.0, 8 of 430), and greedy
output differed between schedules. Four paths gave BF16 results one step
apart for equal inputs depending on the number of rows: one-row products
in the matrix-vector kernel against many-row products in hipBLASLt;
hipBLASLt's algorithm, which it picks per row count; the decode attention
kernel against the composed prompt attention; and the composed softmax,
whose lane count follows the key count. The BF16 residual stream then
grows a one-step difference to the full BF16 noise within two or three
layers, and two differently ordered computations of SmolLM2-135M end
about relative L2 `0.02` apart at the median, so no reordering short of
one order meets the limits.

The one order costs prompt speed, because the row-tiled product and the
prompt attention use fused multiply-adds in `float` instead of matrix
cores. Measured on one card with SDK 10.2.0 (median of five warm runs,
one prompt pass, 128 greedy tokens after it):

| Checkpoint | Prompt tokens | Prompt before | Prompt after | Kept | Decode before | Decode after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M BF16 | 512 | 11.3 ms | 34.6 ms | 33% | 302 tokens/s | 303 tokens/s |
| SmolLM2-135M BF16 | 2,048 | 62.6 ms | 168.6 ms | 37% | 283 tokens/s | 285 tokens/s |
| MiniCPM5-1B BF16 | 512 | 21.9 ms | 116.0 ms | 19% | 157 tokens/s | 157 tokens/s |
| MiniCPM5-1B BF16 | 2,048 | 106.1 ms | 560.9 ms | 19% | 144 tokens/s | 144 tokens/s |
| Yi-1.5-6B-Chat BF16 | 512 | 84.0 ms | 706.2 ms | 12% | 41.1 tokens/s | 41.0 tokens/s |
| Yi-1.5-6B-Chat BF16 | 2,048 | 391.5 ms | 3,611 ms | 11% | 38.7 tokens/s | 38.6 tokens/s |

## Matrix instruction order

`RocmSummationOrder::MatrixInstruction` (see the backend README) runs
F16 and BF16 projections, of prompt rows, decode rows, grouped decode
projections and the tied readout alike, in `saferocm`'s 16-bit WMMA order
on gfx1201; F32 and packed GGUF results do not change, nor does anything
in the default order (every result above). The same BF16 checkpoints
give different scores in the two orders, so both are compared with an
independent FP32 reference.

The reference runs Transformers 5.25.1 (PyTorch 2.13.0, CPU) on each
BF16 checkpoint loaded as FP32, which widens every weight exactly, in
evaluation mode with eager attention, with no missing or unexpected
parameters. Prompts are the first 40 and 300 tokens of the two passages
of the chunk-boundary test, without a template. The reference's own five
greedy tokens are fed through its cache by `run_sequence` of the
[reference driver](../validation/reference_runner.py), giving the last
prompt row and four decode rows; one full forward gives every prompt
row. ROCm scores the same prompt ids and is forced along the same five
tokens, so every prompt row and four cached decode rows are compared on
the reference's context in both orders. Separately, ROCm generates five
greedy tokens freely, which are compared with the reference's. Limits,
declared before measuring:

- the per-row BF16 limits of [Criteria](#criteria) are reported for both
  orders, as against Candle;
- the matrix instruction order's mean relative L2 against the reference
  is at most 1.10 times the matrix-vector order's over the same rows;
- every row whose two best reference scores are more than two BF16 steps
  apart has the reference's argmax.

Both SDKs gave identical rows in each order. Matrix-vector / matrix
instruction order, the same rows for both:

| Model | Prompt tokens | Rows (prompt + decode) | Mean rel L2, matrix-vector | Mean rel L2, matrix instruction | Ratio | Max rel L2 | Rows within BF16 limits | Argmax equal | Argmax equal where margin > two BF16 steps | Free-running greedy tokens equal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M | 40 | 44 | 0.0225 | 0.0234 | 1.04 | 0.0733 / 0.0700 | 26/44 / 22/44 | 44/44 / 43/44 | 34/34 / 34/34 | 5/5 / 5/5 |
| SmolLM2-135M | 300 | 304 | 0.0177 | 0.0175 | 0.99 | 0.0702 / 0.0670 | 209/304 / 208/304 | 292/304 / 298/304 | 250/250 / 250/250 | 5/5 / 5/5 |
| MiniCPM5-1B | 40 | 44 | 0.0080 | 0.0088 | 1.099 | 0.0158 / 0.0244 | 44/44 / 42/44 | 44/44 / 41/44 | 38/38 / 38/38 | 5/5 / 0/5 |
| MiniCPM5-1B | 300 | 304 | 0.0083 | 0.0084 | 1.00 | 0.0365 / 0.0452 | 292/304 / 297/304 | 296/304 / 297/304 | 274/274 / 274/274 | 5/5 / 5/5 |
| MiniCPM5-2B | 40 | 44 | 0.0141 | 0.0143 | 1.02 | 0.0341 / 0.0332 | 40/44 / 40/44 | 44/44 / 43/44 | 41/41 / 41/41 | 5/5 / 5/5 |
| MiniCPM5-2B | 300 | 304 | 0.0136 | 0.0136 | 1.00 | 0.0614 / 0.0661 | 281/304 / 275/304 | 297/304 / 300/304 | 268/269 / 268/269 | 5/5 / 5/5 |
| Yi-1.5-6B-Chat | 40 | 44 | 0.0122 | 0.0117 | 0.96 | 0.0215 / 0.0186 | 43/44 / 44/44 | 43/44 / 44/44 | 34/34 / 34/34 | 5/5 / 5/5 |
| Yi-1.5-6B-Chat | 300 | 304 | 0.0109 | 0.0108 | 0.99 | 0.0432 / 0.0478 | 301/304 / 300/304 | 302/304 / 300/304 | 273/273 / 273/273 | 5/5 / 5/5 |

The ratio limit holds for every prompt; its largest value, 1.099
(MiniCPM5-1B, 40 tokens), is close to it. The argmax limit fails in both
orders at the same row: MiniCPM5-2B's second position of the 300-token
prompt, where the reference's two best scores are 7.087 and 6.789 and
both orders pick the second (7.000 / 7.156 and 7.063 / 7.188). After the
40-token MiniCPM5-1B prompt the reference's two best scores are 8.190
and 8.137, less than two BF16 steps (0.125) apart; the matrix instruction
order scores both 8.125 and, generating freely, picks the other token,
so its free-running continuation differs from the first token. Neither
order meets the fixed BF16 limits on every row, as against Candle.

Teacher-forced negative log-likelihood (NLL, nats per token) of real
text: 32 passages of 512 and 32 of 2,048 tokens per model, cut from
licence texts, package documentation, manual pages, project READMEs and
source files, each scored from one prompt pass in chunks of 512 rows (row
`r` predicts token `r + 1`; the first 64 tokens are context, not scored).
The limit, declared before measuring: the per-token difference between
the orders has a 95% interval (clustered by passage) that contains 0, or
a mean within 0.002. SDK 10.2.0, card 1; SmolLM2-135M and MiniCPM5-1B at
512 tokens gave byte-identical results with 7.14.0:

| Model | Tokens per passage | Scored tokens | NLL, matrix-vector | NLL, matrix instruction | Difference (95% interval) | Top-1, matrix-vector / matrix instruction |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| SmolLM2-135M | 512 | 14,336 | 2.49973 | 2.50000 | +0.00027 (-0.00073, +0.00127) | 0.5059 / 0.5054 |
| SmolLM2-135M | 2,048 | 63,488 | 2.30037 | 2.30060 | +0.00023 (-0.00026, +0.00072) | 0.5365 / 0.5365 |
| MiniCPM5-1B | 512 | 14,336 | 2.44323 | 2.44294 | -0.00028 (-0.00101, +0.00044) | 0.5104 / 0.5106 |
| MiniCPM5-1B | 2,048 | 63,488 | 2.23127 | 2.23145 | +0.00017 (-0.00017, +0.00052) | 0.5409 / 0.5403 |
| MiniCPM5-2B | 512 | 14,336 | 1.83117 | 1.83132 | +0.00015 (-0.00102, +0.00132) | 0.6036 / 0.6029 |
| MiniCPM5-2B | 2,048 | 63,488 | 1.60681 | 1.60666 | -0.00014 (-0.00056, +0.00027) | 0.6504 / 0.6503 |
| Yi-1.5-6B-Chat | 512 | 14,336 | 1.49545 | 1.49614 | +0.00069 (-0.00027, +0.00165) | 0.6762 / 0.6768 |
| Yi-1.5-6B-Chat | 2,048 | 63,488 | 1.25475 | 1.25465 | -0.00010 (-0.00054, +0.00033) | 0.7174 / 0.7179 |

Every interval contains 0. The FP32 reference (as above, one full
forward per passage) scores the 512-token passages of SmolLM2-135M at
2.49886 and of MiniCPM5-1B at 2.44296: the matrix-vector order is
+0.00087 (+0.00006, +0.00168) and +0.00027 (-0.00037, +0.00092) above
it, the matrix instruction order +0.00114 (+0.00017, +0.00211) and
-0.00001 (-0.00063, +0.00061).

Execution control under the matrix instruction order (SDK 10.2.0, card
1, SmolLM2-135M and MiniCPM5-1B BF16, the 40-token prompt): ordinary,
fresh, stepped and paused, snapshot-restored, cancelled and post-cancel
generations agree (greedy and four seeded sampling cases), 20 random
snapshot/restore trials and 20 random cancellations reproduce the
uninterrupted run, and greedy ids observed with a logits capture equal
the ordinary ones, as in the default order. Launches and host waits per
decode token are the default order's (SmolLM2-135M 285.6 launches and
1.06 host waits, MiniCPM5-1B 230.1 and 1.06, over 32 greedy tokens).

Captures and activation interventions inside real decoder layers run
under the matrix instruction order too: layers 0, 15 and 29 of
SmolLM2-135M BF16 (and its widened F32 file), 8 prompt rows and one
decode step, with captures at the 24 observation points of a layer,
including the attention and feed-forward projection outputs, and 122
interventions at 10 of them. Every capture equals Candle CPU's collector
on the same values, every intervened value is bit-equal to a host
reference, no forward waits on the host, and the layer outputs stay
within the BF16 limits against Candle CPU (worst relative L2 `1.9e-3`,
cosine `0.9999983`), with BF16 values that differ from the default
order's. The ROCm backend has no parameter access (discovery, queries,
projections or overlays of parameters), in either order, so parameter
interventions are not covered.

Speed on card 1 with SDK 10.2.0, through `PreparedTextModel::generate_tokens`:
a prompt of pseudo-random vocabulary ids (`1000 + (7919 i) mod 20000`) in
one pass, then 128 greedy tokens; each value is the median over three
interleaved passes of the median of runs 3 to 7 of seven; decode is the
rate from the first to the last token. The build measured runs the same
kernels with the same launches as this commit, and its score dumps of
both orders are byte-identical to this commit's.
Time to first token (TTFT) and decode rate in the matrix-vector order
(the default, within 1% of the same code without the option) and
the matrix instruction order:

| Checkpoint | Decode at 1 token, matrix-vector | Matrix instruction | TTFT at 512, matrix-vector | Matrix instruction | TTFT at 2,048, matrix-vector | Matrix instruction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M BF16 | 484.0 tokens/s | 491.9 tokens/s | 31.1 ms | 13.9 ms | 180.4 ms | 114.2 ms |
| MiniCPM5-1B BF16 | 231.8 tokens/s | 226.1 tokens/s | 105.7 ms | 36.1 ms | 564.3 ms | 283.0 ms |
| MiniCPM5-2B BF16 | 101.7 tokens/s | 98.8 tokens/s | 272.7 ms | 77.9 ms | 1,346.9 ms | 556.0 ms |
| Yi-1.5-6B-Chat BF16 | 48.9 tokens/s | 48.5 tokens/s | 701.4 ms | 160.3 ms | 3,200.4 ms | 1,040.9 ms |

Decode runs 0.8% (Yi-1.5-6B-Chat) to 2.9% (MiniCPM5-2B) slower in the
matrix instruction order and 1.6% faster for SmolLM2-135M; launches and
host waits per token and launches per prompt are equal in both orders.
The order changes only the projections; the other operators of a prompt,
causal attention among them, keep their kernels.

The CLI shows the same difference: with `--backend rocm --raw
--temperature 0 --max-tokens 64 --verbose`, MiniCPM5-2B BF16 and a
1,938-token text prompt report `time_to_first_token` 1.242 to 1.252 s
and `decode_token_rate` 90.6 to 90.9 tokens/s with
`--rocm-summation-order matrix-vector`, and 0.545 to 0.548 s and 88.5
tokens/s with `matrix-instruction` (three runs each, card 1, SDK 10.2.0).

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
  9 and the whole prompt, and one 300-token prefix with chunks of 129 and
  the whole prompt; the schedules are compared with each other, and
  only the whole-prompt schedule with Candle (above).
- BF16 schedule invariance of whole models is measured on the 40- and
  300-token prefixes above. Longer prompts rest on the construction of the two
  kernels (rows of up to 2,048 and keys of up to 8,300 were compared bit
  for bit with the one-row kernels outside the test). It holds only where
  the backend uses those kernels: F16 or BF16 projections and causal
  attention; other masks, the paged cache's attention and products other
  than projections keep the row-count-dependent paths. No F16 checkpoint
  was run.
- Matrix instruction order: only gfx1201 is listed and measured; its
  bits are fixed per processor, so the results above hold for that
  processor only. Parameter interventions are not covered (the backend
  has no parameter access in either order), and the ROCm backend does not
  serve chat completions, so serving is not covered either.
- Projection biases: none of the four BF16 checkpoints has biased
  projections, and no F16 checkpoint was run, so biased and F16
  projections in either order rest on `saferocm`'s operator checks.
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

For the matrix instruction order, build the factory with
`oi_kit_inference::backends::RocmBackendFactory::for_device(...)` and
`.with_summation_order(oi_kit_inference::backends::RocmSummationOrder::MatrixInstruction)`,
or pass `--rocm-summation-order matrix-instruction` to the CLI. The FP32
reference loads each BF16 checkpoint with Transformers'
`AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32,
attn_implementation="eager")`, generates five greedy tokens after the
prompt ids, replays them with `run_sequence` from
[`validation/reference_runner.py`](../validation/reference_runner.py) and
runs one full forward for every prompt row. On ROCm, prepare the prompt
ids with `prepare_observed_token_ids` and a `FullTensor` capture of
`model.logits`, start a controlled session and force the reference's five
tokens with `force_next_token`, as the chunk-boundary test does with its
continuation. For the NLL, capture every prompt row of each passage with
`PrefillChunkPolicy::Bounded(512)` and score row `r` against token
`r + 1` with a log-softmax in F64.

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
