# Generated checkpoint numerical results

The [catalog](generated_checkpoints/catalog.json) covers **1,106 cases in 30
families**. All 1,106 pass independent publisher FP32 acceptance on each
of four placements. Each placement has **2,017 measured inputs** and
**10,324 compared rows**. No case has a missing reference, reference error,
native observation error, incomplete input or remaining conformance failure.

These local Apple silicon measurements at `e67dc947a` combine a full run per
placement with focused reruns of affected cases. The first column of counts
records the full run. The rechecked column counts distinct cases, including
controls that already passed. The latest complete measurement for each case
supplies the final counts and errors. Row numbers start at zero.

| Placement | Passed in full run | Rechecked | Final passes | Peak relative L2 | Highest-error row |
|---|---:|---:|---:|---:|---|
| Candle CPU | 1,106 | 246 | 1,106 | 1.106% | `gemma2-safetensors-bf16`, text row 3 |
| MLX CPU | 1,106 | 165 | 1,106 | 1.012% | `gemma2-safetensors-bf16`, text row 2 |
| Candle Metal | 1,050 | 366 | 1,106 | 0.9501% | `qwen35-moe-safetensors-fp8`, draft row 4 |
| MLX Metal | 1,105 | 189 | 1,106 | 0.9928% | `qwen3-vl-moe-split-experts-safetensors-bf16`, video row 1 |

All 347 Gemma 4 cases pass. The largest relative L2 over Gemma 4 on the
two CPU backends is 0.1818%, compared with 215.63% at the phase 1 baseline.
The MLX Metal reruns cover the LFM3 VL NVFP4 discrepancy. Candle Metal
reruns cover 50 Gemma 4 audio and six DeepSeek V4 attention discrepancies.
All 90 Gemma 4 audio probes pass on Candle Metal with a maximum relative
L2 below 0.0016%.

## What the measurements cover

- Each placement compares 9,966 score rows with matching greedy IDs, 327
  continuous outputs and 31 exact ID arrays. The 1,642 causal probes compare
  the final prefill row and four teacher-forced cached rows over the entire
  vocabulary. All 144 draft cases include a target comparison. The catalog
  also has 40 cached MTP inputs and seven DSpark confidence probes.
- The [acceptance policy](VALIDATION.md#independent-acceptance) requires
  relative L2 at most 2%, cosine similarity at least 0.999 and at least
  four shared top-five IDs for score rows. Greedy IDs and sparse candidate
  support must match. The minimum measured cosine is 0.9999412.
  Maximum PCM error is 1.233e-06 against the 0.05 bound.
- Separately, each placement passes 718 cache comparisons, 69 storage
  comparisons, 1,153 controlled-session checks, 150 speculative checks,
  22 realtime checks and one residency check. MLX CPU also passes nine
  Ring loopback cases. These checks contribute no publisher scores.

### Magnitude by case

Each case counts once at its largest row relative L2. Each lower bound is
inclusive and each upper bound exclusive, except for the 2% policy limit.

| Placement | Below 0.01% | 0.01% to 0.1% | 0.1% to 1% | 1% to 2% |
|---|---:|---:|---:|---:|
| Candle CPU | 1,025 | 53 | 27 | 1 |
| MLX CPU | 1,031 | 50 | 24 | 1 |
| Candle Metal | 1,026 | 53 | 27 | 0 |
| MLX Metal | 1,030 | 49 | 27 | 0 |

Taking each case's worst row across all four placements, 1,021 cases
are below 0.01%, 57 are between 0.01% and 0.1%, and 27 are between 0.1%
and 1%. Only Gemma 2 BF16 exceeds 1%.

### Coverage by family and storage

SafeTensors includes MLX formats. The error columns give the largest relative
L2 over both backends on each device. The baseline is the CPU measurement
at `4efdf505d`. It counts a case once if either backend fails acceptance.
Of 729 such cases, 411 change a decision, 103 exceed 100% relative L2
and 25 fail despite relative L2 below 2%. These categories overlap.
The baseline includes reference and fixture defects as well as native
differences. The complete baseline results are available with
`git show 4efdf505d:validation/generated-checkpoint-results.md`.

| Family | GGUF | SafeTensors | Inputs | Baseline failures | CPU peak | Metal peak |
|---|---:|---:|---:|---:|---:|---:|
| `deepseek_v3` | 31 | 3 | 40 | 15 | 0.0003605% | 0.0003079% |
| `deepseek_v4` | 36 | 28 | 104 | 42 | 0.00249% | 0.002377% |
| `diffusion_gemma` | 5 | 9 | 32 | 14 | 0.00311% | 0.002884% |
| `gemma2` | 0 | 1 | 1 | 0 | 1.106% | 0.9435% |
| `gemma4` | 174 | 173 | 663 | 331 | 0.1818% | 0.1467% |
| `glm4_moe_lite` | 57 | 11 | 74 | 24 | 0.006055% | 0.006088% |
| `gpt_oss` | 17 | 1 | 18 | 5 | 0.0001048% | 0.0001079% |
| `inkling` | 25 | 4 | 94 | 28 | 0.0004973% | 0.0004806% |
| `inkling2_loop` | 29 | 14 | 110 | 35 | 0.002067% | 0.002269% |
| `k2_horizon` | 0 | 4 | 4 | 0 | 8.832e-05% | 0.0001236% |
| `kimi_linear` | 0 | 6 | 6 | 2 | 0.8598% | 0.823% |
| `lfm2` | 38 | 11 | 49 | 27 | 0.8891% | 0.8891% |
| `lfm3` | 8 | 2 | 10 | 8 | 0.0003829% | 0.001419% |
| `lfm3_audio` | 10 | 1 | 66 | 7 | 0.0006308% | 0.0006434% |
| `lfm3_vl` | 8 | 2 | 20 | 9 | 0.0004042% | 0.0002982% |
| `llama` | 15 | 6 | 21 | 2 | 0.8767% | 0.8911% |
| `moshi` | 0 | 2 | 2 | 1 | 3.077e-05% | 3.077e-05% |
| `muse_glimmer` | 27 | 9 | 58 | 27 | 0.002543% | 0.007197% |
| `muse_spark` | 15 | 8 | 43 | 17 | 0.001106% | 0.001318% |
| `nanbeige` | 0 | 2 | 2 | 0 | 0.9446% | 0.8851% |
| `nemotron_h` | 50 | 7 | 57 | 7 | 0.8062% | 0.8078% |
| `nemotron_labs_diffusion` | 0 | 2 | 4 | 0 | 0.8143% | 0.8143% |
| `nemotron_voicechat` | 2 | 10 | 99 | 0 | 0.8156% | 0.2959% |
| `qwen2` | 0 | 2 | 2 | 0 | 0.627% | 0.6118% |
| `qwen3` | 90 | 12 | 102 | 22 | 0.7171% | 0.9124% |
| `qwen3_5` | 50 | 7 | 129 | 56 | 0.9501% | 0.9501% |
| `qwen3_next` | 0 | 5 | 8 | 1 | 0.0001439% | 0.0001385% |
| `qwen3_vl` | 30 | 1 | 62 | 12 | 0.7583% | 0.7583% |
| `qwen3_vl_moe` | 1 | 1 | 4 | 2 | 0.9928% | 0.9928% |
| `qwen4_exp` | 32 | 12 | 133 | 35 | 0.07023% | 0.07025% |
| **All families** | 750 | 356 | 2,017 | 729 | 1.106% | 0.9928% |

## Independent checks on reference interpretation

- Gemma 4 checks use direct Transformers loads, full-prefix replay and the
  publisher candidate generator. They cover normalized target hidden states,
  fixed-position assistant queries and inclusive local history. Independent
  MXFP4 and NVFP4 decoding for the E2B assistants gives the same 50 tensors
  and reproduces all three proposal rows exactly. With the same retained
  keys, a change to publisher prefill chunking alone moves the last row
  by about 0.205% relative L2 without changing its greedy ID.
- Direct publisher checks cover the vision, waveform and projector paths,
  including the channel order of both Gemma audio convolutions. Joint
  DiffusionGemma forwards check the retained context on two refinement
  passes. Inkling 2 checks cover time-ordered short-convolution taps and the
  folded Markov head. Muse Spark checks retain both stored residual gains.
- Independent DeepSeek loads check all 64 V4 targets and 23 prediction probes.
  Maximum relative L2 between the two publisher paths is below 4.48e-6 for
  target rows and 7.70e-6 for prediction. Ties use source order after checking
  equality of the selected scores. The DSpark check uses actual predecessors.
  Full-prefix Qwen3.8-Flash-Next replay checks 45 inputs across nine layouts
  against cached and media probes within 1.28e-6 relative L2.
- For the Gemma 2 BF16 case, a direct load verifies all 25 parameter
  entries. Uncached joint and per-prefix forwards agree with the cached
  publisher within 4.8e-7 relative L2. The 1.106% Candle CPU residual is
  consistent with native BF16 activations. Widening only the lookup and
  matching state precision in a diagnostic run gives 4.09e-7 or less.
- For the Qwen3-VL BF16 GGUF and F16 projector, a direct Transformers load
  verifies all 99 parameter entries, including the tied head. An uncached
  forward agrees with the 10 cached image and video rows within 9.2e-7.
  All placements include a focused check of the 121 Qwen3 and Qwen3-VL
  GGUF cases with the primary checkpoint's text declaration.
- Additional MLX CPU loopback checks send prepared Qwen3-VL and Qwen3.5
  image and video features across two pipeline stages. They compare 40
  rows on the publishing rank with one or two tensor partitions. All
  greedy IDs agree. Maximum relative L2 is below 0.041%.
- NVIDIA's streaming PersonaPlex generator reproduces all 289 categorical
  rows. LiquidAI's encoder and codec checks include 48 discrete codes and
  19,200 PCM samples. Linux x86-64 Candle CPU checks under emulation pass
  40 cases, 77 inputs and 392 rows, including the compact LFM3 Audio case
  using the pinned non-MKL PyTorch spectral operators.
  The [validation guide](VALIDATION.md#generated-layouts) describes
  artifact layouts and the separate storage checks.

The catalog has 3,111 layout file declarations at 454 pinned revisions.
The [selection rules](VALIDATION.md#selecting-cases) cover primary and
companion artifacts. The baseline audit at `4efdf505d` verifies the
same publication inventory. Optional upstream header checks require
authentication for six cases across five repositories. These are Gemma 2
BF16, Llama 3.2 BF16, Muse Spark BF16 text and media, Muse Spark NVFP4
text and PersonaPlex BF16. Their generated comparisons run offline.

## Reproduction and limits

The local measurements use catalog SHA-256
`fc4ee2435e6e2961db32bde0de4ea65e4bd37c30180af4fb513fbf48a674c089`.
The current catalog has the same 1,106 case IDs and 2,017 required inputs,
with an `audio` dependency tag on all 124 audio probes. Its SHA-256 is
`f4334725c36c0190d70e9af208b014dd3d7a5221e7fbb2f0c8d4a6af8a31f608`.
Use the [generated checkpoint commands](VALIDATION.md#running-the-generated-catalog),
[pinned packages](generated_checkpoints/requirements.txt) and
[verified publisher sources](generated_checkpoints/publisher_sources.py).
Measurements use Rust 1.100.1, the conformance profile, Python 3.12.13,
PyTorch 2.15.0 and macOS 27.2.1 on Apple silicon. The reference always
executes on CPU with FP32 weights and activations in eager evaluation mode.
The full runs use seven Candle CPU workers, six MLX CPU workers and two
workers per Metal placement with `RAYON_NUM_THREADS=4`. The 20 exclusive
cases run singly within each placement. MLX CPU uses
`accelerate,distributed` and `--ring-loopback`.

Media probes share prepared host inputs and independently execute learned
components. The three VoiceChat admission cases include numerical probes.
Qwen3.5 GGUF prediction uses a native FP32 view decoded from the retained
tail. The publisher separately decodes the original GGUF. Direct execution
of an attached GGUF tail remains unverified. These local measurements cover
generated artifacts. The [CI workflow](../.github/workflows/generated-checkpoints.yml)
reports Linux CPU and macOS Metal results separately for each run. Released
weights, CUDA device execution and physical multi-GPU inference require
separate validation.
