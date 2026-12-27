# Generated checkpoint numerical results

## Numerical calibration

The [stress and precision controls](VALIDATION.md#what-a-passing-case-establishes)
use Apple M3 Ultra, macOS 27.2.1, Rust 1.100.1, the conformance profile,
Python 3.11.18, CPU PyTorch 2.15.0 and Transformers 5.27.0.
The four placements each measure 1,437 rows across the same 31 stress cases.
The publisher input SHA-256 is
`1d38e14fb7b8d45d65dfa38310e7f0cb2f51dd22e27c1f0b554fb4fd75d3d494`.
Each failure below makes the strict run exit unsuccessfully.

| Placement | Passing families | Failed stress cases |
|---|---:|---|
| Candle CPU | 28/31 | Gemma2, LFM2, Qwen3 VL |
| Candle Metal | 29/31 | LFM2, Qwen3 VL |
| MLX CPU | 29/31 | LFM2, Qwen3 VL |
| MLX Metal | 28/31 | LFM2, Qwen2, Qwen3 VL |

LFM2 text row 2 and Qwen3 VL image row 4 change the greedy ID on all four
placements. Qwen2 text row 1 changes the greedy ID on MLX Metal. Gemma2 on
Candle CPU exceeds the relative L2 limit on text rows 0 and 5 and also fails
the storage-equivalence comparison.

The following maxima cover all five prefill positions and four cached
continuations. The [calibration manifest](generated_checkpoints/calibration.json)
pins model bytes and source moments. Columns give the largest native
relative L2 against the checked FP32 publisher, as a percentage. All
36 exactly widened comparisons pass, with a maximum below 0.0044%.
All 12 deep BF16 comparisons and all 12 published BF16 comparisons fail.
The wide LFM2 controls pass on all four placements.

| BF16 checkpoint | Shape | Candle CPU | Candle Metal | MLX CPU | MLX Metal |
|---|---|---:|---:|---:|---:|
| Qwen2.5 0.5B Instruct | Deep | 8.51 | 6.33 | 8.14 | 7.72 |
| | Wide | 4.93 | 7.27 | 4.93 | 4.11 |
| | Published | 10.87 | 10.87 | 10.87 | 10.87 |
| Qwen3 0.6B | Deep | 13.67 | 10.80 | 13.67 | 11.32 |
| | Wide | 3.34 | 3.11 | 4.16 | 3.82 |
| | Published | 3.30 | 2.23 | 4.32 | 3.00 |
| LFM2 350M | Deep | 2.33 | 2.33 | 2.33 | 2.33 |
| | Wide | 1.86 | 1.86 | 1.86 | 1.86 |
| | Published | 14.80 | 14.80 | 14.80 | 14.80 |

For the published LFM2 checkpoint, MLX Metal differs from the BF16
publisher by at most 0.0036% while the BF16 publisher itself differs
from FP32 by up to 14.80%. On the last cached step both BF16 executions
choose 509 and FP32 chooses 19192. Published Qwen2 and Qwen3 also differ
between MLX Metal and the BF16 publisher, by up to 9.45% and 3.65%.
These results apply to the pinned inputs and releases. CUDA and ROCm
measurements are unavailable.

## Compact catalog evidence

The compact catalog at `93ef8e8f0` has **1,106 cases across
30 families**. All 1,106 cases pass independent publisher comparison on
both CPU and Metal with Candle and MLX. Each placement measures **2,605
inputs and 104,798 model output rows**, plus **3,874 processor tensors**.
There are no missing inputs, reference errors, native observation errors
or conformance failures in these runs.

| Placement | Passed | Peak relative L2 | Highest-error output | Minimum cosine |
|---|---:|---:|---|---:|
| Candle CPU | 1,106 | 1.212% | `voicechat-generated-complete-gguf-f16`, voicechat row 2 | 0.9999273 |
| MLX CPU | 1,106 | 1.012% | `gemma2-safetensors-bf16`, text row 6 | 0.9999490 |
| Candle Metal | 1,106 | 0.9386% | `gemma2-safetensors-bf16`, text row 2 | 0.9999560 |
| MLX Metal | 1,106 | 0.9435% | `gemma2-safetensors-bf16`, text row 5 | 0.9999601 |

Row indices are zero-based. The [acceptance policy](VALIDATION.md#independent-acceptance)
requires relative L2 at most 2%, cosine similarity at least 0.999 and at
least four shared top-five IDs for vocabulary rows, or all candidates
when fewer than four are compared. Greedy IDs and sparse
candidate support must agree. Each of the 54 waveform comparisons also
checks an absolute bound of 0.05 per sample. The largest measured PCM
difference is 1.233e-06 across 398,808 samples per placement.

## Coverage per placement

- **Generation.** 2,190 causal inputs cover 93,721 full-vocabulary prefill
  rows and 8,784 teacher-forced cached rows. They include every prompt
  position, the ordinary final prefill and four decode steps, or six
  for VoiceChat. In total, including drafts and categorical outputs,
  104,369 rows have matching greedy IDs. There are also 398 continuous
  outputs and 31 exact arrays containing 2,094 discrete IDs.
- **Preprocessing.** 1,206 inputs use independent publisher processors on
  raw media in 380 cases. There are 374 visual and 135 audio cases with
  overlap. All 3,743 exact tensors match, including pixels, grids,
  timestamp text, masks, waveform blocks and Inkling codes. The remaining
  131 spectral tensors have peak relative L2 0.001263%.
  All 28 Inkling audio layouts agree on both the ordinary and quiet clips.
  The largest score error on their 728 audio rows is 0.0005587%.
  The 90 Gemma 4 audio layouts have a peak of 0.04599% over
  2,700 raw-audio rows. Alongside raw inputs, 101 probes isolate the
  learned towers with shared prepared features.
- **Drafts and cache boundaries.** All 144 draft cases also measure their
  targets. The 40 cached MTP inputs include direct execution of both
  attached Qwen3.5 GGUF prediction tails. Seven DSpark cases check confidence
  on live proposals as well as controlled hidden inputs. All 59 DeepSeek V4
  text cases check compression across the pooled selection cutoff.
- **Speech and codecs.** All 12 VoiceChat cases, including three admission
  fixtures, compare streaming RNNT rows, TTS decisions and reconstructed
  PCM. Nine full-geometry cases include raw PCM through the frontend and
  independent EAR encode/decode. LFM3 Audio SafeTensors includes a
  LiquidCodec round trip. Its ten GGUF codec companions contain decoders only.
- **Conformance.** There are 718 native cache checks, 72 storage comparisons,
  1,153 controlled-session checks, 150 speculative checks, 22 realtime
  checks and one residency check. MLX CPU also passes nine tensor-parallel
  and two pipeline-parallel Ring loopback checks. None contributes publisher rows.

## Error distribution

Each case counts once at its largest model output relative L2. Each lower
bound is inclusive. The last band includes the 2% limit.

| Placement | Below 0.01% | 0.01% to 0.1% | 0.1% to 1% | 1% to 2% |
|---|---:|---:|---:|---:|
| Candle CPU | 1,011 | 76 | 17 | 2 |
| MLX CPU | 1,022 | 68 | 15 | 1 |
| Candle Metal | 1,012 | 76 | 18 | 0 |
| MLX Metal | 1,022 | 66 | 18 | 0 |
| Worst across placements | 998 | 89 | 17 | 2 |

## Family and storage coverage

SafeTensors includes MLX formats. The error columns give the largest model
output relative L2 across both backends. Input and row counts are per
placement. The CPU baseline at `4efdf505d` counts a case once if either
backend fails its original acceptance checks. Those failures include
fixture and reference errors. In that baseline 411 cases change a
decision, 103 exceed 100% relative L2 and 25 fail below 2% relative L2.
These categories overlap. See the baseline with
`git show 4efdf505d:validation/generated-checkpoint-results.md`.
The current runs cover the additional processor, prefill and component
checks above.

| Family | GGUF | SafeTensors | Inputs | Rows | Baseline failures | CPU peak | Metal peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| `deepseek_v3` | 31 | 3 | 40 | 360 | 15 | 0.0003856% | 0.0003709% |
| `deepseek_v4` | 36 | 28 | 170 | 8,997 | 42 | 0.002633% | 0.002377% |
| `diffusion_gemma` | 5 | 9 | 32 | 256 | 14 | 0.004718% | 0.00494% |
| `gemma2` | 0 | 1 | 1 | 9 | 0 | 1.106% | 0.9435% |
| `gemma4` | 174 | 173 | 992 | 78,552 | 331 | 0.1818% | 0.1467% |
| `glm4_moe_lite` | 57 | 11 | 74 | 665 | 24 | 0.006055% | 0.006088% |
| `gpt_oss` | 17 | 1 | 18 | 162 | 5 | 0.0001271% | 0.0001126% |
| `inkling` | 25 | 4 | 122 | 1,297 | 28 | 0.0005683% | 0.0005977% |
| `inkling2_loop` | 29 | 14 | 110 | 1,069 | 35 | 0.06005% | 0.06037% |
| `k2_horizon` | 0 | 4 | 4 | 36 | 0 | 0.0001165% | 0.00017% |
| `kimi_linear` | 0 | 6 | 6 | 54 | 2 | 0.5868% | 0.6374% |
| `lfm2` | 38 | 11 | 49 | 441 | 27 | 0.8891% | 0.8891% |
| `lfm3` | 8 | 2 | 10 | 90 | 8 | 0.0003829% | 0.001419% |
| `lfm3_audio` | 10 | 1 | 87 | 604 | 7 | 0.000642% | 0.0006563% |
| `lfm3_vl` | 8 | 2 | 30 | 594 | 9 | 0.0004042% | 0.0004805% |
| `llama` | 15 | 6 | 21 | 189 | 2 | 8.84e-05% | 8.519e-05% |
| `moshi` | 0 | 2 | 2 | 305 | 1 | 3.077e-05% | 3.077e-05% |
| `muse_glimmer` | 27 | 9 | 67 | 874 | 27 | 0.0122% | 0.01828% |
| `muse_spark` | 15 | 8 | 50 | 743 | 17 | 0.001795% | 0.001777% |
| `nanbeige` | 0 | 2 | 2 | 18 | 0 | 0.9446% | 0.89% |
| `nemotron_h` | 50 | 7 | 57 | 513 | 7 | 0.8062% | 0.8078% |
| `nemotron_labs_diffusion` | 0 | 2 | 4 | 26 | 0 | 0.8143% | 0.8143% |
| `nemotron_voicechat` | 2 | 10 | 111 | 618 | 0 | 1.212% | 0.2959% |
| `qwen2` | 0 | 2 | 2 | 18 | 0 | 0.627% | 0.6118% |
| `qwen3` | 90 | 12 | 102 | 918 | 22 | 0.7426% | 0.9124% |
| `qwen3_5` | 50 | 7 | 186 | 3,605 | 56 | 0.001118% | 0.001115% |
| `qwen3_next` | 0 | 5 | 8 | 72 | 1 | 0.0001632% | 0.0001507% |
| `qwen3_vl` | 30 | 1 | 93 | 1,935 | 12 | 0.8889% | 0.8684% |
| `qwen3_vl_moe` | 1 | 1 | 6 | 108 | 2 | 0.05858% | 0.0586% |
| `qwen4_exp` | 32 | 12 | 149 | 1,670 | 35 | 0.0702% | 0.07022% |
| **All families** | 750 | 356 | 2,605 | 104,798 | 729 | 1.212% | 0.9435% |

## Reference cross-checks

- Direct CPU FP32 Transformers loads of Kimi Linear BF16 and MLX affine4,
  TinyLlama BF16, Qwen3-VL MoE split experts BF16 and Qwen3.5 MoE FP8
  use independent name and scale conversion. Joint and individual uncached
  prefix forwards reproduce the cached reference on 49 rows with matching
  greedy IDs and relative L2 below 5.8e-7. The corresponding probes cover
  early prompt rows and a cached step after frame selection.
- The Gemma 2 BF16 direct load accounts for 25 parameter entries. The
  uncached joint and individual prefix checks agree with the reference
  within 4.8e-7 relative L2. The 1.106% Candle CPU residual is consistent
  with native BF16 activations. Widening the lookup and matching state
  precision in a Candle CPU diagnostic gives at most 4.09e-7 relative L2.
- Direct Gemma 4 loads and the publisher candidate generator cover target
  normalization, fixed assistant positions and local history. Independent
  MXFP4 and NVFP4 decoding for E2B assistants reproduces the same 50 tensors
  and all three proposal rows exactly. Changing prefill chunk size with
  the same retained keys can move the final publisher row by about 0.205%
  relative L2 with the same greedy ID. The Unified projector comparison
  restores interleaved RGB for both planar weights and affine vectors.
  The publisher checks both Gemma audio convolution channel orders.
  Joint DiffusionGemma forwards cover two passes with retained context.
- Direct checks of the Qwen3-VL BF16 GGUF and F16 projector account for 99
  parameters, including the tied head. An uncached forward agrees with ten
  cached image and video rows within 9.2e-7 relative L2. Inkling 2 checks
  cover short-convolution tap order and folded Markov weights. Muse Spark
  checks include both stored residual gains.
- Independent DeepSeek loads check 64 V4 targets and 23 prediction probes.
  Maximum relative L2 between the publisher paths is below 4.48e-6 for
  target rows and 7.70e-6 for prediction. Ties use source order after
  checking equality of the selected scores. Full-prefix Qwen3.8-Flash-Next
  checks cover 45 inputs across nine layouts within 1.28e-6 relative L2.
  NVIDIA's streaming PersonaPlex generator reproduces 289 categorical rows.
- MLX CPU loopback checks send Qwen3-VL and Qwen3.5 image and video features
  through two pipeline stages. The 40 rows on the publishing rank with one
  or two tensor partitions agree within 0.041% relative L2, with matching
  greedy IDs. The attached Qwen3.5 predictor also runs across two pipeline
  stages under the ordinary budget and residency checks.

## Measurement and reproduction

The Apple silicon full runs at `93ef8e8f0` use macOS 27.2.1, Rust 1.100.1,
the conformance profile, Python 3.12.13 and PyTorch 2.15.0. Candle CPU
uses six jobs, MLX CPU five and each Metal placement two. The 20 exclusive
cases run singly per placement with `RAYON_NUM_THREADS=4`. MLX CPU uses
`accelerate,distributed` and `--ring-loopback`.

Across all four placements, the replay digests, processor measurements,
model row metrics and decisions match those at `8dedd4ab8`. A separate
calculation using the recorded metrics and IDs reproduces each acceptance
decision for model rows and processor tensors.

A focused Candle CPU run at `069cad5f8` checks the ARM scheduling of small
mixed BF16 projections. All 269 cases pass with the same input digests,
20,359 model row results and 810 processor measurements as the full
run. The selection includes all 152 cases naming BF16 in their catalog
entries, all 144 draft cases and all 29 Inkling cases, with overlap.

The catalog SHA-256 is
`8fc6f63740de2289d805863fd9551ef548f119c6bc2456a45b96e906ffa1c698`.
All four [input digests](VALIDATION.md#reading-results) agree at
`d5ea14f546f7e14b41a4af18f7f93696d72517f4d736820e48cb6845db0c61c7`.
The digest covers replay and native processor tensors. Artifact paths
and model outputs are excluded. Both sides of an individual comparison
read the same generated weights.

Linux x86-64 CPU checks under emulation at `93ef8e8f0` cover 169 Candle
cases across all 30 families. All 538 inputs, 9,479 model rows and 395
processor tensors pass. The largest model relative L2 is 1.106% for
Gemma 2 BF16. The selection includes a full-geometry VoiceChat F32 case
and LFM3 Omni BF16. MLX also runs 30 of those cases, including the seven
Inkling cases sensitive to host arithmetic. Both backends pass all 792
model rows and 74 processor tensors in the shared selection.

Grouping the 2,605 inputs by role, request digest, processor class and
the names, shapes and native digests of prepared tensors gives 281
distinct replays, including 69 with raw media and processor outputs.
Each group has a matching Linux Candle case. The Linux input digests
agree with the corresponding selections on all four macOS placements.
Multiple weight layouts share replays, so Linux numerical coverage
remains a subset of the catalog.

An overlapping 71-case Linux Candle sample covers all 28 Inkling audio
layouts and all 40 combinations of processor, role and prepared tensor
identity. The samples together cover 189 distinct Linux Candle cases.
Generic and hardware fused multiply-add dispatch for Candle packed
projections give matching metrics on all 645 rows in 25 Linux cases.

A separate check of the seven Inkling cases and two mainline Inkling 2
DSpark GGUF cases verifies the generated weights on macOS and Linux.
All 13 distinct artifacts match, using SHA-256 over complete GGUF
files and over sorted names, types, shapes and tensor digests for
SafeTensors. The catalog-wide input digest does not cover weight bytes.

The [validation guide](VALIDATION.md#generated-layouts) covers storage
layouts and [case selection](VALIDATION.md#selecting-cases). The
[CI workflow](../.github/workflows/generated-checkpoints.yml) reports
Linux CPU and macOS Metal results separately for each run.
Use the [catalog commands](VALIDATION.md#running-the-generated-catalog),
[pinned packages](generated_checkpoints/requirements.txt) and
[verified publisher sources](generated_checkpoints/publisher_sources.py).
References run on CPU with dense FP32 weights and activations in eager
evaluation mode. The check starts with supplied prompt IDs. Tokenization,
arbitrary long rollouts, released weights, CUDA, ROCm and physical
multi-GPU execution need separate evidence.

The catalog identifies 3,111 layout file declarations at 454 pinned
repository revisions. Optional upstream header checks require authentication
for Gemma 2 BF16, Llama 3.2 BF16, Muse Spark BF16 text and media, Muse
Spark NVFP4 text and PersonaPlex BF16. Their generated comparisons run
offline.
