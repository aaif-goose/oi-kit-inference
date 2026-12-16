# Generated checkpoint CPU results

Both CPU backends completed independent FP32 comparisons for **all 1,106
generated cases across 30 families**, including the three admission cases.
Each run covers **2,017 inputs**. Candle compares **10,320 rows** and MLX
compares **10,323**. Both runs have zero missing or broken references,
zero native observation errors and zero incomplete cases.

| Placement | Passed | Differed | Decision | Selection | Scores only | Failed inputs | Failed rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| Candle CPU | 391 | 715 | 404 | 1 | 310 | 1,274 | 5,273 |
| MLX CPU | 646 | 460 | 331 | 3 | 126 | 963 | 4,113 |

A case counts once per placement. The first applicable category determines
its priority. A decision change means a greedy ID or discrete codec output differs.
Selection means a candidate set differs while decisions agree. The last
category includes other score and tensor differences outside the [comparison
policy](VALIDATION.md#independent-acceptance).

Each run has 1,642 causal probes with full vocabulary scores at the final
prefill position and four teacher-forced cached positions. The other 375 inputs cover prediction,
refinement, categorical streams and component outputs. Each run compares
327 continuous tensors and 31 exact ID arrays.
Candle also compares 9,962 score vectors and MLX compares 9,965.
All 144 draft cases include a target comparison. There are 40
additional cached MTP inputs and 7 DSpark confidence probes.
For `flash-next-mlx-oq6e-mtp` the cached draft reaches the stop token after
one observed proposal on Candle. MLX observes four. Both compare seven
proposals on the ordinary draft input.

## Differences by family and storage

Of the 729 cases outside policy on at least one backend, 446 differ
on both, 269 only on Candle and 14 only on MLX.
The other 377 pass numerical parity on both. The format columns show
cases with a discrepancy over cases compared. SafeTensors includes MLX
packing. The last two columns count distinct cases across placements.

| Catalog family | Candle GGUF | Candle SafeTensors | MLX GGUF | MLX SafeTensors | Either differs | Changed decisions |
|---|---:|---:|---:|---:|---:|---:|
| `deepseek_v3` | 13/31 | 2/3 | 0/31 | 2/3 | 15 | 3 |
| `deepseek_v4` | 23/36 | 13/28 | 12/36 | 18/28 | 42 | 9 |
| `diffusion_gemma` | 5/5 | 9/9 | 1/5 | 9/9 | 14 | 8 |
| `gemma2` | — | 0/1 | — | 0/1 | 0 | 0 |
| `gemma4` | 158/174 | 173/173 | 65/174 | 173/173 | 331 | 232 |
| `glm4_moe_lite` | 22/57 | 2/11 | 0/57 | 2/11 | 24 | 3 |
| `gpt_oss` | 3/17 | 1/1 | 1/17 | 1/1 | 5 | 4 |
| `inkling` | 25/25 | 3/4 | 25/25 | 3/4 | 28 | 15 |
| `inkling2_loop` | 27/29 | 8/14 | 27/29 | 8/14 | 35 | 26 |
| `k2_horizon` | — | 0/4 | — | 0/4 | 0 | 0 |
| `kimi_linear` | — | 0/6 | — | 2/6 | 2 | 1 |
| `lfm2` | 27/38 | 0/11 | 0/38 | 0/11 | 27 | 1 |
| `lfm3` | 6/8 | 1/2 | 0/8 | 2/2 | 8 | 1 |
| `lfm3_audio` | 6/10 | 1/1 | 0/10 | 1/1 | 7 | 7 |
| `lfm3_vl` | 7/8 | 1/2 | 0/8 | 2/2 | 9 | 4 |
| `llama` | 2/15 | 0/6 | 1/15 | 0/6 | 2 | 0 |
| `moshi` | — | 1/2 | — | 1/2 | 1 | 1 |
| `muse_glimmer` | 24/27 | 1/9 | 7/27 | 3/9 | 27 | 10 |
| `muse_spark` | 11/15 | 6/8 | 0/15 | 6/8 | 17 | 5 |
| `nanbeige` | — | 0/2 | — | 0/2 | 0 | 0 |
| `nemotron_h` | 7/50 | 0/7 | 2/50 | 0/7 | 7 | 7 |
| `nemotron_labs_diffusion` | — | 0/2 | — | 0/2 | 0 | 0 |
| `nemotron_voicechat` | 0/2 | 0/10 | 0/2 | 0/10 | 0 | 0 |
| `qwen2` | — | 0/2 | — | 0/2 | 0 | 0 |
| `qwen3` | 21/90 | 0/12 | 1/90 | 1/12 | 22 | 4 |
| `qwen3_5` | 49/50 | 7/7 | 49/50 | 7/7 | 56 | 50 |
| `qwen3_next` | — | 1/5 | — | 1/5 | 1 | 0 |
| `qwen3_vl` | 11/30 | 1/1 | 0/30 | 1/1 | 12 | 4 |
| `qwen3_vl_moe` | 1/1 | 1/1 | 1/1 | 1/1 | 2 | 1 |
| `qwen4_exp` | 23/32 | 12/12 | 12/32 | 12/12 | 35 | 15 |
| **Total** | 471/750 | 244/356 | 204/750 | 256/356 | 729 | 411 |

## Priority and interpretation

1. **Changed decisions in 411 cases.** The largest groups are
   Gemma 4 (232), Qwen3.5 (50) and Inkling 2 (26). Candle changes greedy IDs in
   403 cases and MLX in 331. In `lfm3-audio-safetensors-bf16`,
   Candle changes eight of 48 LiquidCodec encoder codes. At the first
   difference, index 8, Candle produces 1204 and LiquidAI produces 1212.
2. **Different candidate sets in one additional case**, `flash-next-dflash2-gguf-bf16`.
   The three Flash Next DFlash2 layouts have 7 affected rows on Candle and 5 on
   MLX, including cases already counted under changed decisions.
3. **Scores or tensors only in 317 cases.** The numerical differences
   remain visible even where sampling decisions agree.

The results compare each backend with the publisher. Both sides of a
comparison use identical inputs. Across placements, 19 draft inputs differ
because the committed or proposed token IDs differ. The component report
records the actual IDs and input digest. Inspect the first divergent row
before comparing later scores.

DeepSeek V4 has an attention selection ambiguity. A separate replay of
DeepSeek's implementation agrees on all greedy IDs but changes a selected
key at tied zero indexer scores in eight of 64 cases. Equalizing masked
candidate widths in that diagnostic brings the two publisher outputs
within 4.40e-6 relative L2. Of the affected rows, 5 fall outside
policy on Candle and 6 on MLX. The totals use the unmodified
Transformers 5.27.0 selection. In five DeepSeek V4 GGUF cases these tied
positions account for the only failed row on both placements. All five
remain in the totals. A further MLX case, `deepseek-v4-gguf-mxfp4`,
also fails at a separate position. The measurements establish differences
without attributing their cause.

## Native conformance

| Native check | Candle passed / executed | MLX passed / executed |
|---|---:|---:|
| Cached versus full-prefix | 718/718 | 717/718 |
| Storage equivalence | 69/69 | 69/69 |
| Controlled sessions | 1,153/1,153 | 1,153/1,153 |
| Speculation | 150/150 | 150/150 |
| Residency | 1/1 | 1/1 |
| Realtime | 20/22 | 22/22 |
| Ring loopback | — | 9/9 |

Candle realtime generation returns no PCM for `lfm3-audio-gguf-q4-0` and
`lfm3-audio-gguf-q4-k-m`. MLX cached execution differs from full-prefix
execution for `deepseek-v4-gguf-mxfp4` on the fourth decode step. The two
native rows select token 29 and agree on the top five. Relative L2 is
0.0206202 against the 0.02 limit. All three have complete publisher
measurements. The native checks do not contribute to numerical parity.

## Reference checks

The validator accepts all 2,212 native logs. Removing required module
evidence from 309 probes per backend results in 618 rejected comparisons.
The following checks use the generated artifacts.

- Additional publisher generation, recomputation or operator checks on
  1,642 causal and 190 draft inputs agree on all 8,925 greedy IDs for the
  Candle replays and all 8,928 for MLX. The checks include 19 distinct
  MLX draft inputs covering 63 proposals. Maximum relative L2 is below
  1.50e-6 for causal rows and 1.02e-5 for draft rows.
- A second Transformers load of ten SafeTensors MTP fixtures reproduces
  all 226 state entries exactly, including locally stored prediction
  embeddings and readouts. The generated DeepSeek V3 block-FP8 case
  quantizes its prediction head. The published head is BF16.
- Changing an earlier prompt ID affects prefill and each of four cached
  steps for 877 probes. Resetting the reference cache at each of the
  four decode positions in turn is rejected for Llama 3.2 and Qwen3-Next
  text and Gemma 4 image, video and audio. Changing prepared media affects all 3,998
  rows across 796 inputs. At the publisher tower boundary all 48,656,040
  input values match in order. All 328 patch grids, 316 position arrays
  and 124 audio masks also agree. Each of 344 other component probes responds
  to a changed input. LiquidAI's complete codec forward reproduces all 48
  codes and 19,200 PCM samples from its separate encoder and decoder probes.
- LiquidAI's sampling loop reproduces all 396 depth score rows exactly.
  The NeMo streaming wrapper reproduces all 48 RNNT rows exactly, and
  the batch decoder agrees within 1.48e-7 relative L2 when primed with
  the same two zero inputs. The NeMo TTS backbone reproduces the cached
  states in a joint forward within 1.05e-6 relative L2.
- Streaming LiquidCodec reproduces offline decoding within 5.44e-6
  relative L2 over 211,200 samples. The full NeMo EAR forward reproduces
  the separate encoder latents and discrete codes exactly for all nine
  full geometries. EAR waveform comparisons use offline decoding on
  both sides, with the same window boundaries.
- All 136,738 physical tensor entries across 33 storage encodings are
  accounted for. The MLX CPU unpacker agrees exactly with the independent
  decoder across 270 cases and 8,053 packed matrices. All 69 native storage
  pairs also yield identical executed parameters and outputs in a publisher
  storage check. The independent GGUF decoder and portable scalar block
  decoder agree exactly on 26,592,936,064 values from 26,868 tensors in
  22 packed formats. These storage checks supply no reference scores.
  Separate Transformers and GGUF reader checks cover 19,584 translated
  state tensors across 334 GGUF cases.
- All 3,111 layout file declarations resolve at 454 pinned revisions.
  A supplemental SafeTensors check reads 353 weight indexes and 27 tensor
  headers. Five repositories require authentication (HTTP 401) for this
  optional inspection of six cases. These are Gemma 2 BF16, Llama 3.2 BF16, Muse
  Spark BF16 text and media, Muse Spark NVFP4 text and PersonaPlex BF16
  SafeTensors. Their generated artifacts run offline with pinned code.

## Reproduction and scope

The [catalog](generated_checkpoints/catalog.json) has SHA-256
`d45ecaa4b468aabc55578661a23f3c3aab0646b72e1b8416c196fd275579a472`. Use the
[CPU commands](VALIDATION.md#generated-checkpoint-coverage) with the
[package pins](generated_checkpoints/requirements.txt) and
[verified publisher sources](generated_checkpoints/publisher_sources.py).
Measurements use Rust 1.100.1, the conformance profile, Python 3.12.13,
PyTorch 2.15.0 and macOS 27.2.1 on Apple silicon. The reference runs in
evaluation mode with eager CPU FP32 operators and the actual encoded weights.

| Placement | Jobs | Elapsed | Peak publisher RSS | Peak combined RSS |
|---|---:|---:|---:|---:|
| Candle CPU | 8 | 50 min 26 s | 5.13 GiB | 15.95 GiB |
| MLX CPU | 4 | 36 min 14 s | 5.13 GiB | 13.20 GiB |

Both runs use `RAYON_NUM_THREADS=6` and serialize the 20 exclusive cases
per placement. MLX uses `accelerate,distributed` and `--ring-loopback`.
The timings include concurrent validation. Two independent samplers check resident memory
at two- and five-second intervals for exclusive cases, including mapped pages. Combined
RSS counts the native process and its publisher subprocess together.
The separate two-rank MLX loopback check peaks at 27.05 GiB
across the launcher and ranks. The full catalog needs enough memory for
a single exclusive case even at `--jobs 1`.

Qwen3.5 GGUF prediction probes exercise the retained tail through an
FP32 view derived by the native decoder. The publisher separately decodes
the original GGUF. Direct attached-tail execution remains unverified.
Media comparisons share prepared host inputs and independently execute
the learned components. These results cover generated configurations,
including compact dimensions and activation settings. Released weights
require separate acceptance.

A focused Metal check covers `qwen3-next-safetensors-bf16` and
`inkling2-mini-gguf-iq4-nl` on Candle and MLX. Both checkpoints have
complete measurements and numerical differences on each backend.
These probes are separate from the CPU totals. Full Metal, CUDA,
Linux execution and physical multi-GPU verification remain unmeasured
here.
