# Checkpoint validation tools

Choose a checkpoint, modality and placement from the [model support matrix](../doc/model-support.md#family-matrix). Each linked family validation record identifies the reference revision and the cases actually measured. Use the local Hugging Face cache or a mounted volume for checkpoints and a separate output directory outside the repository for score tensors.

The text-checkpoint path uses three artifacts:

1. `checkpoint_probe` runs oi-kit-inference and writes JSON metadata plus F32 logits in
   SafeTensors. Its timing report records end-to-end wall time through exact
   backend completion; tensor readback and artifact serialization are excluded.
2. `reference_runner.py` runs Transformers with the probe's exact prompt and
   cache-feed token IDs.
3. `oi-kit-inference-parity`, built from `oi-kit-inference-evaluation`, checks input identity,
   finiteness, relative L2, cosine similarity, top-k overlap, and unambiguous
   argmax agreement through the same general parity engine used by other
   backends and modalities.

Install the shared runner in a clean Python 3.15.3 environment. Its wheel lock
selects PyTorch 2.16.0. Family validation records specify their own reference
versions when reproducing published scores.

```bash
python -m pip install --require-hashes --only-binary=:all: -r validation/requirements.txt
```

The family references use uv 0.14.0 and a lock for Apple Silicon and Linux
x86-64 in
[reference-environments](reference-environments/pyproject.toml). Select the
group for the recorded comparison. For example, the following environment
runs the Gemma 2 fixtures with Transformers 4.48.3. Other groups cover GLM-4.7-Flash, Phi-4,
LFM3, Muse Spark, component and prefill validation, Qwen3.5 MLX, DiffusionGemma
and both Inkling references. Muse Spark requires Python 3.11.
The `moshi-mlx` group supplies the native Moshi fixture exporter on Apple
silicon with Python 3.12. The `shieldstral` group supplies Mistral Common
with image support for Python 3.13.

```sh
UV_PROJECT_ENVIRONMENT=/tmp/gemma2-reference uv sync --locked --project validation/reference-environments --only-group gemma2 --python 3.11.18
. /tmp/gemma2-reference/bin/activate
```

## Compare checkpoint scores

Use the same checkpoint, prompt IDs and cache-feed IDs for both runs. For quantized weights, use a reference that reads the same encoded artifact or decodes its exact bytes. The family record supplies the device, reference exporter and tolerance. Given two exports called `native.json` and `reference.json` in `$SCORES`, run the shared comparator from the workspace root. This example uses a 2% relative L2 limit and a minimum top-five overlap of four.

```sh
cargo run --locked -p oi-kit-inference-evaluation --bin oi-kit-inference-parity -- \
  --actual "$SCORES/native.json" --reference "$SCORES/reference.json" \
  --relative-l2-max 0.02 --cosine-similarity-min 0.999 \
  --top-k 5 --top-k-overlap-min 4 --output "$SCORES/comparison.json"
```

Each report names its own tensor file. Relative paths resolve from the report
directory. Keep the two exports in separate files, even when comparing identical
scores. The comparator rejects ambiguous paths and aliases of the same file.
Probe and reference outputs must be separate from replay inputs and their
tensor payloads. Even with `--overwrite`, the comparison output must be separate from both
reports and both tensor files. For older reports that repeat the output directory in a relative path, verify
the payload and set `output.tensor_file` to its basename before comparison.

Prefill contains the final score row or one row per prompt token. Decode has
one row per fed token and the same vocabulary width as prefill. Token arrays
in the sidecar must agree with the JSON report. Token IDs fit in u32. Identity
fields and tensor names must be unique. Declared token counts, tensor shapes
and data types must match the export. Each recorded greedy ID must
select a maximum in its own score row, including tied maxima. Argmax agreement uses
the recorded choice on the final prefill and each decode row when available.
Score-only rows use index order for ties. The reference score margin determines
whether agreement is required. Check the family
record for additional media or speculative acceptance criteria. The comparator
exits 0 on success, 1 for a comparison failure, and 2 for an invalid invocation
or artifact.

### Qwen3 text readout

These runs compare the final prompt row and four cached predictions over
151,936 logits each. The references run the publisher's Qwen3 equations
in evaluation mode with eager CPU FP32 operations. The environment uses
Python 3.11.18, PyTorch 2.15.0, Transformers 5.27.0, safetensors 0.8.0
and gguf 0.19.0. The independent [decoder](../oi-kit-inference-evaluation/scripts/gguf_fp32_reference.py)
and [GGUF mapping](generated_checkpoints/gguf_text.py) are pinned at
`cd9303bba7b7ccdf757839e08ddd74fc3956dc4c`. Each conversion supplies its
configuration and all weights. The official file ties the projection to
the embedding. The bartowski file has a separate output weight. The runner
loads the translated state strictly.

* `QWEN` is [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca).
  The SHA-256 hashes of `config.json` and `model.safetensors` are
  `660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd`
  and `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`.
* `OFFICIAL` is [Qwen3-0.6B-Q4_K_M.gguf](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/1eaf4d9657fe65ad10a51eab76a8db5b363bddaa).
* `GGUF` is [Qwen_Qwen3-0.6B-Q4_K_M.gguf](https://huggingface.co/bartowski/Qwen_Qwen3-0.6B-GGUF/tree/7bcae0bc7b0606f1e948f8cdb31b98a2c10635db).
  The command checks both GGUF artifact hashes before decoding.

Use an empty off-tree `OUT` directory. Run each comparison independently
to retain the failing reports as well as the passing ones.

```sh
cargo build --profile conformance -p oi-kit-inference --no-default-features \
  --features candle-metal,mlx,metal,tensor-capture --example candle_gguf_reference --example checkpoint_probe
examples=target/conformance/examples
for layout in official q4 dense; do
  ck="$QWEN"
  set --
  if [ "$layout" = official ]; then
    ck="$OFFICIAL"
    set -- --gguf-sha256 b0638f08417a2d3c8652760462eb5407c6e30173cf9608ad0820757a281eea0e
  elif [ "$layout" = q4 ]; then
    ck="$GGUF"
    set -- --gguf-sha256 9acfc1e001311f34b4252001b626f2e466d592a42065f66571bff3790d4e1b14
  fi
  "$examples/checkpoint_probe" --model "$ck" --device gpu --warmup-runs 0 \
    --input-ids 151644,872,198,3838,374,279,6722,315,9625,30,151645,198,151644,77091,198 \
    --teacher-forced-ids 151667,198,32313,11 --output "$OUT/mlx-$layout"
  OMP_NUM_THREADS=8 python validation/qwen3_readout_reference.py \
    "$ck" "$OUT/mlx-$layout.json" "$OUT/replay-$layout" "$@"
  for device in cpu:0 metal:0; do
    "$examples/candle_gguf_reference" --device "$device" "$ck" "$OUT/replay-$layout.safetensors"
  done
  cargo run --locked -p oi-kit-inference-evaluation --bin oi-kit-inference-parity -- \
    --actual "$OUT/mlx-$layout.json" --reference "$OUT/replay-$layout.json" \
    --output "$OUT/comparison-$layout.json"
done
```

On M3 Ultra, the limits are relative L2 ≤ 0.02, cosine ≥ 0.999,
at least four common top-five IDs and matching argmax.

| Backend | Artifact | Maximum relative L2 | Minimum cosine | Minimum overlap | Passing rows |
|---|---|---:|---:|---:|---:|
| Candle CPU | Qwen Q4_K_M | <0.000006 | >0.999999 | 5 | 5/5 |
| Candle Metal | Qwen Q4_K_M | <0.000006 | >0.999999 | 5 | 5/5 |
| MLX Metal | Qwen Q4_K_M | <0.000006 | >0.999999 | 5 | 5/5 |
| Candle CPU | bartowski Q4_K_M | <0.000006 | >0.999999 | 5 | 5/5 |
| Candle Metal | bartowski Q4_K_M | <0.000006 | >0.999999 | 5 | 5/5 |
| MLX Metal | bartowski Q4_K_M | <0.000006 | >0.999999 | 5 | 5/5 |
| Candle CPU | BF16 | 0.039201 | 0.999233 | 5 | 3/5 |
| Candle Metal | BF16 | 0.038322 | 0.999354 | 4 | 3/5 |
| MLX Metal | BF16 | 0.062412 | 0.998386 | 4 | 2/5 |

BF16 fails score acceptance on all three devices. All five greedy IDs
agree with the reference for each artifact. The first four IDs are
`151667 198 32313 11`. The fifth is `279` for BF16 and the official
Q4_K_M, and `773` for the bartowski Q4_K_M. Separately, comparing the
decoded references with the original BF16 weights in FP32 measures
conversion drift. The official file gives maximum relative L2 0.525478
and minimum cosine 0.856027. The bartowski file gives maximum relative
L2 0.516457 and minimum cosine 0.860142.

## Generated checkpoint coverage

The [catalog](generated_checkpoints/catalog.json) identifies each generated
case, the pinned end-user publications that determine its layout and the
required `reference_inputs`. CI generates weights locally. These results
describe the generated artifacts. Released-payload acceptance uses separate
fixtures and measurements. The [generated results](generated-checkpoint-results.md)
give measured coverage by family and storage format.

### What a passing case establishes

A pass covers the specified weights, shapes, inputs, execution path and device.
The compact catalog exercises published layouts and companion roles. Its small
matrices, short stacks and synthetic weights can leave rounding errors small
even when the full model changes its prediction. Three complementary probes
measure this sensitivity.

- `run.py --stress` uses one execution recipe per family from `stress_cases`.
  The planner rejects missing families, duplicates and admission-only selections.
  Dense matrices use a triangular distribution with rare larger coefficients
  and standard deviation proportional to the inverse square root of the input
  width. Packed affine matrices exercise both endpoints of each group with
  corresponding scales and biases. The native runner must report generating
  stress matrices. The ordinary publisher, processor, cache, storage and
  decision checks still apply to every selected input. `--include-stress`
  runs the compact case and the stress replay together on the same shard.
  The replay carries the suffix `.stress` in logs and reports.
- [Dense calibration](generated_checkpoints/calibrate.py) uses the pinned
  [geometry and population statistics](generated_checkpoints/calibration.json)
  for Qwen2, Qwen3 and LFM2. Independent normal draws use seed 173 and
  per-parameter means and standard deviations pooled across layers. The deep
  profile keeps the layer count and divides widths by eight, rescaling matrix
  standard deviations for the smaller reductions. The wide profile retains
  production reduction widths for three layers. Both use a 512-token vocabulary
  and round weights to BF16 before exact FP32 widening. Each generated
  checkpoint runs a five-token prompt and a seeded 126-token prompt.
  Four teacher-forced steps follow each prompt, taking the longer sequence
  through 128 positions. The publisher bundle shares the checkpoint across
  both prompts and binds each score file to the exact input IDs. These controls
  approximate scales and accumulation depth. They cannot reproduce learned
  correlations or establish parity for the published model.
- A release replay verifies the configuration, tokenizer files and weight
  SHA-256 values against the catalog publication and recomputes the role
  statistics. The observations include all prefill rows and cached steps with
  the same teacher-forced IDs. Only the release replay requires published
  checkpoint bytes.

The dense comparison uses the shared native text driver and checkpoint
logit policy. The CPU FP32 publisher runs the existing checked reference
with verified parameter bindings. The BF16 publisher uses the same pinned
Transformers equations and CPU eager execution with a clean loading report.
The precision labels describe the parameter and execution requests. Individual
operators can accumulate or promote internally.

| Comparison | Meaning |
|---|---|
| `native_vs_fp32` | FP32 activations with original BF16 weights against the FP32 publisher |
| `widened_vs_fp32` | Native FP32 execution on exactly widened weights against that target |
| `native_vs_bf16` | Eager BF16 activations on those same weights against the BF16 publisher |
| `publisher_bf16_vs_fp32` | Precision drift inside the independent publisher, reported separately |

The BF16 replay uses ordinary inspection. The compact and stress cases and
the FP32 replay explicitly request FP32 on those same BF16 artifacts.
The calibration probe checks the score dtype before readback. All three
native comparisons independently require the same checkpoint tolerances,
top-five overlap and exact greedy IDs. Missing or incomplete runs fail. The two publishers can legitimately
choose different tokens on the same inputs.

### Independent acceptance

Each input runs the publisher model or its Transformers implementation on
CPU with FP32 weights and activations, in evaluation mode with eager
operators. [Package pins](generated_checkpoints/requirements.txt) and
[verified source revisions](generated_checkpoints/publisher_sources.py)
identify the implementations. Nanbeige uses an isolated Transformers 4.48.3
installation. Other Transformers adapters use 5.27.1. Setup stages publisher
files outside the checkout. The adapters check their SHA-256 digests before
executing the verified source bytes. Strict loading checks named parameters
against the supplied tensors, including aliases. When Transformers handles
layout conversion, its loading report must be clean. Each probe tracks
verified parameters through module calls and streamed layer replacement.
Transformers conversion explicitly disables Hub kernel substitution and
rejects a converted model with kernels enabled.
Forward hooks reject unverified parameters and check for dense CPU FP32 tensors,
evaluation mode and eager attention. For each input the runner checks the
observed publisher modules. Drafts require target context and prediction
calls in the same probe. Speech requires the encoder and its projection or
perception wrapper. TTS requires the character, subword and language models.
A language forward alone cannot satisfy a media, speech or draft probe.
The runner also rejects incomplete, malformed or nonfinite rows.

The native process supplies the artifact paths and probe inputs. It keeps
observed scores private. It checks the SHA-256 of the request bytes read
by the publisher, including the temporary paths, and verifies the returned
replay IDs before comparing results. The reference loads the generated shards and
companions, including per-module scales and biases. It decodes packed weights
from those bytes, reverses converter transforms, and checks parameter bindings
against the publisher model. GGUF uses the [shared FP32 decoder](../oi-kit-inference-evaluation/scripts/gguf_fp32_reference.py)
and independent decoding for additional formats. Learned towers, projections,
hidden states and caches are computed separately.

Image and video probes start from packed RGB8 and the original frame
sampling request. Transformers selects frames and performs resize, rescale,
normalization, patchification and padding. Native pixels, grids, extents
and positions must match exactly. The publisher expands placeholder
spans for the language prompt. The adapter checks their lengths and the
framing IDs declared by Gemma and Qwen-style configurations. Causal
video probes use both consecutive frames and four frames sampled from six
at 1.5 fps. The expanded prompt and cached continuation must fit the
publisher's declared text context. Gemma selects the start of each
interval. Qwen and LFM round an inclusive FP64 grid to even, while Muse
truncates an inclusive FP32 grid. For each of these probes and for diffusion
video, timestamp and separator text must also match byte for byte before
tokenization.
The publisher processes each clip with its original whole-video grid.
Only the observation splits the grid into timestamped groups for comparison.
Tokenization and the surrounding prompt IDs remain shared inputs.
Media-conditioned drafts use the same raw pixel checks. Gemma 4 GGUF
uses aligned variable-resolution images. For Unified projectors the reference converts both planar patch
weights and affine vectors back to RGB and feeds interleaved pixels to
Transformers. Only the pixel observation uses the stored planar order.

Raw audio and LFM3 speech probes start from mono PCM. The native process keeps
its prepared tensors private during these probes. The publisher runs its own feature extractor
and feeds those results into its model. Acceptance requires both the
processor tensors and the model outputs. Shapes, masks, waveform blocks
and discrete Inkling IDs must match exactly. Continuous spectral features
use the checkpoint relative L2 and cosine limits. The component report
records the processor class, tensor shapes and metrics separately from
vocabulary and activation rows.

The additional `audio-prepared` (Gemma 4) and `speech-prepared` (LFM3)
probes replay native features through the same independent learned towers.
These isolate projection and model errors from small spectral differences.
Each requires its own measurements alongside the mandatory raw PCM probes.

Gemma 4 and Inkling use 4,096 samples at 16 kHz. A second 4,097-sample
`audio-tail` probe checks the final partially padded window. The Inkling
tail clip attenuates the signal by a factor of 4,096 to exercise quiet bins.
Inkling floors spectral power before taking the magnitude and floors mel
energy again before the logarithm. Inkling and LFM3 speech use the same
non-MKL PyTorch spectral operators as LiquidCodec. Gemma 4 uses Google's additive mel
floor and pads the waveform to a multiple of 128 samples for both GGUF
and SafeTensors. Gemma 4 Unified packs waveform blocks directly. Muse
Spark uses 3,841 samples at 24 kHz. LFM3 compares Liquid's published
feature extractor, encoder and projector on the same 8,400 samples.

Generated signals use Rust `libm` trigonometry at FP32 phases. The ordinary
host processor and codec share explicit FP32 real FFT butterflies and a
periodic Hann polynomial for PyTorch windows. The 400, 512, 1,280 and
1,600 sample transforms keep the same operation order across hosts.
Generic x86-64 builds use hardware fused products for the transform
stages and window on x86-64-v3 CPUs. The fallback uses the same
explicit FP32 fused products. This keeps low-power bins reproducible
during dMel quantization. The
clamped HTK transform uses explicit radix-2 butterflies. Other lengths
outside the supported real factorizations use RustFFT's host planner.

- Causal inputs compare full-vocabulary rows at every prompt position and
  four teacher-forced cached decode steps, or six for VoiceChat. This includes
  media slots, framing tokens and timestamp text. For sessions that ordinarily
  project only the final position, a separate native prefill on fresh state
  supplies earlier rows. The final row and cached steps use the ordinary
  production route. One full publisher forward supplies the entire prompt.
  The publisher runs the same continuation IDs even after a greedy
  disagreement. The adapter checks the publisher cache length after prefill
  and each decode step. PyTorch selects the publisher
  greedy ID from each FP32 row. Each row requires exact greedy ID agreement
  and the checkpoint parity policy, including relative L2 at most
  0.02, cosine similarity at least 0.999 and at least four shared top-five IDs.
  Ordinary text and VoiceChat use prompt `[1, 17, 7, 4, 17]`. VoiceChat
  uses continuation `[21, 12, 31, 4, 32, 31]` to cross the first zero
  embedding row and return to the last populated row of the large sparse
  fixtures. Compact VoiceChat uses the same IDs with dense weights. DeepSeek V4
  text uses 129 IDs, each position from 1 to 129 modulo 64, to activate
  both compression ratios. Its `pool-transition` probe checks the earlier
  prefix of nine IDs and feeds IDs 10 through 13 into the cache. The third
  ratio-four window first exceeds the two selected slots at ID 12.
  Speculative target probes append
  `[5, 6, 8, 41, 12, 31, 33, 14]` to the ordinary prompt. These probes
  and media generation use continuation `[21, 12, 31, 4]`. LFM3 Audio
  and Omni text use prompt `[1, 0, 62, 61, 60]` and continuation
  `[0, 61, 62, 60]`.
- Media probes include the tower and projector in the publisher forward.
  Liquid Omni compares vision and projected outputs using both raw RGB
  (`omni-image`, `omni-video`) and isolated tower inputs (`vision-image`,
  `vision-video`), separately from speech and language. Companion-only draft cases also run
  a target prefill and cached decode. Single-token predictors advance the
  publisher target and prediction caches along the committed tokens, comparing
  each observed proposal position. The additional `draft-cache` input uses
  controlled choices to exercise accepted proposals and bonus tokens even
  when ordinary generation reaches EOS early. The observation contains the
  full scores before token selection. The reference receives the committed
  prefix at each verified position. Block assistants compare the first
  tentative block with identical anchors and teacher-forced predecessors.
  DFlash2 includes both acceptance and rejection probes. Candidate masks
  must agree exactly before a sparse vocabulary comparison can pass. For
  tied logits the publisher's unsorted top-k can select different IDs
  across CPU libraries. The adapter resolves equal logits in vocabulary
  order and verifies that every selected ID still yields the exact value
  returned in that slot by PyTorch. The publisher then applies its
  transition scores and selects the greedy candidate.
- Transformers supplies the MTP layers and caches for the single-token
  predictors other than DeepSeek V4. Qwen3.8-Flash-Next uses per-stream
  hidden normalization and a zero-based cache for physical QSA compression
  slots with the predictor's shifted rotary positions. The DeepSeek publisher
  supplies its V4 MTP and DSpark blocks, with dense eager attention and
  hyper-connections from Transformers. The pinned Qwen and DeepSeek V4
  compression indexers use their deterministic top-k option so tied keys
  keep their source order across prefill and incremental execution.
  The DSpark Markov head consumes the anchor followed by the sampled
  predecessors. DeepSeek's `confidence-live` probe captures the unnormalized
  proposal residual and each predecessor embedding from the same controlled
  draft block. The publisher reconstructs both from the prompt and proposal
  IDs. The separate `confidence` input isolates the auxiliary projection
  with eight pairs of hidden states and Markov embeddings.
  Inkling 2 uses the SGLang draft implementation co-authored by Thinking
  Machines and evaluates the published kernel bodies with eager CPU tensor
  operations. Its Markov sampler uses SGLang's PyTorch implementation.
  DFlash uses the Transformers Glimmer assistant or the pinned Z Lab
  implementation with the applicable publisher capture convention.
- Prediction layers use the target embedding and readout only when the
  artifact shares them. Transformers' default MTP loader reties both after
  loading. The adapter binds a separately stored prediction vocabulary to
  the MTP module without changing the target. For example, the GLM-4.7-Flash
  NVFP4 conversion stores an FP8 target head and a BF16 prediction head.
  The generated DeepSeek V3 cases share the target embedding and exercise a
  separate head. The synthetic block-FP8 schema encodes this head with its
  own inverse scales. The published DeepSeek V3 checkpoint retains a BF16
  copy of the head and a redundant embedding. Generated acceptance measures
  the encoded fixture, including its distinct prediction weights.
- DiffusionGemma compares raw refinement rows on a fixed canvas and advances
  a second pass with a fixed conditioning distribution. Its SafeTensors
  cases also exercise vision on a single image and a video. Both sides
  process the sampled frames as timestamped images with the same token IDs.
  Nemotron-Labs Diffusion compares a transient masked block against the same
  committed prefix.
- Moshi and PersonaPlex compare text and depth logits on each categorical
  frame. Transformers Moshi includes the current frame in its window in
  addition to the MLX checkpoint's count of past frames. PersonaPlex uses
  NVIDIA's streaming model, initial symbols and delay alignment for the raw
  user channels. Compilation is disabled. PyTorch attention uses only its
  FP32 math implementation.
- LFM3 Audio compares speech encoder and projection outputs, depth logits,
  feedback embeddings and decoded PCM with LiquidAI's implementation.
  The SafeTensors artifact also includes the codec encoder. Both implementations
  encode the same 7,250 samples and decode their own 48 codes to 7,680 samples
  including final-frame padding. The GGUF codec companions contain only the
  decoder. The encoder's phase normalization amplifies differences in nearly
  silent frequency bins.
  The reference uses PyTorch's non-MKL FP32 operator choices for this
  analysis. On Linux x86-64 the CPU wheel selects MKL by default. A
  [scoped CPU registration](generated_checkpoints/pytorch_spectral.py)
  supplies the wheel's SLEEF cosine and the [pinned PocketFFT transform](https://github.com/pytorch/pytorch/blob/3136e671b6655d0fc6b0ac390914ce030fdb473c/aten/src/ATen/native/mkl/SpectralOps.cpp#L276-L302)
  for that request. PyTorch constructs the window and STFT frames.
  LiquidAI runs the full encoder and code selection on the original PCM.
  The reference checks the PyTorch revision, source digest, operator
  arguments and execution of both kernels.
- VoiceChat compares Nemotron-H vocabulary rows, NeMo speech features,
  RNNT and function logits, TTS states and decisions, and EAR decoder PCM.
  The streaming perception and RNNT driver also processes five consecutive
  frames. Full artifacts start from 6,400 PCM samples (`frontend-rnnt`).
  Compact artifacts begin at 33 mel rows (`speech-rnnt`). NeMo uses its
  streaming configuration and cached Conformer forward and sends its own
  unprojected encoder outputs to its predictor and joint. On macOS, oneDNN
  cannot create the FP32 LSTM primitive. Each predictor call uses PyTorch's
  native LSTM and restores the backend settings before joint scoring.
  The first four frames use
  labels `[1, 3, 2, 4]`, one per frame followed by blank. The fifth uses
  blank alone. All nine vocabulary rows and greedy IDs are compared.
  Both TTS runs use the same
  mixture draws and noise. They compare the logits before sampling and
  require all 31 final code IDs to match. Each side decodes its own generated
  frame with EAR's finite-sequence decoder. The 1,764 reconstructed samples
  must pass the same waveform limits as the standalone codec. Full geometries include
  frontend and codec encoder observations, even for admission workloads.
  As with LiquidCodec, the `codec-encode` comparison observes the encoder
  latents, exact codes and reconstructed waveform without sharing intermediate
  tensors. Each EAR decoder receives its own 93 codes and emits 5,292 samples.
  Their separate `codec-control` probe sends three frames through the
  publisher's control-code replacement and the waveform decoder. All 93
  codes must match exactly, and the 5,292 PCM samples must pass the waveform
  comparison. Tensor comparisons retain the relative and cosine bounds.
  Waveform error is also bounded by 0.05 per sample. Discrete codec IDs require equality.

### Reading results

`results.json` retains per-input measurements, including row widths, metrics,
greedy IDs and failed-row counts. Each measurement records the PyTorch
and Transformers versions and the number of forward calls for each module
class observed during the publisher probe. A case counts as independently
compared only when all its declared inputs have measurements. `publisher` has the
following values.

| Value | Meaning |
|---|---|
| `passed` | All required publisher comparisons pass. |
| `numerical_failure` | All required comparisons execute and one or more rows differ. |
| `missing_reference` | A route or required probe is absent. |
| `reference_error` | Loading, conversion, execution or report validation fails. |
| `native_error` | The native side cannot supply the required observation. |

`cache_conformance` compares cached native execution with native full-prefix
recomputation using the same arithmetic where supported. `storage_equivalence`
compares native execution on equivalent encodings. A catalog tag such as
`storage-text` requires exactly one such check for that input. For Qwen3
K-quants this compares the packed GGUF with its decoded dense GGUF.
Controlled sessions, speculation, residency, realtime and Ring checks have
their own outcomes.
A case fails on any unsuccessful check or incomplete run. The catalog
inventory flag records family coverage only. The runner exits nonzero on
numerical discrepancies as well as infrastructure failures. The TSV lists
incomplete comparisons first, then processor failures, changed decisions, changed selector
support, other score differences and passing cases. Its `missing_inputs`
column includes every required input lacking a valid measurement, including
any rejected by report validation. Row indices are zero-based
within each input. The component TSV has one record per required input,
including any missing observations. The `replay` field records the prompt
and continuation IDs received by the publisher, plus draft positions,
capacity and selector size when present. Its SHA-256 covers the request
fields excluding artifact paths and null fields, encoded as compact JSON
with sorted keys. It includes the raw PCM, visual inputs or component inputs.
The four-placement CI matrix separately checks the publisher replay and
native model inputs. Each job hashes the sorted records of case ID, input
name, replay SHA-256 and prepared tensor identities. Each measured processor
tensor has a name, shape and SHA-256 over its native values in little-endian
FP32 order. A missing or unequal digest fails the matrix. To compare
local reports for the same selection, run
`python3 validation/generated_checkpoints/report.py results.json --input-digest`
on each and use the component TSVs to locate any difference. This check
is independent of model outputs and numerical thresholds.

For a numerical failure, the component TSV gives the
first row at the highest priority, the compared IDs where applicable and
the most extreme metrics across the entire input. For exact code arrays it
also gives the total mismatch count, the first differing flattened index and
both code values. Selector differences list the native-only and publisher-only
token IDs for every affected row. These rows count under `support_rows` even
when the greedy ID differs too. Numeric metrics use the union of candidates
with a zero in an absent slot. The exact support check still fails for each
unmatched slot.

### Generated layouts

Qwen3 exercises ggml-org GGUF with an independent output matrix, including
the routed model's separate gate, up and down expert banks.
Qwen3 MoE MLX loads separate packed gate, up and down expert banks and
executes packed routers, including the publication with 8-bit routers and 4-bit
expert banks. The mixed 3-bit and 4-bit case retains different attention and
expert widths across layers. Kimi Linear MLX cases preserve each release’s 3-,
4-, 5-, 6-, or 8-bit expert banks and its 8-bit router. They exercise MLA,
short-convolution storage and both published KDA transition tensor shapes.

The official Qwen3-Next BF16 index includes a full-attention MTP layer.
The generated target and its predictor share the lexical weights. Ordinary
and cached draft probes compare the layer with Transformers MTP. The four
Qwen3-Next MLX releases store only the target. Their fixtures split
group-major QKVZ and BA projections with their affine companions, load the
transposed short convolution and separate expert banks, and preserve the
8-bit router and shared-expert gate.

The Qwen3.5 dense
MLX cases exercise uniform 4- and 8-bit storage and all seven layer encoding
patterns in the OptiQ release. Each uses the BF16 vision tower and compares
controlled and uninterrupted generation with both image and video inputs. The routed
OptiQ case preserves all eight layer encoding patterns. Where an expert gate and
up bank use different widths, the loader widens the 4-bit codes before fusion
and retains the original affine scales and offsets. The 50
Qwen3.5 GGUF cases load all pinned ggml-org and Unsloth backbone variants
with their BF16, F16, F32 or Q8_0 projectors. They preserve the published
layer encoding mixtures, fused and split recurrent inputs, and any admitted
prediction tail. Media generation runs on the encoded target. The dense
ggml-org BF16 and Q8_0 pairs exercise the attached NextN block directly
through embedded prediction. Target and predictor share the GGUF, with
separate preparation roles. The publisher independently decodes both from
that file. Draft comparisons cover ordinary verification and a second run
with forced commitments and bonus tokens to exercise the prediction cache.
The two Qwen3 VL Q8_0 pairs exercise split temporal
patch weights, three DeepStack mergers, and image and video generation. The MoE
pair also uses its independent output head and F16 vision down projections.
The Unsloth Qwen3 GGUF cases preserve the distinct tensor encoding patterns
from each pinned file. They cover dense and routed layouts, split BF16 stores
and 128K YaRN. The Unsloth Qwen3 VL cases exercise each backbone quantization
with a generated F16 projector and separately exercise the BF16 and F32
projector layouts.
The gpt-oss GGUF
cases retain their MXFP4 expert banks while varying the attention, vocabulary
and output encodings. Unsloth's gpt-oss exports use the published post-attention
norm alias. Phi-4's Unsloth GGUF exports exercise the Llama-style layout and
independently stored output matrix. The adapter restores rotary pair order
and fuses the split projections for Transformers’ Phi-4 model.
The Unsloth LFM2-350M and LFM2-8B-A1B fixtures retain every distinct layer encoding
mix in each pinned file. The routed LFM2 cases decode the split gate and up
banks before fusion and retain the published down-bank encoding. The LFM2 MoE
MLX cases exercise grouped affine experts, an explicitly packed 8-bit router
and the transposed short-convolution storage. LFM3 OptiQ exercises the
published mixtures of 4-bit and 8-bit affine matrices across convolution,
sliding attention and full attention. K2 Horizon exercises 4-bit MLP groups,
uniform 8-bit storage and the oQ6e per-layer overrides. Nanbeige's OptiQ
fixture resolves each repeated reader to its shared physical matrix before
applying the matrix's encoding. LFM3 GGUF exercises
tied embeddings, short convolution, local and full attention,
and the published rotary divisors. DeepSeek V4 exercises signed-byte FP4 and FP8
expert weights with separate E8M0 scales. The GGUF cases exercise sharded MXFP4
and Q2_K banks, including a layout with different encodings for the gate/up and
down banks. The Unsloth Flash-0731 cases add thirteen mixed profiles, including
importance-quantized expert weights. Both Pro-0813 GGUF cases load from a
metadata-only first shard, with MXFP4 experts and either Q8_0 or BF16 projections.
The target prompt completes a ratio-128 compression block and takes the
ratio-four sparse selection path. The Flash 2-bit DQ case compares its mixed
gate/up group widths against a checkpoint with the same codes and pre-expanded
scales and biases. The SafeTensors cases also compare
controlled MTP or DSpark generation with greedy target generation and require
nonempty draft proposals. The six MLX publications tagged `prediction-metadata`
declare prediction settings without storing the prediction weights in the
published target index. Their required comparison covers the target.
LFM3 NVFP4 retains its separate FFN weight multipliers.

The categorical workload compares text and audio decision logits over ordered
frames, including delay-aligned audio. PersonaPlex uses the same BF16 artifact
for resident and host-layerwise execution, with generated voice conditioning
codes and a text prompt. The Llama 3.2 GGUF cases include the published
per-pair rotary divisor tensor. The multimodal workload checks image, video,
and audio position accounting and compares controlled and uninterrupted greedy
generation. Gemma 4 E2B and E4B exercise their SafeTensors vision and audio
towers and the ordered-embedding assistants. Google's SafeTensors cases
store channel-first audio convolutions and the output projection bias.
MLX Community uses channel-last kernels. The E2B cases also exercise GGUF
projectors. The 31B and 26B-A4B cases exercise vision, tied K/V in global attention,
and assistant proposals against the targets' local attention histories.
The 26B-A4B fixtures use the publisher's fused expert tensor names.
The five official Q4_0 QAT text layouts retain Q6_K embeddings. The E2B and E4B
cases also exercise their image and audio projectors, and the 31B and 26B-A4B
cases exercise their image projectors.
The ggml-org BF16, Q4_0 and Q8_0 cases cover the E2B, E4B, 12B, 26B-A4B and
31B text backbones. The community Q4_0 files use Q8_0 token embeddings.
The BF16 and Q8_0 text cases also represent the base releases that share the
same tensor catalogs and architecture metadata.
The BF16, F16, F32 and Q8_0 tower projector cases cover image and video
generation on E2B, E4B, 26B-A4B and 31B, with PCM on E2B and E4B. The F16 files also
store the patch input weights in F16. Published projection admission gets
clipping and standardization from the tensor catalog when flags are absent.
The audio tower reads its intermediate output width from its own projection
matrix before projecting to the separate decoder width. The GGUF conversion
stores the positive result of softplus for each attention scale. The reference
checks positivity and restores the parameter expected by the publisher
before applying the publisher's attention module.
The five 12B unified GGUF cases load the official QAT, ggml-org and Unsloth
projectors with BF16, Q8_0, F16 and F32 projection weights. They apply three
learned LayerNorm stages to raw RGB patches and project zero-padded 640-sample
waveform frames without an encoder tower. Each case checks image, video
and PCM position counts and compares controlled and uninterrupted greedy generation.
The official 12B BF16 SafeTensors case uses interleaved RGB patches and the
position-major embedding table. It exercises the published affine patch
normalizations and raw PCM projection through the same facade.
The Unsloth text cases sample layer patterns and tensor encodings from the
pinned GGUF headers. Each compact checkpoint represents the sampled attention
schedule, shared KV ownership, and precision of the published tensor slots,
including the mixed MXFP4 routed bank and split BF16 checkpoints. The compact
schedule ends with a full-attention layer as required by the publisher. A
sampled layer moves together with its complete tensor encoding pattern.
The runner compares cached decode with full-prefix execution on those encoded weights.
Both paths use Candle CPU's row-wise reductions. Local attention reduces the
same visible key ranges, so the comparison exercises cache behavior with fixed
activation quantization arithmetic.
The community MTP cases use the GGUF assistants' tied vocabulary, four-layer
attention schedule, and BF16, F16, Q4_0 or Q8_0 storage. They compare committed
token IDs with target-only decoding and require actual draft proposals.
The official 12B unified SafeTensors assistant exercises the same verification
contract with its published assistant and text configuration identities.
The Gemma 4 12B MLX Community cases exercise BF16 and group-64 affine 4-, 5-,
6-, and 8-bit storage for the base and instruction variants. The base affine
cases retain their 8-bit MLP overrides. Image and waveform inputs exercise the
unified media projections, including their packed weights and scale and bias
companions. The affine assistants generate verified proposals with the
matching unified target geometry.
For Unified 12B and 26B-A4B the separate base and QAT publications share
packed layouts at matching widths. Their compact fixtures retain the single
base stop token and three instruction stop tokens. The seven Unified QAT
conversions also omit redundant projector dimensions. The model and processor
derive a 48-pixel patch from 16-pixel patches pooled three across and a
640-sample waveform block from the audio embedding width. The Unified BF16
base and instruction cases exercise explicit geometry with distinct stop sets.
For 31B, the BF16 and affine cases represent both base and instruction variants
using the same published tensor layout.
The 26B-A4B MLX cases exercise separately stacked gate, up and down expert
banks and the 8-bit router override. The base affine cases also retain the
8-bit dense MLP overrides.
The E2B and E4B MLX instruction cases exercise the per-layer input projections,
clipped vision linears, and the audio tower's output bias with image and
waveform inputs. Their base counterparts retain the unused shared-layer K/V
sources and load a dense per-layer input projection alongside packed weights.
The Unsloth 8-bit and mixed UD cases run the same media workloads with BF16
vision and audio projections and the publisher's packed decoder matrices.
The UD cases preserve the published combinations of MLP and attention
encodings, including 6-bit token embeddings and the routed expert banks.
The Gemma 4 MLX MXFP4 cases exercise byte exponent scales and packed E2M1
weights in the released base and instruction layouts. The mixed profiles retain
their affine 8-bit MLP or router overrides. The 12B MXFP4 assistant exercises
verified speculation through the same shared driver.
The Gemma 4 MLX MXFP8 cases exercise packed E4M3FN values with E8M0 scale
bytes. The NVFP4 cases exercise packed E2M1 values with E4M3 block scales
and an implicit unit multiplier. The QAT and OptiQ cases exercise affine
overrides for attention, MLPs and routed experts alongside the default
encoding. The packed ordered E2B and E4B assistants rank centroids, gather
only their selected vocabulary rows, and verify proposals through the target.
The Gemma 4 Unsloth compressed-tensors case combines per-channel FP8 attention
with NVFP4 dense and independently stored expert MLP projections. It exercises
reciprocal global weight scales and compares cached text scores and greedy IDs
with full-prefix execution. Image and video runs compare committed IDs and
finish reasons between uninterrupted and controlled sessions.
The four Gemma 4 DFlash GGUF cases load the 26B-A4B and 31B drafts in BF16 and
Q8_0. They capture six ordered decoder activations, run four local draft blocks
and one full-attention block, and verify proposals against the target. The test
compares committed token IDs and finish reasons with target-only generation.
Inkling-Small exercises its hMLP and dMel projectors with the released
decoder width, a compact text stack, and generated image and PCM inputs.
Image and audio opening markers have distinct IDs from the content slots.
The GGUF reference resolves the four IDs from the tokenizer. Transformers
embeds the opening marker and inserts the image or audio features in its
ordinary conditional generation call.
The official BF16 and NVFP4 media fixtures include a compact prediction
depth with the dense, interleaved layout of the first published MTP layer.
Both cases compare target, draft and cached draft scores. The MLX MXFP4
index contains no prediction tensors despite the depth in its configuration.
The vision policies for Inkling-Small and Inkling-2 Mini accept still images.
The Unsloth quantized GGUF cases use the F16 projector and compare cached
decoding after loading split experts. Their compact layouts sample the published
combinations of expert gate, up and down projections and attention encodings.
The official Inkling-Small NVFP4 SafeTensors case loads packed routed experts
with the published E4M3 block scales and per-expert F32 scales, then exercises
image, PCM and cached text decoding.
The Inkling-Small MLX MXFP4 case loads packed embedding, readout, attention,
and feed-forward weights. It assembles the separate routed and shared expert
projections, transposes the published short-convolution kernels, and validates
the identity expert corrections. It compares cached and full-prefix text
decoding and checks controlled image and PCM generation.
Inkling-2 Mini exercises the looped GGUF target with its image projector and
the BF16 DSpark assistant with both SafeTensors and IQ4_NL GGUF targets.
For the mixed GGUF and SafeTensors pair the draft uses the BF16 readout
indexed alongside `mtp.safetensors`. The GGUF target supplies its hidden
states, token embeddings and the anchor. Its vocabulary projection scores
the target rows.
Every Inkling-2 target, including the draft and readout cases, exercises
its own image projector with a full prefill and cached decode comparison.
The shared BF16 draft from three MLX publications exercises the four-target-tap
DSpark layout, including draft queries wider than the target hidden state.
The generated draft verifies proposals against a generated SafeTensors target.
Two cases also bind its 6-bit and 8-bit MLX readouts, decode the packed words
with their BF16 scales and biases, and verify proposals using a generated GGUF
target.
Four SafeTensors cases run the same target and DSpark verifier with the published
affine vocabulary layouts. They reproduce both MLX embedding namespaces and
the 4-bit, 6-bit and 8-bit readouts alongside the generated decoder body.
Five complete MLX targets cover the split attention layout in 4bit and OptiQ
and the fused oQ2.5e, oQ3e and oQ4e layouts. They use the published namespaces,
loop-controller layout, and affine, NVFP4 and MXFP8 expert mixtures. Each case
compares cached text decoding and controlled image generation and verifies
DSpark proposals against the same packed target. The two split layouts use
a generated compatible BF16 draft. The three oQ cases exercise their bundled
draft layout.
The four Unsloth GGUF DSpark companions run through external drafting against
the generated GGUF target. The legacy layout shares the target vocabulary
projection. Mainline stores the anchor's normalization gain, a normalized
mixture for each context projection, repeated copies of one mask embedding
and the Markov output folded with the unpadded target readout in FP64.
The publisher adapter verifies the probability sums and mask copies.
For the dynamic key and value convolutions, the GGUF adapter transposes
the static taps and restores their time order. Tap zero in Transformers
weights the current token.
The NVFP4 GGUF case compares cached decoding with cached execution on a
storage variant with the per-expert multipliers folded into dense weights.
The ten current Unsloth Inkling-2 Mini GGUF cases sample the published tensor
encodings in prelude, repeated core and epilogue layers, including banks that
retain per-expert scales after requantization. They exercise the F16 projector
with image input and compare cached scores and greedy IDs against cached
execution with the same encoded values and the expert scales folded into the
alternate storage layout. The smallest profiles also exercise Q2_0 blocks.
Ten legacy Unsloth cases use the same encoded weights with legacy logical-visit
metadata, fused global residual query tables, and an F16 projector. They
exercise image input and compare cached legacy decoding with cached
mainline decoding.
Muse Spark exercises image, video, and PCM with the BF16 checkpoint and with
independently selected BF16 media sources paired to the NVFP4 expert-bank target.
The Unsloth SafeTensors case also exercises inline BF16 media towers with
ModelOpt NVFP4 routed experts between BF16 first and last expert layers.
Its twelve GGUF text cases exercise sliding and full attention, compressed
expert routing, and the publishers' mixtures of tensor encodings.
The three combined GGUF projectors exercise image patches and mono waveform
inputs in BF16, F16, and Q8_0, with controlled and uninterrupted generation.
Both Muse families use a still-image input policy for their GGUF projectors.
The SafeTensors vision paths also accept video.
The four MLX Muse Spark cases load fused text QKVG and vision QKV, recover
the projection row order, and use stored residual coefficients. The
publisher adapter checks both coefficients against the bound residual gate
on basis inputs. It rescales only the skip input to retain the separate
rounding of the stored gain. The fixtures exercise
BF16 and affine attention and the published affine and NVFP4 expert-bank
combinations with image, video, and cached text generation.
The Muse Glimmer BF16 SafeTensors case exercises its vision tower, adapter
and projection on image and video inputs alongside cached text generation.
Muse Glimmer's 18 GGUF text cases cover the ggml-org and Unsloth encoding
mixtures and both representations of the sliding-attention schedule. Five
GGUF projector cases compare controlled and uninterrupted image generation.
Four GGUF DFlash cases require verified proposals and compare committed IDs
and finish reasons with target-only generation.
The eight MLX cases exercise image, video, and cached text generation, including
mixed affine widths and the separate BF16 OptiQ vision shard.
The diffusion workload compares controlled and uninterrupted
generation across two blocks, including the official DiffusionGemma vision
tower and the five Unsloth GGUF text layouts. DiffusionGemma's generated MLX
cases run text, image and two-frame video probes through the shared diffusion stack.
They retain the published fused gate/up expert banks and per-module
affine, MXFP4, MXFP8, and block-only NVFP4 encodings. The OptiQ case loads the
BF16 vision shard declared by the publishing manifest outside the text index.
The 50 Nemotron-H GGUF cases load the dense 4B and routed 30B layouts
with each pinned encoding mixture. They exercise grouped Mamba tensor shapes,
attention, and the published ReLU-squared feed-forward layouts. The five
Nemotron-H MLX cases preserve transposed short-convolution storage, the
published affine widths and dense routers. The routed OptiQ case also loads
packed `switch_mlp` expert banks.
The Nemotron Labs Diffusion MLX case exercises 4-bit affine projections and
the separately named diffusion head. It compares controlled and uninterrupted
diffusion output and checks cached causal decoding.
The speculative workload compares
committed target IDs and finish reasons and requires verified draft proposals.
The 17 Flash Next GGUF text cases exercise the ggml-org merged projections
and the Unsloth split projections. They preserve per-layer quantization
mixtures, including the scaled FP8 lexical table and per-expert weight scales
in the NVFP4 layout, and compare cached scores and greedy token IDs against
full-prefix execution. The three projector cases use generated images and
video to compare controlled and uninterrupted generation.
The nine Flash Next GGUF MTP cases attach Unsloth and ggml-org companions
through `DraftingPlan::Embedded`. They exercise shared and independent
vocabularies, split and merged residual projections, and the published BF16,
Q4_0, Q4_K_M and Q8_0 layouts. Each case requires the target to verify a
proposal and compares committed token IDs and finish reasons with ordinary
greedy decoding.
Four Flash Next SafeTensors cases exercise its MLX lexical table with the
generated dense decoder. They look up bounded rows across sharded 4-bit, 6-bit
and 8-bit tables, cover both MLX tensor namespaces, and compare cached decoding
with a dense table containing the same values. They also load the published
channels-last depthwise kernels and `vision_tower` patch kernel, and compare
image and video generation with a generated canonical-layout artifact.
Each lexical fixture exercises the generated decoder's own MTP layer.
The lexical release determines the table layout. Only the complete MLX
fixtures use its inventory to select the presence of a prediction tail.
Six packed Flash Next MLX cases exercise vocabulary lookup, routed affine
expert banks, shared projections, the recurrent and sparse attention stack,
and bounded lexical rows. OptiQ loads its indexed vision sidecar. The three
oQ layouts apply the retained scalar to their affine lexical rows. Four cases
also verify MTP proposals, including the 4bit publication's dedicated shard.
The cases compare cached text scores and image and video generation with
generated dense artifacts containing the same values.
The three Flash Next DFlash2 cases pair generated BF16, Q4_0 and Q8_0
GGUF drafts with the generated Q8_0 target. Each draft runs without a projector.
The Q8_0 draft also handles image and video prompts with the vision projector.
The cases capture the mean of each requested decoder layer's residual streams
and exercise the draft convolution and candidate selector. Controlled and
uninterrupted drafting must agree with ordinary greedy output and termination.
Two single-device image requests verify acceptance and rejection. The acceptance
fixture gives one eligible token a wide readout margin while retaining the
vision projector. The text cases replay from a restored snapshot and an isolated
fork, and cancel in-flight verification without publishing a tentative token.
Each text layout exercises both draft commitment and rollback on one device
and on native MLX Ring with combined tensor and pipeline partitioning. MLX CPU
also runs the Q8_0 draft with text, image, and video on separate two-rank tensor,
pipeline, and expert placements.
DeepSeek V4 also exercises the four ggml-org split GGUF draft layouts. It discovers the
physical companions through the facade and uses `DraftingPlan::Embedded` to
compare controlled MTP and DSpark generation with ordinary target decoding.
The Unsloth BF16 companion also exercises dense attention, shared expert and
context-projection matrices alongside MXFP4 routed experts.
The standalone DeepSeek V4 Flash MLX MTP case loads a separate generated
SafeTensors companion with grouped MXFP8 attention projections and MXFP4 expert
banks. It covers discovery, explicit selection and disabled selection, and
compares controlled speculation with greedy target-only generation. The Unsloth
DeepSeek V3 BF16 case validates the tensors against a dense schema when the
published config retains upstream FP8 metadata. It executes cached decoding and
verifies MTP proposals against the target. The 31 Unsloth DeepSeek V3 GGUF
cases retain each published layer encoding mixture and cover the legacy fused
and newer split MLA KV-B layouts. The target joins split MLA and gate/up expert
projections from decoded rows and retains the native layouts of the other matrices. The 5-bit MLX case exercises affine switch-MoE
expert banks and target-only generation with the upstream MTP depth still
present in its configuration.
The two sets of thirteen Unsloth mixed GGUF targets exercise the Flash and
Flash-0731 expert-bank, shared-expert, attention, and output encodings. The
official DeepSeek V4 Flash and Pro cases exercise their distinct compression
schedules with three hash-routed layers. They cover embedded MTP and fused
DSpark, including the three-block DSpark schedule in Flash-0731 and Pro-0813.
The DeepSeek V4 MLX cases exercise packed affine, MXFP4, MXFP8, and NVFP4
weights with stacked routed experts. The legacy affine export loads separate
attention output groups and concatenates them before execution.
The two Flash-0731 low-bit MLX cases also bind grouped attention output
tensors and the packed DSpark extension. They compare committed tokens and
finish reasons with target-only decoding and require verified proposals.
The LFM3 Audio workload generates the speech
encoder, depth decoder and LiquidCodec companion, then compares seeded PCM
synthesis and translated text across input chunk boundaries. LFM3 VL GGUF
covers eight backbone encodings and three projector encodings with image and
video inputs.
The LFM3 VL OptiQ SafeTensors case loads 4-bit and 8-bit language matrices
alongside its indexed BF16 vision sidecar. It exercises the stored decoder and
vision convolution layouts with image and video prompts.
The five official LFM3 Audio GGUF cases open sparse generated backbones and
projectors at released geometry through the realtime facade. They consume
chunked PCM and check finite, nonzero output through the speech encoder, depth
decoder and LiquidCodec. A direct speech request also exercises synthesis
when the response turn produces only text. The generated decoder supplies
all ordinary speech codebook rows and the end marker. The F16 case also compares translation and LiveASR
outputs across PCM chunk boundaries, including the final transcription drain.
The five official LFM3 Omni GGUF cases load the combined projector and produce
spoken PCM from one turn with image, video and audio. The runner schedules each
released-geometry case by itself and runs compact cases in parallel.

VoiceChat admission cases generate complete SafeTensors headers for the official
F32 and MLX-community affine Q4 and Q8 layouts and build component plans from
sparse local artifacts. Each also executes the entire set of component
comparisons, including the frontend and codec encoder. The coupled
execution cases use compact learned weights at the published cadence. The affine cases bind packed Mamba and attention
projections and the function head from generated SafeTensors. The cases prefill
the Nemotron-H and speech states, advance both from generated PCM through the
shared realtime executor, and drain the waveform codec. Changing input chunk
boundaries must preserve perception features, transcription, channel decisions,
codec IDs, and PCM. The cases also compare controlled speech-refinement advancement
with uninterrupted refinement from the same frame.
The full-geometry VoiceChat facade cases bind sparse generated F32, affine Q4,
and affine Q8 SafeTensors with independently pinned generated auxiliary assets
and integer buffers. They accept one PCM frame and require finite, contiguous
22.05 kHz speech through codec drain under disk residency. The affine Q4 host
case retains the backbone, perception, and TTS transformer on the host while
streaming the other speech pools. It also checks that a restored session and an
isolated fork produce identical PCM from the same queued input. The local GGUF
fixtures use the admitted
complete and component schemas and exercise the same facade driver. The GGUF
cases cite the official VoiceChat source geometry in the catalog. Their physical
layouts follow the [retained conversion metadata](../oi-kit-inference-architectures/tests/fixtures/voicechat/provenance.json).
The split tables preserve the character IDs of every generated subword and
the NeMo tokenizer flags. Runtime control tokens use the speech overrides.
The publisher checks the stored tables against the generated vocabulary and
base-model token definitions. It reads the stored control codes and silence
tokens for all 31 codebooks, including those in the split speech component.

### Selecting cases

[The dependency map](generated_checkpoints/dependencies.json) maps reviewed
paths to case tags or explicitly selects the full catalog for shared changes.
Each changed path contributes every matching exact and prefix rule. A case
matches if any rule tag equals one of its tags, its profile or its format.
The planner takes the union across paths. An empty tag list contributes no
cases and `"all": true` selects every case regardless of other matches.
Include transitive consumers when assigning tags. For example, a SafeTensors
assistant paired with a GGUF target carries `gguf-target` so changes to the
GGUF reader, writer or admission code also select it.
Every JSON object in the catalog and dependency map must have distinct keys.
Case and rule tags are lists of distinct identifiers. Publication evidence
uses pinned owner/repository revisions and distinct relative file paths.
Full runs and changes to either policy file validate every selector against
the catalog, including rules outside the changed source paths.

The planner rejects Candle and MLX placement names as dependency selectors.
The workflow chooses a backend and device for the entire plan. The runner
records both in the top-level `execution` field of `results.json`.

Pull requests compare the head with its merge base with the target branch.
Main pushes compare against the nearest ancestor among the last 100 successful
main push runs of CI. This includes changes from cancelled or failed runs.

The planner compares live case IDs at that baseline and the candidate. Give
each removed ID a reason in the candidate catalog's `retired` table. Once the
baseline no longer contains that ID, Git retains the explanation and the
entry may be removed. Cases added and removed between the two revisions
create no retirement obligation. Planning fails if the comparison catalog
has ambiguous IDs, even when `--full` is set.

An unclassified path, missing baseline or changed coverage policy selects
all cases. With unchanged policy, a source change matching an unresolved
tag also selects all cases. Both sides of a rename participate in the diff.
Use `--full` with `--base` or `--previous` to check removals while running every
case. Without a baseline the planner validates the current catalog and
dependency map and skips the removal check.

### Running the generated catalog

Run from the root of the checkout. By default the planner and runner read the
catalog and dependency map at HEAD. Select a PR scope with `--base origin/main`
in place of `--full`. To include local edits in a full run, add `--worktree` to
both the planning and running commands.

```sh
scores=$(mktemp -d)
python3.15 -m venv "$scores/reference"
. "$scores/reference/bin/activate"
bash validation/generated_checkpoints/setup.sh
python3 validation/generated_checkpoints/plan.py --full --output "$scores/plan.json"
cargo build --locked --profile conformance -p oi-kit-inference \
  --no-default-features --features candle,image,audio,tensor-capture --example generated_checkpoint
run_status=0
python3 validation/generated_checkpoints/run.py --plan "$scores/plan.json" \
  --executable target/conformance/examples/generated_checkpoint \
  --results "$scores/results" || run_status=$?
python3 validation/generated_checkpoints/report.py "$scores/results/results.json"
python3 validation/generated_checkpoints/report.py "$scores/results/results.json" --tsv > "$scores/inventory.tsv"
python3 validation/generated_checkpoints/report.py "$scores/results/results.json" --components > "$scores/components.tsv"
python3 validation/generated_checkpoints/report.py "$scores/results/results.json" --input-digest \
  && test "$run_status" -eq 0
```

CI uses Python 3.15.3. Linux x86-64 audio analysis requires AVX2, FMA and
`clang++` with C++17 support. Setup downloads the pinned CPU packages and
hash-checked publisher sources into the virtual environment. The reference
checks package versions before model execution. Case execution uses local files. When running the
example directly, set `OI_REFERENCE_PYTHON` to the environment's Python
executable or activate the environment first.

The generated publisher uses [a CPU wheel lock](generated_checkpoints/requirements.txt)
and [a Nanbeige overlay](generated_checkpoints/nanbeige.txt). Both require wheel
hashes. The generated publisher pins PyTorch 2.16.0 and the Linux spectral
reference checks its exact ATen revision.
The overlay shares the base installation except for its three pinned
packages. The [project](generated_checkpoints/pyproject.toml) selects the
PyTorch CPU index for Linux torch and torchvision only. To refresh either
lock, run its header command with uv 0.14.0 from its directory.

The runner repeats selection at HEAD and checks the entire plan, including
inventory, selected IDs and case metadata. Regenerate the plan if a comparison
ref moves. For focused local verification, append one or more `--case ID`
arguments to the runner. Results then record `subset` coverage. The runner
invalidates earlier results before preflight and publishes the completed report
atomically. CI checks the invocation ID, plan digest and placement before
summarizing it.

The runner defaults to two concurrent native cases. Set `--jobs` according to
available CPU and memory. Each worker uses one CPU thread for the reference,
amortizes imports over at most sixteen compact cases and constructs a new
publisher model and cache for every input. `--fresh-references` isolates
every probe in its own interpreter. The runner uses case-local scratch
directories and records a log for each case. Exclusive cases run alone in
fresh interpreters and allow 900 seconds by default, including
full-geometry tensor preparation. Generated checkpoint CI allows 1,500 seconds
per exclusive case on CPU placements, where native and publisher inference
both run on the host. Compact cases retain the 120-second default.
Large sparse LFM3 Audio and Omni backbones
decode the complete GGUF payload in bounded chunks. Between operations, the
reference retains nonzero rows and restores each matrix in dense FP32 for the
publisher module. VoiceChat uses the SafeTensors `pread` backend for the
index and each component or layer. This avoids reserving a mapping for
the entire 44.4 GB sparse FP32 file. The reference streams the full
Nemotron-H backbone one block at a time.
Backend and device selection apply to the entire plan. The runner defaults
MLX to full FP32 precision for operations
that would otherwise use TF32.
Use `--backend mlx --device metal:0` with an executable built with
`--features mlx,metal,image,audio,tensor-capture`. MLX CPU uses `--device cpu:0`. MLX CUDA
uses the `cuda` feature in place of `metal` and `--device cuda:0`.
For Candle accelerators, build with `candle-metal` or `candle-cuda`
and select the corresponding device. For ROCm, build with
`--features rocm,image,audio,tensor-capture` and use
`--backend rocm --device gpu:0`. ROCm has no realtime context factory.
Moshi, LFM3 Audio tasks and VoiceChat facade checks report a binding
failure on that backend. Standalone component probes use the ordinary
native mechanisms. A focused selection remains a subset.
Generated-checkpoint CI runs Candle CPU and MLX CPU on Linux, and Candle Metal
and MLX Metal on a single Metal device per job. The Linux MLX job uses OpenBLAS
with one BLAS worker per case. Set
`GENERATED_CHECKPOINT_CPU_RUNNER` to a larger Linux runner when the standard
runner cannot fit the full-geometry speech cases. The Metal jobs use
`macos-26-xlarge` by default. Set `GENERATED_CHECKPOINT_METAL_RUNNER` to
use a different Metal-capable runner. The native release gate runs the CUDA
catalog on both backends when its Linux GPU input is selected.

Each catalog case names a distinct recipe. The executable checks the planned
family, format, quantization, workload, Ring eligibility and cross-format
`gguf-target` dependency against its dispatch even on ordinary runs.
The admission workload checks the full component set for numerical parity.
It records admission separately from end-to-end session execution.

Generated-checkpoint CI runs every selected case on a single device.
The `ring-loopback` tag marks cases that also support an optional local
two-rank run. The Glimmer 1.5 INT4 DFlash2 case, three Flash Next DFlash2
GGUF cases and six VoiceChat facade cases use tensor parallelism.
Glimmer shares a single generated target and draft across ranks and compares
target-only and assisted generation. Its single-rank run also checks media
and selector scores against the publisher reference.
The two Qwen3.5 GGUF cases with an attached MTP
tail also carry `ring-pipeline`. Their two stages run controlled speculative
generation against the target to verify that both ranks own the shared
normalization and vocabulary parameters. The ordinary run independently
checks the target, predictor and projector. To run both, build the example with
`--features mlx,distributed,image,audio,tensor-capture` and pass
`--backend mlx --device cpu:0 --ring-loopback` to `run.py`.
After the ordinary cases, the runner executes the selected tagged cases
serially on two local processes and reports them in `ring_cases`.
Distributed-enabled MLX loads also query the current Ring rank during
ordinary execution, so changes to the shared Ring helper select the entire catalog.
For a single recipe, pass `--ring 2x1x1` or `--ring 1x2x1` directly to the
MLX executable. The three numbers select tensor, pipeline and expert rank
counts. The compact Q8_0 projector has 32 features. A two-way input split
would leave 16 features per rank, less than one 32-value block. Its pipeline
run keeps complete blocks. The launcher requires every local rank to complete
successfully. Its deadline is 180 seconds for DFlash2 and Qwen3.5 and 900
seconds for VoiceChat. The Python runner also
bounds the whole process group with `--exclusive-timeout` (default 900 seconds)
and kills remaining ranks on launcher exit, timeout or interruption.
For VoiceChat, each rank materializes its Nemotron-H backbone partition and the
replicated speech graph. The cases compare restored and forked PCM within each
rank, and the launcher compares the complete PCM including codec drain across
ranks.

The results list registered architecture families that
have no generated case, those without an execution case, and the known
published layout gaps from the catalog. Entries under review identify pinned
publications whose support or equivalence to a generated case still needs to
be established.
An inventory declared complete must cover every registered family and have
no declared gaps. Ordinary pull requests use affected mode. Release
preparation and the native release gate run all catalog entries at the tested SHA.
To run the same full catalog independently of release publication, dispatch
the CI workflow with `full_generated_checkpoints` enabled. Use
`generated_checkpoint_placement` to run a single Metal placement on demand.

### Running calibration and interpreting CI

Use the environment, full plan and executable from
[the catalog instructions](#running-the-generated-catalog). Select a backend
and device supported by that executable. Each command writes a separate
report and returns a nonzero status on a mismatch. Run the commands
independently when collecting failures.

```sh
dir=validation/generated_checkpoints
probe=target/conformance/examples/generated_checkpoint
python3 "$dir/run.py" --stress --plan "$scores/plan.json" --executable "$probe" \
  --backend candle --device cpu:0 --results "$scores/stress"
python3 "$dir/report.py" "$scores/stress/results.json"
python3 "$dir/calibrate.py" --plan "$scores/plan.json" --executable "$probe" \
  --backend candle --device cpu:0 --results "$scores/generated"
python3 "$dir/calibrate.py" --shape release --case qwen3-safetensors-bf16 --executable "$probe" \
  --backend candle --device cpu:0 --results "$scores/released"
```

Dense results are in `calibration.json` in the selected results directory.
Each case records the shape, probe, prompt and continuation IDs. A custom
`--replay` supplies one input sequence in place of the standard probes.
Omitting `--case` selects all pinned profiles. Release runs use the Hub cache
or `--local-releases DIR` with a subdirectory named for each catalog ID.
Use `--replay probe.json` to take prompt and continuation IDs from a
checkpoint probe. Default IDs match the ordinary text controls.

Ordinary CI runs the compact plan with `--include-stress`. For each
selected ID in `bf16_default_cases`, the first shard of each placement
also replays the deep and wide controls in both activation modes and the
exact widening control. No published weights are required. The optional
CUDA jobs run the same checks. The
[Numerical checkpoint calibration workflow](../.github/workflows/checkpoint-calibration.yml)
runs the stress set and dense controls on CPU and Metal each week,
rotating one pinned publication. Manual dispatch selects a placement and
zero, one or all releases.

CPU libraries can use different BF16 reductions on different processors.
The [reference workflow](../.github/workflows/calibration-reference.yml)
executes both pinned publishers once on an Apple silicon CPU with four
threads. Every placement consumes the same temporary bundle of generated
inputs, scores and metadata. The replay verifies the profile, prompt,
continuations, package versions and SHA-256 digests of the scores and
input files. For releases only scores and metadata travel in the bundle.
Each runner verifies the published files separately. To reproduce the CI
reference on Apple silicon and replay it on another machine, transfer the
bundle and use a plan for the same commit.

```sh
python3 "$dir/calibrate.py" --prepare "$scores/bundle" --plan "$scores/plan.json"
python3 "$dir/calibrate.py" --prepared "$scores/bundle" --plan "$scores/plan.json" \
  --executable "$probe" --backend candle --device cpu:0 --results "$scores/replay"
```

Without `--prepared`, the command runs the publishers on the local CPU.
The report identifies the publisher platform and score digest.

Plans with at least 600 cases or six exclusive cases use three CPU shards
and two Metal shards per applicable placement. Other plans and stress runs
use one job per placement. Each placement builds once. Each shard verifies
the entire original plan and executes its deterministic partition, preserving
exclusive execution within that runner. `--shard INDEX COUNT` is one-based.
The collector requires every planned partition, distinct invocation IDs,
the original plan digest and the exact ordered case and reference-input lists.
It requires passing compact and stress results with the expected weight
distribution and compares the combined publisher input digests across
placements. Shard and subset reports identify their limited scope.

## Shared execution conformance

Use the [portable facade conformance suite](../oi-kit-inference/tests/backend_conformance.rs) for controlled advancement, snapshots, rollback and resource budgets. Use the [native Ring suite](../oi-kit-inference/tests/native_ring.rs) for rank placement and collective agreement. Select a case for the changed contract. Use an independent checkpoint reference for numerical claims.

## Pinned CUDA image

The `linux/amd64` image built by the validation workflow contains the CUDA-enabled
`checkpoint_probe`, the backend-neutral `oi-kit-inference-parity` comparator, the dense and MXFP4
CUDA smoke binary, PyTorch, Transformers, and the validation scripts. Its build
compiles the installed CUDA, CuTe, and CUTLASS headers with NVRTC. At runtime,
`MLX_CUDA_JIT_INCLUDE_DIRS` gives MLX explicit header roots instead of relying
on the executable's installed location.

The image targets CUDA 13.4.3 with the PyTorch 2.16.0 and torchvision 0.29.2
CUDA 13.4 wheels, cuDNN 9.28.1.4 and NCCL 2.32.3. It uses Transformers 5.27.1
and Hugging Face Hub 2.8.0. The standalone `validation/requirements.txt`
uses the standard PyPI build of PyTorch 2.16.0, which requires CUDA 13.2.2
on Linux x86-64. Each environment has its own `cuda-constraints.txt`.
BuildKit resolves the Dockerfile frontend and all base images by digest.
The publish workflow checks the Buildx binary hash and pins the BuildKit daemon
and SBOM generator by image digest. Both Ubuntu stages install from the signed
2026-12-29 archive snapshot. The builder verifies the SHA-256 of each NVIDIA
package, including cuDNN 9.28.1.4 to match PyTorch. Pip checks wheel hashes before installing CMake and the Python runtime dependencies.

```text
ghcr.io/aaif-goose/oi-kit-inference-validation:cuda13.4.3-rust1.101.0-torch2.16.0-v1
```

After publication, run it on a host with the NVIDIA Container Toolkit, mounting checkpoints and
results separately so downloaded weights do not become container layers. Use a
driver that supports CUDA 13.4 runtime compilation. NVIDIA pairs CUDA 13.4 with
the R615 driver branch. [CUDA driver compatibility](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/#cuda-driver)

```bash
docker run --rm --gpus all \
  -v "$PWD/models:/models:ro" \
  -v "$PWD/validation/results:/data/results" \
  ghcr.io/aaif-goose/oi-kit-inference-validation:cuda13.4.3-rust1.101.0-torch2.16.0-v1 \
  checkpoint_probe --help
```

For reproducible runs, use the manifest digest from the publish workflow. Both
the version tag and the source-commit tag can be reassigned.

Qualify each newly published image once on an NVIDIA host by running its real
MXFP4 JIT path:

```bash
docker run --rm --gpus all \
  ghcr.io/aaif-goose/oi-kit-inference-validation@sha256:<published-digest> \
  cuda_smoke
```

This is an image/runtime qualification check, so individual checkpoint pilots
do not repeat it.

To run a local CUDA text comparison, set `SCORES` to an external output directory and use a locally available model directory. From the workspace root:

```sh
mkdir -p "$SCORES"
cargo run -p oi-kit-inference --no-default-features --features mlx,cuda --example checkpoint_probe -- \
  --model /models/tinyllama --input-ids 1,2,3,4 --teacher-forced-ids 5,6,7,8 \
  --output "$SCORES/native"
python validation/reference_runner.py --probe "$SCORES/native.json" \
  --output "$SCORES/reference" --device cuda:0 --dtype bfloat16
```

[Compare the score exports](#compare-checkpoint-scores) using the case's tolerance profile in the manifest.
The pilot checks the inspected outer model type and reference configuration
against the manifest. The reference runner uses the outer configuration to select
`AutoModelForImageTextToText` for Qwen3-VL, Muse Glimmer and Mistral 3.
[Ministral 3 and Small 3.2 acceptance](../doc/mistral3-validation.md) covers
the separate two-image reference and exact GGUF inputs. The causal
loader extracts the corresponding dense or MoE text configuration for Qwen3.5.
The report records the declared and loaded types separately. These runs
validate only the text decoder. Image and video inputs still need a
modality-specific probe and reference path. Other multimodal and realtime families likewise need their
modality-specific reference runners.

## Hugging Face CUDA pilot

`run_pilot_case.py` checks the primary text decoder of an enabled Transformers
case. It rejects realtime and assistant-only cases before GPU discovery or
download. The summary identifies excluded media inputs and companions. The
comparison uses the CLI's zero argmax margin unless the profile specifies one.
The pilot verifies the checkpoint path, expanded prompt, CUDA placement and
requested continuation length against both exports. A pass covers the final
prefill row and cached decode. The pilot and matrix list any other required
prefill positions and cached-versus-full recomputation as unverified. Complete
profile acceptance requires separate evidence for those checks.

1. verify the checkpoint against its immutable Hub revision;
2. run oi-kit-inference and Transformers correctness on the same 16-token decode path;
3. compare the logits with the manifest tolerance profile; and
4. run a performance smoke with 128 prompt tokens and 128 decode steps by default.

The performance filename records the requested dimensions. The pilot checks
the repeated prompt IDs, greedy continuation, CUDA placement, tensor sidecar
and per-step wall times. Both native exports require U32 token tensors and
finite F32 scores with the recorded greedy ID among each row's maxima. Correctness-only summaries mark performance as skipped.

A new snapshot is staged and verified against the Hub file inventory at the
pinned commit, including the total weight bytes, Git blob IDs and LFS SHA-256
digests. The pilot stores the inventory beside the snapshot. Offline reuse
requires this trusted local inventory and rechecks every file. An existing
cache without an inventory requires Hub access for initial verification.
Use `--refresh-model` to replace an incomplete or damaged snapshot. A refresh
needs space for both copies until the new download passes verification.

After publishing the oi-kit-inference validation image, pin the reported digest in the
pilot environment using this form:

```text
ghcr.io/aaif-goose/oi-kit-inference-validation@sha256:<published-digest>
```

Mount this directory at `/opt/pilot` and a persistent artifact destination at
`/artifacts`, then invoke a case such as:

```bash
python /opt/pilot/run_pilot_case.py \
  --case qwen3_dense \
  --manifest /opt/pilot/models.yaml \
  --output-root /artifacts/oi-kit-inference-cuda-pilot/<pilot-id>
```

The case directory always receives `pilot-summary.json`, including partial
phase evidence if a download, load, correctness, or performance phase fails.
Use `--prompt-id <id>` to select any deterministic correctness prompt from the
manifest, `--skip-performance` for correctness-only diagnostics, and
`--refresh-model` only when the pinned checkpoint cache must be downloaded
again. `--overwrite` replaces the case summary without discarding the cache.
The summary points to a fresh run directory containing the logs and exports.
Both exporters must name their own unlinked sibling tensor file. Previous run
directories remain available for comparison.

For numerical localization, `run_prompt_matrix.py` runs one case across every
manifest prompt in a single GPU allocation while reusing the checkpoint:

```bash
python /opt/oi-kit-inference/validation/run_prompt_matrix.py \
  --case nemotron_h_dense \
  --manifest /opt/oi-kit-inference/validation/models.yaml \
  --output-root /artifacts/oi-kit-inference-cuda-pilot/<matrix-id>
```

Pass `--prompt-id <id>` repeatedly to select a nonempty subset of unique prompts.
The matrix checks the case, prompt and invocation ID on each pilot summary
and requires its exit code, final status and comparison to agree. It writes an
incremental `prompt-matrix-summary.json` and exits `0` when every comparison
passes, `1` for threshold failures, or `2` for execution errors.
