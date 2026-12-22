# Muse Glimmer 1.5

Glimmer 1.5 uses the `muse_glimmer` family. The [release inventory](../validation/muse_glimmer_inventory.json)
pins the four Meta targets and their companions by revision, size and digest.
The GGUF target and both companions share one release. Keep model payloads
and generated probe outputs outside the checkout.

| Source | Target and vision | Draft |
| --- | --- | --- |
| BF16 | Sharded SafeTensors with embedded vision tower | Separate BF16 assistant |
| GGUF | Q4_K target and adjacent `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |
| INT4 | Fractional Q4 text, affine Q4 and symmetric INT8 vision | Fractional Q4, weight only |
| NVFP4 | ModelOpt W4A4 MLP, W4A16 attention, embedding and head, MXFP8 and W4A16 vision | W4A16_NVFP4 |

Use `--model` for the target file or snapshot and `--draft-model` for the
matching draft file or snapshot. GGUF discovers the projector alongside
the target. The CLI's `--vision-companion` takes a separate SafeTensors
directory. Omit that option for the published GGUF bundle.

## Equations and resources

The 52-layer decoder uses 39 rotary sliding layers with a 2,048-token
window and 13 full NoPE layers. A context limit of 1,048,576 positions
does not establish that a given device can execute a request of that size.
The full layers alone require 13 GiB of BF16 KV per sequence at that length.
The selected placement, sliding windows, cache layout, media and draft have
additional costs. The ATEM template defaults to xhigh and maps low, medium,
high and xhigh to 8, 32, 256 and 512. The BF16 generation sidecar supplies
stop IDs 200001 and 200008 and pad ID 200018.

The temporal projector assembles two patch kernels. Video uses FP32 spatial
means over 2 by 2 patches after the vision post-norm and before pixel shuffle.
Each frame group retains its own grid and timestamp. Still images skip pooling.
A collapsed single-frame GGUF projector remains image-only.

DFlash2 reads completed decoder layers 1, 13, 25, 37 and 49 in zero-based
notation. The GGUF taps are one-based. Five draft layers use two-tap grouped
convolutions and a rank-256 selector over 16 candidates. The target supplies
raw embeddings and vocabulary scores. Draft scores bypass the target final
normalization, multiplier and tanh cap. Verification applies the target's
ordinary readout and only verified output reaches the caller.

MLX CPU, MLX Metal and Candle CPU retain complete four-bit projection
rows for bias-free row-major linears and FP32 embedding lookups in
both host-staged and device-resident parameter units. Transfers preserve
the packed shape and encoding. INT4 uses 128 bytes of codes and two
binary16 companions per 256 weights. NVFP4 uses eight bytes of codes
and the combined FP32 scale per 16 weights. Conversion checks each
decoded value for finite BF16 representation. Lookups gather codes
before decoding. CPU projections expand one row per worker and accumulate
FP32 products in column order after rounding the weights to BF16. On Apple
CPUs, MLX uses aligned BLAS tiles for INT4, bounded to 262,144 FP32 elements
or one complete row. Candle Metal widens dense BF16 weights in registers
and preserves column order for bias-free FP32 row-major affine projections.
MLX Metal decodes each selected code in the
kernel and uses row-major FP32 fused multiply-add order. A lane owns
one output and reuses a weight across up to four input rows. Embedding
lookups decode the requested rows directly on the device.
The residency ledger publishes packed
capacity. Cold admission retains the BF16 upper bound.

Tensor-parallel INT4 projections with column boundaries at multiples of
32 keep the selected codes. When a boundary splits a 256-weight group,
each 128-, 64- or 32-weight subdivision carries its original two FP16
companions. This costs 68, 36 or 20 bytes respectively. Conversion holds
the enclosing packed groups while extracting the shard.

Other devices, finer column selections, nested transforms and other
matrix formats can use dense
BF16 storage. Contiguous operands borrow checkpoint leases. Complete
dense block conversions on non-CUDA MLX initialize the native array
directly. Budget for dense fallbacks and conversion workspace.

The INT4 target rounds projection inputs to a symmetric per-token INT8 grid. Global K and V
use fractional Q4 groups of 32 before cache insertion. MLX and Candle CPU
store each resident full-attention group as 16 code bytes and two FP16
values for scale and offset. A 128-channel head occupies 80 bytes per key or value.
For causal FP32 prefill and decode, MLX CPU and Candle CPU read K and V
in 32-channel groups. Each group serves up to eight query rows at once.
Scratch holds one score row per query in that batch, including a single
row for ordinary decode. MLX Metal handles FP32 heads from 32 to 256
channels in multiples of 32. Four SIMD groups scan disjoint positions for
each query, combining online softmax sums and weighted values in
threadgroup memory. Neither the decoded history nor a score matrix is
needed. The packed paths handle implicit causal attention
across partition boundaries and observers that select only logits or other
non-KV values. Explicit masks, observers requesting keys or values, and
other devices use floating history views. Allow space for those views when
sizing the cache. In-memory forks preserve the encoding. Prompt-cache export
decodes one page of at most 128 positions per transfer, preserving the
floating head geometry on disk. On the first fractional append after
restore, MLX and Candle CPU repack the prefix only if decoding reproduces
both arrays bit for bit at the original precision. Otherwise the cache
continues in dense storage. Cold cache estimates retain the dense upper
bound. Paged caches apply their own storage policy to rounded values.
Other backends keep the rounded activation dtype. Tensor-parallel row projections share
per-token maxima. The ModelOpt target uses the stored MLP input scales and
E2M1 groups of 16 with E4M3 scales. It follows the package's unquantized KV
default. MLX computes the scales and rounded activations on the selected
stream. The portable fallback transfers values through the host. GGUF uses
its own encoded values.

Packed targets use eight-lane FP32 RMS reductions for token embeddings,
decoder block norms and Q/K normalization. The attention scale applies to
completed scores. The Apple CPU path for a single FP32 row and a dense
BF16 matrix uses aligned BLAS operands for bias-free row-major projections.
Up to eight tasks each widen one tile at a time. Each tile holds up to
262,144 FP32 elements or one complete row, whichever is larger, plus up to 15
alignment elements. Only the final tile can have fewer rows. Fixed tile
boundaries keep the dot product order independent of the worker count
and checkpoint buffer address. The prompt cache distinguishes fractional
Q4 and ModelOpt policies even when both materialize dense BF16 weights.

## Reproducing numerical comparisons

Use the Python environment pinned by
[the generated checkpoint requirements](../validation/generated_checkpoints/requirements.txt).
Set `MODEL` to an inventory target, `OUT` to a new path prefix outside the
repository and `ATOL` to the absolute tolerance for that comparison.
The reference requires enough CPU memory for FP32 weights, about 112 GiB
before source buffers, activations and workspace.

```sh
cargo run --locked --profile conformance -p oi-kit-inference --no-default-features \
  --features mlx,image --example checkpoint_probe -- --model "$MODEL" \
  --device cpu --input-ids 200000,123,456,789 --decode-steps 4 --output "$OUT"
OMP_NUM_THREADS=8 python validation/muse_glimmer_reference.py "$OUT.json" --atol "$ATOL"
```

The runner authenticates each GGUF target, projector and assistant with
the [shared reader](../oi-kit-inference-evaluation/scripts/gguf_fp32_reference.py)
and decodes each tensor to dense FP32. For SafeTensors it verifies the
complete snapshot against the inventory. It binds the exact decoded weights to the
eager Transformers text model and compares every score in the final prefill
row and four cached rows, plus the greedy IDs. Relative tolerance is zero.

| Released target | Device | Absolute tolerance | Maximum absolute error | Greedy IDs |
| --- | --- | --- | --- | --- |
| BF16 | MLX CPU, Apple silicon | 0.0002 | 0.00004817 | 1556, 2325, 523, 1024, 671 |
| Q4_K GGUF | MLX CPU, Apple silicon | 0.0002 | 0.00007868 | 946, 858, 481, 946, 858 |
| INT4 | MLX CPU, Apple silicon | 0.5 | 0.00000191 | 1556, 858, 481, 1556, 2325 |
| NVFP4 | MLX CPU, Apple silicon | 0.5 | 0.00000691 | 3149, 2325, 523, 1024, 671 |

All four targets match the reference greedy IDs and pass the score
comparison across 1,010,240 logits per target. Each comparison uses identical
encoded weights on both sides and measures execution differences within
that profile, separately from quantization loss relative to BF16.

ModelOpt requests independent FP32 products per
attention head. For untiled FP32 attention on MLX CPU, the group axis
stays separate from the query axis and softmax uses four accumulation
lanes. Rotary tables use FP32 polynomial reduction for angles up to
15 radians in magnitude and system trigonometry beyond that range.
Small changes in attention can move a later MLP input across a
quantization boundary.

The [generated catalog](../validation/generated_checkpoints/catalog.json)
uses reduced weights for media, controlled execution, cache and selector
comparisons. Its 1.5 media reference pins Transformers revision
`db29288bb61f29535a855fa8611cf7c6d4b2c74e`. Generated results are separate
from the released-weight measurements above.

The generated INT4 and NVFP4 text cases compare 127 prefill positions and
four cached steps. The first step fills the resident 128-position allocation
and the next grows it. Both prompts include image and video IDs without
attached features. Glimmer substitutes embedding row zero for those IDs
before inserting any projected features. The draft's raw embedding lookup
continues to read the original table. For both four-bit text cases, CPU runs
compare a one-layer device window with fully resident execution on the
final prefill row and four cached rows. The prefill observer selects only
logits. The INT4 case saves the populated 127-token prefix to a directory,
resets the live session, restores the prefix and compares all four
continuation rows with uninterrupted decoding.
It repeats the comparison for the final two steps after restoring 129
tokens from two pages of global attention history.

| Generated case | Maximum text error | Maximum image error | Maximum video error | Maximum sampled video error |
| --- | --- | --- | --- | --- |
| MLX CPU INT4 | 8.94e-8 | 2.98e-8 | 5.96e-8 | 5.96e-8 |
| MLX CPU NVFP4 | 2.38e-7 | 1.79e-7 | 2.09e-7 | 1.94e-7 |
| MLX Metal INT4 | 1.49e-7 | 1.19e-7 | 2.38e-7 | 1.49e-7 |
| MLX Metal NVFP4 | 2.38e-7 | 2.09e-7 | 2.38e-7 | 2.79e-7 |
| Candle CPU INT4 | 1.49e-7 | 1.19e-7 | 2.38e-7 | 1.49e-7 |
| Candle Metal NVFP4 | 2.38e-7 | 2.09e-7 | 2.09e-7 | 1.79e-7 |
| Candle CPU NVFP4 | 2.16e-7 | 2.98e-7 | 2.09e-7 | 3.09e-7 |

The generated INT4 and NVFP4 DFlash2 cases run exclusively so the
52-layer targets, media probes and speculative replays can use all CPU
workers. On one MLX Metal device the generated INT4 DFlash2 case passes both
proposal seeds, with maximum absolute target and draft errors of 0.00106
and 0.00780. NVFP4 passes with maxima of 1.79e-7 and 8.34e-7 and rejects
all 18 proposals in seven rounds. These comparisons use the same generated
checkpoint runner and tolerances as CPU execution.

The generated INT4 target with DFlash2 passes MLX CPU Ring loopback with
two tensor ranks, two pipeline stages and combined 2×2 execution.
Two drafts share the target and prompt. The first rejects all 17
proposals across seven rounds. The second uses a different deterministic
seed for its packed matrices and accepts one of 15 proposals across six
rounds. Each rank compares committed output with target-only generation.
These runs exercise commitment and rollback on one host. Physical
multi-GPU execution remains unverified.

Use the [generated checkpoint environment](../validation/VALIDATION.md)
and set `OI_REFERENCE_PYTHON` to its Python executable.

```sh
cargo build --locked --profile conformance -p oi-kit-inference --no-default-features \
  --features mlx,distributed,image,audio,tensor-capture --example generated_checkpoint
for format in int4 nvfp4; do
  target/conformance/examples/generated_checkpoint "muse-glimmer-15-text-$format" \
    --backend mlx --device cpu:0 || exit 1
done
for topology in 2x1x1 1x2x1 2x2x1; do
  target/conformance/examples/generated_checkpoint muse-glimmer-15-draft-int4 \
    --backend mlx --device cpu:0 --ring "$topology" || exit 1
done
```

For Candle CPU, use `--features candle,image,audio,tensor-capture` and
`--backend candle` for the text cases. The Ring loop uses MLX.

Run the single-device Metal cases with the Metal feature enabled.

```sh
cargo build --locked --profile conformance -p oi-kit-inference --no-default-features \
  --features mlx,metal,distributed,image,audio,tensor-capture --example generated_checkpoint
for recipe in text-int4 text-nvfp4 draft-int4 draft-nvfp4; do
  target/conformance/examples/generated_checkpoint "muse-glimmer-15-$recipe" \
    --backend mlx --device metal:0 || exit 1
done
```

For the same GGUF target and prompt, teacher-forced continuation
`100,200,300,400` gives greedy IDs `946,2325,200,858,198` and maximum absolute
error 0.00006009 over the five compared rows. Replace `--decode-steps 4` with
`--teacher-forced-ids 100,200,300,400` to reproduce that comparison.

The MLX CPU CLI accepts six of six draft tokens in two verification rounds
for the following short request. This is a functional check of that request.
It does not estimate an acceptance rate for other prompts.

```sh
cargo run --locked --profile conformance -p oi-kit-inference-cli --no-default-features \
  --features mlx,vision -- --no-auto --device cpu --model "$MODEL" \
  --draft-model "$DRAFT" --speculative-draft-tokens 3 --temperature 0 \
  --reasoning-effort low --max-tokens 8 --telemetry-json "$OUT-telemetry.json" \
  "What is 2 + 3?"
```

With the same CLI request and `--max-tokens 5`, the released BF16 pair
accepts all three proposals in one round.

The full GGUF bundle also completes an MLX CPU request containing a still
image and three 924 by 924 PNG frames. Use the same CLI flags with
`--image "$FRAMES/1.png" --video-frames "$FRAMES" --video-fps 2`,
`--max-tokens 4` and the prompt “What letters are visible?”.
The run reports 1,513 prompt tokens and accepts three proposals in one
round. This is a functional check of the CLI.

For selector acceptance, use the same target, draft and output prefix as
the numerical comparison. The prediction probe accepts an external draft
in the execution plan. Disable optimistic lookahead to give the reference
one unambiguous three-proposal block. The reference checks the selected
IDs, all 16 scores per proposal and the greedy decisions.
The first five committed IDs match ordinary generation for all four pairs.
The maximum verification error compares the five captured target rows to
the eager reference. Relative tolerance is zero. Absolute tolerance is
0.0002 for BF16 and Q4_K and 0.5 for INT4 and NVFP4.

Packed SafeTensors targets verify proposals one row at a time so that
projection shapes match ordinary cached decode. Batched projection
rounding can change activation codes. Verification retains one checkpoint
for the block and joins the rows before observation and commitment.
This preserves rollback and incurs one target invocation per input row.

| Released pair | Anchor | First draft IDs | Maximum selector error | Maximum verification error |
| --- | --- | --- | --- | --- |
| BF16 | 1556 | 12413, 1102, 1556 | 0.00009537 | 0.00006772 |
| Q4_K GGUF | 946 | 4146, 280, 789 | 0.00012589 | 0.00007391 |
| INT4 | 1556 | 2325, 16, 946 | 0.11570740 | 0.00000191 |
| NVFP4 | 3149 | 8454, 1716, 2325 | 0.00006485 | 0.00000691 |

```sh
jq '.plan | .drafting.lookahead = false | .drafting.adaptive_lookahead = false' \
  "$OUT-telemetry.json" > "$OUT-plan.json"
cargo run --locked --profile conformance -p oi-kit-inference --no-default-features \
  --features mlx,image,tensor-capture --example embedded_prediction_probe -- \
  "$MODEL" 200000,123,456,789 "$OUT-capture" "$OUT-plan.json"
OMP_NUM_THREADS=8 python validation/muse_glimmer_reference.py "$OUT.json" \
  --atol "$ATOL" --draft "$DRAFT" --capture "$OUT-capture"
```

With the GGUF target alone on MLX CPU, `--estimate-memory-tokens 1048320
--max-tokens 256` requests 1,048,576 positions. The forecast reports
28,080,865,280 bytes of persistent state at decode and
`InsufficientInformation` for total memory. This measures the forecast
only. The separate 13 GiB calculation above assumes BF16.

The published BF16 tokenizer and template match Transformers on 40 rendered
prompts and token sequences. The cross-product covers a single user message,
reasoning history, a supplied function and a completed tool call with its
result, with and without a generation prompt, at each effort and the default.

## Released image and video scores

The prepared prompt interleaves text, a rectangular still image and two
different video frames on 4 by 8 patch grids. It exercises the released
vision tower, temporal kernels, spatial pooling, adapter and decoder. It
starts after host resizing and normalization. The publisher model consumes
the same patch tensors, with eight image and two video placeholders.
The continuation is teacher-forced with IDs `100,200,300,400`.

The MLX CPU row-major FP32 affine uses the bias as the initial accumulator
for dense and streamed weight-only vision projections. The latter consumes
decoded blocks directly. Both released pairs match all five greedy decisions
and pass all 1,010,240 scores at absolute tolerance 0.0002 and zero
relative tolerance.

| Target | Greedy IDs | Maximum absolute error | Scores outside tolerance |
| --- | --- | --- | --- |
| BF16 | 1106, 858, 100, 858, 198 | 0.00008535 | 0 |
| Q4_K with official projector | 19, 858, 100, 858, 198 | 0.00013208 | 0 |

Use the [publisher source setup](../validation/VALIDATION.md) for the
generated checkpoint environment. Set `OUT` to a new absolute path outside
the checkout. Keep the pinned projector beside the GGUF target.

```sh
python validation/muse_glimmer_media.py "$OUT"
cargo run --locked --profile conformance -p oi-kit-inference --no-default-features \
  --features mlx,image --example checkpoint_probe -- --model "$MODEL" \
  --device cpu --prepared-reference "$OUT/prompt.json" --output "$OUT/probe"
OMP_NUM_THREADS=8 python validation/muse_glimmer_reference.py "$OUT/probe.json" --atol 0.0002
```
