# Mistral 3 causal generation

[Pixtral 12B and Pixtral Large](pixtral.md) use the same dense decoder and
vision tower with a direct projector and their own vocabulary policies.
The merged-patch releases are described below.

[Mistral Small 4, Leanstral and Large 3](mistral-mla.md) share this image pipeline with a routed latent-attention decoder.

The `mistral3` family shares the dense decoder, Pixtral tower, patch merger,
projector, placement and cache machinery with the corresponding components of
Nemotron-Labs-Diffusion. It uses causal attention throughout the language
decoder. There is no masked canvas or self-draft adapter. The decoder policies
differ in their head geometry, rotary tables and query gain.

| Decoder | Width | Layers | FFN | Position policy |
| --- | ---: | ---: | ---: | --- |
| Ministral 3 3B and Shieldstral 1.0 | 3072 | 26 | 9216 | YaRN and position-dependent query gain, tied head |
| Ministral 3 8B | 4096 | 34 | 14336 | YaRN and position-dependent query gain |
| Ministral 3 14B | 5120 | 40 | 16384 | YaRN and position-dependent query gain |
| Small 3.1 Base and Instruct, Small 3.2, Magistral Small 2509 | 5120 | 40 | 32768 | ordinary RoPE with base 1e9, 131072 positions |
| Devstral Small 2 24B | 5120 | 40 | 32768 | YaRN ×48 from 8192, base 1e8, query coefficient 0.1 |
| Devstral 2 123B and Medium 3.5 128B | 12288 | 88 | 28672 | YaRN ×64 from 4096, base 1e6, no query gain |

All decoders use 128-wide heads and eight KV heads. The 88-layer decoders
have 96 query heads and a 262144-position limit. Their YaRN fast and slow
coefficients are 4 and 1. Native `apply_scale=true` preserves rotary amplitude
with `mscale=1` and `mscale_all_dim=0` even with zero query gain. The other
decoders have 32 query heads. Devstral Small 2 declares 393216 positions
in its configuration and advertises a 256k window.

Devstral 2 has a standalone causal LM with no image parameters. Medium 3.5
uses 48 Pixtral layers with width 1664, FFN width 8192 and 16 heads of
width 104. The other image towers have 24 layers and 64-wide heads.
Medium's native −1 delimiter fields defer to the processor. Its Tekken
vocabulary assigns 12 and 13 to the row break and image end.

BF16 matrices retain their source storage. The decoder uses FP32 embedding lookup and KV state.
Static E4M3 text projections follow the
[Transformers activation quantizer](https://github.com/huggingface/transformers/blob/v5.5.0/src/transformers/integrations/finegrained_fp8.py#L248-L284)
and the [tensor-scale contraction](https://huggingface.co/kernels-community/finegrained-fp8/blob/0fc209e04af4db8fb02cc9416d44a9a28d4b2c71/build/torch-cuda/matmul.py#L161-L170).
The input divided by its calibration scale rounds to E4M3FN with saturation
and ties to even. FP32 products of unscaled activation and weight values
accumulate in groups of 128 input features. The complete dot product is
multiplied by the activation scale and then the weight scale. Static weights
retain one byte per element through loading, partitioning and residency.
MLX Metal rounds activations on the selected stream. Its vector and matrix
kernels unpack weights in registers. Matrix tiles use exactly representable
FP16 operands and FP32 accumulators. The single-row kernel pairs the two
64-feature halves and reduces four groups of four lanes in order.
Row-parallel projections apply the scales after reduction. The portable
fallback expands the selected matrix and uses ordered FP32 products.

Published static checkpoints default to this arithmetic. Explicit
`quantization_config.dequantize` of `true` in the Transformers configuration
selects dense FP32 activations and folds the weight scale into the expanded
weights. These policies have separate prompt-cache identities.

Static FP8 rounding can amplify a one-ULP difference at a quantization
midpoint. The static path requests full-width FP32 normalization and
post-product attention scaling. For 64- and 128-wide heads with 4 to 256
keys, Metal computes grouped products with explicit FP32 reduction order
and four softmax accumulation chains. Metal dispatches the query rows
together when they fit in one live batch. The full query length selects
the prefill or decode reduction. Larger key sets use the shared bounded
attention implementation. Rotary tables use paired FP32 range reduction
for small angles. The image path retains separate spatial coordinates and
attention per image, then projects the concatenated merged cells with
vector erf GELU.

SiLU uses the exponential of the negated input followed by FP32 division.
The reference uses eight CPU workers and a minimum grain size of 32,768
elements. Each range uses vector math on groups of eight and scalar math
on the remaining elements. Metal reproduces these rounding boundaries
in one pointwise kernel. Changing the reference worker count can change
which activations use the scalar exponential.

The image processor aligns RGB images to merged 28-pixel cells, normalizes
the pixels and packs 14-pixel patches. Image features replace the `[IMG]`
positions in row order. The language model embeds the remaining tokens,
including `[IMG_BREAK]` after intermediate rows and `[IMG_END]` after the last.
Each image has its own two-dimensional rotary coordinates. Decoder positions
continue across text and images.

## Artifacts

[Shieldstral 1.0](shieldstral.md) uses the 3B decoder and Pixtral processor.
Its classification readout, pinned reference environment and decision scores
are documented separately.

The [SafeTensors revisions](../validation/mistral3_safetensors.json) cover
the decoders above, including both Small 3.1 releases.
An indexed or single-file Transformers checkpoint takes precedence over the
native layout with `params.json` and either `consolidated.safetensors` or
`consolidated.safetensors.index.json` and its shards. Native tensors use
adjacent rotary pairs. The FP8 loader reorders native Q/K rows to match
the Transformers channel order before attention. Keep the release's tokenizer and template next to
the weights. The facade reads `tokenizer.json` or reconstructs the Tekken
vocabulary from `tekken.json`, including the implicit v7 reserved prefix.
Small 3.2 and Magistral Small have v11 and v13 fallback templates respectively.
Base checkpoints and native directories without an instruction template can
use raw completion.

The [GGUF manifest](../validation/mistral3_gguf.json) pins language files,
shards and projectors by repository, revision and SHA-256. Language weights
alone supply text. Image input needs a matching Pixtral projector.
Ministral, Devstral Small 2 and Medium use the `mistral3` namespace.
Small, Magistral and standalone Devstral 2 use `llama` with Tekken metadata
and release-specific geometry. The anonymous ggml-org Small 3.1 projector
requires its exact SHA-256 and the corresponding Instruct decoder name.
The Devstral Small 2 projector reports the FFN width for projection size.
Admission checks the actual decoder-facing tensors against 5120.

The MLX 3B 4-bit release includes a channels-last patch kernel and an
affine projector. The pinned Small 3.2 MLX 4-bit release contains language
weights only. The Devstral Small 2 and Medium MLX conversions retain a
dense readout and projector. Devstral 2 has an affine readout.

The [Small 3.1 MLX 4-bit export](https://huggingface.co/mlx-community/Mistral-Small-3.1-24B-Instruct-2503-4bit/tree/46135ef3c556bfed61013d8789bd26af02e416c4)
has a stale ten-shard index for three physical files and declares GELU
in place of the publisher's SiLU vision activation. The original metadata
fails admission. A separately corrected copy passes inspection and the
eight-row text and image comparison. For this comparison, copy the
Small 3.1 Instruct publisher configuration and tokenizer/processor
sidecars, add the conversion's `quantization` object to `config.json`,
and build `model.safetensors.index.json` with a `weight_map` assigning
each tensor name to its actual shard from the three SafeTensors headers.
The 1155 tensor entries and their values are unchanged. The result below
applies only to this corrected metadata.

CLI inspection with `--no-auto --estimate-memory-tokens 64` accepts the
published headers and indices of the 12 Ministral configurations in the
manifest and the Small 3.2 language-only MLX conversion. This checks tensor
geometry and cold planning with sparse placeholders. Numerical acceptance
uses the actual payloads below.

The same inspection accepts the Transformers and native layouts for
Small 3.1 Base and Instruct, Magistral Small, both Devstrals and Medium,
the three pinned Devstral and Medium MLX conversions and all five new
GGUF language layouts with their applicable projectors. These checks use
published indices, metadata and tensor headers, with a complete verified
Small 3.1 projector. At 64 input positions and a 1 GiB allocator cache the
static FP8 parameter forecasts are 26,671,659,200 bytes for Devstral Small 2,
128,253,743,936 for Devstral 2 and 138,966,630,208 for Medium. Native and
Transformers headers agree in mapped names, shapes and types for the 585
parameters of each Small 3.1 and Magistral release, 1145 parameters
and scales for Devstral Small 2, 2027 for Devstral 2 and 2465 for Medium.
Header inspection checks admission and planning. The score table below
identifies the layouts tested with complete payloads.

On a 256 GiB unified-memory Metal device the 14B FP8 text forecast includes
16,605,329,600 parameter bytes for static activations and 53,095,772,160
for explicit dequantization. The static plan retains packed decoder weights
and 280 pairs of FP32 scales.
The native allocator cache limit alone exceeds the 128 GiB application
budget and yields `InsufficientInformation`. With a 1 GiB allocator cache,
both plans report `LikelyFit`. For 64 input and 256 generated positions
the estimated lifecycle upper bounds are 21.77 GB and 58.49 GB respectively.

```sh
target/debug/oi-kit-inference --model "$HF" --device metal:0 --no-auto \
  --no-prepared-cache --estimate-memory-tokens 64 --memory-budget-bytes 137438953472 \
  --allocator-cache-limit-bytes 1073741824 --memory-report "$OUT/memory.json"
```

## Chat and images

The Metal CLI receives a red 58×87 PNG followed by a green 87×58 PNG.
Ministral 3B and Small 3.2 BF16 Instruct both identify red then green.
The 3B run uses a three-token prefill chunk limit. With Q4_K_M weights and
adjacent F16 projectors, Small 3.2 also identifies both colors. Ministral
3B Q4_K_M answers green then yellow-green. CPU FP32 replay of the same
conversion and rendered prompt (544 tokens before image expansion, including
the embedded template's literal `{today}` placeholder) reproduces the
incorrect 40-token response.
The prepared cache is disabled for Small Q4_K_M because the expanded
weights exceed the default 32 GiB cache limit.

```sh
cargo run -p oi-kit-inference-cli --no-default-features --features mlx,metal,vision -- \
  --model "$HF" --device metal:0 --no-auto --no-prepared-cache --temperature 0 --max-tokens 48 \
  --prefill-chunk-size 3 --image red.png --image green.png "List the two colors in order."
```

The 3B Reasoning template uses `[THINK]` and `[/THINK]`. With
`--hide-reasoning --temperature 0 --max-tokens 160`, the prompt
`What is 2 + 3? Answer with the number only.` produces visible output `5`.
The 3B Instruct tool check uses one required `weather(place: string)`
call and the prompt `What is the weather in Madrid?`. The response parser
returns the argument `{"place":"Madrid"}` and completes the grammar.

The v11 Small fallback and v13 Instruct templates support named JSON
tool calls. The v11 history carries a nine-character ID. The Small fallback
matches mistral-common 1.13.1 on the complete token sequence for a
`Weather?` user message, assistant `weather` call for Madrid with ID
`123456789`, and `sunny` result. Both GGUF tokenizers and Small's
`tekken.json` match the same reference on `<s>[INST]Héllo 123 世界 🌍[/INST]`.

The portable prepared-chat API and mistral-common 1.13.1 produce identical
token sequences for all five chat releases with system text `Test.`, the
weather prompt and the tool history above (description `Forecast`, required
parameter `place`). Magistral and Medium include the assistant reasoning
`Check.` before the call. The v13 protocol puts tools at the first user turn
and omits call IDs on the wire. Medium's v15 template accepts `none` and
`high` through `reasoning_effort`. Both render the corresponding
`[MODEL_SETTINGS]` block. Small 3.1 Base has no chat template.
A 28×56 RGB image maps to `10,12,10,13` in all four image tokenizers.

## Parallel and controlled execution

Each rank prepares the same grid, marker sequence and media identity.
The existing Pixtral stage plan assigns vision layers and the spatial
projector. The dense decoder owns rank-local attention cache entries.
The generated fixtures exercise ordinary and controlled runs, text rewind,
media prefix retention, fork and replacement by different pixels of the same
size. Local MLX Ring on CPU passes two-way TP for Ministral BF16 and FP8,
two-stage PP for Small BF16 and combined two-way TP and PP for Ministral BF16.
These checks compare generation and reuse within the selected execution.
Local CPU Ring also passes two-way TP for Devstral Small 2, two-stage
PP for Devstral 2 and combined TP/PP for Medium. These use compact fixtures
and local ranks. The single-device reference below supplies the numerical comparisons.

```sh
cargo build -p oi-kit-inference --no-default-features --features mlx,metal,distributed,image,audio,tensor-capture --example generated_checkpoint
fixture=target/debug/examples/generated_checkpoint
"$fixture" ministral3-bf16 --backend mlx --device cpu:0 --ring 2x1x1
"$fixture" ministral3-fp8 --backend mlx --device cpu:0 --ring 2x1x1
"$fixture" mistral-small32-bf16 --backend mlx --device cpu:0 --ring 1x2x1
"$fixture" ministral3-bf16 --backend mlx --device cpu:0 --ring 2x2x1
"$fixture" devstral-small2-fp8 --backend mlx --device cpu:0 --ring 2x1x1
"$fixture" devstral2-fp8 --backend mlx --device cpu:0 --ring 1x2x1
"$fixture" mistral-medium35-fp8 --backend mlx --device cpu:0 --ring 2x2x1
```

## Numerical acceptance

The [reference runner](../validation/mistral3_reference.py) uses Torch 2.10.0,
Transformers 5.5.0, safetensors 0.8.0, NumPy 2.4.6 and gguf 0.19.0 on CPU
with eager FP32 evaluation. The GGUF path uses the shared FP32 decoder on the
exact encoded files and reverses the converter's Q/K permutation. MLX affine
values are unpacked from the same words, scales and biases. The native FP8
check compares all 822 executed parameters and scales byte for byte with the
Transformers export after mapping names and rotary layout. The 78 auxiliary
Q/K/V calibration values are absent from that export.

The Small 3.1 Base, Devstral 2 and Medium 3.5 native probes use the published native
headers and the corresponding verified Transformers payloads in native
tensor order, with interleaved rotary pairs. Each complete native file
matches its publisher's SHA-256 before use. For Devstral 2 and Medium 3.5
the two layouts produce byte-identical probe scores.

The MLX Metal comparison uses the full 131072 scores at the final prefill
position and after each of three cached inputs `1024,4321,1234`. Text uses
`1,3,1212,4242,4`. The image case inserts 4×2 and 2×4 patch grids after
`3` and `1212`. Each row requires finite scores, relative L2 at most 0.02,
cosine similarity at least 0.999, at least four common top-five tokens and
the same greedy ID. Values below are worst relative L2 across four rows per
input. ID agreement covers both inputs.

| Artifact (Instruct unless specified) | Text | Two images | IDs | Result |
| --- | ---: | ---: | ---: | --- |
| 3B BF16 | 0.0000060 | 0.0000051 | 8/8 | pass |
| 3B Base BF16 | 0.0000097 | 0.0000096 | 8/8 | pass |
| 3B Reasoning BF16 | 0.0000040 | 0.0000089 | 8/8 | pass |
| 8B BF16 | 0.0000077 | 0.0000060 | 8/8 | pass |
| 8B Base BF16 | 0.0000136 | 0.0000124 | 8/8 | pass |
| 8B Reasoning BF16 | 0.0000034 | 0.0000051 | 8/8 | pass |
| 14B BF16 | 0.0000065 | 0.0000040 | 8/8 | pass |
| 14B Base BF16 | 0.0000213 | 0.0000079 | 8/8 | pass |
| 14B Reasoning BF16 | 0.0000063 | 0.0000062 | 8/8 | pass |
| Magistral Small 2509 BF16 | 0.0000047 | 0.0000250 | 8/8 | pass |
| Magistral Small 2509 native BF16 | 0.0000048 | 0.0000260 | 8/8 | pass |
| Small 3.1 Base BF16 | 0.0000063 | 0.0000062 | 8/8 | pass |
| Small 3.1 Base native BF16 | 0.0000062 | 0.0000077 | 8/8 | pass |
| Small 3.1 Instruct BF16 | 0.0000058 | 0.0000071 | 8/8 | pass |
| Small 3.1 Instruct native BF16 | 0.0000060 | 0.0000096 | 8/8 | pass |
| Devstral Small 2 static FP8 | 3.27e-7 | 3.31e-7 | 8/8 | pass |
| Devstral Small 2 native static FP8 | 3.27e-7 | 3.31e-7 | 8/8 | pass |
| Devstral 2 static FP8 | 1.93e-6 | text only | 4/4 | pass |
| Devstral 2 native static FP8 | 1.93e-6 | text only | 4/4 | pass |
| Medium 3.5 static FP8 | 4.13e-7 | 2.94e-7 | 8/8 | pass |
| Medium 3.5 native static FP8 | 4.13e-7 | 2.94e-7 | 8/8 | pass |
| Small 3.2 BF16 | 0.0000059 | 0.0000747 | 8/8 | pass |
| 3B Q4_K_M | 0.0000076 | 0.0001232 | 8/8 | pass |
| Small 3.1 Instruct IQ2_M | 0.0000081 | 0.0001723 | 8/8 | pass |
| Magistral Small 2509 Q4_K_M | 0.0000057 | 0.0003556 | 8/8 | pass |
| Devstral Small 2 Q4_K_M | 0.0000089 | 0.0002871 | 8/8 | pass |
| Devstral 2 Q4_K_M (disk streamed) | 0.0000110 | text only | 4/4 | pass |
| Medium 3.5 Q4_K_M (disk streamed) | 0.0000180 | 0.0004875 | 8/8 | pass |
| Small 3.2 Q4_K_M | 0.0000043 | 0.0002396 | 8/8 | pass |
| 3B MLX 4-bit | 0.0000057 | 0.0066605 | 8/8 | pass |
| Small 3.1 Instruct MLX 4-bit (corrected metadata) | 0.0000090 | 0.0032962 | 8/8 | pass |
| Devstral Small 2 MLX 4-bit | 0.0000163 | 0.0074861 | 8/8 | pass |
| Devstral 2 MLX 4-bit | 0.0000086 | text only | 4/4 | pass |
| Medium 3.5 MLX 4-bit | 0.0000109 | 0.0122634 | 8/8 | pass |
| Small 3.2 MLX 4-bit | 0.0000061 | text only | 4/4 | pass |
| 3B FP8 with explicit dequantization | 0.0000038 | 0.0000037 | 8/8 | pass |
| 8B FP8 with explicit dequantization | 0.0000078 | 0.0000040 | 8/8 | pass |
| 14B FP8 with explicit dequantization | 0.0000032 | 0.0000057 | 8/8 | pass |
| 3B static FP8 | 2.35e-7 | 2.46e-7 | 8/8 | pass |
| 3B native static FP8 | 2.35e-7 | 2.46e-7 | 8/8 | pass |
| 8B static FP8 | 3.43e-7 | 3.39e-7 | 8/8 | pass |
| 14B static FP8 | 3.79e-7 | 4.85e-7 | 8/8 | pass |

Across the three Ministral static FP8 Transformers releases, all 24 rows meet the
same score criteria. All 24 greedy IDs and top-five sets agree. The native
3B export is counted separately above. The comparisons cover these inputs
and cache lengths. Longer contexts can change the reduction order.

For 14B the Transformers loader reports a tie hint on the outer model.
It retains the two distinct embedding and output matrices, consistent
with the untied text configuration.

The [FP8 reference](../validation/generated_checkpoints/mistral3_weights.py)
uses eager Torch FP32 products for each group. On 3B the upstream Transformers
5.5.0 `FP8Linear` with the same CPU contraction in place of its Triton kernel
produces byte-identical prefill and cached scores on both inputs across all
182 static projections. This checks the activation and scale policy on CPU.
CUDA and Triton execution are unverified.

The static FP8 vision path computes the rotary frequency table once per
image batch. It rounds the positive power to FP32 before taking the
reciprocal. On Metal, short FP32 attention uses ordered products and
four-lane softmax for 64-, 104- and 128-wide heads. Medium uses width 104.

In a separate diagnostic, evaluating only the decoder SiLU as `x * torch.sigmoid(x)`
instead of Torch's fused SiLU changes the activation by at most
4.77 × 10⁻⁷ on the same input to that operator. Within the CPU reference
this produces worst score relative L2 of 0.05602 and 0.08895 respectively
and changes the second image continuation from 1088 to 1073. This measures
sensitivity and does not establish parity or isolate every runtime difference.

### Conversion differences

This comparison uses two CPU references. It measures the change from the
publisher's weights to each converted artifact, separately from the Metal
acceptance rows above. Text and image columns show the largest absolute
score differences. Changed IDs count greedy predictions on the same
teacher-forced path.

| Conversion | Publisher baseline | Text | Two images | Changed IDs |
| --- | --- | ---: | ---: | ---: |
| 3B Q4_K_M | BF16 | 1.763 | 1.675 | — |
| 3B MLX 4-bit | BF16 | 2.936 | 3.542 | — |
| 3B static FP8 | BF16 | 1.203 | 1.085 | — |
| Small 3.2 Q4_K_M | BF16 | 2.478 | 3.171 | — |
| Small 3.1 Instruct IQ2_M | BF16 | 4.872 | 6.583 | 3/8 |
| Small 3.1 Instruct MLX 4-bit (corrected metadata) | BF16 | 2.900 | 4.543 | 4/8 |
| Magistral Small 2509 Q4_K_M | BF16 | 1.696 | 6.303 | 2/8 |
| Devstral Small 2 Q4_K_M | static FP8 | 2.226 | 3.810 | 0/8 |
| Devstral Small 2 MLX 4-bit | static FP8 | 3.383 | 3.269 | 4/8 |
| Devstral 2 Q4_K_M | static FP8 | 5.711 | text only | 1/4 |
| Devstral 2 MLX 4-bit | static FP8 | 4.621 | text only | 2/4 |
| Medium 3.5 Q4_K_M | static FP8 | 2.727 | 3.506 | 4/8 |
| Medium 3.5 MLX 4-bit | static FP8 | 8.852 | 10.246 | 7/8 |

Streaming and resident decoding of Devstral Small 2 MLX 4-bit produce
byte-identical reference scores for both inputs.

### Reproduction

Set `HF` to the pinned SafeTensors directory and `OUT` to an off-tree output
directory. For GGUF, use the corresponding publisher configuration in `HF`, add
`--gguf "$PAIR"` to reference generation, and pass the pinned language file
to both probes plus `--projector` with the manifest's projector path to
the image probe. Retain the manifest's relative paths for split releases.
For native checks, set `HF` to the matching Transformers directory, use the
native directory for both probes and add `--native "$NATIVE"` to comparison.
Skip the image probe for standalone Devstral 2 and the text-only Small MLX conversion.
Use `--stream-fp8` with the CPU reference to keep static weights file-backed
and expand each projection to FP32 only for its operation. For large GGUF
and affine MLX conversions, `--stream-packed` binds a dense CPU FP32
matrix to each decoder projection for the duration of its forward call.
Both modes use the same eager Transformers operators and score criteria.
To reproduce the explicit dequantization rows, set
`quantization_config.dequantize` to
`true` in a separate copy of the FP8 configuration for both runners.
Keep all weights and scales unchanged.

The split GGUF releases use `--stream-packed` for the CPU reference and
`--residency-plan` with the following JSON for Metal. The GGUF loader
materializes dense FP32 weights. Full resident weights alone exceed
the 256 GiB test machine's memory for both the 123B and 128B models.

```json
{"mode":"dense_disk_stream","device_budget_bytes":34359738368,"host_budget_bytes":34359738368,"host_lookahead":1,"background_queue":1}
```

```sh
python validation/mistral3_reference.py "$HF" "$OUT"
cargo build -p oi-kit-inference --no-default-features --features mlx,metal,image --example checkpoint_probe
probe=target/debug/examples/checkpoint_probe
"$probe" --model "$HF" --device gpu --warmup-runs 0 --input-ids 1,3,1212,4242,4 \
  --teacher-forced-ids 1024,4321,1234 --output "$OUT/textgpu"
"$probe" --model "$HF" --device gpu --warmup-runs 0 --prepared-reference "$OUT/images.json" \
  --output "$OUT/image-actual"
python validation/mistral3_reference.py "$HF" "$OUT" --compare "$OUT"
```

With `--stream-fp8`, all eight Devstral Small 2 reference score rows
are byte-identical to the resident CPU result. The CPU implementation
and worker count matter for static activation rounding. With Torch 2.15.0
and Transformers 5.27.0 instead of the release reference versions, the
same Metal scores compared against the same checkpoint fail the gates
(worst relative L2 0.138 text and 0.0942 images, 6/8 greedy IDs). The
compact CI fixtures use this newer stack separately.

The [supplementary text runner](../validation/mistral3_fp8.py) scores 32
fixed continuation tokens after a 128-token prompt. It also compares free
generation on 3B and Devstral Small 2. The first prediction comes from
prefill. All 65 free predictions agree on both releases. This small sample measures divergence separately
from the acceptance criteria. Omit `--generate` and
the second probe for the teacher-forced comparison alone.

| Static FP8 | Teacher-forced IDs | Worst relative L2 | Metal perplexity | CPU perplexity |
| --- | ---: | ---: | ---: | ---: |
| 3B | 33/33 | 2.39e-7 | 24.403 | 24.403 |
| 8B | 33/33 | 3.61e-7 | 17.485 | 17.485 |
| 14B | 33/33 | 4.16e-7 | 20.385 | 20.385 |
| Devstral Small 2 | 33/33 | 3.83e-7 | 19.404 | 19.404 |

```sh
python validation/mistral3_fp8.py "$HF" "$OUT" --generate
"$probe" --model "$HF" --device gpu --input-ids "$(cat "$OUT/prompt")" \
  --teacher-forced-ids "$(cat "$OUT/continuation")" --warmup-runs 1 --output "$OUT/perf"
"$probe" --model "$HF" --device gpu --input-ids "$(cat "$OUT/prompt")" \
  --decode-steps 64 --warmup-runs 0 --output "$OUT/long"
python validation/mistral3_fp8.py "$HF" "$OUT" --generate --probe "$OUT"
```

The released Devstral Small 2 static FP8 image probe produces identical
tensors with resident, host-layerwise and disk-streamed weights using
the following bounded plans.

```json
{"mode":"layerwise_host","device_layer_window":1,"device_budget_bytes":8589934592,"host_budget_bytes":68719476736}
```

```json
{"mode":"dense_disk_stream","device_budget_bytes":8589934592,"host_budget_bytes":8589934592,"host_lookahead":1,"background_queue":1}
```

The released 3B BF16 image probe produces identical tensors with resident
weights and both of these `--residency-plan` files.

```json
{"mode":"layerwise_host","device_layer_window":1,"device_budget_bytes":4294967296,"host_budget_bytes":34359738368}
```

```json
{"mode":"dense_disk_stream","device_budget_bytes":4294967296,"host_budget_bytes":4294967296,"host_lookahead":1,"background_queue":1}
```

For 3B static FP8, both resident exports produce byte-identical prompt IDs,
continuation IDs, greedy predictions, prefill scores and cached scores on
both inputs. The native image probe with the same disk plan also matches
the resident Transformers export on all five tensors.

For 14B static FP8, resident loading and the following layerwise plan
produce identical bytes for those five tensors per input. Both placements
pass the independent FP32 score criteria.

```json
{"mode":"layerwise_host","device_layer_window":1,"device_budget_bytes":8589934592,"host_budget_bytes":68719476736}
```

The generated checkpoint catalog covers both decoder policies in BF16,
Ministral FP8 with static and explicitly dequantized activations, and
language-only Small MLX affine 4-bit. All five cases pass single-device
MLX Metal and Candle Metal checks for full prefill, cached decode,
storage and cache equivalence. The four multimodal cases also exercise
pixel preprocessing and controlled media replacement. They use Torch
2.15.0 and Transformers 5.27.0, two decoder layers and two vision layers.
The reduced original context of eight positions exercises Ministral's
query gain. The static FP8 fixture uses a 320-wide down projection to
exercise two complete products and a 64-feature tail. GGUF and multimodal
MLX comparisons use released files outside the generated suite.

The three additional static FP8 profiles pass publisher comparisons on
MLX CPU, MLX Metal, Candle CPU and Candle Metal. The Devstral 2 case
uses `Ministral3ForCausalLM` with text only. Devstral Small 2 and Medium
exercise both text and image inputs, including a 104-wide Medium vision
head. For each of the five text and image inputs, the replay digest
agrees across all four backend and device pairs. Small 3.1 and Magistral
share the Small BF16 fixture.

### Context limits

The [context runner](../validation/mistral3_context.py) uses one-layer BF16
fixtures with a 64-token vocabulary, 128-dimensional heads and the Small
3.2, Ministral 14B, Devstral and Medium rotary configurations. Each runtime
prefills all but three positions and decodes the final three. For a single
layer, the keys and values depend only on the embeddings. The independent
FP32 reference populates the prefix with the Transformers normalization,
projection and rotary operators, then executes the model for the four
scored positions. This avoids allocating a quadratic eager attention mask.
The comparison uses the same score criteria as the released checkpoints.

On MLX Metal the worst relative L2 is 0.0000992 for Small at 131072
positions and 0.0001550 for Ministral at 262144 positions. Both fixtures
match all four greedy IDs and all five top tokens on each row.

```sh
python validation/mistral3_context.py "$OUT" --profile mistral --profile ministral3
for kind in mistral ministral3
do
  d="$OUT/$kind"
  "$probe" --model "$d" --device gpu --input-ids-file "$d/ids.json" \
    --teacher-forced-ids 21,33,45 --prefill-chunk-tokens 1024 --warmup-runs 0 --output "$d/out"
done
python validation/mistral3_context.py "$OUT" --profile mistral --profile ministral3 --compare
```

Full-length runs of released checkpoints and physical distributed execution
are unverified.

The compact Devstral Small 2 and Medium fixtures also emit native indexed
shards with adjacent Q/K rows. The commands below score the first position after
the original YaRN window and the next three cached inputs. Devstral Small 2 reaches 8196
positions, Medium and standalone Devstral 2 reach 4100. Worst relative L2
is 0.000292, 0.001085 and 0.000974 respectively on MLX Metal. All twelve
rows agree on the greedy ID and top five. With `--positions 16388`,
the tiled attention path passes for Medium and Devstral 2 with worst
relative L2 of 0.000974 and 0.000720 respectively. All eight greedy IDs
and top-five sets match. Omit `--positions` in both calls to use the full
configured length.

```sh
for profile in devstral-small2 medium35 devstral2
do
  d="$OUT/$profile"
  positions=4100
  if [ "$profile" = devstral-small2 ]; then positions=8196; fi
  model="$d/native"
  native=--native
  if [ "$profile" = devstral2 ]; then model="$d"; native=; fi
  python validation/mistral3_context.py "$OUT" --profile "$profile" --positions "$positions"
  "$probe" --model "$model" --device gpu --input-ids-file "$d/ids.json" \
    --teacher-forced-ids 21,33,45 --prefill-chunk-tokens 1024 --warmup-runs 0 --output "$model/out"
  python validation/mistral3_context.py "$OUT" --profile "$profile" --positions "$positions" --compare $native
done
```

The Candle probe reads the same token IDs, full-vocabulary reference
rows and greedy predictions from `ref.json` and `ref.safetensors`.
It prefills the entire prefix in 512-token chunks on Metal. The measured
length includes the three cached inputs. At 16388 positions the standalone
Devstral 2 fixture passes on both Candle and MLX with the same four greedy
IDs. Full-length results below use the compact fixtures.

| Profile | Positions | Worst relative L2 | Greedy IDs | Minimum top-five overlap |
| --- | ---: | ---: | ---: | ---: |
| Devstral Small 2 | 393216 | 0.0001167 | 4/4 | 5 |
| Devstral 2 | 262144 | 0.0002702 | 4/4 | 5 |
| Medium 3.5 | 262144 | 0.0002413 | 4/4 | 5 |

```sh
cargo build -p oi-kit-inference --no-default-features --features candle-metal,image --example candle_gguf_reference
for profile in devstral2 medium35 devstral-small2
do
  d="$OUT/$profile"
  python validation/mistral3_context.py "$OUT" --profile "$profile"
  target/debug/examples/candle_gguf_reference "$d" "$d/ref.safetensors" \
    --device metal:0 --prefill-chunk-tokens 512
done
```
