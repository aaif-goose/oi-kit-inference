# Pixtral 12B and Pixtral Large

Both releases use the [dense Mistral decoder and Pixtral tower](mistral3-validation.md).
The causal decoder uses ordinary RoPE with base 1e9, 128-wide heads and
eight KV heads. The image tower uses 16 heads, two-dimensional RoPE,
SiLU and independent attention per image.

| Release | Decoder layers × width | Query heads | Vision layers × width | Vocabulary | Image row break / end |
| --- | ---: | ---: | ---: | --- | --- |
| 12B 2409 | 40 × 5120 | 32 | 24 × 1024 | Tekken v3, 131072 | 12 / 13 |
| Large Instruct 2411 | 88 × 12288 | 96 | 40 × 1408 | SentencePiece v7, 32768 | 14 / 15 |

The shared RGB processor limits the long edge to 1024 pixels, rounds each
dimension up to a multiple of 16, resizes with antialiased bicubic sampling
and applies CLIP normalization. Each 16×16 patch supplies one feature.
Two linear projections with GELU between them map each feature directly
to decoder width. There is no spatial merger or pre-merger normalization.
The processor inserts one `[IMG]` (ID 10) per patch, followed by a row break
or the final image delimiter. Decoder positions continue across images.

## Artifacts and chat

[SafeTensors revisions](../validation/mistral3_safetensors.json) pin the
native and Transformers exports. Use one layout per directory.

- Native checkpoints use `params.json`, consolidated weights and either
  `tekken.json` (12B) or `tokenizer.model.v7m1` (Large). Native 12B has two
  projector biases. Native Large omits both.
- Transformers checkpoints use the `llava` wrapper with a Mistral decoder,
  Pixtral tower, full final-layer features and both projector biases.
  Keep `processor_config.json` and `preprocessor_config.json` with the weights.
  The pinned community Large export includes a 131072-entry tokenizer for a
  32768-row readout. Place the official Large `tokenizer.model.v7m1` beside
  those weights for chat. The loader prefers it and rejects a mismatched
  vocabulary. The 12B community configuration declares 1024000 positions.
  The native release specifies 131072.
- The [GGUF pairs](../validation/mistral3_gguf.json) use a `llama` decoder and
  an F16 Pixtral companion for images. The 12B conversion uses GPT-2 BPE with
  the Pixtral pre-tokenizer. Large embeds SentencePiece scores and control
  tokens. Its vocabulary identifies BOS and EOS even when their numeric
  metadata fields are absent. An explicit conflicting ID fails admission.
  Use an explicit projector path for Large or give its companion a filename
  starting with `mmproj` for automatic discovery. The shared decoder keeps
  supported GGUF matrices packed. The image companion uses dense tensors.

An explicit or published template takes precedence. The native templates
place the system prompt inside the last user instruction on 12B and in
dedicated system delimiters on Large. Both support interleaved user text
and images and previous assistant turns.

## Validation

The [reference runner](../validation/mistral3_reference.py) uses CPU eager
FP32 with Transformers 5.27.0, Torch 2.15.0, safetensors 0.8.0, NumPy 2.4.6
and gguf 0.19.0. It restores split-half Q/K rows from native or GGUF
interleaved weights. GGUF comparisons decode the exact pinned language
and vision files. The MLX Metal probes use the same prompt and continuation
IDs. They compare every vocabulary score after prefill and each of three
cached steps. The image case inserts 4×2 and 2×4 grids into the text prompt.
Each row requires finite scores, relative L2 ≤ 0.02, cosine ≥ 0.999,
at least four common top-five IDs and the same greedy ID.

| Artifact | Max text relative L2 | Max two-image relative L2 | Greedy matches |
| --- | ---: | ---: | ---: |
| 12B native BF16 | 0.00000795 | 0.0000166 | 8/8 |
| 12B Transformers BF16 | 0.00000966 | 0.0000162 | 8/8 |
| 12B Q4_K_M | 0.00000495 | 0.0000886 | 8/8 |
| Large Q2_K | 0.0000128 | 0.002172 | 8/8 |

All four comparisons pass with five shared top-five IDs per row.
The Large two-image probe produces identical score rows in resident and
disk-streamed execution. The Large CPU reference evaluates four decoder
layers at a time, retaining each prompt's prefill and cached step outputs
at group boundaries. The same schedule on 12B Q4_K_M reproduces the
ordinary reference runner's rows byte for byte. The commands below run the
same equations and load one matrix per call to limit peak memory.

All 585 parameters in the 12B Transformers export match the native
checkpoint after name and rotary layout conversion. Separately, comparing
the 12B Q4_K_M and BF16 FP32 references gives maximum relative L2 of 0.1462
for text and 0.3360 for images, with 7/8 greedy matches.

The full Large native and Transformers catalogs each have 52 shards
and about 248 GB of weights. Both sets of published headers resolve through
cold inspection. The complete BF16 payloads exceed available disk space.
Full BF16 numerical parity and the conversion delta from Large BF16 remain
unverified.

A separate reduced-depth comparison uses the unmodified BF16 parameters of
all 40 vision blocks, the projector, token embeddings, decoder block zero,
final normalization and readout. To reproduce it, select these tensors from
native shards 1, 51 and 52 or Transformers shards 1, 2 and 52 using the
published index. Retain every tensor outside decoder layers and those with
the decoder prefix `layers.0.` or `language_model.model.layers.0.`. Write a
single `consolidated.safetensors` or `model.safetensors` in a fresh directory
with the matching sidecars. Set only `n_layers` or
`text_config.num_hidden_layers` to 1. Large's Transformers `norm_eps` maps
to `rms_norm_eps` (1e-5). The MLX CPU probe uses `--residency-plan` with
`{"mode":"layerwise_host","device_layer_window":1,"device_budget_bytes":8589934592,"host_budget_bytes":34359738368}`.
Both subsets match all eight greedy IDs. Maximum relative L2 across the two
layouts is 0.000000840 for text and 0.0000110 for two images.

Native and embedded Large tokenization agrees with Mistral Common 1.13.1
for user instructions, system delimiters, assistant history and the text
following an image.

The generated `pixtral-safetensors-bf16` and `pixtral-large-safetensors-bf16`
cases exercise the two projector layouts with the shared text and image
drivers. Both pass the publisher comparison on Candle CPU, MLX CPU and
MLX Metal. Local CPU Ring passes two-way TP and combined two-way TP and PP
with reduced dimensions and local ranks. Physical multi-GPU execution is unverified.

## Reproduction

Use the [shared build and reference environment](mistral3-validation.md#numerical-acceptance)
with the versions above. Set `CONFIG` to the SafeTensors directory and
`OUT` to a separate directory for each comparison. For GGUF use the native
configuration, set `PAIR` to the directory containing the pinned files,
`MODEL` to the language file and `PROJECTOR` to the matching companion.
For Large set `STREAM_REFERENCE=1` when using the native or GGUF reference
to widen one decoder matrix at a time. Full FP32 weights exceed the 256 GiB
test machine's memory. For 12B Transformers set `NATIVE` to the native directory to compare weights.

```bash
cargo build --locked --release -p oi-kit-inference --no-default-features \
  --features mlx,metal,image,tensor-capture --example checkpoint_probe
probe=target/release/examples/checkpoint_probe
ref=()
run=(--model "${MODEL:-$CONFIG}" --device gpu --warmup-runs 0)
if [[ -n ${PAIR:-} ]]; then
  ref+=(--gguf "$PAIR")
  run+=(--projector "$PROJECTOR")
elif [[ -n ${NATIVE:-} ]]; then
  ref+=(--native "$NATIVE")
fi
if [[ -n ${STREAM_REFERENCE:-} ]]; then
  ref+=(--stream-packed)
fi
if [[ -n ${DISK_PLAN:-} ]]; then
  run+=(--residency-plan "$DISK_PLAN")
fi
python validation/mistral3_reference.py "$CONFIG" "$OUT" "${ref[@]}"
"$probe" "${run[@]}" --input-ids 1,3,1212,4242,4 \
  --teacher-forced-ids 1024,4321,1234 --output "$OUT/textgpu"
"$probe" "${run[@]}" --prepared-reference "$OUT/images.json" --output "$OUT/image-actual"
python validation/mistral3_reference.py "$CONFIG" "$OUT" "${ref[@]}" --compare "$OUT"
```

The Metal probes default to fully resident execution. To exercise bounded
disk streaming, set `DISK_PLAN` to a file containing the following JSON.

```json
{"mode":"dense_disk_stream","device_budget_bytes":34359738368,"host_budget_bytes":34359738368,"host_lookahead":1,"background_queue":1}
```
