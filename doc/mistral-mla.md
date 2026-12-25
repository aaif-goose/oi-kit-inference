# Mistral Small 4 and Large 3

Small 4 (119B) and Large 3 (675B) combine Pixtral with a causal latent-attention
decoder. Both use interleaved rotary pairs, YaRN, a position-dependent query
gain and normalized top-four softmax routing over 128 experts. Each routed
layer also evaluates one shared expert. Small 4 routes all 36 layers. Large 3
uses three dense layers followed by 58 routed layers.

The portable `latent_moe` module supplies attention, cache geometry, routing,
expert banks, checkpoint transforms and partitioning to DeepSeek V3, GLM and
Mistral. Mistral owns its admission, tensor aliases and combination with
`pixtral`. The latter shares the image processor, tower, projector, discovery
and image replacement with the [dense Mistral models](mistral3-validation.md).
The processor uses Tekken IDs 10, 12 and 13 for image positions, row breaks
and image ends. A GGUF decoder without a projector accepts text alone.

Small 4 static FP8 uses FP32 normalization, rotary products, attention and
routing. The decoder rotates adjacent pairs and places the real and imaginary
halves together for the attention dot product. Routing normalizes the four
selected probabilities in partition order and adds weighted outputs in
ascending expert order. The fused Metal expert kernel reads packed E4M3
weights and shares rounded activations across columns with a common scale.
Each expert uses the vector reduction for one selected row and the matrix
reduction for multiple rows. Both accumulate 128-feature partials before
applying the activation and weight scales.

The static Small 4 vision tower uses eight-lane FP32 RMS reductions and
vector sine and cosine tables for each image's two-dimensional positions.
The projector uses the same RMS reduction before merging patches.

## Checkpoints

| Release | SafeTensors | Pinned GGUF with F16 projector |
| --- | --- | --- |
| Small 4 2603 | Transformers fused gate/up banks or consolidated per-expert projections, static E4M3 | Unsloth `mistral4` UD-Q4_K_M |
| Large 3 2512 | Consolidated Base and Instruct, BF16 or mixed BF16 and 128 × 128 block FP8 as published | Unsloth Instruct `deepseek2` Q4_K_M with Tekken and Large 3 identity |

The [SafeTensors revisions](../validation/mistral3_safetensors.json) and
[GGUF revisions and file digests](../validation/mistral3_gguf.json) identify
the releases. Inspection and composite planning pass against the published
configuration, tokenizer assets and tensor headers for both Small 4 layouts,
all three Large 3 releases and both sharded GGUF conversions with projectors.
The facade loads all 131,072 vocabulary entries for each SafeTensors layout.
Chat rendering uses the supplied template where present. The Large 3 Base
and BF16 directories without a template provide raw completion.
The GGUF decoder mapping matches the shapes of all 543 Small 4 and 909 Large 3
decoder parameters in the independent model. These checks use sparse files
containing metadata. The numerical comparisons below use actual tensor data.

Small 4 retains encoded expert weights and independent BF16 activation and
weight scales for the gate, up and down projections. The grouped Metal kernel
gathers selected rows, quantizes activations and accumulates 128-wide
products in FP32 before applying the scales. CPU and unsupported local widths
use the selected-expert reference path. Large 3 uses block scales and retains
the dense query and key/value down projections. The two formats have distinct
scale storage and partition rules.

## Numerical validation

The generated checkpoint suite compares the same locally generated artifact
with Transformers 5.27.0 and PyTorch 2.15.0 on CPU in eager FP32. The
[reference adapter](../validation/generated_checkpoints/mistral3_weights.py)
restores native names, expert order, rotary layout and scales. Each case
covers nine text score rows across prefill and cached decode. The four
SafeTensors cases also cover twelve image rows. The generated GGUF cases
use the published decoder encodings and full Tekken vocabulary extent.
The existing limits require relative L2 at most 0.02, cosine similarity at
least 0.999, four of five top scores in common and an identical unambiguous
argmax. All 102 greedy IDs per device agree. The table gives maximum relative
L2 on MLX.

| Generated layout | CPU | Metal |
| --- | ---: | ---: |
| Small 4 Transformers FP8 | 2.22e-7 | 3.14e-7 |
| Small 4 consolidated FP8 | 1.55e-7 | 2.68e-7 |
| Large 3 consolidated FP8 | 1.49e-6 | 1.46e-6 |
| Large 3 consolidated BF16 | 9.38e-7 | 9.41e-7 |
| Small 4 UD-Q4_K_M | 1.31e-6 | 1.17e-6 |
| Large 3 Q4_K_M | 1.04e-6 | 9.51e-7 |

The shared suite covers prefix reuse and, for SafeTensors, controlled
advancement, image replacement and storage equivalence. CPU Ring covers
two-way tensor parallelism and combined two-way tensor and pipeline
parallelism for all six layouts. Physical multi-GPU execution is unmeasured.

Use the [pinned Python environment](../validation/generated_checkpoints/requirements.txt)
and an external results directory.

```sh
work=$(mktemp -d)
cargo build -p oi-kit-inference --no-default-features \
  --features mlx,metal,distributed,image,audio,tensor-capture --example generated_checkpoint
python3 validation/generated_checkpoints/plan.py --worktree --full --output "$work/plan.json"
python3 validation/generated_checkpoints/run.py --worktree --plan "$work/plan.json" \
  --case mistral-small4-safetensors-fp8 --case mistral-small4-native-consolidated \
  --case mistral-large3-fp8-consolidated --case mistral-large3-bf16-consolidated \
  --case mistral-small4-gguf-ud-q4-k-m --case mistral-large3-gguf-q4-k-m \
  --backend mlx --device metal:0 --jobs 1 --results "$work/metal" \
  --executable target/debug/examples/generated_checkpoint
export OI_REFERENCE_PYTHON="$(command -v python3)"
for model in mistral-small4-fp8 mistral-small4-native mistral-large3-fp8 mistral-large3-bf16 \
  mistral-small4-gguf-ud-q4-k-m mistral-large3-gguf-q4-k-m
do
  target/debug/examples/generated_checkpoint "$model" --backend mlx --device cpu:0 --ring 2x2x1
done
```

For the CPU suite, replace `--device metal:0` with `--device cpu:0 --ring-loopback`
and use a separate results directory.

## Released checkpoints

The full Small 4 Transformers and consolidated releases produce bit-identical
scores across layouts on MLX Metal. The two CPU references also agree
bit for bit. All seven consolidated shards reconstructed from the Transformers
weights and published headers match the publisher's SHA-256 digests.
Both FP8 layouts meet the same numerical criteria as the generated cases.
Each row below summarizes the last prefill position and three cached steps
over 131,072 scores per step.

| Small 4 layout and input | Max relative L2 | Min cosine | Min top-five overlap | Greedy IDs | Result |
| --- | ---: | ---: | ---: | --- | --- |
| Both FP8 layouts, text | 3.34e-7 | >0.999999999999 | 5 | 2757, 2757, 1079, 1158 | Pass |
| Both FP8 layouts, two images | 5.23e-7 | >0.999999999999 | 5 | 2757, 2, 2, 1158 | Pass |
| UD-Q4_K_M, text | 6.58e-6 | >0.9999999999 | 5 | 2757, 2757, 1079, 1158 | Pass |
| UD-Q4_K_M, two images | 8.13e-6 | >0.9999999999 | 5 | 2757, 2, 2, 1158 | Pass |

The GGUF comparison uses the exact pinned conversion and F16 projector on
both sides. Resident and bounded expert execution both pass. The fused Q4_K
gate/up bank retains its quantized representation, including its scales and
biases. Separate gate and up sources use the row fusion recipe.

Static E4M3 activation rounding amplifies small changes in FP32 reduction
order. A CPU control that feeds the same five prompt tokens individually
through the cache differs from batched PyTorch prefill by up to 0.297 relative
L2 over the four compared rows. The acceptance reference uses batched prefill.

The full Large 3 releases exceed the available storage. A limited Instruct
FP8 comparison uses the original embeddings, three dense blocks, first
routed block, final normalization, readout, full vision tower and projector.
It selects layers 0 through 3 from the pinned checkpoint and sets `n_layers`
to 4 on both sides. Maximum relative L2 is 2.82e-6 for text and 2.51e-6 for
two images on Metal. All eight greedy IDs and top-five sets agree. This
four-block comparison leaves the 61-block model unverified.

### Reproduction

The [Mistral reference runner](../validation/mistral3_reference.py)
uses text and two-image inputs and replays three fixed continuation tokens.
Use the Transformers configuration or a separate consolidated directory
containing `params.json`. The GGUF directory contains the pinned shard
subdirectory and projector. The streamed reference widens static FP8 weights
per projection and decodes selected native or GGUF experts on demand. It
checks the shape of every expert bank before binding the model. All CPU
reference projections use FP32 operands, including after E4M3 activation
rounding for Small 4 SafeTensors.

```sh
python3 validation/mistral3_reference.py "$checkpoint" "$work/reference" --stream-fp8
python3 validation/mistral3_reference.py "$native" "$work/native" --stream-packed
python3 validation/mistral3_reference.py "$checkpoint" "$work/gguf" --gguf "$gguf_directory" --stream-packed
```

Run the probe against the same encoded artifact. For a consolidated comparison,
set `checkpoint="$native"` and `out="$work/native"`. For a GGUF comparison,
set `out="$work/gguf"` and replace `--model "$checkpoint"` in both probe
commands with `--model "$first_shard" --projector "$gguf_directory/mmproj-F16.gguf"`.
Keep the publisher configuration directory as the first argument to Python.
For Large 3 this is the consolidated directory.

```sh
cargo build --release -p oi-kit-inference --no-default-features --features mlx,metal,image,tensor-capture --example checkpoint_probe
probe=target/release/examples/checkpoint_probe
out="$work/reference"
"$probe" --model "$checkpoint" --device gpu --warmup-runs 0 --input-ids 1,3,1212,4242,4 \
  --teacher-forced-ids 1024,4321,1234 --output "$out/textgpu"
"$probe" --model "$checkpoint" --device gpu --warmup-runs 0 --prepared-reference "$out/images.json" \
  --output "$out/image-actual"
python3 validation/mistral3_reference.py "$checkpoint" "$out" --compare "$out"
```

For the Small 4 bounded GGUF comparison, pass `--expert-cache-plan` with
the following JSON file to both probe invocations.

```json
{
  "device_budget_bytes": 34359738368,
  "host_budget_bytes": 17179869184,
  "scratch_bytes": 4294967296,
  "prefill_bank_bytes": 2147483648,
  "eviction_policy": "least_recently_used"
}
```
