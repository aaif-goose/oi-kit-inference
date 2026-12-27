# Mixtral v0.1

Mixtral is a causal text decoder. The base releases accept continuation
prompts. The Instruct releases also accept conversations through their
published chat templates. Use the tokenizer from the selected release,
including the larger vocabulary of 8x22B Instruct.

| Mistral AI release | Layers | Width | Query / KV heads | Expert width | Context | Vocabulary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Mixtral-8x7B-v0.1` | 32 | 4096 | 32 / 8 | 14336 | 32768 | 32000 |
| `Mixtral-8x7B-Instruct-v0.1` | 32 | 4096 | 32 / 8 | 14336 | 32768 | 32000 |
| `Mixtral-8x22B-v0.1` | 56 | 6144 | 48 / 8 | 16384 | 65536 | 32000 |
| `Mixtral-8x22B-Instruct-v0.1` | 56 | 6144 | 48 / 8 | 16384 | 65536 | 32768 |

8x22B Instruct uses SentencePiece v3. Its instruction and tool delimiters
are control tokens. The pinned Q2_K conversion marks those tokens as
ordinary pieces and embeds a legacy instruction template. The GGUF loader
recognizes the v3 control block and uses the v3 conversation format for
that template. Explicit template overrides take precedence. With no tools
in a request, the prompt omits the available-tools block.

## Decoder and storage

The shared grouped-query decoder uses full attention, bias-free projections,
128-channel heads, RMS normalization and RoPE with base 1,000,000. Mixtral
omits per-head Q/K normalization. Every layer selects two of eight SwiGLU
experts by softmax score and renormalizes their weights. The language model
head is independent of the embedding table.

* Transformers SafeTensors use `model_type=mixtral`, `num_local_experts` and
  `intermediate_size` per expert. The `block_sparse_moe` router and individual
  `w1`, `w3` and `w2` projections supply gate, up and down in that order.
  Q/K rows use split-half rotary pairs. With a BF16 embedding table, the
  decoder widens lookup results to FP32 before the first residual addition.
  The residual stream and KV cache use FP32 to preserve routing decisions
  across layers. The stored parameters remain BF16.
* GGUF uses the `llama` container tag with expert metadata. The decoder uses
  adjacent rotary pairs directly. The checkpoint supplies either
  `ffn_{gate,up,down}_exps` banks or one `ffn_{gate,up,down}.N` matrix per
  expert, plus `ffn_gate_inp` for the router. Mixed matrix encodings are
  retained per projection. Pass the first shard of a split conversion.

On Metal, little-endian Q2_K and Q3_K expert projections share the
two-output-row matrix-vector dispatch with Q4_K. Eight lanes unpack each
256-value block and accumulate directly in FP32. The Q2_K conversions of
8x22B use Q2_K for the gate and up matrices and Q3_K for the down matrices.

The shared decoder owns layer construction and the KV cache geometry.
Expert source recipes support resident weights, per-expert caching and
rank-local selection. The same declarations drive host-layerwise and
disk-streamed plans, tensor, pipeline and expert parallelism, observation
and controlled generation.

## Reference acceptance

[Release pins](../validation/mixtral.json) identify the official SafeTensors
revisions, GGUF conversions and SHA-256 of every GGUF file. Each GGUF
comparison uses CPU FP32 dequantization of those same bytes. The reference
reverses Q/K interleaving and expands selected experts on demand for the
eager Transformers forward. It checks every parameter and bank shape.
SafeTensors comparisons use the BF16 values promoted to FP32.

The probe compares the final prefill row and three cached decode rows over
the full vocabulary. Each row requires relative L2 at most 0.02, cosine at
least 0.999, at least four shared top-five IDs and the same greedy ID.
The generated suite also checks every prompt position. The reference
environment uses Python 3.11, Transformers 5.27.0, PyTorch 2.15.0,
gguf 0.19.0, NumPy 2.4.6 and safetensors 0.8.0.

Set `checkpoint` to an official model directory or the first GGUF file
and `out` to an off-tree directory. Keep one GGUF conversion per directory.

```sh
mkdir -p "$out"
export MLX_ENABLE_TF32=0
cargo build --locked --release -p oi-kit-inference --no-default-features \
  --features mlx,metal,tensor-capture --example checkpoint_probe
target/release/examples/checkpoint_probe --model "$checkpoint" --device gpu \
  --warmup-runs 0 --input-ids 1,3,1212,4242,4 \
  --teacher-forced-ids 1024,4321,1234 --output "$out/actual"
directory="$checkpoint"
if [ -f "$checkpoint" ]; then directory=$(dirname "$checkpoint"); fi
python3.11 validation/mixtral_reference.py "$directory" "$out/reference.safetensors" \
  --probe "$out/actual.safetensors"
```

For bounded BF16 execution, append
`--residency-plan "$out/disk.json" --expert-cache-plan "$out/experts.json"`
to the probe invocation. The 8x22B runs use these plans. Append
`--stage-boundaries 22 42` to the SafeTensors reference command to run
layers 0–21, 22–41 and 42–55 in sequence. Each stage runs the entire
prompt and all three cached steps. The next stage consumes the FP32
hidden states for those same positions. Only the last stage applies the
final normalization and output projection.

`disk.json`

```json
{
  "mode": "dense_disk_stream",
  "device_budget_bytes": 8589934592,
  "host_budget_bytes": 8589934592,
  "host_lookahead": 1,
  "background_queue": 1
}
```

`experts.json`

```json
{
  "device_budget_bytes": 12884901888,
  "host_budget_bytes": 4294967296,
  "scratch_bytes": 4294967296,
  "prefill_bank_bytes": 2147483648,
  "eviction_policy": "least_recently_used"
}
```

## Measured coverage

The following full-model comparisons use MLX Metal on an M3 Ultra with
256 GiB of unified memory. Each row summarizes four full-vocabulary score
vectors for one complete checkpoint. The greedy ID and the set of top
five IDs agree with the reference at every step for both formats.

| Release | GGUF | Max relative L2 | Min cosine | Greedy IDs |
| --- | --- | ---: | ---: | --- |
| 8x7B | Q4_K_M | 0.00000504 | >0.99999999 | 1212, 272, 271, 13 |
| 8x7B Instruct | Q4_K_M | 0.00001320 | >0.99999999 | 13, 272, 271, 13 |
| 8x7B Instruct | Q2_K, individual experts | 0.00000514 | >0.99999999 | 304, 28705, 271, 28721 |
| 8x22B | Q2_K, five shards | 0.00001450 | >0.99999999 | 13, 272, 677, 288 |
| 8x22B Instruct | Q2_K, three shards | 0.00000498 | >0.99999999 | 1183, 1183, 3057, 29515 |

The BF16 comparisons use all layers and all official SafeTensors shards.
Each shard is checked against the publisher's SHA-256 at the pinned
revision. The 8x7B runs use all 19 shards with resident execution.

| BF16 release | Max relative L2 | Min cosine | Greedy IDs |
| --- | ---: | ---: | --- |
| 8x7B | 0.00000156 | >0.99999999 | 1212, 272, 271, 13 |
| 8x7B Instruct | 0.00000447 | >0.99999999 | 327, 272, 271, 13 |
| 8x22B | 0.00001223 | >0.99999999 | 402, 272, 271, 28723 |
| 8x22B Instruct | 0.00000727 | >0.99999999 | 23325, 23325, 3057, 29515 |

The 8x22B checkpoints exceed both available disk space and unified memory
individually. Bounded execution uses 23 shards on disk and 36 in host RAM.
An off-tree reader serves byte ranges from the RAM shards to the probe.
The CPU reference reads the same verified weights in stages from disk.
A separate 8x7B Instruct run using this reader and the bounded plans
produces bit-identical scores and IDs to resident execution from ordinary
files. Fully resident and exclusively disk-backed 8x22B BF16 execution
remain unverified.

The 8x7B base Q4_K_M and individual-expert Instruct Q2_K have identical
resident, host-layerwise and disk-streamed scores and IDs. The host plan
uses a one-layer window. The disk plan uses the settings above. Both use
an LRU expert cache with 32 GiB device, 16 GiB host, 4 GiB scratch and
2 GiB prefill bank budgets.

Generated fixtures exercise BF16, packed Q4_K_M, individual Q2_K and split
Q2_K with an F16 router on MLX CPU, MLX Metal and Candle CPU. Local
loopback checks cover tensor, pipeline, combined tensor/pipeline and expert
partitioning. Physical multi-GPU execution remains unverified.
