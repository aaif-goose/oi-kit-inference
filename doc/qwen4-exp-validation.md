# Qwen3.8-Flash-Next support and validation

Flash-Next is the distinct `ModelKind::Qwen4Exp` family. SafeTensors admission accepts
`qwen4_exp` and `qwen4_exp_text`; GGUF admission accepts `qwen4exp`. Its configuration,
checkpoint recipes, equations, state geometry and parallel plans belong to
`oi-kit-inference-architectures`. MLX supplies generic native mechanisms and typed binding.

GGUF token lookup emits F32 for dense and quantized vocabulary tables. The target uses
that activation dtype for its floating state, including partial QSA blocks and summary
streams. The vocabulary weights retain their admitted encoding.

## Execution coverage

| Surface | Implementation and evidence |
| --- | --- |
| Artifacts | Official BF16/FP8 SafeTensors recipes retain exact aliases, integer controls, scale companions and exclusions. Published GGUF recipes cover target weights, quantized table rows and vision projectors. Target recipes accept split projections and the merged `hc_*_down_inject`, `attn_qkv_gate` and `ssm_beta_alpha` tensors, selecting each member's output rows from the encoded tensor. |
| Text and media | Ordinary prepared text, image and video loading supports resident, host-layerwise and disk-streamed weights. Original token IDs survive media embedding replacement and pipeline transport. |
| Sparse attention and lexical injection | QSA retains full K/V history and pooled index summaries, selects visible blocks in bounded tiles and includes the causal tail. N-gram hashing uses exact integers; lexical convolution retains its dilated history. |
| Table residency | Compact recipes expose 128 shards as one logical row source. Lookup deduplicates/coalesces rows, decodes required blocks and retains source/residency leases through completion. |
| Embedded MTP | SafeTensors supports joint target/prediction construction. GGUF targets accept a matching SafeTensors prediction companion or head-only GGUF file through `ExecutionPlan::with_prediction_source`; a GGUF file that embeds the head (`nextn_predict_layers`) loads as a plain target and is its own prediction source when embedded drafting is requested. The fused `nextn.eh_proj` is read as its embedding and hidden input-column halves. A one-layer head drafts up to three tokens per round by reusing its layer, and each reused step is observed under that layer's scope; a deeper head drafts one token per layer. Prediction state is independent; declared embedding/output parameters belong to the target. |
| Parallel execution | Ordinary text and media construction supports TP, PP, EP and their combinations. Shared execution conformance covers partition, cache and controlled-session contracts; released distributed numerical parity is unvalidated. |
| Chunked media/control | `prepare_observed_input` derives decoder IDs from the prepared prompt. Controlled steps commit one nonfinal chunk without sampling. Captures carry absolute spans; snapshots, restore and fork retain prepared media and completed encoder products. |
| Tools | Pinned template/tokenizer fixtures exercise thinking controls, preserved reasoning, tagged parameters, EOS and tool-result replay through shared ordinary/controlled drivers. |

The ordinary text/media path uses shared generation, preparation, sampling, termination and
capture drivers. The ordinary load admits up to 512 tokens per invocation, or the declared
context length if smaller. A 513-token prompt on a 512-token target runs in two invocations
under `Unchunked` or `Bounded(1024)`. A whole-prompt intervention of that length requires
an explicit load policy admitting at least 513 tokens per invocation. Complete-input cache identity publishes on the final chunk. Restore does not
refund observation, transport or copy usage.

SafeTensors and GGUF header admission normalize target formats, ordinary/unit/expert
recipes and compact table declarations before request-specific selection.
`TargetPreparationPlan` retains load policy and row admission; `SelectedTargetPreparation`
binds the selected target and prediction roles without rebuilding family recipes.
Conditional and partitioned plans consume the same target declaration. Embedded prediction
shares the primary artifact (SafeTensors, or a GGUF file that embeds the head); a separately admitted prediction companion retains
its own source identity while using the target's embedding and output parameters.
Metadata-only catalogs support cold preparation without payload reads. Binding validates
source metadata and provenance before deferred SafeTensors hash controls and scalar table
scales are read; GGUF hash controls retain their admitted integer values.

Block input and output hooks (`model.layers.N.input` and `model.layers.N.output`) expose
the complete uncollapsed residual as `[batch, sequence, stream, hidden]` during prefill
and cached decode. Captures and interventions can select individual streams by name.
Mask, replacement and additive payloads must match the selected shape exactly.

Ordinary and controlled target-only sessions expose per-layer expert IDs, scores,
coefficients and branch outputs under `model.layers.N.mlp.routing`. The
`RoutedUnits` transform at `model.layers.N.mlp.units` and `.units.effective`
retains token, route slot and expert identity before and after intervention.
Indexed layers expose `model.layers.N.attention.selected_positions` as a
read-only integer tensor with axes `[batch, sequence, selected_position]`.
Its last extent is the complete-block token budget plus the compression ratio
minus one. Unused slots contain `-1`. Lexical injection layers expose
`model.layers.N.lexical.input`, `.write` and `.residual`, each with the full
stream-shaped value and its `.effective` companion.

On Candle CPU, the two-layer target-only GGUF fixture
(`f8a92ef022d9b378a39861d3a9ac4ba54988f5b2bea541852413cd21f252df16`)
delivers 23 captures per step for prompt IDs `[1, 2, 3, 4, 5]`. Ordinary
generation and explicit controlled steps agree on every capture record and
produce `[14, 15, 8]` over prefill and two cached decode steps.

## Support boundaries

- The Candle CPU Q4_K_M score comparisons below exceed the reference tolerances.
  Released SafeTensors numerical parity remains unverified.
- Partial-chunk interventions return a typed rejection because mask/replacement payloads
  lack absolute-span projection. Single-invocation interventions are supported.
- Direct low-level composite calls with one full-request observer reject chunked capture;
  ordinary and controlled generation use fresh collectors per cursor advance.
- Speculative control uses its prediction driver boundaries. Streamed MTP media prefill
  does not expose a pause between target chunks.
- Distributed FP8 expert and quantized-table trajectories, physical multi-GPU/multi-host
  execution, and rank-asymmetric snapshot failures lack native validation.
- Detailed routed feed-forward capture and prediction intervention discovery have partial
  coverage. Exact discovery and typed admission are authoritative for a requested path.

Weight/table/KV limits control dominant resources. Memory reports provide ranges and expose
unknown native workspace; they are not complete physical-allocation reservations. Completely
bounded/accounted inference is not a support requirement.

## Pinned references

| Reference | Revision | Downloaded file SHA-256 |
| --- | --- | --- |
| [Released BF16 configuration](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/de4b8e4d43b917e7706784d8bb445c9af86a3540/config.json) | `de4b8e4d43b917e7706784d8bb445c9af86a3540` | `889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b` |
| [Transformers equations](https://github.com/huggingface/transformers/blob/27166ea03f12c940f23176a904ab1d2ff1a3dcbb/src/transformers/models/qwen4_exp/modular_qwen4_exp.py) | `27166ea03f12c940f23176a904ab1d2ff1a3dcbb` | `c6a69ab3b55b7a37f90fee5f70aa37a285acfb4920b523fcf9213d6418914794` |
| [GGUF converter](https://github.com/ggml-org/llama.cpp/blob/2145525a4081d66ff1a87cf43ef809f95a85ac0c/conversion/qwen4exp.py) | `2145525a4081d66ff1a87cf43ef809f95a85ac0c` | `12a0a5aea7877fbb8fe35af041a9c34f8b57b05278871b22c24c650b9760dfc3` |
| [GGUF metadata/tensor constants](https://github.com/ggml-org/llama.cpp/blob/2145525a4081d66ff1a87cf43ef809f95a85ac0c/gguf-py/gguf/constants.py) | `2145525a4081d66ff1a87cf43ef809f95a85ac0c` | `b0e393206a8c01ba40be0cd1caf4e596e8ea2e644ba99f6eb2781bcbae50f791` |
| [GGUF metadata writer](https://github.com/ggml-org/llama.cpp/blob/2145525a4081d66ff1a87cf43ef809f95a85ac0c/gguf-py/gguf/gguf_writer.py) | `2145525a4081d66ff1a87cf43ef809f95a85ac0c` | `b9ab8d2321db44062578e78ce9581403e285c7a3cc6884284afb0d701360beba` |
| [GGML scalar quantization equations](https://github.com/ggml-org/llama.cpp/blob/2145525a4081d66ff1a87cf43ef809f95a85ac0c/ggml/src/ggml-quants.c) | `2145525a4081d66ff1a87cf43ef809f95a85ac0c` | `7878680cc60493f98469a116e9b14af8b84789292ccf891c249230b2fa3d157f` |
| [GGML scale decoding](https://github.com/ggml-org/llama.cpp/blob/2145525a4081d66ff1a87cf43ef809f95a85ac0c/ggml/src/ggml-impl.h) | `2145525a4081d66ff1a87cf43ef809f95a85ac0c` | `43564db0238aebb7ed68501e346c194866b5dac218d1d37b26baff9f458c00d3` |
| [Inherited Qwen converter](https://github.com/ggml-org/llama.cpp/blob/2145525a4081d66ff1a87cf43ef809f95a85ac0c/conversion/qwen.py) | `2145525a4081d66ff1a87cf43ef809f95a85ac0c` | `cd71afd8d1c310fb79f83bd7d0e9f965e3ccaa39bbfd58dc650335999adfde05` |
| [Base text converter](https://github.com/ggml-org/llama.cpp/blob/2145525a4081d66ff1a87cf43ef809f95a85ac0c/conversion/base.py) | `2145525a4081d66ff1a87cf43ef809f95a85ac0c` | `dee6c8ab37e130e10a8aaa13ab8231615c25a1988c3f7524927b41088d555b4d` |
| [GGUF family runner](https://github.com/ggml-org/llama.cpp/blob/2145525a4081d66ff1a87cf43ef809f95a85ac0c/src/models/qwen4exp.cpp) | `2145525a4081d66ff1a87cf43ef809f95a85ac0c` | `863b5df1a53dd132ff994f1b44dcd1c88a2eecd4ad4e031817104c67c03139ac` |
| [GGUF prediction-head converter](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/conversion/qwen4exp.py) | `1579b02545274244eb159d204218d8dfab37baf0` | `7ee6dacd35f8456cd6cfaaec53245a964860bfc7fea8c021db91bcfc5c54aea9` |
| [GGUF prediction-head tensor renames](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/conversion/qwen.py) | `1579b02545274244eb159d204218d8dfab37baf0` | `7b864f7e4aaaf4afc78a80131f77cde3eb2bf8e701cd6250b06f2f40fbe7460b` |
| [GGUF prediction-head graph](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/models/qwen4exp.cpp) | `1579b02545274244eb159d204218d8dfab37baf0` | `8b6400ba9ceea98338c6d567d5ae2c18aa6882e1c3ee540cde639bfb1edf174c` |
| [GGUF head-only file detection](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/llama-model.cpp) | `1579b02545274244eb159d204218d8dfab37baf0` | `ce1c0d2e26052582f0a2ef0a2cdbe7f9e5a5397b46ff3ace5ae2da681ab56547` |
| [GGUF prediction block count](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/llama-hparams.cpp) | `1579b02545274244eb159d204218d8dfab37baf0` | `3a43ddd1103479f2f1f06a3c53a0725183f97dfbbae75e4ad563bb7824a245f5` |
| [GGUF draft-mtp driver](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/common/speculative.cpp) | `1579b02545274244eb159d204218d8dfab37baf0` | `2aa4b3b954c9658b276a3e4476b167fc8643bfb49e45e36b251cf333ed681e8e` |
| [GGUF speculative example](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/examples/speculative-simple/speculative-simple.cpp) | `1579b02545274244eb159d204218d8dfab37baf0` | `de57a352ab2f6f6256a70bde71783c448db721e8387d069d7d94c5873e260634` |
| [SGLang prediction equations](https://github.com/sgl-project/sglang/blob/7bdd8fe6ec2a94d6a0d11b885ca9fe6a9f610d53/python/sglang/srt/models/qwen4_exp_mtp.py) | `7bdd8fe6ec2a94d6a0d11b885ca9fe6a9f610d53` | `81610c54803cc45d3093c1d2db285fb0b9031c2ee896282ddda18f62eb50c0f2` |

The GGUF prediction head (`nextn_predict_layers`, `blk.N.nextn.*`, embedded or head-only
files) is admitted from the layout at llama.cpp `1579b02`; the `2145525a` rows pin the
target contract, and whether that revision writes the head was not checked.

These are source/configuration hashes, not checkpoint payload hashes. The pinned
configuration declares 48 layers, four residual streams, sigmoid recurrent output
gating, QSA budget 2048 with compression ratio four, and one PLE injection at
one-indexed layer two with a kernel of four and dilation three. Its embedding
table has 128 checkpoint shards. This differs materially from `qwen3_5`.

## Official catalog fixtures

The catalog fixtures cover all 131 headers from each pinned official variant.
The inspection script uses exact HTTP ranges capped at 2 MiB per header. The complete catalogs contain 1,658 BF16 tensors
and 152,089 FP8 tensors. Payload inspection covers only the three I64 controls and one FP8 scalar scale. This is metadata/control validation, not checkpoint
payload verification or inference parity.

| Download | SHA-256 |
| --- | --- |
| BF16 `model.safetensors.index.json` | `99e815241ef03325536b0aaa4441deea45174c17fae31e10f0bb456410c590de` |
| FP8 `model.safetensors.index.json` | `0419e2c2dfbb925257d7409405433a793cf7ff7d96f3eba882a815ec6d9fe7a6` |
| FP8 `config.json` | `c22eb0a053eed62e18f0184d3ca62d3798f208c3e00b9feee939fc3dbacdc8ca` |

The compact fixtures in `oi-kit-inference-architectures/src/qwen4_exp/checkpoint/fixtures/`
retain each header's URL revision, filename and SHA-256, plus the published FP8 exclusions. Table preparation performs exactly
three small control reads for BF16 and four for FP8. Recipe construction for
static, target, prediction, vision and individual expert owners adds no payload reads.

The table has 320,001,536 rows of width 160, split into 128 equal shards of
2,500,012 rows. FP8 rows use a BF16 scalar with encoded bytes `51 39`. BF16 experts
are packed `[512,1280,2560]` gate/up and `[512,2560,640]` down tensors. FP8 experts
use separate matrices and 128×128 block-scale companions. Exact multipliers are
`[23703573157769, 20109073645365, 8052911324071]`; they never pass through floating point.

Reproduce metadata inspection outside the tracked tree, without weight downloads:

```sh
python3 oi-kit-inference-evaluation/scripts/qwen4_exp_catalog.py /external/qwen4-exp-metadata --download
```

Add `--fixture /tmp/qwen4-exp-catalog-fixtures` to independently regenerate compact
fixtures. The script verifies the pinned index hashes, checks all header/index
identities and physical sizes, caps every response, and reads only bounded constants.

## Numerical acceptance

The published BF16/FP8 and GGUF layouts require complete-model prefill score rows
and several cached decode steps against an independent implementation at the
revisions above. The CLI route below provides the text probe and common
comparison engine. The Candle CPU measurements below cover one short GGUF text prompt. Released
SafeTensors, image/video and embedded prediction score comparisons remain open.
[Prediction head acceptance](#prediction-head-acceptance) records a CPU comparison of an
encoded GGUF target and prediction head; it does not close these gaps.

Execution state, controlled advancement, cancellation, speculation, snapshot
isolation and consumed budgets use the shared conformance drivers described in
[shared execution conformance](../validation/VALIDATION.md#shared-execution-conformance). Numerical acceptance uses a complete
model and an independent pinned reference. Native distributed released-checkpoint
parity is unvalidated unless explicitly recorded below.

### Packed GGUF recurrent output projection

GGUF stores recurrent value heads tiled. When a value head of 128 columns cuts a
K-quant block of `blk.N.ssm_out.weight`, the projection stays packed in stored column
order. Candle CPU then computes it like other K-quant products, multiplying Q8_K
activations by the stored blocks. The reference is llama.cpp
`1579b02545274244eb159d204218d8dfab37baf0`, built for CPU with
`-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON -DGGML_CPU_REPACK=ON
-DGGML_OPENMP=ON -DGGML_LLAMAFILE=OFF -DGGML_BLAS=OFF`. It uses F32 KV, flash
attention off and 8 threads, on an x86 host with AVX-512. Candle is `candle-core` 0.11.1.

| Artifact | Bytes | SHA-256 | `ssm_out` |
| --- | --- | --- | --- |
| `Qwen4-35B-A3B-Q4_K_M.gguf`, a single file downloaded from `ggml-org/Qwen4-35B-A3B-GGUF` on 2026-12-04; no revision serves it now | 36,007,915,136 | `064e8f1ca0dd253ca8e6ee0120824aec43c005163654e69f7f770bf640197dea` | Q4_K, 30 layers |
| `unsloth/Qwen4-35B-A3B-GGUF` revision `252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c`, `UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf` | 9,752,076,384 | `4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee` | Q4_K, 30 layers |
| same revision, `UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` | none (`per_layer_token_embd` only) |

The Q4_K_M that `ggml-org/Qwen4-35B-A3B-GGUF` currently serves, at revision
`a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`, is a different quantization in three
shards. It stores `ssm_out` as Q8_0, and a 128-column head covers whole 32-value
blocks, so head regrouping keeps that tensor packed as before. Candle CPU score
rows on that file (49 prompt rows and 33 cached steps) are byte-identical with and
without stored-order output.

Product level: the input and output of `ssm_out` were captured from llama.cpp
CPU through its graph evaluation callback (`final_output-N`, `linear_attn_out-N`).
The capture covered a 49-token prompt for layers 0 and 1 and a single-token prompt
for layers 0 and 2. Candle then applied the same stored tensor to the captured
inputs. Relative L2 over all outputs, against llama.cpp:

| Input | Packed Q4_K x Q8_K, 2026-12-04 file | Packed, UD-IQ1_S | Dense F32 of the same blocks, 2026-12-04 file / UD-IQ1_S |
| --- | --- | --- | --- |
| layer 0, 49 rows | 9.8e-7 | 9.5e-7 | 1.52e-2 / 1.53e-2 |
| layer 1, 49 rows | 5.1e-7 | 1.5e-5 | 1.49e-2 / 1.47e-2 |
| layer 0, 1 row | 3.5e-7 | 3.6e-7 | 1.46e-2 / 1.45e-2 |
| layer 2, 1 row | 2.9e-7 | 3.0e-7 | 1.71e-2 / 1.66e-2 |

In the UD-IQ1_S layer 1 case, 48 rows agree within 1e-6. The remaining row
contains the only activation that lands exactly on a Q8_K rounding tie. Candle
rounds that tie away from zero, while llama.cpp rounds it to even. The dense F32
product is the exact product of the stored weights; its 1.5% difference is
llama.cpp's own 8-bit activation rounding.

Family level, 2026-12-04 file only: full 248,320-wide score rows were produced by
`validation/gguf_reference.cpp --all-prefill` on llama.cpp CPU and by the Candle
CPU facade along the same IDs. They were compared row by row under the GGUF parity
profile: relative L2 at most 0.02, cosine at least 0.999, top-five overlap at least
4, and equal argmax where the reference margin is positive. Neither the dense nor
the packed product passes. This holds for the 49-token prompt
(`1000,381,264,1603,4374,310,599,264,1353,506,279,1970,321,1436,413,488,628,1423,279,3377,13,271,40,599,264,4283,3377,440,821,220,17,15,15,22,13,353,599,264,220,17,15,15,22,440,279,220,21,13,15`)
with 32 cached steps along llama.cpp's greedy continuation, for a 512-token text
with 32 cached steps, and for eight 448-token passages with 16 steps each. At most
1 row per set passes. Mean relative L2 per set is 0.07 to 0.17 for both products,
and greedy continuations diverge from llama.cpp within the first eight generated
tokens. llama.cpp's own ROCm build differs from its CPU build by the same amount:
mean relative L2 0.063 and 0.117, and its greedy continuation diverges within
twelve tokens. Whole-model acceptance for this family therefore remains open on
both products. The 512-token text and the passages are not part of this
repository.

```sh
cmake -S "$llama_dir" -B "$GGUF_ROOT/build-cpu" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON -DGGML_CPU_REPACK=ON -DGGML_OPENMP=ON \
  -DGGML_LLAMAFILE=OFF -DGGML_BLAS=OFF
cmake --build "$GGUF_ROOT/build-cpu" --target llama
c++ -std=c++17 -O2 -I"$llama_dir/include" -I"$llama_dir/ggml/include" \
  validation/gguf_reference.cpp -L"$GGUF_ROOT/build-cpu/bin" \
  -Wl,-rpath,"$GGUF_ROOT/build-cpu/bin" -lllama -lggml-base -o "$GGUF_ROOT/gguf_reference"
"$GGUF_ROOT/gguf_reference" "$artifact" "$GGUF_ROOT/prompt49.safetensors" \
  "$PROMPT_49" "$DECODE_IDS" cpu --all-prefill
```

`DECODE_IDS` holds llama.cpp's greedy continuation of that prompt. The graph
capture and the Candle row probe are not part of this repository.

## Prediction head acceptance

The only runnable independent reference for the prediction head is llama.cpp
`1579b02545274244eb159d204218d8dfab37baf0`. Its equations match the family's except in
one place. The family normalizes the head's hidden input with one RMS over the
flattened `hc_count × hidden` residual, as
[SGLang](https://github.com/sgl-project/sglang/blob/436aaf05c23fb61b8ad17316c3a376a6334896c8/python/sglang/srt/models/qwen4_exp_mtp.py#L82-L116)
and vLLM 0.34.0 do. llama.cpp
[normalizes each residual stream](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/models/qwen4exp.cpp#L639-L649)
separately. The checkpoint's 8,192 `pre_fc_norm_hidden` (`nextn.hnorm`) weights fit
both equations, and no public source states which one trained the head.
Verification keeps generated IDs independent of the head, so the equation changes
only which drafts are accepted. Head score rows are therefore reported against
llama.cpp, not gated; target rows and generated IDs are gated.

All files are from the Hugging Face repository `ggml-org/Qwen4-35B-A3B-GGUF` at
revision `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`. Both stacks open the split target
through its first shard. The head-only file carries the updated prediction weights of
`Qwen/Qwen4-35B-A3B` revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`; the
repository's main branch moves, so cite the revision.

| Role | File | Bytes | SHA-256 |
| --- | --- | --- | --- |
| Target | `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` | 10,948,032 | `3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c` |
| Target | `Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf` | 27,989,660,224 | `5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634` |
| Target | `Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf` | 4,897,230,240 | `70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7` |
| Head | `mtp-Qwen4-35B-A3B-BF16.gguf` | 3,763,560,128 | `1897fef74c257e268b30741b90b53437ffeaaab75fc1b25edfb3aebbf67520b9` |

The reference is a CPU build of `1579b02` (Release, shared libraries,
`GGML_NATIVE=ON`, `GGML_CPU_REPACK=ON`, `GGML_LLAMAFILE=OFF`, `GGML_OPENMP=ON`)
with F32 K/V, flash attention off and eight threads. The
[head exporter](../validation/qwen4_prediction_reference.cpp) drives llama.cpp's own
`draft-mtp` implementation as `examples/speculative-simple` does, teacher-forced:
each round drafts one token, discards it and lets the target evaluate the next
forced token alone. Draft sampling stays on the host, so every row is complete.
The runner is Candle CPU at this revision, fully resident, with eight Rayon
threads. The [Candle driver](../validation/qwen4_prediction_candle.rs) names the head
file as the prediction source, drafts with `DraftingPlan::Embedded` and captures
every `model.logits` row of the target and the head. Build it as an external Cargo
project, like the [speculation driver](candle-cpu-validation.md#smollm2-independent-drafting-and-control),
with `oi-kit-inference` (features `candle`, `tensor-capture`) and
`oi-kit-inference-core` (feature `tensor-capture`) as dependencies.

Run the commands as one Bash script: it stops at the first failing step, and the
target-row gate is the last one.

```sh
set -eo pipefail
c++ -O2 -std=c++17 validation/qwen4_prediction_reference.cpp -I "$LLAMA_SOURCE/common" \
  -I "$LLAMA_SOURCE/include" -I "$LLAMA_SOURCE/ggml/include" -I "$LLAMA_SOURCE/vendor" \
  -L "$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" -lllama-common -lllama -lggml -lggml-base \
  -o "$SCORES/qwen4-prediction-reference"
for k in 0 1 2 3; do
  RAYON_NUM_THREADS=8 cargo run --release --manifest-path "$PROBE/Cargo.toml" -- \
    "$TARGET" "$HEAD" $k "$PROMPT" 16 "$SCORES/candle-k$k.rows" | tee "$SCORES/candle-k$k.log"
done
python3 validation/qwen4_prediction_ids.py \
  --target-only "$SCORES/candle-k0.log" "$SCORES/candle-k0.rows" \
  --drafted "$SCORES/candle-k1.log" "$SCORES/candle-k1.rows" \
  --drafted "$SCORES/candle-k2.log" "$SCORES/candle-k2.rows" \
  --drafted "$SCORES/candle-k3.log" "$SCORES/candle-k3.rows"
FORCED=$(sed -n 's/^ids=\[\(.*\)\]$/\1/p' "$SCORES/candle-k0.log" | tr -d ' ')
"$SCORES/qwen4-prediction-reference" "$PROMPT" "$FORCED" "$SCORES/llama.rows" \
  -m "$TARGET" -md "$HEAD" --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-n-min 0 \
  --spec-draft-p-min 0 --spec-draft-sampling greedy -c 256 -b 256 -ub 256 -t 8 \
  -ctk f32 -ctv f32 -fa off -ngl 0 -ngld 0
python3 validation/qwen4_prediction_compare.py "$SCORES/candle-k1.rows" "$SCORES/llama.rows" --role draft
python3 validation/qwen4_prediction_compare.py "$SCORES/candle-k0.rows" "$SCORES/llama.rows" --role target \
  --positions 16
```

The two prompts are raw token IDs without a chat template:

```text
PS: 1000,381,264,1603,4374,310,599,264,1353,506,279,1970,321,1436,413,488,628,1423,279,3377,13,271,40,599,264,4283,3377,440,821,220,17,15,15,22,13,353,599,264,220,17,15,15,22,440,279,220,21,13,15
LG: 1638,4114,72396,622,50556,30383,11752,198,5015,5889,220,17,13,16,11,7165,220,16,24,24,24,271,2861,318,34,8,220,16,24,24,16,11,220,16,24,24,24,3455,4236,4846,11,4693,13,198,361,2349,1074,3720
```

Target rows are the last prefill row and 15 cached steps of the target-only run,
compared at the same positions with the reference's target rows; the reference
evaluates the last prompt token as its own one-token step. Head rows are the
one-draft run's proposals from the target's state: the prefill proposal, which
predicts generated token 1, and every later round start. Chained proposals, which
consume the head's own residual, are not compared. Tolerances, declared before the
runs:

- Target rows: the GGUF profile of the shared comparator, per row relative L2 at
  most 0.02, cosine at least 0.999, top-5 overlap at least 4 and equal argmax where
  the reference margin is positive. All 16 positions must be present in both files
  with equal widths. Gated: the comparator exits with status 1 on a missing or
  failing row.
- Generated IDs with one to three drafts equal the target-only IDs. A difference
  passes only at a position whose target-only top-two margin is below 0.25 logits,
  where the committed token is the argmax of its own verification row. Positions
  after the first difference continue from another context; each committed token
  there must be the argmax of its own verification row. Gated: the
  [ID check](../validation/qwen4_prediction_ids.py) reads each run's printed IDs and
  target rows and exits with status 1 on a difference outside this exception or a
  missing ID line or row.
- Head rows: relative L2, cosine, top-1 agreement, top-5 overlap and
  KL(reference ‖ Candle) per row. Reported.

Measured on a 16-thread x86-64 CPU with AVX-512, at this revision, with these files:

| | PS (49 prompt IDs) | LG (48 prompt IDs) |
| --- | --- | --- |
| Generated IDs, 1/2/3 drafts vs target-only | equal 3/3 | equal 3/3 |
| Drafts accepted, 1/2/3 drafts | 7/8, 10/12, 11/14 | 8/8, 9/13, 10/17 |
| Target rows: mean / max relative L2 | 0.108 / 0.221 | 0.063 / 0.132 |
| Target rows: min cosine, top-1 equal | 0.975, 15/16 | 0.992, 16/16 |
| Target rows: mean / max KL | 0.010 / 0.033 | 0.0003 / 0.004 |
| Target rows within the profile | 0/16 | 0/16 |
| Head rows: count, top-1 equal | 8, 8/8 | 8, 8/8 |
| Head rows: mean / max relative L2 | 0.133 / 0.251 | 0.162 / 0.231 |
| Head rows: min cosine, mean top-5 overlap | 0.969, 4.6 | 0.973, 4.0 |
| Head rows: mean / max KL | 0.035 / 0.223 | 0.0002 / 0.0006 |

The generated-ID gate passes: the ID check accepts all three drafted runs of both
prompts, with no difference to apply the exception to. The target-row gate fails,
and the target comparison exits with status 1 for both prompts, so the script
above fails at its last step: no row meets the relative L2 and cosine limits, and
the one top-1 difference (PS, position 5) has a reference margin of 0.055 logits.
Head rows agree on every top-1 token and differ from the reference by about as
much as the target rows, plus the equation difference.

Outstanding:

- The target-row gate fails: encoded target rows of this checkpoint on Candle CPU
  are outside the GGUF profile, so released numerical parity stays unverified, as
  stated above. This route does not change that and does not depend on the
  prediction head.
- A head-row gate requires a reference that uses the family's equation, or
  evidence of the trained equation.
- Not run: a GGUF file that embeds the head, quantized head files, the SafeTensors
  head, chained proposal rows, sampled decoding, prompts beyond 49 tokens,
  chat-templated prompts, and MLX or other backends.

## CLI and released-reference tools

Use `oi-kit-inference-cli` for target generation and
practical timing/telemetry (substitute an actual local checkpoint):

```sh
cargo run --release -p oi-kit-inference-cli -- --model /path/to/Flash-Next \
  --no-auto --speculative-draft-tokens 0 --temperature 0 --max-tokens 32 \
  --timing --telemetry-json /tmp/flash-next-run.json \
  --memory-report /tmp/flash-next-memory.json "Explain why the sky is blue."
```

The existing native probe exports full logits along an exact token path; the existing
Transformers runner follows that path, and the portable comparator applies the
relative-L2/cosine/top-five/argmax thresholds above. These commands are the existing tooling
interface, not a claim that released Flash-Next weights have passed:

```sh
cargo run --release -p oi-kit-inference --no-default-features --features mlx,metal --example checkpoint_probe -- \
  --model /path/to/Flash-Next --device gpu --input-ids 1,3,2,5 \
  --decode-steps 16 --output /tmp/flash-next-actual
python validation/reference_runner.py --probe /tmp/flash-next-actual.json \
  --model /path/to/Flash-Next --device cuda:0 --output /tmp/flash-next-reference
cargo run --release -p oi-kit-inference-evaluation --bin oi-kit-inference-parity -- \
  --actual /tmp/flash-next-actual.json --reference /tmp/flash-next-reference.json \
  --output /tmp/flash-next-parity.json
```

Run the reference command on a suitable reference host using Transformers revision
`27166ea03f12c940f23176a904ab1d2ff1a3dcbb`, and copy both JSON and adjacent SafeTensors artifacts
for comparison. Use the same pinned checkpoint revision on both hosts. The probe also accepts
`--teacher-forced-ids` and a residency-plan JSON. Replace the sample IDs with checkpoint-valid
prompt IDs, including a prompt crossing the QSA selection budget for released validation.
The MTP reference is the pinned SGLang implementation below. CLI MTP setup has these limits:
manual `--no-auto` detection uses a projection hook that excludes retained Flash-Next construction, and a GGUF target's matching
prediction companion (SafeTensors or head-only GGUF) has no CLI flag; the public execution plan supports it.
Inspection reports the depth and draft capacity of the admitted head, from a SafeTensors
configuration or embedded in a GGUF file (one layer: depth 1, capacity 3), so the automatic
planner can enable embedded drafting for either; a load without a drafting request leaves it off. A head-only GGUF file is named per request and drafts only through an
explicit `DraftingPlan::Embedded`.

## Candle CPU GGUF embedding precision

The released Q4_K_M control is the single-file checkpoint identified under
[Q4_K_M automatic residency forecast](#q4_k_m-automatic-residency-forecast).
The BF16 and F16 variants replace only `token_embd.weight`. The conversion decodes
the Q4_K blocks with `dequantize_row_q4_K` and rounds the resulting F32 values
with `ggml_fp32_to_bf16_row` or `ggml_fp32_to_fp16_row`. Each artifact retains
the original tensor order and metadata, with offsets adjusted for the larger table.

Candle CPU and [llama.cpp at `1579b025`](https://github.com/ggml-org/llama.cpp/tree/1579b02545274244eb159d204218d8dfab37baf0)
read the same file for each comparison. The five-token prompt crosses the four-token
QSA block boundary. Greedy generation yields `11751,13,561,6511,314` on all three
artifacts in both engines. The score comparison covers five prefill positions and
four cached decode steps, each with 248,320 vocabulary entries.

| Embedding | Artifact SHA-256 | Maximum prefill relative L2 | Maximum decode relative L2 | Minimum cosine | Top-one matches across all nine rows |
| --- | --- | ---: | ---: | ---: | ---: |
| Q4_K | `064e8f1ca0dd253ca8e6ee0120824aec43c005163654e69f7f770bf640197dea` | 0.12425 | 0.15739 | 0.987545 | 8/9 |
| BF16 | `0a091d6785dfd65dd770129408100e5444070c95ebabbce92b0d3122ddd0f265` | 0.14762 | 0.12407 | 0.989502 | 8/9 |
| F16 | `4730525f0ea590b3405cca1eb0fb3d303ed0c90554a9d449bc2d5dfec9aaa835` | 0.12754 | 0.13406 | 0.991441 | 7/9 |

Every row exceeds the repository's 0.02 relative-L2 limit. The minimum top-five
overlap is 4/5 for each artifact. Top-one disagreements occur at intermediate
prompt positions. These measurements cover resident text execution on CPU.

Build `validation/gguf_reference.cpp` against the pinned llama.cpp revision with
the CPU backend and Accelerate enabled. Set `artifact` to each GGUF in turn and
`scores` to a separate temporary path ending in `.safetensors` for each run.

```sh
"$GGUF_ROOT/gguf_reference" "$artifact" "$scores" 760,6511,314,9338,369 11751,13,561,6511 cpu --all-prefill
RAYON_NUM_THREADS=16 cargo run --release -p oi-kit-inference --no-default-features --features candle \
  --example candle_gguf_reference -- --all-prefill "$artifact" "$scores"
```

### First divergence on the original Q4_K control

On arm64 CPU, all 40,960 F32 values in the five prompt tokens' four residual
streams agree bit for bit after embedding lookup and again after the first
grouped RMS normalization. The first difference is the layer-zero attention
hyperconnection projection, before SiLU, sigmoid, recurrent state or expert
selection. Its GGUF tensor, `blk.0.hc_attn_down_inject.weight`, contains 256
down-projection rows and four injection rows of 8,192 BF16 weights each.

The normalized input `X` is independently reproducible from the file. Decode
the five Q4_K embedding rows, scale each row by `1 / sqrt(mean(row²) + 1e-6)`,
and multiply each copy by its 2,048 entries from `blk.0.hc_attn_norm.weight`.
Flattening the four streams reproduces the captured F32 input bit for bit.
The table uses the stored BF16 weight rows, a float64 dot product and one F32
result rounding after division by four. Relative L2 covers all 1,300 outputs.

| Input to the dot product | First scaled down value | First scaled injection value | Relative L2 vs Candle CPU | Relative L2 vs llama.cpp CPU |
| --- | ---: | ---: | ---: | ---: |
| F32 `X` | −6.6966653 | −34.014626 | 4.00e−7 | 3.74e−4 |
| `X` rounded to nearest-even BF16 | −6.695918 | −33.985134 | 3.74e−4 | 0 (bit-exact) |

Candle widens the stored BF16 weights and preserves the F32 activation. The
pinned ggml CPU kernel packs the activation into its weight-specific dot
operand type, BF16 here. The control file declares no activation precision for
this projection. The model equation applies a linear projection to the
normalized streams. [Model equation](https://github.com/huggingface/transformers/blob/27166ea03f12c940f23176a904ab1d2ff1a3dcbb/src/transformers/models/qwen4_exp/modular_qwen4_exp.py#L531-L559) · [ggml CPU dot types](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/ggml/src/ggml-cpu/ggml-cpu.c#L404-L409)

Two interventions isolate the policy. Rounding the hyperconnection inputs on
Candle reproduces all 1,300 reference values exactly. A llama.cpp CPU
BF16-weight × F32-input dot prototype reproduces the unrounded calculation
exactly. Changing that kernel alone in llama.cpp moves its own final score
rows by up to 0.15162 relative L2 in prefill and 0.14855 in decode against the
stock build, with the same GGUF and forced token IDs.

The recurrent output projection, `blk.0.ssm_out.weight`, introduces a separate
difference. Replaying each engine's own layer-zero inputs against the decoded
Q4_K weights gives 4.88e−7 relative L2 for Candle with F32 inputs and 1.86e−7
for llama.cpp with Q8_K-rounded inputs. Using the other input precision gives
about 0.0145 on each engine. At the third prompt token the resulting inputs to
the first F32 expert router already select different eighth experts in a
float64 replay, 116 on Candle and 117 on llama.cpp.

| Candle CPU arithmetic on the control | Maximum prefill relative L2 vs stock llama.cpp | Maximum decode relative L2 | Top-one matches |
| --- | ---: | ---: | ---: |
| Default | 0.12425 | 0.15739 | 8/9 |
| Round hyperconnection projection inputs | 0.12082 | 0.15187 | 7/9 |
| Keep recurrent output weights packed in stored head order | 0.14859 | 0.14929 | 7/9 |
| Apply both | 0.09806 | 0.17635 | 8/9 |
| Packed recurrent output and rounded inputs for all dense BF16 projections | 0.11965 | 0.14662 | 8/9 |
| Also round the input to the BF16 per-layer embedding convolution | 0.12152 | 0.14608 | 8/9 |

These comparisons use identical tokens and the same acceptance thresholds as
above. All nine rows exceed 0.02 in each comparison. The stored-head-order
measurements use the packed recurrent projection at commit
[`5b4b836a`](https://github.com/aaif-goose/oi-kit-inference/pull/180/commits/5b4b836ad1f2d150897f3e1a0e4043ef1d0a8280).

The last two controls agree with stock llama.cpp to 2.20e−7 relative L2
at the layer-zero feed-forward output. The per-layer embedding lookup in
layer one is bit-exact. Rounding the convolution input reduces its output
error from 0.00101 to 3.26e−8 and the layer-one attention output error to
2.85e−7. Differences accumulate again in the feed-forward path. Some normalized
F32 values fall on opposite sides of a BF16 rounding boundary. The layer-one
feed-forward output differs by 0.00201 even though the router replay selects
the same eight experts for each prompt position. Whole-model score parity
remains open.

## Chunked prompt selection

An invocation of several prompt tokens appends the QSA blocks of all its tokens
before it selects for all its queries of a lane together. Each query selects among
the blocks completed at or before its own token. Selection reads one summary tile
at a time and scores it for every query that sees into it, against the part of the
tile that query sees, with the operators of single-token selection. Between tiles
each query keeps at most its block budget of candidates. Workspace admission covers
one tile and these candidates for all queries of an invocation. A backend that
provides `Tensor::topk_rows_within` and `Tensor::checked_ascending_rows` ranks the
candidates and validates the selected positions. One host read bounds the scores of
each tile before it is ranked. A tile whose scores are not bounded, or a backend
without these mechanisms, uses the single-token selector for all queries. That
selector reports a non-finite score of any visible block as `QsaError::Score`.
For the same index queries and summaries, every query therefore selects the
positions of single-token selection.

On Candle CPU, the released Q4_K_M control from the
[automatic residency forecast](#q4_k_m-automatic-residency-forecast) generates the
same eight greedy IDs, `198,17785,1811,271,13155,318,66,8`, with one prompt token
per invocation and with 512-token invocations. The 2,543-token prompt is
`LICENSE-APACHE` followed by `LICENSE-MIT`. It crosses the 2,048-token selection
budget, so its last 492 positions rank their visible blocks in each of the ten
indexed layers, over three tiles of 256 blocks. With the inputs of the 512-token
run, all 25,430 selected-position rows of its prefill, including the 4,920 ranking
rows, equal single-token selection. Index queries and summaries are not bitwise
independent of the invocation size on Candle CPU. Between the two runs, 4,372 of
the 4,990 ranking rows, including cached decode, therefore differ in 1 to 49 of
their 512 blocks.

```sh
for chunk in 1 512; do
  RAYON_NUM_THREADS=16 cargo run --release -p oi-kit-inference-cli --no-default-features \
    --features candle -- --backend candle --device cpu --model "$artifact" --raw -n 8 -t 0 \
    --prefill-chunk-size "$chunk" "$(cat LICENSE-APACHE LICENSE-MIT)"
done
```

## Resident GGUF decode measurement

An M5 Max with 128 GiB unified memory runs
`agentionai/Qwen3.8-Flash-Next-AP-GGUF:AP-Q4_K_XL`, revision
`0061a60e46ad672a73cec31cb627dc841d4760a4`, with 74,132,044,800 bytes of
resident executable parameters. The checkpoint remains in its original packed
formats; drafting is disabled. With automatic residency and cache initialization,
a 65-token prompt followed by 512 generated tokens measures 13.20 decode tokens/s,
8.721 s to the first token, 47.432 s generation time and 70.80 GiB peak active MLX
memory. Generated tokens include the model's reasoning. At completion, active
memory is 69.26 GiB and cached memory is 2.00 GiB. Cached memory is additional to
active memory. These are unprofiled local measurements, not hardware-independent
throughput guarantees.

The same prompt with an explicit 2 GiB cache measures 13.24 decode tokens/s;
an explicit 256 MiB control measures 10.93 decode tokens/s. Output and reasoning
match exactly across the automatic and fixed-cache runs. Automatic initialization
selects 1/32 of available memory, capped at 2 GiB, reaching the cap when at least
64 GiB is available and the native default allows it. It does not increase
model-weight residency or resize the cache during a request.

```sh
CARGO_BUILD_BUILD_DIR="$HOME/Library/Caches/cargo-build/oi-kit-inference" \
  cargo build --release -p oi-kit-inference-cli
HF_HUB_CACHE="/Volumes/External SSD/hf" target/release/oi-kit-inference \
  -m agentionai/Qwen3.8-Flash-Next-AP-GGUF:AP-Q4_K_XL \
  --revision 0061a60e46ad672a73cec31cb627dc841d4760a4 \
  --verbose --max-tokens 512 \
  'Explain the physics of why the sky is blue in detail.'
```

Native checks cover exact routing IDs against the value-only CPU partition,
QSA selection against the portable bounded selector, deferred validation failures,
indexed attention against scalar references (including BF16, masks, source origins,
duplicate slots, sinks and local sources), and Q4_K grouped row views against
independently decoded weights. The grouped Q4_K comparison uses 0.002 relative and
absolute tolerance for FP32/FP16 and 0.01 for BF16. The deterministic 128- and
512-token smoke outputs, including reasoning, match the saved resident reference
outputs exactly. Portable QSA checks cover chunking, snapshots, ragged state and
partitioned execution.

## Q4_K_M automatic residency forecast

The single-file `ggml-org/Qwen4-35B-A3B-GGUF-old` checkpoint at revision
`139730111990ae9f6dee8c4660d15a3b7a127c95` matches the artifact in issue 186.
Its published SHA-256 is
`064e8f1ca0dd253ca8e6ee0120824aec43c005163654e69f7f770bf640197dea`.
Cold planning uses the 11,005,056-byte header and the container length. The
following command creates a sparse metadata fixture in a new temporary directory.

```sh
dir=$(mktemp -d)
file="$dir/Qwen4-35B-A3B-Q4_K_M.gguf"
curl --fail --location --range 0-11005055 --max-filesize 11005056 \
  --output "$file" \
  'https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF-old/resolve/139730111990ae9f6dee8c4660d15a3b7a127c95/Qwen4-35B-A3B-Q4_K_M.gguf'
python3 - "$file" <<'PY'
import hashlib, sys
with open(sys.argv[1], "r+b") as checkpoint:
    header = checkpoint.read()
    assert len(header) == 11005056
    assert hashlib.sha256(header).hexdigest() == "fdd8d542bfaa85c471484cd7e3b0e86f06af1f606bb3649a71fc9d0d1329d49c"
    checkpoint.truncate(36007915136)
PY
OI_KIT_INFERENCE_METADATA_GGUF="$file" cargo test -p oi-kit-inference \
  --no-default-features --features candle --test metadata_forecast \
  qwen4_residency::released_q4_k_m_resident_plan -- --exact --ignored --nocapture
```

The check uses Candle CPU mechanism facts with separate host and accelerator
capacities. For one sequence with 2,048 prompt tokens and a 256-token output
allowance, the planner selects full residency without an expert cache. It sees
22,781,669,888 bytes of materialized parameters, 33,065,795,584 bytes of free
device memory, and a 29,759,216,025-byte device budget after headroom. The
automatic forecast has device upper bounds of 25,076,211,488 bytes during loading
and 25,264,075,448 bytes during generation. It allows
38,291,451,680 bytes for host loading against a 61,847,529,062-byte host budget.
The host owns the checkpoint source pages. Device loading includes the parameter
destinations and conversion workspace. On shared memory the combined scratch
allowance is counted once. With 27,000,000,000 device bytes free, the resulting
24,300,000,000-byte budget fits the weights alone and the planner selects
bounded residency.

This check exercises the automatic planner and public forecast API. A forecast for
the out-of-tree ROCm backend uses that backend’s recurrent scan, indexed-attention
execution schedule and materialization facts. Native ROCm peak allocation and
throughput require separate hardware validation.
