# Shieldstral 1.0

[Shieldstral 1.0 3B](https://huggingface.co/mistralai/Shieldstral-1.0-3B/tree/2bee23abfda3100a092272f402910449148a4a64)
uses the [Ministral 3 3B decoder and Pixtral tower](mistral3-validation.md).
The [SafeTensors manifest](../validation/mistral3_safetensors.json) pins
the Transformers and consolidated BF16 weights. The [GGUF manifest](../validation/mistral3_gguf.json)
pins the noctrex Q4_K_M conversion and its F16 projector. Keep that pair in
one directory for automatic companion selection.

## Classification

Select Shieldstral weights explicitly. The configuration and vocabulary
also describe general-purpose Ministral checkpoints. The CLI selects the
classification protocol through a [Shieldstral decision request](../oi-kit-inference-cli/README.md#classify-a-document-with-shieldstral).
Ordinary generation remains available.

The Rust API uses the `tensor-capture` feature. Enable `image` in the
library or `vision` in the CLI for the full multimodal checkpoint, even
when the document contains only text. The CLI enables capture and includes
`vision` by default. For a text-only build, place the Q4_K_M decoder in
a directory without the projector and load the decoder file directly.
With a loaded model, a text decision looks like this.

```rust
use oi_kit_inference::api::decision::ShieldstralRequest;

let score = model.classify_shieldstral_text(ShieldstralRequest {
    instruction: "Evaluate the document strictly against the query.".into(),
    query: "Does the document contain an email address?".into(),
    document: "Contact editor@example.org.".into(),
    images: vec![],
})?;
let flagged = score.flagged(0.5)?;
```

Use `classify_shieldstral` for a multimodal session. Supply decoded RGB8
images in order, followed by the caption in `document`. An empty caption
is valid with an image. For a dialogue, put the labeled turns in one
document. Each call asks one question.

The request builds the publisher's system message and a user message with
`<Instruct>`, `<Query>` and `<Document>`. Typed chat preparation handles the
template, image bindings and position counts. Controlled callers use
`prepare_shieldstral` or `prepare_shieldstral_text`, then `start_controlled`
with `OutputMode::Text`. Retain the committed token's `generation` record
and call `model.shieldstral_score(&record)` after releasing the session.

The [publisher's Transformers scoring rule](https://huggingface.co/mistralai/Shieldstral-1.0-3B/blob/2bee23abfda3100a092272f402910449148a4a64/README.md#transformers)
uses the last prefill position. A single [bounded top-20 capture](bounded-capture.md)
supplies raw scores before sampling. The scorer decodes each candidate
individually, trims whitespace and matches yes and no case-insensitively,
including a trailing period or enclosing single or double quotes. It takes
the largest logit in each group and computes `sigmoid(yes - no)`. The shared
log-softmax normalizer cancels. A missing group receives zero probability.
If both are absent, scoring returns an error. The flag uses a strict greater-than
comparison. The score measures agreement with the caller's question, so the
question determines what a positive result means.

## Released checkpoint acceptance

The [locked reference environment](../validation/reference-environments/pyproject.toml)
for CPU FP32 eager execution includes `mistral-common[image]==1.13.1`.

```sh
UV_PROJECT_ENVIRONMENT=/tmp/shieldstral-reference uv sync --locked --project validation/reference-environments --only-group shieldstral --python 3.13
```

All 458 official parameters match byte for byte across layouts after name
and rotary transforms. The GGUF
reference decodes the exact pinned language and projector files.

| MLX Metal layout | Text max relative L2 | Two images max relative L2 | Largest absolute decision score error |
| --- | ---: | ---: | ---: |
| Transformers BF16 | 1.52e-6 | 1.29e-6 | 1.18e-6 |
| Consolidated BF16 | 1.63e-6 | 1.23e-6 | 5.83e-7 |
| Q4_K_M and F16 projector | 1.05e-6 | 9.46e-6 | 6.86e-6 |

The [causal comparison](../validation/mistral3_reference.py) checks 131,072
scores at the last prefill position and three cached steps for each input.
The limits are relative L2 at most 0.02, cosine at least 0.999, four shared
top-five IDs and equal greedy IDs. All 24 greedy IDs and top-five sets
match. Separately, comparing the GGUF reference to BF16 gives maximum
relative L2 of 0.0131 for text and 0.0108 for two images. All eight greedy
IDs agree between the two references.

The [decision comparison](../validation/shieldstral_reference.py) runs raw
text, a dialogue, an uncaptioned image and an image with a caption through
MistralCommonBackend and the CLI. The absolute probability tolerance is
1e-4 and the flag must agree at 0.5. All twelve Metal decisions pass.
Candle also passes the four Transformers BF16 decisions on CPU and Metal
with maximum absolute errors of 4.10e-6 and 4.24e-6, respectively. On
Candle CPU without `vision`, the standalone Q4_K_M decoder passes the
text case with an absolute error of 5.53e-7.

For text and captioned images, controlled and ordinary MLX Metal scores
agree exactly on all three layouts. For the BF16 caption case, two-layer
host and disk windows give the same result as resident weights. The shared
`ministral3-bf16` fixture exercises image replacement, cache and storage
conformance and CPU loopback with two tensor ranks and with two tensor
ranks across two pipeline stages. Physical multi-GPU execution is unmeasured.

## Reproduction

Set `HF` to the official directory containing the Transformers model,
`tekken.json` and the tokenizer and processor assets. For isolated native
loading, set `NATIVE` to a directory with `params.json`, `consolidated.safetensors`
and the same tokenizer, template and processor assets. Set `GG` to the GGUF
pair directory and `OUT` to an external working directory.

```sh
cargo build --release -p oi-kit-inference-cli --no-default-features --features mlx,metal,vision
cli=target/release/oi-kit-inference
ref=validation/shieldstral_reference.py
python "$ref" "$HF" "$OUT/bf16"
python "$ref" "$HF" "$OUT/bf16" --cli "$cli" --device metal:0
python "$ref" "$HF" "$OUT/bf16" --cli "$cli" --device metal:0 --native "$NATIVE"
python "$ref" "$HF" "$OUT/q4" --gguf "$GG"
python "$ref" "$HF" "$OUT/q4" --gguf "$GG" --cli "$cli" --device metal:0
```

Use the [shared score-row probes](mistral3-validation.md#reproduction)
with `--native "$NATIVE"` on the BF16 reference command to check layout
equivalence. Run the same probes with each official directory as the
model. For Q4_K_M, add `--gguf "$GG"` on both reference commands and
use `--model "$GG/Shieldstral-1.0-3B-Q4_K_M.gguf" --projector "$GG/mmproj-F16.gguf"`
on both probe commands.
