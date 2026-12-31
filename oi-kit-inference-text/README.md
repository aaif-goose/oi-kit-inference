# oi-kit-inference-text

`oi-kit-inference-text` contains backend-neutral tokenizer and chat-template
utilities for Rust language-model runtimes. It supports structured messages,
system roles, tool metadata, Jinja chat templates, GGUF tokenizer metadata,
Kimi-style tiktoken vocabularies, and the tokenizer backends used by
[`oi-kit-inference`](https://github.com/aaif-goose/oi-kit-inference/tree/main/oi-kit-inference).

Most applications should depend on `oi-kit-inference`, which exposes these
capabilities through its higher-level loading and generation APIs. Use this
crate directly when integrating the tokenizer or template layer into another
runtime. It does not depend on a concrete backend or native accelerator
runtime.

## Tokenization

`tokenizer::TokenizerReader` loads Hugging Face tokenizer JSON from a file or
bytes. Its vocabulary is immutable. Use `encode(text, add_special_tokens)`
and `Encoding::get_ids` for model input, and `decode(ids, skip_special_tokens)`
for output. Configure custom tokenizers before exporting their JSON.
`tokenizer::Tokenizer::from_tokenizer(reader)` adds chat templates and
`Tokenizer::reader()` shares the configuration and vocabulary bounds.

GGUF, SentencePiece and rank-based importers construct canonical
`tokenizer.json` version 2 configurations in memory for Tokenizers 1.x.
They verify the loaded IDs and spellings of added tokens against the source
vocabulary.

`offsets::OffsetTokenizer` supports byte-preserving byte-level BPE, including
the LiquidAI d1 tokenizers. It checks the raw token bytes against the complete
input and reports half-open UTF-8 byte ranges. Tokens that share a Unicode
scalar have overlapping ranges. Normalization, whitespace stripping, offset
trimming, padding and truncation are unsupported.

The pure-Rust `fancy-regex` engine is available with `--no-default-features`.
The default `onig` and `esaxx_fast` features apply to the 0.23 dependency.

## Chat templates

Chat rendering preserves JSON object insertion order. Its `tojson` filter uses
Hugging Face's Python JSON defaults, including spaces after commas and colons,
literal Unicode, and no HTML escaping. Templates can override `ensure_ascii`,
`indent`, `separators`, and `sort_keys`. These details affect prompt tokens and
model behavior, particularly when tool schemas are rendered into the prompt.

Template inspection and every rendering API share the standard helper environment:
Python-compatible `dict`, `tojson` and methods, plus Transformers' `raise_exception`
and `strftime_now` globals. Template validation errors retain their message and
source location. Registered globals are excluded from discovered template kwargs;
unknown function names still fail rather than being silently stubbed.

## License

Licensed under either Apache-2.0 or MIT.
