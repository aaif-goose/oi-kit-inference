# NemotronLabs VoiceChat component and artifact validation

`oi_kit_inference_architectures::voicechat` provides portable configuration, checkpoint
schemas, canonical source recipes, retained component sources, host PCM/mel
scheduling, causal perception, RNNT neural prediction/joint execution and shared
Nemotron input/readout components, composed cached EAR-TTS generation, character
conditioning, fixed-Aria prompt preparation and codec residual quantization.
Prepared speech materialization binds individual learned units and consumes them
into the components used by the coupled executor, retaining their bound weights.
`oi_kit_inference_codec::ear` supplies finite STFT/ConvNeXt waveform encoding and the
ConvNeXt/ISTFT code-to-waveform decoder. The shared architecture registry
recognizes nested NeMo and component-based VoiceChat configurations and complete
`nemotron_voicechat` GGUF metadata as realtime VoiceChat. Generic realtime
preparation retains the sources used to construct a single-device speech
session. MLX CPU has RNNT, perception, channel-boundary, cached TTS, character
conditioning, MoG/RVQ, codec encoding/decoding and retained-sampling component
evidence. The [generated facade cases](../validation/VALIDATION.md) exercise
complete geometry with bounded single-device residency through PCM input and codec
drain. The realtime CLI completes the pinned released checkpoint on Metal with
speech, text, transcription and drain, as recorded below. The independent NVIDIA
comparison covers prompt prefill and eight live frames from the released
checkpoints below. The generated full-geometry facade fixtures exercise the
tensor-parallel Nemotron-H backbone across two MLX Ring ranks on CPU and on
Metal. Both ranks commit one live PCM frame and publish 1,772 samples, including
eight from codec drain. A restored session and an isolated fork publish identical
PCM from the same queued input. Released F32 and split GGUF Q4_0 weights also
complete eight live frames and codec drain on two Metal Ring ranks.
Resident performance measurements have the precision, workload and timing scope
recorded below.

## Realtime audio, WAV and recorded tool responses

`oi-kit-inference audio realtime` consumes mono 16 kHz WAV input through
`BoundVoiceChatSession`, writes mono 22.05 kHz float32 speech and records committed
frame, agent-text, transcription, tool and turn events as JSONL. PCM and output
delivery are bounded. Speech sample offsets are contiguous in the output WAV;
JSONL retains model/audio positions and codec delay separately from the explicit
invocation timestamp (`at_ms`). The default uses the system microphone and speaker
with wall-clock pacing; `--input` selects a file, and `--offline --no-playback`
selects recorded-time execution without opening audio streams. External tool
execution is application-owned; `--script` supplies recorded tool results.

`--quantize 8 --quantization-group-size 64` selects bounded preparation of
backbone/readout, function-head and causal speech-transformer matrices.
`--quantize-components` restricts those groups. Packed checkpoints load through
the same path without `--quantize`; implicit re-quantization is rejected.
`--speech-weights f16 --speech-compute f16` selects narrow floating execution
for eligible unquantized speech/perception work. Quantized causal projections
retain F32 companions and arithmetic. The bounded prepared-checkpoint cache
persists encoded weights and verifies source identity and exact recipes on reuse.
The CLI defaults to 32 GiB under the user cache directory. Override it with
both `--prepared-cache-dir` and `--prepared-cache-bytes`, or set
`prepared_checkpoint_cache` with `directory` and `max_bytes` in the realtime JSON.

System audio uses optional CPAL devices and bounded lock-free queues. Native
sample formats convert to mono and band-limited streaming resampling supplies
16 kHz input and device-rate playback of 22.05 kHz output. Audio callbacks
perform scalar conversion and queue access only. Playback starts after a
160 ms preroll, or at a flushed phrase boundary; input overflow is a continuity
error. Interruption drops queued older speech; samples already submitted to
the operating system remain subject to device latency. First Ctrl-C closes
input and drains the response tail; a second Ctrl-C cancels the bound session.
`--seconds` and `--max-frames` bound capture duration. `--audio-buffer-ms` bounds
native queue storage. Headphones avoid feeding generated speech back into capture.

JSONL adds `wall_ms` and per-invocation `execution_ms`. The latter spans
advancement through committed-output retrieval, excluding input pacing and
output delivery. The stderr summary excludes the first ten live frames and
compares mean/p95/p99 execution with the 80 ms frame budget; it is not a complete
callback-to-speaker latency measurement.

The CLI uses the shared loading entry points: `prepare_realtime_model` performs
architecture-owned family discovery, source admission and auxiliary-asset retention;
`prepare_realtime` selects cache mechanisms and parameter pools without native
allocation; consuming `bind_realtime` constructs the selected execution.
The same preparation and loading interfaces admit Moshi/PersonaPlex categorical
frames. `RealtimeLoadOptions` distinguishes categorical frames from PCM speech;
a protocol mismatch fails before binding. The serialized checkpoint-source contract
is shared with the architecture layer. The CLI supplies paths and policy, not
family detection, required component lists, source recipes or cache selection.

All artifacts are local. `official_assets` contains `config.json` and the three
`rnnt_tokenizer/{tokenizer.model,tokenizer_config.json,vocab.json}` files from
official revision `443794ea956ef0065f001967ffd00e77f519cb39`. `base_assets` contains
`config.json`, `tokenizer.json` and `tokenizer_config.json` from base revision
`6533e8de2c68e4536bf7c411d7a3ce5734111476`. Preparation verifies exact auxiliary
asset digests, tensor geometry, control values and tokenizer declarations.
Checkpoint storage remains outside the source tree. Native construction consumes
retained source views. The CLI accepts local paths or repositories already present in the Hugging Face cache;
it does not download artifacts.

A configuration file has the following shape. These byte limits are illustrative
admission ceilings, not measured memory requirements or hardware recommendations.
Parameter admission prints selected totals before native allocation; mutable
state, activations and process overhead are separate.

```json
{
  "official_assets": "/models/voicechat-official",
  "base_assets": "/models/nemotron-base",
  "source": {"format": "safetensors", "path": "/models/voicechat-official"},
  "system_prompt": "You are a helpful assistant.",
  "tools": [],
  "device": "cpu",
  "parameter_residency": {"mode": "resident"},
  "device_parameter_bytes": 68719476736,
  "host_parameter_bytes": 68719476736,
  "max_branch_bytes": 8589934592,
  "max_total_copy_bytes": 68719476736,
  "max_frames": 4096,
  "max_model_steps": 8192,
  "seed": 0
}
```

`source.format="safetensors"` accepts the official dense tensors and released
community affine matrices through one admission and construction path. Matrix
packing and group geometry determine each format; strict admission checks every
scale/bias companion and any explicit per-module declaration. Packed matrices
remain encoded through the ordinary parameter providers and prepared-checkpoint
cache. Nested NeMo and component-based inference configurations normalize to the
same released equations; unknown equation overrides are rejected. Community
sources use the same pinned `official_assets` and `base_assets` above for auxiliary
configuration, RNNT tokenization and prompt preparation. They require no on-load
quantization or alternate native loader.

Artifact paths resolve relative to the configuration file. `source.format="gguf"`
accepts one complete container. `source.format="split_gguf"` requires `perception`,
`backbone`, `function_head`, `tts` and `companion` paths. The companion is a complete
official SafeTensors source or complete GGUF supplying missing RNNT/codec-encoder
roles. `parameter_residency.mode` also accepts `host` or `disk`, with explicit
`backbone_device_bytes`, `backbone_host_bytes`, `speech_device_bytes` and
`speech_host_bytes`. Speech limits apply to each independent provider; enclosing
budgets account for all providers together. Host mode accepts `depth` (default 1);
disk mode with zero component host budgets uses direct streaming. Cache realization
uses actual MLX mechanism facts with device storage. `device="gpu"` requires a
compiled, available accelerator.

```sh
CARGO_INCREMENTAL=0 cargo run -p oi-kit-inference-cli --no-default-features --features mlx,realtime -- audio realtime --offline --no-playback --config voicechat.json --input conversation.wav \
  --output speech.wav --events events.jsonl --script responses.json \
  --chunk-samples 640 --tail-frames 200 --max-steps 100000
```

For Metal, add `metal` to the features and select `device="gpu"`. Output paths
must be new. The optional script maps zero-based committed tool-batch ordinals to
responses passed verbatim to the public tool-response API. Tool definitions use
the existing chat-template JSON types.

```json
[
  {
    "call_index": 0,
    "after_ms": 800,
    "response": "<TOOL_RESPONSE>The temperature is 20 degrees.</TOOL_RESPONSE>"
  }
]
```

`after_ms` is relative to the batch's committed publication time. The optional
`initial` script string overrides that call's configured initial reminder;
omission uses its configured selection. Optional `generic` accepts at most two
distinct recorded phrases. The portable API additionally supports suppressing
initial speech per call through `VoiceChatInitialReminder::Disabled`, alongside
`Configured` and `Text` choices. System prompts, responses and speech phrases must
be ASCII. Responses bind to exact
request/turn/batch tickets; interrupted or stale responses are discarded. Input
continues through tool waits. Completion polling holds recorded time, and tool
substeps do not advance the input-audio clock. Missing responses use the facade's
default timeout policy.

By default, each new tool call selects uniformly with replacement from the pinned
streaming configuration's 20 acknowledgement phrases and ten initial reminders.
The CLI initializes independent retained host streams with `seed` for
acknowledgements and `seed XOR 0x52454d494e444552` for initial reminders. Both
selections commit at SOTC. Discarded transitions consume no canonical draw, and
snapshots/forks preserve complete generator state. The streams use ChaCha8 with
the Rand 0.10 uniform distribution.
`VoiceChatStartOptions::{acknowledgement, initial_reminder}` expose these choices
through `VoiceChatPhrasePolicy::{Disabled, Fixed, Streaming}`.

An optional configuration field `"acknowledgement": "Happy to help with that."`
selects a fixed acknowledgement. With no fixed phrase,
`"random_acknowledgement": false` disables that role. The corresponding
`initial_reminder` string and `random_initial_reminder` boolean configure initial
speech. Preparation uses the retained tokenizer and validates ASCII and complete
framed token bounds. Acknowledgement BOS, text, trailing PADs and EOS render
through ordinary Tool TTS/codec invocations, while agent feedback remains PAD.
Only committed Tool work advances its cursor; perception does not. Collection end
or interruption clears the remaining acknowledgement suffix, and response
injection does not repeat it. The initial-reminder selection survives EOTC and
runs through the existing Reminder path. Even an already available result waits
until initial speech finishes recorded playback; generic reminders that have not
started are skipped once a result arrives.

`interruption_speech_frames` optionally overrides the number of consecutive RNNT
nonblank frames required to interrupt agent speech or active tool work. Each
frame is 80 ms; omission retains the pinned 40-frame default. Blank frames break
the consecutive run. This is a speech-decision threshold, not utterance duration.

Configuration and script reads are bounded to 1 MiB and 4 MiB. Chunk size is bounded
to 1,048,576 samples; RIFF output has its standard 32-bit size limit. After EOF,
the application submits bounded zero PCM to complete the final frame and keep
perception active during committed tool work. The response window
(`--tail-frames`, default 200, or 16 seconds) counts ordinary live frames after
the source ends, excluding the padded final source frame. Completing or
interrupting tool work resets that window, including completion of response
injection through EOTR. The application then closes input with no additional
continuation and advances the ordinary drain path. The default exceeds
the released 40-frame end-of-utterance and 50-frame first-turn fallback windows.
The suffix does not guarantee TTS EOS
for every response. Explicit frame, model-step, publication and copy limits remain
enforced; exhaustion is an error. Driver errors cancel using recorded time and
the caller finalizes any committed waveform already written. `input_silence`
events record the inserted samples and whether they complete source padding,
support tool work or provide the response tail. The final event distinguishes
WAV `source_samples`, inserted `silence_samples`, and total `input_samples`
accepted by the session.

Portable fixtures cover independent PCM24 decoding, malformed/truncated WAVs,
exact float32 output, fragmented/backpressured input, pending completion, tool
substeps and drain through neutral session fixtures. Native compiler coverage does not
establish released-weight conversations, speech quality, latency or distributed
execution.

### Released-checkpoint single-device execution

The official F32 checkpoint at the pinned revision above has 44,382,749,892
bytes and SHA-256
`d553750c29434a6bb524377e17634c6cafdbf621892e643a77f406e51570354b`.
The recorded-input fixtures use `examples/speechlm2/sample_audio/sample_general.wav`
from NVIDIA Speech revision `097dfe9e2f55baf653b83035868bdc89849f1b47`.
The source WAV contains 249,734 mono PCM16 samples at 16 kHz and has SHA-256
`481f422a961fb160ddeba9824d55cb7c190c57acb7dc1730a2d595fd078dcb04`.
See [local cross-backend controlled execution](#local-cross-backend-controlled-execution)
for released-checkpoint frame, replay, and drain results with the shared sampler.

### Speech precision and cache contracts

`VoiceChatStartOptions::speech_precision` selects the portable
`SpeechPrecision { weights, compute }` policy, defaulting to F32. The realtime CLI
accepts `speech_weights` and `speech_compute` as `f32`, `f16` or `bf16`. Narrow
compute requires matching narrow weight storage. `"speech_weights":"f16",
"speech_compute":"f32"` selects eligible narrow weights with F32 arithmetic;
`"speech_compute":"f16"` also narrows projection/convolution execution and
perception convolution weights. Normalization, residuals, retained perception
histories/TTS K/V state, recurrent transcription, mixture readout/banks, RVQ scoring
and codec execution remain F32. Selected precision participates in state identity
and ordinary controlled/scheduled execution. Bindings account for selected storage
and conversion workspace before materialization.

Speech lifecycle and output accounting use the shared execution contracts.
Independent complete-model speech precision comparisons remain a validation gap.

## MLX Community SafeTensors validation

The shared SafeTensors path admits these pinned community artifacts:

| Repository | Revision | Physical matrices |
| --- | --- | --- |
| `mlx-community/NemotronLabs-VoiceChat-11B-8bit` | `446fc83f6cde720e7fd9ad7e29d7acb3adbb8967` | 123 affine Q8/group64 |
| `mlx-community/NemotronLabs-VoiceChat-11B-mlx-8bit` | `ea8e66e303e50babacd640f38c1e3a9312e1b622` | Same three weight shards as the Q8 artifact above |
| `mlx-community/NemotronLabs-VoiceChat-11B-4bit` | `dffd203fef7a380081da89479c55848e50b98413` | 123 affine Q4/group64 |

The complete Q8 and Q4 downloads are verified against the sizes and SHA256
digests in each pinned Hugging Face LFS catalog. Both contain all 1,632 released
primary identities plus 246 scale/bias companions. Metadata admission accepts
both published configuration forms, preserves the released equations, and rejects
a declaration whose bit width disagrees with the physical catalog. Quantization
covers 9,473,228,800 logical backbone/embedding/output-head parameters; speech and
perception source weights remain BF16. No load-time quantization is applied.

To run a community checkpoint through the realtime CLI, set `source.path` to
the pinned downloaded directory and choose a `speech_weights` and
`speech_compute` policy as described above.

The pinned `NemotronLabs-VoiceChat-11B-8bit` checkpoint runs on MLX CPU and
MLX Metal with resident weights, F16 speech weights, F32 speech computation and
seed 7. Both process the eight-frame excerpt used for the independent F32
comparison below. Channel and transcription decisions and all 248 codec IDs
agree. Both produce 14,120 samples including an eight-sample drain tail, with
maximum absolute PCM difference 1.01×10⁻⁹. Maximum absolute differences in the
agent and function readouts are 3.43×10⁻⁵ and 3.59×10⁻⁵ respectively.
The same input on Candle CPU yields the same committed event trace as MLX Metal
after excluding timing fields. Its PCM differs from MLX Metal by at most
8.01×10⁻¹⁰.
The [source manifest](../oi-kit-inference-evaluation/fixtures/voicechat/sources.json)
pins the weights and configuration used for this comparison.

## Local cross-backend controlled execution

The community 4-bit checkpoint at revision
`dffd203fef7a380081da89479c55848e50b98413` runs with resident weights,
device-state residency, F16 speech weights, F32 speech computation, and
seed 7. These fixtures use the shared host sampler.

| Input fixture | Placements | Result |
| --- | --- | --- |
| One silent 1,280-sample input frame | Candle CPU, Candle Metal, MLX Metal | 31/31 codec IDs agree. Maximum pairwise PCM difference is `1.01e-9`. |
| Frame 23 of the pinned 16 kHz NVIDIA `sample_general.wav`, empty system prompt | Candle CPU, Candle Metal, MLX Metal | Candle Metal restore and fork reproduce all 31 codec IDs and 1,764 PCM samples bit for bit. Candle CPU and MLX Metal agree on all 31 codec IDs with a maximum PCM difference of `8.01e-10`. |
| Sustained recorded speech | Candle CPU, MLX Metal | Both commit 81 live frames and drain an eight-sample codec tail. Turn events, delivered text, frame attribution, and consumed input agree. The 142,892 output samples differ by at most `4.89e-6` with relative L2 `1.35e-5`. |
| Recorded speech with overlap | Candle CPU, MLX Metal | Both commit an interruption at live frame 21 and drain the codec. Maximum absolute PCM difference is `2.89e-6`. |

Use zero-based 80 ms frames 10–26 and 101–148 from the recording for the
sustained case, followed by 16 continuation frames. The end-of-utterance
thresholds are eight frames and the interruption threshold is three frames.
Snapshot with four input frames queued, advance four commits without delivery,
and compare restored execution with an isolated fork. Both backends replay
the four publications bit for bit within their own placement.

For the overlap fixture, start the second excerpt at source frame 103 just
as the agent begins, with six frames of lookback and a one-frame interruption
threshold.

## Numerical acceptance

The pinned NVIDIA streaming wrapper and the MLX Metal realtime facade process
the same official F32 SafeTensors weights, Aria voice, empty prompt, seed 7 and
eight 80 ms frames starting at zero-based frame 23 of the pinned recording.
NVIDIA runs its native FP32 path on an RTX PRO 6000 Blackwell Server Edition
with PyTorch 2.10.0+cu128 and TF32 disabled. Its Nemotron backbone replays history
while the perception and codec caches remain enabled. The facade uses its
resident cached path. The PCM input matches exactly.

| Output | Observed agreement |
| --- | --- |
| Agent readout, eight full-vocabulary rows | Maximum absolute difference 0.023387, maximum row RMS 0.0032132, all eight raw argmax and committed IDs agree |
| Function readout, eight full-vocabulary rows | Maximum absolute difference 0.024454, maximum row RMS 0.0032888, all eight raw argmax and committed IDs agree |
| Codec IDs | 239 of 248 agree, including 22 of 31 in the first frame and all 31 in each subsequent frame |
| The 14,112 PCM samples emitted by both paths | Maximum absolute difference 9.01×10⁻⁶ and RMS difference 4.38×10⁻⁷ |

All matching agent and function decisions are PAD ID 12 for this excerpt.
The streaming wrapper emits 14,112 samples for the clip. NVIDIA's pinned
PyTorch codec also accepts the exact emitted code IDs and supports explicit
flush. With the released F32 decoder and codebooks, the CPU codec emits
14,120 samples when flushed. With the facade's exact code IDs as input, maximum
absolute differences are 9.85×10⁻¹⁰ over the full waveform and 4.40×10⁻¹²
over the eight drain samples. NVIDIA's separately sampled code IDs produce
the same drain comparison at this precision.

The native facade uses a seeded ChaCha stream. NVIDIA draws through PyTorch's
CUDA generator. Replaying NVIDIA's recorded mixture uniforms and latent
Gaussian draws in the facade reproduces all 248 codec IDs, including the nine
first-frame IDs that differ with independent RNG streams. The matched-draw
waveforms differ by at most 1.71×10⁻⁹ across all 14,120 samples and
7.21×10⁻¹³ across the eight drain samples.

The system prompt `You are a helpful assistant.` adds eight prefill positions.
The table gives maximum absolute differences over each head's complete
vocabulary for those positions and the following eight live frames. Both heads
agree on the argmax at every prefill and live position and on all committed
token IDs. The encoded comparisons use NVIDIA's FP32 run of the exact decoded
artifact and the facade's native execution of that encoded artifact. Codec and
PCM comparisons reuse NVIDIA's recorded draws.

All 240 vocabulary rows across the empty and prompted recordings meet the
[shared checkpoint logit tolerances](../oi-kit-inference-evaluation/src/checkpoint.rs).
Per-row relative L2 must be at most 0.02, cosine similarity at least 0.999,
and at least four of the top five tokens must agree. Unambiguous argmax IDs
must match. The worst measured relative L2 is 0.005118, the lowest measured
cosine is 0.999987, and every row retains at least four top-five tokens.
Codec IDs and PCM differences use their own reported measurements.

| Published layout | Prefill max, agent / function | Live max, agent / function | Matching codec IDs | PCM max / drain max |
| --- | --- | --- | --- | --- |
| Official F32 | 0.062461 / 0.049072 | 0.044232 / 0.036706 | 248/248 | 1.71×10⁻⁹ / 7.21×10⁻¹³ |
| Affine Q4/group64 | 0.059084 / 0.047200 | 0.029635 / 0.026782 | 241/248 | 2.63×10⁻⁶ / 2.45×10⁻¹² |
| Affine Q8/group64 | 0.061235 / 0.046845 | 0.038641 / 0.034208 | 241/248 | 2.63×10⁻⁶ / 2.45×10⁻¹² |
| Complete GGUF Q4_0 | 0.059932 / 0.044947 | 0.046388 / 0.044473 | 238/248 | 1.07×10⁻⁶ / 9.63×10⁻⁸ |
| Complete GGUF Q8_0 | 0.062782 / 0.049661 | 0.040805 / 0.036302 | 244/248 | 5.99×10⁻⁹ / 2.83×10⁻⁹ |
| Complete GGUF F16 | 0.061444 / 0.047766 | 0.043391 / 0.036257 | 248/248 | 1.40×10⁻⁹ / 1.90×10⁻¹² |
| Split GGUF Q4_0 with official companion | 0.059883 / 0.044903 | 0.046458 / 0.044520 | 238/248 | 1.07×10⁻⁶ / 9.63×10⁻⁸ |

Both affine checkpoints have seven codec ID differences in their first frame.
Both GGUF Q4_0 layouts have two in frame one and four each in frames three
and seven. GGUF Q8_0 has
one each in frames two and six and two in frame eight.

The released F32 SafeTensors checkpoint also runs with disk-streamed parameters
on two MLX Metal Ring ranks, with a tensor-partitioned backbone and replicated
speech components. For the same prompted excerpt and seed 7, all committed
outputs and all 14,120 PCM samples match single-device disk-streamed execution
bit for bit. Using the 40 draws from the pinned NVIDIA reference, each rank
matches all 248 reference codec IDs. The maximum absolute PCM difference
against that reference is 1.71×10⁻⁹ overall and 7.21×10⁻¹³ over the drain.
Across the 32 prefill and cached agent and function rows on each rank, maximum
relative L2 is 0.004548, minimum cosine similarity is 0.999990, and all top-five
sets and argmax IDs agree.

The four pinned split GGUF Q4_0 files and official SafeTensors companion also
complete the prompted excerpt on both Metal ranks. With the reference draws,
all 248 codec IDs and all 14,120 PCM samples match single-device execution
bit for bit. Compared with NVIDIA's dense FP32 decode of the same encoded
artifact, all 32 prefill and cached agent and function rows per rank pass.
Maximum relative L2 is 0.004197, minimum cosine similarity is 0.999991,
and all top-five sets, argmax IDs and committed text decisions agree.
Both placements reproduce the same 238 of 248 NVIDIA codec IDs. Maximum
absolute PCM difference is 1.07×10⁻⁶ overall and 9.63×10⁻⁸ over the drain.

The same split GGUF Q4_0 and official companion run through the eight-frame
excerpt on two physical RTX PRO 6000 Blackwell Server Edition GPUs with MLX
CUDA and TCP Ring. Each process sees a different physical GPU. Both ranks
produce identical 14,120-sample PCM including the eight-sample drain. Against
the pinned NVIDIA FP32 reference, all 32 prefill and cached score rows per
rank pass, with maximum relative L2 0.004196, minimum cosine similarity
0.999991, and matching argmax and top-five sets. Each rank matches 238 of 248
codec IDs. Maximum absolute PCM difference is 1.07×10⁻⁶ overall and 9.62×10⁻⁸
over the drain.

The codec figures above use NVIDIA's default Transformers 4.56 SDPA character
encoder. SDPA drops the T5Gemma attention logit softcap. A replay of the exact
split Q4_0 weights with that softcap disabled reproduces the first live
reference character conditioning at 1.24×10⁻⁶ relative L2. With the configured
softcap of 50 applied, eager FP32 reproduces the native character conditioning
at 1.25×10⁻⁶ relative L2. The reference runner selects eager attention for the
character encoder before TTS prefill.

The facade encodes the prepared Aria subwords and mask before filling the TTS
cache. In the prompted split Q4_0 excerpt, the single-device MLX Metal run and
both Metal Ring ranks reproduce all 248 codec IDs from the pinned NVIDIA
EAR-TTS and codec CPU replay. Both sides use the same 40 sampling draws and
the release's PAD-feedback policy, with forced PAD silence disabled.
The three Metal placements produce identical 14,120-sample PCM. Maximum
absolute error against the independent output is 2.39×10⁻⁹ overall and
1.40×10⁻¹⁰ in the drain. Against the pinned NVIDIA backbone trace, the
maximum relative L2 across the 32 agent and function score rows is 0.004197,
minimum cosine is 0.999991, and all argmax and top-five sets agree. The
conditioned prefill result on physical CUDA ranks remains unverified.

With the same reference policy, the official F32 release also matches all
248 codec IDs on one Metal device and both Ring ranks. The three placements
produce identical PCM through drain. Maximum absolute error against the
independent CPU output is 2.49×10⁻⁹ overall and 3.30×10⁻¹² in the drain.

The following comparison runs both the original and the decoded encoded
artifacts through NVIDIA's FP32 implementation. It measures the change due to
checkpoint encoding with the same prompt and PCM input. The readout columns give
maximum absolute score differences, and the codec column counts identical IDs.

| Published layout | Prefill max, agent / function | Live max, agent / function | Matching codec IDs |
| --- | --- | --- | --- |
| Affine Q4/group64 | 4.7044 / 5.5551 | 10.4804 / 9.6045 | 241/248 |
| Affine Q8/group64 | 0.23553 / 0.24799 | 0.18723 / 0.18699 | 241/248 |
| Complete GGUF Q4_0 | 6.1098 / 6.3415 | 7.1538 / 8.1139 | 60/248 |
| Complete GGUF Q8_0 | 0.35770 / 0.36908 | 0.17868 / 0.17614 | 238/248 |
| Complete GGUF F16 | 0.0017392 / 0.0018332 | 0.0014470 / 0.0016065 | 248/248 |
| Split GGUF Q4_0 with official companion | 6.1098 / 6.3415 | 7.1539 / 8.1139 | 60/248 |

Both Q4_0 layouts change one agent prefill argmax relative to the original.
Their function prefill argmaxes and the live argmaxes for both heads all agree.
Both heads agree at every position for the other layouts.

Use the NVIDIA Speech checkout and local checkpoint and base-asset directories
at the revisions and SHA-256 digests in
[`sources.json`](../oi-kit-inference-evaluation/fixtures/voicechat/sources.json).
Use Linux x86-64, Python 3.12, FFmpeg and the CUDA 12.8 builds of PyTorch
2.10.0, TorchAudio 2.10.0 and TorchVision 0.25.0. Install the pinned
`Speech[tts,audio]` checkout before overriding Transformers to 4.56.0,
tokenizers to 0.22.0 and Lhotse to 1.32.2. The reference environment uses
TorchCodec 0.10.0, datasets 3.6.0, PyArrow 21.0.0, PEFT 0.17.1 and
Megatron Core 0.13.0. Install the Mamba 2.3.2.post1 and causal-conv1d
1.6.2.post1 CPython 3.12 wheels built for PyTorch 2.10, CUDA 12 and the C++11 ABI.
Export the reference with the pinned sample, score hooks, raw refinement
draws, and explicitly flushed codec output. The optional `--system-prompt`
argument also exports the complete raw prefill score rows.

```sh
python oi-kit-inference-evaluation/scripts/voicechat_streaming_reference.py \
  --speech-source /off-tree/Speech --checkpoint /off-tree/voicechat-official \
  --base-assets /off-tree/nemotron-base --output /off-tree/voicechat-reference.npz
```

For an encoded release, the dense reference decoder verifies each shard, maps
the complete checkpoint to canonical NeMo tensor identities and preserves the
values represented by the encoding. Prepare an off-tree directory with the
official config and RNNT tokenizer before writing its decoded weights.

```sh
python oi-kit-inference-evaluation/scripts/voicechat_dense_reference.py \
  --official /off-tree/voicechat-official --source /off-tree/voicechat-encoded \
  --layout affine8 --output /off-tree/voicechat-decoded/model.safetensors
```

Pass `--decoded-layout affine8 --decoded-checkpoint /off-tree/voicechat-decoded`
to the streaming reference. The decoder also accepts the pinned `affine4`,
`gguf-q4-0`, `gguf-q8-0` and `gguf-f16` complete layouts.
`gguf-split-q4-0` reads the four published GGUF component files and fills the
RNNT, codec encoder and two scalar padding tensors from the pinned official
SafeTensors companion. The independent decoder verifies each published file and
decodes all 1,632 canonical tensors. The MLX Metal facade processes the same split
files and official companion through eight prefill positions, eight live
frames and the eight-sample drain, producing 14,120 samples. The table above
records comparison with the pinned NVIDIA runner's dense FP32 execution.

For the facade run, extract the same mono 16 kHz PCM16 excerpt from the pinned
WAV with `ffmpeg -i sample_general.wav -af atrim=start_sample=29440:end_sample=39680
-c:a pcm_s16le voicechat-input.wav`. Set `system_prompt` to an empty string,
`seed` to 7, select resident F32 execution on
Metal, and use `--offline --no-playback --chunk-samples 1280 --tail-frames 0`.
Raw readout comparison uses diagnostic capture at the two projections before
selection. Compare the full score rows and committed codec IDs by frame and
align waveform samples by output offset. Checkpoint payloads, exported PCM and
score traces stay outside the tracked tree.
