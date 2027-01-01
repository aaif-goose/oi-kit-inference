# Speculative decoding and multi-token prediction

`oi-kit-inference` supports lossless speculative decoding with an external assistant,
embedded multi-token-prediction (MTP) heads, or a masked draft over a shared backbone. The target model always verifies proposals; accepted output has
the same target distribution as the corresponding non-speculative path.

The shared speculative transaction carries explicit proposal evidence.
`SpeculativeProposal::causal` retains a processed causal assistant distribution
for likelihood-ratio verification. `SpeculativeProposal::target_matching` retains
only a proposed token, with no invented causal draft probability. Target matching
samples each processed target row against the evolving accepted prefix, accepts
matching tokens and commits the first mismatch or full-acceptance bonus token.
It uses the target RNG independently of proposal randomness, updates adaptive
sampling and semantic constraints for each commitment, and uses the ordinary
transactional accepted-prefix cache retention and rejected-suffix rollback.
Loaded shared-backbone executions expose this policy through
`DecodingMode::SelfSpeculation`. External assistants and embedded MTP retain
likelihood-ratio verification with processed causal draft distributions.

Prepared executor requests carry `GenerationRequestConfig.decoding_mode`.
`SpeculativeDraft::Target` selects the loaded target without an external assistant. Its
prepared session handoff uses the same request table for causal sampling or
architecture-declared ordinary refinement. A target with a retained shared-backbone
draft also realizes self-speculation and all advertised mode handoffs. Refinement-only
targets do not need causal proposal-score admission; targets without that retained
draft reject self-speculation with `NoBackendDraftCapacity`.
Their shared request table also runs AR with zero proposals. Controlled sessions
and the request's optional `GenerationControlHandle` queue AR/speculation changes
at settled boundaries. A handoff appends its pending committed token once,
retains the causal next-token row and acknowledges the effective output position
before sampling resumes. Snapshots preserve this row and both mode states;
serial branches use independent mailboxes, including while inactive.

Likelihood-ratio verification requires causal conditional target probabilities.
Iterative block architectures such as DiffusionGemma report
`SpeculativeCapability::IncompatibleScores` and reject this verification with
`RequiresCausalConditionalScores` before proposal execution. Their tentative
canvases use the independent refinement schedule and draft-event contract.

Prepared chat, native tools, sampling penalties, stochastic acceptance,
cancellation, and semantic events use the same generation pipeline with or
without speculative decoding.

The shared public execution API uses `Speculative*` terminology. `Mtp*` is
reserved for architecture and checkpoint concepts that specifically represent
embedded prediction heads.

## Assistants

An external SafeTensors draft can be a checkpoint directory containing a
family-declared sidecar. The CLI resolves a cached repository ID to a snapshot.
Assistant admission uses the snapshot's model type and configuration to select
the sidecar and validate its required weights. For Inkling 2 Mini, `mtp_config`
declares the DSpark assistant, which uses `mtp.safetensors` and the publisher's
output weights. A missing declared member fails admission. Families register a weight file or a
nested assistant checkpoint in the architecture crate.

### Published draft layouts

| Family | Published layout and selection |
| --- | --- |
| Inkling 2 Mini | The publisher's `mtp.safetensors` is a DSpark assistant that borrows the target output weights. Select the publisher snapshot as the external draft. [Publisher files](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/ed40e7da625f594fc9c4990f5f66be24873c22d7) |
| Gemma 4 and Muse-Glimmer | Dedicated assistant repositories work by ID. Some MLX builds bundle the same assistant as a checkpoint under `mtp/`. Select the build as the draft. Admission checks the child model type, tensor schema and target compatibility. GGUF bundles also use the existing `mtp-` and `dflash-` filename conventions. [Gemma bundle](https://huggingface.co/moonbox-dev/gemma-4-E2B-it-MLX/tree/e79ffd2a351da525a6facbc20cb00bf5c9f884c9/8bit/mtp) · [Glimmer bundle](https://huggingface.co/moonbox-dev/Muse-Glimmer-30B-MLX/tree/51c6b2f0437b8aeecdaa0d78bfd6ff7bd9141240/8bit/mtp) |
| Original Inkling, Qwen3-Next and Qwen3.5-family hybrids (including 3.6/3.8 variants), Qwen3.8 Flash-Next, DeepSeek V3/R1 and V4, Nemotron-H | Select embedded prediction for checkpoints with admitted prediction weights. Original Inkling NVFP4 and Qwen3.6 MoE FP8 physically name a shard `mtp.safetensors`; each target's index already maps the prediction tensors to that file. [Inkling index](https://huggingface.co/thinkingmachines/Inkling-NVFP4/blob/42a75a99a40eb2ba1e0717db6357a0bf15205044/model.safetensors.index.json) · [Qwen index](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8/blob/c653bba46dfa06e9658dcc0b0dc87fe4685f14a2/model.safetensors.index.json) |
| Muse Glimmer 1.5 | Pair the target with the matching standalone DFlash2 assistant or the bundle’s `dflash-*.gguf`. The target supplies tokenization, raw embeddings and the vocabulary projection. See [Glimmer 1.5](muse-glimmer-15.md). |
| Muse Spark | Pass the released standalone DSpark or DFlash2 repository as the draft. [DSpark](https://huggingface.co/Inferact/Muse-Spark-Open-DSpark) · [DFlash2](https://huggingface.co/RadixArk/Muse-Spark-Open-DFlash2) |
| Nemotron-Labs-Diffusion | Shared-backbone speculation accepts a `DraftAdapterSource` naming the publisher snapshot or its `linear_spec_lora/` directory, with an independently supplied expected base identity. [Publisher adapter](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-3B/tree/0d51902da1f8869f83413ce642fab402fa5641e0/linear_spec_lora) |
| LFM2/2.5, Nemotron-H and DeepSeek V4 external heads | Liquid's LFM2.5 DSpark, NVIDIA's separate MTPv2 and split V4 DSpark GGUF require target-specific external execution support. These releases are outside the registered external layouts. [Liquid DSpark](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-DSpark) · [NVIDIA MTPv2](https://huggingface.co/nvidia/Nemotron-3-Super-120B-A12B-BF16-MTPv2) · [V4 GGUF conversion](https://huggingface.co/bartowski/DeepSeek-V4-Flash-0731-GGUF) |

The representative publisher trees for Llama/Mistral, Phi-4, Nanbeige, Qwen2/2.5,
Qwen3 dense/MoE and VL, GPT-OSS, Gemma 2, DiffusionGemma, K2 Horizon, Kimi
Linear, LFM3 text/VL/audio/Omni, d1, Moshi/PersonaPlex and VoiceChat supply no
additional identified bundled draft checkpoint. Some of these targets have
separately trained EAGLE or DFlash releases. Those require the corresponding
target feature and assistant execution contracts. [NVIDIA speculative modules](https://huggingface.co/collections/nvidia/speculative-decoding-modules)

An external assistant is loaded separately and validated against the target's
tokenizer, vocabulary, and model-specific interface. Gemma 4 assistant,
Muse-Glimmer DFlash, and the published Spark DSpark/DFlash2 artifacts use this path.
Prepared Gemma 4 and Muse targets report a `Declared` separate-checkpoint capability so
automatic execution-plan realization can prove compatibility and construct the
matching assistant. `Ready` is reserved for a speculative realization that is
executable without further pairing.

For embedded prediction, readiness is reported from the installed, typed
executor retained by the session. The ordinary target projection deliberately
has prediction depth zero, so its target-only configuration is not used as a
proxy for installed execution capability.

Muse assistants pair with retained tensor, pipeline and expert target placements
when the target's selected invocation contracts admit capture, verification and
static operations. Source placement and exact communication bounds are checked
before assistant payload acquisition. Pure TP DSpark can shard its body while
replicating its scoring heads; DFlash2 and other selected placements use complete
per-participant replicas with explicit memory accounting. Target families without
these coordinated invocation contracts retain replicated-only external pairing.

Spark assistants borrow the admitted target tokenizer. DFlash2's published `qwen3`
configuration identifies an assistant and is not an ordinary Qwen target. The
trained DSpark/DFlash2 blocks have seven/eight positions respectively; proposal
requests can select fewer tokens while the shared driver preserves the complete
trained invocation and mask identity. Both assistants use ordinary and controlled
sessions, including multimodal context, bounded parameter policies, snapshots,
restore, fork and transactional rejection. See [Spark validation scope](model-support.md#muse-spark-evidence-and-support-status)
for released target/assistant results and native coverage limits.

Embedded MTP is available for registered checkpoints with executable prediction
weights, including supported DeepSeek, Inkling, Nemotron-H, Qwen3-Next, and
Qwen3.5 variants. DeepSeek-V4 SafeTensors checkpoints support both ordinary
embedded MTP heads and fused DSpark draft blocks, including architecture-owned
draft-cache transactions in each live lane. A base `deepseek4` GGUF contains target weights only;
its metadata may describe omitted companion prediction weights but does not
advertise an embedded-draft capability. A direct load with the default
`DraftingLoadRequest::ArchitectureDefault` installs an admitted embedded head
of Qwen3.5/Qwen3-Next, DeepSeek-V3/R1, GLM-4.7-Flash, DeepSeek-V4, Inkling or
Nemotron-H only when the backend reports every speculative mechanism the head
requires; otherwise it prepares the target alone, as `Disabled` would. This
changes only direct default loads on backends that lack such a mechanism, for
example ROCm, which reports none. Qwen4 never installs its head by default.
`DraftingLoadRequest::Embedded` never falls back and reports a typed
speculative error on such a backend. Execution plans select drafting
explicitly. The usable proposal depth is capped by
the checkpoint's validated capability. For sequential MTP that capacity is the
number of prediction layers, except that a one-layer Qwen4 head reuses its layer for up
to three drafts. For a fused DSpark head it is
`dspark_block_size`, which is independent of the number of DSpark layers used
to compute the block. The DeepSeek V4 decoder computes the block projection
once. Before each choice the Markov head conditions that row on the
target anchor or the previous sampled proposal. Internal observations
distinguish the raw block from these per-token scores. An admitted
standalone GGUF draft contributes its own prediction geometry and
observations alongside the target.

Applications should query `speculative_capability` or run model inspection
instead of assuming support from a family name. A declaration admits planning;
it does not claim that assistant compatibility, placement, and construction
have already completed.

Target-capture contracts fix semantic paths, order, ownership, observation
identity, fixed tensor dimensions, and bounded request-sized dimensions before
loading. At execution, the prepared-input identity, exact tensor extents, and
target-cache generation close the per-lane identity before assistant proposal
work. Mismatched or stale captures fail transactionally.

### Committed target reads

External assistant preparation declares two independent lists in
`ExternalPredictionCaptureRequest`. Each activation tap identifies a layer and an
observation path. Each attention read identifies a publisher and its retained-only
query geometry. Either list may be empty. A reader with zero taps still requires
attention compatibility and the selected queue or device handoff. The target
binds its reads using the admitted decoder input length. During chunked prefill,
only the final span acquires the requested histories.

Gemma 4 pairs each query-only assistant layer with the target publisher for its
attention policy. Pairing checks the head geometry, visibility window and rotary
configuration. The retained plan records the distinct publishing layers in
consumer order. The target captures the final normalized decoder activation.
The assistant takes the hidden row at the accepted input boundary as its first
private hidden state.

Let `f` count inputs incorporated into the target. Each query in the block
uses rotary position `f` while the proposal hidden state advances. Full
attention exposes `[0, f)`. The assistant's local mask includes keys at
distance at most `w` from the last committed key. Its publisher retains
`[max(0, f-w-1), f)`. Target queries still see at most `w` keys including
the current token. The cache plan accounts for the extra retained key.
A bonus or replacement remains the next target input until verification consumes
it. After partial acceptance the target restores the pre-verification checkpoint
and replays the accepted inputs before publishing a new read. When the target
declares multiple prepared prefill spans, capture joins their hidden rows and
takes the publication from the last span. Gemma 4 submits each explicit
text-only part at its absolute offset. Inputs containing media use one
composite invocation to preserve cross-part visibility.

| Consumer | State and operation |
| --- | --- |
| Gemma 4 external assistant | Retains read-only post-rotary target K/V. Only target positions contribute to the softmax. Proposal hidden state and sampling are private. |
| Nemotron shared-backbone proposals and ordinary refinement, DiffusionGemma ordinary refinement | Borrow rank-local read-only cursors for one invocation. The masked block supplies transient K/V and one softmax spans both sets of keys. |
| Gemma target layers sharing attention inside a forward | Use the publishing layer's current operands and cache. They include the current submission while verification is tentative. |
| Muse conditioned assistants and Inkling 2 DSpark | Capture ordered features from specific layer invocations. The assistant projects those features and owns its conditioning state. |
| Independent causal drafting | Advances an independently writable draft cache and reconciles it with the verified prefix. |
| Embedded prediction | Owns mutable prediction state whose commit participates in the target transaction. |

On a single device with immutable resident K/V, Inkling 2 DSpark can commit a
partial verification directly. The target retains the accepted K/V and feature
rows and reconstructs each convolution history from the accepted input rows.
For sliding attention it preserves the older keys and values still visible at
the shorter frontier. Execution paths that cannot retain this state, including
tensor observation of verification logits or captured features, replay the
accepted inputs. Verbose CLI output includes `speculative_target_tokens`, which
counts target input positions evaluated across prefill, verification and replay.

For scoped refinement the architecture selects K/V slots in its prepared
`StateLayout`. Nemotron selects its decoder histories. DiffusionGemma selects
each independently stored context history. A layer that consumes an earlier
block's in-forward publication uses that publication. The model capability
`refinement_attention_publishers` reports global state-slot ordinals. Partition
selection intersects those slots with rank ownership and reindexes the local
view. Undeclared slots expose no cursor, even when they store identical K/V
geometry.

Target-only and independently drafted batches retain the target's declared
refinement policy in both native-score and host-score execution. Ordinary and
controlled sessions use the same masked invocation, private refinement randomness
and scoped read of committed history.

Resident readers in the same storage domain retain tensor views. A paged read retains the
publisher's sealed page mapping and aliases its immutable tail. The catalog
reserves the tail's payload allowance while that mapping is live. Attention scans
those blocks and the tail with one accumulator. A handoff between isolated
storage domains realizes the visible interval on the target and copies it once
per publisher per new proposal transaction. This includes separately opened
Candle Metal contexts on the same adapter. Snapshot retention charges the
backing, while copy accounting charges the independently copied hidden seed and
metadata. `SpeculativeStats::attention_read_traffic` reports materialized and
transferred K/V bytes, transport payload across all legs, and peak page, copy and
host workspaces. The session reports the peak explicit read workspace while submitting the lane's
prefill, proposal, refinement, verification or settlement, including discarded work.
An online scan charges its row maxima, masses and weighted-value vectors, including
the inputs, scaled terms and result of a merge. The separate value sweep accounts
for its live normalization state and product accumulation. These are tensor-workspace
bounds. Native fusion or buffer reuse can reduce physical allocation. A query cast
outside a fused kernel contributes its promoted bytes even when no block scan runs.
Kernel-private workspace is opaque. The synchronous reporting scope ends when the
scheduler action returns. Submitted native work keeps its separate completion owners. Planning binds each publisher's selected scalar type and backing.
Mixed F16, BF16 and F32 operands use F32 attention arithmetic. The assistant keeps
the promoted attention result through its output projection. Native readers widen K/V in
tiles of at most 32 positions when conversion is required. Paged realization reserves the
compacted sealed slices and packed result together. It releases staging after
both operands complete and retains admission for the result through its last
owner. The source workspace peak includes earlier seeds held by a live draft,
observation or recovery. A failed native settlement retains the range owners,
packed roots and their reservations until queue recovery or safe teardown. A transfer also holds an in-flight allowance through native copy
completion. Source backing forecasts include resident append capacity, the entire
intersecting page or tail, and the per-publisher catalog. Continuation forecasts use
each installed publisher's observed backing as a floor through its projected growth.
An older continuation record without those observations has an unknown upper bound.
Transfers use the visible row count. Only an
observer of the specific publisher requests dense operands. A replacement must
preserve their type and extent and applies to the assistant's private publication.

The native Ring conformance test compares each rank's raw refinement scores before
sampling against a single-rank run that concatenates retained and transient K/V
and evaluates dense attention. It checks the draft invocation separately from
ordinary diffusion and verification. Run it on loopback with:

```sh
cargo test -p oi-kit-inference --no-default-features --features mlx,tensor-capture,distributed --test native_execution_control pipeline_reads_rank_local_attention_during_refinement -- --ignored --nocapture
```

Embedded and external assistants use one neutral scheduling path. Architecture
composition constructs each `SpeculativeExecutor`; the selected backend binds
its generic caches, sampling state, queues, transfers, and completions, then
lends the paired executor through `SpeculativeGenerationVisitor`. The
facade-selected
`oi_kit_inference_runtime::SpeculativeScheduler` owns token or semantic publication,
request lifecycles, fair action selection, verification resolution, and final
statistics. Embedded heads do not maintain a second acceptance loop or a
parallel set of generation wrappers.

`PlannedModel` owns the loaded target, drafting resources and selected policy.
`session.generate(GenerationRequest { .. })` handles disabled, embedded and
external drafting with one result. Requests carry sampling, input, cancellation,
caller stops, an output mode and a committed-event callback; they never borrow a
drafter. `output.stats().drafting` contains scheduler diagnostics when that
executor runs, including zero-work cancellation. Target-only execution leaves it
absent. Backend failures retain their original sources in `BackendFailure`.

```rust,ignore
let mut session = LoadedModel::load_execution_plan(&factory, path, &plan, None)?;
let chat = session.model_mut().prepare_chat(chat_request)?;
let request = GenerationRequest {
    input: PreparedChatInput::rendered_prompt(&chat),
    output_mode: OutputMode::Semantic,
    settings: PreparedChatGenerationSettings::default(),
    caller_stop_sequences: &[],
    cancellation: Default::default(),
    control_handle: None,
    on_event: |event| publish(event),
};
let forecast = session.forecast_generation(&request, &Default::default());
let output = session.generate(request)?;
let drafting = output.stats().drafting.as_ref();
```

A backend implements `SpeculativeGenerationBackend` and lends typed execution
resources to the shared scheduler. `LoadedModel::into_session` supplies a
portable target-only owner without requiring that trait. Factory loads can use
`into_target_only()` to release drafting and retain that same portable interface.
Explicitly assembled
sources use `LoadedModel::drafting_session`; factories retain their complete
realization in the returned owner.

`OutputMode::Semantic` requires recognized executable semantic support.
`OutputMode::Text` requires `PreparedChat::text_generation_support()` and emits
literal `TextDelta` and `Finished` events. It honors checkpoint EOS and caller
stops and skips special tokens. Native tool declarations and required calls are
rejected; explicit thinking requires `allow_unparsed_reasoning`. Applications
can emulate tools using ordinary prompt text and their own output parser. The
low-level `generate_speculative_batch` API takes one explicit output mode for
its independently scheduled lanes.

`output.timing().time_to_first_token()` measures the first committed token,
even when Unicode buffering, a stop, or EOS prevents visible text. Cancellation
without a commitment returns `None`; batch timing includes queueing from the
batch call. The CLI chooses text output explicitly for unrecognized templates.

## Execution placement

Prepared-chat requests do not accept backend queues. The portable execution
plan selects target/draft placement before native queue construction. The
backend binds streams and devices to that selected topology and validates the
binding; it does not classify semantic placement by comparing streams after
loading. Tokenizer compatibility is proven by the facade before assistant
payload materialization. The selected modes are:

| Placement | Behavior |
| --- | --- |
| one target stream | target and assistant are ordered on one stream; no same-request lookahead overlap |
| two streams on one device | dependencies use completion events; arrays keep the same physical storage |
| streams on different devices | dependency boundaries synchronize before required arrays are copied |

Two streams on one GPU are an experiment, not an automatic optimization. The
target and assistant can contend for the same compute and memory bandwidth.
Compare the placement with lookahead disabled before adopting it.

The owner inherits proposal and lookahead controls from its execution plan.
Explicit request modes can use stricter bounds; initial requests and later mode
commands cannot expand those ceilings. `drafting_options()` exposes the retained
defaults for inspection. Forecasting and generation resolve the same defaults.
The ceilings remain attached to control state through snapshots and forks.

## Verification and cache state

The target cache contains tokens already used as target inputs. After a fully
accepted proposal block, the target may sample one bonus token from the next
distribution. That bonus is emitted but remains the leading uncached input for
the next target verification.

A draft block owns its ordered proposal tokens, the processed distribution used
for each token, and the exact assistant frontier. Rejection rolls back the
target's speculative suffix and discards the corresponding assistant branch,
sampler branch, semantic events, and statistics changes. Chunked target caches
may retain allocation capacity while reducing their logical length.

Target and draft random streams are independent. Draft substreams are addressed
by logical output position, so scheduler interleaving or discarded optional
work does not advance the randomness assigned to canonical output.

With fully resident Inkling 2 DSpark weights, a local drafting request can
prepare its vocabulary correction during target prefill when FP64 matrix
products use an independent executor. It submits groups of 4,096-row products
and finishes preparation before publishing the first token. The BF16
coefficients are reused for subsequent proposals and requests on that loaded
assistant. Bounded execution prepares the correction on first use through the
parameter residency policy.

## Cost-based fallback

For a single request using a conditioned assistant on one local queue, the
scheduler can compare elapsed execution time per committed token. With an output
limit of at least 64 tokens it tries five drafted rounds first. It excludes the
first round from timing to allow for lazy initialization. Next it runs ten
proposal-free target steps and uses the median of the last eight as its
baseline. If the measured draft cost per emitted token exceeds that baseline
by more than 20% even after omitting any one of the four timed rounds, the
scheduler falls back immediately. Otherwise it compares draft time per emitted
token over successive, nonoverlapping windows of 32 measured drafted rounds.
A window more than 3%
above baseline triggers another ten proposal-free steps to refresh the baseline.
If the next window also exceeds the refreshed baseline by more than 3%, the
scheduler disables proposals for the rest of the current decoding mode. A
recovering window clears the pending loss.

Calibration keeps the assistant conditioning state aligned with the committed
target cache so drafting can resume after the baseline measurement. After permanent
fallback, an uninterrupted lane with no command handle or explicit observer
decodes the committed suffix directly on the same target cache and releases
its conditioning state. The loaded assistant weights remain available for other
requests. Controlled and commandable lanes keep producing a seed so a later
mode change, snapshot or fork can resume drafting at the committed position.
Inkling 2 DSpark buffers up to seven single-token captures and projects them
together on the eighth step or before the next proposal.

Controlled advancement times scheduler work and excludes time
between calls. Multi-lane, split-queue and distributed requests retain their
configured proposal policy because a local clock cannot attribute their
overlapping or multi-participant work to one lane.

The verbose CLI and JSON telemetry report the emitted token count at fallback.
Use `--disable-speculative-adaptive-drafting` or set
`SpeculativeSchedulerOptions::adaptive_drafting` to false for fixed-width comparisons.

## Optimistic lookahead

When the target and external assistant use distinct eligible streams, the
scheduler can draft one continuation while target verification is in flight.
This optional branch is promoted only after full acceptance of its parent block
and exact prefix agreement.

If the target bonus equals the branch's first token, that token is consumed as
the bonus and the remaining token/distribution pairs can be reused. The branch
is then extended from its saved assistant frontier to restore the normal
proposal capacity. If the bonus differs, the entire optional branch is
discarded. A terminal bonus also discards the continuation.

Promotion requires:

- an assistant state that can be cloned and discarded independently; and
- draft sampling that is a pure function of logits, explicit history,
  immutable settings, and the supplied position-addressed PRNG state.

External Gemma assistants and the portable history-derived sampler satisfy
these rules. Embedded predictors whose commit advances target-owned state do
not use same-request optimistic lookahead. `PreparedChatGenerationSettings::strategy`
selects standard or Mirostat V2 sampling for ordinary and speculative prepared
chat, with either external or embedded drafting. Batches may mix strategies;
each lane retains its own sampler, penalties, seed, and adaptive state. Mirostat
updates once per committed token using its constrained target distribution,
including accepted proposals, replacements, and bonus tokens. Discarded draft
work does not advance durable adaptive state.

Mirostat does not support exact optimistic promotion, so its lanes skip optional
same-request lookahead even when lookahead is enabled. Ordinary drafting and
verification still run. Standard lanes in a mixed batch remain eligible for
lookahead. Single requests and every lane of a batch validate sampling settings
before backend prompt preparation or execution.

`SpeculativeSchedulerOptions::with_lookahead(false)` disables only the optional
branch; the same drafting, verification, acceptance, cache commit, callback,
and statistics pipeline remains in use. This is the reference setting for
output equivalence and performance comparisons.

By default, per-request lookahead can disable itself after enough resolved
branches when no proposals are reused or discarded proposals outnumber reused
proposals. This adaptive decision changes optional work only, not output.

## Constraints and tools

Each request owns its constraint sampler, tokenizer decoder, protocol parser,
stop matcher, callback, caches, and random roots. Draft and target logits are
masked at their exact logical histories. Drafting stops before a proposal would
cross a grammar-complete boundary.

Target resolution advances a transaction-local copy of constraint and semantic
state. Events become visible only when the matching target cache boundary
commits. Rejection, mismatch, cancellation, or terminal output drops every
remaining branch event.

## Diagnostics

Speculative decoding reports proposal and acceptance counts plus optional work
that was drafted, consumed as a target bonus, reused, or discarded. It also
reports bonus matches/mismatches, adaptive disablement, and time spent drafting
or waiting for verification.

These timings are diagnostic. In particular, time inside the in-flight
verification interval can include host scheduling of assistant work and should
not be interpreted as target kernel time.


## Inspector and controlled sessions

`session.with_controlled(request, options, drive)` lends explicit advancement
with the same request, policy resolution and result as `generate`. The worker
can call `control.step()` or `control.run()` without choosing a drafting path.
A `GenerationStep` retains ordinary records or speculative proposal/verification
evidence. Inspectors borrow `control.speculative()` for proposal-aware snapshots,
interventions and canonical-boundary forecasts, or `control.ordinary()` for the
ordinary typed controller. Returning early cancels and settles unfinished work.
See [execution control](execution-control.md#controlled-speculative-generation).

Controlled sessions also support serial `fork`/`exchange` at exact canonical
boundaries, prospective token forcing and temperature/reseed changes. Target and
draft logits can have separate admitted tensor interventions; their evidence includes
rejected proposals. All paths retain the shared scheduler and acceptance algorithm.
See [controlled speculation](execution-control.md#controlled-speculative-generation)
for scope-wide accounting, supported hooks and snapshot requirements, and the
[Inspector workflow](lm-inspector-execution-control.md#speculative-forks-and-prospective-interventions)
for branch journal reconciliation.

Proposal advancement uses `SpeculativeProposalStep::CausalLogits` or
`TargetMatchingToken`. Separate autoregressive assistants and embedded heads
return causal logits. A masked source returns its selected candidate; the shared
driver attaches target-matching evidence without resampling it. A masked candidate
that conflicts with the active token filter ends the draft block. If verification
reaches that position, it rejects the candidate and commits the target's choice.
EOS and grammar prefix completion also end proposal collection.
Target processing and constraints advance only against the accepted canonical
prefix during verification. The same transaction retains or rolls back cache
state before publishing either source's accepted output.

The portable shared-backbone executor uses one ordinary model and one canonical
cache. In a masked call the architecture receives only an invocation-scoped
projection. The cache owner retains each cursor until the call returns. Scoped
clones can neither append to the target nor resolve against another invocation.
Its masked source seeds the last committed token that still awaits cache
append, over the retained causal prefix. That seed is excluded from proposals and
included once in verification inputs. Full-attention caches transactionally
truncate rejected K/V; other state mechanisms replay accepted inputs in isolation. Proposal randomness belongs to the request
seed and survives controlled snapshots and restores independently of target draws.
Draft blocks retain their complete admitted geometry when the remaining output
budget shortens proposal collection. The shared physical generation driver uses
this executor and the same controller, sampler, target RNG and commitment hook
as AR. Mode changes wait until verification settles. Native verification observes
the configured completion deadline and quarantines still-live work on timeout;
unsupported cancellation dispositions are rejected before execution.

The MLX shared source uses a single queue and has no eligible optimistic branch.
Lookahead is an optional scheduler optimization; its configured capacities remain
upper bounds. Verification capture records the complete causal transaction at its
physical sequence extent. Individual accepted decisions consume retained causal
rows without repeating that forward or charging another capture invocation.
Snapshots retain the verification evidence, independent proposal RNG, accepted
cursor and canonical cache; restore and fork preserve consumed capture/copy credits.

Prepared requests, forecasts and batch lanes select their initial mode through
`PreparedChatGenerationSettings.decoding_mode`. Absence selects AR. Explicit
`DecodingMode::SelfSpeculation` carries the neutral, validated `SpeculationOptions`;
there is no separate request-level speculation configuration. A retained source
also accepts an initial diffusion mode when its target declares refinement.
Batch lanes agree on one scheduler contract while retaining individual proposal
limits and sampling state. External and embedded sources reject masked refinement
and draft-only adapter options. Their causal proposal probabilities retain
likelihood-ratio verification; shared masked proposals use target matching.

Shared-backbone forecasts retain complete trained canvas geometry independently
of the proposal or output allowance. Proposal workspace evaluates all canvas rows
and prefix-plus-block attention; canonical cache residency excludes transient
block K/V. Verification accounts for proposal overshoot, rollback checkpoints and
configured lookahead copies. Full canvas distribution storage and optional
low-rank activation work remain charged when the output allowance is shortened.
Base and adapter parameters belong to one target catalog and are charged there
once per actual topology replica. Sampling and graph overlap bounds retain their
labeled calibration rather than claiming measured allocator peaks.

Independent causal assistants compose ordinary target refinement through
`TargetRefinement`. Their proposal and verification policy remains causal even
when the target supports masked diffusion. The prepared input supplies a separate
refinement stream; the request seed retains the aligned assistant prefix and paused numerical
state. Each refinement invocation borrows the current target prefix. Refinement advances
one numerical invocation at a time, and causal settlement after finalization
advances both caches before a mode acknowledgement. Model parameters remain with
the existing target and assistant owners.
