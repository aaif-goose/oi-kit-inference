"""Supplementary cached continuation and free-generation comparisons for static FP8."""
import argparse
import json
from itertools import takewhile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from mistral3_reference import encoded_model
from reference_runner import run_sequence


# Fixed excerpt from doc/execution-control.md. Later edits to the document
# should not change the prompt or the held-out tokens.
SAMPLE = """# Execution control

## Prepared-chat output allowance

A positive `PreparedChatGenerationSettings.overrides.max_new_tokens` sets the
output ceiling. When omitted, the prepared-chat API honors the checkpoint's
`max_new_tokens`. If both are absent, autoregressive and self-speculative
requests use the loaded target's effective context minus the fully prepared
input's model positions. These positions include template tokens, media
expansion, and any prefix restored from the prompt cache. A full or oversized
prefix returns `GenerationError::NoOutputPositions` before generation.
A session with a known context must supply an exact position count for an
opaque prepared prompt. Explicit and checkpoint-supplied ceilings must fit
the remaining context. Token generation uses the same limit and caps an
"""


def inputs(checkpoint):
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    tokens = tokenizer.encode(SAMPLE, add_special_tokens=False).ids
    if len(tokens) < 159:
        raise ValueError("insufficient evaluation text")
    return [1, *tokens[:127]], tokens[127:159]


def perplexity(rows, continuation):
    # The prefill prediction scores the first continuation token. The last
    # cached prediction has no label and is excluded from cross entropy.
    loss = torch.nn.functional.cross_entropy(rows[:-1].double(), torch.tensor(continuation))
    return loss.exp().item()


def scores(trace):
    return torch.cat((trace["prefill.logits"], trace["decode.logits"]))


def probe_scores(trace, rows):
    logits = scores(trace)
    if (logits.shape != (rows, 131072) or not torch.isfinite(logits).all()
            or not torch.equal(logits.argmax(-1), trace["output.greedy_token_ids"].long())):
        raise ValueError("invalid probe scores or greedy predictions")
    return logits


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--probe", type=Path, help="directory with perf and optional long probe files")
    parser.add_argument("--generate", action="store_true", help="also generate 64 cached predictions")
    parser.add_argument("--stream-fp8", action="store_true", help="widen one static FP8 projection at a time")
    args = parser.parse_args()
    torch.set_num_threads(8)
    prompt, continuation = inputs(args.checkpoint)
    reference = args.directory / "continuation.safetensors"
    if not args.probe:
        args.directory.mkdir(parents=True, exist_ok=True)
        for name, ids in [("prompt", prompt), ("continuation", continuation)]:
            (args.directory / name).write_text(",".join(map(str, ids)))
        model = encoded_model(args.checkpoint, stream=args.stream_fp8).eval()
        run = run_sequence(torch, model, torch.device("cpu"), prompt, continuation,
                           True, require_cache_length=True)
        tensors = {"prefill.logits": run.prefill_logits, "decode.logits": run.decode_logits,
                   "prompt": torch.tensor(prompt), "continuation": torch.tensor(continuation)}
        if args.generate:
            cache, ids, generated = None, prompt, []
            for _ in range(65):
                result = model(input_ids=torch.tensor([ids]), past_key_values=cache, use_cache=True)
                cache = result.past_key_values
                ids = [result.logits[0, -1].argmax().item()]
                generated.extend(ids)
            tensors["greedy"] = torch.tensor(generated)
        save_file(tensors, reference)
        print("CPU continuation perplexity", perplexity(scores(tensors), continuation))
        return

    expected = load_file(reference)
    observed = load_file(args.probe / "perf.safetensors")
    if (expected["prompt"].tolist() != observed["input.token_ids"].tolist()
            or expected["continuation"].tolist() != observed["output.fed_token_ids"].tolist()
            or expected["prompt"].tolist() != prompt or expected["continuation"].tolist() != continuation):
        raise ValueError("benchmark token paths differ")
    a, b = probe_scores(observed, 33), scores(expected)
    if a.shape != b.shape or not torch.isfinite(b).all():
        raise ValueError("invalid continuation scores")
    metrics = dict(perplexity=perplexity(a, continuation), reference_perplexity=perplexity(b, continuation),
                   matched=int((a.argmax(-1) == b.argmax(-1)).sum()), rows=len(a),
                   worst_relative_l2=float(((a-b).norm(dim=-1) / b.norm(dim=-1)).max()))
    metrics["min_cosine"] = float(torch.nn.functional.cosine_similarity(a, b).min())
    metrics["min_top5_overlap"] = min(
        len(set(x) & set(y)) for x, y in zip(a.topk(5).indices.tolist(), b.topk(5).indices.tolist(), strict=True)
    )
    if args.generate:
        free = load_file(args.probe / "long.safetensors")
        actual = probe_scores(free, 65).argmax(-1).tolist()
        if (free["input.token_ids"].tolist() != prompt or expected["greedy"].shape != (65,)
                or actual[:-1] != free["output.fed_token_ids"].tolist()):
            raise ValueError("expected an uninterrupted greedy probe")
        pairs = zip(actual, expected["greedy"].tolist(), strict=True)
        metrics["common_greedy_prefix"] = sum(1 for _ in takewhile(lambda p: p[0] == p[1], pairs))
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
