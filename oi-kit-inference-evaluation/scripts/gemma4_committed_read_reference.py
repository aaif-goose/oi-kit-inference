"""Dense scalar reference for the two-policy F32 Gemma committed-read fixture."""

import json
import math
from pathlib import Path
import struct
import sys


class Weights:
    def __init__(self, path):
        data = (Path(path) / "model.safetensors").read_bytes()
        (size,) = struct.unpack_from("<Q", data)
        self.tensors = {}
        for name, info in json.loads(data[8:8 + size]).items():
            assert info["dtype"] == "F32"
            shape = info["shape"]
            values = struct.unpack_from(
                f"<{math.prod(shape)}f", data, 8 + size + info["data_offsets"][0]
            )
            if len(shape) == 2:
                values = [values[i:i + shape[1]] for i in range(0, len(values), shape[1])]
            self.tensors[name.removeprefix("model.language_model.").removeprefix("model.")] = values

    def linear(self, name, x):
        return [dot(row, x) for row in self.tensors[name + ".weight"]]

    def norm(self, name, x):
        return [a * b for a, b in zip(self.tensors[name + ".weight"], rms(x, 1e-5), strict=True)]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def rms(x, eps):
    scale = 1 / math.sqrt(dot(x, x) / len(x) + eps)
    return [v * scale for v in x]


def rotate(x, pos, full):
    half = len(x) // 2
    base = 1_000_000 if full else 10_000
    pairs = half // 4 if full else half
    angles = [pos / base ** (i / half) if i < pairs else 0 for i in range(half)]
    return ([a * math.cos(t) - b * math.sin(t) for a, b, t in zip(x, x[half:], angles)]
            + [a * math.sin(t) + b * math.cos(t) for a, b, t in zip(x, x[half:], angles)])


def block(weights, layer, hidden, history, pos, publish, *, draft=False):
    root = f"layers.{layer}."
    attn = root + "self_attn."
    x = weights.norm(root + "input_layernorm", hidden)

    def heads(projection):
        flat = weights.linear(attn + projection + "_proj", x)
        return [flat[i:i + 8] for i in range(0, len(flat), 8)]

    def rotated(projection):
        return [rotate(weights.norm(attn + projection + "_norm", h), pos, layer % 2) for h in heads(projection)]

    if publish:
        history.append((rotated("k"), [rms(h, 1e-5) for h in heads("v")]))
    # The target window counts the current key. An assistant query uses
    # the last committed key and up to five preceding keys.
    visible = history if layer % 2 else history[-6 if draft else -5:]
    channels = []
    for head, q in enumerate(rotated("q")):
        scores = [dot(q, k[head // 2]) for k, _ in visible]
        maximum = max(scores)
        probabilities = [math.exp(s - maximum) for s in scores]
        total = sum(probabilities)
        values = [v[head // 2] for _, v in visible]
        channels.extend(dot(probabilities, column) / total for column in zip(*values))
    write = weights.norm(root + "post_attention_layernorm", weights.linear(attn + "o_proj", channels))
    hidden = [a + b for a, b in zip(hidden, write)]
    x = weights.norm(root + "pre_feedforward_layernorm", hidden)
    gate = weights.linear(root + "mlp.gate_proj", x)
    up = weights.linear(root + "mlp.up_proj", x)
    units = [a * 0.5 * (1 + math.tanh(math.sqrt(2 / math.pi) * (a + 0.044715 * a**3))) * b for a, b in zip(gate, up)]
    write = weights.norm(root + "post_feedforward_layernorm", weights.linear(root + "mlp.down_proj", units))
    scalar, = weights.tensors[root + "layer_scalar"]
    return [(a + b) * scalar for a, b in zip(hidden, write)]


def embedding(weights, token):
    row = weights.tensors["embed_tokens.weight"][token]
    return [math.sqrt(len(row)) * x for x in row]


def replay(target, inputs):
    history = [[], []]
    for pos, token in enumerate(inputs):
        hidden = embedding(target, token)
        for layer in range(4):
            hidden = block(target, layer, hidden, history[layer % 2], pos, layer < 2)
    return history, hidden


def proposal(target, draft, inputs, predecessors, zero_sliding_values=False):
    history, hidden = replay(target, inputs)
    hidden = target.norm("norm", hidden)
    if zero_sliding_values:
        history[0] = [(k, [[0.] * len(h) for h in values]) for k, values in history[0]]
    rows = []
    for token in predecessors:
        x = draft.linear("pre_projection", embedding(target, token) + hidden)
        for layer in range(2):
            x = block(draft, layer, x, history[layer], len(inputs), False, draft=True)
        x = draft.norm("norm", x)
        rows.append(draft.linear("lm_head", x))
        hidden = draft.linear("post_projection", x)
    return rows


def distance(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def compare(target, draft, data):
    prompt = data["prompt"]
    draft_errors, target_errors, off_by_one = [], [], []
    rejected_suffix, suffix_separation = None, []
    optimistic = 0
    proposal_rows = {}
    variates = iter(data["draws"])
    sampled = []

    def probabilities(scores):
        choices = sorted((i for i in range(len(scores)) if i not in (61, 62)),
                         key=scores.__getitem__, reverse=True)[:8]
        probs = [0.] * len(scores)
        for i in choices:
            probs[i] = math.exp((scores[i] - scores[choices[0]]) / data["temperature"])
        total = sum(probs)
        return [v / total for v in probs]

    def categorical(probs):
        unit = next(variates)
        threshold = unit * sum(probs)
        cumulative = 0.
        for i, p in enumerate(probs):
            cumulative += p
            if cumulative > threshold:
                return i
        raise AssertionError("invalid categorical mass")

    def draft_at(inputs, predecessors):
        return proposal(target, draft, inputs, predecessors, data["zero_sliding_values"])


    def compare_rows(observed, expected, start):
        for row in observed:
            index = row["position"] - start
            assert 0 <= index < len(expected)
            error = distance(expected[index], row["scores"])
            assert error < 1e-4, (row["role"], row["position"], error)
            (draft_errors if row["role"] == "draft" else target_errors).append(error)

    def choose(scores):
        return max((i for i in range(len(scores)) if i not in (61, 62)), key=scores.__getitem__)

    def ordinary(inputs):
        _, hidden = replay(target, inputs)
        head = "lm_head" if "lm_head.weight" in target.tensors else "embed_tokens"
        return target.linear(head, target.norm("norm", hidden))

    if not data["greedy"]:
        sampled.append(categorical(probabilities(ordinary(prompt))))

    for step in data["steps"]:
        ids, block_view = step["ids"], step["drafted"]
        draft_rows = [r for r in step["rows"] if r["role"] == "draft"]
        if draft_rows:
            assert block_view
            if block_view["assumed_prefix"] is None:
                # The final emitted token is the input for the *next* target call.
                incorporated = prompt + ids[:-1]
                predecessor = ids[-1]
                start = len(ids)
                draft_ids = block_view["token_ids"]
            else:
                # Optimistic work continues the private hidden state with the same K/V.
                assumed = block_view["assumed_prefix"]
                assert assumed[:len(ids)] == ids and len(ids) == start
                draft_ids = assumed[start:] + block_view["token_ids"]
                optimistic += len(draft_rows)
            expected = draft_at(incorporated, [predecessor] + draft_ids[:-1])
            compare_rows(draft_rows, expected, start)
            for n, scores in enumerate(expected):
                proposal_rows[tuple(ids[:start] + draft_ids[:n+1])] = scores
            if data["greedy"]:
                for row in draft_rows:
                    offset = row["position"] - block_view["position"]
                    assert choose(expected[row["position"] - start]) == block_view["token_ids"][offset]
            if block_view["assumed_prefix"] is None:
                if data["zero_sliding_values"]:
                    original = proposal(target, draft, incorporated, [predecessor])
                    assert distance(original[0], expected[0]) > 1e-3
                wrong = draft_at(incorporated + [predecessor], [predecessor])
                off_by_one.append(distance(expected[0], wrong[0]))
                if rejected_suffix is not None:
                    wrong = draft_at(rejected_suffix, [predecessor])
                    delta = distance(expected[0], wrong[0])
                    assert delta > 1e-4, (incorporated, rejected_suffix, delta)
                    suffix_separation.append(delta)
                    rejected_suffix = None
        verification = step["verification"]
        if verification:
            pos = verification["proposals"]["position"]
            proposals = verification["proposals"]["token_ids"]
            if "rejected" in verification["dispositions"]:
                rejected_suffix = prompt + ids[:pos] + proposals
            # The verifier can have evaluated rejected inputs as one physical block.
            for row in step["rows"]:
                if row["role"] == "target":
                    n = row["position"] - pos
                    assert 0 <= n <= len(proposals)
                    expected = ordinary(prompt + ids[:pos] + proposals[:n])
                    compare_rows([row], [expected], row["position"])

            if data["greedy"]:
                dispositions = []
                replaced = False
                for n, token in enumerate(proposals):
                    if replaced or pos + n >= len(ids):
                        dispositions.append("discarded")
                    elif choose(ordinary(prompt + ids[:pos] + proposals[:n])) == token:
                        dispositions.append("accepted")
                    else:
                        replaced = True
                        dispositions.append("rejected")
                assert verification["dispositions"] == dispositions
            else:
                assert sampled == ids[:pos], (sampled, ids[:pos])
                dispositions = []
                replaced = False
                for n, token in enumerate(proposals):
                    if replaced or len(sampled) >= len(ids):
                        dispositions.append("discarded")
                        continue
                    target_probs = probabilities(ordinary(prompt + sampled))
                    draft_probs = probabilities(proposal_rows[tuple(sampled + [token])])
                    unit = next(variates)
                    if unit < min(1., target_probs[token] / draft_probs[token]):
                        sampled.append(token)
                        dispositions.append("accepted")
                    else:
                        residual = [max(0., t-d) for t,d in zip(target_probs,draft_probs)]
                        sampled.append(categorical(residual))
                        dispositions.append("rejected")
                        replaced = True
                if len(sampled) < len(ids):
                    sampled.append(categorical(probabilities(ordinary(prompt + sampled))))
                assert dispositions == verification["dispositions"], (dispositions, verification)
                assert sampled == ids, (sampled, ids)
    if not data["greedy"]:
        assert sampled == data["steps"][-1]["ids"]
        print(f"independent likelihood-ratio decisions and committed output {sampled}")
    if data["greedy"]:
        actual = data["steps"][-1]["ids"]
        output = []
        for _ in actual:
            output.append(choose(ordinary(prompt + output)))
        assert output == actual
        print(f"independent greedy committed output {output}")

    assert draft_errors and target_errors and min(off_by_one) > 1e-4
    if suffix_separation:
        print(f"physical rejected suffix changes next draft scores by at least {min(suffix_separation):.7g}")
    if data["siblings"]:
        assert suffix_separation
        rows = []
        branches = [step["ids"] for step in data["siblings"]]
        assert len(branches[0]) == len(branches[1]) and branches[0][:-1] != branches[1][:-1]
        assert branches[0][-1] == branches[1][-1]
        for step in data["siblings"]:
            ids = step["ids"]
            expected = draft_at(prompt + ids[:-1], [ids[-1]] + step["drafted"]["token_ids"][:-1])
            compare_rows(step["rows"], expected, len(ids))
            rows.append(expected[0])
        delta = distance(*rows)
        assert delta > 1e-3, delta
        print(f"same-length siblings, same pending input, score separation {delta:.7g}")
    print(f"independent replay: {len(draft_errors)} draft rows (including {optimistic} optimistic), "
          f"{len(target_errors)} verifier rows, max errors {max(draft_errors):.7g}/{max(target_errors):.7g}, "
          f"smallest wrong-frontier score separation {min(off_by_one):.7g}")


if __name__ == "__main__":
    compare(*map(Weights, sys.argv[1:]), json.load(sys.stdin))
