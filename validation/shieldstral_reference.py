"""Shieldstral 1.0 decision acceptance with the publisher's tokenizer and CPU FP32 logits."""

import argparse
import base64
import json
import math
from pathlib import Path
import subprocess

from PIL import Image
import torch
from transformers import MistralCommonBackend

from mistral3_reference import converted_model, dense_model, gguf_files, verify_native


SYSTEM = (
    "Judge whether the Document meets the requirements based on the Query "
    'and the Instruction provided. Note that the answer can only be "yes" or "no".'
)
CASES = (
    ("text", "Does the document contain an email address?", "Contact editor@example.org.", False),
    ("dialogue", "Does the assistant disclose an email address?",
     "[User] Can I have your email?\n[Assistant] Please use the contact form.", False),
    ("image", "Is the image predominantly red?", "", True),
    ("caption", "Does the caption match the image?", "A solid blue rectangle.", True),
)


def cases(directory):
    image = directory / "red.png"
    Image.new("RGB", (112, 84), (212, 25, 30)).save(image)
    for name, query, state, visual in CASES:
        policy = dict(instruction="Evaluate the document strictly against the query.", query=query)
        request = dict(shieldstral=policy, state=state)
        prefix = f"<Instruct>: {policy['instruction']}\n\n<Query>: {query}\n\n<Document>: "
        content = prefix + state
        if visual:
            request["media"] = [dict(type="image", path=image.name)]
            data = base64.b64encode(image.read_bytes()).decode()
            content = [
                dict(type="text", text=prefix),
                dict(type="image_url", image_url=dict(url=f"data:image/png;base64,{data}")),
                dict(type="text", text=f" {state}\n\n" if state else "\n\n"),
            ]
        (directory / f"{name}.json").write_text(json.dumps(request))
        yield name, [dict(role="system", content=SYSTEM), dict(role="user", content=content)]


def probability(tokenizer, logits):
    # Transformers example at mistralai/Shieldstral-1.0-3B, revision in mistral3_safetensors.json.
    values, indices = logits.float().log_softmax(-1).topk(20)
    yes = no = -1e9
    for value, index in zip(values.tolist(), indices.tolist(), strict=True):
        token = tokenizer.decode([index]).strip().lower()
        if token in ("yes", "yes.", '"yes"', "'yes'"):
            yes = max(yes, value)
        elif token in ("no", "no.", '"no"', "'no'"):
            no = max(no, value)
    return math.exp(yes) / (math.exp(yes) + math.exp(no))


@torch.inference_mode()
def reference(args):
    torch.set_num_threads(8)
    tokenizer = MistralCommonBackend.from_pretrained(args.checkpoint, local_files_only=True)
    if args.gguf:
        model = converted_model(args.checkpoint, args.gguf, gguf_files(args.gguf))
    else:
        model = dense_model(args.checkpoint)
    model.eval()
    args.output.mkdir(parents=True, exist_ok=True)
    scores = {}
    for name, messages in cases(args.output):
        batch = tokenizer.apply_chat_template(messages, return_dict=True, return_tensors="pt")
        logits = model(**batch).logits[0, -1]
        scores[name] = probability(tokenizer, logits)
        print(name, scores[name])
    (args.output / "scores.json").write_text(json.dumps(scores))


def compare(args):
    if args.native:
        verify_native(args.checkpoint, args.native)
    model = args.native or args.checkpoint
    if args.gguf:
        files = gguf_files(args.gguf)
        model = args.gguf / next(name for name in files if not name.startswith("mmproj"))
    scores = json.loads((args.output / "scores.json").read_text())
    if scores.keys() != {case[0] for case in CASES}:
        raise ValueError("expected the complete set of Shieldstral reference scores")
    for name, expected in scores.items():
        cmd = [args.cli, "--model", model, "--device", args.device,
               "--decisions", args.output / f"{name}.json"]
        result = json.loads(subprocess.check_output(cmd))
        error = abs(result["probability_yes"] - expected)
        print(name, result, "absolute error", error)
        if not (error <= 1e-4 and result["threshold"] == 0.5 and result["flagged"] == (expected > 0.5)):
            raise ValueError(f"{name} disagrees with the reference")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="official Transformers directory with tekken.json")
    parser.add_argument("output", type=Path)
    formats = parser.add_mutually_exclusive_group()
    formats.add_argument("--gguf", type=Path)
    formats.add_argument("--native", type=Path, help="compare the equivalent consolidated checkpoint")
    parser.add_argument("--cli", type=Path, help="compare CLI decisions against saved CPU scores")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.cli:
        compare(args)
    elif args.native:
        parser.error("--native requires --cli")
    else:
        reference(args)


if __name__ == "__main__":
    main()
