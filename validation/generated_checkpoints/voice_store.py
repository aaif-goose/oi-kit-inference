"""Lazy FP32 views of the complete and split VoiceChat checkpoint releases."""

import json
import sys
from pathlib import Path

import gguf
import numpy as np
import publisher_weights as bindings
import torch
from safetensors import safe_open

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE / "oi-kit-inference-evaluation/scripts"))
import voicechat_split_gguf as split
from gguf_fp32_reference import decode_fp32


def decoded(tensor):
    if tensor.tensor_type in {gguf.GGMLQuantizationType.I32, gguf.GGMLQuantizationType.I64}:
        return torch.from_numpy(tensor.data.astype(np.int64))
    shape = tuple(reversed(tensor.shape.tolist()))
    if tensor.n_elements < (16 << 20) or len(shape) != 2:
        return torch.from_numpy(decode_fp32(tensor))
    # Decode the wide vocabulary heads by row, bounding the temporary
    # arrays used by the independent GGML block decoder.
    value = torch.empty(shape, dtype=torch.float32)
    for start in range(0, shape[0], 1024):
        data = tensor.data[start : start + 1024]
        part = tensor._replace(data=data, shape=np.array([shape[1], len(data)]))
        value[start : start + len(data)].copy_(torch.from_numpy(decode_fp32(part)))
    return value


def affine(weights, key, spec):
    bits, group = spec["bits"], spec["group_size"]
    base = key.removesuffix(".weight")
    scales, biases = weights[base + ".scales"], weights[base + ".biases"]
    packed = weights[key]
    if bits not in (4, 8) or group != 64 or scales.shape != biases.shape or packed.dtype != torch.uint32:
        raise ValueError(f"{key}: wrong VoiceChat affine encoding")
    rows, groups = scales.shape
    if tuple(packed.shape) != (rows, groups * group * bits // 32):
        raise ValueError(f"{key}: wrong VoiceChat affine geometry")
    value = torch.empty(rows, groups * group)
    for start in range(0, rows, 1024):
        raw = packed[start : start + 1024].view(torch.uint8)
        codes = raw if bits == 8 else torch.stack((raw & 15, raw >> 4), -1)
        part = codes.reshape(-1, groups, group).float()
        part.mul_(scales[start : start + 1024, :, None].float()).add_(
            biases[start : start + 1024, :, None].float()
        )
        value[start : start + 1024].copy_(part.flatten(1))
    return value


class Store:
    def __init__(self, path, config, publisher):
        header = WORKSPACE / "oi-kit-inference-architectures/tests/fixtures/voicechat/official-header.json"
        self.shapes = {
            k: tuple(v["shape"]) for k, v in json.loads(header.read_text()).items() if k != "__metadata__"
        }
        self.quant = config.get("quantization", {})
        self.gguf = {}
        self.tables = {}
        if not (path / "voicechat.gguf").exists():
            _, self.safe = publisher.safetensors(path, index_only=True)
            companions = {k for k in self.safe if k.endswith((".scales", ".biases"))}
            expected = {
                k.removesuffix(".weight") + suffix
                for k in self.shapes
                if k.removesuffix(".weight") in self.quant
                for suffix in (".scales", ".biases")
            }
            if self.safe.keys() - companions != self.shapes.keys() or companions != expected:
                raise ValueError("unexpected VoiceChat SafeTensors keys")
            return
        split_layout = (path / "backbone.gguf").is_file()
        for tensor in gguf.GGUFReader(str(path / "voicechat.gguf")).tensors:
            if not split_layout or split.from_dense_companion(tensor.name):
                self.gguf[tensor.name] = (tensor, None, path / "voicechat.gguf")
        if split_layout:
            for file, convert in (
                ("perception", split.perception),
                ("function", split.function_head),
                ("backbone", split.backbone),
                ("tts", split.tts),
            ):
                for tensor in gguf.GGUFReader(str(path / (file + ".gguf"))).tensors:
                    if tensor.name in split.SUBWORD_TABLES:
                        self.tables[tensor.name] = decoded(tensor)
                        continue
                    key, change = convert(tensor.name)
                    if key in self.gguf:
                        raise ValueError(f"duplicate VoiceChat key {key}")
                    self.gguf[key] = (tensor, change, path / (file + ".gguf"))
            if set(self.tables) != split.SUBWORD_TABLES:
                raise ValueError("missing VoiceChat character tables")
        if self.gguf.keys() != self.shapes.keys():
            raise ValueError(f"wrong VoiceChat GGUF keys {self.gguf.keys() ^ self.shapes.keys()}")

    def read(self, keys):
        """Read only the tensors for one component or layer, even on an unsharded file."""
        keys = tuple(keys)
        raw = {}
        if not self.gguf:
            required = set(keys)
            for key in keys:
                base = key.removesuffix(".weight")
                if base in self.quant:
                    required.update([base + ".scales", base + ".biases"])
            for path in {self.safe[key] for key in required}:
                with safe_open(path, framework="pt", device="cpu", backend="pread") as source:
                    for key in required:
                        if self.safe[key] == path:
                            raw[key] = source.get_tensor(key)
        return {key: self.get(key, raw) for key in keys}

    def get(self, key, raw):
        if self.gguf:
            tensor, transform, path = self.gguf[key]
            # ReaderTensor.data shares the entire file mapping. Map the exact
            # tensor separately so its pages are released after dequantization.
            data = np.memmap(
                path, mode="r", offset=tensor.data_offset, dtype=tensor.data.dtype, shape=tensor.data.shape
            )
            value = decoded(tensor._replace(data=data)).reshape(self.shapes[key])
            if transform == "unit-offset":
                value = value - 1
            elif transform == "log-negative":
                if not (value < 0).all():
                    raise ValueError("expected strictly negative SSM decay")
                value = (-value).log()
            elif transform is not None:
                raise ValueError(transform)
        else:
            spec = self.quant.get(key.removesuffix(".weight"))
            value = affine(raw, key, spec) if spec else raw[key]
        if tuple(value.shape) != self.shapes[key]:
            raise ValueError(f"{key}: mismatched VoiceChat dimensions")
        if value.dtype == torch.int64:
            return value
        if not value.is_floating_point():
            raise ValueError(f"unsupported VoiceChat storage {key}")
        return value.float()

    def component(self, kind):
        if kind == "frontend-rnnt":
            encoder = self.read(k for k in self.shapes if k.startswith("stt_model.perception.encoder."))
            return self.component("frontend") | encoder | self.component("rnnt")
        if kind == "codec-control":
            return self.component("codec") | self.read(
                ("tts_model._control_codes", "tts_model.codec_silence_tokens")
            )
        prefixes = {
            "frontend": ("stt_model.perception.preprocessor.",),
            "speech": ("stt_model.perception.encoder.", "stt_model.perception.proj."),
            "rnnt": ("stt_model.rnnt_joint.", "stt_model.rnnt_decoder."),
            "function": ("stt_model.function_head.",),
            "tts": ("tts_model.tts_model.", "tts_model.audio_prompt_latents."),
            "codec-encode": ("tts_model.audio_codec.",),
            "codec": ("tts_model.audio_codec.decoder.", "tts_model.audio_codec.prvq."),
        }[kind]
        return self.read(key for key in self.shapes if key.startswith(prefixes))


def backbone(publisher, config, store, request):
    """Run the entire Nemotron-H forward, retaining one dense block at a time."""
    from transformers import NemotronHConfig, NemotronHForCausalLM

    cfg = NemotronHConfig(**config)
    with torch.device("meta"):
        model = NemotronHForCausalLM._from_config(cfg, attn_implementation="eager")
    model.eval()
    seen, bound = set(), set()

    def attach(module, prefix):
        def load(active, _):
            names = tuple(active.state_dict())
            block = store.read(prefix + k for k in names)
            weights = {k: block[prefix + k] for k in names}
            if not all(v.dtype == torch.float32 and v.device.type == "cpu" for v in weights.values()):
                raise ValueError(f"{prefix}: expected CPU FP32 weights")
            bindings.load(active, weights, assign=True)
            bound.update(prefix + k for k in names)

        def release(active, args, output):
            active.to_empty(device="meta")

        seen.update(prefix + k for k in module.state_dict())
        module.register_forward_pre_hook(load)
        module.register_forward_hook(release)

    attach(model.model.embeddings, "stt_model.embed_tokens.")
    for i, block in enumerate(model.model.layers):
        attach(block, f"stt_model.llm.layers.{i}.")
    attach(model.model.norm_f, "stt_model.llm.norm_f.")
    attach(model.lm_head, "stt_model.lm_head.")
    expected = {
        k
        for k in store.shapes
        if k.startswith(("stt_model.embed_tokens.", "stt_model.llm.", "stt_model.lm_head."))
    }
    if expected != seen:
        raise ValueError(f"VoiceChat backbone inventory differs {expected ^ seen}")
    run = publisher.run_sequence(
        torch,
        model,
        torch.device("cpu"),
        request["prompt"],
        request["continuation"],
        capture=True,
        require_cache_length=True,
        capture_all_prefill="prefill_positions" in request,
    )
    if bound != expected:
        raise ValueError(f"unexecuted VoiceChat parameters {expected - bound}")
    return torch.cat((run.prefill_logits, run.decode_logits)).tolist()
