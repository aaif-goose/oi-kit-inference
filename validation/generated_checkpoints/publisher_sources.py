"""Stage pinned publisher modules outside the checkout, then verify before import."""

import __future__

import ast
import hashlib
import json
import platform
import sys
import time
import types
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen


class MissingReference(Exception):
    """No independent publisher route exists for this observation."""


SOURCES = {
    "nanbeige": (
        "Nanbeige/Nanbeige4.2-3B",
        "0e137298720f7241e83b8aabecc4263dcc7d84b3",
        "Nanbeige",
        {
            "configuration_nanbeige": "b9a68ef0f8e477638c3eac979904ac2ab5d210f654bafd52e12f7cbbd030a743",
            "modeling_nanbeige": "eab3554c228491b99ff518d6a27b3d3cc5320d541966be369069bd1c5f545fcf",
        },
    ),
    "k2_horizon": (
        "IFM/K2-Horizon-7B",
        "14985b2765262fc7850476f71a7d0ab08e86af69",
        "K2Horizon",
        {
            "configuration_k2_horizon": "5c2f993c1053d9462ebea6dea416c897fddfbb4a5edd904e486936b20d4badc5",
            "modeling_k2_horizon": "fb09e010956bd51cfa7d4055b4381cff34c9e06164066b49e3546f38b2e6242f",
        },
    ),
    "nemotron_labs_diffusion": (
        "nvidia/Nemotron-Labs-Diffusion-3B",
        "0d51902da1f8869f83413ce642fab402fa5641e0",
        "NemotronLabsDiffusion",
        {
            "configuration_nemotron_labs_diffusion": "2b18216e1b4e0d89b728c1c871744088a28004564f99009809294b39ec677b57",
            "modeling_ministral": "021afd8a72e23c5bf3a309f9dc5f0a7771db2424c148be5ce2a2737bf4cb7d65",
            "modeling_nemotron_labs_diffusion": "29d73c5709e90e3be3c7e537edb61a84fbb3dc1c286b1eaed42d899a3a4e4760",
        },
    ),
}

FILES = {
    "feature_extraction_lfm3_audio.py": (
        "https://huggingface.co/LiquidAI/LFM3-Audio-2B/resolve/"
        "2d6c1f99c129b3ef07a8d168bc0ff08e2bdb93f1/feature_extraction_lfm3_audio.py",
        "494061ef2db58af5fe3d4964afd36e334225b7ca8db546e740272da38841f70d",
    ),
    "preprocessor_config.json": (
        "https://huggingface.co/LiquidAI/LFM3-Audio-2B/resolve/"
        "2d6c1f99c129b3ef07a8d168bc0ff08e2bdb93f1/preprocessor_config.json",
        "6c991f650c2ec718ffe752c78ac2af66b2085b05b25bff3b8fef57310cc100ee",
    ),
    "deepseek_mtp.py": (
        "https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/resolve/"
        "60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py",
        "ce962f1face79d4f633d36436576214057a7e11443c9789935e1deb5c6cd1d71",
    ),
    "deepseek_dspark.py": (
        "https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-DSpark/resolve/"
        "62af8fffb2f7030cac4de2f0169f5b8d1101b646/inference/model.py",
        "c0c19e6c9fa439bac7fbb1c5bc1868232dfd5aa2f439a548d0e33dcc2a9edd3f",
    ),
    "dflash.py": (
        "https://raw.githubusercontent.com/z-lab/dflash/1a3834c3bcadca24a3b996ef102ec8dd957514a0/dflash/model.py",
        "a001a79f20a93bd911d79dacccb747e39971409926986e0372b54b3fab5e5bfd",
    ),
    "qwen38-dflash2-capture.patch": (
        "https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/resolve/"
        "a22a1744e85c17364dcc54a6a420af7135d4c7f6/patches/qwen38-dflash2-capture.patch",
        "91708e18c67f1c0e8f6c19cfbe7cc9f59ff257c05d61bb30b407ae4c36354169",
    ),
}

# PyTorch pins this PocketFFT revision for the non-MKL ATen fallback.
PYTORCH_REVISION = "3136e671b6655d0fc6b0ac390914ce030fdb473c"
LINUX_X86_64 = sys.platform == "linux" and platform.machine() == "x86_64"
if LINUX_X86_64:
    FILES["pocketfft_hdronly.h"] = (
        "https://raw.githubusercontent.com/mreineck/pocketfft/"
        "0fa0ef591e38c2758e3184c6c23e497b9f732ffa/pocketfft_hdronly.h",
        "b15ca29cf47025e76c966d0c5a061e9b56e3e2b312cb05e993ee696f8d9812e5",
    )

# Thinking Machines' co-authored SGLang release for Inkling 2 Mini.
SGLANG = "https://raw.githubusercontent.com/sgl-project/sglang/48177212585eeaabca4db7e434c00a9c8a7ae604/python/sglang/"
for key, path, digest in (
    (
        "inkling2_kernels",
        "kernels/ops/speculative/inkling2_mtp",
        "310d9ddb724e646b4fe67e917f1b0536811fc467bb5d6f177721ef26333d9873",
    ),
    (
        "inkling2_mtp",
        "srt/models/inkling2_mtp",
        "4e869e70a6885678e9866c347f6543b6056853f3b63287272e75b1f549c705de",
    ),
    ("sg_dflash", "srt/models/dflash", "5e480f3db1809ea0fa2dada1a00e2124234fdf58bc898dc44aed41991279678d"),
    (
        "sg_markov",
        "kernels/ops/speculative/dspark/markov_sample",
        "7cdea9eb56616fb3966a72ec9246723c935954fcaa1914894148f862c0ccb5de",
    ),
):
    FILES[key + ".py"] = (SGLANG + path + ".py", digest)

LIQUID = {
    "configuration_lfm3": "176cced35657aedfea7d7002221360582d1c05fcaca882c21508bc3a73b282e5",
    "lfm3_conv": "80d4a985382a22774212759248a6b4c737bfbf9c2a47b3dd7f797dda748e4bb4",
    "modeling_lfm3": "e8cd5254ea99ce6bd731b57b10908c2e8b5010ce8315341f895a38484885eeab",
    "configuration_lfm3_audio": "820dd7b7aaf5c70677569b282ba4e3c31866a03e25c06d5744ba6e0b465e9a32",
    "modeling_lfm3_audio": "8d7225d892b8b09edbe2285a8add883ce46e28c4027edc2b8c59b501eeadb9e0",
    "configuration_liquid_codec": "ad89deb17164b8ae9a59d9c86545fd01ad281786c8702850aff9042e5f94a463",
    "modeling_liquid_codec": "5ca87e1b6e0549b40dc90fad5ee9d55620e9defb78c67e19c5937208c8e14f74",
}
for name, digest in LIQUID.items():
    FILES[name + ".py"] = (
        "https://huggingface.co/LiquidAI/LFM3-Audio-2B/resolve/"
        f"2d6c1f99c129b3ef07a8d168bc0ff08e2bdb93f1/{name}.py",
        digest,
    )

PERSONAPLEX = {
    "utils.compile": "cdf0bb28eff09caefcf91d0180faac350bc2b6b55e09f1419ad41cdb533db618",
    "modules.gating": "008663b832e66088a087b1df4448e573f0dc94b01a9bbbb6a2206687abeb2f72",
    "modules.rope": "10930a26f7241f53f1d6eb03ed04e8d2b94b49f23d225e206fdbddf8cf95b04f",
    "modules.streaming": "9fbdd77237d53ef6d95d1a08bce3b2438d661223ad8b795edfccc1b87eb4b81b",
    "modules.transformer": "85f2cb819303d8871667cbd2a75d3ca657a7cbe6f6f012955bf12951d6d1dd32",
}
for name, digest in {
    **PERSONAPLEX,
    "models.lm": "a4804dae55ab933b4d36f9335eea9d36644676995ff32a7dfc4229a6d43f0542",
}.items():
    FILES[name + ".py"] = (
        "https://raw.githubusercontent.com/NVIDIA/personaplex/"
        f"5eaf65760b25b076478166b62a7b84c44bb81124/moshi/moshi/{name.replace('.', '/')}.py",
        digest,
    )

# Use the same NeMo source revision as released VoiceChat acceptance.
VOICECHAT = (
    Path(__file__).resolve().parents[2] / "oi-kit-inference-evaluation/fixtures/voicechat/sources.json"
)
nemo = json.loads(VOICECHAT.read_text())
for path, digest in {**nemo["files_sha256"], **nemo["generated_components"]}.items():
    if path.startswith("nemo/"):
        FILES["nemo-" + Path(path).name] = (
            f"https://raw.githubusercontent.com/NVIDIA-NeMo/Speech/{nemo['revision']}/{path}",
            digest,
        )

# Transformers PR 52262 supplies Glimmer 1.5 spatial pooling and marker expansion.
for component, digest in {
    "modeling": "24fbbfe527b0bf06cdc5f07819464d77d96416daa4e66ef1c6d15ec580cd752c",
    "video_processing": "c3ff2efa5a792b6a00ad8322b0dcd0ea8d0e0b4fcfc5cc1a01a2ce7abdf5839c",
    "processing": "7827416ae09d00fad6c0528ce5129bdf8c6e8cab483251027e52f47cc72d4192",
}.items():
    FILES[f"glimmer15_{component}.py"] = (
        "https://raw.githubusercontent.com/huggingface/transformers/"
        "db29288bb61f29535a855fa8611cf7c6d4b2c74e/src/transformers/models/muse_glimmer/"
        f"{component}_muse_glimmer.py",
        digest,
    )


def glimmer15(component):
    return module(f"glimmer15_{component}.py", {"__package__": "transformers.models.muse_glimmer"})


ROOT = Path(sys.prefix) / "oi-publishers"


def verify(name, data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{name}: publisher source digest mismatch")


def verified(name):
    data = (ROOT / name).read_bytes()
    verify(name, data, FILES[name][1])
    return data


def definitions(name, names, scope, *, nested=False):
    """Load selected unmodified definitions without importing the GPU runtime."""
    tree = ast.parse(verified(name), filename=name)
    tree.body = [
        node
        for node in (ast.walk(tree) if nested else tree.body)
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
    ]
    if {node.name for node in tree.body} != set(names):
        raise ValueError(f"{name}: publisher definition missing")
    exec(compile(tree, name, "exec", flags=__future__.annotations.compiler_flag), scope)


def module(name, imports=None):
    """Execute the same bytes whose digest was verified, without using bytecode caches."""
    mod = types.ModuleType("oi_reference_" + name.removesuffix(".py"))
    mod.__file__ = str(ROOT / name)
    sys.modules[mod.__name__] = mod
    if imports:
        vars(mod).update(imports)
    exec(compile(verified(name), mod.__file__, "exec"), vars(mod))
    return mod


def package(kind, hashes):
    pkg = types.ModuleType("oi_reference_" + kind)
    pkg.__path__ = []
    sys.modules[pkg.__name__] = pkg
    for name, digest in hashes.items():
        path = ROOT / (name + ".py")
        data = path.read_bytes()
        verify(name, data, digest)
        parent = pkg
        *parts, leaf = name.split(".")
        for part in parts:
            if not hasattr(parent, part):
                child = types.ModuleType(f"{parent.__name__}.{part}")
                child.__path__ = []
                sys.modules[child.__name__] = child
                setattr(parent, part, child)
            parent = getattr(parent, part)
        mod = types.ModuleType(f"{parent.__name__}.{leaf}")
        mod.__package__ = parent.__name__
        mod.__file__ = str(path)
        sys.modules[mod.__name__] = mod
        setattr(parent, leaf, mod)
        exec(compile(data, mod.__file__, "exec"), vars(mod))
    return pkg


def construct(kind, config):
    _, _, prefix, hashes = SOURCES[kind]
    pkg = package(kind, hashes)
    configs = getattr(pkg, f"configuration_{kind}")
    models = getattr(pkg, f"modeling_{kind}")
    cfg = getattr(configs, prefix + "Config")(**config)
    cfg._attn_implementation = "eager"
    suffix = "Model" if kind == "nemotron_labs_diffusion" else "ForCausalLM"
    return getattr(models, prefix + suffix)(cfg)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    for repo, revision, _, hashes in SOURCES.values():
        for name, digest in hashes.items():
            FILES[f"{name}.py"] = (f"https://huggingface.co/{repo}/resolve/{revision}/{name}.py", digest)
    for name, (url, digest) in FILES.items():
        dest = ROOT / name
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == digest:
            continue
        for attempt in range(5):
            try:
                with urlopen(url, timeout=60) as response:
                    data = response.read(2**21)
                break
            except OSError as exc:
                if attempt == 4 or (
                    isinstance(exc, HTTPError) and exc.code < 500 and exc.code not in {408, 429}
                ):
                    raise
                delay = 2 ** (attempt + 1)
                print(f"Download of {name} failed ({exc}). Retrying in {delay}s.", file=sys.stderr, flush=True)
                time.sleep(delay)
        verify(name, data, digest)
        dest.write_bytes(data)
