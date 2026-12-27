"""Enforce one CPU reference environment for generated and released probes."""

from importlib.metadata import version
from pathlib import Path


def check_versions(*, legacy=False):
    pins = dict(
        requirement.split("==")
        for requirement in Path(__file__).with_name("requirements.txt").read_text().splitlines()
    )
    if legacy:
        pins.update({"transformers": "4.48.3", "tokenizers": "0.21.4", "huggingface-hub": "0.36.0"})
    for package, pin in pins.items():
        if version(package).split("+")[0] != pin:
            raise RuntimeError(f"requires {package}=={pin}")
