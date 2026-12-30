"""Enforce one CPU reference environment for generated and released probes."""

from importlib.metadata import version
from pathlib import Path

from packaging.requirements import Requirement


def check_versions(*, legacy=False):
    pins = {}
    locks = ["requirements.txt"]
    if legacy:
        locks.append("nanbeige.txt")
    for filename in locks:
        for line in Path(__file__).with_name(filename).read_text().splitlines():
            # uv emits one requirement per line followed by indented wheel hashes.
            if not line or line.startswith(("#", " ", "--")):
                continue
            requirement = Requirement(line.removesuffix(" \\"))
            if not requirement.marker or requirement.marker.evaluate():
                pins[requirement.name] = requirement.specifier
    for package, specifier in pins.items():
        installed = version(package)
        if installed not in specifier:
            raise RuntimeError(f"requires {package}{specifier}, found {installed}")
