"""Validate output paths before invalidating reports or opening worker logs."""
from pathlib import Path


def check_outputs(inputs: list[Path], outputs: list[Path]) -> None:
    paths = {path.resolve() for path in inputs}
    identities = set()

    def identity(path):
        status = path.stat()
        return status.st_dev, status.st_ino

    for path in inputs:
        if path.exists():
            identities.add(identity(path))
    for path in outputs:
        resolved = path.resolve()
        if path.is_symlink() or resolved in paths:
            raise ValueError(f"unsafe or aliased output path: {path}")
        paths.add(resolved)
        if path.exists():
            key = identity(path)
            if key in identities or not path.is_file() or path.stat().st_nlink != 1:
                raise ValueError(f"unsafe or aliased output file: {path}")
            identities.add(key)
