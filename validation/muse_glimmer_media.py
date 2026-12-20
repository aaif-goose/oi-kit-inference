"""Write a compact interleaved patch prompt for the released Glimmer 1.5 bundles."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def prompt():
    # Rectangular grids expose coordinate order. Image duplicates the first
    # temporal kernel input. Video supplies two independently patterned frames.
    patches = torch.arange(32 * 3 * 14 * 14).reshape(32, -1)
    first = ((patches * 37 + 13) % 256).float() / 127.5 - 1
    second = ((patches * 53 + 7) % 256).float() / 127.5 - 1
    grid = torch.tensor([[1, 4, 8]], dtype=torch.int32)
    tensors = {
        "prefix": torch.tensor([[200000, 123]], dtype=torch.int32),
        "image": torch.cat((first, first), dim=1),
        "middle": torch.tensor([[456]], dtype=torch.int32),
        "video": torch.cat((first, second), dim=1),
        "suffix": torch.tensor([[789]], dtype=torch.int32),
        "grid": grid,
    }
    parts = []
    for key in ("prefix", "image", "middle", "video", "suffix"):
        if key in ("image", "video"):
            parts.append(dict(modality=key, kind="tensor", tensor=key, metadata={"patch_grid": "grid"}))
        else:
            parts.append(dict(modality="text", kind="token_ids", tensor=key))
    return tensors, dict(
        token_ids=[200000, 123] + [200092] * 8 + [456] + [200091] * 2 + [789],
        fed_token_ids=[100, 200, 300, 400],
        parts=parts,
    )


def replay(path, token_ids, fed_ids):
    expected, manifest = prompt()
    if token_ids != manifest["token_ids"] or fed_ids != manifest["fed_token_ids"]:
        raise ValueError("unexpected patch prompt IDs")
    actual = json.loads(path.read_text())
    if actual.pop("tensor_file") != "patches.safetensors" or actual != manifest:
        raise ValueError("unexpected patch prompt manifest")
    tensors = load_file(path.with_name("patches.safetensors"))
    torch.testing.assert_close(tensors, expected, rtol=0, atol=0)
    return dict(
        pixel_values=tensors["image"],
        image_grid_thw=tensors["grid"].long(),
        pixel_values_videos=tensors["video"],
        video_grid_thw=tensors["grid"].long(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    directory.mkdir(parents=True)
    tensors, manifest = prompt()
    manifest["tensor_file"] = "patches.safetensors"
    save_file(tensors, directory / manifest["tensor_file"])
    (directory / "prompt.json").write_text(json.dumps(manifest, indent=2))
