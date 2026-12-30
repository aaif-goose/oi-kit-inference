#!/usr/bin/env bash
# Run inside a dedicated virtual environment outside the checkout.
set -euo pipefail
: "${VIRTUAL_ENV:?Activate a Python virtual environment first}"
cd "$(dirname "$0")"
install=(python -m pip install --require-hashes --only-binary=:all:)
base=("${install[@]}")
if [[ $(uname -s) == Linux ]]; then
    base+=(--find-links https://download.pytorch.org/whl/cpu/torch/
           --find-links https://download.pytorch.org/whl/cpu/torchvision/)
fi
"${base[@]}" -r requirements.txt
"${install[@]}" --no-deps --upgrade --target "$VIRTUAL_ENV/nanbeige" -r nanbeige.txt
python publisher_sources.py
