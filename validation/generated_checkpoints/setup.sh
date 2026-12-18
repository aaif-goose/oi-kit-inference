#!/usr/bin/env bash
# Run inside a dedicated virtual environment outside the checkout.
set -euo pipefail
: "${VIRTUAL_ENV:?Activate a Python virtual environment first}"
cd "$(dirname "$0")"
if [[ $(uname -s) == Linux ]]; then
    python -m pip install --index-url https://download.pytorch.org/whl/cpu \
        "$(grep '^torch==' requirements.txt)" "$(grep '^torchvision==' requirements.txt)"
fi
python -m pip install -r requirements.txt
python -m pip install --no-deps --upgrade --target "$VIRTUAL_ENV/nanbeige" \
    transformers==4.48.3 tokenizers==0.21.4 huggingface-hub==0.36.0
python publisher_sources.py
