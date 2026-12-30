#!/usr/bin/env bash
# Regenerates src/bindings from the ROCm headers under $ROCM_PATH/include.
# Requires libclang (LIBCLANG_PATH, e.g. $ROCM_PATH/lib/llvm/lib).
set -euo pipefail
crate_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${ROCM_PATH:?set ROCM_PATH to a ROCm installation or SDK}"
export LIBCLANG_PATH="${LIBCLANG_PATH:-$ROCM_PATH/lib/llvm/lib}"
resource_dir="$(ls -d "$ROCM_PATH"/lib/llvm/lib/clang/* 2>/dev/null | tail -n 1 || true)"
if [ -n "$resource_dir" ]; then
  export BINDGEN_EXTRA_CLANG_ARGS="-resource-dir=$resource_dir ${BINDGEN_EXTRA_CLANG_ARGS:-}"
fi
cd "$crate_dir"
out_dir="$(cargo build --locked -p saferocm-sys --features generate-bindings --message-format=json \
  | sed -n 's/.*"package_id":"[^"]*saferocm-sys[^"]*".*"out_dir":"\([^"]*\)".*/\1/p' | tail -n 1)"
[ -n "$out_dir" ] || { echo "could not determine OUT_DIR" >&2; exit 1; }
for module in types hip hiprtc hipblaslt; do
  cp "$out_dir/$module.rs" "src/bindings/$module.rs"
done
echo "bindings regenerated from $ROCM_PATH/include"
