#!/usr/bin/env bash
# Runs the saferocm smoke example against one ROCm installation and prints a
# summary.
#
# Usage: saferocm/scripts/rocm-gpu-check.sh <rocm-prefix>
#
# Run it once per ROCm release on the same machine (for example a 10.2 and a
# 7.14 prefix). Both runs reuse one build, so they also show whether a single
# binary loads either release. Exit status is the smoke example's: 0 passed,
# 1 failed, 3 no ROCm device.
set -uo pipefail

if [ $# -ne 1 ]; then
  echo "usage: $0 <rocm-prefix>" >&2
  exit 2
fi
prefix="$(cd "$1" && pwd)" || { echo "no such directory: $1" >&2; exit 2; }
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

export ROCM_PATH="$prefix"
unset HIP_PATH
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/cargo-target-saferocm-gpu-check}"
cache_dir="$(mktemp -d "${TMPDIR:-/tmp}/saferocm-kernel-cache.XXXXXX")"
export SAFEROCM_KERNEL_CACHE_DIR="$cache_dir"
log="$(mktemp "${TMPDIR:-/tmp}/saferocm-gpu-check.XXXXXX")"
trap 'rm -rf "$cache_dir" "$log"' EXIT

cd "$repo"
echo "building rocm_smoke (release)..."
if ! cargo build -q --release -p saferocm --example rocm_smoke; then
  echo "SUMMARY result=build-failed"
  exit 1
fi
smoke="$CARGO_TARGET_DIR/release/examples/rocm_smoke"

echo "--- device checks"
"$smoke" 2>&1 | tee -a "$log"
status=${PIPESTATUS[0]}

# Cold compile into the empty cache, then a second process that must hit the
# on-disk cache. Includes the device's own target when one was found.
archs="gfx1201 gfx1150"
device_target="$(sed -n 's/^SUMMARY device .* target=\([^ ]*\) .*/\1/p' "$log" | head -n 1)"
if [ -n "$device_target" ] && ! printf '%s\n' $archs | grep -qx "$device_target"; then
  archs="$device_target $archs"
fi
# AMD_COMGR_CACHE=0 keeps the compiler's own cache out of the cold timing.
for run in cold warm; do
  echo "--- compile-only ($run cache)"
  comgr_cache=1
  [ "$run" = cold ] && comgr_cache=0
  AMD_COMGR_CACHE=$comgr_cache "$smoke" --compile-only $archs 2>&1 | sed "s/^SUMMARY compile /SUMMARY compile run=$run /" | tee -a "$log"
done

version="unknown"
for file in "$prefix/.info/version" "$prefix/.info/version-dev"; do
  if [ -r "$file" ]; then version="$(head -n 1 "$file")"; break; fi
done

case "$status" in
  0) meaning="passed" ;;
  3) meaning="no ROCm device" ;;
  *) meaning="failed" ;;
esac

echo
echo "===== saferocm GPU check summary ====="
echo "rocm_prefix=$prefix rocm_version=$version"
echo "host=$(uname -srm) commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "smoke_exit=$status ($meaning)"
grep '^SUMMARY' "$log" | grep -v '^SUMMARY libraries' | awk '!seen[$0]++' || true
grep '^library ' "$log" | sort -u || true
echo "===== end summary ====="
exit "$status"
