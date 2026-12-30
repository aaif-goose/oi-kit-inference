#!/usr/bin/env bash
# Runs the saferocm smoke example against one ROCm installation and prints a
# summary.
#
# Usage: saferocm/scripts/rocm-gpu-check.sh <rocm-prefix>
#
# Run it once per ROCm release on the same machine (for example a 10.2 and a
# 7.14 prefix). Both runs reuse one build, so they also show whether a single
# binary loads either release.
#
# Every step that runs ROCm code is killed after SAFEROCM_STEP_TIMEOUT
# seconds (default 600). A step that hits the limit is reported as
# "HANG step=..." with the check it was in, and fails the run.
#
# Exit status: 0 passed, 1 failed (a failed or hung step), 3 no ROCm device.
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
step_log="$(mktemp "${TMPDIR:-/tmp}/saferocm-gpu-check-step.XXXXXX")"
trap 'rm -rf "$cache_dir" "$log" "$step_log"' EXIT

step_timeout="${SAFEROCM_STEP_TIMEOUT:-600}"
# Whole seconds only: the hang classification compares them with $SECONDS.
case "$step_timeout" in
  ''|*[!0-9]*) echo "timeouts must be whole seconds, got '$step_timeout'" >&2; exit 2 ;;
esac
hung=""

# run_step <name> <seconds> <sed-filter> <command...>
#
# Runs the command under the time limit, passing its output through the
# filter. Sets step_status to the command's exit status, or to 124 when the
# limit was hit, in which case the step is added to $hung. Only the command
# itself is signalled, so it must not leave the work to a child process.
run_step() {
  local name="$1" limit="$2" filter="$3" started=$SECONDS last
  shift 3
  timeout --foreground --kill-after=10 "$limit" "$@" 2>&1 | sed -u "$filter" | tee "$step_log"
  step_status=${PIPESTATUS[0]}
  cat "$step_log" >> "$log"
  # 137 is timeout's status after the kill signal, but also that of a
  # command killed by something else, which returns before the limit.
  if [ "$step_status" -eq 124 ] || { [ "$step_status" -eq 137 ] && [ $((SECONDS - started)) -ge "$limit" ]; }; then
    step_status=124
    hung="${hung:+$hung,}$name"
    last="$(grep '^STEP ' "$step_log" | tail -n 1)"
    [ -n "$last" ] || last="$(tail -n 1 "$step_log")"
    echo "HANG step=$name timeout=${limit}s last_output=\"$last\"" | tee -a "$log"
  fi
}

cd "$repo"
echo "building rocm_smoke (release)..."
if ! cargo build --locked -q --release -p saferocm --example rocm_smoke; then
  echo "SUMMARY result=build-failed"
  exit 1
fi
smoke="$CARGO_TARGET_DIR/release/examples/rocm_smoke"

echo "--- device checks"
run_step device-checks "$step_timeout" "" "$smoke"
status=$step_status

# Cold compile into the empty cache, then a second process that must hit the
# on-disk cache. Includes the device's own target when one was found.
archs="gfx1201 gfx1150"
device_target="$(sed -n 's/^SUMMARY device .* target=\([^ ]*\) .*/\1/p' "$log" | head -n 1)"
if [ -n "$device_target" ] && ! printf '%s\n' $archs | grep -qx "$device_target"; then
  archs="$device_target $archs"
fi
# AMD_COMGR_CACHE=0 keeps the compiler's own cache out of the cold timing.
compile_status=0
for run in cold warm; do
  echo "--- compile-only ($run cache)"
  comgr_cache=1
  [ "$run" = cold ] && comgr_cache=0
  # shellcheck disable=SC2086
  run_step "compile-only-$run" "$step_timeout" "s/^SUMMARY compile /SUMMARY compile run=$run /" \
    env AMD_COMGR_CACHE=$comgr_cache "$smoke" --compile-only $archs
  [ "$step_status" -eq 0 ] || compile_status=$step_status
done

version="unknown"
for file in "$prefix/.info/version" "$prefix/.info/version-dev"; do
  if [ -r "$file" ]; then version="$(head -n 1 "$file")"; break; fi
done

case "$status" in
  0) meaning="passed" ;;
  3) meaning="no ROCm device" ;;
  124) meaning="hung" ;;
  *) meaning="failed" ;;
esac
device_count="$(sed -n 's/^SUMMARY devices count=\([0-9]*\).*/\1/p' "$log" | head -n 1)"

echo
echo "===== saferocm GPU check summary ====="
echo "rocm_prefix=$prefix rocm_version=$version"
echo "host=$(uname -srm) commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "kernel=$(uname -r) device_count=${device_count:-unknown}"
echo "smoke_exit=$status ($meaning)"
echo "compile_exit=$compile_status"
echo "hung_steps=${hung:-none}"
grep '^HANG' "$log" || true
grep '^SUMMARY' "$log" | grep -v '^SUMMARY libraries' | awk '!seen[$0]++' || true
grep '^library ' "$log" | sort -u || true
echo "===== end summary ====="
if [ -n "$hung" ]; then
  exit 1
fi
# A failed compile pass fails the run even without a device: on such a
# host it is the main check, and exit 3 would read as a clean no-device run.
if [ "$compile_status" -ne 0 ]; then
  exit 1
fi
if [ "$status" -ne 0 ]; then
  exit "$status"
fi
exit 0
