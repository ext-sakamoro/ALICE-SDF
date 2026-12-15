#!/usr/bin/env bash
# Measurement only: how often the Metal compile of march_main fails, at two commits (./base and ./tip), alternating on
# one machine so a slow or loaded runner weighs on both alike. The per-user Metal shader cache is removed before every
# iteration: a cached pipeline would not be compiled, and the iteration would count nothing.
#   metal_compile_count.sh ITERATIONS RUNNER
set -uo pipefail
n=$1 runner=$2
feat="glsl,hlsl,gpu,texture-fit"
one="sheet_field::gpu::tests::results_a_dispatch_did_not_write_are_an_error_not_misses"
mkdir -p logs
cache=$(getconf DARWIN_USER_CACHE_DIR)
sw_vers; sysctl -n hw.ncpu hw.memsize
clear_cache() { find "$cache" -maxdepth 3 -name 'com.apple.metal*' -prune -exec rm -rf {} + 2>/dev/null; }
for a in base tip; do
  (cd "$a" && cargo test --lib --no-run --features "$feat") || { echo "build of $a failed"; exit 1; }
done
echo "caches after build:"; find "$cache" -maxdepth 3 -name 'com.apple.metal*' | head
run() { # kind arm i, then the test arguments
  local kind=$1 arm=$2 i=$3; shift 3
  local log="$PWD/logs/$kind-$arm-$i.log" rc fails skipped ok ran verdict
  clear_cache
  (cd "$arm" && cargo test --lib --features "$feat" -- "$@" --show-output) > "$log" 2>&1; rc=$?
  fails=$(grep -c 'new_compute_pipeline_state: "Compilation failed"' "$log")
  skipped=$(grep -c 'gpu-test: skipped' "$log")
  ran=$(grep -cE "^test $one \.\.\. (ok|FAILED)" "$log")
  ok=$(grep -E '^test result:' "$log" | head -1)
  # valid: the suite ran to its result line, the named test ran, and no GPU test was skipped for want of a device
  if [ -n "$ok" ] && [ "$ran" = 1 ] && [ "$skipped" = 0 ]; then verdict=valid; else verdict=INVALID; fi
  echo "COUNT|runner=$runner|$kind|$arm|i=$i|$verdict|compile_failed=$fails|skipped=$skipped|rc=$rc|$(date +%H:%M:%S)|$ok"
}
for i in $(seq 1 "$n"); do
  if [ $((i % 2)) = 1 ]; then order="base tip"; else order="tip base"; fi
  for a in $order; do run single "$a" "$i" --exact "$one"; done
done
echo "cache entries after the single runs: $(find "$cache" -maxdepth 3 -name 'com.apple.metal*' | wc -l)"
for i in $(seq 1 "$n"); do
  if [ $((i % 2)) = 1 ]; then order="base tip"; else order="tip base"; fi
  for a in $order; do run suite "$a" "$i"; done
done
echo "other failures, if any:"
grep -hE '^test .* \.\.\. FAILED' logs/*.log | sort | uniq -c
exit 0
