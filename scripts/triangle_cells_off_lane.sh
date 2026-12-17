#!/usr/bin/env bash
# The record march with the triangle path compiled out (design R5 of the plane records, the 1b done criterion):
# the plane-record tests run with the default features and again with `triangle-cells` off, and
# scripts/triangle_cells_off_check.py compares the two runs (0 passed tests, a failed test, a missing R5 line,
# an off run that built the feature, or a different digest of the hits fail). Called by preflight.sh; ci.yml writes the same two
# runs in its step, so that the CI coverage check can read them (test_triangle_cells_off_check.py compares the two).
# Scope: the plane-record tests only (plane_march, plane_golden); the other sheet_field tests attach kink cells,
# which a build without triangle-cells refuses at validation (plane_march checks that refusal in both builds).
set -euo pipefail
out="${CARGO_TARGET_DIR:-target}/triangle-cells-off"
mkdir -p "$out"
tests=(--test test_sheet_field_plane_march --test test_sheet_field_plane_golden)
cargo test --no-fail-fast "${tests[@]}" -- --nocapture 2>&1 | tee "$out/on.log"
cargo test --no-fail-fast --no-default-features --features cli,asdf,test-hooks "${tests[@]}" -- --nocapture 2>&1 | tee "$out/off.log"
python3 scripts/test_triangle_cells_off_check.py
python3 scripts/triangle_cells_off_check.py "$out/on.log" "$out/off.log"
