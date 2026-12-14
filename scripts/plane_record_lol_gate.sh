#!/usr/bin/env bash
# The plane-record law gate (docs/law/plane_record.lol): tests/test_sheet_field_plane_lol.rs writes its scenes (ASPL
# files, level indexes, 1000 points per scene with the march's values), scripts/plane_record_lol_eval.py evaluates the
# statement on them and compares bit for bit, then every wrong clause of the evaluator (--mutant) must fail.
# Called by ci.yml and preflight.sh.
set -euo pipefail
out="${CARGO_TARGET_DIR:-target}/plane-record-lol"
rm -rf "$out"
mkdir -p "$out"
ALICE_SDF_LOL_DIR="$out" cargo test --test test_sheet_field_plane_lol -- --nocapture 2>&1 | tee "$out.log"
python3 scripts/libtest_count.py "$out.log" --min 1 --what "plane record law scenes"
python3 scripts/plane_record_lol_eval.py "$out" | tee "$out/eval.log"
ties=$(grep '^lol eval census: ties' "$out/eval.log")
survived=0
for m in $(python3 -c 'import sys; sys.path.insert(0, "scripts"); import plane_record_lol_eval as e; print(" ".join(e.MUTANTS))'); do
  if python3 scripts/plane_record_lol_eval.py "$out" --mutant "$m" > "$out/mutant-$m.log" 2>&1; then
    tie=$(python3 -c 'import sys; sys.path.insert(0, "scripts"); import plane_record_lol_eval as e; print(e.TIE_MUTANT.get(sys.argv[1], ""))' "$m")
    if [ -n "$tie" ] && grep -q "$tie 0\b" <<< "$ties"; then
      echo "plane record law: mutant $m unreached (no point met a $tie tie: $ties)"
    else
      echo "::error::plane record law: mutant $m survived (the evaluator with a wrong clause still matches)"
      survived=$((survived + 1))
    fi
  else
    echo "plane record law: mutant $m red ($(grep -c '^::error::' "$out/mutant-$m.log") findings)"
  fi
done
[ "$survived" -eq 0 ]
