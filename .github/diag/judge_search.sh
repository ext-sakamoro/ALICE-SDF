#!/bin/bash
# Diagnostics (wip branch only): the judge of a warp_search.ps1 removal search. Reads search.log (and faultcheck.log
# when given) in the current directory. The run's asked-for result is a named end set: an END line naming the units
# still in, and for each a PAIR whose partner (that unit also out) has an outcome other than the base signature. A
# search that stops (flaky / inconclusive / no base crash) prints STOP and is red: it ended, but named nothing.
set -u
LOG=${1:-search.log}
FC=${2:-faultcheck.log}
bad=0
need() { c=$(grep -cE "$1" "${3:-$LOG}" || true); echo "CHECK $c x $1"; [ "$c" -ge "$2" ] || bad=1; }
none() { c=$(grep -cE "$1" "$LOG" || true); echo "CHECK $c (want 0) x $1"; [ "$c" = 0 ] || bad=1; }
if [ -f "$FC" ]; then need '^FAULTCHECK compared=7 bad=0$' 1 "$FC"; else echo "CHECK no $FC"; bad=1; fi
need '^DXC_VERSION ' 1
# the control's mutant is refused at parse and its check comes out red
need '^CASE control_mutant sha=[0-9a-f]{16} outcome=zero-compared$' 1
# the base is the control, it crashed with a module + offset signature, three runs
need '^BASE signature=\[crash fault=[^ +]+\+0x[0-9a-f]+\]$' 1
need '^RUN control [123] outcome=crash ' 3
need '^LAYER sdklayers_loaded=(True|False) errors=[0-9]+ corruption=[0-9]+ gbv=[0-9]+ ' 1
# the result: no STOP, one END naming the units still in, and a PAIR per unit whose partner left the base signature
none '^STOP '
need '^END present=\[[^]]+\] ' 1
base=$(grep -m1 -oE '^BASE signature=\[[^]]*\]' "$LOG" | sed -E 's/^BASE signature=\[(.*)\]$/\1/')
present=$(grep -m1 -oE '^END present=\[[^]]*\]' "$LOG" | sed -E 's/^END present=\[(.*)\]$/\1/' | tr ',' ' ')
np=0
for u in $present; do
  line=$(grep -m1 -E "^PAIR needed=$u " "$LOG" || true)
  po=${line##*partner_outcome=}
  if [ -z "$line" ] || [ -z "$po" ] || [ "$po" = "$base" ] || echo "$po" | grep -qE '^(flaky|inconclusive|invalid)$'; then
    echo "CHECK unit $u: no PAIR with a partner outside the base signature (partner_outcome=[$po])"; bad=1
  else np=$((np + 1)); fi
done
echo "CHECK $np PAIR(s) with a partner outside the base signature, for [$present]"
[ "$np" -ge 1 ] || bad=1
# every dispatched variant passed naga, the loop check and dxc (only the control's mutant is exempt)
none '^CASE .* outcome=invalid$'
c=$(grep -E '^DUMP ' "$LOG" | grep -v '^DUMP control_mutant ' | grep -cv ' naga=True valid=True ' || true)
echo "CHECK $c (want 0) dumps not valid"; [ "$c" = 0 ] || bad=1
# every crash names a module + offset, its exception code, its top frames (not empty) and its phase
c=$(grep -E '^RUN .* outcome=crash' "$LOG" | grep -cvE 'fault=[^ +]+\+0x[0-9a-f]+ code=[0-9a-f]{8} top=\[[^]]+\] .*phase=[^ ]+' || true)
echo "CHECK $c (want 0) crash lines without module+offset, code, frames or phase"; [ "$c" = 0 ] || bad=1
none '^RUN .* outcome=crash fault=unknown'
grep -E '^(CASE|STOP|END|BASE|LAYER|PAIR|DECLS_DIFF|DECLS_LINE|WGSL_DIFF|MINIMAL|CODES|PAGEHEAP|SEARCH)' "$LOG"
echo "JUDGE bad=$bad"
exit $bad
