#!/bin/bash
# Diagnostics (wip branch only): the judge of a warp_search.ps1 localisation run (-Localise). The asked-for result is
# one fault site, the same for the march and the control, three runs each, under full page heap set before the first
# case, with the access (read / write and address) and WARP's version read at the break. A STOP is red.
set -u
LOG=${1:-search.log}
FC=${2:-faultcheck.log}
bad=0
need() { c=$(grep -cE "$1" "${3:-$LOG}" || true); echo "CHECK $c x $1 (want >= $2)"; [ "$c" -ge "$2" ] || bad=1; }
none() { c=$(grep -cE "$1" "$LOG" || true); echo "CHECK $c (want 0) x $1"; [ "$c" = 0 ] || bad=1; }
if [ -f "$FC" ]; then need '^FAULTCHECK compared=7 bad=0$' 1 "$FC"; else echo "CHECK no $FC"; bad=1; fi
need '^DXC_VERSION ' 1
# page heap was on, before the first case ran, and gflags reports it for the test program
need '^PAGEHEAP True image=[^ ]+ rc=0$' 1
first_ph=$(grep -nE '^PAGEHEAP True ' "$LOG" | head -1 | cut -d: -f1)
first_run=$(grep -nE '^RUN ' "$LOG" | head -1 | cut -d: -f1)
echo "CHECK page heap set at line ${first_ph:-none}, first run at line ${first_run:-none}"
[ -n "$first_ph" ] && [ -n "$first_run" ] && [ "$first_ph" -lt "$first_run" ] || bad=1
need '^GFLAGS_STATE .*[Pp]age heap enabled' 1
# three crashing runs each, every one with module + offset, code, frames and phase
for t in base control; do need "^RUN $t [123] outcome=crash fault=[^ +]+\\+0x[0-9a-f]+ code=[0-9a-f]{8} top=\\[[^]]+\\] .*phase=[^ ]+" 3; done
# the result: one site for both, the access and the block read at each break, WARP's version
none '^STOP '
need '^LOCAL same=True base=\[.+\] control=\[.+\]$' 1
need '^EXR (base|control) [123] .*Attempt to (read|write|execute)' 6
need '^EVENT (base|control) [123] Last event: .*code c0000005 \(first chance\)' 6
need '^LOCALRUN (base|control) [123] heap_blocks=[0-9]+$' 6
need '^WARPVER ' 1
grep -E '^(PAGEHEAP|GFLAGS_STATE|CASE|SITE|LOCAL|LOCALRUN|EVENT|EXR|STOP|WARPVER)' "$LOG"
echo "JUDGE bad=$bad"
exit $bad
