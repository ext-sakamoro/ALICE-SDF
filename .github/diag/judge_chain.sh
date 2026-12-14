#!/bin/bash
# Diagnostics (wip branch only): the judge of a warp_search.ps1 cause-chain run (-Chain). Asked-for results: the
# march's DXIL alloca counts with and without the debug flags; the march faulting in WARP's ParseAllocaDecl three
# times with WGPU_DEBUG=1 and matching the CPU three times with WGPU_DEBUG=0 (same build, same shader); the repro
# faulting there above the table and matching the CPU below it; every break's heap commands run. A STOP is red.
set -u
LOG=${1:-search.log}
FC=${2:-faultcheck.log}
bad=0
need() { c=$(grep -cE "$1" "${3:-$LOG}" || true); echo "CHECK $c x $1 (want >= $2)"; [ "$c" -ge "$2" ] || bad=1; }
none() { c=$(grep -cE "$1" "$LOG" || true); echo "CHECK $c (want 0) x $1"; [ "$c" = 0 ] || bad=1; }
if [ -f "$FC" ]; then need '^FAULTCHECK compared=7 bad=0$' 1 "$FC"; else echo "CHECK no $FC"; bad=1; fi
need '^DXC_VERSION ' 1
need '^PAGEHEAP True image=[^ ]+ rc=0$' 1
first_ph=$(grep -nE '^PAGEHEAP True ' "$LOG" | head -1 | cut -d: -f1)
first_run=$(grep -nE '^RUN ' "$LOG" | head -1 | cut -d: -f1)
echo "CHECK page heap set at line ${first_ph:-none}, first run at line ${first_run:-none}"
[ -n "$first_ph" ] && [ -n "$first_run" ] && [ "$first_ph" -lt "$first_run" ] || bad=1
need '^GFLAGS_STATE .*[Pp]age heap enabled' 1
none '^STOP '
# the alloca counts: both builds of the march sized, every alloca sized (no unsized type, no empty file)
for m in o3 od; do need "^ALLOCAS_CASE march_debug mode=$m dxc_rc=0 ALLOCAS file=[^ ]+ total=[1-9][0-9]* scalar=[0-9]+ dwords=[0-9]+ " 1; done
for t in repro_u32_9000 repro_u32_1000 repro_vec4_2500; do need "^ALLOCAS_CASE $t mode=od dxc_rc=0 ALLOCAS file=[^ ]+ total=[1-9]" 1; done
# the arms
pa='top=\[d3d10warp!ShaderJIT::ParseAllocaDecl\+0x[0-9a-f]+\|'
need "^RUN march_debug [123] outcome=crash fault=[^ ]+ code=c0000005 $pa" 3
need '^RUN march_nodebug [123] outcome=parity-ok ' 3
need "^RUN repro_u32_9000 [123] outcome=crash fault=[^ ]+ code=c0000005 $pa" 3
need '^RUN repro_u32_1000 [123] outcome=parity-ok ' 3
need '^RUN repro_u32_1000_mut [123] outcome=parity-bad ' 3
need '^ARM repro_vec4_2500 outcome=(parity-ok|crash fault=[^ ]+)$' 1
# every break ran its heap commands (0 sections = the leg did not run)
need '^LOCALRUN [a-z0-9_]+ [123] heap_sections=15 of=15 ' 18
none '^LOCALRUN [a-z0-9_]+ [123] heap_sections=([0-9]|1[0-4]) '
# whether the vec4 size separates the two readings (fewer allocas than 0x2000, more dwords): reported, not required
v=$(grep -m1 -E '^ALLOCAS_CASE repro_vec4_2500 mode=od ' "$LOG" || true)
vt=$(echo "$v" | sed -nE 's/.* total=([0-9]+) .*/\1/p'); vd=$(echo "$v" | sed -nE 's/.* dwords=([0-9]+) .*/\1/p')
if [ -n "$vt" ] && [ -n "$vd" ] && [ "$vt" -lt 8192 ] && [ "$vd" -gt 8196 ]; then echo "DISCRIM vec4 separates (total=$vt dwords=$vd)"; else echo "DISCRIM vec4 does not separate (total=${vt:-?} dwords=${vd:-?})"; fi
grep -E '^(PAGEHEAP|ALLOCAS_CASE|CASE|ARM|RUN|EVENT|EXR|LOCALRUN|STOP|WARPVER)' "$LOG" | cut -c1-400
echo "JUDGE bad=$bad"
exit $bad
