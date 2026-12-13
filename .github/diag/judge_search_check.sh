#!/bin/bash
# Diagnostics (wip branch only): the search judge on two recorded logs and one mutant of the judge.
# run 23's real log stopped flaky at its first step and named nothing: the judge must be red on it. A dry-run log that
# ends with END + PAIR must be green. The mutant judge accepts STOP (the run 23 judge's gap): it must pass run 23's log,
# which shows the END + PAIR requirement is what makes the real judge red.
set -u
D=$(cd "$(dirname "$0")" && pwd)
F=$D/fixtures
T=$(mktemp -d)
echo 'FAULTCHECK compared=7 bad=0' > "$T/fc.log"
bad=0
bash "$D/judge_search.sh" "$F/search_run23_stop.log" "$T/fc.log" > "$T/a" 2>&1; a=$?
bash "$D/judge_search.sh" "$F/search_dry_end.log" "$T/fc.log" > "$T/b" 2>&1; b=$?
sed -e "s/^none '\^STOP '$/: accepts STOP/" -e "s/^need '\^END present=.*/: no END needed/" -e 's/^\[ "\$np" -ge 1 \] || bad=1$/: no PAIR needed/' \
  "$D/judge_search.sh" > "$T/mut.sh"
m=$(diff "$D/judge_search.sh" "$T/mut.sh" | grep -c '^>' || true)
bash "$T/mut.sh" "$F/search_run23_stop.log" "$T/fc.log" > "$T/c" 2>&1; c=$?
echo "JUDGECHECK run23_stop rc=$a (want 1) dry_end rc=$b (want 0) mutant_lines=$m (want 3) mutant_on_run23 rc=$c (want 0)"
[ "$a" = 1 ] || { bad=1; cat "$T/a"; }
[ "$b" = 0 ] || { bad=1; cat "$T/b"; }
[ "$m" = 3 ] || bad=1
[ "$c" = 0 ] || { bad=1; cat "$T/c"; }
echo "JUDGECHECK compared=4 bad=$bad"
rm -rf "$T"
exit $bad
