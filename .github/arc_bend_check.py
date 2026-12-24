"""Temporary: runs the arc bend tests and reads which of them ran.

usage: arc_bend_check.py <run name> <tests expected> [--need TEXT]... -- <cargo command>
The tests of an unfinished node are red on purpose, so a failed assertion is reported and is no error here. An error is
what makes the reading worthless: a compile error, a number of tests other than the expected one, a test that did not
report, or a path the run needs that printed NOT RUN.
"""
import re
import subprocess
import sys

name, expected = sys.argv[1], int(sys.argv[2])
split = sys.argv.index("--")
need = [sys.argv[i + 1] for i in range(3, split) if sys.argv[i] == "--need"]
p = subprocess.Popen(sys.argv[split + 1 :], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
lines = []
for line in p.stdout:
    print(line, end="", flush=True)
    lines.append(line)
code = p.wait()
text = re.sub(r"\x1b\[[0-9;]*m", "", "".join(lines))
started = [int(n) for n in re.findall(r"^running (\d+) tests?$", text, re.M)]
sums = re.findall(r"^test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored; \d+ measured; (\d+) filtered", text, re.M)
passed, failed, ignored, filtered = (sum(int(s[i]) for s in sums) for i in range(4))
red = sorted(set(re.findall(r"^---- (\S+) stdout ----$", text, re.M)))
skipped = re.findall(r"^(.*): NOT RUN, (.*)$", text, re.M)
wrong = []
if re.search(r"^error(\[E\d+\])?: (?!test failed|\d+ target)", text, re.M) and not started:
    wrong.append("it did not compile")
if sum(started) != expected or not started:
    wrong.append(f"{sum(started)} tests started, {expected} expected")
if passed + failed != expected or ignored or filtered:
    wrong.append(f"{passed} passed + {failed} failed, {ignored} ignored, {filtered} filtered, {expected} expected")
if len(red) != failed:
    wrong.append(f"{failed} failed but {len(red)} named")
if (code == 0) != (failed == 0):
    wrong.append(f"exit {code} with {failed} failed")
wrong += [f"{path} did not run: {why}" for path, why in skipped if path in need]
print(f"VERDICT {name}: {sum(started)} started, {passed} passed, {failed} failed, exit {code}")
for test in red:
    print(f"VERDICT {name} red: {test}")
for path, why in skipped:
    print(f"VERDICT {name} not run: {path}, {why}")
for w in wrong:
    print(f"VERDICT {name} UNREADABLE: {w}")
sys.exit(1 if wrong else 0)
