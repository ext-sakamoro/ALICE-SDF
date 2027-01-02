"""Changes one piece of the source at a time and checks that a test named for it fails.

    python3 scripts/planted_changes.py <part> [<entry> ...]

The table is scripts/planted_changes.json. First the part's tests run on the untouched source and must all
pass. Then each entry is put in, the same tests run, and the source is put back. An entry is CAUGHT when every
test ran and at least one of the tests named for it is among the failed ones; all failed ones are printed. LIVE
(nothing failed), NOT BUILT, TIMED OUT, ENDED BY THE LIMIT, BROKEN OFF (a test program ended before its last test)
and failures without a named test are errors, but the later entries run all the same. A change can make a search
endless, so no program gets more than CASE_MEMORY_GB, on the untouched source as well: without that limit the
machine runs out of memory and the later entries are never reached.

A part with a "filter" runs the tests inside the library whose path holds that text; its only target is "lib".
A part with "features" builds with them too: a source behind a feature is not compiled without it.
A part with "only" runs just the tests named there, of one target: for a change that sends other tests on a way
without end. Only in these two may tests be filtered out, and the number of those that ran is checked all the same.
Entries named after the part are the only ones put in; a name the part doesn't have is an error.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import resource
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ansi  # noqa: E402

LIMIT = int(os.environ.get("CASE_SECONDS", "1500"))
MEMORY = int(os.environ.get("CASE_MEMORY_GB", "12")) << 30


def git(*words: str) -> str:
    return subprocess.run(["git", *words], check=True, capture_output=True, text=True).stdout.strip()


def limited() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))


def cargo(part: dict, log: pathlib.Path) -> int | None:
    """Exit code, or None when the time ran out"""
    words = ["cargo", "test", "--locked", "--no-fail-fast"]
    if "features" in part:
        words += ["--features", part["features"]]
    if "filter" in part:
        words += ["--lib", part["filter"]]
    else:
        for name in part["targets"]:
            words += ["--test", name]
    if "only" in part:
        words += ["--", "--exact", *part["only"]]
    with log.open("wb") as out:
        run = subprocess.Popen(words, stdout=out, stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=limited)
        try:
            return run.wait(timeout=LIMIT)
        except subprocess.TimeoutExpired:
            os.killpg(run.pid, signal.SIGKILL)
            run.wait()
            return None


def read(log: pathlib.Path, filtered: bool) -> tuple[list[int], dict[str, str], bool]:
    """Tests each target set out to run, the result of every test, and whether every target came to its end"""
    text = ansi.strip(log.read_text(encoding="utf-8", errors="replace"))
    ran = [int(n) for n in re.findall(r"^running (\d+) tests?$", text, re.M)]
    ends = re.findall(r"^test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored; (\d+) measured; (\d+) filtered out", text, re.M)
    results: dict[str, str] = {}
    twice = False
    for name, word in re.findall(r"^test (\S+)(?: - should panic)? \.\.\. (ok|FAILED|ignored)", text, re.M):
        twice |= name in results
        results[name] = word
    whole = (
        not twice
        and len(ends) == len(ran)
        and all(int(e[0]) + int(e[1]) == n and e[2:4] == ("0", "0") and (filtered or e[4] == "0") for e, n in zip(ends, ran))
        and len(results) == sum(ran)
    )
    return ran, results, whole


def main() -> int:
    table = json.loads(pathlib.Path("scripts/planted_changes.json").read_text(encoding="utf-8"))
    part = next((p for p in table["parts"] if p["name"] == sys.argv[1]), None)
    if part is None or not part["cases"]:
        print("::error::no such part, or an empty one")
        return 1
    cases = [c for c in part["cases"] if len(sys.argv) == 2 or c["name"] in sys.argv[2:]]
    if len(sys.argv) > 2 and sorted(c["name"] for c in cases) != sorted(sys.argv[2:]):
        print("::error::the part doesn't have every entry named")
        return 1
    print("commit", git("rev-parse", "HEAD"))
    for folder in ("src", "tests"):
        found = git("rev-parse", f"HEAD:{folder}")
        print(folder, "tree", found)
        if found != table[folder]:
            print("::error::another source than the table is written for")
            return 1
    if git("status", "--porcelain", "--untracked-files=no"):
        print("::error::the checkout is not clean")
        return 1
    counts = sorted(part["targets"].values())
    filtered = "filter" in part or "only" in part
    if ("filter" in part) != ("lib" in part["targets"]) or (filtered and len(counts) != 1):
        print("::error::a filter and the library go together, and alone")
        return 1
    if "only" in part and ("filter" in part or len(set(part["only"])) != counts[0]):
        print("::error::the tests named are as many as the target's count, without a filter")
        return 1
    log = pathlib.Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "planted.log"
    start = time.monotonic()
    code = cargo(part, log)
    ran, results, whole = read(log, filtered)
    failed = sorted(n for n, r in results.items() if r != "ok")
    print(f"UNCHANGED exit {code}, ran {ran}, failed {failed}, {time.monotonic() - start:.0f} s, limit {MEMORY >> 30} GB", flush=True)
    if code != 0 or not whole or failed or sorted(ran) != counts or min(counts) == 0:
        print(ansi.strip(log.read_text(encoding="utf-8", errors="replace"))[-6000:])
        print("::error::the untouched source must pass every test")
        return 1
    caught = 0
    for case in cases:
        path = pathlib.Path(case["file"])
        before = path.read_bytes()
        text = before.decode("utf-8")
        hits = text.count(case["old"])
        start = time.monotonic()
        word, failed, code = "NOT APPLIED", [], None
        if hits == 1 and case["new"] != case["old"]:
            path.write_bytes(text.replace(case["old"], case["new"]).encode("utf-8"))
            try:
                changed = git("diff", "--name-only").splitlines()
                print("+++", case["name"], changed)
                print(git("diff", "--unified=0", "--", case["file"]), flush=True)
                code = cargo(part, log)
            finally:
                path.write_bytes(before)
            ran, results, whole = read(log, filtered)
            failed = sorted(n for n, r in results.items() if r == "FAILED")
            if changed != [case["file"]]:
                word = "NOT APPLIED"
            elif code is None:
                word = "TIMED OUT"
            elif not ran:
                word = "NOT BUILT"
            elif re.search(rb"^memory allocation of \d+ bytes failed", log.read_bytes(), re.M):
                word = "ENDED BY THE LIMIT"
            elif sorted(ran) != counts or not whole:
                word = "BROKEN OFF"
            elif code == 0 and not failed:
                word = "LIVE"
            elif code == 101 and set(failed) & set(case["expect"]):
                word = "CAUGHT"
            else:
                word = "OTHER TEST"
        left = git("status", "--porcelain", "--untracked-files=no")
        print(f"CASE\t{case['name']}\t{word}\texit {code}\tran {ran}\tfailed {failed}\tnamed {case['expect']}\t{time.monotonic() - start:.0f} s", flush=True)
        if word != "CAUGHT":
            print(ansi.strip(log.read_text(encoding="utf-8", errors="replace"))[-6000:])
            print(f"::error::{case['name']}: {word}")
        if left:
            print("::error::the source was not put back", left)
            return 1
        caught += word == "CAUGHT"
    print(f"TOTAL {caught} caught of {len(cases)}, the part has {len(part['cases'])}")
    return 0 if caught == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
