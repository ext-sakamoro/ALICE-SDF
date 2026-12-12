#!/usr/bin/env python3
"""Count the GPU unit tests that ran and that skipped, from a `cargo test -- --nocapture` log.

A GPU unit test that finds no usable device returns early and libtest reports it
`ok`, the same as a test that ran (`gpu_test_support` in src/lib.rs). Each such test prints
one `gpu-test: ran <name>` or `gpu-test: skipped <name>: <reason>` line instead; this
reads them back. With `--nocapture` libtest writes `test <name> ... ` before the
test's own output, so a marker can sit in the middle of a line, and escape codes are
removed first (scripts/ansi.py).

The lines come from one producer, src/gpu_test_marker.rs, which names the test by its
test binary and libtest path (`alice_sdf::sheet_field::gpu::tests::a_live_list`, or
`test_rest_point::<name>` in an integration test), so one log may hold several binaries. A `gpu-test:` line without a name (a site printing its own text) fails here, so a
site that does not go through the producer cannot be counted as nothing.

It fails when it finds no marker at all (the filter matched nothing, or the log was
captured: compared nothing), when fewer than `--ran` tests ran, when the skips differ from
the number the lane declares (`--skipped`, for a lane whose device cannot run some tests)
or exceed `--max-skipped`, when one name is marked twice, and when a `gpu-test:` line has
no test name. `--ran 0` is refused unless the lane declares its skips: a lane that expects
nothing to run and declares nothing compares nothing. A lane that declares skips also declares
why (`--skip-reason`): every skip's reason must contain that text, so a test that skips on such a
lane for another reason (a device that is present but refused) fails instead of being counted.

usage: gpu_test_count.py <log> --ran N [--skipped S --skip-reason TEXT | --max-skipped M]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import ansi  # scripts/ansi.py

NAME = r"[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*"
MARK = re.compile(r"gpu-test: (ran|skipped) (" + NAME + r")(?:(?=\s|$)|:\s*(.*))")
ANY = re.compile(r"gpu-test:")


def count(text: str) -> tuple[list[str], list[tuple[str, str]], list[str]]:
    """(names that ran, (name, reason) skipped, names marked more than once)"""
    return count_all(text)[:3]


def count_all(text: str) -> tuple[list[str], list[tuple[str, str]], list[str], list[str]]:
    """(ran, skipped, names marked more than once, `gpu-test:` lines without a test name)"""
    ran: list[str] = []
    skipped: list[tuple[str, str]] = []
    unnamed: list[str] = []
    for line in ansi.strip(text).splitlines():
        if len(ANY.findall(line)) != len(MARK.findall(line)):
            unnamed.append(line.strip())
        for m in MARK.finditer(line):
            if m.group(1) == "ran":
                ran.append(m.group(2))
            else:
                skipped.append((m.group(2), (m.group(3) or "").strip()))
    names = ran + [n for n, _ in skipped]
    twice = sorted({n for n in names if names.count(n) > 1})
    return ran, skipped, twice, unnamed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--ran", type=int, required=True)
    ap.add_argument("--skipped", type=int, default=None)
    ap.add_argument("--max-skipped", type=int, default=None)
    ap.add_argument("--skip-reason", default=None)
    a = ap.parse_args(argv)
    if a.skipped is not None and a.max_skipped is not None:
        ap.error("--skipped and --max-skipped together")
    if a.ran == 0 and a.skipped is None:
        ap.error("--ran 0 without --skipped: a lane that expects nothing to run declares its skips")
    if (a.skipped or a.max_skipped) and not a.skip_reason:
        ap.error("skips declared without --skip-reason: a lane that declares skips says why")
    if a.skip_reason is not None and not a.skip_reason.strip():
        ap.error("--skip-reason is empty: it would match every reason")
    ran, skipped, twice, unnamed = count_all(Path(a.log).read_text(encoding="utf-8", errors="replace"))
    print(f"gpu-test-count: {len(ran)} ran, {len(skipped)} skipped")
    for name, reason in skipped:
        print(f"gpu-test-count: skipped {name}: {reason}")
    problems = []
    if not ran and not skipped:
        problems.append("no gpu-test marker in the log (filter matched nothing, or output was captured): compared nothing")
    if len(ran) < a.ran:
        problems.append(f"{len(ran)} GPU tests ran, expected at least {a.ran}")
    if a.skipped is not None and len(skipped) != a.skipped:
        problems.append(f"{len(skipped)} GPU tests skipped, this lane declares {a.skipped}")
    if a.max_skipped is not None and len(skipped) > a.max_skipped:
        problems.append(f"{len(skipped)} GPU tests skipped, at most {a.max_skipped} allowed")
    if a.skip_reason:
        for name, reason in skipped:
            if a.skip_reason not in reason:
                problems.append(f"{name} skipped for another reason than the lane declares ({a.skip_reason!r}): {reason}")
    for line in unnamed:
        problems.append(f"a gpu-test line without a test name (not from src/gpu_test_marker.rs): {line}")
    if twice:
        problems.append(f"marked more than once: {twice}")
    for p in problems:
        print(f"::error::gpu-test-count: {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
