#!/usr/bin/env python3
"""Compare the record-march run with the `triangle-cells` feature on and off (design R5, the 1b done criterion).

scripts/triangle_cells_off_lane.sh runs the plane-record tests twice, with the default features and with the triangle
path compiled out, and hands both logs here. The test `record_march_hits_digest_for_the_feature_off_comparison` prints

    R5 digest <sha256> rays <N> hits <H> triangle-cells <true|false>

over every ray's outcome on the record scenes. The check fails when

- either log shows 0 passed tests or any failed test (an empty run compares nothing),
- either log has no R5 line, or more than one,
- the on log's line does not say `triangle-cells true` or the off log's does not say `triangle-cells false` (an off run
  that silently built the default features compares the triangle build with itself),
- the digest, the ray count or the hit count differ between the two runs.

Usage: triangle_cells_off_check.py <on.log> <off.log>
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import ansi  # scripts/ansi.py: CSI, character-set selectors and OSC

# Marks this script as a parser of cargo / libtest output for
# scripts/cargo_output_parser_check.py (its tests must carry a coloured sample).
CARGO_OUTPUT_PARSER = True

R5 = re.compile(r"^R5 digest ([0-9a-f]{64}) rays ([0-9]+) hits ([0-9]+) triangle-cells (true|false)$", re.M)
OK = re.compile(r"test result: ok\. ([0-9]+) passed; ([0-9]+) failed")
FAILED = re.compile(r"test result: FAILED\.")


def read_run(text: str, name: str) -> tuple[tuple[str, str, str], str] | str:
    """The (digest, rays, hits) and the feature flag of one run, or the reason it cannot be compared."""
    text = ansi.strip(text)
    if FAILED.search(text):
        return f"{name}: a test target failed"
    passed = sum(int(m.group(1)) for m in OK.finditer(text))
    if passed == 0:
        return f"{name}: 0 tests passed (the run compares nothing)"
    lines = R5.findall(text)
    if len(lines) != 1:
        return f"{name}: {len(lines)} R5 digest lines (want 1)"
    digest, rays, hits, flag = lines[0]
    return (digest, rays, hits), flag


def check(on_text: str, off_text: str) -> list[str]:
    on = read_run(on_text, "on")
    off = read_run(off_text, "off")
    errors = [r for r in (on, off) if isinstance(r, str)]
    if errors:
        return errors
    assert not isinstance(on, str) and not isinstance(off, str)
    if on[1] != "true":
        errors.append("on: the run did not build the triangle-cells feature")
    if off[1] != "false":
        errors.append("off: the run built the triangle-cells feature (it compares the triangle build with itself)")
    if on[0] != off[0]:
        errors.append(f"the record march differs: on {on[0]}, off {off[0]}")
    return errors


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    on_text = Path(argv[1]).read_text(encoding="utf-8", errors="replace")
    off_text = Path(argv[2]).read_text(encoding="utf-8", errors="replace")
    errors = check(on_text, off_text)
    for e in errors:
        print(f"::error::triangle-cells off lane: {e}")
    if errors:
        return 1
    line = R5.search(ansi.strip(on_text))
    assert line is not None
    print(f"triangle-cells off lane: the same record march with and without the triangle path ({line.group(0)[:90]})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
