#!/usr/bin/env python3
"""Tests for scripts/triangle_cells_off_check.py.

The logs are written in the shape `cargo test ... -- --nocapture` prints them; COLOURED is the off run as libtest
writes it with `--color always` (`\\x1b[32mok\\x1b(B\\x1b[m`, the charset selection an SGR-only strip leaves behind).
"""

from __future__ import annotations

import os
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import triangle_cells_off_check as tc  # noqa: E402

# a test of a parser of cargo / libtest output (scripts/cargo_output_parser_check.py)
CARGO_OUTPUT_PARSER_TEST = True

D1 = "a" * 64
D2 = "b" * 64


def run(digest: str = D1, flag: str = "true", passed: int = 7, failed: bool = False, lines: int = 1) -> str:
    out = "running 7 tests\n"
    out += "".join(f"record march digest {digest} rays 432 hits 210 triangle-cells {flag}\n" for _ in range(lines))
    out += "test record_march_hits_digest_for_the_feature_off_comparison ... ok\n"
    if failed:
        out += "test result: FAILED. 6 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 1.0s\n"
    else:
        out += f"test result: ok. {passed} passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 1.0s\n"
    out += "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n"
    return out


COLOURED = run(flag="false").replace("test result: ok.", "test result: \x1b[32mok\x1b(B\x1b[m.")


class Check(unittest.TestCase):
    def test_the_same_march_with_and_without_the_feature_passes(self) -> None:
        self.assertEqual(tc.check(run(), run(flag="false")), [])

    def test_a_coloured_log_is_read(self) -> None:
        self.assertEqual(tc.check(run(), COLOURED), [])

    def test_a_different_digest_fails(self) -> None:
        e = tc.check(run(), run(digest=D2, flag="false"))
        self.assertTrue(any("differs" in x for x in e), e)

    def test_an_off_run_with_the_feature_on_fails(self) -> None:
        e = tc.check(run(), run(flag="true"))
        self.assertTrue(any("off: the run built" in x for x in e), e)

    def test_an_on_run_without_the_feature_fails(self) -> None:
        e = tc.check(run(flag="false"), run(flag="false"))
        self.assertTrue(any("on: the run did not build" in x for x in e), e)

    def test_zero_passed_tests_fail(self) -> None:
        empty = "running 0 tests\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n"
        e = tc.check(run(), empty)
        self.assertTrue(any("0 tests passed" in x for x in e), e)

    def test_a_failed_target_fails(self) -> None:
        e = tc.check(run(failed=True), run(flag="false"))
        self.assertTrue(any("failed" in x for x in e), e)

    def test_a_missing_or_doubled_digest_line_fails(self) -> None:
        self.assertTrue(tc.check(run(), run(flag="false", lines=0)))
        self.assertTrue(tc.check(run(lines=2), run(flag="false")))

    def test_ci_and_the_lane_script_run_the_same_two_commands(self) -> None:
        root = Path(__file__).resolve().parent.parent
        lane = (root / "scripts/triangle_cells_off_lane.sh").read_text(encoding="utf-8")
        tests = re.search(r"^tests=\((.*)\)$", lane, re.M)
        self.assertIsNotNone(tests)
        lane = lane.replace('"${tests[@]}"', tests.group(1))
        ci = (root / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        into = re.compile(r'^\s*(cargo test .*\| tee "\$out/(?:on|off)\.log")$', re.M)
        self.assertEqual(len(into.findall(lane)), 2)
        self.assertEqual(into.findall(ci), into.findall(lane))


if __name__ == "__main__":
    unittest.main()
