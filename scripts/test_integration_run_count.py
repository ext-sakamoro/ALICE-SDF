#!/usr/bin/env python3
"""Tests for scripts/integration_run_count.py.

RED_LIB is captured from a 2-test-file crate with a failing lib test, run as
`CARGO_TERM_COLOR=always cargo +1.98.1 test --tests --no-fail-fast` on Linux,
output piped to a file the way the CI step tees it (2026-12-14): cargo colours
`Running`, the lib target fails, and both integration binaries still run.
The Windows separator (`tests\\name.rs`) is a variant of that line.
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import integration_run_count as irc  # noqa: E402

CARGO_OUTPUT_PARSER_TEST = True

RED_LIB = (
    '\x1b[1m\x1b[92m   Compiling\x1b[0m cap v0.1.0 (/notebooks/97-cap/c)\n'
    '\x1b[1m\x1b[92m    Finished\x1b[0m `test` profile [unoptimized + debuginfo] target(s) in 0.56s\n'
    '\x1b[1m\x1b[92m     Running\x1b[0m unittests src/lib.rs (target/debug/deps/cap-a4e771e757e5195c)\n'
    '\n'
    'running 1 test\n'
    'test a ... FAILED\n'
    '\n'
    'failures:\n'
    '\n'
    '---- a stdout ----\n'
    '\n'
    "thread 'a' (292782) panicked at src/lib.rs:1:18:\n"
    'assertion failed: false\n'
    'note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace\n'
    '\n'
    '\n'
    'failures:\n'
    '    a\n'
    '\n'
    'test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n'
    '\n'
    '\x1b[1m\x1b[91merror\x1b[0m: test failed, to rerun pass `--lib`\n'
    '\x1b[1m\x1b[92m     Running\x1b[0m tests/t_one.rs (target/debug/deps/t_one-89510618981210a3)\n'
    '\n'
    'running 1 test\n'
    'test b ... ok\n'
    '\n'
    'test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n'
    '\n'
    '\x1b[1m\x1b[92m     Running\x1b[0m tests/t_two.rs (target/debug/deps/t_two-4f8c8943361b0d47)\n'
    '\n'
    'running 1 test\n'
    'test c ... ok\n'
    '\n'
    'test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n'
    '\n'
    '\x1b[1m\x1b[91merror\x1b[0m: 1 target failed:\n'
    '    `--lib`\n'
)

# The same run without --no-fail-fast stops at the lib: no integration binary ran.
STOPPED_AT_LIB = RED_LIB.split("\x1b[1m\x1b[91merror\x1b[0m: test failed")[0]


def meta(targets, features):
    return {
        "packages": [
            {
                "manifest_path": os.path.abspath("Cargo.toml"),
                "features": features,
                "targets": targets,
            }
        ]
    }


def tgt(name, kind="test", req=()):
    return {"name": name, "kind": [kind], "required-features": list(req)}


class Count(unittest.TestCase):
    def test_the_captured_run_counts_both_binaries_and_not_the_lib(self):
        self.assertEqual(irc.running_count(RED_LIB), 2)

    def test_a_run_stopped_at_the_lib_counts_none(self):
        self.assertIn("unittests src/lib.rs", STOPPED_AT_LIB)
        self.assertEqual(irc.running_count(STOPPED_AT_LIB), 0)

    def test_windows_separator_counts(self):
        win = RED_LIB.replace("tests/t_one.rs", "tests\\t_one.rs").replace("tests/t_two.rs", "tests\\t_two.rs")
        self.assertEqual(irc.running_count(win), 2)


class Floor(unittest.TestCase):
    def test_required_features_outside_the_defaults_are_left_out(self):
        m = meta(
            [tgt("a"), tgt("b", req=["asdf"]), tgt("c", req=["gpu"]), tgt("lib", kind="lib"), tgt("x", kind="example")],
            {"default": ["cli", "asdf"], "cli": [], "asdf": ["dep:bincode"], "gpu": ["dep:wgpu"]},
        )
        self.assertEqual(irc.floor_from_metadata(m, Path("Cargo.toml"), []), 2)
        self.assertEqual(irc.floor_from_metadata(m, Path("Cargo.toml"), ["gpu"]), 3)

    def test_features_close_over_the_table(self):
        on = irc.enabled_features({"default": ["a"], "a": ["b", "dep:x", "y/z"], "b": [], "c": []}, [])
        self.assertEqual(on, {"default", "a", "b"})


class Main(unittest.TestCase):
    def run_main(self, log, floor):
        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False, encoding="utf-8") as f:
            f.write(log)
        out = io.StringIO()
        try:
            with redirect_stdout(out):
                rc = irc.main([f.name, "--floor", str(floor)])
        finally:
            os.unlink(f.name)
        return rc, out.getvalue()

    def test_meets_the_floor(self):
        rc, out = self.run_main(RED_LIB, 2)
        self.assertEqual(rc, 0, out)
        self.assertIn("2 of floor 2", out)

    def test_below_the_floor_fails(self):
        rc, out = self.run_main(RED_LIB, 3)
        self.assertEqual(rc, 1)
        self.assertIn("::error::2 integration binaries ran", out)

    def test_an_emptied_run_fails(self):
        # the mutant ad asked for: a filter or feature that leaves no integration binary
        rc, out = self.run_main(STOPPED_AT_LIB, 2)
        self.assertEqual(rc, 1)
        rc, out = self.run_main("", 2)
        self.assertEqual(rc, 1)

    def test_a_zero_floor_fails(self):
        rc, out = self.run_main(RED_LIB, 0)
        self.assertEqual(rc, 1)
        self.assertIn("measure nothing", out)


if __name__ == "__main__":
    unittest.main()
