#!/usr/bin/env python3
"""Tests for scripts/gpu_test_count.py on small logs."""
import contextlib
import io
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_test_count as g  # noqa: E402

RAN = (
    "running 2 tests\n"
    "test compiled::wgsl::gpu_eval::tests::test_gpu_eval_sphere ... gpu-test: ran test_gpu_eval_sphere\n"
    "ok\n"
    "test mesh::gpu_marching_cubes::tests::test_gpu_mc_empty ... gpu-test: ran test_gpu_mc_empty\n"
    "ok\n"
    "test result: ok. 2 passed; 0 failed\n"
)
SKIP = "test x ... gpu-test: skipped test_gpu_mc_empty: device creation failed: Parent device is lost\nok\n"


def run(text, *args):
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
        f.write(text)
    try:
        # captured: the `::error::` lines would become annotations of the CI run
        with contextlib.redirect_stdout(io.StringIO()):
            return g.main([f.name, *args])
    finally:
        os.unlink(f.name)


class Count(unittest.TestCase):
    def test_markers_in_the_middle_of_a_line_are_read(self):
        ran, skipped, twice = g.count(RAN)
        self.assertEqual(ran, ["test_gpu_eval_sphere", "test_gpu_mc_empty"])
        self.assertEqual((skipped, twice), ([], []))

    def test_a_coloured_log_is_read(self):
        coloured = RAN.replace("ok\n", "\x1b[32mok\x1b(B\x1b[m\n").replace("gpu-test", "\x1b[0mgpu-test")
        self.assertEqual(len(g.count(coloured)[0]), 2)

    def test_the_reason_of_a_skip_is_kept(self):
        _, skipped, _ = g.count(SKIP)
        self.assertEqual(skipped, [("test_gpu_mc_empty", "device creation failed: Parent device is lost")])

    def test_enough_ran_passes(self):
        self.assertEqual(run(RAN, "--ran", "2", "--max-skipped", "0"), 0)

    def test_too_few_ran_fails(self):
        self.assertEqual(run(RAN, "--ran", "3"), 1)

    def test_a_skip_where_none_is_allowed_fails(self):
        self.assertEqual(run(RAN + SKIP.replace("test_gpu_mc_empty", "test_gpu_mc_sphere"), "--ran", "2", "--max-skipped", "0"), 1)

    def test_declared_skips_pass_on_a_lane_without_a_device(self):
        self.assertEqual(run(SKIP, "--ran", "0", "--skipped", "1", "--skip-reason", "device creation failed"), 0)

    def test_a_skip_more_than_declared_fails(self):
        two = SKIP + SKIP.replace("test_gpu_mc_empty", "test_gpu_mc_sphere")
        self.assertEqual(run(two, "--ran", "0", "--skipped", "1", "--skip-reason", "device creation failed"), 1)

    def test_a_skip_for_another_reason_than_declared_fails(self):
        other = SKIP.replace("device creation failed: Parent device is lost", "no measured march speed for adapter")
        self.assertEqual(run(other, "--ran", "0", "--skipped", "1", "--skip-reason", "device creation failed"), 1)

    def test_declared_skips_without_a_reason_are_refused(self):
        for args in (["--skipped", "1"], ["--skipped", "1", "--skip-reason", " "], ["--max-skipped", "1"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as e:
                run(SKIP, "--ran", "0", *args)
            self.assertEqual(e.exception.code, 2, args)

    def test_ran_zero_without_declared_skips_is_refused(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as e:
            run(SKIP, "--ran", "0")
        self.assertEqual(e.exception.code, 2)

    def test_a_test_path_is_a_name(self):
        log = "test x ... gpu-test: ran sheet_field::gpu::tests::a_live_list\nok\n" + \
            "test y ... gpu-test: skipped sheet_field::gpu::tests::always_cuts: adapter speed unknown\nok\n"
        ran, skipped, twice, unnamed = g.count_all(log)
        self.assertEqual(ran, ["sheet_field::gpu::tests::a_live_list"])
        self.assertEqual(skipped, [("sheet_field::gpu::tests::always_cuts", "adapter speed unknown")])
        self.assertEqual((twice, unnamed), ([], []))

    def test_a_marker_without_a_name_fails(self):
        # the form the sheet_field tests printed before they went through src/gpu_test_marker.rs
        unnamed = RAN + "test z ... gpu-test: skipped (no GPU: AdapterSpeedUnknown)\nok\n"
        self.assertEqual(len(g.count_all(unnamed)[3]), 1)
        self.assertEqual(run(unnamed, "--ran", "2"), 1)
        other = RAN + "gpu-test: adapter storage limit 1 B under 2 B: refusal checked\n"
        self.assertEqual(run(other, "--ran", "2"), 1)

    def test_a_name_marked_twice_fails(self):
        self.assertEqual(run(RAN + RAN, "--ran", "2"), 1)

    def test_a_captured_log_compares_nothing(self):
        self.assertEqual(run("running 6 tests\ntest result: ok. 6 passed\n", "--ran", "1"), 1)
        self.assertEqual(run("running 6 tests\ntest result: ok. 6 passed\n", "--ran", "0", "--skipped", "0"), 1)


if __name__ == "__main__":
    unittest.main()
