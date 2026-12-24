#!/usr/bin/env python3
"""Teeth of tests/test_smooth_union_ramp_oracle.rs: change the law of `SmoothUnionRamp` in one place
at a time, in the CPU code and in the text of each shader language, and require every test named for
the change to fail. The unchanged tree has to pass the same tests first, so a red comes from the
change. A build that fails is an error, not a red.

    python3 scripts/union_ramp_teeth.py --check            texts only: each is found exactly once
    python3 scripts/union_ramp_teeth.py                    all, needs a C++ compiler and a GPU
    python3 scripts/union_ramp_teeth.py --language cpu     one language (repeatable)

The files are changed in place and written back from the bytes read before the change (also after an
error or an interrupt); a copy is kept in a temporary directory that is named at the start. Do not
edit the files while it runs.

Three changes have an exception:
- the branch at s == 0 removed changes only the sign of a zero: seen on the CPU, where O5 compares
  bits (b = -0 with a beyond the blend); the shaders are compared within a tolerance
- the guard put back to `k > 0` gives 0 * infinity at a = b + s: seen in the values where the
  language keeps numbers below 2^-126 and its max keeps a NaN on the left (GLSL as the test runs
  it); the others are held by the test that looks for the guard's text
- the slope bound and the interval have no shader text

Author: Moroya Sakamoto
"""
import argparse
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parent.parent
SUITE = "test_smooth_union_ramp_oracle"
LAW = "src/operations/smooth_union_ramp.rs"
EVAL = "src/eval/mod.rs"
EMIT = "src/compiled/transpiler_common.rs"
TEXT = {
    "glsl": "src/compiled/glsl/transpiler.rs",
    "hlsl": "src/compiled/hlsl/transpiler.rs",
    "wgsl": "src/compiled/wgsl/transpiler.rs",
}
PATH = {
    "cpu": ("the_law_through_eval",),
    "glsl": ("the_law_through_glsl",),
    "hlsl": ("the_law_through_hlsl", "the_law_through_blinkscript"),
    "wgsl": ("the_law_through_wgsl",),
}
GUARD = ("the_guard_against_the_smallest_widths_is_in_every_language",)
FEATURES = {"cpu": [], "glsl": ["glsl"], "hlsl": ["hlsl", "blinkscript"], "wgsl": ["gpu"]}
REQUIRE = {
    "cpu": {},
    "glsl": {"ALICE_SDF_REQUIRE_CXX": "1"},
    "hlsl": {"ALICE_SDF_REQUIRE_CXX": "1"},
    "wgsl": {"ALICE_SDF_REQUIRE_GPU": "1"},
}


@dataclass(frozen=True)
class Change:
    name: str
    language: str
    file: str
    old: str
    new: str
    tests: tuple


def cpu_changes():
    k = "let k = k0 + (k1 - k0) * (1.0 - cut * step(r[1])) * step(r[0]);"
    s = "let s = share * (k - k0) * step(left);"
    near = """        let near = a.law_min(sunk(b, s));
        let x = (a - b - s).abs();
        if blends(x, k) {
"""
    law = PATH["cpu"]
    bound = ("every_term_of_the_slope_bound_is_reached", "the_slope_bound_follows_the_children")
    rows = [
        ("m fixed at 1", k, k.replace(" * step(r[0])", ""), law),
        ("n dropped", k, k.replace("cut * step(r[1])", "0.0 * cut * step(r[1])"), law),
        ("h dropped", s, s.replace("step(left)", "step(left * 0.0 + 1.0)"), law),
        (
            "s added to a",
            near,
            near.replace("a.law_min(sunk(b, s))", "sunk(a, s).law_min(b)").replace("a - b - s", "a + s - b"),
            law,
        ),
        ("sign of s", s, s.replace("(k - k0)", "(k0 - k)"), law),
        ("k0 for k in the kernel", near, near.replace("if blends", "let k = self.data.k0;\n        if blends"), law),
        ("S linear", "    t * t * (3.0 - 2.0 * t)\n", "    t\n", law),
        ("h for 1 - h", "let left = 1.0 - self.fade.at(p);", "let left = self.fade.at(p);", law),
        ("share k for share (k - k0)", s, s.replace("(k - k0)", "k"), law),
        ("3/16 term dropped from the bound, first child", "up(DEEPEST * of_width)", "up(0.0 * of_width)", bound[1:]),
        ("3/16 term dropped from the bound, second child", "share.law_max(DEEPEST) * of_width", "share * of_width", bound),
        ("the move's growth dropped from the bound", "share.law_max(DEEPEST) * of_width", "DEEPEST * of_width", bound),
        ("the move's fade dropped from the bound", " * of_width + of_fade", " * of_width + 0.0 * of_fade", bound),
        (
            "interval without the move",
            "let sharp = a.min(b + s);",
            "let sharp = a.min(b + s * 0.0);",
            ("the_interval_of_a_box_contains_the_values",),
        ),
        (
            "the branch at s == 0 removed",
            "    if s == 0.0 {\n        b\n    } else {\n        b + s\n    }\n",
            "    b + s\n",
            ("equal_widths_are_smooth_blend_bit_for_bit", "before_the_ramp_it_is_smooth_blend_bit_for_bit"),
        ),
    ]
    out = [Change(name, "cpu", LAW, old, new, tests) for name, old, new, tests in rows]
    out.append(
        Change(
            "the guard put back to k > 0",
            "cpu",
            LAW,
            "k >= f32::MIN_POSITIVE && x < k",
            "k > 0.0 && x < k",
            GUARD,
        )
    )
    for what, function, test in [
        ("material", "eval_material", "the_material_is_that_of_the_nearer_child_after_the_move"),
        ("rest point", "eval_rest_point", "the_rest_point_is_that_of_the_nearer_child_after_the_move"),
    ]:
        old = (
            "if ramp.takes_first(eval(a, point), eval(b, point), point) {\n"
            f"                {function}(a, point)"
        )
        # the call stays, so that the change builds without a warning
        new = old.replace("point) {", "point) && eval(a, point) <= eval(b, point) {")
        out.append(Change(f"{what} chosen by b", "cpu", EVAL, old, new, (test,)))
    return out


def shader_changes(language):
    law = PATH[language]
    k = 'format!("{k0} + {widening} * (1.0 - {cut} * {n}) * {m}")'
    s = 'format!("{share} * ({k} - {k0}) * {left}")'
    call = 'format!("alice_union_ramp({d_a}, {d_b}, {k}, {s})")'
    # these are in the one emitter the languages share; every variable stays in use
    rows = [
        ("m fixed at 1", k, k.replace("{m}", "({m} * 0.0 + 1.0)")),
        ("n dropped", k, k.replace("{n}", "{n} * 0.0")),
        ("h dropped", s, s.replace("{left}", "({left} * 0.0 + 1.0)")),
        ("sign of s", s, s.replace("({k} - {k0})", "({k0} - {k})")),
        ("h for 1 - h", 'format!("1.0 - {fade}")', 'format!("{fade}")'),
        ("share k for share (k - k0)", s, s.replace("({k} - {k0})", "({k} - {k0} * 0.0)")),
        (
            "k0 for k in the kernel",
            call,
            call.replace("{k},", "{k} * 0.0 + {k0},")[:-1] + ", k0 = self.param(ramp.data().k0))",
        ),
    ]
    out = [Change(name, language, EMIT, old, new, law) for name, old, new in rows]

    file = TEXT[language]
    if language == "wgsl":
        var, let = "var ", "let "
        linear = ("    return c * c * (3.0 - 2.0 * c);\n", "    return c;\n")
    else:
        var = let = {"glsl": "ALICE_PRECISE float ", "hlsl": "precise float "}[language]
        linear = (f"    {let}r = c * c * (3.0 - 2.0 * c);\n", f"    {let}r = c;\n")
    out.append(Change("S linear", language, file, *linear, law))
    moved = (
        f"    {var}w = b;\n"
        "    if (s != 0.0) { w = b + s; }\n"
        f"    {let}m = min(a, w);\n"
        f"    {let}x = abs(a - b - s);\n"
    )
    first = (
        f"    {var}w = a;\n"
        "    if (s != 0.0) { w = a + s; }\n"
        f"    {let}m = min(w, b);\n"
        f"    {let}x = abs(a + s - b);\n"
    )
    out.append(Change("s added to a", language, file, moved, first, law))
    out.append(
        Change(
            "the guard put back to k > 0",
            language,
            file,
            "if (k >= 1.1754944e-38 && x < k)",
            "if (k > 0.0 && x < k)",
            (*law, *GUARD) if language == "glsl" else GUARD,
        )
    )
    if language == "wgsl":
        out.append(
            Change(
                "rest point chosen by b",
                language,
                EMIT,
                "if ({da} <= {sunk})",
                "if ({da} <= {sunk} && {da} <= {db})",
                ("the_wgsl_rest_point_is_that_of_the_nearer_child_after_the_move",),
            )
        )
    return out


def read(file):
    return (ROOT / file).read_bytes().decode("utf-8")


def text_problems(changes):
    problems = []
    for c in changes:
        found = read(c.file).count(c.old)
        if found != 1:
            problems.append(f"{c.language}, {c.name}: the text is in {c.file} {found} times, not once")
        if c.old == c.new:
            problems.append(f"{c.language}, {c.name}: changes nothing")
    return problems


def run(language, tests):
    """The result of each test by name; stops on a build that fails or a test that did not run"""
    command = ["cargo", "test", "--test", SUITE]
    if FEATURES[language]:
        command += ["--features", ",".join(FEATURES[language])]
    command += ["--", "--exact", "--test-threads=1", *tests]
    env = {**os.environ, "CARGO_TERM_COLOR": "never", **REQUIRE[language]}
    done = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    results = {}
    for t in tests:
        # the test's own output may stand between its name and its result
        m = re.search(rf"^test {t} \.\.\. (.*?)\b(ok|FAILED)$", done.stdout, re.M | re.S)
        if m is None:
            tail = "\n".join((done.stdout + done.stderr).splitlines()[-40:])
            raise SystemExit(f"{language}: {t} gave no result (exit {done.returncode})\n{tail}")
        results[t] = m.group(2)
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only check that each text is found exactly once")
    ap.add_argument("--language", action="append", choices=list(PATH), help="default: all")
    args = ap.parse_args()
    languages = args.language or list(PATH)
    changes = [c for l in languages for c in (cpu_changes() if l == "cpu" else shader_changes(l))]
    problems = text_problems(changes)
    if problems:
        raise SystemExit("\n".join(problems))
    print(f"{len(changes)} change(s) in {', '.join(languages)}; each text found once")
    if args.check:
        return 0

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    kept = pathlib.Path(tempfile.mkdtemp(prefix="union-ramp-teeth-"))
    for file in {c.file for c in changes}:
        (kept / file).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / file, kept / file)
    print(f"copies of the unchanged files: {kept}")

    for language in languages:
        tests = tuple(dict.fromkeys(t for c in changes if c.language == language for t in c.tests))
        failed = [t for t, r in run(language, tests).items() if r != "ok"]
        if failed:
            raise SystemExit(f"{language}: the unchanged tree fails {', '.join(failed)}")

    red, toothless = 0, []
    for c in changes:
        path = ROOT / c.file
        before = path.read_bytes()
        try:
            path.write_bytes(before.decode("utf-8").replace(c.old, c.new).encode("utf-8"))
            green = [t for t, r in run(c.language, c.tests).items() if r == "ok"]
        finally:
            path.write_bytes(before)
        label = f"{c.language}, {c.name}"
        if green:
            toothless.append(f"{label}: still green: {', '.join(green)}")
            print(f"TOOTHLESS: {toothless[-1]}", flush=True)
        else:
            red += 1
            print(f"red: {label}: {', '.join(c.tests)}", flush=True)
    print(f"{red} of {len(changes)} change(s) red")
    return 1 if toothless or red != len(changes) or not changes else 0


if __name__ == "__main__":
    sys.exit(main())
