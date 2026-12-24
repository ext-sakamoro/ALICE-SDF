#!/usr/bin/env python3
"""Teeth of tests/test_smooth_union_ramp_oracle.rs: change `SmoothUnionRamp` in one place at a time,
in the CPU code and in the text of each shader language, run the whole suite, and require every test
named for the change to fail. The unchanged tree has to pass first, so a red comes from the change. A
build that fails, a test that gives no result and a run over the time limit are errors, not reds.
At the end every test that ran has to be red under at least one change.

    python3 scripts/union_ramp_teeth.py --check            texts only: each is found exactly once
    python3 scripts/union_ramp_teeth.py                    all, needs a C++ compiler and a GPU
    python3 scripts/union_ramp_teeth.py --language cpu     one language (repeatable)
    ... --language cpu --report cpu.json                   write which change turned which test red
    python3 scripts/union_ramp_teeth.py --join *.json      every test red at least once over the reports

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

Two changes are in the test file, for the two tests that look at the test file itself: that every path
has a test, and that the points can tell the law from its changes.

Author: Moroya Sakamoto
"""
import argparse
import json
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
SUITE_FILE = f"tests/{SUITE}.rs"
LAW = "src/operations/smooth_union_ramp.rs"
EVAL = "src/eval/mod.rs"
EMIT = "src/compiled/transpiler_common.rs"
TEXT = {
    "glsl": "src/compiled/glsl/transpiler.rs",
    "hlsl": "src/compiled/hlsl/transpiler.rs",
    "wgsl": "src/compiled/wgsl/transpiler.rs",
}
PATH = {
    "cpu": ("the_law_through_eval", "the_law_through_optimized", "the_law_through_scaled"),
    "glsl": ("the_law_through_glsl", "the_law_through_glsl_scaled"),
    "hlsl": ("the_law_through_hlsl", "the_law_through_blinkscript"),
    "wgsl": ("the_law_through_wgsl", "the_law_through_msl"),
}
GUARD = ("the_guard_against_the_smallest_widths_is_in_every_language",)
FEATURES = {"cpu": ["jit", "rust"], "glsl": ["glsl"], "hlsl": ["hlsl", "blinkscript"], "wgsl": ["msl"]}
# seconds for one build and run of the suite
LIMIT = 1200
REQUIRE = {
    "cpu": {},
    "glsl": {"ALICE_SDF_REQUIRE_CXX": "1"},
    "hlsl": {"ALICE_SDF_REQUIRE_CXX": "1"},
    "wgsl": {"ALICE_SDF_REQUIRE_GPU": "1", "ALICE_SDF_REQUIRE_METAL": "1"},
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
        # at equal slopes of the children the first child's term is as large, so only unequal ones show it
        ("3/16 term dropped from the bound, second child", "share.law_max(DEEPEST) * of_width", "share * of_width", bound[1:]),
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
    return out + wiring_changes()


def wiring_changes():
    """What stands around the law: the other paths, the stored form, the limits and the tests' points"""
    stored = "a_stored_parameter_out_of_range_is_refused_by_name"
    json_check = "the_json_check_names_the_node_and_refuses_each_parameter"
    built = "the_constructor_refuses_what_is_out_of_range"
    refused = (stored, json_check, built)
    seam = "the_slope_across_every_seam_is_within_the_bound"
    gradient = "the_gradient_is_the_closed_form"
    cut = "    let t = t.law_max(0.0).law_min(1.0);\n    t * t * (3.0 - 2.0 * t)\n"
    ordered = "let ordered = data.k0 >= 0.0 && data.k1 >= data.k0 && data.k1.is_finite();"
    rows = [
        ("S starts with a jump", LAW, cut, "    let t = if t > 0.0 { t.law_max(0.2).law_min(1.0) } else { 0.0 };\n    t * t * (3.0 - 2.0 * t)\n", (*PATH["cpu"], seam)),
        ("S not held between 0 and 1", LAW, cut, "    t * t * (3.0 - 2.0 * t)\n", (*PATH["cpu"], "the_ends_of_the_range_give_numbers")),
        ("the fade dropped from the gradient", LAW, "- self.fade.g * (share", "- self.fade.g * (0.0 * share", (gradient,)),
        ("the width dropped from the gradient", LAW, "- grad_k * (inner", "- grad_k * (0.0 * inner", (gradient,)),
        ("the optimizer drops the ramp", "src/optimize.rs", "        | SdfNode::SmoothUnionRamp { .. }\n        | SdfNode::BellPull { .. } => node.clone(),\n", "        | SdfNode::BellPull { .. } => node.clone(),\n        SdfNode::SmoothUnionRamp { a, b, .. } => a.as_ref().clone().union(b.as_ref().clone()),\n", ("the_law_through_optimized",)),
        ("a scale of one half", "src/eval/scaled.rs", "        | SdfNode::SmoothUnionRamp { .. }\n        | SdfNode::RepeatCells { .. } => (eval(node, point), 1.0),\n", "        | SdfNode::RepeatCells { .. } => (eval(node, point), 1.0),\n        SdfNode::SmoothUnionRamp { .. } => (eval(node, point), 0.5),\n", ("the_law_through_scaled",)),
        ("the second child evaluated twice", EVAL, "SdfNode::SmoothUnionRamp { ramp, .. } => ramp.blend(d1, d2, point),", "SdfNode::SmoothUnionRamp { ramp, b, .. } => ramp.blend(d1, eval(b, point), point),", ("a_child_is_evaluated_once",)),
        ("the share stored under another name", LAW, "    pub share: f32,", "    #[serde(rename = \"part\")]\n    pub share: f32,", ("the_stored_form_is_the_parameters",)),
        ("a negative first width let through", LAW, ordered, ordered.replace("data.k0 >= 0.0 && ", ""), refused),
        ("a falling width let through", LAW, ordered, ordered.replace("data.k1 >= data.k0 && ", ""), refused),
        ("an infinite width let through as too wide", LAW, ordered, ordered.replace(" && data.k1.is_finite()", ""), refused),
        ("no largest width", LAW, "if data.k1 > MOST_WIDTH {", "if data.k1 > MOST_WIDTH && data.k1 < 0.0 {", refused),
        ("no limit of the share", LAW, "if !(0.0..=1.0).contains(&data.share) {", "if !(-9.0..=9.0).contains(&data.share) {", refused),
        ("no limit of the cut", LAW, "if !(0.0..=1.0).contains(&data.cut) {", "if !(-9.0..=9.0).contains(&data.cut) {", refused),
        ("a ramp of no length called too short", LAW, "size > 0.0 && span.from < span.to;", "size > 0.0;", refused),
        ("no limit of a ramp's size", LAW, "if !held {", "if !held && length.is_nan() {", refused),
        ("the JSON check skips the second child", "src/llm_schema.rs", "SdfNode::SmoothUnionRamp { a, b, .. } => {\n            validate_node_dimensions(a)?;\n            validate_node_dimensions(b)?;\n", "SdfNode::SmoothUnionRamp { a, .. } => {\n            validate_node_dimensions(a)?;\n", (json_check,)),
        ("a patch goes to the other child", "src/diff.rs", "SdfNode::SmoothUnionRamp { a, b, ramp } => {\n            if child_idx == 0 {", "SdfNode::SmoothUnionRamp { a, b, ramp } => {\n            if child_idx != 0 {", ("a_patch_changes_either_child",)),
        ("the bytecode compiler refuses without the name", "src/compiled/compiler.rs", 'CompileError::UnsupportedPrimitive("SmoothUnionRamp".into())', 'CompileError::UnsupportedPrimitive("node".into())', ("the_paths_without_the_node_refuse_it_by_name",)),
        ("the JIT takes the first child alone", "src/compiled/jit/codegen.rs", '        SdfNode::SmoothUnionRamp { .. } => {\n            Err(JitError::UnsupportedNode("SmoothUnionRamp".to_string()))\n        }\n', "        SdfNode::SmoothUnionRamp { a, .. } => compile_node(builder, a, x, y, z, emitter),\n", ("the_paths_without_the_node_refuse_it_by_name",)),
        ("the slope bound without the ramps", "src/interval.rs", "BinLaw::MaxPlus(ka, kb))\n        }\n        // Chamfer", "BinLaw::MaxPlus(ka * 0.0, kb * 0.0))\n        }\n        // Chamfer", (seam, "every_term_of_the_slope_bound_is_reached", "the_slope_bound_follows_the_children")),
        ("a path's test runs another path", SUITE_FILE, 'the_law_through_msl => "msl",', 'the_law_through_msl => "wgsl",', ("every_path_has_a_test",)),
        ("points where nothing is cut", SUITE_FILE, "        share,\n        cut,\n        place,\n        back,\n        fade,\n    };\n    let plane", "        share,\n        cut: cut * 0.0,\n        place,\n        back,\n        fade,\n    };\n    let plane", ("every_change_of_the_law_shows_in_the_points",)),
    ]
    return [Change(name, "cpu", file, old, new, tests) for name, file, old, new, tests in rows]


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
    if language == "glsl":
        # the innermost child alone, or 24 nodes would write it 16 million times
        old = "                let (k, s) = self.emit_union_ramp_place(ramp, point_var, code);\n"
        twice = (
            "                if matches!(b.as_ref(), SdfNode::Sphere { .. }) {\n"
            "                    self.transpile_node_inner(b, point_var, code);\n"
            "                }\n"
        )
        out.append(
            Change("a child written twice", language, EMIT, old, twice + old, ("a_child_is_written_once",))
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


def run(language):
    """The result of every test by name; stops on a build that fails or a test that gives no result"""
    command = ["cargo", "test", "--test", SUITE, "--features", ",".join(FEATURES[language])]
    command += ["--no-fail-fast", "--", "--test-threads=1"]
    env = {**os.environ, "CARGO_TERM_COLOR": "never", **REQUIRE[language]}
    done = subprocess.run(
        command, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=LIMIT
    )
    results = dict(re.findall(r"^test (\w+) \.\.\. (ok|FAILED|ignored)\b", done.stdout, re.M))
    started = re.search(r"^running (\d+) tests?$", done.stdout, re.M)
    if started is None or int(started.group(1)) != len(results) or not results:
        tail = "\n".join((done.stdout + done.stderr).splitlines()[-60:])
        raise SystemExit(f"{language}: {len(results)} results (exit {done.returncode})\n{tail}")
    return results


def never_red(ran, reds):
    """Prints which change turned each test red; the tests that none did"""
    for test in sorted(ran):
        by = reds.get(test, [])
        print(f"{test} | {len(by)} | {'; '.join(by) or 'NONE'}")
    return sorted(t for t in ran if not reds.get(t))


def join(files):
    ran, reds = set(), {}
    for file in files:
        report = json.loads(pathlib.Path(file).read_text(encoding="utf-8"))
        ran |= set(report["ran"])
        for test, by in report["reds"].items():
            reds.setdefault(test, []).extend(by)
    missing = never_red(ran, reds)
    print(f"{len(ran) - len(missing)} of {len(ran)} test(s) red under at least one change")
    return 1 if missing or not ran else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only check that each text is found exactly once")
    ap.add_argument("--language", action="append", choices=list(PATH), help="default: all")
    ap.add_argument("--report", help="write the red tests of each change to this file")
    ap.add_argument("--join", nargs="+", metavar="REPORT", help="run nothing, read the reports together")
    args = ap.parse_args()
    if args.join:
        return join(args.join)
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

    ran, reds = set(), {}
    for language in languages:
        results = run(language)
        failed = [t for t, r in results.items() if r == "FAILED"]
        absent = {t for c in changes if c.language == language for t in c.tests} - {
            t for t, r in results.items() if r == "ok"
        }
        if failed or absent:
            raise SystemExit(f"{language}: the unchanged tree fails {failed}, does not run {sorted(absent)}")
        ran |= {t for t, r in results.items() if r == "ok"}

    red, toothless = 0, []
    for c in changes:
        path = ROOT / c.file
        before = path.read_bytes()
        try:
            path.write_bytes(before.decode("utf-8").replace(c.old, c.new).encode("utf-8"))
            results = run(c.language)
        finally:
            path.write_bytes(before)
        label = f"{c.language}, {c.name}"
        fell = [t for t, r in results.items() if r == "FAILED"]
        for t in fell:
            reds.setdefault(t, []).append(label)
        green = [t for t in c.tests if t not in fell]
        if green:
            toothless.append(label)
            print(f"TOOTHLESS: {label}: still green: {', '.join(green)}; red: {', '.join(fell) or 'none'}", flush=True)
        else:
            red += 1
            print(f"red: {label}: {', '.join(fell)}", flush=True)
    print(f"{red} of {len(changes)} change(s) red")
    if args.report:
        report = {"ran": sorted(ran), "reds": reds}
        pathlib.Path(args.report).write_text(json.dumps(report, indent=1), encoding="utf-8")
    # one language does not reach the paths of the others: then the reports are read together
    missing = never_red(ran, reds) if set(languages) == set(PATH) else []
    return 1 if toothless or missing or red != len(changes) or not changes else 0


if __name__ == "__main__":
    sys.exit(main())
