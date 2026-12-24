"""Temporary: breaks the node in one place at a time and requires tests/test_union_ramp_second_oracle.rs to turn red.

usage: ramp_second_breaks.py cpu|metal
A break counts as seen only where the named path printed a number of failed points above 0, or the named test failed.
A text not found exactly once, a build that fails, or a path that compared nothing is an error, not a red.
"""
import re
import subprocess
import sys

LAW = "src/operations/smooth_union_ramp.rs"
ALL = "src/compiled/transpiler_common.rs"
TEXT = {n: f"src/compiled/{n}/transpiler.rs" for n in ("glsl", "hlsl", "wgsl")}
VALUE = "the_value_in_every_language"
K = "let k = k0 + (k1 - k0) * (1.0 - cut * step(r[1])) * step(r[0]);"
S = "let s = share * (k - k0) * step(left);"
KT = "{k0} + {widening} * (1.0 - {cut} * {n}) * {m}"
ST = "{share} * ({k} - {k0}) * {left}"
CALL = "alice_union_ramp({d_a}, {d_b}, {k}, {s})"
cpu = [
    ("cut left out", LAW, K, "let k = k0 + (k1 - k0) * step(r[0]);", VALUE, "eval"),
    ("fade left out", LAW, S, "let s = share * (k - k0);", VALUE, "eval"),
    ("fade the other way", LAW, "let left = 1.0 - self.fade.at(p);", "let left = self.fade.at(p);", VALUE, "eval"),
    ("share left out", LAW, S, "let s = (k - k0) * step(left);", VALUE, "eval"),
    ("choice without the move", LAW, "a <= sunk(b, self.at(p).s)", "{ let _ = p; a <= b }", "material_and_rest_point_follow_the_moved_child", None),
    ("bound without the fade", LAW, "up(share.law_max(DEEPEST) * of_width + of_fade),", "{ let _ = of_fade; up(share.law_max(DEEPEST) * of_width) },", "the_slope_stays_under_the_bound", None),
    ("bound without the back ramp", LAW, "(self.place.slope() + cut * self.back.slope())", "(self.place.slope() + 0.0 * cut * self.back.slope())", "the_slope_stays_under_the_bound", None),
    ("interval without the move", LAW, "let sharp = a.min(b + s);", "let sharp = { let _ = s; a.min(b) };", "the_interval_holds_every_value", None),
    ("gradient without the fade", LAW, "- self.fade.g * (share * (k - k0) * step_slope(left))", "- self.fade.g * (0.0 * (k - k0) * step_slope(left))", "the_gradient_is_the_slope_of_the_law", None),
]
helpers = [
    ("moved outward", "w = b + s;", "w = b - s;"),
    ("another step", "(3.0 - 2.0 * c)", "(2.0 - c)"),
    ("another kernel", "q * q * q * (4.0 - q) * (k * 0.0625)", "q * q * q * (k * 0.1875)"),
]


def shared(path):
    return [
        ("cut left out", ALL, KT, "{k0} + {widening} * (1.0 - 0.0 * {cut} * {n}) * {m}", VALUE, path),
        ("share left out", ALL, ST, "0.0 * {share} + ({k} - {k0}) * {left}", VALUE, path),
        ("fade the other way", ALL, "1.0 - {fade}", "0.0 + {fade}", VALUE, path),
        ("children swapped", ALL, CALL, "alice_union_ramp({d_b}, {d_a}, {k}, {s})", VALUE, path),
    ]


def texts(name):
    return [(f"{n} in {name}", TEXT[name], a, b, VALUE, name) for n, a, b in helpers]


if sys.argv[1] == "cpu":
    breaks, features = cpu + shared("glsl") + texts("glsl") + texts("hlsl"), "glsl,hlsl,blinkscript"
else:
    rest = ("rest point without the move", ALL, "if ({da} <= {sunk})", "if ({da} <= {db})", "material_and_rest_point_follow_the_moved_child", None)
    breaks, features = shared("wgsl") + texts("wgsl") + [rest], "msl,gpu"
wrong = 0
for name, file, old, new, test, path in breaks:
    text = open(file, encoding="utf-8").read()
    if text.count(old) != 1:
        print(f"BREAK {name}: ERROR, its text is there {text.count(old)} times")
        wrong += 1
        continue
    open(file, "w", encoding="utf-8").write(text.replace(old, new))
    try:
        command = f"cargo test --locked --features {features} --test test_union_ramp_second_oracle {test} -- --exact --nocapture"
        out = subprocess.run(command.split(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace").stdout
    finally:
        open(file, "w", encoding="utf-8").write(text)
    red = re.search(r"^test result: FAILED\. 0 passed; 1 failed", out, re.M)
    seen = [(int(n), int(f)) for n, f in re.findall(rf"^(?:test .* \.\.\. )?{path}: (\d+) compared, (\d+) failed", out, re.M)] if path else []
    if not re.search(r"^running 1 test$", out, re.M):
        verdict = "ERROR, it did not build or run\n" + out[-1500:]
    elif red and (path is None or any(f for _, f in seen)):
        said = re.search(r"panicked at [^\n]*\n([^\n]*)", out)
        verdict = f"red, {seen if path else said and said.group(1)[:160]}"
    else:
        verdict = f"NOT SEEN, {seen}"
    wrong += not verdict.startswith("red")
    print(f"BREAK {name}: {verdict}", flush=True)
print(f"BREAKS {len(breaks)}, {wrong} not red")
sys.exit(1 if wrong or not breaks else 0)
