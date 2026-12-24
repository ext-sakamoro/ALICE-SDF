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
EVAL = "src/eval/mod.rs"
BOX = "src/interval.rs"
TEXT = {n: f"src/compiled/{n}/transpiler.rs" for n in ("glsl", "hlsl", "wgsl")}
VALUE = "the_value_in_every_language"
MATERIAL = "the_material_follows_the_moved_child"
REST = "the_rest_point_follows_the_moved_child"
SLOPE = "the_slope_stays_under_the_bound"
BOXES = "the_interval_holds_every_value"
GRADIENT = "the_gradient_is_the_slope_of_the_law"
RANGE = "laws_out_of_range_are_refused"
PLAIN = "without_added_width_it_is_the_plain_blend"
STORED = "stored_and_read_back"
ORDER = "let ordered = data.k0 >= 0.0 && data.k1 >= data.k0 && data.k1.is_finite();"
NEAR = """        let near = a.law_min(sunk(b, s));
        let x = (a - b - s).abs();
        if blends(x, k) {
"""
K = "let k = k0 + (k1 - k0) * (1.0 - cut * step(r[1])) * step(r[0]);"
S = "let s = share * (k - k0) * step(left);"
KT = "{k0} + {widening} * (1.0 - {cut} * {n}) * {m}"
ST = "{share} * ({k} - {k0}) * {left}"
CALL = "alice_union_ramp({d_a}, {d_b}, {k}, {s})"
REST_OLD = "if ramp.takes_first(eval(a, point), eval(b, point), point) {\n                eval_rest_point(a, point)"
REST_NEW = REST_OLD.replace("point) {", "point) && eval(a, point) <= eval(b, point) {")
cpu = [
    ("cut left out", LAW, K, "let k = k0 + (k1 - k0) * step(r[0]);", VALUE, "eval"),
    ("fade left out", LAW, S, "let s = share * (k - k0);", VALUE, "eval"),
    ("fade the other way", LAW, "let left = 1.0 - self.fade.at(p);", "let left = self.fade.at(p);", VALUE, "eval"),
    ("share left out", LAW, S, "let s = (k - k0) * step(left);", VALUE, "eval"),
    ("choice without the move", LAW, "a <= sunk(b, self.at(p).s)", "{ let _ = p; a <= b }", MATERIAL, None),
    ("bound without the fade", LAW, "up(share.law_max(DEEPEST) * of_width + of_fade),", "{ let _ = of_fade; up(share.law_max(DEEPEST) * of_width) },", "the_slope_stays_under_the_bound", None),
    ("bound without the back ramp", LAW, "(self.place.slope() + cut * self.back.slope())", "(self.place.slope() + 0.0 * cut * self.back.slope())", "the_slope_stays_under_the_bound", None),
    ("interval without the move", LAW, "let sharp = a.min(b + s);", "let sharp = { let _ = s; a.min(b) };", "the_interval_holds_every_value", None),
    ("gradient without the fade", LAW, "- self.fade.g * (share * (k - k0) * step_slope(left))", "- self.fade.g * (0.0 * (k - k0) * step_slope(left))", "the_gradient_is_the_slope_of_the_law", None),
    ("step linear", LAW, "    t * t * (3.0 - 2.0 * t)\n", "    t\n", VALUE, "eval"),
    ("place ramp left out", LAW, K, K.replace(" * step(r[0])", ""), VALUE, "eval"),
    ("moved by the whole width", LAW, S, S.replace("(k - k0)", "k"), VALUE, "eval"),
    ("moved outward", LAW, S, S.replace("(k - k0)", "(k0 - k)"), VALUE, "eval"),
    ("first child moved", LAW, NEAR, NEAR.replace("a.law_min(sunk(b, s))", "sunk(a, s).law_min(b)").replace("a - b - s", "a + s - b"), VALUE, "eval"),
    ("first width in the kernel", LAW, NEAR, NEAR.replace("if blends", "let k = self.data.k0;\n        if blends"), VALUE, "eval"),
    ("sign of zero lost", LAW, "    if s == 0.0 {\n        b\n    } else {\n        b + s\n    }\n", "    b + s\n", PLAIN, None),
    ("negative width let in", LAW, ORDER, ORDER.replace("data.k0 >= 0.0 && ", ""), RANGE, None),
    ("falling width let in", LAW, ORDER, ORDER.replace("data.k1 >= data.k0 && ", ""), RANGE, None),
    ("falling width let in from a file", LAW, ORDER, ORDER.replace("data.k1 >= data.k0 && ", ""), STORED, None),
    ("no largest width", LAW, "if data.k1 > MOST_WIDTH {", "if data.k1 > MOST_WIDTH && data.k1 < 0.0 {", RANGE, None),
    ("no limit of the share", LAW, "if !(0.0..=1.0).contains(&data.share) {", "if !(-9.0..=9.0).contains(&data.share) {", RANGE, None),
    ("no limit of the cut", LAW, "if !(0.0..=1.0).contains(&data.cut) {", "if !(-9.0..=9.0).contains(&data.cut) {", RANGE, None),
    ("no limit of a ramp's size", LAW, "if !held {", "if !held && length.is_nan() {", RANGE, None),
    ("bound without the depth, first child", LAW, "up(DEEPEST * of_width)", "up(0.0 * of_width)", SLOPE, None),
    ("bound without the depth, second child", LAW, "share.law_max(DEEPEST) * of_width", "share * of_width", SLOPE, None),
    ("bounds of the children swapped", BOX, "let (ka, kb) = ramp.added_slopes();", "let (kb, ka) = ramp.added_slopes();", SLOPE, None),
    ("rest point without the move", EVAL, REST_OLD, REST_NEW, REST, None),
    ("gradient without the width", LAW, "- grad_k * (inner", "- grad_k * (0.0 * inner", GRADIENT, None),
    ("interval without the depth", LAW, "sharp.lo - deepest", "sharp.lo - 0.0 * deepest", BOXES, None),
    ("interval with the first width", LAW, "(added + Interval::point(k0)).hi", "(added * 0.0 + Interval::point(k0)).hi", BOXES, None),
    ("second child read twice", EVAL, "SdfNode::SmoothUnionRamp { ramp, .. } => ramp.blend(d1, d2, point),", "SdfNode::SmoothUnionRamp { ramp, b, .. } => ramp.blend(d1, eval(b, point), point),", "each_child_is_read_once", None),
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


def texts(name, *paths):
    return [(f"{n} in {name}", TEXT[name], a, b, VALUE, paths) for n, a, b in helpers]


# one language alone: its text is made from another one's, so only that step is changed
blink = ("BlinkScript alone", "src/compiled/blinkscript/transpiler.rs", "source: hlsl.source,", 'source: hlsl.source.replace("w = b + s;", "w = b - s;"),', VALUE, None)
metal = ("MSL alone", "src/compiled/msl/transpiler.rs", "naga::front::wgsl::parse_str(wgsl)", 'naga::front::wgsl::parse_str(&wgsl.replace("w = b + s;", "w = b - s;"))', VALUE, ("msl",))
ALONE = {"BlinkScript alone": ("eval", "glsl", "hlsl"), "MSL alone": ("eval", "wgsl")}
if sys.argv[1] == "cpu":
    breaks, features = cpu + shared("glsl") + texts("glsl", "glsl") + texts("hlsl", "hlsl", "blinkscript") + [blink], "glsl,hlsl,blinkscript"
else:
    rest = ("rest point without the move", ALL, "if ({da} <= {sunk})", "if ({da} <= {db})", "the_wgsl_rest_point_follows_the_moved_child", None)
    breaks, features = shared("wgsl") + texts("wgsl", "wgsl", "msl") + [metal, rest], "msl,gpu"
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
    said = re.search(r"panicked at [^\n]*\n([^\n]*)", out)
    said = said and said.group(1)[:160]
    lines = {l: (int(n), int(f)) for l, n, f in re.findall(r"^(?:test .* \.\.\. )?(\w+): (\d+) compared, (\d+) failed", out, re.M)}
    paths = (path,) if isinstance(path, str) else path or ()
    seen = {l: lines.get(l, (0, 0)) for l in paths}
    whole = {l: lines.get(l, (0, 1)) for l in ALONE.get(name, ())}
    if not re.search(r"^running 1 test$", out, re.M):
        verdict = "ERROR, it did not build or run\n" + out[-1500:]
    elif red and all(f for _, f in seen.values()) and all(n and not f for n, f in whole.values()):
        verdict = f"red, {seen or said}" + (f", the others whole {whole}" if whole else "")
    else:
        verdict = f"NOT SEEN, {seen}, {whole}, {said}"
    wrong += not verdict.startswith("red")
    print(f"BREAK {name}: {verdict}", flush=True)
print(f"BREAKS {len(breaks)}, {wrong} not red")
sys.exit(1 if wrong or not breaks else 0)
