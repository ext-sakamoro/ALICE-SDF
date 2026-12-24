"""Break the arc bend in one place at a time; a test of the arc bend has to go red each time.

Temporary, not for main. Exit 1: a change no test sees, a change that does not compile, a text that
is not in the source exactly once, or tests that are not all green before the first change.
"""
import re
import subprocess
import sys

TOTAL = 28
RUN = ["cargo", "test", "--locked", "--no-fail-fast", "--features", "glsl,hlsl,blinkscript,jit,rust",
       "--test", "test_arc_bend_oracle"]
ARC, EVAL, SCALED = "src/transforms/arc_bend.rs", "src/eval/mod.rs", "src/eval/scaled.rs"
SHADER, OPT = "src/compiled/transpiler_common.rs", "src/optimize.rs"
CHANGES = [
    # where the node is connected
    ("eval reads the child unbent", EVAL, "Step::One(child, bend.back(point), NONE)", "Step::One(child, point, NONE)"),
    ("eval leaves the value law out", EVAL, "=> bend.finish(d, point),", "=> { let _ = bend; d }"),
    ("rest point unbent", EVAL, "=> eval_rest_point(child, bend.back(point))", "=> { let _ = bend; eval_rest_point(child, point) }", "ArcBend"),
    ("material unbent", EVAL, "=> eval_material(child, bend.back(point))", "=> { let _ = bend; eval_material(child, point) }", "ArcBend"),
    ("scaled reads the child unbent", SCALED, "eval_scaled(child, bend.back(point))", "eval_scaled(child, point)"),
    ("scaled leaves the ratio out", SCALED, "(ratio * s).law_min(f32::MAX)", "(0.0 * ratio + s).law_min(f32::MAX)"),
    ("optimize drops the bend", OPT, "=> optimize(child).arc_bend_cut_at_centre(*bend)", "=> { let _ = bend; optimize(child) }"),
    ("shaders read the child unbent", SHADER, "let child_point = at.point.clone();", "let child_point = point_var.to_owned();"),
    ("shaders leave the value law out", SHADER, "this.emit_arc_bend_value(bend, &at, &dc, code)", "{ this.emit_arc_bend_value(bend, &at, &dc, code); dc }"),
    # the law itself
    ("wrong height in the arc", ARC, "(2.0 - k * y) / (1.0 + q)", "(2.0 - 1.01 * k * y) / (1.0 + q)"),
    ("the other piece is not looked at", ARC, "if at.other < v {", "if at.other < v && at.other > 1e30 {"),
    ("no clearance", ARC, "clear: depth.law_max(-inward).law_max(0.0)", "clear: 0.0 * depth.law_max(-inward).law_max(0.0)"),
    ("not cut at the centre", ARC, "if child < above { above }", "if child < above && above > 1e30 { above }"),
    ("every child clears the centre", ARC, ".lo > 0.0", ".lo > -1e30"),
    ("GLSL angle", "src/compiled/glsl/transpiler.rs", "(1.5707964 + r) : (1.5707964 - r)", "(1.5707964 + r) : (1.5707964 + r)"),
    ("HLSL angle", "src/compiled/hlsl/transpiler.rs", "(1.5707964 + r) : (1.5707964 - r)", "(1.5707964 + r) : (1.5707964 + r)"),
]


def tests():
    out = subprocess.run(RUN, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace").stdout
    ends = re.findall(r"^test (\S+) \.\.\. .*?(ok|FAILED)$", out, re.M)
    end = re.search(r"^test result: \w+\. (\d+) passed; (\d+) failed", out, re.M)
    return out, (int(end[1]), int(end[2])) if end else None, sorted(n for n, r in ends if r == "FAILED")


out, end, red = tests()
print("before:", end, red, flush=True)
if end != (TOTAL, 0):
    print(out[-3000:])
    sys.exit(1)
wrong = 0
for name, path, old, new, *near in CHANGES:
    with open(path, encoding="utf-8") as f:
        text = f.read()
    lines = [i for i, line in enumerate(text.split("\n")) if old in line and all(n in line for n in near)]
    if len(lines) != 1:
        print(f"UNREADABLE {name}: {len(lines)} places", flush=True)
        wrong += 1
        continue
    changed = text.split("\n")
    changed[lines[0]] = changed[lines[0]].replace(old, new)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(changed))
    out, end, red = tests()
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    if end is None or sum(end) != TOTAL:
        print(f"NOT RUN {name}: {end}\n" + "\n".join(re.findall(r"^error.*(?:\n.*){0,6}", out, re.M)[:2]), flush=True)
        wrong += 1
    elif end[1] == 0:
        print(f"NOT SEEN {name}", flush=True)
        wrong += 1
    else:
        print(f"RED {name}: {end[1]} {red}", flush=True)
print(f"VERDICT {len(CHANGES)} changes, {wrong} not seen, not run or unreadable")
sys.exit(1 if wrong or not CHANGES else 0)
