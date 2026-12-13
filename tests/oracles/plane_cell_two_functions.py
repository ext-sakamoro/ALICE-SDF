#!/usr/bin/env python3
"""Independent check of the scene in plane_cell.rs a_cell_where_two_distinct_functions_certify_is_split.

Planes on the unit-scale copy of the cell (the test scales by 0.2): a = 0.3 - x, b = (x + y + z - 0.6) / sqrt(3),
c = x - 0.65; f1 = min(b, max(a, c)), f2 = max(min(a, b), c). On an 81^3 grid of [0, 1]^3 it prints and checks:
the points where f1 and f2 differ, the sign mismatches there (must be 0), the least |f| there, the planes each
selects within one grid step of its zero set (must be all three), and per ordering of (a, b, c) the largest least gap
in the 0.2 cell (must be over EPS_SEAM / 4 = 0.0025 or under -0.0025). Exit 1 when a check fails, 2 when nothing was
compared. Uses only the standard library and none of the crate's code.
"""
import itertools
import math
import sys

R3 = math.sqrt(3.0)
N = 81
A = lambda p: 0.3 - p[0]
B = lambda p: (p[0] + p[1] + p[2] - 0.6) / R3
C = lambda p: p[0] - 0.65
F1 = lambda p: min(B(p), max(A(p), C(p)))
F2 = lambda p: max(min(A(p), B(p)), C(p))


def main() -> int:
    differ, mismatch, least, compared = 0, 0, math.inf, 0
    sel1, sel2 = set(), set()
    gap = {}
    h = 1.0 / (N - 1)
    for i, j, k in itertools.product(range(N), repeat=3):
        p = (i * h, j * h, k * h)
        v = (A(p), B(p), C(p))
        a, b = F1(p), F2(p)
        compared += 1
        if abs(a - b) > 1e-12:
            differ += 1
            least = min(least, abs(a), abs(b))
            if (a > 0) != (b > 0):
                mismatch += 1
        if abs(a) < h:
            sel1.add(min(range(3), key=lambda t: abs(v[t] - a)))
        if abs(b) < h:
            sel2.add(min(range(3), key=lambda t: abs(v[t] - b)))
        w = tuple(0.2 * x for x in v)
        for perm in itertools.permutations(range(3)):
            g = min(w[perm[1]] - w[perm[0]], w[perm[2]] - w[perm[1]])
            gap[perm] = max(gap.get(perm, -math.inf), g)
    if compared == 0:
        print("nothing compared")
        return 2
    print(f"compared {compared}, differ {differ}, sign mismatches {mismatch}, least |f| where they differ {least:.4f}")
    print(f"planes selected near the zero set: f1 {sorted(sel1)}, f2 {sorted(sel2)}")
    m = 0.01 / 4
    ok = differ > 0 and mismatch == 0 and least * 0.2 > m and sel1 == {0, 1, 2} and sel2 == {0, 1, 2}
    for perm, g in sorted(gap.items()):
        state = "occurs" if g > m else ("absent" if g < -m else "within m (refused)")
        ok = ok and state != "within m (refused)"
        print(f"ordering {perm} (lowest first): least gap {g:.4f} {state}")
    print("ok" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
