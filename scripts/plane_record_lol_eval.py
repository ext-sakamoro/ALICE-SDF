#!/usr/bin/env python3
"""The plane-record law (docs/law/plane_record.lol) evaluated from the statement and the ASPL bytes alone.

Written from the statement's text, not from the crate: it parses the ASPL file, decodes each record cell's tree in its
cell box, and computes s, d_b, the step bound and the leaf flag at every point that
tests/test_sheet_field_plane_lol.rs wrote (with ALICE_SDF_LOL_DIR set), then compares them with the march's values bit
for bit. Both sides are IEEE binary64 operations in the order the statement writes, so the tolerance is 0.

Fails when: a directory holds no scene, a scene holds no point or no point in a record leaf, any value differs in one
bit. Prints per scene the points compared, in record leaves, in empty boxes and clamped, and over all scenes the census
of combine kinds and rim sides in the files (every one of the 7 combine kinds and the 3 rim sides must appear, and at
least one split).

--mutant NAME evaluates a wrong clause (no_clamp, lower_child, plain_minmax, select_last, no_bd_term, rim_any_plane,
centre_lo, accept_tau_double, accept_any_db, accept_eps_seam, band_of_cell, sharp_corner): the gate script runs each
and expects a failure. Two clauses are reached only by a tie (plain_minmax: a max
or min of +0 and -0; select_last: two planes at one value); the census prints how many ties the points met, and the
gate requires those two mutants to fail only when their tie count is not 0 (it prints them as unreached otherwise).

Usage: plane_record_lol_eval.py <dir> [--mutant NAME]
"""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

EPS_SEAM = 0.01
# tau_s of the acceptance: the march reads records with tau_s = JUMP_S, the f32 0.02 as binary64
TAU_S = struct.unpack("<f", struct.pack("<f", 0.02))[0]
D_B_INSIDE = -EPS_SEAM
D_B_OUTSIDE = 2.0 * EPS_SEAM
OCT_MAX = 4095.0
OFF_MAX = 65535.0
MARGIN_K = 5.5e-3
NORMAL_ANGLE_ERR = 7.7e-4
RIM_PAIR_SIN_MIN = 1.0 / 16777216.0
D_MAX = 6
BRICK = 8
MUTANTS = (
    "no_clamp",
    "lower_child",
    "plain_minmax",
    "select_last",
    "no_bd_term",
    "rim_any_plane",
    "centre_lo",
    "accept_tau_double",
    "accept_any_db",
    "accept_eps_seam",
    "band_of_cell",
    "sharp_corner",
)
MUTANT = ""
# convex pairs evaluated past their corner line
ROUND = [0]
# ties the law resolves by a rule a plain comparison would not: max/min of +0 and -0, and two planes at one value
TIES = {"signed zero": 0, "plane": 0}
# the mutant whose clause only a tie reaches
TIE_MUTANT = {"plain_minmax": "signed zero", "select_last": "plane"}


def bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def from_bits(b: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", b))[0]


def f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b))[0]


def law_max(a: float, b: float) -> float:
    if MUTANT == "plain_minmax":
        return max(a, b)
    if math.isnan(a):
        return b
    if math.isnan(b):
        return a
    if a == b:
        TIES["signed zero"] += bits(a) != bits(b)
        return from_bits(bits(a) & bits(b))
    return a if a > b else b


def law_min(a: float, b: float) -> float:
    if MUTANT == "plain_minmax":
        return min(a, b)
    if math.isnan(a):
        return b
    if math.isnan(b):
        return a
    if a == b:
        TIES["signed zero"] += bits(a) != bits(b)
        return from_bits(bits(a) | bits(b))
    return a if a < b else b


def dot(u, v) -> float:
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def cross(u, v):
    return (u[1] * v[2] - v[1] * u[2], u[2] * v[0] - v[2] * u[0], u[0] * v[1] - v[0] * u[1])


def normalize(v):
    r = 1.0 / math.sqrt(dot(v, v))
    return (v[0] * r, v[1] * r, v[2] * r)


def sign(v: float) -> float:
    return -1.0 if v < 0.0 else 1.0


class Reader:
    def __init__(self, b: bytes) -> None:
        self.b, self.i = b, 0

    def take(self, n: int) -> bytes:
        if self.i + n > len(self.b):
            raise ValueError("short file")
        out = self.b[self.i : self.i + n]
        self.i += n
        return out

    def u8(self) -> int:
        return self.take(1)[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]


def parse_aspl(b: bytes):
    """[(levels: [[(active brick, mask)]], streams: [bytes])] per sheet, as the statement's `file aspl` block."""
    r = Reader(b)
    if r.take(4) != b"ASPL" or r.u32() != 1:
        raise ValueError("not ASPL version 1")
    r.take(32)
    sheets = []
    for _ in range(r.u32()):
        r.take(32)
        levels = []
        for _ in range(r.u32()):
            bricks = []
            for _ in range(r.u32()):
                brick = r.u32()
                mask = [r.u32() for _ in range(16)]
                r.u32()  # first
                bricks.append((brick, mask))
            levels.append(bricks)
        cells = r.u32()
        offs = [r.u32() for _ in range(cells)]
        n = r.u32()
        stream = r.take(n)
        ends = offs[1:] + [n]
        sheets.append((levels, [stream[a:e] for a, e in zip(offs, ends)]))
    if r.i != len(b):
        raise ValueError("bytes after the last sheet")
    return sheets


def cell_keys(levels):
    out = []
    for li, bricks in enumerate(levels):
        for brick, mask in bricks:
            for c in range(BRICK**3):
                if mask[c // 32] >> (c % 32) & 1:
                    out.append((li, brick, c))
    return out


def cell_box(lv, k: int, c: int):
    nb = lv["nb"]
    p = lv["index"].index(k)
    bxyz = (p // (nb[1] * nb[2]), (p // nb[2]) % nb[1], p % nb[2])
    cxyz = (c // 64, (c // 8) % 8, c % 8)
    h = f32(lv["h"])
    lo = tuple(f32(lv["lo"][a]) + float(bxyz[a] * 8 + cxyz[a]) * h for a in range(3))
    return lo, tuple(lo[a] + h for a in range(3))


def child_box(lo, hi, k: int):
    mid = tuple(0.5 * (lo[a] + hi[a]) for a in range(3))
    clo, chi = [], []
    for a, bit in ((0, 2), (1, 1), (2, 0)):
        if k >> bit & 1:
            clo.append(mid[a])
            chi.append(hi[a])
        else:
            clo.append(lo[a])
            chi.append(mid[a])
    return tuple(clo), tuple(chi)


def canonical(qx: int, qy: int):
    top = 4095
    if qx in (0, top):
        qy = max(qy, top - qy)
    if qy in (0, top):
        qx = max(qx, top - qx)
    return qx, qy


def edge(lo, hi) -> float:
    return law_max(law_max(hi[0] - lo[0], hi[1] - lo[1]), hi[2] - lo[2])


def band(h: float) -> float:
    if MUTANT == "accept_eps_seam":
        return EPS_SEAM
    return law_min(MARGIN_K * h, EPS_SEAM / 4.0) - (math.sqrt(3.0) * h * NORMAL_ANGLE_ERR + h / 32768.0)


def plane(code, lo, hi):
    qx, qy, qd = code
    if MUTANT == "centre_lo":
        c = lo
    else:
        c = tuple(0.5 * (lo[a] + hi[a]) for a in range(3))
    h = edge(lo, hi)
    qx, qy = canonical(qx, qy)
    x = qx / OCT_MAX * 2.0 - 1.0
    y = qy / OCT_MAX * 2.0 - 1.0
    z = 1.0 - abs(x) - abs(y)
    if z < 0.0:
        x, y = (1.0 - abs(y)) * sign(x), (1.0 - abs(x)) * sign(y)
    n = normalize((x, y, z))
    e = (qd / OFF_MAX * 2.0 - 1.0) * h
    return n, dot(n, c) + e


def combine_parts(code: int):
    kind, a = code & 7, code >> 3 & 3
    if kind > 6 or code >> 5:
        raise ValueError(f"combine code {code}")
    b, c = [i for i in range(3) if i != a]
    return kind, a, b, c


def combine(code: int, p) -> float:
    kind, a, b, c = combine_parts(code)
    if kind == 0:
        return p[0]
    if kind == 1:
        return law_max(p[0], p[1])
    if kind == 2:
        return law_min(p[0], p[1])
    if kind == 3:
        return law_max(law_max(p[0], p[1]), p[2])
    if kind == 4:
        return law_min(law_min(p[0], p[1]), p[2])
    if kind == 5:
        return law_max(p[a], law_min(p[b], p[c]))
    return law_min(p[a], law_max(p[b], p[c]))


def rim_combine(code: int, p, n) -> float:
    """The combine of rim planes: as `combine`, with every convex pair round past its corner line."""
    kind, a, b, c = combine_parts(code)

    def pair(i: int, j: int) -> float:
        cs, w = dot(n[i], n[j]), math.sqrt(dot(cross(n[i], n[j]), cross(n[i], n[j])))
        if not (w >= RIM_PAIR_SIN_MIN and p[j] - cs * p[i] > 0.0 and p[i] - cs * p[j] > 0.0):
            return law_max(p[i], p[j])
        ROUND[0] += 1
        if MUTANT == "sharp_corner":
            return law_max(p[i], p[j])
        w2 = w * w
        if cs >= 0.0:
            num = (p[i] - p[j]) * (p[i] - p[j]) + 2.0 * (w2 / (1.0 + cs)) * p[i] * p[j]
        else:
            num = (p[i] + p[j]) * (p[i] + p[j]) - 2.0 * (w2 / (1.0 - cs)) * p[i] * p[j]
        return math.sqrt(num / w2)

    if kind == 1:
        return pair(0, 1)
    if kind == 3:
        return law_max(law_max(pair(0, 1), pair(0, 2)), pair(1, 2))
    if kind == 5:
        return law_min(pair(a, b), pair(a, c))
    if kind == 6:
        return law_min(p[a], pair(b, c))
    return combine(code, p)


def arg(ks, p, larger: bool) -> int:
    best = ks[0]
    TIES["plane"] += any(p[k] == p[ks[0]] for k in ks[1:])
    for k in ks:
        if MUTANT == "select_last":
            if (p[k] >= p[best]) if larger else (p[k] <= p[best]):
                best = k
        elif (p[k] > p[best]) if larger else (p[k] < p[best]):
            best = k
    return best


def selected(code: int, p) -> int:
    kind, a, b, c = combine_parts(code)
    if kind == 0:
        return 0
    if kind in (1, 3):
        return arg(list(range(2 if kind == 1 else 3)), p, True)
    if kind in (2, 4):
        return arg(list(range(2 if kind == 2 else 3)), p, False)
    if kind == 5:
        i = arg([b, c], p, False)
        return a if p[a] >= p[i] else i
    i = arg([b, c], p, True)
    return a if p[a] <= p[i] else i


def parse_node(r: Reader, lo, hi, depth: int, census):
    head = r.u8()
    if head == 0x80:
        if depth >= D_MAX:
            raise ValueError("depth over D_MAX")
        census["splits"] += 1
        mask = r.u8()
        kids = [None] * 8
        for k in range(8):
            if mask >> k & 1:
                clo, chi = child_box(lo, hi, k)
                kids[k] = parse_node(r, clo, chi, depth + 1, census)
        return ("split", kids)
    ns, nr = head & 3, head >> 2 & 3
    if head >> 4 or not 1 <= ns <= 3:
        raise ValueError(f"leaf header {head}")

    def code():
        b = r.take(5)
        v = b[0] | b[1] << 8 | b[2] << 16
        return (v & 0xFFF, v >> 12, b[3] | b[4] << 8)

    surf = [plane(code(), lo, hi) for _ in range(ns)]
    rims = [plane(code(), lo, hi) for _ in range(nr)]
    cb = r.u8()
    rc = [r.u8() for _ in range(ns)]
    pairing = [r.u8() for _ in range(nr)]
    census["kind", combine_parts(cb)[0]] += 1
    for x in rc:
        census["side", x & 3] += 1
    return ("leaf", surf, cb, rc, list(zip(pairing, rims)))


def leaf_value(leaf, x):
    _, surf, cb, rc, rims = leaf
    p = [dot(n, x) - d for n, d in surf]
    s = combine(cb, p)
    j = selected(cb, p)
    side = rc[j] & 3
    tag = (combine_parts(cb)[0], side)
    if side == 0:
        return s, D_B_INSIDE, tag
    if side == 1:
        return s, D_B_OUTSIDE, tag
    own = [pl for sp, pl in rims if MUTANT == "rim_any_plane" or sp == j]
    q = [dot(n, x) - d for n, d in own]
    return s, rim_combine(rc[j] >> 2 & 31, q, [n for n, _ in own]), tag


def value(tree, lo, hi, pt):
    if MUTANT == "no_clamp":
        x = pt
    else:
        x = tuple(law_min(law_max(pt[a], lo[a]), hi[a]) for a in range(3))
    cell_h = edge(lo, hi)
    node = tree
    while node is not None and node[0] == "split":
        mid = tuple(0.5 * (lo[a] + hi[a]) for a in range(3))
        if MUTANT == "lower_child":
            up = [x[a] > mid[a] for a in range(3)]
        else:
            up = [x[a] >= mid[a] for a in range(3)]
        k = int(up[0]) << 2 | int(up[1]) << 1 | int(up[2])
        lo, hi = child_box(lo, hi, k)
        node = node[1][k]
    a = tuple(x[i] - lo[i] for i in range(3))
    b = tuple(hi[i] - x[i] for i in range(3))
    bd = law_max(law_min(law_min(law_min(a[0], a[1]), a[2]), law_min(law_min(b[0], b[1]), b[2])), 0.0)
    if node is None:
        return bd, D_B_OUTSIDE, bd, 0, None, 0.0
    s, db, tag = leaf_value(node, x)
    reach = abs(s) if MUTANT == "no_bd_term" else law_min(abs(s), bd)
    return s, db, reach, 1, tag, cell_h if MUTANT == "band_of_cell" else edge(lo, hi)


def accepts(got) -> int:
    """The acceptance of a crossing at the point: a record leaf with |s| <= tau_s and d_b <= band(h), h the leaf box's
    longest edge; never in an empty box."""
    s, db, _, leaf, _, h = got
    if not leaf:
        return 0
    tau = 2.0 * TAU_S if MUTANT == "accept_tau_double" else TAU_S
    if abs(s) <= tau and (MUTANT == "accept_any_db" or db <= band(h)):
        return 1
    got_leaf_refused[0] += 1
    return 0


total_accepted, total_refused, got_leaf_refused = [0], [0], [0]


def run(d: Path) -> tuple[list[str], dict]:
    errors: list[str] = []
    census: dict = {"splits": 0}
    for k in range(7):
        census["kind", k] = 0
        census["point kind", k] = 0
    for s in range(3):
        census["side", s] = 0
        census["point side", s] = 0
    scenes = sorted(d.glob("*.json"))
    if not scenes:
        return [f"{d}: no scene"], census
    for sj in scenes:
        meta = json.loads(sj.read_text(encoding="utf-8"))
        name = meta["scene"]
        levels, streams = parse_aspl((d / meta["aspl"]).read_bytes())[0]
        keys = cell_keys(levels)
        if len(keys) != len(streams):
            errors.append(f"{name}: {len(keys)} cell keys for {len(streams)} trees")
            continue
        trees = []
        for (li, brick, c), st in zip(keys, streams):
            lo, hi = cell_box(meta["levels"][li], brick, c)
            r = Reader(st)
            trees.append((parse_node(r, lo, hi, 0, census), lo, hi))
            if r.i != len(st):
                errors.append(f"{name}: a tree ends before its stream")
        compared = leaf = empty = clamped = differ = accepted = 0
        first = None
        for row in meta["points"]:
            k, px, py, pz, sb, db, rb, lf = row
            tree, lo, hi = trees[k]
            pt = (from_bits(px), from_bits(py), from_bits(pz))
            clamped += any(pt[a] < lo[a] or pt[a] > hi[a] for a in range(3))
            got = value(tree, lo, hi, pt)
            want = (sb, db, rb, lf)
            acc = accepts(got)
            have = (bits(got[0]), bits(got[1]), bits(got[2]), got[3] | acc << 1)
            accepted += acc
            compared += 1
            if got[4] is not None:
                census["point kind", got[4][0]] += 1
                census["point side", got[4][1]] += 1
            leaf += got[3]
            empty += 1 - got[3]
            if have != want:
                differ += 1
                if first is None:
                    first = f"cell {k} at {pt}: law {got} vs march {tuple(from_bits(w) for w in want[:3]) + (lf,)}"
        print(
            f"lol eval {name}: {compared} points compared, {leaf} in record leaves, {empty} in empty boxes, "
            f"{clamped} clamped, {accepted} accepting a crossing, {differ} differ"
        )
        if compared == 0:
            errors.append(f"{name}: 0 points compared")
        if leaf == 0:
            errors.append(f"{name}: no point in a record leaf")
        total_accepted[0] += accepted
        total_refused[0] += got_leaf_refused[0]
        got_leaf_refused[0] = 0
        if differ:
            errors.append(f"{name}: {differ} of {compared} points differ, first {first}")
    return errors, census


def main(argv: list[str]) -> int:
    global MUTANT
    args = argv[1:]
    if "--mutant" in args:
        i = args.index("--mutant")
        MUTANT = args[i + 1]
        if MUTANT not in MUTANTS:
            print(f"unknown mutant {MUTANT}", file=sys.stderr)
            return 2
        del args[i : i + 2]
    if len(args) != 1:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    errors, census = run(Path(args[0]))
    kinds = " ".join(f"{k}:{census['kind', k]}" for k in range(7))
    sides = " ".join(f"{s}:{census['side', s]}" for s in range(3))
    pkinds = " ".join(f"{k}:{census['point kind', k]}" for k in range(7))
    psides = " ".join(f"{s}:{census['point side', s]}" for s in range(3))
    print(f"lol eval census: records by combine kind {kinds}; by rim side {sides}; splits {census['splits']}")
    print(f"lol eval census: acceptance {total_accepted[0]} points accept, {total_refused[0]} leaf points refuse")
    print(f"lol eval census: convex rim pairs past their corner line {ROUND[0]}")
    print(f"lol eval census: ties signed zero {TIES['signed zero']} plane {TIES['plane']}")
    print(f"lol eval census: points by combine kind {pkinds}; by selected plane's rim side {psides}")
    if not errors:
        if total_accepted[0] == 0 or total_refused[0] == 0:
            errors.append("the acceptance is not exercised both ways (accepting and refusing leaf points)")
        errors += [f"combine kind {k}: no point evaluated in it" for k in range(7) if census["point kind", k] == 0]
        errors += [f"rim side {s}: no point evaluated in it" for s in range(3) if census["point side", s] == 0]
        if ROUND[0] == 0:
            errors.append("no point past a convex rim corner")
        if census["splits"] == 0:
            errors.append("no split in any record cell")
    for e in errors:
        print(f"::error::plane record law: {e}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
