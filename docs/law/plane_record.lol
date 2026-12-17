# The plane-record law: what a record cell of the ASPL sidecar says at a point (s, d_b, the step bound).
# Proposed syntax: ALICE-LOL has no surface-record block yet. The statement is complete on its own: an evaluator written
# from this text and the ASPL bytes, without the crate, gives the crate's values bit for bit
# (scripts/plane_record_lol_eval.py does, tests/test_sheet_field_plane_lol.rs and scripts/plane_record_lol_gate.sh
# compare it with the march's reader).
#
# Arithmetic: IEEE 754 binary64, round to nearest even, every operation rounded once, in the order written
# (a + b + c = (a + b) + c; no fused multiply-add). sqrt is the correctly rounded square root.
# law_max(a, b): the larger; when a == b (so +0 and -0) the bitwise AND of the two; a NaN operand gives the other one.
# law_min(a, b): the smaller; when a == b the bitwise OR of the two; a NaN operand gives the other one.
# dot(u, v) = u.x * v.x + u.y * v.y + u.z * v.z.  length(v) = sqrt(dot(v, v)).
# cross(u, v) = (u.y * v.z - v.y * u.z, u.z * v.x - v.z * u.x, u.x * v.y - v.x * u.y).  normalize(v) = v * (1 / sqrt(dot(v, v))), per component.

plane_record {
  constants { EPS_SEAM 0.01; D_B_INSIDE -EPS_SEAM; D_B_OUTSIDE 2 * EPS_SEAM; OCT_MAX 4095; OFF_MAX 65535; D_MAX 6; BRICK 8
              MARGIN_K 5.5e-3; NORMAL_ANGLE_ERR 7.7e-4; RIM_PAIR_SIN_MIN 1 / 16777216 }

  input level_index per sheet per level {      # the field's level index (stored with the field, not in ASPL)
    lo  f32 x 3; h f32; nb u32 x 3             # level corner, cell size, bricks per axis
    index i32 per brick position               # brick position p = (bx * nb.y + by) * nb.z + bz; active number or -1
  }

  file aspl little_endian {
    magic "ASPL"; version u32 = 1; semantics 32 bytes; sheets u32
    per sheet {
      digest 32 bytes; levels u32
      per level { bricks u32; per brick { brick u32 (active number, ascending); mask u32 x 16; first u32 } }
      cells u32; offset u32 x cells; stream_bytes u32; stream bytes
    }
    record cells in order: level, brick, mask bit c = 0..511 with bit (c % 32) of word (c / 32) set
    cell c = cx * 64 + cy * 8 + cz; its tree is stream[offset[i] .. offset[i + 1]] (the last one to the stream's end)
  }

  cell_box(level, active brick k, cell c) {
    p = the brick position whose index is k; bx = p / (nb.y * nb.z); by = (p / nb.z) % nb.y; bz = p % nb.z
    g = (bx * 8 + cx, by * 8 + cy, bz * 8 + cz)
    h64 = f64(h); lo = f64(lo) + f64(g) * h64 per axis; hi = lo + h64 per axis
  }

  node in a box lo..hi {
    byte 0x80, child mask byte m (at least one bit): split; child k for each set bit k in ascending k, in that order
      child_box(k): mid = 0.5 * (lo + hi) per axis; axis x takes bit 2 of k, y bit 1, z bit 0; bit 0 = lo..mid, 1 = mid..hi
      a clear bit: the child box is empty (no surface crosses it)
    otherwise leaf: header byte (surface planes ns = bits 0-1, 1..3; rim planes nr = bits 2-3, 0..3)
      ns + nr plane codes of 5 bytes: v = b0 | b1 << 8 | b2 << 16; qx = v & 0xfff; qy = v >> 12; qd = b3 | b4 << 8
      combine byte; ns rim-combine bytes; nr pairing bytes (the surface plane each rim plane bounds)
  }

  plane(qx, qy, qd) in the leaf box lo..hi {
    c = 0.5 * (lo + hi) per axis; h = law_max(law_max(hi.x - lo.x, hi.y - lo.y), hi.z - lo.z)
    canonical: when qx is 0 or 4095, qy = max(qy, 4095 - qy); then when qy is 0 or 4095, qx = max(qx, 4095 - qx)
    x = qx / 4095 * 2 - 1; y = qy / 4095 * 2 - 1; z = 1 - |x| - |y|
    when z < 0: (x, y) = ((1 - |y|) * sign(x), (1 - |x|) * sign(y)), sign(v) = -1 when v < 0 else 1
    n = normalize((x, y, z)); e = (qd / 65535 * 2 - 1) * h; d = dot(n, c) + e
    value p(x) = dot(n, x) - d
  }

  combine code (5 bits) over values p0..p2 {
    kind = bits 0-2; a = bits 3-4 (kinds 5, 6); (b, c) = the two indices other than a, ascending
    0: p0                       1: law_max(p0, p1)                 2: law_min(p0, p1)
    3: law_max(law_max(p0, p1), p2)                                4: law_min(law_min(p0, p1), p2)
    5: law_max(pa, law_min(pb, pc))                                6: law_min(pa, law_max(pb, pc))
    selected plane (ties to the lower index):
      0: 0;  1, 3: the first index of the largest (strictly larger replaces);  2, 4: the first index of the smallest
      5: i = the smaller of (b, c) unless the other is strictly smaller; a when pa >= pi, else i
      6: i = the larger of (b, c) unless the other is strictly larger;  a when pa <= pi, else i
  }

  leaf value at x {
    s = combine(surface planes) at x
    j = the selected surface plane at x; side = rim-combine byte j bits 0-1
    d_b = D_B_INSIDE when side 0; D_B_OUTSIDE when side 1;
          when side 2: rim combine (byte j bits 2-6) over the rim planes paired with j, in file order, at x
  }

  rim combine code (the bits of `combine code`) over values p0..p2 of planes with normals n0..n2 {   # convex corners are round
    pair(i, j): c = dot(ni, nj); w = length(cross(ni, nj))
      when w >= RIM_PAIR_SIN_MIN and pj - c * pi > 0 and pi - c * pj > 0 (x is past the corner line of the two planes):
        the distance to that line = sqrt(num / w2), w2 = w * w
          c >= 0: num = (pi - pj) * (pi - pj) + 2 * (w2 / (1 + c)) * pi * pj
          c < 0:  num = (pi + pj) * (pi + pj) - 2 * (w2 / (1 - c)) * pi * pj
      otherwise law_max(pi, pj)
    0: p0                       1: pair(0, 1)                      2: law_min(p0, p1)
    3: law_max(law_max(pair(0, 1), pair(0, 2)), pair(1, 2))        4: law_min(law_min(p0, p1), p2)
    5: law_min(pair(a, b), pair(a, c))                             6: law_min(pa, pair(b, c))
  }

  band(h) {                                    # how far past its rim, in d_b, a record of a box with longest edge h accepts
    law_min(MARGIN_K * h, EPS_SEAM / 4) - (sqrt(3) * h * NORMAL_ANGLE_ERR + h / 32768)
  }

  value(cell, p) {                             # p: binary64 point
    x = (law_min(law_max(p.x, lo.x), hi.x), law_min(law_max(p.y, lo.y), hi.y), law_min(law_max(p.z, lo.z), hi.z))
    descend from the cell's tree in the cell box: at a split, k = (x.x >= mid.x) << 2 | (x.y >= mid.y) << 1 | (x.z >= mid.z)
      (a point on a split plane goes to the upper child), box = child_box(k)
    bd = law_max(law_min(law_min(law_min(a.x, a.y), a.z), law_min(law_min(b.x, b.y), b.z)), 0), a = x - lo, b = hi - x,
         lo..hi the box the descent ends in
    record leaf:  s, d_b as the leaf value at x; reach = law_min(|s|, bd); leaf = true
    empty box:    s = bd; d_b = D_B_OUTSIDE; reach = bd; leaf = false   # never accepts
    accepts a crossing at x when |s| <= tau_s and d_b <= band(h), h the longest edge of the leaf box lo..hi (as in
      `plane`), record leaf only (an empty box never accepts);
      tau_s = JUMP_S: the march reads records with tau_s bound to JUMP_S, the f32 0.02 as binary64 (0.0199999995529651...)
  }
}
