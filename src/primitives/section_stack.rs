//! A stack of planar closed-loop sections along an axis (local Y), any topology per level.
//!
//! Each level `i` holds one or more closed loops in the (x, z) plane at height `levels[i]`. The 2D
//! signed distance `d_i(x, z)` takes the nearest edge of all the level's loops and the sign by even-odd
//! crossing parity over them, so a level may hold several separate loops, loops inside loops, or
//! loops that merge or split from one level to the next. Between two levels the field interpolates
//! the two 2D distances linearly in y; beyond the first and last level it is combined with the
//! distance past the end like an extrusion. The result is divided by a Lipschitz bound
//! `L = sqrt(1 + G²)` computed at construction, so the field never overstates the distance to its own
//! zero set.
//!
//! ## The bound
//!
//! In the plane the interpolated field has `|∇_xz f| ≤ 1` (a convex combination of two 1-Lipschitz
//! distances). Along the axis its slope is `(d_{i+1}(q) − d_i(q)) / Δy`, so `G = max_i M_i / Δy_i`
//! with `M_i ≥ sup_q |d_{i+1}(q) − d_i(q)|` the signed distances' largest difference. The boundaries'
//! Hausdorff distance `H` alone does not bound it: where `q` is inside one level's loops and outside
//! the other's the difference is `|d_i| + |d_{i+1}|` (a loop inside a loop at one level only differs
//! by about 2 at its centre while `H` is the loops' gap). `M_i` is taken as:
//!
//! * where `q` is outside both levels' loops or inside both, `|d_{i+1} − d_i|` is the difference of the
//!   distances to the two boundaries, at most `H` ([`boundary_hausdorff_bound`]);
//! * the rest (inside exactly one) lies in the union of the two levels' bounding boxes. There
//!   `d_{i+1} − d_i` is 2-Lipschitz (each `d` is 1-Lipschitz: the distance to the edges, with the sign
//!   flipping only on an edge, where it is 0), so its largest magnitude on a grid of pitch `s` that
//!   includes the box's edges, plus `√2·s` (the distance to the nearest node, `s/√2`, twice), bounds it
//!   over the box ([`signed_difference_bound`], computed in f64 and rounded up).
//!
//! `M_i` is the larger of the two.
//!
//! Author: Moroya Sakamoto

use crate::compiled::real::LawMinMax;
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

/// Sampling step (m) of the boundaries when bounding the Hausdorff distance between two levels; the
/// bound adds half of it, so it is an upper bound, never an estimate
pub const SECTION_STACK_SAMPLE: f32 = 0.0005;

/// A stack of planar closed-loop sections along local Y
///
/// Loading recomputes the bound from the levels and loops and uses it; the stored `lipschitz` is read
/// for the format but never used (a smaller stored value would overstate the distance and let sphere
/// tracing step through the surface). A tree stored before the bound counted the signed distances'
/// difference (2026-12) loads with the corrected, larger bound and is written back with it; its
/// `tree_hash` (a Debug fold, not stable across versions) changes with it.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SectionStack {
    /// Heights of the levels (strictly increasing, at least 2)
    pub levels: Vec<f32>,
    /// Per level, its closed loops in the (x, z) plane (each at least 3 vertices)
    pub loops: Vec<Vec<Vec<Vec2>>>,
    /// The Lipschitz bound of the interpolated field (≥ 1), computed at construction
    pub lipschitz: f32,
}

/// The stored form of a [`SectionStack`], checked on load
#[derive(Deserialize)]
struct SectionStackStored {
    levels: Vec<f32>,
    loops: Vec<Vec<Vec<Vec2>>>,
    lipschitz: f32,
}

/// Read a stack through its checks ([`SectionStack::new`]; the bound is recomputed, the stored one is
/// not used)
///
/// # Errors
///
/// The data does not parse, a check refuses it, or the stored bound differs
#[allow(
    clippy::disallowed_methods,
    reason = "stored form other-type: the stack is read as a field of an SdfNode, whose stored tree goes through the checked loader"
)]
// ALLOW-UNWIRED: called by the derived Deserialize of SdfNode through #[serde(deserialize_with = "crate::primitives::section_stack::deserialize_stack")]
pub fn deserialize_stack<'de, D: serde::Deserializer<'de>>(d: D) -> Result<SectionStack, D::Error> {
    SectionStack::try_from(SectionStackStored::deserialize(d)?).map_err(serde::de::Error::custom)
}

impl TryFrom<SectionStackStored> for SectionStack {
    type Error = String;
    fn try_from(v: SectionStackStored) -> Result<Self, String> {
        // the stored bound is part of the format only: the recomputed one is always the one used, so a
        // smaller (tampered, or written by the bound before 2026-12) value cannot overstate the distance
        let _stored = v.lipschitz;
        Self::new(v.levels, v.loops)
    }
}

/// The 2D signed distance to a set of closed loops: the nearest edge of any loop, negative inside an
/// odd number of loops (even-odd rule)
#[must_use]
pub fn sdf_loops_2d(q: Vec2, loops: &[Vec<Vec2>]) -> f32 {
    let mut d = f32::INFINITY;
    let mut s = 1.0_f32;
    for v in loops {
        let n = v.len();
        let mut j = n - 1;
        for i in 0..n {
            let e = v[j] - v[i];
            let w = q - v[i];
            let ee = e.dot(e);
            let b = if ee > 0.0 {
                w - e * (w.dot(e) / ee).clamp(0.0, 1.0)
            } else {
                w
            };
            d = d.law_min(b.dot(b));
            let c = [q.y >= v[i].y, q.y < v[j].y, e.x * w.y > e.y * w.x];
            if c.iter().all(|x| *x) || c.iter().all(|x| !*x) {
                s = -s;
            }
            j = i;
        }
    }
    s * d.sqrt()
}

/// The distance from a point to the nearest edge of a set of loops (unsigned)
fn edge_distance(q: Vec2, loops: &[Vec<Vec2>]) -> f32 {
    sdf_loops_2d(q, loops).abs()
}

/// An upper bound of the Hausdorff distance between the boundaries of two loop sets
///
/// Both boundaries are sampled every [`SECTION_STACK_SAMPLE`], each sample's exact distance to the other boundary, the
/// largest plus half the step (the distance function is 1-Lipschitz along an edge)
#[must_use]
pub fn boundary_hausdorff_bound(a: &[Vec<Vec2>], b: &[Vec<Vec2>]) -> f32 {
    let one_way = |x: &[Vec<Vec2>], y: &[Vec<Vec2>]| -> f32 {
        let mut m = 0.0_f32;
        for v in x {
            let n = v.len();
            for i in 0..n {
                let (p0, p1) = (v[i], v[(i + 1) % n]);
                let k = ((p1 - p0).length() / SECTION_STACK_SAMPLE)
                    .ceil()
                    .law_max(1.0) as usize;
                for t in 0..k {
                    let q = p0 + (p1 - p0) * (t as f32 / k as f32);
                    m = m.law_max(edge_distance(q, y));
                }
            }
        }
        m
    };
    one_way(a, b).law_max(one_way(b, a)) + 0.5 * SECTION_STACK_SAMPLE
}

/// Grid nodes per box side at most (the pitch is the box's longer side over this, or
/// [`SECTION_STACK_SAMPLE`] when larger)
pub const SECTION_STACK_DIFF_GRID: usize = 128;

/// The signed distance to a set of loops in f64, the same rule as [`sdf_loops_2d`] (nearest edge,
/// even-odd sign)
fn sdf_loops_2d_f64(q: [f64; 2], loops: &[Vec<Vec2>]) -> f64 {
    let mut d = f64::INFINITY;
    let mut s = 1.0_f64;
    for v in loops {
        let n = v.len();
        let mut j = n - 1;
        for i in 0..n {
            let (vi, vj) = (
                [f64::from(v[i].x), f64::from(v[i].y)],
                [f64::from(v[j].x), f64::from(v[j].y)],
            );
            let e = [vj[0] - vi[0], vj[1] - vi[1]];
            let w = [q[0] - vi[0], q[1] - vi[1]];
            let ee = e[0] * e[0] + e[1] * e[1];
            let t = if ee > 0.0 {
                ((w[0] * e[0] + w[1] * e[1]) / ee).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let b = [w[0] - e[0] * t, w[1] - e[1] * t];
            d = d.law_min(b[0] * b[0] + b[1] * b[1]);
            let c = [q[1] >= vi[1], q[1] < vj[1], e[0] * w[1] > e[1] * w[0]];
            if c.iter().all(|x| *x) || c.iter().all(|x| !*x) {
                s = -s;
            }
            j = i;
        }
    }
    s * d.sqrt()
}

/// How close [`signed_difference_bound`] brings its bound to the largest difference it found (m): the
/// cells are refined until every cell's bound is within this of the best value seen
pub const SECTION_STACK_DIFF_TOL: f64 = 0.25 * SECTION_STACK_SAMPLE as f64;

/// Cells [`signed_difference_bound`] refines at most (the bound stays an upper bound when it stops early,
/// only looser)
const SECTION_STACK_DIFF_MAX_CELLS: usize = 1 << 16;

/// An upper bound of `sup |d_b(q) − d_a(q)|` over the union of the two loop sets' bounding boxes (see
/// "The bound" in the module doc), in f64 and rounded up to f32
///
/// `D = d_b − d_a` is 2-Lipschitz, so over a square cell of side `c` with corners `k`,
/// `|D| ≤ max_k |D(k)| + √2·c` (every point is within `c/√2` of a corner). The box is covered by a grid
/// whose nodes include both ends of each axis (pitch at most the longer side over
/// [`SECTION_STACK_DIFF_GRID`]); a cell whose bound exceeds the largest corner value seen by more than
/// [`SECTION_STACK_DIFF_TOL`] is split in four, until none does (or [`SECTION_STACK_DIFF_MAX_CELLS`]
/// cells were split). The result is the largest cell bound left.
#[must_use]
pub fn signed_difference_bound(a: &[Vec<Vec2>], b: &[Vec<Vec2>]) -> f32 {
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in a.iter().chain(b).flatten() {
        for (k, c) in [f64::from(p.x), f64::from(p.y)].into_iter().enumerate() {
            lo[k] = lo[k].law_min(c);
            hi[k] = hi[k].law_max(c);
        }
    }
    refined_cell_bound(
        lo,
        hi,
        SECTION_STACK_DIFF_GRID,
        SECTION_STACK_DIFF_TOL,
        0.0,
        |x, y| (sdf_loops_2d_f64([x, y], b) - sdf_loops_2d_f64([x, y], a)).abs(),
    )
}

/// An upper bound of `sup |D|` over the box `[lo, hi]` for a 2-Lipschitz `D`, in f64 rounded up to f32
///
/// `node(x, y)` is an upper bound of `|D(x, y)|` at a point (exact for [`signed_difference_bound`]; a
/// computed value plus its error elsewhere).
///
/// Over a square cell of side `c` with corners `k`, `|D| ≤ max_k node(k) + √2·c` (every point is within
/// `c/√2` of a corner). The box is covered by a grid whose nodes include both ends of each axis (pitch at
/// most the longer side over `grid`, at least [`SECTION_STACK_SAMPLE`]); a cell whose bound exceeds the
/// largest node value seen `m` by more than `tol_abs + tol_rel·m` is split in four,
/// until none does (or [`SECTION_STACK_DIFF_MAX_CELLS`] cells were split). The result is the largest cell
/// bound left (an upper bound for any `grid` and `tol_rel`; they set only how close it comes to `m`).
pub fn refined_cell_bound(
    lo: [f64; 2],
    hi: [f64; 2],
    grid: usize,
    tol_abs: f64,
    tol_rel: f64,
    node: impl Fn(f64, f64) -> f64,
) -> f32 {
    let diff = node;
    let span = (hi[0] - lo[0]).law_max(hi[1] - lo[1]);
    // square cells of side c tiling a box that covers [lo, hi] (its upper edges at or past hi: the nodes
    // include both ends of each axis)
    let c0 = (span / grid as f64).law_max(f64::from(SECTION_STACK_SAMPLE));
    let nx = (((hi[0] - lo[0]) / c0).ceil() as usize).max(1);
    let ny = (((hi[1] - lo[1]) / c0).ceil() as usize).max(1);
    let mut best = 0.0_f64;
    let mut node = vec![0.0_f64; (nx + 1) * (ny + 1)];
    for ix in 0..=nx {
        for iy in 0..=ny {
            let v = diff(lo[0] + c0 * ix as f64, lo[1] + c0 * iy as f64);
            best = best.law_max(v);
            node[ix * (ny + 1) + iy] = v;
        }
    }
    // (x0, y0, side, corner values [lower-left, lower-right, upper-left, upper-right])
    let mut cells: Vec<(f64, f64, f64, [f64; 4])> = Vec::with_capacity(nx * ny);
    for ix in 0..nx {
        for iy in 0..ny {
            let k = |dx: usize, dy: usize| node[(ix + dx) * (ny + 1) + iy + dy];
            cells.push((
                lo[0] + c0 * ix as f64,
                lo[1] + c0 * iy as f64,
                c0,
                [k(0, 0), k(1, 0), k(0, 1), k(1, 1)],
            ));
        }
    }
    let mut split = 0usize;
    let mut done: f64 = 0.0;
    while let Some((x, y, c, k)) = cells.pop() {
        let up = k[0].law_max(k[1]).law_max(k[2]).law_max(k[3]) + std::f64::consts::SQRT_2 * c;
        if up <= best + tol_abs + tol_rel * best || split >= SECTION_STACK_DIFF_MAX_CELLS {
            done = done.law_max(up);
            continue;
        }
        split += 1;
        let h = 0.5 * c;
        let [bm, lm, ce, rm, tm] = [
            diff(x + h, y),
            diff(x, y + h),
            diff(x + h, y + h),
            diff(x + c, y + h),
            diff(x + h, y + c),
        ];
        best = best
            .law_max(bm)
            .law_max(lm)
            .law_max(ce)
            .law_max(rm)
            .law_max(tm);
        let [ll, lr, ul, ur] = k;
        cells.push((x, y, h, [ll, bm, lm, ce]));
        cells.push((x + h, y, h, [bm, lr, ce, rm]));
        cells.push((x, y + h, h, [lm, ce, ul, tm]));
        cells.push((x + h, y + h, h, [ce, rm, tm, ur]));
    }
    // f64 rounding of the distances (a few ulp of their size) is covered by a relative 1e-9 of the span
    let bound = done + 1e-9 * (span + done);
    let f = bound as f32;
    if f64::from(f) < bound {
        f.next_up()
    } else {
        f
    }
}

impl SectionStack {
    /// A stack from its levels and loops; Err on fewer than 2 levels, levels not strictly
    /// increasing, a level without loops, a loop of fewer than 3 vertices or a non-finite number
    pub fn new(levels: Vec<f32>, loops: Vec<Vec<Vec<Vec2>>>) -> Result<Self, String> {
        if levels.len() < 2 || loops.len() != levels.len() {
            return Err(format!(
                "section stack: {} levels and {} loop sets (at least 2, equal)",
                levels.len(),
                loops.len()
            ));
        }
        if levels.iter().any(|y| !y.is_finite()) || levels.windows(2).any(|w| w[1] <= w[0]) {
            return Err("section stack: levels must be finite and strictly increasing".into());
        }
        for (i, set) in loops.iter().enumerate() {
            if set.is_empty() {
                return Err(format!("section stack: level {i} has no loop"));
            }
            for l in set {
                if l.len() < 3 || l.iter().any(|q| !q.is_finite()) {
                    return Err(format!(
                        "section stack: level {i} has a loop of {} vertices or a non-finite vertex",
                        l.len()
                    ));
                }
                if super::simple_loop::closed_polyline_crosses(l) {
                    return Err(format!("section stack: a loop at level {i} crosses itself"));
                }
            }
        }
        let g = (0..levels.len() - 1)
            .map(|i| {
                let m = boundary_hausdorff_bound(&loops[i], &loops[i + 1])
                    .law_max(signed_difference_bound(&loops[i], &loops[i + 1]));
                m / (levels[i + 1] - levels[i])
            })
            .fold(0.0_f32, f32::law_max);
        // a constant stack has H = the sampling margin only; its bound is exactly 1
        let g = if (0..levels.len() - 1).all(|i| loops[i] == loops[i + 1]) {
            0.0
        } else {
            g
        };
        Ok(Self {
            levels,
            loops,
            lipschitz: (1.0 + g * g).sqrt(),
        })
    }

    /// The bound the field was divided by
    #[must_use]
    pub const fn lipschitz(&self) -> f32 {
        self.lipschitz
    }

    /// The field at p (local coordinates, the stack's axis along Y)
    #[must_use]
    pub fn eval(&self, p: Vec3) -> f32 {
        let q = Vec2::new(p.x, p.z);
        let n = self.levels.len();
        let (y0, yn) = (self.levels[0], self.levels[n - 1]);
        let raw = if p.y < y0 || p.y > yn {
            let (d, h) = if p.y < y0 {
                (sdf_loops_2d(q, &self.loops[0]), y0 - p.y)
            } else {
                (sdf_loops_2d(q, &self.loops[n - 1]), p.y - yn)
            };
            d.law_max(h).law_min(0.0) + Vec2::new(d.law_max(0.0), h.law_max(0.0)).length()
        } else {
            let i = self.levels.partition_point(|&y| y <= p.y).clamp(1, n - 1) - 1;
            let t = (p.y - self.levels[i]) / (self.levels[i + 1] - self.levels[i]);
            let d = (1.0 - t) * sdf_loops_2d(q, &self.loops[i])
                + t * sdf_loops_2d(q, &self.loops[i + 1]);
            // inside the height range the end caps still bound it (the nearest cap plane)
            let h = (y0 - p.y).law_max(p.y - yn);
            d.law_max(h).law_min(0.0) + Vec2::new(d.law_max(0.0), h.law_max(0.0)).length()
        };
        raw / self.lipschitz
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::sdf_polygon_2d_xy;
    use glam::{Vec2, Vec3};

    fn circle(c: Vec2, r: f32, n: usize) -> Vec<Vec2> {
        (0..n)
            .map(|k| {
                let a = std::f32::consts::TAU * k as f32 / n as f32;
                {
                    let (s, co) = alice_det_math::sin_cos(a);
                    c + Vec2::new(r * co, r * s)
                }
            })
            .collect()
    }

    // a tiny deterministic generator for test points
    fn pts(n: usize, scale: f32) -> Vec<Vec3> {
        let mut s = 0x9e37_79b9_u32;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        (0..n)
            .map(|_| Vec3::new(next(), next(), next()) * scale)
            .collect()
    }

    // oracle (closed form): a stack of one constant section between two levels is the polygon
    // extruded over that height, exactly; its bound is 1
    #[test]
    fn constant_stack_is_the_extruded_polygon() {
        let c = circle(Vec2::ZERO, 0.3, 64);
        let s = SectionStack::new(
            vec![-0.5, 0.0, 0.5],
            vec![vec![c.clone()], vec![c.clone()], vec![c.clone()]],
        )
        .unwrap();
        assert_eq!(s.lipschitz(), 1.0);
        for p in pts(400, 1.0) {
            let d2 = sdf_polygon_2d_xy(Vec2::new(p.x, p.z), &c);
            let want = crate::primitives::extrude_2d(d2, p.y.abs() - 0.5);
            assert!(
                (s.eval(p) - want).abs() < 1e-5,
                "{p}: {} vs {want}",
                s.eval(p)
            );
        }
    }

    // oracle (closed form): a frustum of circles r0 → r1 over height h; beside the lateral surface
    // the interpolated distance |q| − r(y), divided by sqrt(1 + G²) with G = |r1 − r0| / h, is the
    // exact distance to the cone there (the polygon is fine enough that its sag is below the tolerance)
    #[test]
    fn frustum_stack_is_the_cone_distance_at_its_side() {
        let (r0, r1, h, n) = (0.4f32, 0.2f32, 1.0f32, 512);
        let s = SectionStack::new(
            vec![0.0, h],
            vec![
                vec![circle(Vec2::ZERO, r0, n)],
                vec![circle(Vec2::ZERO, r1, n)],
            ],
        )
        .unwrap();
        let g = (r1 - r0).abs() / h;
        let sag = r0 * (1.0 - alice_det_math::sin_cos(std::f32::consts::PI / n as f32).1);
        // the bound is the cone's slope up to the polygon's sag below, and up to the difference bound's own
        // slack above (√2 · its grid pitch over the box of side 2 r0: the signed difference is 0.2 over the
        // whole ring, so refining does not narrow it)
        let pitch = (2.0 * r0 / SECTION_STACK_DIFF_GRID as f32).max(SECTION_STACK_SAMPLE);
        let g_up = (g * h + std::f32::consts::SQRT_2 * pitch) / h;
        assert!(
            s.lipschitz() >= (1.0 + g * g).sqrt() - 2.0 * sag / h - 1e-4
                && s.lipschitz() <= (1.0 + g_up * g_up).sqrt() + 1e-4,
            "L {} (cone {}, with the slack {})",
            s.lipschitz(),
            (1.0 + g * g).sqrt(),
            (1.0 + g_up * g_up).sqrt()
        );
        for k in 0..50 {
            let y = 0.1 + 0.8 * k as f32 / 49.0;
            let r = r0 + (r1 - r0) * y / h;
            for off in [-0.05f32, -0.01, 0.01, 0.05] {
                let p = Vec3::new(r + off, y, 0.0);
                let exact = off / (1.0 + g * g).sqrt();
                assert!(
                    (s.eval(p) - exact).abs() < 3e-4,
                    "y {y} off {off}: {} vs {exact}",
                    s.eval(p)
                );
            }
        }
    }

    // oracle: two loops merging into one; the sign is the sign of the interpolated 2D distance
    // (computed here independently), the field times its bound is that distance, and the field is
    // 1-Lipschitz (no point pair changes faster than their distance)
    #[test]
    fn merging_loops_keep_the_sign_and_the_bound() {
        let two = vec![
            circle(Vec2::new(-0.15, 0.0), 0.1, 96),
            circle(Vec2::new(0.15, 0.0), 0.1, 96),
        ];
        let one = vec![circle(Vec2::ZERO, 0.28, 96)];
        let s = SectionStack::new(vec![0.0, 0.2], vec![two.clone(), one.clone()]).unwrap();
        assert!(s.lipschitz() > 1.0);
        let d2 = |loops: &[Vec<Vec2>], q: Vec2| -> f32 {
            // independent: nearest edge over all loops; inside = inside an odd number of loops
            let d = loops
                .iter()
                .map(|l| sdf_polygon_2d_xy(q, l).abs())
                .fold(f32::INFINITY, f32::min);
            let inside = loops
                .iter()
                .filter(|l| sdf_polygon_2d_xy(q, l) < 0.0)
                .count()
                % 2
                == 1;
            if inside {
                -d
            } else {
                d
            }
        };
        let ps = pts(2000, 0.4);
        let mut compared = 0;
        for p in &ps {
            if p.y <= 0.0 || p.y >= 0.2 {
                continue;
            }
            let t = p.y / 0.2;
            let q = Vec2::new(p.x, p.z);
            let side = (1.0 - t) * d2(&two, q) + t * d2(&one, q);
            // the nearest end plane bounds a solid stack too (capped like an extrusion)
            let dd = crate::primitives::extrude_2d(side, (0.0 - p.y).max(p.y - 0.2));
            let f = s.eval(*p);
            assert!((f * s.lipschitz() - dd).abs() < 1e-5, "{p}");
            assert_eq!(f < 0.0, dd < 0.0, "sign at {p}");
            compared += 1;
        }
        assert!(compared > 100);
        for w in ps.windows(2) {
            let (a, b) = (w[0], w[1]);
            assert!(
                (s.eval(a) - s.eval(b)).abs() <= (a - b).length() * (1.0 + 1e-5),
                "Lipschitz at {a} {b}"
            );
        }
    }

    // degenerate input is refused: fewer than 2 levels, levels not increasing, a level without
    // loops, a loop of fewer than 3 vertices, a non-finite coordinate
    #[test]
    fn degenerate_stacks_are_refused() {
        let c = circle(Vec2::ZERO, 0.3, 8);
        assert!(SectionStack::new(vec![0.0], vec![vec![c.clone()]]).is_err());
        assert!(SectionStack::new(vec![0.0, 0.0], vec![vec![c.clone()], vec![c.clone()]]).is_err());
        assert!(SectionStack::new(vec![0.0, 1.0], vec![vec![c.clone()], vec![]]).is_err());
        assert!(SectionStack::new(
            vec![0.0, 1.0],
            vec![vec![c.clone()], vec![vec![Vec2::ZERO, Vec2::X]]]
        )
        .is_err());
        let mut bad = c.clone();
        bad[2].x = f32::NAN;
        assert!(SectionStack::new(vec![0.0, 1.0], vec![vec![c], vec![bad]]).is_err());
    }

    // the stored bound is recomputed on load: a round trip keeps it, a tampered value (smaller or
    // larger) and a missing one are refused, and so is a stack that new() would refuse
    #[test]
    fn load_recomputes_the_bound_and_ignores_the_stored_one() {
        let a = circle(Vec2::ZERO, 0.1, 24);
        let b = circle(Vec2::new(0.02, 0.0), 0.06, 24);
        let s = SectionStack::new(vec![0.0, 0.05], vec![vec![a], vec![b]]).unwrap();
        assert!(s.lipschitz() > 1.0);
        let json = serde_json::to_string(&s).unwrap();
        let back =
            deserialize_stack(serde_json::from_str::<serde_json::Value>(&json).unwrap()).unwrap();
        assert_eq!(back, s);
        let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
        // a smaller (tampered) or larger stored value is ignored: the loaded stack carries the bound
        for wrong in [1.0_f32, s.lipschitz() * 0.5, s.lipschitz() * 2.0] {
            v["lipschitz"] = serde_json::json!(wrong);
            let back = deserialize_stack(v.clone()).expect("loads");
            assert_eq!(
                back.lipschitz().to_bits(),
                s.lipschitz().to_bits(),
                "stored {wrong} used"
            );
            assert_eq!(back, s);
        }
        v.as_object_mut().unwrap().remove("lipschitz");
        assert!(deserialize_stack(v.clone()).is_err());
        let one_level = serde_json::json!({"levels": [0.0], "loops": [[[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]]], "lipschitz": 1.0});
        assert!(deserialize_stack(one_level).is_err());
    }

    /// 0d's counterexample (retro 9): one circle at a level, the same circle with a second, slightly
    /// smaller one inside it at the next (even-odd: only the ring between them is inside). The
    /// boundaries are 0.05 apart, but at the centre the signed distance goes from −1 to +0.95, a slope of
    /// about 19.5 over the 0.1 spacing. The bound must carry it: the output is 1-Lipschitz along the
    /// axis (the bound taken from the boundaries alone gave L ≈ 1.12 and a slope near 17)
    #[test]
    fn a_loop_inside_a_loop_at_one_level_is_bounded_by_the_signed_difference() {
        let one = vec![circle(Vec2::ZERO, 1.0, 96)];
        let two = vec![circle(Vec2::ZERO, 1.0, 96), circle(Vec2::ZERO, 0.95, 96)];
        let h = boundary_hausdorff_bound(&one, &two);
        assert!(h < 0.06, "the boundaries are close: {h}");
        let st = SectionStack::new(vec![0.0, 0.1], vec![one, two]).unwrap();
        // the slope at the centre alone: (0.95 + 1) / 0.1
        assert!(st.lipschitz() >= 19.5, "L = {}", st.lipschitz());
        let mut compared = 0;
        for &(x, z) in &[(0.0, 0.0), (0.3, -0.2), (0.6, 0.1), (0.97, 0.0), (1.5, 0.4)] {
            for k in 1..9 {
                let (y0, y1) = (0.01 * k as f32, 0.01 * (k + 1) as f32);
                let (a, b) = (st.eval(Vec3::new(x, y0, z)), st.eval(Vec3::new(x, y1, z)));
                assert!(
                    (b - a).abs() <= (y1 - y0) * (1.0 + 1e-4),
                    "slope {} at ({x}, {y0}, {z})",
                    (b - a).abs() / (y1 - y0)
                );
                compared += 1;
            }
        }
        assert_eq!(compared, 40);
    }

    /// The grid bound of the signed distances' difference is an upper bound: at least the largest
    /// difference found by a 1201² brute-force scan over the box (which includes its edges), here with the
    /// largest difference at the box's far corner
    #[test]
    fn the_signed_difference_bound_is_an_upper_bound() {
        let sq = |c: Vec2, r: f32| {
            vec![
                c + Vec2::new(-r, -r),
                c + Vec2::new(r, -r),
                c + Vec2::new(r, r),
                c + Vec2::new(-r, r),
            ]
        };
        let cases = [
            (
                vec![sq(Vec2::ZERO, 0.05)],
                vec![sq(Vec2::ZERO, 0.05), sq(Vec2::new(1.0, 1.0), 0.005)],
            ),
            (
                vec![circle(Vec2::ZERO, 0.4, 48)],
                vec![circle(Vec2::ZERO, 0.4, 48), circle(Vec2::ZERO, 0.3, 48)],
            ),
            (
                vec![circle(Vec2::new(-0.3, 0.0), 0.2, 32)],
                vec![circle(Vec2::new(0.3, 0.1), 0.25, 32)],
            ),
            // the box's top-right corner is a vertex of b, where |D| peaks with nearly its full slope
            // along the diagonal: a cell bound from one corner (needing 2√2·side of slack) falls
            // below the true maximum here
            (
                vec![sq(Vec2::ZERO, 0.01)],
                vec![
                    sq(Vec2::ZERO, 0.01),
                    vec![
                        Vec2::new(1.0, 1.0),
                        Vec2::new(0.999, 0.99),
                        Vec2::new(0.99, 0.999),
                    ],
                ],
            ),
        ];
        for (a, b) in &cases {
            let bound = signed_difference_bound(a, b);
            let (mut lo, mut hi) = (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY));
            for p in a.iter().chain(b).flatten() {
                lo = lo.min(*p);
                hi = hi.max(*p);
            }
            let n = 1200;
            let mut brute = 0.0_f32;
            for i in 0..=n {
                for j in 0..=n {
                    let q = lo + (hi - lo) * Vec2::new(i as f32 / n as f32, j as f32 / n as f32);
                    brute = brute.max((sdf_loops_2d(q, b) - sdf_loops_2d(q, a)).abs());
                }
            }
            assert!(bound >= brute, "bound {bound} < brute force {brute}");
            // and not loose by more than the grid's own slack (√2 · the pitch, plus rounding)
            let pitch = ((hi - lo).max_element() / SECTION_STACK_DIFF_GRID as f32)
                .max(SECTION_STACK_SAMPLE);
            assert!(
                bound - brute <= 2.0 * std::f32::consts::SQRT_2 * pitch,
                "bound {bound} brute {brute}"
            );
        }
    }

    /// A tree stored by the bound before it counted the signed distances' difference (its `lipschitz` is
    /// the boundaries-only value, 1.119 here) loads with the corrected bound and writes it back
    #[test]
    fn an_old_stored_stack_loads_with_the_corrected_bound() {
        let one = vec![circle(Vec2::ZERO, 1.0, 96)];
        let two = vec![circle(Vec2::ZERO, 1.0, 96), circle(Vec2::ZERO, 0.95, 96)];
        let h = boundary_hausdorff_bound(&one, &two);
        let old = (1.0 + (h / 0.1) * (h / 0.1)).sqrt();
        let stored =
            serde_json::json!({"levels": [0.0, 0.1], "loops": [one, two], "lipschitz": old});
        let back = deserialize_stack(stored).expect("an old file loads");
        let now = SectionStack::new(vec![0.0, 0.1], vec![one, two]).unwrap();
        assert!(
            old < 1.2 && back.lipschitz() >= 19.5,
            "old {old} loaded {}",
            back.lipschitz()
        );
        assert_eq!(back, now);
        let written: serde_json::Value = serde_json::to_value(&back).unwrap();
        assert_eq!(written["lipschitz"], serde_json::json!(now.lipschitz()));
    }
}
