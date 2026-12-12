//! Plane records: a sheet's surface inside one cell as at most 3 planes and a fixed combine rule, for the cells where the
//! trilinear `s` cannot follow the surface (folds, ridges, corners). The record is field data of fixed size: the cell
//! holds no vertex or index list, and evaluating it intersects no triangle. Triangles are read only by the build.
//!
//! Build ([`build_cell`]), per cell box:
//! 1. Clip every face crossing the box to the box (convex polygons).
//! 2. Group the polygons into planes. A polygon joins a group when the group's least-squares plane (fitted to all the
//!    group's polygon vertices, normal oriented with the faces' normals) stays within [`GROUP_TOL`] of every vertex of
//!    every polygon of the group. The distance to a plane is linear on a polygon, so the vertex check bounds the whole
//!    polygon (Ju 2002 / Kobbelt 2001 style: approximation with a certified absolute bound).
//! 3. More than [`MAX_PLANES`] groups -> split the cell into 8 (Frisken 2000), down to [`D_MAX`].
//! 4. Combine from the convexity of each pair of groups: convex edge -> `max`, concave edge -> `min`; with 3 planes, all
//!    convex -> `max3`, all concave -> `min3`, one concave pair (b, c) -> `max(a, min(b, c))`, one convex pair (b, c) ->
//!    `min(a, max(b, c))`. A pair that is neither (the groups cross each other inside the cell) -> split.
//! 5. Certificate: (coverage) every polygon vertex has |s| <= [`GROUP_TOL`] + the plane fit's own bound; (no extra zero
//!    set) for each plane, the part of its zero set inside the box where the combine selects it has the area of its facets
//!    within a band of [`GROUP_TOL`] around the region's boundary. A cell the rim crosses skips the area check: the zero set
//!    there continues past the rim, and the rim planes (a later record part) refuse it. Uncertified -> split.
//!
//! A cell that is still uncertified at depth [`D_MAX`] is a build error, never a fallback. The case is an apex (4 or more
//! sharp creases meeting) or two layers of the sheet inside one cell.
//!
//! Value away from the zero set: max / min of planes is at most the Euclidean distance, so it is a lower bound and keeps
//! sphere tracing safe.

use glam::DVec3;

use crate::compiled::real::LawMinMax;

/// The one geometric seam tolerance (mm): the width below which two surfaces are the same surface for the gate.
pub const EPS_SEAM: f64 = 0.01;
/// The grouping / certificate bound: a quarter of [`EPS_SEAM`], leaving the rest to quantisation and the face jump.
pub const GROUP_TOL: f64 = EPS_SEAM / 4.0;
/// The most surface planes one record holds.
pub const MAX_PLANES: usize = 3;
/// The deepest split below a flagged cell.
pub const D_MAX: u32 = 6;

/// `p(x) = n . x - d`, n unit, pointing to the sheet's positive side.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plane {
    /// Unit normal.
    pub n: DVec3,
    /// Offset.
    pub d: f64,
}

impl Plane {
    /// The signed distance of `x` to the plane.
    #[must_use]
    pub fn eval(&self, x: DVec3) -> f64 {
        self.n.dot(x) - self.d
    }
}

/// How a record's planes combine into `s`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Combine {
    /// `p0`
    One,
    /// `max(p0, p1)` (convex edge)
    Max2,
    /// `min(p0, p1)` (concave edge)
    Min2,
    /// `max(p0, p1, p2)` (convex corner)
    Max3,
    /// `min(p0, p1, p2)` (concave corner)
    Min3,
    /// `max(pa, min(pb, pc))`: one concave pair (b, c), the others convex
    MaxMin(u8, u8, u8),
    /// `min(pa, max(pb, pc))`: one convex pair (b, c), the others concave
    MinMax(u8, u8, u8),
}

/// One cell's surface: at most [`MAX_PLANES`] planes and their combine.
#[derive(Debug, Clone, PartialEq)]
pub struct PlaneRecord {
    /// The planes.
    pub planes: Vec<Plane>,
    /// The combine rule.
    pub combine: Combine,
    /// The rim planes, each paired with the surface plane it bounds.
    pub rims: Vec<RimPlane>,
}

/// A rim plane: the plane through a rim line that contains the normal of the surface plane it bounds, normal pointing
/// out of the sheet, so on that surface plane it is the in-plane signed distance to the rim.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RimPlane {
    /// The plane.
    pub plane: Plane,
    /// The index of the surface plane it is paired with.
    pub surface: u8,
}

/// A rim edge as the build reads it: its ends, the unit normal of its one face, and a point of that face off the edge
/// (the side the sheet is on).
#[derive(Debug, Clone, Copy)]
pub struct RimSeg {
    /// One end.
    pub a: DVec3,
    /// The other end.
    pub b: DVec3,
    /// The unit normal of the rim edge's face.
    pub n: DVec3,
    /// A point of the face off the edge.
    pub inner: DVec3,
}

/// How far quantisation can move a plane anywhere in a cell of size `h` (design rev 4 §2, bound 3).
#[must_use]
pub fn position_bound(_h: f64) -> f64 {
    todo!("position_bound")
}

/// The plane quantised for the cell of centre `c` and size `h`: the stored code (octahedral normal 2 x 12 bits, offset
/// 16 bits over [-h, h] from the centre) and the plane it reads back as. `None` when the plane misses the cell's range.
#[must_use]
pub fn quantise(_p: &Plane, _c: DVec3, _h: f64) -> Option<([u16; 3], Plane)> {
    todo!("quantise")
}

impl PlaneRecord {
    /// The combine of the rim planes paired with surface plane `i`; `None` when it has none.
    #[must_use]
    pub fn rim_combine_of(&self, _i: usize) -> Option<Combine> {
        todo!("rim_combine_of")
    }

    /// `d_b(x)`: the combine of the rim planes paired with the surface plane the combine selects at `x`.
    #[must_use]
    pub fn d_b(&self, _x: DVec3) -> f64 {
        todo!("d_b")
    }

    /// The acceptance of a crossing at `x` (design §3): `|s| <= tau_s` and `d_b <= EPS_SEAM`.
    #[must_use]
    pub fn accepts(&self, _x: DVec3, _tau_s: f64) -> bool {
        todo!("accepts")
    }

    /// `s(x)`: the combine of the planes' signed distances.
    #[must_use]
    pub fn s(&self, x: DVec3) -> f64 {
        let p = |i: usize| self.planes[i].eval(x);
        match self.combine {
            Combine::One => p(0),
            Combine::Max2 => p(0).law_max(p(1)),
            Combine::Min2 => p(0).law_min(p(1)),
            Combine::Max3 => p(0).law_max(p(1)).law_max(p(2)),
            Combine::Min3 => p(0).law_min(p(1)).law_min(p(2)),
            Combine::MaxMin(a, b, c) => p(a as usize).law_max(p(b as usize).law_min(p(c as usize))),
            Combine::MinMax(a, b, c) => p(a as usize).law_min(p(b as usize).law_max(p(c as usize))),
        }
    }
}

/// A face as the build reads it: its corners and its unit normal (the winding side).
#[derive(Debug, Clone, Copy)]
pub struct Face {
    /// Corners.
    pub v: [DVec3; 3],
    /// Unit normal.
    pub n: DVec3,
}

impl Face {
    /// The face of three corners, normal from the winding.
    #[must_use]
    pub fn new(a: DVec3, b: DVec3, c: DVec3) -> Self {
        Self {
            v: [a, b, c],
            n: (b - a).cross(c - a).normalize_or_zero(),
        }
    }
}

/// What the build made of one cell box.
#[derive(Debug, Clone, PartialEq)]
pub enum Built {
    /// No face crosses the box.
    Empty,
    /// A certified record.
    Record(PlaneRecord),
    /// Eight children in x-major order (`x * 4 + y * 2 + z`).
    Split(Vec<Built>),
    /// Uncertified at [`D_MAX`]: why.
    Error(String),
}

/// Statistics of a built tree.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BuiltStats {
    /// Records (leaves with planes).
    pub records: usize,
    /// Planes over all records.
    pub planes: usize,
    /// Leaves without faces.
    pub empty: usize,
    /// Build errors.
    pub errors: usize,
    /// Deepest split level reached.
    pub depth: u32,
}

impl Built {
    /// Count records, planes, errors and the depth below this node.
    #[must_use]
    pub fn stats(&self) -> BuiltStats {
        let mut st = BuiltStats::default();
        self.walk(0, &mut st);
        st
    }

    fn walk(&self, depth: u32, st: &mut BuiltStats) {
        st.depth = st.depth.max(depth);
        match self {
            Self::Empty => st.empty += 1,
            Self::Record(r) => {
                st.records += 1;
                st.planes += r.planes.len();
            }
            Self::Split(c) => c.iter().for_each(|b| b.walk(depth + 1, st)),
            Self::Error(_) => st.errors += 1,
        }
    }
}

/// Clip a convex polygon to the half-space `n . x <= c`.
fn clip_half(poly: &[DVec3], n: DVec3, c: f64) -> Vec<DVec3> {
    let mut out = Vec::with_capacity(poly.len() + 2);
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        let (da, db) = (n.dot(a) - c, n.dot(b) - c);
        if da <= 0.0 {
            out.push(a);
        }
        if (da < 0.0) != (db < 0.0) && da != db {
            out.push(a + (b - a) * (da / (da - db)));
        }
    }
    out
}

/// A convex polygon clipped to the box [lo, hi].
fn clip_box(poly: &[DVec3], lo: DVec3, hi: DVec3) -> Vec<DVec3> {
    let mut p = poly.to_vec();
    for k in 0..3 {
        let mut e = DVec3::ZERO;
        e[k] = 1.0;
        p = clip_half(&p, e, hi[k]);
        if p.is_empty() {
            return p;
        }
        p = clip_half(&p, -e, -lo[k]);
        if p.is_empty() {
            return p;
        }
    }
    p
}

/// Area of a planar convex polygon.
fn area(poly: &[DVec3]) -> f64 {
    let mut s = DVec3::ZERO;
    for i in 1..poly.len().saturating_sub(1) {
        s += (poly[i] - poly[0]).cross(poly[i + 1] - poly[0]);
    }
    0.5 * s.length()
}

/// Perimeter of a polygon.
fn perimeter(poly: &[DVec3]) -> f64 {
    (0..poly.len())
        .map(|i| (poly[(i + 1) % poly.len()] - poly[i]).length())
        .sum()
}

/// The smallest-eigenvalue eigenvector of a symmetric 3x3 matrix (Jacobi rotations, fixed sweep count).
fn smallest_eigvec(m: [[f64; 3]; 3]) -> DVec3 {
    let mut a = m;
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..50 {
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-300 {
                continue;
            }
            let th = 0.5 * (a[q][q] - a[p][p]) / a[p][q];
            let t = th.signum().max(0.0).mul_add(2.0, -1.0) / (th.abs() + (th * th + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let (apk, aqk) = (a[p][k], a[q][k]);
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for row in &mut v {
                let (vp, vq) = (row[p], row[q]);
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
    }
    let i = (0..3).fold(0, |b, k| if a[k][k] < a[b][b] { k } else { b });
    DVec3::new(v[0][i], v[1][i], v[2][i])
}

/// The least-squares plane of `pts`, normal on the side of `toward`.
fn fit(pts: &[DVec3], toward: DVec3) -> Plane {
    let c = pts.iter().copied().sum::<DVec3>() / pts.len() as f64;
    let mut m = [[0.0; 3]; 3];
    for p in pts {
        let d = *p - c;
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += d[i] * d[j];
            }
        }
    }
    let mut n = smallest_eigvec(m).normalize_or_zero();
    if n.dot(toward) < 0.0 {
        n = -n;
    }
    Plane { n, d: n.dot(c) }
}

struct Group {
    polys: Vec<Vec<DVec3>>,
    nsum: DVec3,
    plane: Plane,
}

fn max_dev(plane: &Plane, polys: &[Vec<DVec3>]) -> f64 {
    polys
        .iter()
        .flatten()
        .map(|v| plane.eval(*v).abs())
        .fold(0.0, f64::max)
}

/// Group polygons into planes within [`GROUP_TOL`]; deterministic order: by area, then input index.
fn group(polys: Vec<(Vec<DVec3>, DVec3)>) -> Vec<Group> {
    let mut idx: Vec<usize> = (0..polys.len()).collect();
    idx.sort_by(|&a, &b| {
        area(&polys[b].0)
            .total_cmp(&area(&polys[a].0))
            .then(a.cmp(&b))
    });
    let mut groups: Vec<Group> = Vec::new();
    for i in idx {
        let (poly, n) = &polys[i];
        let mut placed = false;
        for g in &mut groups {
            if g.nsum.dot(*n) <= 0.0 {
                continue;
            }
            let mut ps = g.polys.clone();
            ps.push(poly.clone());
            let pts: Vec<DVec3> = ps.iter().flatten().copied().collect();
            let pl = fit(&pts, g.nsum + *n);
            if max_dev(&pl, &ps) <= GROUP_TOL {
                g.polys = ps;
                g.nsum += *n;
                g.plane = pl;
                placed = true;
                break;
            }
        }
        if !placed {
            let pl = fit(poly, *n);
            groups.push(Group {
                polys: vec![poly.clone()],
                nsum: *n,
                plane: pl,
            });
        }
    }
    groups
}

/// Pair convexity: Some(true) convex (each group below the other's plane), Some(false) concave, None neither.
fn convexity(a: &Group, b: &Group) -> Option<bool> {
    let below = |g: &Group, h: &Group| {
        h.polys
            .iter()
            .flatten()
            .all(|v| g.plane.eval(*v) <= GROUP_TOL)
    };
    let above = |g: &Group, h: &Group| {
        h.polys
            .iter()
            .flatten()
            .all(|v| g.plane.eval(*v) >= -GROUP_TOL)
    };
    if below(a, b) && below(b, a) {
        Some(true)
    } else if above(a, b) && above(b, a) {
        Some(false)
    } else {
        None
    }
}

fn combine_of(gs: &[Group]) -> Option<Combine> {
    match gs.len() {
        1 => Some(Combine::One),
        2 => convexity(&gs[0], &gs[1]).map(|cv| if cv { Combine::Max2 } else { Combine::Min2 }),
        3 => {
            let e = [
                (1u8, 2u8, convexity(&gs[1], &gs[2])?),
                (0, 2, convexity(&gs[0], &gs[2])?),
                (0, 1, convexity(&gs[0], &gs[1])?),
            ];
            let nconv = e.iter().filter(|x| x.2).count();
            match nconv {
                3 => Some(Combine::Max3),
                0 => Some(Combine::Min3),
                2 => {
                    // the one concave pair (b, c); a is the third
                    let (k, &(b, c, _)) = e.iter().enumerate().find(|(_, x)| !x.2)?;
                    Some(Combine::MaxMin(k as u8, b, c))
                }
                _ => {
                    let (k, &(b, c, _)) = e.iter().enumerate().find(|(_, x)| x.2)?;
                    Some(Combine::MinMax(k as u8, b, c))
                }
            }
        }
        _ => None,
    }
}

/// The polygon of the plane inside the box.
fn plane_in_box(pl: &Plane, lo: DVec3, hi: DVec3) -> Vec<DVec3> {
    // a large square in the plane, clipped to the box
    let c = pl.n * pl.d;
    let t = if pl.n.x.abs() < 0.9 {
        DVec3::X
    } else {
        DVec3::Y
    };
    let u = pl.n.cross(t).normalize();
    let w = pl.n.cross(u);
    let r = 4.0 * (hi - lo).length() + (c - 0.5 * (lo + hi)).length();
    let sq = vec![
        c + (u + w) * r,
        c + (w - u) * r,
        c - (u + w) * r,
        c + (u - w) * r,
    ];
    clip_box(&sq, lo, hi)
}

/// Certificate (coverage + no extra zero set). `rim` = the rim crosses the box (skip the area check).
fn certify(rec: &PlaneRecord, gs: &[Group], lo: DVec3, hi: DVec3, rim: bool) -> Result<(), String> {
    for (i, g) in gs.iter().enumerate() {
        for v in g.polys.iter().flatten() {
            let s = rec.s(*v);
            if s.abs() > 2.0 * GROUP_TOL {
                return Err(format!("coverage: group {i} vertex at |s| {:.3e}", s.abs()));
            }
        }
    }
    if rim {
        return Ok(());
    }
    // no extra zero set: per plane, the selected zero region's area against its facets' area
    for (i, g) in gs.iter().enumerate() {
        let z = plane_in_box(&rec.planes[i], lo, hi);
        if z.len() < 3 {
            continue;
        }
        let sel = selected_area(rec, i, &z);
        let fac: f64 = g.polys.iter().map(|p| area(p)).sum();
        let band = 2.0 * GROUP_TOL * perimeter(&z);
        if (sel - fac).abs() > band {
            return Err(format!(
                "extra zero set: plane {i} selects {sel:.4e} vs facets {fac:.4e} (band {band:.2e})"
            ));
        }
    }
    Ok(())
}

/// Area of the part of plane `i`'s in-box polygon `z` where the combine's zero comes from plane `i`.
fn selected_area(rec: &PlaneRecord, i: usize, z: &[DVec3]) -> f64 {
    let pl = &rec.planes;
    let le = |p: &[DVec3], j: usize| clip_half(p, pl[j].n, pl[j].d);
    let ge = |p: &[DVec3], j: usize| clip_half(p, -pl[j].n, -pl[j].d);
    let others = |k: usize| (0..pl.len()).filter(move |&j| j != k);
    match rec.combine {
        Combine::One => area(z),
        Combine::Max2 | Combine::Max3 => area(&others(i).fold(z.to_vec(), |p, j| le(&p, j))),
        Combine::Min2 | Combine::Min3 => area(&others(i).fold(z.to_vec(), |p, j| ge(&p, j))),
        Combine::MaxMin(a, b, c) => {
            let (a, b, c) = (a as usize, b as usize, c as usize);
            if i == a {
                // pa = 0 and min(pb, pc) <= 0: union of {pb <= 0} and {pc <= 0}
                area(&le(z, b)) + area(&le(z, c)) - area(&le(&le(z, b), c))
            } else {
                let o = if i == b { c } else { b };
                area(&le(&ge(z, o), a))
            }
        }
        Combine::MinMax(a, b, c) => {
            let (a, b, c) = (a as usize, b as usize, c as usize);
            if i == a {
                area(&ge(z, b)) + area(&ge(z, c)) - area(&ge(&ge(z, b), c))
            } else {
                let o = if i == b { c } else { b };
                area(&ge(&le(z, o), a))
            }
        }
    }
}

/// Build the record (or split) for the box [lo, hi] from the faces that may cross it; `rim_segs` the sheet's rim
/// segments (only whether one crosses the box is read).
#[must_use]
pub fn build_cell(faces: &[Face], rim_segs: &[RimSeg], lo: DVec3, hi: DVec3, depth: u32) -> Built {
    build_cell_to(faces, rim_segs, lo, hi, depth, D_MAX)
}

/// [`build_cell`] with another deepest split than [`D_MAX`] (a census measures what a deeper split resolves).
#[must_use]
pub fn build_cell_to(
    faces: &[Face],
    rim_segs: &[RimSeg],
    lo: DVec3,
    hi: DVec3,
    depth: u32,
    d_max: u32,
) -> Built {
    let polys: Vec<(Vec<DVec3>, DVec3)> = faces
        .iter()
        .filter_map(|f| {
            let p = clip_box(&f.v, lo, hi);
            (p.len() >= 3 && area(&p) > 0.0).then(|| (p, f.n))
        })
        .collect();
    if polys.is_empty() {
        return Built::Empty;
    }
    let rim = rim_segs
        .iter()
        .any(|s| clip_box(&[s.a, s.b, s.b], lo, hi).len() >= 2);
    let gs = group(polys);
    let why = if gs.len() > MAX_PLANES {
        format!("{} planes", gs.len())
    } else if let Some(cb) = combine_of(&gs) {
        let rec = PlaneRecord {
            planes: gs.iter().map(|g| g.plane).collect(),
            combine: cb,
            rims: Vec::new(),
        };
        match certify(&rec, &gs, lo, hi, rim) {
            Ok(()) => return Built::Record(rec),
            Err(e) => e,
        }
    } else {
        "a pair of groups crosses inside the cell".to_string()
    };
    if depth >= d_max {
        return Built::Error(why);
    }
    let m = 0.5 * (lo + hi);
    let kids = (0..8)
        .map(|k| {
            let pick = |bit: usize, axis: usize| {
                if k >> bit & 1 == 0 {
                    (lo[axis], m[axis])
                } else {
                    (m[axis], hi[axis])
                }
            };
            let (x, y, z) = (pick(2, 0), pick(1, 1), pick(0, 2));
            build_cell_to(
                faces,
                rim_segs,
                DVec3::new(x.0, y.0, z.0),
                DVec3::new(x.1, y.1, z.1),
                depth + 1,
                d_max,
            )
        })
        .collect();
    Built::Split(kids)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad(a: DVec3, b: DVec3, c: DVec3, d: DVec3) -> [Face; 2] {
        [Face::new(a, b, c), Face::new(a, c, d)]
    }

    /// A fold along the x axis: face A in z = 0 for y in [0, 1] (normal +z), face B from the fold edge at dihedral
    /// `phi` measured from A, with the normal on the same side. `convex`: B bends down (a ridge), else up (a valley).
    fn fold(phi_deg: f64, convex: bool) -> Vec<Face> {
        let (s, c) = phi_deg.to_radians().sin_cos();
        let dz = if convex { -s } else { s };
        let mut f = quad(
            DVec3::new(-1.0, 0.0, 0.0),
            DVec3::new(2.0, 0.0, 0.0),
            DVec3::new(2.0, 1.0, 0.0),
            DVec3::new(-1.0, 1.0, 0.0),
        )
        .to_vec();
        // B goes towards -y; wind it so its normal is on the +z side of A's continuation
        f.extend(quad(
            DVec3::new(-1.0, -c, dz),
            DVec3::new(2.0, -c, dz),
            DVec3::new(2.0, 0.0, 0.0),
            DVec3::new(-1.0, 0.0, 0.0),
        ));
        f
    }

    fn rec_of(b: &Built) -> &PlaneRecord {
        match b {
            Built::Record(r) => r,
            other => panic!("expected a record, got {other:?}"),
        }
    }

    // oracle: a flat sheet is one plane, s = z exactly
    #[test]
    fn a_flat_sheet_is_one_plane_with_s_equal_to_z() {
        let f = quad(
            DVec3::new(-1.0, -1.0, 0.1),
            DVec3::new(2.0, -1.0, 0.1),
            DVec3::new(2.0, 2.0, 0.1),
            DVec3::new(-1.0, 2.0, 0.1),
        );
        let b = build_cell(&f, &[], DVec3::ZERO, DVec3::splat(0.25), 0);
        let r = rec_of(&b);
        assert_eq!(r.combine, Combine::One);
        for x in [DVec3::new(0.1, 0.1, 0.2), DVec3::new(0.2, 0.05, 0.0)] {
            assert!((r.s(x) - (x.z - 0.1)).abs() < 1e-12, "{}", r.s(x));
        }
    }

    // oracle: a convex fold is max of the two planes, a concave one min; s is 0 on both faces (closed form)
    #[test]
    fn folds_combine_by_convexity_and_vanish_on_both_faces() {
        for (convex, want) in [(true, Combine::Max2), (false, Combine::Min2)] {
            let f = fold(60.0, convex);
            let b = build_cell(
                &f,
                &[],
                DVec3::new(0.0, -0.125, -0.125),
                DVec3::new(0.25, 0.125, 0.125),
                0,
            );
            let r = rec_of(&b);
            assert_eq!(r.combine, want, "convex {convex}");
            let (s, c) = 60f64.to_radians().sin_cos();
            let dz = if convex { -s } else { s };
            for t in [0.02, 0.07, 0.11] {
                assert!(r.s(DVec3::new(0.1, t, 0.0)).abs() < 1e-9, "on A");
                assert!(r.s(DVec3::new(0.1, -c * t, dz * t)).abs() < 1e-9, "on B");
            }
            // above A over A's half: s = z (the other plane is below there)
            let x = DVec3::new(0.1, 0.1, 0.01);
            if convex {
                assert!((r.s(x) - 0.01).abs() < 1e-9, "{}", r.s(x));
            }
        }
    }

    // oracle: the three corner patterns of three faces meeting at a vertex (planes x, y, z through the origin)
    #[test]
    fn three_plane_corners_take_their_pattern() {
        // the corner of the cube [-1, 0]^3, outside normals +x, +y, +z: all three edges convex -> max3
        let o = DVec3::ZERO;
        let faces = vec![
            Face::new(o, DVec3::new(0.0, -1.0, 0.0), DVec3::new(0.0, -1.0, -1.0)),
            Face::new(o, DVec3::new(0.0, -1.0, -1.0), DVec3::new(0.0, 0.0, -1.0)),
            Face::new(o, DVec3::new(0.0, 0.0, -1.0), DVec3::new(-1.0, 0.0, -1.0)),
            Face::new(o, DVec3::new(-1.0, 0.0, -1.0), DVec3::new(-1.0, 0.0, 0.0)),
            Face::new(o, DVec3::new(-1.0, 0.0, 0.0), DVec3::new(-1.0, -1.0, 0.0)),
            Face::new(o, DVec3::new(-1.0, -1.0, 0.0), DVec3::new(0.0, -1.0, 0.0)),
        ];
        let b = build_cell(&faces, &[], DVec3::splat(-0.1), DVec3::splat(0.1), 0);
        let r = rec_of(&b);
        assert_eq!(r.combine, Combine::Max3);
        // s at (0.05, -0.05, -0.05) = max(x, y, z) = 0.05 (by hand)
        assert!((r.s(DVec3::new(0.05, -0.05, -0.05)) - 0.05).abs() < 1e-9);
    }

    // a curved ridge (a roof of two cylinders of radius 2, each tangent at the crest line x-axis to a plane tilted 30 deg,
    // dihedral 120 deg) terminates within D_MAX with 0 errors
    #[test]
    fn a_curved_ridge_terminates() {
        let mut faces = Vec::new();
        let (n, r) = (64usize, 2.0f64);
        let (s30, c30) = (0.5f64, 0.866_025_403_784_438_6f64);
        for side in [-1.0f64, 1.0] {
            // the half y < 0 (side -1) uses the cylinder centred at y = +r/2, the half y > 0 the one at y = -r/2
            let c = DVec3::new(0.0, -side * r * s30, -r * c30);
            let p = |a: f64, x: f64| {
                let th = side * (30f64.to_radians() + a);
                c + DVec3::new(x, r * th.sin(), r * th.cos())
            };
            for i in 0..n {
                let (a0, a1) = (0.3 * i as f64 / n as f64, 0.3 * (i + 1) as f64 / n as f64);
                let (a, b, cc, d) = (p(a0, -1.0), p(a0, 1.0), p(a1, 1.0), p(a1, -1.0));
                if side < 0.0 {
                    faces.push(Face::new(a, cc, b));
                    faces.push(Face::new(a, d, cc));
                } else {
                    faces.push(Face::new(a, b, cc));
                    faces.push(Face::new(a, cc, d));
                }
            }
        }
        assert!(faces.iter().all(|f| f.n.z > 0.0), "roof normals point up");
        let b = build_cell(
            &faces,
            &[],
            DVec3::new(-0.125, -0.125, -0.125),
            DVec3::new(0.125, 0.125, 0.125),
            0,
        );
        let st = b.stats();
        assert_eq!(st.errors, 0, "{st:?}");
        assert!(st.depth <= D_MAX && st.records > 0, "{st:?}");
    }

    // an apex of 4 sharp creases (a square pyramid's tip, off the split grid) also converges: grouping by an absolute bound
    // merges two adjacent faces once the cell is small enough (deviation ~ h * angle), so it ends in records, not errors
    #[test]
    fn a_four_crease_apex_converges() {
        // the tip off the split grid (a split at a dyadic point would put it on a child corner)
        let t = DVec3::new(0.013, 0.007, 0.004);
        let c = [
            DVec3::new(1.0, 1.0, -1.0),
            DVec3::new(-1.0, 1.0, -1.0),
            DVec3::new(-1.0, -1.0, -1.0),
            DVec3::new(1.0, -1.0, -1.0),
        ]
        .map(|v| v + t);
        let faces: Vec<Face> = (0..4).map(|i| Face::new(t, c[i], c[(i + 1) % 4])).collect();
        let st = build_cell(&faces, &[], DVec3::splat(-0.05), DVec3::splat(0.05), 0).stats();
        assert_eq!(st.errors, 0, "{st:?}");
        assert!(st.depth >= 1 && st.depth <= D_MAX, "{st:?}");
    }

    // two layers facing the same way 0.02 apart separate into different children once the cell is smaller than the gap
    // (0 errors); back-to-back layers are max of 2 planes (a slab); a sheet crossing itself (an X of two planes) has no
    // convex or concave pair until the cell is below GROUP_TOL, where max of the two planes is within the certified bound
    #[test]
    fn stacked_layers_split_apart_a_slab_is_two_planes_and_a_self_crossing_certifies_at_depth() {
        let sq = |z: f64, up: bool| {
            let (a, b, c, d) = (
                DVec3::new(-1.0, -1.0, z),
                DVec3::new(2.0, -1.0, z),
                DVec3::new(2.0, 2.0, z),
                DVec3::new(-1.0, 2.0, z),
            );
            if up {
                quad(a, b, c, d).to_vec()
            } else {
                quad(a, d, c, b).to_vec()
            }
        };
        let (lo, hi) = (DVec3::new(0.0, 0.0, -0.05), DVec3::new(0.1, 0.1, 0.05));
        let mut same = sq(0.0, true);
        same.extend(sq(-0.02, true));
        let st = build_cell(&same, &[], lo, hi, 0).stats();
        assert!(st.errors == 0 && st.depth >= 2, "{st:?}");
        let mut slab = sq(0.0, true);
        slab.extend(sq(-0.02, false));
        let b = build_cell(&slab, &[], lo, hi, 0);
        let r = rec_of(&b);
        assert_eq!(r.combine, Combine::Max2);
        // by hand: s = max(z, -z - 0.02); 0 on both layers, -0.01 midway
        assert!(
            r.s(DVec3::new(0.05, 0.05, 0.0)).abs() < 1e-9
                && r.s(DVec3::new(0.05, 0.05, -0.02)).abs() < 1e-9
        );
        assert!((r.s(DVec3::new(0.05, 0.05, -0.01)) + 0.01).abs() < 1e-9);
        // the X: z = 0.003 (normal +z) and y = 0.004 (normal +y), both through the whole box, crossing off the split grid
        let mut x = sq(0.003, true);
        let (a, b2, c, d) = (
            DVec3::new(-1.0, 0.004, -1.0),
            DVec3::new(2.0, 0.004, -1.0),
            DVec3::new(2.0, 0.004, 2.0),
            DVec3::new(-1.0, 0.004, 2.0),
        );
        x.extend(quad(a, d, c, b2));
        assert!(x[2].n.y > 0.99, "the second plane's normal is +y");
        // once the cell holding the crossing line is smaller than about GROUP_TOL, max of the two planes stays within
        // 2 GROUP_TOL of both facets there, so the X also certifies (measured: no build error at D_MAX)
        let st = build_cell(&x, &[], lo, hi, 0).stats();
        eprintln!("self-crossing X: {st:?}");
        assert!(st.errors == 0 && st.depth >= 1, "{st:?}");
    }
}
