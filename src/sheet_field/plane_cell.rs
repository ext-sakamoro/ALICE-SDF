//! Plane records: a sheet's surface inside one cell as at most 3 planes and a fixed combine rule.
//!
//! They are for the cells where the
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
//! 5. Certificate (design §2), with margin m = [`EPS_SEAM`] / 4 and the quantisation bound pb ([`position_bound`]):
//!    (grouping) every vertex of a group's facets is within m + pb of its plane; (coverage) each facet lies where the
//!    combine selects its group, within m; (outline) each facet lies on the inner side of its group's rim planes,
//!    within m; (no extra zero set) every point of a plane's zero set that the record accepts in the box is within m
//!    of that plane's facets. Side tests are exact (TwoProduct and an expansion sum). Uncertified -> split.
//!
//! A cell that is still uncertified at depth [`D_MAX`] is a build error, never a fallback. The case is an apex (4 or more
//! sharp creases meeting) or two layers of the sheet inside one cell.
//!
//! Value away from the zero set: max / min of planes is at most the Euclidean distance, so it is a lower bound and keeps
//! sphere tracing safe.

use glam::DVec3;

use crate::compiled::real::{law_max_f64, law_min_f64, LawMinMax};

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
    /// The rim planes, each paired with the surface plane it bounds, in the order of their surface plane.
    pub rims: Vec<RimPlane>,
    /// Per surface plane, where its d_b comes from.
    pub rim_combine: Vec<RimSide>,
}

/// Where a surface plane's d_b comes from in a record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RimSide {
    /// No rim reaches it in the cell: d_b is the certified inside value [`D_B_INSIDE`] (design §3).
    Inside,
    /// The rim line is past the whole cell on the outside (a rim-cover cell beyond the rim whose rim plane lies outside
    /// the cell's offset range, every cell corner over `EPS_SEAM` from it): d_b is the certified outside value
    /// [`D_B_OUTSIDE`].
    Outside,
    /// The combine of its own rim planes (indices count among the rim planes paired with it).
    Planes(Combine),
}

/// d_b of a record plane with no rim plane: the certified "inside" constant (design §3, `<= -EPS_SEAM`).
pub const D_B_INSIDE: f64 = -EPS_SEAM;
/// d_b of a record plane whose rim lies past the whole cell: the certified "outside" constant (`> EPS_SEAM`).
pub const D_B_OUTSIDE: f64 = 2.0 * EPS_SEAM;

/// A rim plane: the plane through a rim line that contains the normal of the surface plane it bounds.
///
/// Its normal points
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

/// The largest angle (rad) between a unit normal and its octahedral 2 x 12-bit code read back (design §2, bound 3).
pub const NORMAL_ANGLE_ERR: f64 = 7.7e-4;
const OCT_MAX: f64 = 4095.0;
const OFF_MAX: f64 = 65535.0;

/// How far quantisation can move a plane anywhere in a cell of size `h` (design rev 4 §2, bound 3):
/// `diag(cell) * angle_err + h / 2^15`.
#[must_use]
pub fn position_bound(h: f64) -> f64 {
    3f64.sqrt() * h * NORMAL_ANGLE_ERR + h / 32768.0
}

fn sign1(v: f64) -> f64 {
    if v < 0.0 {
        -1.0
    } else {
        1.0
    }
}

/// The octahedral coordinates of a unit vector, in [-1, 1]^2.
fn oct_enc(n: DVec3) -> (f64, f64) {
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    let (x, y) = (n.x / l1, n.y / l1);
    if n.z < 0.0 {
        ((1.0 - y.abs()) * sign1(x), (1.0 - x.abs()) * sign1(y))
    } else {
        (x, y)
    }
}

fn oct_dec(qx: u16, qy: u16) -> DVec3 {
    let (qx, qy) = oct_canonical(qx, qy);
    let (x, y) = (
        f64::from(qx) / OCT_MAX * 2.0 - 1.0,
        f64::from(qy) / OCT_MAX * 2.0 - 1.0,
    );
    let z = 1.0 - x.abs() - y.abs();
    let (x, y) = if z < 0.0 {
        ((1.0 - y.abs()) * sign1(x), (1.0 - x.abs()) * sign1(y))
    } else {
        (x, y)
    };
    DVec3::new(x, y, z).normalize()
}

/// One code per normal: on the octahedron's fold edge (`x` or `y` code at 0 or the top) decoding drops the other
/// coordinate's sign, so the two mirrored codes stand for the same normal; keep the one in the upper half. Decoding goes
/// through this too, so mirrored codes read back bit for bit the same normal.
fn oct_canonical(qx: u16, qy: u16) -> (u16, u16) {
    let top = OCT_MAX as u16;
    let mut q = (qx, qy);
    if q.0 == 0 || q.0 == top {
        q.1 = q.1.max(top - q.1);
    }
    if q.1 == 0 || q.1 == top {
        q.0 = q.0.max(top - q.0);
    }
    q
}

/// The plane quantised for the cell of centre `c` and size `h`.
///
/// Returns the stored code (octahedral normal 2 x 12 bits, offset
/// 16 bits over [-h, h] from the centre) and the plane it reads back as. The normal code is the nearest of the 4 grid
/// points around the encoded value (by angle; ties to the lower code); the read-back plane passes through the original
/// plane's foot point of the centre, up to the offset step. `None` when that foot point is farther than `h` from the
/// centre along the normal.
#[must_use]
pub fn quantise(p: &Plane, c: DVec3, h: f64) -> Option<([u16; 3], Plane)> {
    let (ex, ey) = oct_enc(p.n);
    let gx = f64::midpoint(ex, 1.0) * OCT_MAX;
    let gy = f64::midpoint(ey, 1.0) * OCT_MAX;
    let mut best: Option<(f64, u16, u16)> = None;
    for qx in [gx.floor(), gx.ceil()] {
        for qy in [gy.floor(), gy.ceil()] {
            let (qx, qy) = (qx.clamp(0.0, OCT_MAX) as u16, qy.clamp(0.0, OCT_MAX) as u16);
            let ang = oct_dec(qx, qy).dot(p.n);
            if best.is_none_or(|b| ang > b.0) {
                best = Some((ang, qx, qy));
            }
        }
    }
    let (_, qx, qy) = best?;
    let (qx, qy) = oct_canonical(qx, qy);
    let nq = oct_dec(qx, qy);
    let foot = c - p.n * p.eval(c);
    let e = nq.dot(foot - c);
    // NaN e or h reads as outside, as the negated comparison did
    if !matches!(
        e.abs().partial_cmp(&h),
        Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
    ) {
        return None;
    }
    let qd = (f64::midpoint(e / h, 1.0) * OFF_MAX)
        .round()
        .clamp(0.0, OFF_MAX) as u16;
    let eq = (f64::from(qd) / OFF_MAX * 2.0 - 1.0) * h;
    Some((
        [qx, qy, qd],
        Plane {
            n: nq,
            d: nq.dot(c) + eq,
        },
    ))
}

/// The value of a combine over planes `p` at `x`.
fn combine_eval(cb: Combine, p: &dyn Fn(usize) -> f64) -> f64 {
    match cb {
        Combine::One => p(0),
        Combine::Max2 => p(0).law_max(p(1)),
        Combine::Min2 => p(0).law_min(p(1)),
        Combine::Max3 => p(0).law_max(p(1)).law_max(p(2)),
        Combine::Min3 => p(0).law_min(p(1)).law_min(p(2)),
        Combine::MaxMin(a, b, c) => p(a as usize).law_max(p(b as usize).law_min(p(c as usize))),
        Combine::MinMax(a, b, c) => p(a as usize).law_min(p(b as usize).law_max(p(c as usize))),
    }
}

/// The index of the plane whose value a combine takes at the planes' values `p` (ties to the lower index).
fn combine_select(cb: Combine, p: &dyn Fn(usize) -> f64) -> usize {
    let arg = |ks: &[usize], max: bool| {
        ks.iter().copied().fold(ks[0], |b, k| {
            let better = if max { p(k) > p(b) } else { p(k) < p(b) };
            if better {
                k
            } else {
                b
            }
        })
    };
    match cb {
        Combine::One => 0,
        Combine::Max2 => arg(&[0, 1], true),
        Combine::Min2 => arg(&[0, 1], false),
        Combine::Max3 => arg(&[0, 1, 2], true),
        Combine::Min3 => arg(&[0, 1, 2], false),
        Combine::MaxMin(a, b, c) => {
            let (a, b, c) = (a as usize, b as usize, c as usize);
            let inner = arg(&[b.min(c), b.max(c)], false);
            if p(a) >= p(inner) {
                a
            } else {
                inner
            }
        }
        Combine::MinMax(a, b, c) => {
            let (a, b, c) = (a as usize, b as usize, c as usize);
            let inner = arg(&[b.min(c), b.max(c)], true);
            if p(a) <= p(inner) {
                a
            } else {
                inner
            }
        }
    }
}

impl PlaneRecord {
    /// The combine of the rim planes paired with surface plane `i`; `None` when it has none.
    #[must_use]
    pub fn rim_combine_of(&self, i: usize) -> Option<Combine> {
        match self.rim_combine.get(i) {
            Some(RimSide::Planes(cb)) => Some(*cb),
            _ => None,
        }
    }

    /// The surface plane the combine selects at `x`.
    #[must_use]
    pub fn selected(&self, x: DVec3) -> usize {
        combine_select(self.combine, &|i| self.planes[i].eval(x))
    }

    /// `d_b(x)`: the combine of the rim planes paired with the surface plane the combine selects at `x`;
    /// [`D_B_INSIDE`] when that plane has none.
    #[must_use]
    pub fn d_b(&self, x: DVec3) -> f64 {
        let i = self.selected(x);
        match self.rim_combine[i] {
            RimSide::Inside => D_B_INSIDE,
            RimSide::Outside => D_B_OUTSIDE,
            RimSide::Planes(cb) => {
                let own: Vec<&Plane> = self
                    .rims
                    .iter()
                    .filter(|r| usize::from(r.surface) == i)
                    .map(|r| &r.plane)
                    .collect();
                combine_eval(cb, &|k| own[k].eval(x))
            }
        }
    }

    /// The acceptance of a crossing at `x` (design §3): `|s| <= tau_s` and `d_b <= EPS_SEAM`.
    #[must_use]
    pub fn accepts(&self, x: DVec3, tau_s: f64) -> bool {
        self.s(x).abs() <= tau_s && self.d_b(x) <= EPS_SEAM
    }

    /// `s(x)`: the combine of the planes' signed distances.
    #[must_use]
    pub fn s(&self, x: DVec3) -> f64 {
        combine_eval(self.combine, &|i| self.planes[i].eval(x))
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
    Split(Vec<Self>),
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

/// Veltkamp's split constant 2^27 + 1: `x` splits into a high part of 26 significant bits and a low part (Dekker 1971).
const SPLIT: f64 = 134_217_729.0;

/// `x` as `hi + lo` exactly, each with at most 26 significant bits, so a product of two parts is exact in f64.
fn split(x: f64) -> (f64, f64) {
    let c = SPLIT * x;
    let hi = c - (c - x);
    (hi, x - hi)
}

/// `a * b` as `p + e` exactly (`p` the rounded product), Dekker's TwoProduct with plain operations (no fused
/// multiply-add, which the crate's lint set disallows): exact while `|a|`, `|b|` stay below about 2^996 (no overflow in
/// the split) and the product does not underflow, which holds for coordinates and normals of a part.
fn two_product(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let ((ah, al), (bh, bl)) = (split(a), split(b));
    let e = al * bl - (((p - ah * bh) - al * bh) - ah * bl);
    (p, e)
}

/// The largest component of `v`, as `DVec3::max_element` (`x` then `y` then `z`) with the Law maximum.
fn max_el(v: DVec3) -> f64 {
    v.x.law_max(v.y).law_max(v.z)
}

/// `a + b` as `s + e` exactly (`s` the rounded sum).
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// The sign of the exact sum of `terms` (finite, no overflow): the terms are grown into a nonoverlapping expansion
/// (Shewchuk 1997, Grow-Expansion with zero elimination), whose sign is the sign of its largest component.
fn exact_sum_sign(terms: &[f64]) -> std::cmp::Ordering {
    let mut e: Vec<f64> = Vec::with_capacity(terms.len() * 2);
    for &b in terms {
        let mut q = b;
        let mut h = Vec::with_capacity(e.len() + 1);
        for &x in &e {
            let (s, err) = two_sum(q, x);
            if err != 0.0 {
                h.push(err);
            }
            q = s;
        }
        if q != 0.0 {
            h.push(q);
        }
        e = h;
    }
    e.last()
        .map_or(std::cmp::Ordering::Equal, |v| v.total_cmp(&0.0))
}

/// The side of `x` against `p`: the sign of the exact `n . x - d` over the f64 values (design §2: the side tests of the
/// clipping are exact, so no tolerance term enters the bound from them).
#[must_use]
pub fn side_exact(p: &Plane, x: DVec3) -> std::cmp::Ordering {
    let (a, ae) = two_product(p.n.x, x.x);
    let (b, be) = two_product(p.n.y, x.y);
    let (c, ce) = two_product(p.n.z, x.z);
    exact_sum_sign(&[ae, be, ce, a, b, c, -p.d])
}

/// A convex polygon clipped to `n . x <= c`, each vertex classified by the exact side test.
fn clip_half(poly: &[DVec3], n: DVec3, c: f64) -> Vec<DVec3> {
    let pl = Plane { n, d: c };
    let mut out = Vec::with_capacity(poly.len() + 2);
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        let (sa, sb) = (side_exact(&pl, a), side_exact(&pl, b));
        if sa != std::cmp::Ordering::Greater {
            out.push(a);
        }
        let crosses = matches!(
            (sa, sb),
            (std::cmp::Ordering::Less, std::cmp::Ordering::Greater)
                | (std::cmp::Ordering::Greater, std::cmp::Ordering::Less)
        );
        if crosses {
            let (da, db) = (n.dot(a) - c, n.dot(b) - c);
            let t = if da == db {
                0.5
            } else {
                (da / (da - db)).clamp(0.0, 1.0)
            };
            out.push(a + (b - a) * t);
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
            // sign of th as signum().max(0) * 2 - 1 gave it: -1 for -0.0 and NaN, else +1
            let sg = if th.is_nan() || th.is_sign_negative() {
                -1.0
            } else {
                1.0
            };
            let t = sg / (th.abs() + (th * th + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for row in &mut a {
                let (akp, akq) = (row[p], row[q]);
                row[p] = c * akp - s * akq;
                row[q] = s * akp + c * akq;
            }
            let (rp, rq) = (a[p], a[q]);
            a[p] = std::array::from_fn(|k| c * rp[k] - s * rq[k]);
            a[q] = std::array::from_fn(|k| s * rp[k] + c * rq[k]);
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
        .fold(0.0, law_max_f64)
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

/// Pair convexity of two planes and the points they were fitted to: Some(true) convex (each set below the other's
/// plane), Some(false) concave (each above), None neither.
fn convexity(pa: &Plane, a: &[DVec3], pb: &Plane, b: &[DVec3]) -> Option<bool> {
    let below = |p: &Plane, pts: &[DVec3]| pts.iter().all(|v| p.eval(*v) <= GROUP_TOL);
    let above = |p: &Plane, pts: &[DVec3]| pts.iter().all(|v| p.eval(*v) >= -GROUP_TOL);
    if below(pa, b) && below(pb, a) {
        Some(true)
    } else if above(pa, b) && above(pb, a) {
        Some(false)
    } else {
        None
    }
}

/// The combine of up to 3 planes from the convexity of each pair (the same rule for surface planes and, over the sheet
/// outline, for rim planes: a convex outline corner is the intersection of the inside half-planes, so `max`).
fn combine_of(planes: &[Plane], pts: &[Vec<DVec3>]) -> Option<Combine> {
    let cv = |i: usize, j: usize| convexity(&planes[i], &pts[i], &planes[j], &pts[j]);
    match planes.len() {
        1 => Some(Combine::One),
        2 => cv(0, 1).map(|c| if c { Combine::Max2 } else { Combine::Min2 }),
        3 => {
            let e = [(1u8, 2u8, cv(1, 2)?), (0, 2, cv(0, 2)?), (0, 1, cv(0, 1)?)];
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

/// A half-space `p <= 0` (`le`) or `p >= 0`.
type Half = (Plane, bool);

fn clip_term(poly: &[DVec3], term: &[Half]) -> Vec<DVec3> {
    term.iter().fold(poly.to_vec(), |p, (pl, le)| {
        if p.is_empty() {
            p
        } else if *le {
            clip_half(&p, pl.n, pl.d)
        } else {
            clip_half(&p, -pl.n, -pl.d)
        }
    })
}

/// Where, on plane `i`'s zero set, the combine's zero comes from plane `i` (a union of half-space intersections).
fn selected_terms(planes: &[Plane], cb: Combine, i: usize) -> Vec<Vec<Half>> {
    let le = |j: usize| (planes[j], true);
    let ge = |j: usize| (planes[j], false);
    let others = || (0..planes.len()).filter(move |&j| j != i);
    match cb {
        Combine::One => vec![vec![]],
        Combine::Max2 | Combine::Max3 => vec![others().map(le).collect()],
        Combine::Min2 | Combine::Min3 => vec![others().map(ge).collect()],
        Combine::MaxMin(a, b, c) => {
            let (a, b, c) = (a as usize, b as usize, c as usize);
            if i == a {
                vec![vec![le(b)], vec![le(c)]]
            } else {
                let o = if i == b { c } else { b };
                vec![vec![ge(o), le(a)]]
            }
        }
        Combine::MinMax(a, b, c) => {
            let (a, b, c) = (a as usize, b as usize, c as usize);
            if i == a {
                vec![vec![ge(b)], vec![ge(c)]]
            } else {
                let o = if i == b { c } else { b };
                vec![vec![le(o), ge(a)]]
            }
        }
    }
}

/// Where a combine of planes is `<= 0`, as a union of half-space intersections.
fn nonpositive_terms(planes: &[Plane], cb: Combine) -> Vec<Vec<Half>> {
    let le = |j: usize| (planes[j], true);
    match cb {
        Combine::One => vec![vec![le(0)]],
        Combine::Max2 | Combine::Max3 => vec![(0..planes.len()).map(le).collect()],
        Combine::Min2 | Combine::Min3 => (0..planes.len()).map(|j| vec![le(j)]).collect(),
        Combine::MaxMin(a, b, c) => {
            let (a, b, c) = (a as usize, b as usize, c as usize);
            vec![vec![le(a), le(b)], vec![le(a), le(c)]]
        }
        Combine::MinMax(a, b, c) => {
            let (a, b, c) = (a as usize, b as usize, c as usize);
            vec![vec![le(a)], vec![le(b), le(c)]]
        }
    }
}

/// Whether `v` satisfies every half-space of `term` with margin `m` (`p <= m` for `le`, `p >= -m` otherwise).
fn term_holds(term: &[Half], v: DVec3, m: f64) -> bool {
    term.iter().all(|(pl, le)| {
        if *le {
            pl.eval(v) <= m
        } else {
            pl.eval(v) >= -m
        }
    })
}

/// The rim half-space terms of surface plane `i` (where its `d_b <= 0`); one empty term when no rim reaches it, none
/// when the rim lies past the whole cell.
fn inside_terms(rec: &PlaneRecord, i: usize) -> Vec<Vec<Half>> {
    match rec.rim_combine[i] {
        RimSide::Inside => vec![vec![]],
        RimSide::Outside => Vec::new(),
        RimSide::Planes(cb) => {
            let own: Vec<Plane> = rec
                .rims
                .iter()
                .filter(|r| usize::from(r.surface) == i)
                .map(|r| r.plane)
                .collect();
            nonpositive_terms(&own, cb)
        }
    }
}

/// The edge half-spaces of a convex polygon `poly` lying in the plane of normal `n`: per edge the plane through it that
/// contains `n`, normal pointing out of the polygon. A point is in the polygon (in that plane) when it is on the
/// non-positive side of every one.
fn edge_planes(poly: &[DVec3], n: DVec3) -> Vec<Plane> {
    let cen = poly.iter().copied().sum::<DVec3>() / poly.len() as f64;
    (0..poly.len())
        .filter_map(|k| {
            let (a, b) = (poly[k], poly[(k + 1) % poly.len()]);
            let m = (b - a).cross(n).normalize_or_zero();
            if m == DVec3::ZERO {
                return None;
            }
            let m = if m.dot(cen - a) > 0.0 { -m } else { m };
            Some(Plane { n: m, d: m.dot(a) })
        })
        .collect()
}

/// `q` minus the convex polygon of edge half-spaces `edges`: convex pieces (each outside one edge and inside the ones
/// before it).
fn minus_convex(q: &[DVec3], edges: &[Plane]) -> Vec<Vec<DVec3>> {
    let mut rest = q.to_vec();
    let mut out = Vec::new();
    for e in edges {
        if rest.len() < 3 {
            break;
        }
        let piece = clip_half(&rest, -e.n, -e.d);
        if piece.len() >= 3 {
            out.push(piece);
        }
        rest = clip_half(&rest, e.n, e.d);
    }
    out
}

/// The in-plane distance from `x` to the convex polygon `poly` (0 inside), both in the plane of normal `n`.
fn dist_to_convex(x: DVec3, poly: &[DVec3], n: DVec3) -> f64 {
    if edge_planes(poly, n).iter().all(|e| e.eval(x) <= 0.0) {
        return 0.0;
    }
    (0..poly.len())
        .map(|k| {
            let (a, b) = (poly[k], poly[(k + 1) % poly.len()]);
            let ab = b - a;
            let t = ((x - a).dot(ab) / ab.length_squared().law_max(1e-300)).clamp(0.0, 1.0);
            (x - (a + ab * t)).length()
        })
        .fold(f64::INFINITY, law_min_f64)
}

/// Certificate of a record (design §2 as written, on the quantised planes; margin `m = EPS_SEAM / 4`):
/// - grouping: every facet vertex of group `i` is within `m` plus the position bound of plane `i`;
/// - coverage: per facet polygon of group `i`, one term of the combine's selection of plane `i` holds at all its
///   vertices with margin `m` (linear inequalities on a convex polygon: then they hold on the whole polygon), and the
///   sheet outline lies where its paired rim planes accept it: `d_b <= m` at every vertex;
/// - no extra zero set: every accepted piece of plane `i`'s zero set in the box (selection and `d_b <= 0`), less the
///   group's facets (projected onto the plane), lies within `m` of one facet (all its vertices within `m` of that
///   convex facet, so the whole convex piece is). A piece near more than one facet is refused (the cell then splits).
///
/// Side tests are exact ([`side_exact`]); the clipped vertices themselves are rounded, by orders of magnitude less than
/// `m`.
fn certify(
    rec: &PlaneRecord,
    facets: &[Vec<Vec<DVec3>>],
    lo: DVec3,
    hi: DVec3,
) -> Result<(), String> {
    let m = EPS_SEAM / 4.0;
    let pb = position_bound(max_el(hi - lo));
    for (i, polys) in facets.iter().enumerate() {
        let sel = selected_terms(&rec.planes, rec.combine, i);
        let inside = inside_terms(rec, i);
        for poly in polys {
            for v in poly {
                let pi = rec.planes[i].eval(*v);
                if pi.abs() > m + pb {
                    return Err(format!("grouping: group {i} vertex {pi:.3e} off its plane"));
                }
            }
            if !sel
                .iter()
                .any(|t| poly.iter().all(|v| term_holds(t, *v, m)))
            {
                return Err(format!(
                    "coverage: a facet of group {i} is not where the combine selects it"
                ));
            }
            if !inside
                .iter()
                .any(|t| poly.iter().all(|v| term_holds(t, *v, m)))
            {
                return Err(format!(
                    "outline: a facet of group {i} is past its rim planes"
                ));
            }
        }
    }
    for (i, polys) in facets.iter().enumerate() {
        let n = rec.planes[i].n;
        let z = plane_in_box(&rec.planes[i], lo, hi);
        if z.len() < 3 {
            continue;
        }
        let proj: Vec<Vec<DVec3>> = polys
            .iter()
            .filter(|p| p.len() >= 3)
            .map(|p| p.iter().map(|v| *v - n * rec.planes[i].eval(*v)).collect())
            .collect();
        let edges: Vec<Vec<Plane>> = proj.iter().map(|p| edge_planes(p, n)).collect();
        for a in &selected_terms(&rec.planes, rec.combine, i) {
            for b in &inside_terms(rec, i) {
                let term: Vec<Half> = a.iter().chain(b).copied().collect();
                let mut pieces = vec![clip_term(&z, &term)];
                pieces.retain(|q| q.len() >= 3);
                for e in &edges {
                    pieces = pieces.iter().flat_map(|q| minus_convex(q, e)).collect();
                }
                for q in &pieces {
                    let near = proj
                        .iter()
                        .any(|f| q.iter().all(|v| dist_to_convex(*v, f, n) <= m));
                    if !near {
                        let far = q
                            .iter()
                            .map(|v| {
                                proj.iter()
                                    .map(|f| dist_to_convex(*v, f, n))
                                    .fold(f64::INFINITY, law_min_f64)
                            })
                            .fold(0.0, law_max_f64);
                        return Err(format!(
                            "extra zero set: plane {i} accepts a piece up to {far:.3e} from its facets"
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// The rim plane of a rim line through `pts` (at least 2 points) lifted along `n`: its normal is in the surface plane
/// (perpendicular to `n` and to the line), pointing away from `inner`.
fn rim_plane(pts: &[DVec3], n: DVec3, inner: DVec3) -> Plane {
    let c = pts.iter().copied().sum::<DVec3>() / pts.len() as f64;
    let t = if n.x.abs() < 0.9 { DVec3::X } else { DVec3::Y };
    let u = n.cross(t).normalize();
    let w = n.cross(u);
    // 2D principal direction of the points in the plane basis (u, w)
    let (mut suu, mut suw, mut sww) = (0.0, 0.0, 0.0);
    for p in pts {
        let d = *p - c;
        let (a, b) = (d.dot(u), d.dot(w));
        suu += a * a;
        suw += a * b;
        sww += b * b;
    }
    let th = 0.5 * alice_det_math::atan2_64(2.0 * suw, suu - sww);
    let (sn, cs) = alice_det_math::sin_cos64(th);
    let dir = u * cs + w * sn;
    let mut m = dir.cross(n).normalize_or_zero();
    if m.dot(inner - c) > 0.0 {
        m = -m;
    }
    Plane { n: m, d: m.dot(c) }
}

/// One surface group's rim lines inside the box: the rim segments assigned to it, clipped to the box, grouped into lines
/// within GROUP_TOL (longest first). Each line: its points and the inner point of its first segment.
fn rim_lines(segs: &[(Vec<DVec3>, DVec3)], n: DVec3) -> Vec<(Vec<DVec3>, Plane)> {
    let mut idx: Vec<usize> = (0..segs.len()).collect();
    let len = |k: usize| (segs[k].0[1] - segs[k].0[0]).length();
    idx.sort_by(|&a, &b| len(b).total_cmp(&len(a)).then(a.cmp(&b)));
    let mut lines: Vec<(Vec<DVec3>, DVec3, Plane)> = Vec::new();
    for k in idx {
        let (pts, inner) = &segs[k];
        let mut placed = false;
        for l in &mut lines {
            let mut all = l.0.clone();
            all.extend(pts.iter().copied());
            let pl = rim_plane(&all, n, l.1);
            if all.iter().all(|v| pl.eval(*v).abs() <= GROUP_TOL) && pl.eval(*inner) < 0.0 {
                l.0 = all;
                l.2 = pl;
                placed = true;
                break;
            }
        }
        if !placed {
            lines.push((pts.clone(), *inner, rim_plane(pts, n, *inner)));
        }
    }
    lines.into_iter().map(|(p, _, pl)| (p, pl)).collect()
}

/// The quantised record of surface planes `planes` (with their facets and normal sides) and the rim segments `rims`
/// (already clipped: two points each, with the face normal and inner point), or why it cannot be made.
fn make_record(
    planes: &[Plane],
    pts: &[Vec<DVec3>],
    rims: &[RimSeg],
    lo: DVec3,
    hi: DVec3,
) -> Result<PlaneRecord, String> {
    let (c, h) = (0.5 * (lo + hi), max_el(hi - lo));
    if position_bound(h) > GROUP_TOL {
        return Err(format!("cell size {h} over the position bound"));
    }
    let combine = combine_of(planes, pts).ok_or("a pair of groups crosses inside the cell")?;
    let q: Vec<Plane> = planes
        .iter()
        .map(|p| quantise(p, c, h).map(|x| x.1))
        .collect::<Option<_>>()
        .ok_or("a surface plane outside the cell's offset range")?;
    // assign each rim segment to the surface plane it lies on, on the side of its face's normal
    let mut per: Vec<Vec<(Vec<DVec3>, DVec3)>> = vec![Vec::new(); q.len()];
    for r in rims {
        let seg = [r.a, r.b];
        let best = (0..q.len())
            .filter(|&i| q[i].n.dot(r.n) > 0.0)
            .map(|i| {
                (
                    i,
                    seg.iter()
                        .map(|v| q[i].eval(*v).abs())
                        .fold(0.0, law_max_f64),
                )
            })
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        match best {
            Some((i, dev)) if dev <= GROUP_TOL => per[i].push((seg.to_vec(), r.inner)),
            _ => return Err("a rim segment off every surface plane".to_string()),
        }
    }
    let mut out_rims = Vec::new();
    let mut rim_combine = Vec::new();
    for (i, segs) in per.iter().enumerate() {
        if segs.is_empty() {
            rim_combine.push(RimSide::Inside);
            continue;
        }
        let lines = rim_lines(segs, q[i].n);
        if lines.len() > MAX_PLANES {
            return Err(format!("{} rim planes on surface plane {i}", lines.len()));
        }
        let rp: Vec<Plane> = lines
            .iter()
            .map(|l| quantise(&l.1, c, h).map(|x| x.1))
            .collect::<Option<_>>()
            .ok_or("a rim plane outside the cell's offset range")?;
        let rpts: Vec<Vec<DVec3>> = lines.iter().map(|l| l.0.clone()).collect();
        let cb = combine_of(&rp, &rpts).ok_or("a pair of rim lines crosses inside the cell")?;
        rim_combine.push(RimSide::Planes(cb));
        out_rims.extend(rp.into_iter().map(|plane| RimPlane {
            plane,
            surface: i as u8,
        }));
    }
    Ok(PlaneRecord {
        planes: q,
        combine,
        rims: out_rims,
        rim_combine,
    })
}

/// The distance from `x` to the segment [a, b].
fn seg_dist(x: DVec3, a: DVec3, b: DVec3) -> f64 {
    let ab = b - a;
    let t = ((x - a).dot(ab) / ab.length_squared().law_max(1e-300)).clamp(0.0, 1.0);
    (x - (a + ab * t)).length()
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
            (p.len() >= 3 && area(&p) > 0.0).then_some((p, f.n))
        })
        .collect();
    if polys.is_empty() && depth > 0 {
        // a child of a split with no face: no surface there
        return Built::Empty;
    }
    let attempt = if polys.is_empty() {
        // a rim-cover cell no face crosses (a cell handed to the build, depth 0): the extension of the nearest rim segment's face past the rim, cut by that
        // segment's rim plane (design §2: s and d_b both from planes, never an interpolated s with a plane d_b)
        let c = 0.5 * (lo + hi);
        let Some(r) = rim_segs
            .iter()
            .enumerate()
            .min_by(|a, b| {
                seg_dist(c, a.1.a, a.1.b)
                    .total_cmp(&seg_dist(c, b.1.a, b.1.b))
                    .then(a.0.cmp(&b.0))
            })
            .map(|x| *x.1)
        else {
            return Built::Empty;
        };
        let ext = Plane {
            n: r.n,
            d: r.n.dot(r.a),
        };
        if plane_in_box(&ext, lo, hi).len() < 3 {
            return Built::Empty;
        }
        // the rim plane from the whole segment (the line continues through the box's neighbourhood)
        let (cc, h) = (c, max_el(hi - lo));
        let rp = rim_plane(&[r.a, r.b], r.n, r.inner);
        let corners_past = (0..8).all(|k| {
            let x = DVec3::new(
                if k & 4 == 0 { lo.x } else { hi.x },
                if k & 2 == 0 { lo.y } else { hi.y },
                if k & 1 == 0 { lo.z } else { hi.z },
            );
            rp.eval(x) > EPS_SEAM + position_bound(h)
        });
        let rim = match quantise(&rp, cc, h) {
            Some((_, qr)) => Some((
                vec![RimPlane {
                    plane: qr,
                    surface: 0,
                }],
                RimSide::Planes(Combine::One),
            )),
            None if corners_past => Some((Vec::new(), RimSide::Outside)),
            None => None,
        };
        match (quantise(&ext, cc, h), rim) {
            (Some((_, qs)), Some((rims, side))) => {
                let rec = PlaneRecord {
                    planes: vec![qs],
                    combine: Combine::One,
                    rims,
                    rim_combine: vec![side],
                };
                certify(&rec, &[Vec::new()], lo, hi).map(|()| rec)
            }
            _ => Err("the extension or its rim plane outside the cell's offset range".to_string()),
        }
    } else {
        let gs = group(polys);
        if gs.len() > MAX_PLANES {
            Err(format!("{} planes", gs.len()))
        } else {
            let planes: Vec<Plane> = gs.iter().map(|g| g.plane).collect();
            let pts: Vec<Vec<DVec3>> = gs
                .iter()
                .map(|g| g.polys.iter().flatten().copied().collect())
                .collect();
            let clipped: Vec<RimSeg> = rim_segs
                .iter()
                .filter_map(|r| {
                    let p = clip_box(&[r.a, r.b, r.b], lo, hi);
                    (p.len() >= 2).then(|| {
                        let (mut a, mut b) = (p[0], p[0]);
                        for v in &p {
                            if (*v - p[0]).length() > (b - a).length() {
                                b = *v;
                            }
                        }
                        if (b - a).length() == 0.0 {
                            a = r.a;
                            b = r.b;
                        }
                        RimSeg { a, b, ..*r }
                    })
                })
                .filter(|r| (r.b - r.a).length() > 0.0)
                .collect();
            let facets: Vec<Vec<Vec<DVec3>>> = gs.iter().map(|g| g.polys.clone()).collect();
            make_record(&planes, &pts, &clipped, lo, hi)
                .and_then(|rec| certify(&rec, &facets, lo, hi).map(|()| rec))
        }
    };
    let why = match attempt {
        Ok(rec) => return Built::Record(rec),
        Err(e) => e,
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

    /// The tolerance of a closed form on a record: the planes are quantised (design §2, bound 3), twice for safety.
    const QB: f64 = 2.0 * 3.4e-4;

    fn quad(a: DVec3, b: DVec3, c: DVec3, d: DVec3) -> [Face; 2] {
        [Face::new(a, b, c), Face::new(a, c, d)]
    }

    /// A fold along the x axis: face A in z = 0 for y in [0, 1] (normal +z), face B from the fold edge at dihedral
    /// `phi` measured from A, with the normal on the same side. `convex`: B bends down (a ridge), else up (a valley).
    fn fold(phi_deg: f64, convex: bool) -> Vec<Face> {
        let (s, c) = alice_det_math::sin_cos64(phi_deg.to_radians());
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

    // oracle (closed form): the grouping bound for a 0.25 box is m + pb, m = EPS_SEAM / 4 = 2.5e-3 and
    // pb = sqrt(3) * 0.25 * NORMAL_ANGLE_ERR + 0.25 / 2^15 = 3.334e-4 + 7.6e-6 = 3.410e-4, so m + pb = 2.841e-3.
    // A facet at z = 0.003 is 1.6e-4 past it and is refused by grouping (first check); a margin raised by more than
    // 6 % (2m + pb = 5.341e-3 among them) lets it through grouping, and the containment check then refuses it under
    // another name, so the assert on "grouping" is red. The same facet at z = 0.002 (below m, so containment holds)
    // passes; a margin lowered by more than a third refuses it.
    #[test]
    fn a_facet_off_its_plane_by_more_than_the_margin_is_refused() {
        let bound = EPS_SEAM / 4.0 + position_bound(0.25);
        assert!((bound - 2.841e-3).abs() < 1e-6, "bound {bound}");
        assert!(bound < 0.003 && 0.003 < 2.0 * EPS_SEAM / 4.0 + position_bound(0.25));
        let rec = PlaneRecord {
            planes: vec![Plane {
                n: DVec3::Z,
                d: 0.0,
            }],
            combine: Combine::One,
            rims: Vec::new(),
            rim_combine: vec![RimSide::Inside],
        };
        let (lo, hi) = (DVec3::new(0.0, 0.0, -0.125), DVec3::new(0.25, 0.25, 0.125));
        let sq = |z: f64| {
            vec![vec![vec![
                DVec3::new(0.0, 0.0, z),
                DVec3::new(0.25, 0.0, z),
                DVec3::new(0.25, 0.25, z),
                DVec3::new(0.0, 0.25, z),
            ]]]
        };
        let off = certify(&rec, &sq(0.003), lo, hi);
        assert!(
            off.as_ref().is_err_and(|e| e.contains("grouping")),
            "{off:?}"
        );
        assert_eq!(certify(&rec, &sq(0.002), lo, hi), Ok(()));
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
            assert!((r.s(x) - (x.z - 0.1)).abs() <= QB, "{}", r.s(x));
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
            let (s, c) = alice_det_math::sin_cos64(60f64.to_radians());
            let dz = if convex { -s } else { s };
            for t in [0.02, 0.07, 0.11] {
                assert!(r.s(DVec3::new(0.1, t, 0.0)).abs() <= QB, "on A");
                assert!(r.s(DVec3::new(0.1, -c * t, dz * t)).abs() <= QB, "on B");
            }
            // above A over A's half: s = z (the other plane is below there)
            let x = DVec3::new(0.1, 0.1, 0.01);
            if convex {
                assert!((r.s(x) - 0.01).abs() <= QB, "{}", r.s(x));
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
        assert!((r.s(DVec3::new(0.05, -0.05, -0.05)) - 0.05).abs() <= QB);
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
                c + DVec3::new(
                    x,
                    r * alice_det_math::sin64(th),
                    r * alice_det_math::cos64(th),
                )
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
            r.s(DVec3::new(0.05, 0.05, 0.0)).abs() <= QB
                && r.s(DVec3::new(0.05, 0.05, -0.02)).abs() <= QB
        );
        assert!((r.s(DVec3::new(0.05, 0.05, -0.01)) + 0.01).abs() <= QB);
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

    /// oracle: integer arithmetic. a = 2^53 - 1 and b = 2^52 + 3 are exact in f64 and their product fits i128, so
    /// p + e must equal a x b exactly as integers (p and e are integers here: |e| >= 1 is below 2^53).
    #[test]
    fn two_product_is_exact_against_integers() {
        for (a, b) in [
            ((1i64 << 53) - 1, (1i64 << 52) + 3),
            (987_654_321_987, 123_456_789_123),
            (-(1i64 << 50) - 7, 3_000_000_019),
        ] {
            let (p, e) = two_product(a as f64, b as f64);
            assert_eq!(
                p as i128 + e as i128,
                i128::from(a) * i128::from(b),
                "{a} x {b}: p {p} e {e}"
            );
        }
    }
}
