//! Plane records: a sheet's surface inside one cell as at most 3 planes and a fixed combine rule.
//!
//! They are for the cells where the
//! trilinear `s` cannot follow the surface (folds, ridges, corners). The record is field data of fixed size: the cell
//! holds no vertex or index list, and evaluating it intersects no triangle. Triangles are read only by the build.
//!
//! Build ([`build_cell_counted`]), per cell box:
//! 1. Clip every face crossing the box to the box (convex polygons).
//! 2. Group the polygons into planes. A polygon joins a group when the group's least-squares plane (fitted to all the
//!    group's polygon vertices, normal oriented with the faces' normals) stays within the margin m(h) ([`margin`]) of every vertex of
//!    every polygon of the group. The distance to a plane is linear on a polygon, so the vertex check bounds the whole
//!    polygon (Ju 2002 / Kobbelt 2001 style: approximation with a certified absolute bound).
//! 3. More than [`MAX_PLANES`] groups -> split the cell into 8 (Frisken 2000), down to [`D_MAX`].
//! 4. Combine from the edges (`combine_by_edges`, the one rule for surface planes and for the rim lines of the sheet
//!    outline): each pair of groups that meets in the cell is convex (`max`) or concave (`min`) by the side its
//!    elements at the shared edge lie on (the edge rule: elements of the group elsewhere in the cell do not count).
//!    With 3 planes and 3 edges, all convex -> `max3`, all concave -> `min3`, one concave pair (b, c) ->
//!    `max(a, min(b, c))`, one convex pair (b, c) -> `min(a, max(b, c))`; with a chain of 2 edges a-b, b-c (a step, or
//!    a and c meeting outside the region) `max3` / `min3` when the two ops agree, and else both `op_ab(a, op_bc(b, c))`
//!    and `op_bc(op_ab(a, b), c)`, of which the certificate chooses. Fewer
//!    edges, or elements on both sides of an edge -> split. A pair whose edge line misses the cell (parallel, or fitted
//!    almost parallel) is read by its whole faces: a slab's two faces are convex, a gap's concave, two faces facing the
//!    same way neither (no edge, so a step stays a chain); a slab or gap thinner than m(h) is split, and
//!    refused at once when it is thinner than the finest cell's margin all over the cell.
//!    Beside a third plane such a pair is the third edge (a plate meeting a wall: `min(b, max(a, c))`).
//! 5. Certificate, with margin m = `margin(h)` ([`margin`]) and the quantisation bound pb ([`position_bound`]):
//!    (grouping) every vertex of a group's facets is within m + pb of its plane; (coverage) each facet lies where the
//!    combine selects its group, within m; (outline) each facet lies on the inner side of its group's rim planes,
//!    within m; (no extra zero set) a part of a plane's zero set that the record accepts in the box lies over the
//!    plane's own facets or within m of them in the plane, or within m + pb of one face of the sheet on the same side (its
//!    height over the face, or its distance in space): as near the sheet as grouping lets the plane pass its own facets. An in-plane distance alone grows without bound as a fold gets
//!    shallow: a plane off by e moves the crease by e / sin(angle), while the surface stays e apart. Side tests are
//!    exact (TwoProduct and an expansion sum). Uncertified -> split.
//!    What it guarantees: every zero-set piece is within m + pb of its facet's plane; its distance to the sheet is at
//!    most m + pb when a face beside the own facets accepts it, and at most hypot(m, m + pb) when an own facet does. The
//!    certificate also cross-checks the choice: the combines of the same planes that certify must all be one function,
//!    else split. Two combines are one function when they pick the same plane on every ordering of the planes' values
//!    that holds on a part of the cell with nonempty interior (`certifying_functions`), with no comparison of values;
//!    an ordering within m of empty whose two picks differ by more than m where it holds splits the cell.
//!
//! Before 3-5, a cell that a contact of 3 or more half-sheets (a junction, a crossing) crosses from wall to wall, read
//! at the band of the finest cell, is refused at once (`unsplittable_contact`): no split separates it and this builder
//! has no record for it. Any other contact splits, and the finest cells on it end as errors.
//!
//! A cell that is still uncertified at depth [`D_MAX`] is a build error, never a fallback. The case is an apex (4 or more
//! sharp creases meeting) or two layers of the sheet inside one cell.
//!
//! Value away from the zero set: max / min of planes is at most the Euclidean distance, so it is a lower bound and keeps
//! sphere tracing safe.

use glam::DVec3;

use super::kink_build::closest_dist;
use crate::compiled::real::{law_max_f64, law_min_f64, LawMinMax};

/// The one geometric seam tolerance (mm): the width below which two surfaces are the same surface for the gate.
pub const EPS_SEAM: f64 = 0.01;
/// The slope of the certificate's margin in the cell edge `h` ([`margin`]).
///
/// The quantisation bound is `position_bound(h)` ([`position_bound`]) = 1.3642e-3 h, so
/// `position_bound(h) <= margin(h) / 4` needs at least 4 x 1.3642e-3 = 5.457e-3. A dropped piece of surface wider than `MARGIN_K * h` fails the certificate.
pub const MARGIN_K: f64 = 5.5e-3;

/// How far past its rim (in `d_b`) a record of a cell of edge `h` accepts a crossing ([`PlaneRecord::accepts`]).
///
/// The one definition of the band, read by the build, the decoder's checks and every measure of the records.
///
/// `m(h) - pb(h)` ([`margin`], [`position_bound`]). `d_b` is the Euclidean distance past the record's outline, round
/// at convex corners ([`PlaneRecord::d_b`]), so along a straight rim an accepted crossing is at most `m` in-plane past
/// the true rim (the quantised rim plane is within `pb` of it). At a convex corner of inside angle `theta` the quantised
/// corner can lie up to about `pb / sin(theta / 2)` from the true one, so there the bound does not follow from `pb`:
/// the certificate walks the accepted band (a tangent polygon around each corner, at most
/// `band / cos(pi / (2 RIM_CORNER_SIDES))` past it) and measures every piece against the true faces of the sheet, so a
/// corner moved by quantisation is refused rather than accepted. Two sheets welded along a rim each quantise their rim
/// plane, so the band has to bridge `2 pb`: `m >= 3 pb` holds for every cell below [`h_star`], and a cell at or above
/// it is refused.
#[must_use]
pub fn band(h: f64) -> f64 {
    margin(h) - position_bound(h)
}

/// The cell edge at which [`band`] stops bridging two quantised rim planes (`m(h) = 3 pb(h)`).
///
/// Below the margin's cap `MARGIN_K >= 3 pb / h` holds, so the crossing is on the cap, `h* = (EPS_SEAM / 4) / (3 pb(1))`
/// (0.6109).
#[must_use]
pub fn h_star() -> f64 {
    (EPS_SEAM / 4.0) / (3.0 * position_bound(1.0))
}

/// The certificate's margin m for a cell of edge `h`: `min(EPS_SEAM / 4, MARGIN_K * h)`.
///
/// Grouping, the edge rule, the orderings and the certificate all read this one number, from the box they are
/// given (no other state).
#[must_use]
pub fn margin(h: f64) -> f64 {
    (MARGIN_K * h).law_min(EPS_SEAM / 4.0)
}

/// The margin of the box `lo`..`hi` ([`margin`] of its longest edge).
fn box_margin(lo: DVec3, hi: DVec3) -> f64 {
    margin(max_el(hi - lo))
}

/// Near orderings of a build.
///
/// Seen by `orderings_in_box`; where the two picks differ, `same_function` counts each as empty (it holds nowhere in
/// the cell), resolved (B0 + `R_PICK` <= m) or refused (the cell splits). A value the build fills and returns: two
/// builds never share it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NearCounts {
    /// Near orderings seen.
    pub seen: usize,
    /// Near orderings with differing picks that hold nowhere in the cell (no point has every gap at least 0).
    pub empty: usize,
    /// Near orderings with differing picks that agree within the margin where they hold.
    pub resolved: usize,
    /// Near orderings where the two picks can differ by more than the margin: the cell is not certified and splits.
    pub refused: usize,
}

impl NearCounts {
    /// The counts as (seen, empty, resolved, refused).
    #[must_use]
    pub const fn as_array(self) -> [usize; 4] {
        [self.seen, self.empty, self.resolved, self.refused]
    }

    /// The counts of both.
    const fn plus(self, o: Self) -> Self {
        Self {
            seen: self.seen + o.seen,
            empty: self.empty + o.empty,
            resolved: self.resolved + o.resolved,
            refused: self.refused + o.refused,
        }
    }
}

/// Refused junctions and splits after no single side of a build ([`build_cell_census`]).
///
/// A refused junction is a cell that a contact of 4 or more half-sheets (a crossing) or 3 (a junction, k = 3) crosses
/// from wall to wall. A contact that ends in a cell splits it, and its finest cells end as other errors. A value the build fills and returns: two builds never share it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct JunctionCounts {
    /// Cells refused as a crossing (4 half-sheets or more).
    pub crossings: usize,
    /// Cells refused as a junction of 3 half-sheets.
    pub junctions_k3: usize,
    /// Cells split because a pair of groups had no single side at their edge.
    pub no_single_side_splits: usize,
    /// Cells split because the record made from their grouped planes failed the certificate (split-on-fail): the
    /// grouping passed every polygon at m with no quantisation bound, so a failure comes from the combine across
    /// groups. A nonzero count on a part is a finding to report, not a silent recovery.
    pub certify_splits: usize,
    /// The largest ratio, over the build's records and their planes, of the f64 evaluation error bound
    /// [`eval_error_bound`] at the cell's farthest corner to a quarter of the cell's margin m(h) (0 when no record).
    /// Counted, not a gate: below 1 the evaluation of `n . x - d` in f64 stays within m(h) / 4, as the position bound
    /// does; nothing refuses a build above 1.
    pub eval_floor_ratio: f64,
    /// Cells tried again with one group taken apart, by how each try ended.
    pub regroup: RegroupCounts,
}

/// How the second tries of a build ended.
///
/// A cell whose certificate refused a plane away from the sheet is tried once more with that plane's group taken
/// apart. `tried` is the sum of the others. Only a certified try changes the build: any other end keeps the first
/// refusal and the cell splits as without it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RegroupCounts {
    /// Cells tried again.
    pub tried: usize,
    /// Tries that gave a certified record.
    pub certified: usize,
    /// Tries that need more planes than a record holds.
    pub apex: usize,
    /// Tries with two surface groups too close to read a side.
    pub parallel: usize,
    /// Tries with no record for another reason (no single side, a plane outside the offset range, the outline).
    pub no_record: usize,
    /// Tries whose record failed the certificate.
    pub certificate: usize,
    /// Tries where not exactly one function certified.
    pub functions: usize,
}

/// Rounding bound of evaluating `p(x) = n . x - d` in f64.
///
/// f64 is the precision of the ASPL record contract ([`super::plane_file`]). The evaluation is 3 products, 2 sums and
/// a difference, so the bound is `gamma_6 (|n| |x| + |d|)` with `gamma_k = k u / (1 - k u)`, `u = 2^-53` (Higham,
/// Accuracy and Stability of Numerical Algorithms, 2nd ed., §3.1).
#[must_use]
pub fn eval_error_bound(p: &Plane, x: DVec3) -> f64 {
    let u = f64::EPSILON / 2.0;
    let g6 = 6.0 * u / (1.0 - 6.0 * u);
    g6 * (p.n.length() * x.length() + p.d.abs())
}

/// The largest [`eval_error_bound`] of `rec`'s planes (surface and rim) over the corners of `lo`..`hi`, as a
/// ratio to a quarter of the box's margin.
fn eval_floor_ratio(rec: &PlaneRecord, lo: DVec3, hi: DVec3) -> f64 {
    let quarter = box_margin(lo, hi) / 4.0;
    let far = lo.abs().law_max(hi.abs());
    rec.planes
        .iter()
        .chain(rec.rims.iter().map(|r| &r.plane))
        .map(|p| eval_error_bound(p, far) / quarter)
        .fold(0.0, f64::law_max)
}

/// The most surface planes one record holds.
pub const MAX_PLANES: usize = 3;
/// The deepest split below a flagged cell.
pub const D_MAX: u32 = 6;
/// The most rim planes one record holds over all its surface planes (2 bits of the stored leaf header).
///
/// A cell whose certified record needs more is not certified and splits like any other uncertified cell.
pub const MAX_RIMS: usize = 3;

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
    /// No rim reaches it in the cell: d_b is the certified inside value [`D_B_INSIDE`].
    Inside,
    /// The rim line is past the whole cell on the outside (a rim-cover cell beyond the rim whose rim plane lies outside
    /// the cell's offset range, every cell corner over `EPS_SEAM` from it): d_b is the certified outside value
    /// [`D_B_OUTSIDE`].
    Outside,
    /// The combine of its own rim planes (indices count among the rim planes paired with it).
    Planes(Combine),
}

/// d_b of a record plane with no rim plane: the certified "inside" constant (`<= -EPS_SEAM`).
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

/// The largest angle (rad) between a unit normal and its octahedral 2 x 12-bit code read back.
pub const NORMAL_ANGLE_ERR: f64 = 7.7e-4;
const OCT_MAX: f64 = 4095.0;
const OFF_MAX: f64 = 65535.0;

/// How far quantisation can move a plane anywhere in a cell of size `h`:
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
    let (code, e) = nearest_code(p, c, h)?;
    // NaN e or h reads as outside, as the negated comparison did
    if !matches!(
        e.abs().partial_cmp(&h),
        Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
    ) {
        return None;
    }
    Some((code, dequantise(code, c, h)))
}

/// The code of [`quantise`] without its range, and the plane's offset from the centre along the coded normal.
///
/// The offset code is clamped to its two ends. The range is a rule for the plane a record is made from; a plane read
/// back from an end code has its offset at `h`, which worked out again can round to just over `h`.
pub(crate) fn nearest_code(p: &Plane, c: DVec3, h: f64) -> Option<([u16; 3], f64)> {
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
    let qd = (f64::midpoint(e / h, 1.0) * OFF_MAX)
        .round()
        .clamp(0.0, OFF_MAX) as u16;
    Some(([qx, qy, qd], e))
}

/// The plane a stored code reads back as in the cell of centre `c` and size `h`: the same expressions [`quantise`]
/// returns its plane with, so a file reader reproduces the certified plane bit for bit.
#[must_use]
pub fn dequantise(code: [u16; 3], c: DVec3, h: f64) -> Plane {
    let nq = oct_dec(code[0], code[1]);
    let eq = (f64::from(code[2]) / OFF_MAX * 2.0 - 1.0) * h;
    Plane {
        n: nq,
        d: nq.dot(c) + eq,
    }
}

/// Whether an octahedral normal code is the one [`quantise`] stores for its normal (the canonical one of two mirrored
/// codes on the fold edge).
#[must_use]
pub fn oct_code_is_canonical(qx: u16, qy: u16) -> bool {
    qx <= OCT_MAX as u16 && qy <= OCT_MAX as u16 && oct_canonical(qx, qy) == (qx, qy)
}

/// A cell's centre and size as the build quantises in it: `c = (lo + hi) / 2`, `h` the largest edge.
#[must_use]
pub fn cell_centre_size(lo: DVec3, hi: DVec3) -> (DVec3, f64) {
    (0.5 * (lo + hi), max_el(hi - lo))
}

/// Child `k` (x-major, `x * 4 + y * 2 + z`) of the box `lo`..`hi` split at its midpoint, as the build splits.
#[must_use]
pub fn child_box(lo: DVec3, hi: DVec3, k: usize) -> (DVec3, DVec3) {
    let m = 0.5 * (lo + hi);
    let pick = |bit: usize, axis: usize| {
        if k >> bit & 1 == 0 {
            (lo[axis], m[axis])
        } else {
            (m[axis], hi[axis])
        }
    };
    let (x, y, z) = (pick(2, 0), pick(1, 1), pick(0, 2));
    (DVec3::new(x.0, y.0, z.0), DVec3::new(x.1, y.1, z.1))
}

/// The sides of the tangent polygon the certificate walks around a convex rim corner (`band_terms`).
///
/// The polygon reaches at most `w / cos(pi / (2 RIM_CORNER_SIDES))` (1.0196 w) past the corner, against the round band's `w`.
pub const RIM_CORNER_SIDES: u32 = 8;

/// The smallest `|n_i x n_j|` at which two rim planes are rounded at their corner.
///
/// Read by `rim_pair` and `rim_corner_tangents`. `|n_i x n_j|` of two unit normals is computed to within about `4 eps` (absolute), so at
/// `2^-24` its relative error is at most `2^-26` and `d_b` past the corner is good to about `2^-27` relative. Below it
/// (the planes within `6e-8` rad of parallel or of opposite) `d_b` is the sharp `max` and the certificate walks the
/// sharp corner, which covers it.
pub const RIM_PAIR_SIN_MIN: f64 = 1.0 / 16_777_216.0;

/// The distance from `x` to the wedge `{p_i <= 0, p_j <= 0}` of two rim planes `a`, `b` from their values `pi`, `pj`
/// at `x`: past the corner line (the foot of `x` on each plane outside the other, `pj - c pi > 0` and `pi - c pj > 0`:
/// `x - o` is a non-negative mix of the two normals, so `pi + pj > 0`; at an acute corner one of `pi`, `pj` can still be
/// negative there) it is the distance to that line, `sqrt((pi^2 + pj^2 - 2 c pi pj) / s^2)` with `c = n_a . n_b`, `s = |n_a x n_b|`; elsewhere, and for
/// planes within [`RIM_PAIR_SIN_MIN`] of parallel or opposite, `max(pi, pj)`. The numerator is written with
/// `1 - c = s^2 / (1 + c)` (or `1 + c = s^2 / (1 - c)` when `c < 0`) so that neither near-parallel nor near-opposite
/// planes cancel. It is continuous across the border of the corner zone (it gives `max` there).
fn rim_pair(a: &Plane, b: &Plane, pi: f64, pj: f64) -> f64 {
    let c = a.n.dot(b.n);
    let sn = a.n.cross(b.n).length();
    if sn >= RIM_PAIR_SIN_MIN && pj - c * pi > 0.0 && pi - c * pj > 0.0 {
        let s2 = sn * sn;
        let num = if c >= 0.0 {
            (pi - pj) * (pi - pj) + 2.0 * (s2 / (1.0 + c)) * pi * pj
        } else {
            (pi + pj) * (pi + pj) - 2.0 * (s2 / (1.0 - c)) * pi * pj
        };
        (num / s2).sqrt()
    } else {
        pi.law_max(pj)
    }
}

/// `d_b` over the rim planes `own` of one surface plane combined by `cb`: the combine with
/// every convex pair rounded ([`rim_pair`]); on and inside the outline it is the combine itself. Outside the outline,
/// when the rim planes contain the surface normal (the build makes each rim plane so, [`rim_plane`]; quantising its
/// normal tilts it by at most the quantisation angle) it is the Euclidean distance to the outline: a `min` is the
/// smallest of its parts', and a convex polygon's distance is the largest of its pairs' wedge distances because the
/// nearest point has at most two active planes in 2D. Otherwise a `Max3` is a lower bound of that distance (a third
/// plane can be active); the certificate walks `d_b <= w` and measures it against the true faces, so a lower bound
/// stays sound.
fn rim_eval(cb: Combine, own: &[&Plane], x: DVec3) -> f64 {
    let p = |k: usize| own[k].eval(x);
    let pair = |i: usize, j: usize| rim_pair(own[i], own[j], p(i), p(j));
    match cb {
        Combine::One => p(0),
        Combine::Max2 => pair(0, 1),
        Combine::Min2 => p(0).law_min(p(1)),
        Combine::Max3 => pair(0, 1).law_max(pair(0, 2)).law_max(pair(1, 2)),
        Combine::Min3 => p(0).law_min(p(1)).law_min(p(2)),
        Combine::MaxMin(a, b, c) => {
            let (a, b, c) = (a as usize, b as usize, c as usize);
            pair(a, b).law_min(pair(a, c))
        }
        Combine::MinMax(a, b, c) => p(a as usize).law_min(pair(b as usize, c as usize)),
    }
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

    /// `d_b(x)`: the combine of the rim planes paired with the surface plane the combine selects at `x`, with every
    /// convex corner rounded: outside a convex corner it is the Euclidean distance to the corner line (the line where
    /// the two rim planes meet, normal to the surface when the rim planes contain the surface normal), not the larger
    /// plane value; [`D_B_INSIDE`] when that plane has none. The build's certificate, the decoder's checks and
    /// [`Self::accepts`] all read this one function.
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
                rim_eval(cb, &own, x)
            }
        }
    }

    /// The acceptance of a crossing at `x` in this record's cell of edge `h`: `|s| <= tau_s` and
    /// `d_b <= band(h)` ([`band`]).
    #[must_use]
    pub fn accepts(&self, x: DVec3, tau_s: f64, h: f64) -> bool {
        self.s(x).abs() <= tau_s && self.d_b(x) <= band(h)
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
    /// Uncertified at [`D_MAX`], or refused at once (a reason starting `refused: `): why. A file is never made of a
    /// tree with one (`CellTree::from_built` fails the build).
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

/// The side of `x` against `p`: the sign of the exact `n . x - d` over the f64 values (the side tests of the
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

#[derive(Clone)]
struct Group {
    polys: Vec<Vec<DVec3>>,
    /// The mesh normal of each polygon's whole face.
    normals: Vec<DVec3>,
    nsum: DVec3,
    plane: Plane,
}

/// The certificate's grouping test of one polygon against a plane: the value at the first vertex farther than
/// `m + pb` from the plane, or None when every vertex is within it. [`certify`] calls it with the quantisation bound
/// pb; [`group`] with pb = 0.
fn off_plane(pl: &Plane, poly: &[DVec3], m: f64, pb: f64) -> Option<f64> {
    poly.iter().map(|v| pl.eval(*v)).find(|e| e.abs() > m + pb)
}

/// A total order of polygons with their normals by content: vertex count, then each vertex's coordinates, then the
/// normal (`total_cmp`, so the order does not depend on where the polygon sat in the input).
fn poly_order(a: &(Vec<DVec3>, DVec3), b: &(Vec<DVec3>, DVec3)) -> std::cmp::Ordering {
    let key = |p: &(Vec<DVec3>, DVec3)| {
        p.0.iter()
            .chain(std::iter::once(&p.1))
            .flat_map(|v| [v.x, v.y, v.z])
            .collect::<Vec<f64>>()
    };
    let (ka, kb) = (key(a), key(b));
    a.0.len().cmp(&b.0.len()).then_with(|| {
        ka.iter()
            .zip(&kb)
            .map(|(x, y)| x.total_cmp(y))
            .find(|o| o.is_ne())
            .unwrap_or(std::cmp::Ordering::Equal)
    })
}

/// Group the polygons of the box `lo`..`hi` into planes: a polygon joins a group when the group's refitted plane
/// passes the certificate's grouping test ([`off_plane`]) at the box's margin ([`box_margin`]) with no quantisation
/// bound (the planes are quantised after grouping, and the certificate then allows m plus that bound).
///
/// The order is canonical, independent of the input order: by area (largest first), then by the polygon's vertex
/// coordinates and normal ([`poly_order`]); equal keys are equal polygons, which group the same either way.
fn group(polys: Vec<(Vec<DVec3>, DVec3)>, lo: DVec3, hi: DVec3) -> Vec<Group> {
    group_within(polys, box_margin(lo, hi), None)
}

/// Take apart the group `g` of a cell of size `h`: [`group`]'s rule with the position bound as the distance and, between any two
/// polygons of a group, less than the least angle two planes can have in a record ([`sin_theta_min`]).
///
/// The angle is read between the mesh normals of the whole faces. A polygon the cell's wall cuts to a strip lower
/// than the distance lies near any plane through it, so its points cannot tell a fold from a flat sheet.
fn ungroup(g: &Group, h: f64) -> Vec<Group> {
    let polys = g
        .polys
        .iter()
        .cloned()
        .zip(g.normals.iter().copied())
        .collect();
    group_within(
        polys,
        position_bound(h),
        Some(sin_theta_min(edge_band(h), h)),
    )
}

/// [`group`] with the distance `m`, and the sine no two polygons of one group may reach, if any.
fn group_within(polys: Vec<(Vec<DVec3>, DVec3)>, m: f64, sin_max: Option<f64>) -> Vec<Group> {
    let mut idx: Vec<usize> = (0..polys.len()).collect();
    idx.sort_by(|&a, &b| {
        area(&polys[b].0)
            .total_cmp(&area(&polys[a].0))
            .then_with(|| poly_order(&polys[a], &polys[b]))
    });
    let mut groups: Vec<Group> = Vec::new();
    for i in idx {
        let (poly, n) = &polys[i];
        let mut placed = false;
        for g in &mut groups {
            if g.nsum.dot(*n) <= 0.0 {
                continue;
            }
            if sin_max.is_some_and(|s| {
                g.normals
                    .iter()
                    .any(|k| k.dot(*n) <= 0.0 || k.cross(*n).length() >= s)
            }) {
                continue;
            }
            let mut ps = g.polys.clone();
            ps.push(poly.clone());
            let pts: Vec<DVec3> = ps.iter().flatten().copied().collect();
            let pl = fit(&pts, g.nsum + *n);
            if ps.iter().all(|q| off_plane(&pl, q, m, 0.0).is_none()) {
                g.polys = ps;
                g.normals.push(*n);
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
                normals: vec![*n],
                nsum: *n,
                plane: pl,
            });
        }
    }
    groups
}

/// How far from the shared edge line of two surface planes a facet point still counts as on it: the margin
/// ([`margin`]) plus how far quantisation can move a plane in a cell of size `h`.
fn edge_band(h: f64) -> f64 {
    margin(h) + position_bound(h)
}

/// `poly` where `lo_t <= d . x <= hi_t`.
fn clip_span(poly: &[DVec3], d: DVec3, lo_t: f64, hi_t: f64) -> Vec<DVec3> {
    let p = clip_half(poly, d, hi_t);
    if p.is_empty() {
        p
    } else {
        clip_half(&p, -d, -lo_t)
    }
}

/// The span along `d` of the part of `poly` within `band` of plane `pl`, if any.
fn span_near(poly: &[DVec3], pl: &Plane, d: DVec3, band: f64) -> Option<(f64, f64)> {
    let p = clip_half(poly, pl.n, pl.d + band);
    let p = if p.is_empty() {
        p
    } else {
        clip_half(&p, -pl.n, -pl.d + band)
    };
    if p.len() < 2 {
        return None;
    }
    let t = p.iter().map(|v| d.dot(*v));
    Some((
        t.clone().fold(f64::INFINITY, law_min_f64),
        t.fold(f64::NEG_INFINITY, law_max_f64),
    ))
}

/// How [`edge_convexity`] reads a pair: the band, whether the elements run along the edge, whether a pair whose edge
/// line misses the cell is read by [`parallel_convexity`], and the cell box.
#[derive(Debug, Clone, Copy)]
struct EdgeRead {
    band: f64,
    along: bool,
    parallel: bool,
    lo: DVec3,
    hi: DVec3,
}

/// Pair convexity of two groups at their shared edge (the edge rule). Each group is its plane and its elements: the
/// facet polygons of a surface group, or the segments of a rim line. The elements of each group that touch the
/// planes' intersection line (within `band` of the other plane), at a place the other group touches it too, must lie
/// below the other plane (convex: `max`) or above it (concave: `min`), within the box's margin, and reach past it. Only
/// the elements at the shared edge count: an element of the same group elsewhere in the cell (the floor beside a box,
/// past the box's face; an outline segment that the other line's extension crosses) says nothing about that edge.
///
/// `along`: the elements extend along the edge line (surface facets), so the two groups must touch the line over a
/// common stretch longer than `band`, and only that stretch of each element is read. Otherwise (rim segments, all in
/// one surface plane, the edge line being that plane's normal through the outline corner) touching the line at all is
/// meeting there, and the whole element is read.
///
/// `parallel` (in `r`): when the planes' edge line misses the cell box `lo`..`hi` (parallel planes, or fitted planes almost
/// parallel, whose line lies far off), the pair has no edge in the cell; with `parallel` set it is read by
/// [`parallel_convexity`] (the whole elements), else it has none. No angle tolerance: the line's own place decides.
///
/// None: no shared edge in the cell (a missed edge line without `parallel`, or the two groups touching the line at
/// different places), or elements there on both sides. Err: a pair too close to read ([`Unread`]).
fn edge_convexity(
    pa: &Plane,
    ea: &[Vec<DVec3>],
    pb: &Plane,
    eb: &[Vec<DVec3>],
    r: EdgeRead,
) -> Result<Option<bool>, Unread> {
    let EdgeRead {
        band,
        along,
        parallel,
        lo,
        hi,
    } = r;
    let u = pa.n.cross(pb.n);
    // below the least angle (sin = 2 band / h) the line's place in a facet is known only to more than the cell, so
    // the pair is read as parallel and the line is never solved ill-conditioned
    let below_min = along && u.length() < sin_theta_min(band, max_el(hi - lo));
    if below_min || !line_meets_box(pa, pb, u, lo, hi) {
        return if parallel {
            parallel_convexity(pa, ea, pb, eb, box_margin(lo, hi))
        } else {
            Ok(None)
        };
    }
    let d = u.normalize();
    let near = |es: &[Vec<DVec3>], other: &Plane| -> Vec<(usize, (f64, f64))> {
        es.iter()
            .enumerate()
            .filter_map(|(k, p)| span_near(p, other, d, band).map(|s| (k, s)))
            .collect()
    };
    let (sa, sb) = (near(ea, pb), near(eb, pa));
    let m = box_margin(lo, hi);
    let (mut found, mut below, mut above, mut reach) = (false, true, true, false);
    let mut side = |piece: &[DVec3], other: &Plane| {
        for v in piece {
            let e = other.eval(*v);
            below &= e <= m;
            above &= e >= -m;
            reach |= e.abs() > m;
        }
    };
    for (ka, (a0, a1)) in &sa {
        for (kb, (b0, b1)) in &sb {
            if along {
                let (t0, t1) = (a0.law_max(*b0), a1.law_min(*b1));
                if t1 - t0 <= band {
                    continue;
                }
                side(&clip_span(&ea[*ka], d, t0, t1), pb);
                side(&clip_span(&eb[*kb], d, t0, t1), pa);
            } else {
                side(&ea[*ka], pb);
                side(&eb[*kb], pa);
            }
            found = true;
        }
    }
    if !found || !reach || below == above {
        return Ok(None);
    }
    Ok(Some(below))
}

/// The least sine of the angle between two surface planes at which their edge line is read in a cell of size `h`
/// with the band `t` ([`edge_band`]): `2 t / h`. Below it a facet's place along the line is uncertain by more than
/// `h` (the stretch `2 t / sin`).
fn sin_theta_min(t: f64, h: f64) -> f64 {
    2.0 * t / h
}

/// How many times the cut of `faces` by the plane through `x` across `d` (a unit vector) meets the circle of radius `r`
/// round `x`, points closer than `merge` taken as one: 2 on a surface or a fold, 3 on a T, 4 on an X or where a crease
/// rests on a face.
fn arms(faces: &[Face], x: DVec3, d: DVec3, r: f64, merge: f64) -> usize {
    let e = if d.x.abs() < 0.6 { DVec3::X } else { DVec3::Y };
    let u = d.cross(e).normalize();
    let w = d.cross(u);
    let mut seen: Vec<(f64, f64)> = Vec::new();
    for f in faces {
        let side = f.v.map(|v| (v - x).dot(d));
        let at = f.v.map(|v| ((v - x).dot(u), (v - x).dot(w)));
        let mut ends = [(0.0, 0.0); 2];
        let mut n = 0;
        for i in 0..3 {
            let k = (i + 1) % 3;
            if (side[i] < 0.0) != (side[k] < 0.0) {
                let t = side[i] / (side[i] - side[k]);
                ends[n] = (
                    at[i].0 + (at[k].0 - at[i].0) * t,
                    at[i].1 + (at[k].1 - at[i].1) * t,
                );
                n += 1;
            }
        }
        // the plane passes a triangle's border 0 or 2 times
        if n != 2 {
            continue;
        }
        let [p, q] = ends;
        let (ex, ey) = (q.0 - p.0, q.1 - p.1);
        let (a, b, c) = (
            ex * ex + ey * ey,
            p.0 * ex + p.1 * ey,
            p.0 * p.0 + p.1 * p.1 - r * r,
        );
        let (bb, ac) = (b * b, a * c);
        let disc = bb - ac;
        if a == 0.0 || disc <= 0.0 {
            continue;
        }
        for sign in [-1.0, 1.0] {
            let t = (-b + sign * disc.sqrt()) / a;
            // the rounding allowance of a point on a shared edge, which both faces then see (merged below)
            if !(-1e-9..=1.0 + 1e-9).contains(&t) {
                continue;
            }
            let z = (p.0 + ex * t, p.1 + ey * t);
            if seen.iter().all(|s| {
                let (dx, dy) = (s.0 - z.0, s.1 - z.1);
                dx * dx + dy * dy > merge * merge
            }) {
                seen.push(z);
            }
        }
    }
    seen.len()
}

/// The contact of 3 or more arms of `faces` that no split of the box `lo`..`hi` separates, if there is one: the least
/// number of [`arms`] along it and its length.
///
/// - The radius is T of the finest cell the build makes (`h_min`, [`edge_band`]), not of this box: layers closer than
///   this box's band but farther than that one's are separated by a split.
/// - The contact must run along the whole chord of its line in the box, wall to wall, over as many edges as it takes,
///   and the chord must be at least half the box's edge. A contact that ends inside, a curved one, or one across a
///   corner of the box leaves parts a split frees.
/// - Two layers at less than [`sin_theta_min`] are one arm: the build reads them as one plane or as parallel ones.
///
/// Candidate lines: every edge of a face, and the line of two faces that pass through each other. The arms are read in
/// the middle of every half of a finest cell along the chord.
///
/// A point of the line counts only where the sheets are, within e = `merge` / 2 of a face:
///
/// - On the line of two planes, two faces that meet at [`sin_theta_min`] or more must both be there, any two: a diagonal
///   hands the line from one face to the next. Two faces of a plain edge that share one vertex pass each other's plane
///   by a rounding, and their line runs beside the edge, where the circle meets each side twice.
/// - On a mesh edge one face is enough (the other sheet may float within T), but the 3 arms must also be there at the
///   radius (T + e) / sin of the least angle: an edge beside the crease of a fold has the fold's other side within T,
///   so the crease is inside that wider circle, and the fold counts 2 there.
///
/// This only saves splits and names the reason: a contact it does not report still fails the certificate in the
/// finest cells on it.
fn unsplittable_contact(faces: &[Face], lo: DVec3, hi: DVec3, h_min: f64) -> Option<(usize, f64)> {
    let r = edge_band(h_min);
    let merge = r * sin_theta_min(r, h_min);
    let boxes = |f: &Face| {
        (
            f.v[0].law_min(f.v[1]).law_min(f.v[2]),
            f.v[0].law_max(f.v[1]).law_max(f.v[2]),
        )
    };
    let near: Vec<Face> = faces
        .iter()
        .filter(|f| {
            let (mn, mx) = boxes(f);
            mn.cmple(hi + r).all() && mx.cmpge(lo - r).all()
        })
        .copied()
        .collect();
    let least = 0.5 * max_el(hi - lo);
    let sin_min = sin_theta_min(r, h_min);
    let on = 0.5 * merge;
    let far = r + on;
    let holds = |x: DVec3, f: &Face| closest_dist(x, f.v[0], f.v[1], f.v[2]) <= on;
    // a mesh edge: on a face, with 3 arms left once the circle is wide enough to hold a near crease
    let on_edge = |x: DVec3, d: DVec3| {
        near.iter().any(|f| holds(x, f)) && arms(&near, x, d, far / sin_min, far) >= 3
    };
    // the line of two planes: on two faces that meet at the least angle or more
    let on_pair = |x: DVec3, _: DVec3| {
        let at: Vec<&Face> = near.iter().filter(|f| holds(x, f)).collect();
        at.iter()
            .any(|f| at.iter().any(|g| f.n.cross(g.n).length() >= sin_min))
    };
    let along = |p: DVec3, u: DVec3, held: &dyn Fn(DVec3, DVec3) -> bool| -> Option<(usize, f64)> {
        let len = u.length();
        if len == 0.0 {
            return None;
        }
        let d = u / len;
        let (t0, t1) = line_in_box(p, d, lo, hi)?;
        let chord = t1 - t0;
        if chord < least {
            return None;
        }
        let n = (2.0 * chord / h_min).ceil().law_max(1.0);
        let mut k = usize::MAX;
        for i in 0..n as usize {
            let x = p + d * (t0 + chord * (i as f64 + 0.5) / n);
            k = k.min(arms(&near, x, d, r, merge));
            if k < 3 || !held(x, d) {
                return None;
            }
        }
        Some((k, chord))
    };
    for f in &near {
        for i in 0..3 {
            let (a, b) = (f.v[i], f.v[(i + 1) % 3]);
            if let Some(c) = along(a, b - a, &on_edge) {
                return Some(c);
            }
        }
    }
    // a face on both sides of the other's plane
    let across = |f: &Face, g: &Face| {
        let e = f.v.map(|v| g.n.dot(v - g.v[0]));
        e.iter().any(|x| *x > 0.0) && e.iter().any(|x| *x < 0.0)
    };
    for (i, f) in near.iter().enumerate() {
        let (fmn, fmx) = boxes(f);
        for g in &near[i + 1..] {
            let (gmn, gmx) = boxes(g);
            if !(fmn.cmple(gmx).all() && gmn.cmple(fmx).all() && across(f, g) && across(g, f)) {
                continue;
            }
            let u = f.n.cross(g.n);
            let uu = u.dot(u);
            if uu == 0.0 {
                continue;
            }
            let p = (g.n.cross(u) * f.n.dot(f.v[0]) + u.cross(f.n) * g.n.dot(g.v[0])) / uu;
            if let Some(c) = along(p, u, &on_pair) {
                return Some(c);
            }
        }
    }
    None
}

/// The refusal of a cell that a contact of 3 or more arms crosses whole ([`unsplittable_contact`]): no split separates
/// it and this builder has no record for it, so the cell is refused ([`REFUSED`]) with the cell size, and the count
/// goes to `jc`. Layers within the finest margin of each other all over the cell are refused by [`unread_layers`]
/// instead: a closed fin thinner than that is refused there, not here.
fn refuse_contact(
    faces: &[Face],
    lo: DVec3,
    hi: DVec3,
    h_min: f64,
    jc: &mut JunctionCounts,
) -> Option<String> {
    let (k, chord) = unsplittable_contact(faces, lo, hi, h_min)?;
    let what = if k >= 4 {
        jc.crossings += 1;
        "crossing"
    } else {
        jc.junctions_k3 += 1;
        "junction"
    };
    let h = max_el(hi - lo);
    Some(format!(
        "{REFUSED}{what}: {k} half-sheets, this builder has no record for it (along {chord:.3e}, the line's whole \
         chord; cell size {h:.3e})"
    ))
}

/// The part of the line `p + t u` inside the box `lo`..`hi`, as its range of `t`.
fn line_in_box(p: DVec3, u: DVec3, lo: DVec3, hi: DVec3) -> Option<(f64, f64)> {
    let (mut t0, mut t1) = (f64::NEG_INFINITY, f64::INFINITY);
    for ax in 0..3 {
        if u[ax] == 0.0 {
            if p[ax] < lo[ax] || p[ax] > hi[ax] {
                return None;
            }
        } else {
            let (a, b) = ((lo[ax] - p[ax]) / u[ax], (hi[ax] - p[ax]) / u[ax]);
            t0 = t0.law_max(a.law_min(b));
            t1 = t1.law_min(a.law_max(b));
        }
    }
    (t0 <= t1).then_some((t0, t1))
}

/// Whether the line where planes `pa` and `pb` meet (direction `u = n_a x n_b`) passes through the box `lo`..`hi`.
/// Parallel planes (`u` zero) have no line; for almost parallel ones the line's point is far off and misses.
fn line_meets_box(pa: &Plane, pb: &Plane, u: DVec3, lo: DVec3, hi: DVec3) -> bool {
    let uu = u.dot(u);
    if uu == 0.0 {
        return false;
    }
    // the point of the line nearest the origin: n_a . p = d_a, n_b . p = d_b, u . p = 0
    let p = (pb.n.cross(u) * pa.d + u.cross(pa.n) * pb.d) / uu;
    if !p.is_finite() {
        return false;
    }
    line_in_box(p, u, lo, hi).is_some()
}

/// No point of either of two groups is more than the cell's margin off the other's plane: their side cannot be read.
///
/// It says nothing about smaller cells, whose margin is smaller, so it is no refusal by itself: the callers decide
/// ([`outline_combines`] for rim lines, [`unread_layers`] for surface planes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Unread;

/// Pair convexity of two parallel groups, which share no edge: every element of each group, whole, lies below the
/// other plane (convex: `max`) or above it (concave: `min`), within the margin `m`, and some point reaches past it (a
/// slab's two faces are convex, a gap's concave; two faces facing the same way are neither: one reads below, the
/// other above). For parallel planes each side test reads one number, d_a - d_b, so the answer is exact. None: an
/// empty group, or points on both sides. Err: no point reaches past `m` ([`Unread`]).
fn parallel_convexity(
    pa: &Plane,
    ea: &[Vec<DVec3>],
    pb: &Plane,
    eb: &[Vec<DVec3>],
    m: f64,
) -> Result<Option<bool>, Unread> {
    if ea.is_empty() || eb.is_empty() {
        return Ok(None);
    }
    let (mut below, mut above, mut reach) = (true, true, false);
    for (es, other) in [(ea, pb), (eb, pa)] {
        for v in es.iter().flatten() {
            let e = other.eval(*v);
            below &= e <= m;
            above &= e >= -m;
            reach |= e.abs() > m;
        }
    }
    if !reach {
        return Err(Unread);
    }
    if below == above {
        return Ok(None);
    }
    Ok(Some(below))
}

/// Why a record is not made when a pair of surface groups has no convex or concave reading at its edge (the cell splits).
const NO_SINGLE_SIDE: &str = "a pair of groups has no single side at a shared edge in the cell";

/// The prefix of a build error no split can cure: the cell is refused at once, not split to [`D_MAX`].
const REFUSED: &str = "refused: ";

/// The combine of up to 3 planes from their edges ([`edge_convexity`] on each pair, with `band` and `along`), the one
/// rule for surface planes and for rim lines (an outline corner is a shared edge of two rim planes):
/// - 1 plane: itself; 2 planes: their edge's `max` (convex) or `min` (concave), or for a pair whose edge line misses
///   the cell the whole elements' side ([`parallel_convexity`]), none -> None;
/// - 3 planes with 3 edges: all convex -> `max3`, all concave -> `min3`, one concave pair (b, c) -> `max(a, min(b, c))`,
///   one convex pair (b, c) -> `min(a, max(b, c))`;
///   (a pair whose edge line misses the cell takes its edge from [`parallel_convexity`] here too: a slab's or gap's
///   faces with a crossing plane are 3 edges, a plate meeting a wall `min(b, max(a, c))`);
/// - 3 planes with 2 edges, a chain a-b, b-c (a and c do not meet in the cell: same-facing parallel planes, as a step,
///   or meeting outside
///   the region): `max3` / `min3` when the two ops agree (exact only if a and c do not meet inside the region, which
///   the certificate checks). When they differ, both `op_ab(a, op_bc(b, c))` and `op_bc(op_ab(a, b), c)`
///   ([`other_association`]): the edges do not say which end of the chain goes on past the other, and which of the two
///   holds may not depend on how the planes are numbered, so the certificate chooses ([`CellSheet::record`]);
/// - fewer edges -> empty (the cell is split).
///
/// Err: the first pair that is [`Unread`].
fn combine_by_edges(
    planes: &[Plane],
    elems: &[Vec<Vec<DVec3>>],
    read: EdgeRead,
) -> Result<Vec<Combine>, (usize, usize)> {
    let mut sides = Vec::new();
    for &(i, j) in plane_pairs(planes.len()) {
        let side = edge_convexity(&planes[i], &elems[i], &planes[j], &elems[j], read);
        sides.push(side.map_err(|Unread| (i, j))?);
    }
    let mut out: Vec<Combine> = combine_of_sides(planes.len(), &sides).into_iter().collect();
    if let [a, b, c] = sides[..] {
        out.extend(other_association([a, b, c]));
    }
    Ok(out)
}

/// The pairs of `n` planes in the order [`combine_of_sides`] reads them (of 3: the pair without plane 0, 1, 2).
const fn plane_pairs(n: usize) -> &'static [(usize, usize)] {
    match n {
        2 => &[(0, 1)],
        3 => &[(1, 2), (0, 2), (0, 1)],
        _ => &[],
    }
}

/// The combine of `n` planes from the sides of their pairs ([`plane_pairs`]), as [`combine_by_edges`] lists.
fn combine_of_sides(n: usize, sides: &[Option<bool>]) -> Option<Combine> {
    match (n, sides) {
        (1, _) => Some(Combine::One),
        (2, [c]) => c.map(|c| if c { Combine::Max2 } else { Combine::Min2 }),
        (3, [a, b, c]) => three_from_edges([*a, *b, *c]),
        _ => None,
    }
}

/// Every combine of up to 3 rim lines that their pairs allow: one when all pairs are read, and for an [`Unread`] pair
/// both of its readings.
///
/// Such a pair is an outline corner that only just reaches into the cell (its stubs are shorter than the margin). Of
/// the two readings one is the corner, and the other accepts or cuts off a large part of the cell, so the certificate
/// tells them apart ([`CellSheet::record`]). Empty: a pair has no single side.
fn outline_combines(lines: &[Plane], segs: &[Vec<Vec<DVec3>>], read: EdgeRead) -> Vec<Combine> {
    let mut sides: Vec<Vec<Option<bool>>> = vec![Vec::new()];
    for &(i, j) in plane_pairs(lines.len()) {
        let of_pair = match edge_convexity(&lines[i], &segs[i], &lines[j], &segs[j], read) {
            Ok(side) => vec![side],
            Err(Unread) => vec![Some(true), Some(false)],
        };
        sides = sides
            .iter()
            .flat_map(|s| of_pair.iter().map(|x| [s.as_slice(), &[*x]].concat()))
            .collect();
    }
    let mut out = Vec::new();
    for c in sides
        .iter()
        .filter_map(|s| combine_of_sides(lines.len(), s))
    {
        if !out.contains(&c) {
            out.push(c);
        }
    }
    out
}

/// Whether every point of the polygons `a` (of normal `na`) is within `t` of the polygons `b`, and the reverse.
///
/// Measured from polygon to polygon, both ways round: the two faces of a thin plate are, a shallow fold is not, as the
/// far end of each side is away from the other side.
fn layers_within(a: &[Vec<DVec3>], na: DVec3, b: &[Vec<DVec3>], nb: DVec3, t: f64) -> bool {
    let covered = |x: &[Vec<DVec3>], n: DVec3, y: &[Vec<DVec3>]| {
        // the triangles of `y`, wound to the side of `n`: a plate's faces look opposite ways
        let sheet: Vec<Face> = y
            .iter()
            .flat_map(|p| {
                (2..p.len()).map(|k| {
                    let f = Face::new(p[0], p[k - 1], p[k]);
                    if f.n.dot(n) < 0.0 {
                        Face::new(p[0], p[k], p[k - 1])
                    } else {
                        f
                    }
                })
            })
            .collect();
        x.iter()
            .all(|q| not_near_sheet(q, &sheet, n, t, &[]).is_empty())
    };
    covered(a, na, b) && covered(b, nb, a)
}

/// Why a cell whose surface groups `a` and `b` are [`Unread`] has no record: a refusal ([`REFUSED`]) when the layers
/// are within the margin of the finest cell (edge `h_min`) of each other everywhere in the cell ([`layers_within`]),
/// else an ordinary reason to split.
///
/// Below that margin this builder does not build two layers. A child fits its own planes, so one could still be read
/// now and then; refusing the whole cell is the side that never builds a wrong record.
fn unread_layers(
    a: (&[Vec<DVec3>], DVec3),
    b: (&[Vec<DVec3>], DVec3),
    h: f64,
    h_min: f64,
) -> String {
    let t = margin(h_min);
    if layers_within(a.0, a.1, b.0, b.1, t) {
        format!("{REFUSED}two layers within {t:e} of each other all over the cell, this builder does not build them")
    } else {
        format!(
            "two surface groups within the margin {:e} of each other's planes have no side to read",
            margin(h)
        )
    }
}

/// The combine of 3 planes from their pair edges `e` (`e[k]`: the pair without plane k), as [`combine_by_edges`]
/// lists.
fn three_from_edges(e: [Option<bool>; 3]) -> Option<Combine> {
    three_from_edges_any_order(e).map(canonical)
}

/// The other association `op_bc(op_ab(a, b), c)` of a chain a-b, b-c of one convex and one concave edge, of which
/// [`three_from_edges`] gives `op_ab(a, op_bc(b, c))`. None for any other edges: with equal ops the two are one combine.
fn other_association(e: [Option<bool>; 3]) -> Option<Combine> {
    match three_from_edges_any_order(e)? {
        Combine::MaxMin(a, b, c) if e.contains(&None) => Some(Combine::MinMax(c, a, b)),
        Combine::MinMax(a, b, c) if e.contains(&None) => Some(Combine::MaxMin(c, a, b)),
        _ => None,
    }
    .map(canonical)
}

/// The stored operand order of a combine: the pair `(b, c)` of a two-level combine ascending (`law_min` / `law_max`
/// are not symmetric on equal values, so the certified record and the file must agree on it; the file stores only `a`).
fn canonical(cb: Combine) -> Combine {
    match cb {
        Combine::MaxMin(a, b, c) => Combine::MaxMin(a, b.min(c), b.max(c)),
        Combine::MinMax(a, b, c) => Combine::MinMax(a, b.min(c), b.max(c)),
        other => other,
    }
}

/// [`three_from_edges`] before [`canonical`]: the chain path with the missing edge 2 gives `(b, c) = (2, 1)`.
fn three_from_edges_any_order(e: [Option<bool>; 3]) -> Option<Combine> {
    match e.iter().flatten().count() {
        3 => {
            let e = [(1u8, 2u8, e[0]?), (0, 2, e[1]?), (0, 1, e[2]?)];
            match e.iter().filter(|x| x.2).count() {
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
        2 => {
            // the chain a-b, b-c: b is the plane every present edge holds (the missing pair is a, c)
            let b = e.iter().position(Option::is_none)?;
            let (a, c) = match b {
                0 => (1, 2),
                1 => (0, 2),
                _ => (0, 1),
            };
            let (op_ab, op_bc) = (e[c]?, e[a]?);
            let (a, b, c) = (a as u8, b as u8, c as u8);
            Some(match (op_ab, op_bc) {
                (true, true) => Combine::Max3,
                (false, false) => Combine::Min3,
                (true, false) => Combine::MaxMin(a, b, c),
                (false, true) => Combine::MinMax(a, b, c),
            })
        }
        _ => None,
    }
}

/// Every combine of `n` planes (the candidates the certificate cross-checks).
fn all_combines(n: usize) -> Vec<Combine> {
    match n {
        1 => vec![Combine::One],
        2 => vec![Combine::Max2, Combine::Min2],
        3 => {
            let mut v = vec![Combine::Max3, Combine::Min3];
            for (a, b, c) in [(0u8, 1u8, 2u8), (1, 0, 2), (2, 0, 1)] {
                v.push(Combine::MaxMin(a, b, c));
                v.push(Combine::MinMax(a, b, c));
            }
            v
        }
        _ => Vec::new(),
    }
}

/// The plane `cb` picks when plane `i`'s value has rank `r[i]` among the planes (ranks distinct, 0 the lowest).
fn pick(cb: Combine, r: &[u8]) -> u8 {
    let hi = |i: u8, j: u8| {
        if r[usize::from(i)] > r[usize::from(j)] {
            i
        } else {
            j
        }
    };
    let lo = |i: u8, j: u8| {
        if r[usize::from(i)] < r[usize::from(j)] {
            i
        } else {
            j
        }
    };
    match cb {
        Combine::One => 0,
        Combine::Max2 => hi(0, 1),
        Combine::Min2 => lo(0, 1),
        Combine::Max3 => hi(hi(0, 1), 2),
        Combine::Min3 => lo(lo(0, 1), 2),
        Combine::MaxMin(a, b, c) => hi(a, lo(b, c)),
        Combine::MinMax(a, b, c) => lo(a, hi(b, c)),
    }
}

/// The largest over the box `lo`..`hi` of the least of the linear functions `fs` (each `n . x - d`, at most two: an
/// ordering of three planes has two gaps). It is a linear program, so the largest is at one of its vertices: a box
/// corner or a point on a box edge where the two functions are equal. The candidates are listed exactly; the only
/// float comparison is the sign change along an edge, never a comparison of two values.
fn max_least(fs: &[(DVec3, f64)], lo: DVec3, hi: DVec3) -> f64 {
    let corner = |k: u8| {
        DVec3::new(
            if k & 1 == 0 { lo.x } else { hi.x },
            if k & 2 == 0 { lo.y } else { hi.y },
            if k & 4 == 0 { lo.z } else { hi.z },
        )
    };
    let least = |x: DVec3| {
        fs.iter()
            .map(|g| g.0.dot(x) - g.1)
            .fold(f64::INFINITY, law_min_f64)
    };
    let mut best = (0..8u8)
        .map(|k| least(corner(k)))
        .fold(f64::NEG_INFINITY, law_max_f64);
    for (i, gi) in fs.iter().enumerate() {
        for gj in &fs[i + 1..] {
            let (f, e) = (gi.0 - gj.0, gi.1 - gj.1);
            for k in 0..8u8 {
                for bit in [1u8, 2, 4] {
                    if k & bit != 0 {
                        continue;
                    }
                    let (c0, c1) = (corner(k), corner(k | bit));
                    let (v0, v1) = (f.dot(c0) - e, f.dot(c1) - e);
                    if (v0 <= 0.0) != (v1 <= 0.0) {
                        best = best.law_max(least(c0.lerp(c1, v0 / (v0 - v1))));
                    }
                }
            }
        }
    }
    best
}

/// The orderings of the planes' values in the box: `held`, the ones that hold on an open part of it, as ranks per
/// plane, and `near`, the ones within the certificate's margin of empty, with the gaps that define them.
#[derive(Debug, Clone, Default)]
struct Orderings {
    held: Vec<Vec<u8>>,
    near: Vec<NearOrdering>,
}

/// A near ordering (ranks per plane) with the gaps that define it.
type NearOrdering = (Vec<u8>, Vec<(DVec3, f64)>);

/// The orderings of the planes' values (as ranks per plane) on the box `lo`..`hi`. The ordering p_s0 < p_s1 < ..
/// holds on an open part of the box iff the largest over the box ([`max_least`]) of the least gap p_s(k+1) - p_s(k)
/// is positive. With the certificate's margin m ([`box_margin`]): over m it is held, under -m it is absent, and
/// within m of empty it is near: [`same_function`] then compares the two picks on it by how far apart they can be.
fn orderings_in_box(planes: &[Plane], lo: DVec3, hi: DVec3, nc: &mut NearCounts) -> Orderings {
    let m = box_margin(lo, hi);
    let perms: &[&[u8]] = match planes.len() {
        1 => &[&[0]],
        2 => &[&[0, 1], &[1, 0]],
        3 => &[
            &[0, 1, 2],
            &[0, 2, 1],
            &[1, 0, 2],
            &[1, 2, 0],
            &[2, 0, 1],
            &[2, 1, 0],
        ],
        _ => &[],
    };
    let mut out = Orderings::default();
    for perm in perms {
        // gap k: (normal, offset) of p_s(k+1) - p_s(k)
        let gaps: Vec<(DVec3, f64)> = perm
            .windows(2)
            .map(|w| {
                let (a, b) = (&planes[usize::from(w[0])], &planes[usize::from(w[1])]);
                (b.n - a.n, b.d - a.d)
            })
            .collect();
        let best = if gaps.is_empty() {
            f64::INFINITY
        } else {
            max_least(&gaps, lo, hi)
        };
        if best < -m {
            continue;
        }
        let mut r = vec![0u8; perm.len()];
        for (rank, &i) in (0u8..).zip(perm.iter()) {
            r[usize::from(i)] = rank;
        }
        if best > m {
            out.held.push(r);
        } else {
            nc.seen += 1;
            out.near.push((r, gaps));
        }
    }
    out
}

/// Rounding bound of [`pick_distance`] for a box whose coordinates are below 8 in magnitude ([`r_pick`] scales it to
/// larger boxes): the planes' normals are unit and the offsets are of the size of the coordinates, so every value
/// and vertex coordinate is below 8 and each takes at most a few tens of rounded operations (2^-46 each at that
/// size); a vertex from a near-singular 2 x 2 solve can be further off, and every such error is taken towards a
/// refusal (points within `r_pick` outside a half-space or a face are kept, which can only raise B; same only when
/// B + `r_pick` <= m)
const R_PICK: f64 = 1e-9;

/// The rounding bound of [`pick_distance`] in the box `lo`..`hi`: [`R_PICK`] while every coordinate of the box is
/// below 8 in magnitude, and in proportion to the largest one above that (each rounded operation's error is
/// relative to the size of its operands, which the box bounds through the vertices and offsets it holds).
fn r_pick(lo: DVec3, hi: DVec3) -> f64 {
    let size = max_el(lo.abs().law_max(hi.abs()));
    R_PICK * (size / 8.0).law_max(1.0)
}

/// The vertices of the box `lo`..`hi` cut by the half-spaces `g . x - d >= 0` of `cuts` (two at most): the box corners
/// inside both, each cut plane crossing each of the 12 box edges where it is inside the other, and the line where the
/// two cut planes meet crossing each of the 6 box faces (points within [`r_pick`] outside are kept).
fn region_vertices(cuts: &[(DVec3, f64)], lo: DVec3, hi: DVec3) -> Vec<DVec3> {
    let r = r_pick(lo, hi);
    let corner = |k: u8| {
        DVec3::new(
            if k & 1 == 0 { lo.x } else { hi.x },
            if k & 2 == 0 { lo.y } else { hi.y },
            if k & 4 == 0 { lo.z } else { hi.z },
        )
    };
    let inside = |x: DVec3, skip: usize| {
        cuts.iter()
            .enumerate()
            .all(|(k, c)| k == skip || c.0.dot(x) - c.1 >= -r)
    };
    let mut out: Vec<DVec3> = (0..8u8)
        .map(corner)
        .filter(|&x| inside(x, usize::MAX))
        .collect();
    for (k, c) in cuts.iter().enumerate() {
        for e in 0..8u8 {
            for bit in [1u8, 2, 4] {
                if e & bit != 0 {
                    continue;
                }
                let (c0, c1) = (corner(e), corner(e | bit));
                let (v0, v1) = (c.0.dot(c0) - c.1, c.0.dot(c1) - c.1);
                if (v0 <= 0.0) != (v1 <= 0.0) {
                    let x = c0.lerp(c1, v0 / (v0 - v1));
                    if inside(x, k) {
                        out.push(x);
                    }
                }
            }
        }
    }
    if let [c1, c2] = cuts {
        for ax in 0..3 {
            let (u, v) = ((ax + 1) % 3, (ax + 2) % 3);
            for fixed in [lo[ax], hi[ax]] {
                let det = c1.0[u] * c2.0[v] - c1.0[v] * c2.0[u];
                if det == 0.0 {
                    continue;
                }
                let (r1, r2) = (c1.1 - c1.0[ax] * fixed, c2.1 - c2.0[ax] * fixed);
                let xu = (r1 * c2.0[v] - r2 * c1.0[v]) / det;
                let xv = (c1.0[u] * r2 - c2.0[u] * r1) / det;
                let near = |t: f64, a: usize| t >= lo[a] - r && t <= hi[a] + r;
                if near(xu, u) && near(xv, v) {
                    let mut x = DVec3::ZERO;
                    x[ax] = fixed;
                    x[u] = xu;
                    x[v] = xv;
                    out.push(x);
                }
            }
        }
    }
    out
}

/// B0: the largest |p_i - p_j| over the part of the box where the near ordering holds, every gap at least 0 (the
/// vertices of [`region_vertices`], an affine function's extremes over a polytope being at its vertices), or `None`
/// when the ordering holds nowhere in the box. The two combines differ only there: elsewhere another ordering holds,
/// and they are compared on that one. The gaps are not relaxed by m: relaxed, the cut on the picked pair's own gap
/// reaches p_j - p_i = -m, so B would be at least m on every near ordering and no pair could resolve.
fn pick_distance(
    pi: &Plane,
    pj: &Plane,
    gaps: &[(DVec3, f64)],
    lo: DVec3,
    hi: DVec3,
) -> Option<f64> {
    let vs = region_vertices(gaps, lo, hi);
    (!vs.is_empty()).then(|| {
        vs.into_iter()
            .map(|x| (pi.eval(x) - pj.eval(x)).abs())
            .fold(0.0, law_max_f64)
    })
}

/// Whether a pick distance `d` counts as within the certificate's margin `m`: d + `r` <= m ([`r_pick`] of the box), so a `d` within the
/// rounding bound of m is refused.
fn within_margin(d: f64, m: f64, r: f64) -> bool {
    d + r <= m
}

/// Whether two combines are one function on the box ([`orderings_in_box`]): they pick the same plane on every held
/// ordering, and on every near ordering where they pick different planes i and j, B = [`pick_distance`] satisfies
/// B + [`R_PICK`] <= m, B over the part of the box where the ordering holds (the two agree within the certificate's
/// margin there, so the alternative adds no error to the emitted combine). A near ordering with B + R_PICK > m is an
/// Err and the cell splits: the near ordering holds only on a sliver of the cell, and a child away from the sliver
/// sees it held or not at all.
fn same_function(
    a: Combine,
    b: Combine,
    planes: &[Plane],
    ords: &Orderings,
    lo: DVec3,
    hi: DVec3,
    nc: &mut NearCounts,
) -> Result<bool, String> {
    let m = box_margin(lo, hi);
    if ords.held.iter().any(|r| pick(a, r) != pick(b, r)) {
        return Ok(false);
    }
    for (r, gaps) in &ords.near {
        let (i, j) = (pick(a, r), pick(b, r));
        if i == j {
            continue;
        }
        let Some(d) = pick_distance(
            &planes[usize::from(i)],
            &planes[usize::from(j)],
            gaps,
            lo,
            hi,
        ) else {
            nc.empty += 1;
            continue;
        };
        if !within_margin(d, m, r_pick(lo, hi)) {
            nc.refused += 1;
            return Err(format!(
                "on the ordering {r:?}, within {m:e} of empty in the cell, planes {i} and {j} are up to {d:e} apart"
            ));
        }
        nc.resolved += 1;
    }
    Ok(true)
}

/// How many distinct functions ([`same_function`]) the combines of [`all_combines`] that certify with the record's
/// planes and rims make (the build keeps a record only when this is 1: the step's MinMax(a; b, c) and MaxMin(c; a, b)
/// are one function there).
fn certifying_functions(
    rec: &PlaneRecord,
    facets: &[Vec<Vec<DVec3>>],
    sheet: &[Face],
    lo: DVec3,
    hi: DVec3,
    nc: &mut NearCounts,
) -> Result<usize, String> {
    let ords = orderings_in_box(&rec.planes, lo, hi, nc);
    let mut reps: Vec<Combine> = Vec::new();
    for cb in all_combines(rec.planes.len()) {
        let alt = PlaneRecord {
            combine: cb,
            ..rec.clone()
        };
        if certify(&alt, facets, sheet, lo, hi).is_err() {
            continue;
        }
        let mut seen = false;
        for &r in &reps {
            if same_function(r, cb, &rec.planes, &ords, lo, hi, nc)? {
                seen = true;
                break;
            }
        }
        if !seen {
            reps.push(cb);
        }
    }
    Ok(reps.len())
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

/// The rim half-space terms of surface plane `i` covering where its `d_b <= w` (the accepted band, [`band`]): each own
/// rim plane moved out by `w`, and at every convex pair the tangent polygon of the round band around their corner line
/// ([`rim_corner_tangents`]). The terms hold wherever [`PlaneRecord::d_b`] `<= w` and reach at most
/// `w / cos(pi / (2 RIM_CORNER_SIDES))` past a corner, so the certificate walks a little more than is accepted.
fn band_terms(rec: &PlaneRecord, i: usize, w: f64) -> Vec<Vec<Half>> {
    match rec.rim_combine[i] {
        RimSide::Planes(cb) => {
            let own: Vec<Plane> = rec
                .rims
                .iter()
                .filter(|r| usize::from(r.surface) == i)
                .map(|r| r.plane)
                .collect();
            let moved = |k: usize| {
                (
                    Plane {
                        n: own[k].n,
                        d: own[k].d + w,
                    },
                    true,
                )
            };
            let pair = |a: usize, b: usize| -> Vec<Half> {
                let mut t = vec![moved(a), moved(b)];
                t.extend(
                    rim_corner_tangents(&own[a], &own[b], w)
                        .into_iter()
                        .map(|p| (p, true)),
                );
                t
            };
            match cb {
                Combine::One => vec![vec![moved(0)]],
                Combine::Max2 => vec![pair(0, 1)],
                Combine::Min2 | Combine::Min3 => (0..own.len()).map(|k| vec![moved(k)]).collect(),
                Combine::Max3 => vec![[pair(0, 1), pair(0, 2), pair(1, 2)].concat()],
                Combine::MaxMin(a, b, c) => {
                    let (a, b, c) = (a as usize, b as usize, c as usize);
                    vec![pair(a, b), pair(a, c)]
                }
                Combine::MinMax(a, b, c) => {
                    vec![vec![moved(a as usize)], pair(b as usize, c as usize)]
                }
            }
        }
        _ => inside_terms(rec, i),
    }
}

/// The inner tangent planes of the tangent polygon of [`RIM_CORNER_SIDES`] sides around the corner line of rim planes
/// `a`, `b` at distance `w`: per inner step the unit normal `u = alpha n_a + beta n_b` turned from `n_a` to `n_b` (slerp
/// over the angle `phi` between them, `alpha = sin((1 - f) phi) / sin phi`, `beta = sin(f phi) / sin phi`), and the
/// plane `u . x <= alpha d_a + beta d_b + w (1 + 2^-20)`. Every point within `w` of the wedge `{a <= 0, b <= 0}` holds it
/// (`u` is a non-negative combination of the two normals and `alpha d_a + beta d_b = u . q` for `q` on the corner
/// line); the `2^-20` covers the rounding of `u`, whose relative error is below `2^-26` above [`RIM_PAIR_SIN_MIN`].
/// None below [`RIM_PAIR_SIN_MIN`], where `d_b` is the sharp `max` and the moved planes alone cover it.
fn rim_corner_tangents(a: &Plane, b: &Plane, w: f64) -> Vec<Plane> {
    let c = a.n.dot(b.n);
    let sn = a.n.cross(b.n).length();
    if sn < RIM_PAIR_SIN_MIN {
        return Vec::new();
    }
    let phi = alice_det_math::atan2_64(sn, c);
    let slack = w * (1.0 + 1.0 / 1_048_576.0);
    (1..RIM_CORNER_SIDES)
        .map(|k| {
            let f = f64::from(k) / f64::from(RIM_CORNER_SIDES);
            let al = alice_det_math::sin_cos64((1.0 - f) * phi).0 / sn;
            let be = alice_det_math::sin_cos64(f * phi).0 / sn;
            Plane {
                n: a.n * al + b.n * be,
                d: al * a.d + be * b.d + slack,
            }
        })
        .collect()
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

/// How near a face of the sheet a part of a record's zero set beside the plane's own facets must be, in a cell of size
/// `h`: m + pb.
///
/// A plane may pass that far from its own facets (m to fit them, pb to store it: the grouping check), so beside them it
/// is held to the same distance from the faces there. A part accepted by an own facet instead is within m of it in the
/// plane and within m + pb across it, so within `hypot(m, m + pb)` of the sheet: that is the bound of the whole zero set.
/// [`certify`] and [`faces_near_cell`] read the band from here.
fn sheet_band(h: f64) -> f64 {
    margin(h) + position_bound(h)
}

/// The sheet's faces that reach within m + pb of the box `lo`..`hi` (the band the certificate reads), whole.
///
/// This is what the build of the cell reads. The faces that only come near the box carry the surface the certificate
/// compares a piece at the wall with.
#[must_use]
pub fn faces_near_cell(faces: &[Face], lo: DVec3, hi: DVec3) -> Vec<Face> {
    let t = sheet_band(max_el(hi - lo));
    faces
        .iter()
        .filter(|f| {
            let mn = f.v[0].law_min(f.v[1]).law_min(f.v[2]);
            let mx = f.v[0].law_max(f.v[1]).law_max(f.v[2]);
            mn.cmple(hi + t).all() && mx.cmpge(lo - t).all()
        })
        .copied()
        .collect()
}

/// Sides of the cross-section of a rim edge's region ([`rim_regions`]).
const RIM_EDGE_SIDES: u32 = 16;
/// Sides of a rim vertex's region ([`rim_regions`]).
const RIM_VERTEX_SIDES: u32 = 8;

/// Convex regions past the sheet's outline, each within `t` of the sheet.
///
/// A piece of the band a record accepts past its rim (`0 < d_b <= band`) lies beyond the rim edge, outside every face's
/// shadow, and along a straight rim it runs past several faces: no single face holds all its vertices, so the shadow
/// and one-face tests of [`not_near_sheet`] refuse it although every point is within `band + pb = m` of the outline.
/// These regions cover it:
/// - per rim edge `a b` (an edge of one face of `sheet` only) of face normal `fn`: the prism over the segment whose
///   cross-section, in the plane of the outward in-face direction `o` and `fn`, is the regular
///   [`RIM_EDGE_SIDES`]-gon inscribed in the circle of radius `t` about the edge. Every point is within `t` of the
///   segment; it reaches `cos(pi / 16) t = 0.98 t` in every direction of the cross-section, so out to `m` in the face
///   at any height up to `sqrt((0.98 t)^2 - m^2)`.
/// - per rim vertex `v` and face holding it: the prism of the in-face [`RIM_VERTEX_SIDES`]-gon circumscribing the
///   circle of radius `m` about `v` (circumradius `a = m / cos(pi / 8)`), height `b = sqrt(t^2 - a^2)` either side.
///   Every point is within `t` of `v`; it covers the wedge a turn of the rim leaves between two edge prisms.
///
/// The height of a walked piece over the true faces is bounded by the grouping check only (facet vertices within
/// `m + pb = t` of the plane, [`certify`]), not by `pb`: what lies outside every region is refused (fail closed).
///
/// A face without a normal (collinear corners) gives no region: its side planes would have a zero normal and bound
/// nothing. Every radius is taken `1e-12` short of its bound, so a corner rounded a few ulps outward stays within `t`.
///
/// # Errors
/// When the vertex polygon's circumradius `a` is not below `t` (`m` too close to `t`): the prism would reach past `t`.
fn rim_regions(sheet: &[Face], m: f64, t: f64) -> Result<Vec<Vec<Plane>>, String> {
    let key = |v: DVec3| (v.x.to_bits(), v.y.to_bits(), v.z.to_bits());
    let mut uses: std::collections::BTreeMap<_, (u32, usize, usize)> =
        std::collections::BTreeMap::new();
    for (fi, f) in sheet.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (key(f.v[k]), key(f.v[(k + 1) % 3]));
            let e = if a <= b { (a, b) } else { (b, a) };
            let u = uses.entry(e).or_insert((0, fi, k));
            u.0 += 1;
        }
    }
    const SHORT: f64 = 1.0 - 1.0e-12;
    let a_v = m / alice_det_math::sin_cos64(std::f64::consts::PI / f64::from(RIM_VERTEX_SIDES)).1;
    if a_v.partial_cmp(&t) != Some(std::cmp::Ordering::Less) {
        return Err(format!(
            "rim regions: the vertex polygon's circumradius {a_v:e} is not below t = {t:e}"
        ));
    }
    let b_v = (t * t - a_v * a_v).sqrt() * SHORT;
    let m_v = m * SHORT;
    let mut out = Vec::new();
    for &(count, fi, k) in uses.values() {
        if count != 1 {
            continue;
        }
        let f = &sheet[fi];
        if f.n == DVec3::ZERO {
            continue;
        }
        let (a, b, c) = (f.v[k], f.v[(k + 1) % 3], f.v[(k + 2) % 3]);
        let len = (b - a).length();
        if len == 0.0 {
            continue;
        }
        let u = (b - a) / len;
        let o0 = u.cross(f.n).normalize_or_zero();
        let o = if o0.dot(c - a) > 0.0 { -o0 } else { o0 };
        let mut edge = vec![
            Plane { n: u, d: u.dot(b) },
            Plane {
                n: -u,
                d: -u.dot(a),
            },
        ];
        // the inscribed k-gon has inradius t cos(pi / k): its sides are the tangents at that radius
        let r_in = t
            * alice_det_math::sin_cos64(std::f64::consts::PI / f64::from(RIM_EDGE_SIDES)).1
            * SHORT;
        for j in 0..RIM_EDGE_SIDES {
            let th = 2.0 * std::f64::consts::PI * (f64::from(j) + 0.5) / f64::from(RIM_EDGE_SIDES);
            let (sn, cs) = alice_det_math::sin_cos64(th);
            let dir = o * cs + f.n * sn;
            edge.push(Plane {
                n: dir,
                d: dir.dot(a) + r_in,
            });
        }
        out.push(edge);
        for v in [a, b] {
            let mut cap = vec![
                Plane {
                    n: f.n,
                    d: f.n.dot(v) + b_v,
                },
                Plane {
                    n: -f.n,
                    d: b_v - f.n.dot(v),
                },
            ];
            for j in 0..RIM_VERTEX_SIDES {
                let th = 2.0 * std::f64::consts::PI * f64::from(j) / f64::from(RIM_VERTEX_SIDES);
                let (sn, cs) = alice_det_math::sin_cos64(th);
                let dir = o * cs + u * sn;
                cap.push(Plane {
                    n: dir,
                    d: dir.dot(v) + m_v,
                });
            }
            out.push(cap);
        }
    }
    Ok(out)
}

/// The parts of the convex piece `q` (in a plane of normal `n`) that no face of `sheet` on the same side is within `t` of.
///
/// 1. `q` less, per face, its part in the face's shadow along `n` where the face's height over it is at most `t`. The
///    height is linear, so that part is convex: the 3 edge half-spaces and the 2 of the height.
/// 2. Of the rest, a part is near when all its vertices are within `t` of one face in space: the distance to a convex
///    set is a convex function, so the whole part is. The distance to several faces together is not convex, and its
///    value at the vertices would say nothing about the inside.
///
/// Only faces whose normal is on the side of `n` count: the other side of a plate is another surface.
fn not_near_sheet(
    q: &[DVec3],
    sheet: &[Face],
    n: DVec3,
    t: f64,
    rim: &[Vec<Plane>],
) -> Vec<Vec<DVec3>> {
    let mut rest = vec![q.to_vec()];
    // past the outline: each region lies within t of a rim edge or rim vertex of the sheet ([`rim_regions`])
    for r in rim {
        rest = rest.iter().flat_map(|q| minus_convex(q, r)).collect();
    }
    for f in sheet.iter().filter(|f| f.n.dot(n) > 0.0) {
        let mut bounds = edge_planes(&f.v, n);
        if bounds.len() < 3 {
            // seen edge on: no shadow
            continue;
        }
        // the height along n of the face's plane over x is -(f.n . x - d) / (f.n . n)
        let (d, reach) = (f.n.dot(f.v[0]), t * f.n.dot(n));
        bounds.push(Plane {
            n: f.n,
            d: d + reach,
        });
        bounds.push(Plane {
            n: -f.n,
            d: reach - d,
        });
        rest = rest.iter().flat_map(|q| minus_convex(q, &bounds)).collect();
    }
    rest.retain(|q| {
        !sheet.iter().filter(|f| f.n.dot(n) > 0.0).any(|f| {
            q.iter()
                .all(|v| closest_dist(*v, f.v[0], f.v[1], f.v[2]) <= t)
        })
    });
    rest
}

/// Certificate of a record (on the quantised planes; margin `m` = [`box_margin`]):
/// - grouping: every facet vertex of group `i` is within `m` plus the position bound of plane `i`;
/// - coverage: per facet polygon of group `i`, one term of the combine's selection of plane `i` holds at all its
///   vertices with margin `m` (linear inequalities on a convex polygon: then they hold on the whole polygon), and the
///   sheet outline lies where its paired rim planes accept it: `d_b <= m` at every vertex;
/// - no extra zero set: every accepted piece of plane `i`'s zero set in the box (selection and `d_b <= 0`), less the
///   group's facets (projected onto the plane), lies within `m` of one facet in the plane (all its vertices within `m`
///   of that convex facet, so the whole convex piece is), or splits into parts each within m + pb ([`sheet_band`]) of
///   one face of `sheet` on the same side ([`not_near_sheet`]). What is left is refused (the cell then splits).
///
/// `sheet`: the sheet's whole faces reaching within m + pb of the box ([`faces_near_cell`]). A face clipped to the box would
/// hide the surface just past the wall. With none, only the group's own facets count.
///
/// Side tests are exact ([`side_exact`]); the clipped vertices themselves are rounded, by orders of magnitude less than
/// `m`.
fn certify(
    rec: &PlaneRecord,
    facets: &[Vec<Vec<DVec3>>],
    sheet: &[Face],
    lo: DVec3,
    hi: DVec3,
) -> Result<(), String> {
    certify_by_plane(rec, facets, sheet, lo, hi).map_err(|e| e.why)
}

/// Why a certificate failed, and the plane whose zero set leaves the sheet when that is the reason.
#[derive(Debug)]
struct Uncertified {
    why: String,
    off_sheet: Option<usize>,
}

impl From<String> for Uncertified {
    fn from(why: String) -> Self {
        Self {
            why,
            off_sheet: None,
        }
    }
}

/// [`certify`], naming the plane whose zero set leaves the sheet.
fn certify_by_plane(
    rec: &PlaneRecord,
    facets: &[Vec<Vec<DVec3>>],
    sheet: &[Face],
    lo: DVec3,
    hi: DVec3,
) -> Result<(), Uncertified> {
    let m = box_margin(lo, hi);
    let pb = position_bound(max_el(hi - lo));
    let t = sheet_band(max_el(hi - lo));
    for (i, polys) in facets.iter().enumerate() {
        let sel = selected_terms(&rec.planes, rec.combine, i);
        let inside = inside_terms(rec, i);
        for poly in polys {
            if let Some(pi) = off_plane(&rec.planes[i], poly, m, pb) {
                return Err(format!("grouping: group {i} vertex {pi:.3e} off its plane").into());
            }
            if !sel
                .iter()
                .any(|t| poly.iter().all(|v| term_holds(t, *v, m)))
            {
                return Err(format!(
                    "coverage: a facet of group {i} is not where the combine selects it"
                )
                .into());
            }
            if !inside
                .iter()
                .any(|t| poly.iter().all(|v| term_holds(t, *v, m)))
            {
                return Err(format!("outline: a facet of group {i} is past its rim planes").into());
            }
        }
    }
    let rim = rim_regions(sheet, m, t)?;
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
            // the band the record accepts, not only its inside: every zero a crossing can be accepted at is walked
            for b in &band_terms(rec, i, band(max_el(hi - lo))) {
                let term: Vec<Half> = a.iter().chain(b).copied().collect();
                let mut pieces = vec![clip_term(&z, &term)];
                pieces.retain(|q| q.len() >= 3);
                for e in &edges {
                    pieces = pieces.iter().flat_map(|q| minus_convex(q, e)).collect();
                }
                // the own facets first: grouping already bounds their height (within m + pb), so only the in-plane
                // distance is read here
                pieces.retain(|q| {
                    !proj
                        .iter()
                        .any(|f| q.iter().all(|v| dist_to_convex(*v, f, n) <= m))
                });
                // a plane with no facet of its own holds no surface: no other face stands in for it
                if !proj.is_empty() {
                    pieces = pieces
                        .iter()
                        .flat_map(|q| not_near_sheet(q, sheet, n, t, &rim))
                        .collect();
                }
                if let Some(q) = pieces.first() {
                    let far = q
                        .iter()
                        .map(|v| {
                            proj.iter()
                                .map(|f| dist_to_convex(*v, f, n))
                                .fold(f64::INFINITY, law_min_f64)
                        })
                        .fold(0.0, law_max_f64);
                    return Err(Uncertified {
                        why: format!(
                            "extra zero set: plane {i} accepts a piece up to {far:.3e} from its facets"
                        ),
                        off_sheet: Some(i),
                    });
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
/// within the margin `m` (longest first). Each line: its points and the inner point of its first segment.
fn rim_lines(segs: &[(Vec<DVec3>, DVec3)], n: DVec3, m: f64) -> Vec<(Vec<DVec3>, Plane)> {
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
            if all.iter().all(|v| pl.eval(*v).abs() <= m) && pl.eval(*inner) < 0.0 {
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
///
/// More than one when the surface planes are a chain with two associations ([`combine_by_edges`]) or an outline corner
/// is [`Unread`] (one per reading, [`outline_combines`]), for the certificate to choose from: every reading of the
/// outline with the first combine, then every one with the second. `h_min` is the edge of the finest cell the build
/// makes ([`unread_layers`]).
fn make_records(
    planes: &[Plane],
    facets: &[Vec<Vec<DVec3>>],
    rims: &[RimSeg],
    lo: DVec3,
    hi: DVec3,
    h_min: f64,
) -> Result<Vec<PlaneRecord>, Unmade> {
    let (c, h) = cell_centre_size(lo, hi);
    let m = margin(h);
    // at or over h* the band m - pb cannot bridge two quantised rims (m < 3 pb); this includes the cells where the
    // position bound passes the margin itself (pb > m, from h = 1.83)
    if h >= h_star() {
        return Err(format!(
            "cell size {h} at or over h* {:.5}: the position bound leaves no band between two rims (m < 3 pb)",
            h_star()
        )
        .into());
    }
    let combines = combine_by_edges(
        planes,
        facets,
        EdgeRead {
            band: edge_band(h),
            along: true,
            parallel: true,
            lo,
            hi,
        },
    )
    .map_err(|(i, j)| {
        Unmade::Layers(unread_layers(
            (&facets[i], planes[i].n),
            (&facets[j], planes[j].n),
            h,
            h_min,
        ))
    })?;
    if combines.is_empty() {
        return Err(NO_SINGLE_SIDE.into());
    }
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
            Some((i, dev)) if dev <= m => per[i].push((seg.to_vec(), r.inner)),
            _ => return Err("a rim segment off every surface plane".into()),
        }
    }
    let mut out_rims = Vec::new();
    // the rim sides of the surface planes so far, one list per reading of the outline
    let mut readings: Vec<Vec<RimSide>> = vec![Vec::new()];
    for (i, segs) in per.iter().enumerate() {
        if segs.is_empty() {
            for r in &mut readings {
                r.push(RimSide::Inside);
            }
            continue;
        }
        let lines = rim_lines(segs, q[i].n, m);
        if lines.len() > MAX_PLANES {
            return Err(format!("{} rim planes on surface plane {i}", lines.len()).into());
        }
        let rp: Vec<Plane> = lines
            .iter()
            .map(|l| quantise(&l.1, c, h).map(|x| x.1))
            .collect::<Option<_>>()
            .ok_or("a rim plane outside the cell's offset range")?;
        // each rim line's elements: its segments (rim_lines keeps every segment's two points in order)
        let segs: Vec<Vec<Vec<DVec3>>> = lines
            .iter()
            .map(|l| l.0.chunks(2).map(<[DVec3]>::to_vec).collect())
            .collect();
        let cbs = outline_combines(
            &rp,
            &segs,
            EdgeRead {
                band: edge_band(h),
                along: false,
                parallel: true,
                lo,
                hi,
            },
        );
        if cbs.is_empty() {
            return Err(
                "a pair of rim lines has no single side at a shared corner in the cell".into(),
            );
        }
        readings = readings
            .iter()
            .flat_map(|r| {
                cbs.iter()
                    .map(|cb| [r.as_slice(), &[RimSide::Planes(*cb)]].concat())
            })
            .collect();
        out_rims.extend(rp.into_iter().map(|plane| RimPlane {
            plane,
            surface: i as u8,
        }));
    }
    if out_rims.len() > MAX_RIMS {
        return Err(format!(
            "{} rim planes in the cell, over MAX_RIMS {MAX_RIMS}",
            out_rims.len()
        )
        .into());
    }
    Ok(combines
        .iter()
        .flat_map(|&combine| {
            let (q, out_rims) = (&q, &out_rims);
            readings.iter().map(move |rim_combine| PlaneRecord {
                planes: q.clone(),
                combine,
                rims: out_rims.clone(),
                rim_combine: rim_combine.clone(),
            })
        })
        .collect())
}

/// The distance from `x` to the segment [a, b].
fn seg_dist(x: DVec3, a: DVec3, b: DVec3) -> f64 {
    let ab = b - a;
    let t = ((x - a).dot(ab) / ab.length_squared().law_max(1e-300)).clamp(0.0, 1.0);
    (x - (a + ab * t)).length()
}

/// Build the record (or split) for the box [lo, hi] at the deepest split [`D_MAX`]: [`build_cell_counted`] without
/// the counts, for the tests of this module and of `plane_file` (production builds through `build_cell_counted`).
#[cfg(test)]
#[must_use]
pub(crate) fn build_cell(
    faces: &[Face],
    rim_segs: &[RimSeg],
    lo: DVec3,
    hi: DVec3,
    depth: u32,
) -> Built {
    build_cell_counted(faces, rim_segs, lo, hi, depth, D_MAX).0
}

/// Build the record (or split) for the box [lo, hi] from the faces near it, with the near orderings.
///
/// `faces` must hold every face [`faces_near_cell`] returns for the box, not only the faces that touch it: the
/// certificate measures a record's surface at the box wall against the faces just outside. With those missing a good
/// record is refused as an extra zero set.
///
/// `rim_segs` are the sheet's rim segments (only whether one crosses the box is read). No split goes deeper than
/// `d_max` ([`D_MAX`] in production; a census measures what a deeper split resolves). The near orderings
/// ([`NearCounts`]) cover the cell and every cell it splits into; they are returned, never kept: two builds' counts do
/// not mix.
#[must_use]
pub fn build_cell_counted(
    faces: &[Face],
    rim_segs: &[RimSeg],
    lo: DVec3,
    hi: DVec3,
    depth: u32,
    d_max: u32,
) -> (Built, NearCounts) {
    let (b, nc, _) = build_cell_census(faces, rim_segs, lo, hi, depth, d_max);
    (b, nc)
}

/// [`build_cell_counted`] with the refused junctions and the splits after no single side ([`JunctionCounts`]).
#[must_use]
pub fn build_cell_census(
    faces: &[Face],
    rim_segs: &[RimSeg],
    lo: DVec3,
    hi: DVec3,
    depth: u32,
    d_max: u32,
) -> (Built, NearCounts, JunctionCounts) {
    let mut t = Tally::default();
    let b = build_into(faces, rim_segs, lo, hi, depth, d_max, &mut t);
    (b, t.near, t.junction)
}

/// The counts one build fills as it goes.
#[derive(Default)]
struct Tally {
    near: NearCounts,
    junction: JunctionCounts,
    /// No early refusal of a contact ([`refuse_contact`]): every cell on it splits to the end. Off in every public
    /// build; the tests set it to show that a contact the refusal does not report ends as an error all the same.
    split_only: bool,
}

/// The polygons of `faces` inside the box `lo`..`hi`, in the faces' order, with each face's normal: the clip and the
/// filter (at least 3 vertices and a positive area) the build hands to [`group`].
fn cell_polys(faces: &[Face], lo: DVec3, hi: DVec3) -> Vec<(Vec<DVec3>, DVec3)> {
    faces
        .iter()
        .filter_map(|f| {
            let p = clip_box(&f.v, lo, hi);
            (p.len() >= 3 && area(&p) > 0.0).then_some((p, f.n))
        })
        .collect()
}

/// Why a cell's groups gave no record, by the step that refused them.
#[derive(Debug)]
enum Unmade {
    Apex(usize),
    Record(String),
    /// Two surface groups too close to read ([`unread_layers`]).
    Layers(String),
    Certificate(Uncertified),
    /// Not exactly one reading of the outline certifies.
    Outline(String),
    Functions(String),
}

impl From<String> for Unmade {
    fn from(why: String) -> Self {
        Self::Record(why)
    }
}

impl From<&str> for Unmade {
    fn from(why: &str) -> Self {
        Self::Record(why.to_string())
    }
}

impl Unmade {
    fn why(self) -> String {
        match self {
            Self::Apex(k) => format!("apex: {k} planes"),
            Self::Record(why) | Self::Layers(why) | Self::Outline(why) | Self::Functions(why) => {
                why
            }
            Self::Certificate(e) => e.why,
        }
    }
}

/// The first of the records `readings` of a cell that `certifies`, when all that do read its outline the same way. None
/// do, or they read it differently: the cell splits, as its children read the corner with a smaller margin.
///
/// Two that differ only in the surface combine (a chain's associations) are told apart by [`certifying_functions`].
fn only_reading(
    mut readings: Vec<PlaneRecord>,
    certifies: impl Fn(&PlaneRecord) -> bool,
) -> Result<PlaneRecord, Unmade> {
    let n = readings.len();
    readings.retain(certifies);
    let one_outline = readings
        .iter()
        .all(|r| r.rim_combine == readings[0].rim_combine);
    if one_outline && !readings.is_empty() {
        Ok(readings.swap_remove(0))
    } else {
        Err(Unmade::Outline(format!(
            "outline corner: {} of its {n} readings certify",
            readings.len()
        )))
    }
}

/// What a cell's record is made and certified against, its groups apart.
struct CellSheet<'a> {
    /// The outline segments, clipped to the cell.
    rims: &'a [RimSeg],
    /// The sheet's whole faces near the cell ([`faces_near_cell`]).
    sheet: &'a [Face],
    lo: DVec3,
    hi: DVec3,
    /// The edge of the finest cell the build makes.
    h_min: f64,
}

impl CellSheet<'_> {
    /// The certified record of the groups `gs`, the only function that certifies, or the step that refused it.
    /// With several readings of an outline pair, no certified reading or more than one is [`Unmade::Outline`], so the
    /// second try of an extra zero set does not run on such a cell: it splits.
    ///
    /// A chain's second association ([`combine_by_edges`]) is tried as well. Neither is preferred: when both certify,
    /// they must be one function on one reading of the outline. When none does, the refusal is the first one's.
    fn record(&self, gs: &[Group], near: &mut NearCounts) -> Result<PlaneRecord, Unmade> {
        let (lo, hi) = (self.lo, self.hi);
        if gs.len() > MAX_PLANES {
            return Err(Unmade::Apex(gs.len()));
        }
        let planes: Vec<Plane> = gs.iter().map(|g| g.plane).collect();
        let facets: Vec<Vec<Vec<DVec3>>> = gs.iter().map(|g| g.polys.clone()).collect();
        let recs = make_records(&planes, &facets, self.rims, lo, hi, self.h_min)?;
        let first = recs[0].clone();
        let one_outline = recs.iter().all(|r| r.rim_combine == first.rim_combine);
        let rec = match only_reading(recs, |r| certify(r, &facets, self.sheet, lo, hi).is_ok()) {
            // one reading of the outline: the surface is what is refused, so name why and the plane off the sheet
            Err(_) if one_outline => {
                certify_by_plane(&first, &facets, self.sheet, lo, hi)
                    .map_err(Unmade::Certificate)?;
                first
            }
            got => got?,
        };
        match certifying_functions(&rec, &facets, self.sheet, lo, hi, near) {
            Ok(1) => Ok(rec),
            Ok(k) => Err(Unmade::Functions(format!("{k} distinct functions certify"))),
            Err(why) => Err(Unmade::Functions(why)),
        }
    }

    /// The second try after the refusal `e` of the groups `gs`: when a plane's zero set leaves the sheet and its group
    /// comes apart ([`ungroup`]), the record of the groups with that one replaced by its parts.
    ///
    /// The merge is what was wrong there, not the cell's size: a fold whose crease runs close to a wall lies within
    /// the margin of one plane, which then goes on across the cell. The new record passes the same certificate. None
    /// when there is nothing to take apart or the try fails, and the caller keeps `e`.
    fn regrouped(&self, gs: &[Group], e: &Unmade, t: &mut Tally) -> Option<PlaneRecord> {
        let Unmade::Certificate(Uncertified {
            off_sheet: Some(i), ..
        }) = e
        else {
            return None;
        };
        let parts = ungroup(&gs[*i], max_el(self.hi - self.lo));
        if parts.len() < 2 {
            return None;
        }
        let again: Vec<Group> = gs[..*i]
            .iter()
            .cloned()
            .chain(parts)
            .chain(gs[*i + 1..].iter().cloned())
            .collect();
        let c = &mut t.junction.regroup;
        c.tried += 1;
        let mut near = NearCounts::default();
        match self.record(&again, &mut near) {
            Ok(rec) => {
                c.certified += 1;
                t.near = t.near.plus(near);
                return Some(rec);
            }
            Err(Unmade::Apex(_)) => c.apex += 1,
            Err(Unmade::Layers(_)) => c.parallel += 1,
            Err(Unmade::Record(_)) => c.no_record += 1,
            Err(Unmade::Certificate(_) | Unmade::Outline(_)) => c.certificate += 1,
            Err(Unmade::Functions(_)) => c.functions += 1,
        }
        None
    }
}

/// The outline segments cut to the box, those with no length in it left out.
fn clip_rims(rim_segs: &[RimSeg], lo: DVec3, hi: DVec3) -> Vec<RimSeg> {
    rim_segs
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
        .collect()
}

fn build_into(
    faces: &[Face],
    rim_segs: &[RimSeg],
    lo: DVec3,
    hi: DVec3,
    depth: u32,
    d_max: u32,
    t: &mut Tally,
) -> Built {
    let polys = cell_polys(faces, lo, hi);
    let mut certify_failed = false;
    if polys.is_empty() && depth > 0 {
        // a child of a split with no face: no surface there
        return Built::Empty;
    }
    let attempt = if polys.is_empty() {
        // a rim-cover cell no face crosses (a cell handed to the build, depth 0): the extension of the nearest rim segment's face past the rim, cut by that
        // segment's rim plane (s and d_b both from planes, never an interpolated s with a plane d_b)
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
                certify(&rec, &[Vec::new()], &[], lo, hi).map(|()| rec)
            }
            _ => Err("the extension or its rim plane outside the cell's offset range".to_string()),
        }
    } else {
        let h_min = max_el(hi - lo) / f64::from(1u32 << d_max.saturating_sub(depth));
        let contact = if t.split_only {
            None
        } else {
            refuse_contact(faces, lo, hi, h_min, &mut t.junction)
        };
        let gs = group(polys, lo, hi);
        if let Some(why) = contact {
            Err(why)
        } else if gs.len() > MAX_PLANES {
            Err(format!("apex: {} planes", gs.len()))
        } else {
            let clipped = clip_rims(rim_segs, lo, hi);
            let cell = CellSheet {
                rims: &clipped,
                sheet: &faces_near_cell(faces, lo, hi),
                lo,
                hi,
                h_min,
            };
            match cell.record(&gs, &mut t.near) {
                Ok(rec) => Ok(rec),
                Err(e) => match cell.regrouped(&gs, &e, t) {
                    Some(rec) => Ok(rec),
                    None => {
                        certify_failed = matches!(e, Unmade::Certificate(_));
                        Err(e.why())
                    }
                },
            }
        }
    };
    let why = match attempt {
        Ok(rec) => {
            t.junction.eval_floor_ratio = t
                .junction
                .eval_floor_ratio
                .law_max(eval_floor_ratio(&rec, lo, hi));
            return Built::Record(rec);
        }
        Err(e) => e,
    };
    if depth >= d_max || why.starts_with(REFUSED) {
        return Built::Error(why);
    }
    if why == NO_SINGLE_SIDE {
        t.junction.no_single_side_splits += 1;
    }
    if certify_failed {
        t.junction.certify_splits += 1;
    }
    let kids = (0..8)
        .map(|k| {
            let (clo, chi) = child_box(lo, hi, k);
            build_into(faces, rim_segs, clo, chi, depth + 1, d_max, t)
        })
        .collect();
    Built::Split(kids)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The tolerance of a closed form on a record: the planes are quantised ([`position_bound`]), twice for safety.
    const QB: f64 = 2.0 * 3.4e-4;

    pub fn quad(a: DVec3, b: DVec3, c: DVec3, d: DVec3) -> [Face; 2] {
        [Face::new(a, b, c), Face::new(a, c, d)]
    }

    fn inside_region(r: &[Plane], x: DVec3) -> bool {
        r.iter().all(|p| p.n.dot(x) <= p.d + 1e-15)
    }

    // oracle (closed form): one triangle in z = 0 with its edge a = (0,0,0), b = (1,0,0) a rim edge (the other two
    // edges also rim, the face alone); the edge prism is the 16-gon inscribed in the circle of radius t about the edge:
    // its vertex at angle 0 (out of the face, o = -y) is at distance t and in the region, the same direction at 1.001 t
    // is not. The vertex prism at a: its corner at circumradius a_v = m / cos(pi / 8), height b_v = sqrt(t^2 - a_v^2) is
    // at distance exactly t from the vertex and in the region; at 1.001 the height it is not
    #[test]
    fn rim_regions_stay_within_t() {
        let (m, t) = (1.0e-3, 1.25e-3);
        let f = Face::new(DVec3::ZERO, DVec3::X, DVec3::Y);
        let r = rim_regions(&[f], m, t).expect("m well below t");
        assert_eq!(r.len(), 9, "3 edge prisms and 2 vertex prisms per edge");
        let at = |x: DVec3| r.iter().any(|q| inside_region(q, x));
        // the inscribed 16-gon has a vertex at angle pi / 16 * 2 * 0 + pi / 16 off each side's normal: vertices sit at
        // angles j * 2 pi / 16 from o, so o itself (j = 0) is a vertex
        let mid = DVec3::new(0.5, 0.0, 0.0);
        assert!(
            at(mid + DVec3::new(0.0, -t * (1.0 - 1e-11), 0.0)),
            "the 16-gon vertex at t"
        );
        assert!(!at(mid + DVec3::new(0.0, -1.001 * t, 0.0)), "past t");
        assert!(
            at(mid + DVec3::new(0.0, -m, 0.5 * t)),
            "out to m at half height"
        );
        let a_v = m / alice_det_math::sin_cos64(std::f64::consts::PI / 8.0).1;
        let b_v = (t * t - a_v * a_v).sqrt();
        // a corner of the vertex 8-gon at a: between two side normals, at angle pi / 8 off o = -y, toward -x
        let th = std::f64::consts::PI / 8.0;
        let (sn, cs) = alice_det_math::sin_cos64(th);
        let dir = DVec3::new(-sn, -cs, 0.0);
        let corner = (dir * a_v + DVec3::new(0.0, 0.0, b_v)) * (1.0 - 1e-11);
        assert!(
            (corner.length() - t).abs() <= 2e-11 * t,
            "corner at {}",
            corner.length()
        );
        assert!(at(corner), "the vertex prism corner at distance t");
        assert!(
            !at(dir * a_v + DVec3::new(0.0, 0.0, 1.001 * b_v)),
            "past the vertex prism height"
        );
    }

    /// A face with collinear corners has no normal: a region built on it would have side planes of zero normal, so
    /// nothing would bound it across the edge. Beside a proper face, the sliver's edge must give no region: a point
    /// `10 t` off the sliver's edge, between its end planes and far from the proper face, stays outside every region.
    #[test]
    fn a_face_without_a_normal_gives_no_region() {
        let (m, t) = (1.0e-3, 1.25e-3);
        let good = Face::new(DVec3::ZERO, DVec3::X, DVec3::Y);
        let sliver = Face::new(
            DVec3::new(5.0, 0.0, 0.0),
            DVec3::new(6.0, 0.0, 0.0),
            DVec3::new(7.0, 0.0, 0.0),
        );
        assert_eq!(sliver.n, DVec3::ZERO, "the corners are collinear");
        let r = rim_regions(&[good, sliver], m, t).expect("m well below t");
        assert_eq!(r.len(), 9, "the proper face's regions only");
        for p in [
            DVec3::new(5.5, 10.0 * t, 0.0),
            DVec3::new(5.5, 0.0, 10.0 * t),
            DVec3::new(6.5, -10.0 * t, 3.0 * t),
        ] {
            assert!(
                !r.iter().any(|q| inside_region(q, p)),
                "{p} is accepted by a region of the sliver"
            );
        }
    }

    /// The vertex polygon's circumradius is `m / cos(pi / 8) = 1.0824 m`: with `t` below that its corners would lie
    /// past `t` at any height, so the regions are refused by name instead of clamping the height to 0.
    #[test]
    fn a_vertex_polygon_past_t_is_refused() {
        let f = Face::new(DVec3::ZERO, DVec3::X, DVec3::Y);
        let e = rim_regions(&[f], 1.0, 1.05).expect_err("a = 1.0824 > t = 1.05");
        assert!(e.contains("circumradius"), "{e}");
        assert!(
            rim_regions(&[f], 1.0, 1.09).is_ok(),
            "a = 1.0824 < t = 1.09"
        );
    }

    /// A fold along the x axis: face A in z = 0 for y in [0, 1] (normal +z), face B from the fold edge at dihedral
    /// `phi` measured from A, with the normal on the same side. `convex`: B bends down (a ridge), else up (a valley).
    pub fn fold(phi_deg: f64, convex: bool) -> Vec<Face> {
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

    // oracle (closed form): the grouping bound for a 0.25 box is m + pb, m = min(EPS_SEAM / 4, 5.5e-3 * 0.25) =
    // min(2.5e-3, 1.375e-3) = 1.375e-3 and pb = sqrt(3) * 0.25 * NORMAL_ANGLE_ERR + 0.25 / 2^15 = 3.334e-4 + 7.6e-6 =
    // 3.410e-4, so m + pb = 1.716e-3. A facet at z = 0.002 is 2.84e-4 past it and is refused by grouping (first check);
    // a margin raised by more than 21 % (the constant EPS_SEAM / 4 among them, 2.841e-3) lets it through grouping, and
    // the facet covers the plane's whole section of the box, so containment passes too: the assert on "grouping" is
    // red. The same facet at z = 0.001 (below m) passes; a margin under 6.59e-4 (less than half) refuses it.
    #[test]
    fn a_facet_off_its_plane_by_more_than_the_margin_is_refused() {
        let bound = margin(0.25) + position_bound(0.25);
        assert!((bound - 1.716e-3).abs() < 1e-6, "bound {bound}");
        assert!(bound < 0.002 && 0.002 < EPS_SEAM / 4.0 + position_bound(0.25));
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
        let off = certify(&rec, &sq(0.002), &[], lo, hi);
        assert!(
            off.as_ref().is_err_and(|e| e.contains("grouping")),
            "{off:?}"
        );
        assert_eq!(certify(&rec, &sq(0.001), &[], lo, hi), Ok(()));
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

    /// A box standing on a floor, at the foot of one of its vertical edges (the origin): the floor z = 0 outside the
    /// quadrant x, y > 0 (normal +z, solid below), the box's faces x = 0 for y > 0 (normal -x) and y = 0 for x > 0
    /// (normal -y), up to z = 1. Solid = {z < 0} or {x > 0, y > 0}, so s = min(z, max(-x, -y)): the box's edge is
    /// convex, both floor edges concave. `flip` reverses every face (the complement: s = max(-z, min(x, y))).
    pub fn box_on_floor(flip: bool) -> Vec<Face> {
        let v = |x: f64, y: f64, z: f64| DVec3::new(x, y, z);
        let quads = [
            quad(
                v(-1.0, -1.0, 0.0),
                v(0.0, -1.0, 0.0),
                v(0.0, 1.0, 0.0),
                v(-1.0, 1.0, 0.0),
            ),
            quad(
                v(0.0, -1.0, 0.0),
                v(1.0, -1.0, 0.0),
                v(1.0, 0.0, 0.0),
                v(0.0, 0.0, 0.0),
            ),
            quad(
                v(0.0, 0.0, 0.0),
                v(0.0, 0.0, 1.0),
                v(0.0, 1.0, 1.0),
                v(0.0, 1.0, 0.0),
            ),
            quad(
                v(0.0, 0.0, 0.0),
                v(1.0, 0.0, 0.0),
                v(1.0, 0.0, 1.0),
                v(0.0, 0.0, 1.0),
            ),
        ];
        quads
            .iter()
            .flatten()
            .map(|f| {
                if flip {
                    Face::new(f.v[0], f.v[2], f.v[1])
                } else {
                    Face::new(f.v[0], f.v[1], f.v[2])
                }
            })
            .collect()
    }

    // oracle: the two mixed corners (closed form, by hand). The box on the floor is s = min(z, max(-x, -y)) (MinMax:
    // the box edge is the one convex pair); its complement is s = max(-z, min(x, y)) (MaxMin: one concave pair). The
    // points are where the combine with min and max exchanged has the other sign, and on each face s = 0.
    #[test]
    fn mixed_corners_take_min_max_and_max_min() {
        let (lo, hi) = (DVec3::splat(-0.1), DVec3::splat(0.1));
        // (point, s of the box on the floor) by hand; the complement's s is the negation
        let cases = [
            // inside the box, 0.05 from both box faces and above the floor: min(0.05, max(-0.05, -0.04)) = -0.04
            (DVec3::new(0.05, 0.04, 0.05), -0.04),
            // in the air beside the box: min(0.05, max(0.05, -0.04)) = 0.05
            (DVec3::new(-0.05, 0.04, 0.05), 0.05),
            // below the floor beside the box: min(-0.03, max(0.05, 0.04)) = -0.03
            (DVec3::new(-0.05, -0.04, -0.03), -0.03),
            // in the air at the quadrant opposite the box: min(0.06, max(0.05, 0.04)) = 0.05
            (DVec3::new(-0.05, -0.04, 0.06), 0.05),
        ];
        for flip in [false, true] {
            let b = build_cell(&box_on_floor(flip), &[], lo, hi, 0);
            let r = rec_of(&b);
            let sign = if flip { -1.0 } else { 1.0 };
            if flip {
                assert!(matches!(r.combine, Combine::MaxMin(..)), "{:?}", r.combine);
            } else {
                assert!(matches!(r.combine, Combine::MinMax(..)), "{:?}", r.combine);
            }
            for (x, s_box) in cases {
                let want = sign * s_box;
                assert!(
                    (r.s(x) - want).abs() <= QB,
                    "flip {flip}: s({x}) = {} want {want}",
                    r.s(x)
                );
            }
            for x in [
                DVec3::new(-0.05, 0.04, 0.0),
                DVec3::new(0.0, 0.05, 0.03),
                DVec3::new(0.05, 0.0, 0.03),
            ] {
                assert!(
                    r.s(x).abs() <= QB,
                    "flip {flip}: s({x}) = {} on a face",
                    r.s(x)
                );
            }
        }
    }

    /// A ridge of angle `t` at x = `C` in a 0.25 box: A is z = 0 for x < C, B falls from C. The record's plane B is `e`
    /// too high, so the crease of max(A, B) slides to C + e / sin t and the record keeps plane A that far past A's
    /// facets. Returns (record, facets, the slide).
    fn slid_ridge(t: f64, e: f64) -> (PlaneRecord, Vec<Vec<Vec<DVec3>>>, f64) {
        let (s, c) = alice_det_math::sin_cos64(t);
        let rec = PlaneRecord {
            planes: vec![
                Plane {
                    n: DVec3::Z,
                    d: 0.0,
                },
                Plane {
                    n: DVec3::new(s, 0.0, c),
                    d: s * SLID_C + e,
                },
            ],
            combine: Combine::Max2,
            rims: Vec::new(),
            rim_combine: vec![RimSide::Inside, RimSide::Inside],
        };
        let z = |x: f64| -(x - SLID_C) * s / c;
        let strip = |x0: f64, x1: f64, f: &dyn Fn(f64) -> f64| {
            vec![
                DVec3::new(x0, 0.0, f(x0)),
                DVec3::new(x1, 0.0, f(x1)),
                DVec3::new(x1, 0.25, f(x1)),
                DVec3::new(x0, 0.25, f(x0)),
            ]
        };
        let facets = vec![
            vec![strip(0.0, SLID_C, &|_| 0.0)],
            vec![strip(SLID_C, 0.25, &z)],
        ];
        (rec, facets, e / s)
    }
    const SLID_C: f64 = 0.12;

    /// The faces of a strip x0..x1 falling from x = `SLID_C` at `t`, y past the box on both sides, normal up or down.
    fn falling(x0: f64, x1: f64, t: f64, up: bool) -> [Face; 2] {
        let (s, c) = alice_det_math::sin_cos64(t);
        let v = |x: f64, y: f64| DVec3::new(x, y, -(x - SLID_C) * s / c);
        let want = if up { DVec3::Z } else { -DVec3::Z };
        quad_to(v(x0, -0.5), v(x1, -0.5), v(x1, 0.5), v(x0, 0.5), want)
    }

    // oracle (closed form): the box's margin is m = 5.5e-3 * 0.25 = 1.375e-3 and pb = 3.410e-4. At 5 degrees a plane pb
    // too high slides the crease by pb / sin(5 deg) = 3.913e-3 = 2.85 m, while plane A stays at most
    // slide * tan(5 deg) = 3.42e-4 above B: the record is right to a quarter of m. The facets alone refuse it.
    #[test]
    fn a_slid_shallow_crease_is_measured_to_the_sheet() {
        let (lo, hi) = (DVec3::new(0.0, 0.0, -0.125), DVec3::new(0.25, 0.25, 0.125));
        let (m, pb) = (margin(0.25), position_bound(0.25));
        let t = 5f64.to_radians();
        let (rec, facets, slide) = slid_ridge(t, pb);
        assert!((slide / m - 2.846).abs() < 0.01, "slide {slide} m {m}");
        let check = |sheet: &[Face]| certify(&rec, &facets, sheet, lo, hi);
        let refused = |sheet: &[Face], what: &str| {
            let r = check(sheet);
            assert!(
                r.as_ref().is_err_and(|e| e.starts_with("extra zero set")),
                "{what}: {r:?}"
            );
        };
        let a = quad_to(
            DVec3::new(-0.5, -0.5, 0.0),
            DVec3::new(SLID_C, -0.5, 0.0),
            DVec3::new(SLID_C, 0.5, 0.0),
            DVec3::new(-0.5, 0.5, 0.0),
            DVec3::Z,
        );
        let with = |b: &[Face]| [&a[..], b].concat();
        refused(&[], "the own facets alone");
        refused(&with(&[]), "no face under the slid part");
        assert_eq!(check(&with(&falling(SLID_C, 0.5, t, true))), Ok(()));
        refused(&with(&falling(SLID_C, 0.5, t, false)), "the other side");
        // the check for a second function reads the same sheet: the record's own combine certifies there, alone
        let own = with(&falling(SLID_C, 0.5, t, true));
        let functions = |sheet: &[Face]| {
            certifying_functions(&rec, &facets, sheet, lo, hi, &mut NearCounts::default())
        };
        assert_eq!(functions(&own), Ok(1));
        assert_eq!(functions(&[]), Ok(0));
        // 45 degrees: 2.85 m past C the face is 2.85 m below (2.01 m away in space)
        refused(
            &with(&falling(SLID_C, 0.5, 45f64.to_radians(), true)),
            "a face farther than m + pb below",
        );
        // a hole of 0.5 m in B, inside the slid part: every point of it is within m of the strip before it
        let holed = |h0: f64, h1: f64| {
            let mut b = falling(SLID_C, SLID_C + h0 * m, t, true).to_vec();
            b.extend(falling(SLID_C + h1 * m, 0.5, t, true));
            with(&b)
        };
        assert_eq!(check(&holed(1.2, 1.7)), Ok(()));
        // a hole of 2.7 m: its middle is 1.35 m from both strips, past m + pb = 1.248 m, and its edges lie on them
        refused(&holed(0.1, 2.8), "a hole wider than 2 (m + pb)");
    }

    // oracle (closed form): the plane z = 0 with its own facet up to x = C, and past it one other face. Both ways a part
    // can be near that face: (height) a face parallel to the plane at height z over the whole rest; (space) a face in
    // the plane that stops a strip short of the cell's wall. Accepted to m + pb, 1.71605e-3 at h = 0.25, refused past it
    #[test]
    fn a_part_beside_the_facets_is_held_to_m_plus_pb() {
        let (lo, hi) = (DVec3::new(0.0, 0.0, -0.125), DVec3::new(0.25, 0.25, 0.125));
        let t = 5.5e-3 * 0.25 + position_bound(0.25);
        assert!((t - 1.716e-3).abs() < 1e-6, "{t}");
        let rec = PlaneRecord {
            planes: vec![Plane {
                n: DVec3::Z,
                d: 0.0,
            }],
            combine: Combine::One,
            rims: Vec::new(),
            rim_combine: vec![RimSide::Inside],
        };
        let flat = |x0: f64, x1: f64, z: f64| {
            let v = |x: f64, y: f64| DVec3::new(x, y, z);
            quad_to(v(x0, -0.5), v(x1, -0.5), v(x1, 0.5), v(x0, 0.5), DVec3::Z)
        };
        let own = vec![
            DVec3::ZERO,
            DVec3::new(SLID_C, 0.0, 0.0),
            DVec3::new(SLID_C, 0.25, 0.0),
            DVec3::new(0.0, 0.25, 0.0),
        ];
        let check = |other: [Face; 2]| {
            let sheet = [flat(-0.5, SLID_C, 0.0), other].concat();
            certify(&rec, &[vec![own.clone()]], &sheet, lo, hi)
        };
        for k in [0.5, 0.99, 1.01, 2.0] {
            for (what, r) in [
                ("above", check(flat(SLID_C, 0.5, k * t))),
                ("below", check(flat(SLID_C, 0.5, -k * t))),
                ("short", check(flat(SLID_C, 0.25 - k * t, 0.0))),
            ] {
                assert_eq!(r.is_ok(), k < 1.0, "{what} by {k} (m + pb): {r:?}");
            }
        }
    }

    // the plane with no facet in the cell: the faces of another group don't stand in for its own
    #[test]
    fn a_plane_without_a_facet_is_refused_beside_the_sheet() {
        let (lo, hi) = (DVec3::new(0.0, 0.0, -0.125), DVec3::new(0.25, 0.25, 0.125));
        let t = 5f64.to_radians();
        let (rec, mut facets, _) = slid_ridge(t, 0.0);
        let sheet: Vec<Face> = falling(-0.5, SLID_C, 0.0, true)
            .into_iter()
            .chain(falling(SLID_C, 0.5, t, true))
            .collect();
        assert_eq!(certify(&rec, &facets, &sheet, lo, hi), Ok(()));
        facets[1].clear();
        let r = certify(&rec, &facets, &sheet, lo, hi);
        assert!(
            r.as_ref().is_err_and(|e| e.starts_with("extra zero set")),
            "{r:?}"
        );
    }

    // oracle (closed form): grouping allows a facet m + pb = 1.716e-3 off its plane. One at z = 1.6e-3 ending 0.5 m short
    // of the box's wall leaves a strip of the plane 0.5 m wide: within m in the plane, hypot(1.6e-3, 0.5 m) = 1.74e-3 > m
    // in space. The own facets accept it.
    #[test]
    fn a_strip_beside_a_facet_off_its_plane_is_accepted_by_the_own_facet() {
        let (lo, hi) = (DVec3::new(0.0, 0.0, -0.125), DVec3::new(0.25, 0.25, 0.125));
        let m = margin(0.25);
        let rec = PlaneRecord {
            planes: vec![Plane {
                n: DVec3::Z,
                d: 0.0,
            }],
            combine: Combine::One,
            rims: Vec::new(),
            rim_combine: vec![RimSide::Inside],
        };
        let z = 1.6e-3;
        assert!(z > m && z < m + position_bound(0.25));
        for (gap, ok) in [(0.5, true), (1.5, false)] {
            let x1 = 0.25 - gap * m;
            let f = quad(
                DVec3::new(0.0, 0.0, z),
                DVec3::new(x1, 0.0, z),
                DVec3::new(x1, 0.25, z),
                DVec3::new(0.0, 0.25, z),
            );
            let facets = vec![f.iter().map(|g| g.v.to_vec()).collect::<Vec<_>>()];
            let r = certify(&rec, &facets, &f, lo, hi);
            assert_eq!(r.is_ok(), ok, "gap {gap} m: {r:?}");
        }
    }

    // every point of a record's zero set (over a grid of its cell) lies within hypot(m, m + pb) of the surface `dist`
    // measures: m in the plane or in space, m + pb the plane's own height over its facets. Returns (records, points)
    fn zero_set_is_near(
        b: &Built,
        lo: DVec3,
        hi: DVec3,
        dist: &dyn Fn(DVec3) -> f64,
    ) -> (usize, usize) {
        let (mut leaves, mut points) = (0usize, 0usize);
        let mut stack = vec![(b, lo, hi)];
        while let Some((b, lo, hi)) = stack.pop() {
            match b {
                Built::Split(kids) => {
                    for (k, kid) in kids.iter().enumerate() {
                        let (clo, chi) = child_box(lo, hi, k);
                        stack.push((kid, clo, chi));
                    }
                }
                Built::Record(r) => {
                    leaves += 1;
                    let h = max_el(hi - lo);
                    let (m, pb) = (margin(h), position_bound(h));
                    let t = m + pb;
                    let bound = (m * m + t * t).sqrt();
                    for g in grid(lo, hi) {
                        for pl in &r.planes {
                            // the point of the plane above or below the grid point
                            let z = (pl.d - pl.n.x * g.x - pl.n.y * g.y) / pl.n.z;
                            let x = DVec3::new(g.x, g.y, z);
                            if z < lo.z || z > hi.z || r.s(x).abs() > 1e-12 {
                                continue;
                            }
                            points += 1;
                            assert!(dist(x) <= bound, "{x}: {} over {bound}", dist(x));
                        }
                    }
                }
                _ => {}
            }
        }
        (leaves, points)
    }

    // oracle (closed form): the distance from (y, z) to a fold along x is the less of two distances to half lines from
    // the origin. Every cell gets a record whose zero set stays on the fold.
    #[test]
    fn shallow_folds_build_and_their_zero_set_stays_on_the_fold() {
        let (mut leaves, mut points) = (0usize, 0usize);
        for deg in [1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 30.0] {
            for convex in [false, true] {
                let faces = fold(deg, convex);
                let (s, c) = alice_det_math::sin_cos64(f64::to_radians(deg));
                let dir = (-c, if convex { -s } else { s });
                let dist = |x: DVec3| {
                    let to = |(dy, dz): (f64, f64)| {
                        let r = (x.y * dy + x.z * dz).law_max(0.0);
                        let (y, z) = (x.y - r * dy, x.z - r * dz);
                        (y * y + z * z).sqrt()
                    };
                    to((1.0, 0.0)).law_min(to(dir))
                };
                for off in [DVec3::ZERO, DVec3::new(0.031, 0.017, 0.011)] {
                    let (lo, hi) = (DVec3::splat(-0.125) + off, DVec3::splat(0.125) + off);
                    let b = build_cell(&faces, &[], lo, hi, 0);
                    let st = b.stats();
                    assert_eq!(st.errors, 0, "{deg} deg convex {convex} off {off}: {st:?}");
                    let (r, p) = zero_set_is_near(&b, lo, hi, &dist);
                    leaves += r;
                    points += p;
                }
            }
        }
        eprintln!("shallow folds: {leaves} records, {points} points of their zero sets");
        assert!(
            leaves >= 32 && points > 1000,
            "{leaves} records, {points} points"
        );
    }

    // oracle: a box standing on a floor (closed form above) has one vertex where the three planes meet. Whether the
    // vertex is at the cell's centre or off it, the cell holding it builds with at most one split and no error: the
    // edge rule reads each pair at its shared edge, and of the 8 combines of 3 planes exactly the hand-derived one
    // certifies (printed per case)
    #[test]
    fn a_box_corner_on_a_floor_builds_off_centre() {
        let mut failed: Vec<String> = Vec::new();
        let mut run = 0usize;
        for flip in [false, true] {
            let faces = box_on_floor(flip);
            for off in [DVec3::ZERO, DVec3::new(0.031, 0.017, 0.011)] {
                run += 1;
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let (lo, hi) = (DVec3::splat(-0.1) - off, DVec3::splat(0.1) - off);
                    let b = build_cell(&faces, &[], lo, hi, 0);
                    let st = b.stats();
                    let polys = cell_polys(&faces, lo, hi);
                    let facets: Vec<Vec<Vec<DVec3>>> =
                        group(polys, lo, hi).into_iter().map(|g| g.polys).collect();
                    let certifying = match &b {
                        Built::Record(r) => certifying_functions(
                            r,
                            &facets,
                            &faces,
                            lo,
                            hi,
                            &mut NearCounts::default(),
                        )
                        .expect("orderings in the cell"),
                        _ => 0,
                    };
                    eprintln!("box corner flip {flip} off {off}: {st:?}, distinct functions certifying at the root {certifying}");
                    assert!(
                        st.errors == 0 && st.depth <= 1,
                        "flip {flip} off {off}: {st:?}"
                    );
                }));
                if let Err(e) = res {
                    let why = e
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| e.downcast_ref::<&str>().map(|t| (*t).to_string()))
                        .unwrap_or_default();
                    failed.push(format!("flip {flip} off {off}: {why}"));
                }
            }
        }
        assert!(run > 0, "no variant ran");
        assert!(
            failed.is_empty(),
            "{} of {run} variants failed: {failed:#?}",
            failed.len()
        );
    }

    /// A plane with a normal in the x-y plane, `n . x - d`.
    fn xy_plane(x: f64, y: f64, d: f64) -> Plane {
        Plane {
            n: DVec3::new(x, y, 0.0),
            d,
        }
    }

    /// Whether `a` and `b` are one function on the box, with the orderings read from `planes` there.
    fn one_function(
        a: Combine,
        b: Combine,
        planes: &[Plane],
        lo: DVec3,
        hi: DVec3,
    ) -> Result<bool, String> {
        same_function(
            a,
            b,
            planes,
            &orderings_in_box(planes, lo, hi, &mut NearCounts::default()),
            lo,
            hi,
            &mut NearCounts::default(),
        )
    }

    // oracle by hand: P0 = -0.6x - 0.8y - 0.2, P1 = 0.8x - 0.6y - 0.3, P2 = x - 0.45 on the unit box. At each of the 8
    // corners P1 lies strictly between P0 and P2, so max(P1, min(P0, P2)) and min(P1, max(P0, P2)) both give P1 there,
    // while at (0.5, 0, z) P0 = -0.5 < P2 = 0.05 < P1 = 0.1 and they give 0.1 and 0.05: two functions that no box corner
    // tells apart, and the orderings do
    #[test]
    fn combines_no_box_corner_tells_apart_are_two_functions() {
        let planes = [
            xy_plane(-0.6, -0.8, 0.2),
            xy_plane(0.8, -0.6, 0.3),
            xy_plane(1.0, 0.0, 0.45),
        ];
        let (lo, hi) = (DVec3::ZERO, DVec3::ONE);
        for k in 0..8u8 {
            let c = DVec3::new(
                f64::from(k & 1),
                f64::from((k >> 1) & 1),
                f64::from((k >> 2) & 1),
            );
            let v = planes.map(|p| p.eval(c));
            assert!(
                (v[0] < v[1] && v[1] < v[2]) || (v[2] < v[1] && v[1] < v[0]),
                "corner {c}: {v:?}"
            );
        }
        let v = planes.map(|p| p.eval(DVec3::new(0.5, 0.0, 0.5)));
        assert!(v[0] < v[2] && v[2] < v[1], "{v:?}");
        let same = one_function(
            Combine::MaxMin(1, 0, 2),
            Combine::MinMax(1, 0, 2),
            &planes,
            lo,
            hi,
        );
        assert_eq!(same, Ok(false));
    }

    // oracle by hand: the step's MinMax(a; b, c) and MaxMin(c; a, b) are one function on its cell: c = a - H
    // throughout, and for b below c, between, or above a both give c, b, a; Max3 is another function
    #[test]
    fn the_steps_two_trees_are_one_function() {
        const H: f64 = 0.1;
        let step = [
            Plane {
                n: DVec3::Z,
                d: 0.0,
            },
            Plane {
                n: -DVec3::X,
                d: 0.0,
            },
            Plane { n: DVec3::Z, d: H },
        ];
        let (lo, hi) = (DVec3::new(-0.1, -0.1, -0.05), DVec3::new(0.1, 0.1, 0.15));
        let same = one_function(
            Combine::MinMax(0, 1, 2),
            Combine::MaxMin(2, 0, 1),
            &step,
            lo,
            hi,
        );
        assert_eq!(same, Ok(true));
        let other = one_function(Combine::MinMax(0, 1, 2), Combine::Max3, &step, lo, hi);
        assert_eq!(other, Ok(false));
    }

    // one ordering only: Q0 = -0.8x + 0.6y - 0.5, Q1 = -0.8x - 0.6y + 0.25, Q2 = -0.6x - 0.8y on the unit box. By hand
    // over the 6 orderings, max(Q0, min(Q1, Q2)) and min(Q1, max(Q0, Q2)) differ on Q1 < Q0 < Q2, Q1 < Q2 < Q0 and
    // Q2 < Q1 < Q0. Q2 - Q1 = 0.2(x - y) - 0.25 <= -0.05 on the box, so Q1 is never the lowest and only Q2 < Q1 < Q0 is
    // left; it holds at (0.5, 0.8, z): Q0 = -0.42, Q1 = -0.63, Q2 = -0.94
    #[test]
    fn combines_differing_on_one_ordering_only_are_two_functions() {
        let planes = [
            xy_plane(-0.8, 0.6, 0.5),
            xy_plane(-0.8, -0.6, -0.25),
            xy_plane(-0.6, -0.8, 0.0),
        ];
        let (lo, hi) = (DVec3::ZERO, DVec3::ONE);
        let v = planes.map(|p| p.eval(DVec3::new(0.5, 0.8, 0.5)));
        assert!(v[2] < v[1] && v[1] < v[0], "{v:?}");
        let ords = orderings_in_box(&planes, lo, hi, &mut NearCounts::default());
        assert!(ords.held.contains(&vec![2, 1, 0]), "{ords:?}");
        let same = one_function(
            Combine::MaxMin(0, 1, 2),
            Combine::MinMax(1, 0, 2),
            &planes,
            lo,
            hi,
        );
        assert_eq!(same, Ok(false));
    }

    /// The near-ordering scenes on the unit box (m = 2.5e-3): p1 = x - 1/2, p0 = p1 - c (parallel), and p2 tilted
    /// about z by the Pythagorean triple of 286 (sin t = 572/81797), placed so that g2 = p2 - p1 is largest, `g_max`, at
    /// (0, 1, z) and smallest, g_max - 2.80695 m, at (1, 0, z).
    fn near_scene(c: f64, g_max: f64) -> [Plane; 3] {
        let n = 286.0_f64;
        let (ct, st) = ((n * n - 1.0) / (n * n + 1.0), 2.0 * n / (n * n + 1.0));
        [
            Plane {
                n: DVec3::X,
                d: 0.5 + c,
            },
            Plane {
                n: DVec3::X,
                d: 0.5,
            },
            Plane {
                n: DVec3::new(ct, st, 0.0),
                d: 0.5 - (g_max - st),
            },
        ]
    }

    /// Ranks per plane of the ordering written low to high.
    fn ranks_of(low_to_high: [u8; 3]) -> Vec<u8> {
        let mut r = vec![0u8; 3];
        for (rank, &i) in (0u8..).zip(low_to_high.iter()) {
            r[usize::from(i)] = rank;
        }
        r
    }

    /// One near-ordering scene: per near ordering where MinMax(1, 0, 2) and MaxMin(2, 0, 1) pick differently, the
    /// least gap's maximum `best` and B0 (`None`: the ordering holds nowhere), both in units of m, against `want`
    /// (orderings written low to high); then same_function's result and its empty / resolved / refused counts.
    fn near_scene_case(
        name: &str,
        planes: &[Plane; 3],
        want: &[([u8; 3], f64, Option<f64>)],
    ) -> (Result<bool, String>, NearCounts) {
        let (lo, hi) = (DVec3::ZERO, DVec3::ONE);
        let m = box_margin(lo, hi);
        assert_eq!(m, 2.5e-3);
        let (a, b) = (Combine::MinMax(1, 0, 2), Combine::MaxMin(2, 0, 1));
        let ords = orderings_in_box(planes, lo, hi, &mut NearCounts::default());
        assert!(
            ords.held.iter().all(|r| pick(a, r) == pick(b, r)),
            "{name}: {ords:?}"
        );
        let mut differing = 0;
        for (r, gaps) in &ords.near {
            let (i, j) = (pick(a, r), pick(b, r));
            if i == j {
                continue;
            }
            differing += 1;
            let best = max_least(gaps, lo, hi) / m;
            let b0 = pick_distance(
                &planes[usize::from(i)],
                &planes[usize::from(j)],
                gaps,
                lo,
                hi,
            )
            .map(|d| d / m);
            eprintln!("near scene {name}: ranks {r:?} picks {i} {j} best {best:.6} m, B0 {b0:?} m");
            let Some((_, wb, w0)) = want.iter().find(|w| ranks_of(w.0) == *r) else {
                panic!("{name}: no expected row for {r:?}");
            };
            assert!(
                (best - wb).abs() <= 1e-9,
                "{name} {r:?}: best {best} m, want {wb} m"
            );
            match (b0, w0) {
                (None, None) => {}
                (Some(x), Some(y)) => {
                    assert!((x - y).abs() <= 1e-9, "{name} {r:?}: B0 {x} m, want {y} m");
                }
                _ => panic!("{name} {r:?}: B0 {b0:?}, want {w0:?}"),
            }
        }
        assert_eq!(
            differing,
            want.len(),
            "{name}: near orderings with differing picks"
        );
        let mut nc = NearCounts::default();
        let same = same_function(a, b, planes, &ords, lo, hi, &mut nc);
        (same, nc)
    }

    // three near-ordering scenes, every number derived by hand and checked by a vertex
    // enumeration outside the crate. Scene 1: c = -m/2, g_max 0.8 m: 0<1<2 holds nowhere (empty), 1<0<2 (B0 0.8 m) and
    // 1<2<0 (B0 m/2) resolve: one function. Scene 2: c = 0.1 m, g_max 0.8 m: 0<1<2 is a sliver with B0 0.8 m, in
    // (m/2, m - r_pick], resolved; 1<0<2 and 1<2<0 are empty: one function. Scene 3: c = 0.1 m, g_max 3 m: 0<1<2 has
    // B0 3 m > m, refused, and the build would split the cell (its best, 0.1 m, is not the bound)
    #[test]
    fn near_ordering_scene_1_empty_and_two_resolved() {
        let m = margin(1.0);
        let (same, nc) = near_scene_case(
            "1",
            &near_scene(-0.5 * m, 0.8 * m),
            &[
                ([0, 1, 2], -0.5, None),
                ([1, 0, 2], 0.3, Some(0.8)),
                ([1, 2, 0], 0.25, Some(0.5)),
            ],
        );
        assert_eq!(same, Ok(true), "{nc:?}");
        assert_eq!((nc.empty, nc.resolved, nc.refused), (1, 2, 0), "{nc:?}");
    }

    #[test]
    fn near_ordering_scene_2_a_sliver_within_the_margin_resolves() {
        let m = margin(1.0);
        let (same, nc) = near_scene_case(
            "2",
            &near_scene(0.1 * m, 0.8 * m),
            &[
                ([0, 1, 2], 0.1, Some(0.8)),
                ([1, 0, 2], -0.1, None),
                ([1, 2, 0], -0.05, None),
            ],
        );
        assert_eq!(same, Ok(true), "{nc:?}");
        assert_eq!((nc.empty, nc.resolved, nc.refused), (2, 1, 0), "{nc:?}");
    }

    #[test]
    fn near_ordering_scene_3_a_wide_pick_gap_is_refused() {
        let m = margin(1.0);
        let (same, nc) = near_scene_case(
            "3",
            &near_scene(0.1 * m, 3.0 * m),
            &[
                ([0, 1, 2], 0.1, Some(3.0)),
                ([1, 0, 2], -0.1, None),
                ([1, 2, 0], -0.293_051_089_893_272_5, None),
            ],
        );
        assert!(same.is_err(), "{same:?}");
        assert_eq!((nc.empty, nc.resolved, nc.refused), (0, 0, 1), "{nc:?}");
    }

    // oracle: exact rational arithmetic outside the crate (Python fractions, the same linear program over the box
    // vertices). Planes on the unit box: P0 = -0.8x + 0.6y - 0.975, P1 = x - 0.375, P2 = -0.8y + 0.6z + 0.05. The
    // orderings held (least gap over m = 0.0025): 0<1<2 (489/560), 0<2<1 (453/440), 2<0<1 (27/104), and on each of them
    // max(P0, min(P1, P2)) and min(P1, max(P0, P2)) pick the same plane (1, 2, 0). The orderings 1<0<2, 1<2<0 and
    // 2<1<0 are near (least gap exactly 0), and on each the first picks P0 and the second P1. Each holds only where its
    // gaps are 0, the set where the planes meet, so B0 there is 0 up to the rounding bound: none is empty, all three
    // resolve, and the two combines are one function (B over the region relaxed by m would reach 2m on 1<2<0)
    #[test]
    fn near_orderings_that_hold_only_where_the_planes_meet_are_one_function() {
        let planes = [
            xy_plane(-0.8, 0.6, 0.975),
            xy_plane(1.0, 0.0, 0.375),
            Plane {
                n: DVec3::new(0.0, -0.8, 0.6),
                d: -0.05,
            },
        ];
        let (lo, hi) = (DVec3::ZERO, DVec3::ONE);
        let ords = orderings_in_box(&planes, lo, hi, &mut NearCounts::default());
        assert_eq!(ords.held.len(), 3, "{ords:?}");
        assert_eq!(ords.near.len(), 3, "{ords:?}");
        for r in &ords.held {
            assert_eq!(
                pick(Combine::MaxMin(0, 1, 2), r),
                pick(Combine::MinMax(1, 0, 2), r),
                "held {r:?}"
            );
        }
        let mut nc = NearCounts::default();
        let same = same_function(
            Combine::MaxMin(0, 1, 2),
            Combine::MinMax(1, 0, 2),
            &planes,
            &ords,
            lo,
            hi,
            &mut nc,
        );
        assert_eq!(same, Ok(true), "{nc:?}");
        assert_eq!((nc.empty, nc.resolved, nc.refused), (0, 3, 0), "{nc:?}");
    }

    // a = z - 0.003, b = y - 0.00301 on the box [0, 0.003125] x [0.003125, 0.00625] x [0, 0.003125] (edge h = 0.003125,
    // m = margin(h) = 5.5e-3 h = 1.71875e-5). By the box corners: b < a is a - b = z - y + 1e-5, largest at
    // (z, y) = (0.003125, 0.003125), 1.0e-5 <= m, so near; a < b is b - a = y - z - 1e-5, largest at (0.00625, 0),
    // 6.24e-3 > m, so held. The near ordering is kept, not refused: Max2 and Min2 already differ on the held a < b, so
    // they are two functions and the near one is not read
    #[test]
    fn two_planes_on_a_near_ordering_are_not_refused() {
        let planes = [
            Plane {
                n: DVec3::Z,
                d: 0.003,
            },
            Plane {
                n: DVec3::Y,
                d: 0.00301,
            },
        ];
        let (lo, hi) = (
            DVec3::new(0.0, 0.003125, 0.0),
            DVec3::new(0.003125, 0.00625, 0.003125),
        );
        let ords = orderings_in_box(&planes, lo, hi, &mut NearCounts::default());
        assert_eq!((ords.held.len(), ords.near.len()), (1, 1), "{ords:?}");
        assert_eq!(ords.held, vec![vec![0, 1]], "a < b held");
        assert_eq!(
            one_function(Combine::Max2, Combine::Min2, &planes, lo, hi),
            Ok(false)
        );
    }

    /// The facets of the groups of `faces` in the box, as the build reads them.
    fn facets_in(faces: &[Face], lo: DVec3, hi: DVec3) -> Vec<Vec<Vec<DVec3>>> {
        group(cell_polys(faces, lo, hi), lo, hi)
            .into_iter()
            .map(|g| g.polys)
            .collect()
    }

    /// The rectangle `z = z0 + tilt * x` for x in `xs`, y in [-1, 1], facing `up` (+z) or down.
    fn z_rect(z0: f64, tilt: f64, xs: (f64, f64), up: bool) -> [Face; 2] {
        let v = |x: f64, y: f64| DVec3::new(x, y, z0 + tilt * x);
        let want = if up { DVec3::Z } else { -DVec3::Z };
        quad_to(
            v(xs.0, -1.0),
            v(xs.1, -1.0),
            v(xs.1, 1.0),
            v(xs.0, 1.0),
            want,
        )
    }

    /// The rectangle x = 0 for z in `zs`, y in [-1, 1], facing +x or -x.
    fn x0_rect(zs: (f64, f64), plus: bool) -> [Face; 2] {
        let v = |y: f64, z: f64| DVec3::new(0.0, y, z);
        let want = if plus { DVec3::X } else { -DVec3::X };
        quad_to(
            v(-1.0, zs.0),
            v(1.0, zs.0),
            v(1.0, zs.1),
            v(-1.0, zs.1),
            want,
        )
    }

    // oracle: parallel pairs, combines written by hand from each solid, half thickness T = 0.03, cell
    // [-0.1, 0.1]^3. T1 a slab |z| < T: max(z - T, -z - T). T2 a gap, solid at |z| > T: min(T - z, z + T). T3 two faces
    // facing +z at z = +-T: no combine at the root (split). T4 a plate |z| < T for x < 0 meeting a wall x > 0:
    // min(-x, max(z - T, -z - T)). T5 the plate's end, solid x < 0, |z| < T: max(x, z - T, -z - T); and two plates
    // |z| > T for x < 0 (a gap with a convex cap): max(x, min(T - z, z + T)). T6 T1, T2 and T4 with one face tilted
    // 1e-9 rad: the same. T7 a slab 0.5 m(h) thick: refused at the root, not split. Each record is at depth 0, its
    // s is the closed form on a grid within the quantisation bound, and one function certifies
    /// A name, the faces, the closed form by hand, and the combine it must take.
    type ParallelCase = (
        &'static str,
        Vec<Face>,
        fn(DVec3) -> f64,
        fn(&Combine) -> bool,
    );

    /// Half the thickness of the parallel cases.
    const T: f64 = 0.03;

    /// The cell of the parallel cases.
    const PARALLEL_CELL: (DVec3, DVec3) = (DVec3::splat(-0.1), DVec3::splat(0.1));

    /// The parallel cases with a record at the root (T1, T2, T4, T5, T6).
    fn parallel_cases() -> Vec<ParallelCase> {
        let all = (-1.0, 1.0);
        let neg = (-1.0, 0.0);
        vec![
            (
                "T1 slab",
                [z_rect(T, 0.0, all, true), z_rect(-T, 0.0, all, false)].concat(),
                |x| (x.z - T).max(-x.z - T),
                |c| *c == Combine::Max2,
            ),
            (
                "T2 gap",
                [z_rect(T, 0.0, all, false), z_rect(-T, 0.0, all, true)].concat(),
                |x| (T - x.z).min(x.z + T),
                |c| *c == Combine::Min2,
            ),
            (
                "T4 plate meets wall",
                [
                    z_rect(T, 0.0, neg, true),
                    z_rect(-T, 0.0, neg, false),
                    x0_rect((T, 1.0), false),
                    x0_rect((-1.0, -T), false),
                ]
                .concat(),
                |x| (-x.x).min((x.z - T).max(-x.z - T)),
                |c| matches!(c, Combine::MinMax(..)),
            ),
            (
                "T5 plate end",
                [
                    z_rect(T, 0.0, neg, true),
                    z_rect(-T, 0.0, neg, false),
                    x0_rect((-T, T), true),
                ]
                .concat(),
                |x| x.x.max(x.z - T).max(-x.z - T),
                |c| *c == Combine::Max3,
            ),
            (
                "T5 gap with a convex cap",
                [
                    z_rect(T, 0.0, neg, false),
                    z_rect(-T, 0.0, neg, true),
                    x0_rect((T, 1.0), true),
                    x0_rect((-1.0, -T), true),
                ]
                .concat(),
                |x| x.x.max((T - x.z).min(x.z + T)),
                |c| matches!(c, Combine::MaxMin(..)),
            ),
            (
                "T6 slab tilted",
                [z_rect(T, 1e-9, all, true), z_rect(-T, 0.0, all, false)].concat(),
                |x| (x.z - T).max(-x.z - T),
                |c| *c == Combine::Max2,
            ),
            (
                "T6 gap tilted",
                [z_rect(T, 1e-9, all, false), z_rect(-T, 0.0, all, true)].concat(),
                |x| (T - x.z).min(x.z + T),
                |c| *c == Combine::Min2,
            ),
            (
                "T6 plate meets wall tilted",
                [
                    z_rect(T, 1e-9, neg, true),
                    z_rect(-T, 0.0, neg, false),
                    x0_rect((T, 1.0), false),
                    x0_rect((-1.0, -T), false),
                ]
                .concat(),
                |x| (-x.x).min((x.z - T).max(-x.z - T)),
                |c| matches!(c, Combine::MinMax(..)),
            ),
        ]
    }

    /// Build the parallel case `name` and check it: a record at the root with the combine it must take, one function
    /// certifying, and s the closed form on the grid within the quantisation bound.
    fn parallel_case(name: &str) {
        let (lo, hi) = PARALLEL_CELL;
        let Some((name, faces, form, want)) = parallel_cases().into_iter().find(|c| c.0 == name)
        else {
            panic!("no parallel case {name}");
        };
        {
            let (b, nc) = build_cell_counted(&faces, &[], lo, hi, 0, D_MAX);
            let st = b.stats();
            let [seen, empty, resolved, refused] = nc.as_array();
            eprintln!("parallel {name}: {st:?}, near orderings seen {seen} empty {empty} resolved {resolved} refused {refused}");
            let r = match &b {
                Built::Record(r) => r,
                other => panic!("{name}: expected a record at the root, got {other:?}"),
            };
            assert!(want(&r.combine), "{name}: {:?}", r.combine);
            let k = certifying_functions(
                r,
                &facets_in(&faces, lo, hi),
                &faces,
                lo,
                hi,
                &mut NearCounts::default(),
            )
            .expect("orderings");
            assert_eq!(k, 1, "{name}: {k} functions certify");
            for x in grid(lo, hi) {
                assert!(
                    (r.s(x) - form(x)).abs() <= QB,
                    "{name}: s({x}) = {} want {}",
                    r.s(x),
                    form(x)
                );
            }
        }
    }

    /// Every parallel case has its own test below.
    const PARALLEL_NAMES: [&str; 8] = [
        "T1 slab",
        "T2 gap",
        "T4 plate meets wall",
        "T5 plate end",
        "T5 gap with a convex cap",
        "T6 slab tilted",
        "T6 gap tilted",
        "T6 plate meets wall tilted",
    ];

    #[test]
    fn every_parallel_case_has_its_test() {
        let names: Vec<&str> = parallel_cases().iter().map(|c| c.0).collect();
        assert_eq!(names, PARALLEL_NAMES, "the list of parallel tests");
    }

    #[test]
    fn parallel_t1_slab() {
        parallel_case("T1 slab");
    }

    #[test]
    fn parallel_t2_gap() {
        parallel_case("T2 gap");
    }

    #[test]
    fn parallel_t4_plate_meets_wall() {
        parallel_case("T4 plate meets wall");
    }

    #[test]
    fn parallel_t5_plate_end() {
        parallel_case("T5 plate end");
    }

    #[test]
    fn parallel_t5_gap_with_a_convex_cap() {
        parallel_case("T5 gap with a convex cap");
    }

    #[test]
    fn parallel_t6_slab_tilted() {
        parallel_case("T6 slab tilted");
    }

    #[test]
    fn parallel_t6_gap_tilted() {
        parallel_case("T6 gap tilted");
    }

    #[test]
    fn parallel_t6_plate_meets_wall_tilted() {
        parallel_case("T6 plate meets wall tilted");
    }

    // T3: two faces facing +z: neither convex nor concave, so the root splits (and the step, the same
    // pair with a riser, takes the chain)
    #[test]
    fn parallel_t3_same_facing_splits() {
        let (lo, hi) = PARALLEL_CELL;
        let all = (-1.0, 1.0);
        let same = [z_rect(T, 0.0, all, true), z_rect(-T, 0.0, all, true)].concat();
        let b = build_cell(&same, &[], lo, hi, 0);
        assert!(matches!(b, Built::Split(_)), "T3: {:?}", b.stats());
        assert_eq!(b.stats().errors, 0, "T3: {:?}", b.stats());
    }

    /// T7: a slab or a gap thinner than the finest cell's margin is refused at the root, by its own text.
    /// One thinner than the root's margin only is split, and comes out whole.
    #[test]
    fn parallel_t7_a_layer_is_refused_only_below_the_finest_margin() {
        let (lo, hi) = PARALLEL_CELL;
        let m_min = margin(0.2 / f64::from(1u32 << D_MAX));
        // up: the upper face looks up (a slab), else down (a gap); each layer is one triangle over the whole cell, so
        // that the cell has no edge of a face
        let layer = |z: f64, up: bool| {
            let v = |x: f64, y: f64| DVec3::new(x, y, z);
            let f = Face::new(v(-3.0, -1.0), v(3.0, -1.0), v(0.0, 3.0));
            if up {
                f
            } else {
                Face::new(f.v[0], f.v[2], f.v[1])
            }
        };
        let two = |gap: f64, up: bool| [layer(0.5 * gap, up), layer(-0.5 * gap, !up)];
        for up in [true, false] {
            for k in [0.1, 0.5, 0.9] {
                match build_cell(&two(k * m_min, up), &[], lo, hi, 0) {
                    Built::Error(why) => assert!(
                        why.starts_with("refused: two layers within"),
                        "slab {up}, {k} of the finest margin: {why}"
                    ),
                    other => panic!("slab {up}, {k} of the finest margin: {:?}", other.stats()),
                }
            }
            // the root cannot read these, a child can
            for k in [0.1, 0.5, 0.9] {
                let st = build_cell(&two(k * margin(0.2), up), &[], lo, hi, 0).stats();
                assert_eq!(st.errors, 0, "slab {up}, {k} of the root's margin: {st:?}");
                assert!(
                    st.records > 1,
                    "slab {up}, {k} of the root's margin: {st:?}"
                );
            }
            // just over the finest margin: no early refusal at the root, it splits
            let b = build_cell(&two(1.1 * m_min, up), &[], lo, hi, 0);
            assert!(matches!(b, Built::Split(_)), "slab {up}: {:?}", b.stats());
            let st = build_cell(&two(4.0 * margin(0.2), up), &[], lo, hi, 0).stats();
            assert_eq!((st.errors, st.records), (0, 1), "slab {up}: {st:?}");
        }
    }

    /// The distance between two layers is read from polygon to polygon: past the bound nowhere, at any triangulation,
    /// whichever way they look; one that leaves the other's shadow is not within it.
    #[test]
    fn layers_within_reads_both_ways_round() {
        let sq = |z: f64, x1: f64| {
            vec![
                DVec3::new(0.0, 0.0, z),
                DVec3::new(x1, 0.0, z),
                DVec3::new(x1, 1.0, z),
                DVec3::new(0.0, 1.0, z),
            ]
        };
        let t = 1e-3;
        let low = [sq(0.0, 1.0)];
        for (k, within) in [(0.5, true), (0.99, true), (1.01, false), (2.0, false)] {
            let q = sq(k * t, 1.0);
            let whole = [q.clone()];
            // the same square as two triangles cut along the other diagonal
            let cut = [vec![q[0], q[1], q[3]], vec![q[1], q[2], q[3]]];
            for up in [&whole[..], &cut[..]] {
                for n in [DVec3::Z, -DVec3::Z] {
                    assert_eq!(layers_within(&low, DVec3::Z, up, n, t), within, "{k} t");
                    assert_eq!(layers_within(up, n, &low, DVec3::Z, t), within, "{k} t");
                }
            }
        }
        // a smaller layer lies on the larger, but not the reverse
        let half = [sq(0.5 * t, 0.5)];
        assert!(!layers_within(&low, DVec3::Z, &half, DVec3::Z, t));
        assert!(!layers_within(&half, DVec3::Z, &low, DVec3::Z, t));
        assert!(!layers_within(&low, DVec3::Z, &[], DVec3::Z, t));
    }

    /// A shallow fold is no pair of layers: its sides part away from the crease, so no cell of it is refused early.
    #[test]
    fn a_shallow_fold_is_not_refused_as_two_layers() {
        for deg in [0.1, 0.3, 0.5, 0.7] {
            for convex in [true, false] {
                let f = fold(deg, convex);
                let sides: Vec<(Vec<Vec<DVec3>>, DVec3)> = [&f[..2], &f[2..]]
                    .iter()
                    .map(|s| (s.iter().map(|f| f.v.to_vec()).collect(), s[0].n))
                    .collect();
                let (a, b) = (&sides[0], &sides[1]);
                for h in [0.5, 0.25] {
                    let h_min = h / f64::from(1u32 << D_MAX);
                    let why = unread_layers((&a.0, a.1), (&b.0, b.1), h, h_min);
                    assert!(why.starts_with("two surface groups"), "{deg} deg: {why}");
                    for off in [0.0, 0.2, 0.45] {
                        let c = DVec3::new(0.013, off * h, 0.0);
                        let (lo, hi) = (c - DVec3::splat(0.5 * h), c + DVec3::splat(0.5 * h));
                        let b = build_cell(&f, &[], lo, hi, 0);
                        let mut early = Vec::new();
                        early_errors(&b, 0, &mut early);
                        assert!(
                            early.is_empty(),
                            "{deg} deg convex {convex} off {off}: {early:?}"
                        );
                    }
                }
            }
        }
    }

    /// The errors of `b` above the finest cell, with their depth.
    fn early_errors(b: &Built, depth: u32, out: &mut Vec<(u32, String)>) {
        match b {
            Built::Error(why) if depth < D_MAX => out.push((depth, why.clone())),
            Built::Split(k) => k.iter().for_each(|c| early_errors(c, depth + 1, out)),
            _ => {}
        }
    }

    /// The cell of the outline corners below.
    const CORNER_CELL: (DVec3, DVec3) = (DVec3::splat(-0.25), DVec3::splat(0.25));

    /// A flat sheet with an outline corner of inner angle `ang` (degrees) that reaches `dig` into [`CORNER_CELL`]
    /// through its face x = 0.25, at a random place and tilt: its faces and its two rim segments. Under 180 degrees the
    /// sheet is outside the cell but for the tip, over 180 the gap is.
    fn outline_corner(
        ang: f64,
        dig: f64,
        rnd: &mut impl FnMut() -> f64,
    ) -> (Vec<Face>, [RimSeg; 2]) {
        let n = DVec3::new(rnd() - 0.5, rnd() - 0.5, 0.4 + rnd()).normalize();
        let p = DVec3::new(0.25 - dig, 0.3 * (rnd() - 0.5), 0.3 * (rnd() - 0.5));
        let out = (DVec3::X - n * n.x).normalize();
        let side = n.cross(out);
        let (c, s) = if ang < 180.0 {
            (out, side)
        } else {
            (-out, -side)
        };
        fan(p, n, c, s, ang, 0.2 * (rnd() - 0.5))
    }

    /// The flat sheet round `p` of inner angle `ang` (degrees), its middle turned by `turn` from `c` to `s` (axes in
    /// the plane of normal `n`): its faces and its two rim segments.
    fn fan(
        p: DVec3,
        n: DVec3,
        c: DVec3,
        s: DVec3,
        ang: f64,
        turn: f64,
    ) -> (Vec<Face>, [RimSeg; 2]) {
        let f: Vec<DVec3> = (0..=8)
            .map(|i| {
                let (sn, cs) =
                    alice_det_math::sin_cos64(turn + ang.to_radians() * (f64::from(i) / 8.0 - 0.5));
                p + (c * cs + s * sn) * 3.0
            })
            .collect();
        let faces: Vec<Face> = f.windows(2).map(|w| Face::new(p, w[0], w[1])).collect();
        debug_assert!(faces[0].n.dot(n) > 0.0);
        let n = faces[0].n;
        let seg = |b: DVec3, inner: DVec3| RimSeg { a: p, b, n, inner };
        let rims = [seg(f[0], f[1]), seg(f[8], f[7])];
        (faces, rims)
    }

    /// The band the certificate walks past a convex rim corner ([`band_terms`]) holds every point the record accepts
    /// (`d_b <= w`) and reaches no further than `w / cos(pi / (2 RIM_CORNER_SIDES))` from the sheet; a walk of the
    /// sharp corner (the moved planes alone) would reach `w / sin(theta / 2)`, 7.7 w at 15 degrees.
    #[test]
    fn the_walked_band_covers_the_round_band_and_little_more() {
        let w = band(0.25);
        let apex = w / alice_det_math::sin_cos64(
            std::f64::consts::PI / (2.0 * f64::from(RIM_CORNER_SIDES)),
        )
        .1;
        let (mut inside, mut walked, mut bulge) = (0, 0, 0);
        for theta in [15.0f64, 60.0, 90.0, 135.0, 170.0] {
            let t = theta.to_radians();
            let rim = |n: DVec3| RimPlane {
                plane: Plane { n, d: 0.0 },
                surface: 0,
            };
            let rec = PlaneRecord {
                planes: vec![Plane {
                    n: DVec3::Z,
                    d: 0.0,
                }],
                combine: Combine::One,
                rims: vec![
                    rim(DVec3::new(0.0, -1.0, 0.0)),
                    rim(DVec3::new(
                        -alice_det_math::sin_cos64(t).0,
                        alice_det_math::sin_cos64(t).1,
                        0.0,
                    )),
                ],
                rim_combine: vec![RimSide::Planes(Combine::Max2)],
            };
            let terms = band_terms(&rec, 0, w);
            // a coarse grid out to 9 w, and fine rings in the walk's 2 % bulge past w (so the apex bound has points)
            let radii = (1..=60)
                .map(|i| 9.0 * w * f64::from(i) / 60.0)
                .chain((1..=6).map(|j| w * (1.0 + f64::from(j) / 200.0)));
            for r in radii {
                for k in 0..720 {
                    let a = f64::from(k) * 0.5f64.to_radians() + 0.0007;
                    let (sa, ca) = alice_det_math::sin_cos64(a);
                    let p = DVec3::new(r * ca, r * sa, 0.2);
                    let d = rec.d_b(p);
                    let held = terms.iter().any(|tm| term_holds(tm, p, 0.0));
                    if d <= w * (1.0 - 1e-12) {
                        inside += 1;
                        assert!(
                            held,
                            "{theta} deg at {p}: d_b {d:e} <= {w:e} but not walked"
                        );
                    }
                    if held {
                        walked += 1;
                        if d > w {
                            bulge += 1;
                        }
                        assert!(
                            d <= apex * (1.0 + 1.0 / 524_288.0),
                            "{theta} deg at {p}: walked at d_b {d:e}, apex {apex:e}"
                        );
                    }
                }
            }
        }
        assert!(
            inside > 1_000 && walked > inside,
            "{inside} inside, {walked} walked"
        );
        assert!(
            bulge > 0,
            "no walked point past w: the apex bound checked nothing"
        );
    }

    /// The walk covers `d_b <= w` also when the rim planes are tilted off the surface normal (a three-plane corner whose
    /// `d_b` is a lower bound of the Euclidean distance): every point the record accepts is walked.
    #[test]
    fn the_walked_band_covers_a_tilted_corner() {
        let w = band(0.25);
        let nn = |v: DVec3| v.normalize();
        let rim = |n: DVec3, d: f64| RimPlane {
            plane: Plane { n, d },
            surface: 0,
        };
        let rec = PlaneRecord {
            planes: vec![Plane {
                n: DVec3::Z,
                d: 0.0,
            }],
            combine: Combine::One,
            rims: vec![
                rim(nn(DVec3::new(0.0, -1.0, 0.35)), 0.0),
                rim(nn(DVec3::new(-0.8, 0.6, -0.3)), 0.0),
                rim(nn(DVec3::new(0.9, 0.5, 0.25)), 0.0005),
            ],
            rim_combine: vec![RimSide::Planes(Combine::Max3)],
        };
        let terms = band_terms(&rec, 0, w);
        let mut inside = 0;
        for i in 0..40 {
            for j in 0..40 {
                for k in 0..20 {
                    let g = |a: i32, n: i32| 4.0 * w * (f64::from(a) / f64::from(n) - 0.5);
                    let p = DVec3::new(g(i, 39), g(j, 39), g(k, 19));
                    if rec.d_b(p) <= w * (1.0 - 1e-12) {
                        inside += 1;
                        assert!(
                            terms.iter().any(|tm| term_holds(tm, p, 0.0)),
                            "at {p}: accepted, not walked"
                        );
                    }
                }
            }
        }
        assert!(inside > 1_000, "{inside} inside");
    }

    /// An unread pair of rim lines gives both of its readings, in either order of the lines, and the certificate takes the
    /// corner: some of these tips, which no single reading of the finest cell gives (without the readings all of them
    /// end as an error), come out as a record. The records themselves are checked below.
    #[test]
    fn an_unread_outline_pair_is_read_both_ways() {
        let z = DVec3::Z;
        let line = |n: DVec3| Plane { n, d: 0.0 };
        // two lines 15 degrees apart from a corner at the origin, just outside the box; their stubs in it are 1e-9 long
        let (s, c) = alice_det_math::sin_cos64(15f64.to_radians());
        let (d0, d1) = (DVec3::X, DVec3::new(c, s, 0.0));
        let lines = [line(-z.cross(d0)), line(z.cross(d1))];
        let segs = [d0, d1].map(|d| vec![vec![d * 1.1e-9, d * 2.1e-9]]);
        let read = EdgeRead {
            band: edge_band(0.5),
            along: false,
            parallel: true,
            lo: DVec3::new(1e-9, -0.25, -0.25),
            hi: DVec3::new(0.5, 0.25, 0.25),
        };
        for (i, j) in [(0, 1), (1, 0)] {
            let l = [lines[i], lines[j]];
            let cbs = outline_combines(&l, &[segs[i].clone(), segs[j].clone()], read);
            assert_eq!(cbs.len(), 2, "{cbs:?}");
            assert_ne!(cbs[0], cbs[1]);
        }
        let (lo, hi) = CORNER_CELL;
        let mut rnd = corner_rnd();
        let whole = (0..100)
            .filter(|_| {
                let (faces, rims) = outline_corner(15.0, 1e-8, &mut rnd);
                let st = build_cell(&faces, &rims, lo, hi, 0).stats();
                st.errors == 0 && st.records > 0
            })
            .count();
        assert!(whole > 0, "no tip of 100 was read");
    }

    /// A tip and a notch of 15 degrees 1e-8 into the cell, in a sheet square to the wall: the corner, quantised, often
    /// falls outside the cell and the pair is unread. The sheet then picks the reading: the plane deep in the cell is
    /// off the tip and on the notched sheet. With half a sheet neither reading certifies, and the cell splits (no refusal of
    /// the whole cell, however short the stubs are).
    #[test]
    fn the_sheet_picks_the_reading_of_an_unread_outline_pair() {
        let (lo, hi) = CORNER_CELL;
        // half of the sheet: the plane off the cell misses it, the plane across the cell runs on past its end
        let half = quad(
            DVec3::new(-0.3, -0.3, 0.013),
            DVec3::new(0.3, -0.3, 0.013),
            DVec3::new(0.3, 0.05, 0.013),
            DVec3::new(-0.3, 0.05, 0.013),
        );
        let half_gs = group(cell_polys(&half, lo, hi), lo, hi);
        let h = hi.x - lo.x;
        let bound = margin(h) + position_bound(h);
        // per way (record outline to the true rims, true rims to the record outline): points compared, largest distance
        let mut ways = [(0usize, 0.0f64); 2];
        for (ang, on_sheet) in [(15.0, false), (345.0, true)] {
            let mut unread = 0;
            for k in 0..40 {
                let p = DVec3::new(0.25 - 1e-8, 0.011 * f64::from(k) - 0.21, 0.013);
                let c = if on_sheet { -DVec3::X } else { DVec3::X };
                let turn = 0.007 * f64::from(k) - 0.13;
                let (faces, rims) = fan(p, DVec3::Z, c, DVec3::Z.cross(c), ang, turn);
                let gs = group(cell_polys(&faces, lo, hi), lo, hi);
                assert_eq!(gs.len(), 1);
                let true_rims = rims;
                let rims = clip_rims(&rims, lo, hi);
                let h_min = 0.5 / f64::from(1u32 << D_MAX);
                assert!(rims.iter().all(|r| (r.b - r.a).length() < margin(h_min)));
                let recs =
                    make_records(&[gs[0].plane], &[gs[0].polys.clone()], &rims, lo, hi, h_min);
                if recs.map_or(0, |r| r.len()) < 2 {
                    continue;
                }
                unread += 1;
                let cell = |sheet| CellSheet {
                    rims: &rims,
                    sheet,
                    lo,
                    hi,
                    h_min,
                };
                let mut near = NearCounts::default();
                let Ok(rec) = cell(&faces).record(&gs, &mut near) else {
                    panic!("{ang} deg at {p}: no record");
                };
                let deep = rec.d_b(DVec3::new(-0.2, p.y, p.z));
                assert_eq!(deep <= 0.0, on_sheet, "{ang} deg at {p}: d_b {deep:e}");
                for (t, (n, w)) in ways
                    .iter_mut()
                    .zip(outline_both_ways(&rec, &true_rims, &faces, lo, hi))
                {
                    t.0 += n;
                    t.1 = t.1.max(w);
                }
                // the check's own tooth: the picked rim lines moved by 2m off the sheet are found
                let mut moved = rec.clone();
                for r in &mut moved.rims {
                    r.plane.d -= 2.0 * margin(hi.x - lo.x);
                }
                let far = outline_both_ways(&moved, &true_rims, &faces, lo, hi);
                assert!(
                    far.iter().any(|&(_, w)| w > bound),
                    "{ang} deg at {p}: rims moved by 2m not seen {far:?}"
                );
                match cell(&half).record(&half_gs, &mut near) {
                    Err(Unmade::Outline(why)) => {
                        assert!(!why.starts_with(REFUSED), "{why}");
                        assert!(why.contains("0 of its 2"), "{why}");
                    }
                    Err(e) => panic!("{ang} deg at {p}: {}", e.why()),
                    Ok(_) => panic!("{ang} deg at {p}: a record of half a sheet"),
                }
            }
            eprintln!("{ang} deg: {unread} of 40 unread");
            assert!(unread >= 5, "{ang} deg: {unread} of 40 unread");
        }
        eprintln!(
            "outline to rims {:?}, rims to outline {:?}, bound {bound:e}",
            ways[0], ways[1]
        );
        for (n, w) in ways {
            assert!(n > 0, "no point compared");
            assert!(w <= bound, "{w:e} over {bound:e}");
        }
    }

    /// The distance from `x` to the segment `a b`, written here apart from the build.
    fn to_segment(x: DVec3, a: DVec3, b: DVec3) -> f64 {
        let ab = b - a;
        let t = ((x - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0);
        (x - (a + ab * t)).length()
    }

    /// A record's outline against the true outline, both ways, on the record's plane (one surface plane), at the
    /// points of a grid over the box and a finer grid round the corner `rims[0].a`, those in the box:
    /// (1) where the record and the true sheet disagree (one has the point, the other not; the true sheet is the
    /// faces), the point's distance to the true rims; such a point lies between the two outlines, so a record outline
    /// off the true one shows here; (2) for points of the true rims in the box, the least radius (in steps of 1/64 of
    /// the bound, up to 4 bounds) at which a circle round the point has d_b of both signs.
    /// Returns per way the points compared and the largest distance.
    fn outline_both_ways(
        rec: &PlaneRecord,
        rims: &[RimSeg],
        faces: &[Face],
        lo: DVec3,
        hi: DVec3,
    ) -> [(usize, f64); 2] {
        assert_eq!(rec.planes.len(), 1);
        let pl = rec.planes[0];
        let h = hi.x - lo.x;
        let bound = margin(h) + position_bound(h);
        let on = |x: f64, y: f64| DVec3::new(x, y, (pl.d - pl.n.x * x - pl.n.y * y) / pl.n.z);
        let inside = |q: DVec3| (0..3).all(|c| q[c] >= lo[c] && q[c] <= hi[c]);
        let outside = |q: DVec3| rec.d_b(q) > 0.0;
        let in_tri = |q: DVec3, f: &Face| {
            let x = q - f.n * f.n.dot(q - f.v[0]);
            (0..3).all(|i| {
                let (a, b) = (f.v[i], f.v[(i + 1) % 3]);
                (b - a).cross(x - a).dot(f.n) >= 0.0
            })
        };
        let on_sheet = |q: DVec3| faces.iter().any(|f| in_tri(q, f));
        let mut out = [(0usize, 0.0f64); 2];
        let c = rims[0].a;
        let w = 4.0 * bound;
        for (x0, x1, y0, y1, k) in [
            (lo.x, hi.x, lo.y, hi.y, 128),
            (c.x - w, c.x + w, c.y - w, c.y + w, 256),
        ] {
            for i in 0..=k {
                for j in 0..=k {
                    let q = on(
                        x0 + (x1 - x0) * f64::from(i) / f64::from(k),
                        y0 + (y1 - y0) * f64::from(j) / f64::from(k),
                    );
                    if !inside(q) {
                        continue;
                    }
                    out[0].0 += 1;
                    if outside(q) == on_sheet(q) {
                        let d = rims
                            .iter()
                            .map(|r| to_segment(q, r.a, r.b))
                            .fold(f64::INFINITY, f64::min);
                        out[0].1 = out[0].1.max(d);
                    }
                }
            }
        }
        let u = pl.n.any_orthonormal_vector();
        let v = pl.n.cross(u);
        for r in rims {
            for k in 0..=64 {
                let x = r.a + (r.b - r.a) * (f64::from(k) / 64.0);
                if !inside(x) {
                    continue;
                }
                let x = x - pl.n * pl.eval(x);
                let mut found = 4.0 * bound;
                for step in 1..=256 {
                    let rad = bound * f64::from(step) / 64.0;
                    let (mut neg, mut pos) = (!outside(x), outside(x));
                    for j in 0..64 {
                        let (sn, cs) =
                            alice_det_math::sin_cos64(std::f64::consts::TAU * f64::from(j) / 64.0);
                        let o = outside(x + (u * cs + v * sn) * rad);
                        neg |= !o;
                        pos |= o;
                    }
                    if neg && pos {
                        found = rad;
                        break;
                    }
                }
                out[1].0 += 1;
                out[1].1 = out[1].1.max(found);
            }
        }
        out
    }

    /// One certified reading of the outline is taken, wherever it stands in the list; none or both is no record. Two
    /// records on one reading of the outline (a chain's two associations) are not two readings: the first is taken, and
    /// whether they are one function is checked after.
    #[test]
    fn a_reading_is_taken_only_when_it_alone_certifies() {
        let rec = |combine, outline| PlaneRecord {
            planes: Vec::new(),
            combine,
            rims: Vec::new(),
            rim_combine: vec![RimSide::Planes(outline)],
        };
        let both = || {
            [Combine::Max2, Combine::Min2]
                .map(|o| rec(Combine::One, o))
                .to_vec()
        };
        for want in [Combine::Max2, Combine::Min2] {
            let got = only_reading(both(), |r| r.rim_combine == [RimSide::Planes(want)]);
            assert_eq!(
                got.map_err(Unmade::why).map(|r| r.rim_combine),
                Ok(vec![RimSide::Planes(want)])
            );
        }
        let chain = [Combine::MaxMin(0, 1, 2), Combine::MinMax(2, 0, 1)];
        for (certified, want) in [(&chain[..], chain[0]), (&chain[1..], chain[1])] {
            let recs = chain.map(|c| rec(c, Combine::Max2)).to_vec();
            let got = only_reading(recs, |r| certified.contains(&r.combine));
            assert_eq!(got.map_err(Unmade::why).map(|r| r.combine), Ok(want));
        }
        for (all, text) in [(false, "0 of its 2"), (true, "2 of its 2")] {
            match only_reading(both(), |_| all) {
                Err(Unmade::Outline(why)) => {
                    assert!(why.contains(text) && !why.starts_with(REFUSED), "{why}");
                }
                _ => panic!("{text}: no split"),
            }
        }
    }

    /// The random numbers in [0, 1) of the outline corners.
    fn corner_rnd() -> impl FnMut() -> f64 {
        let mut seed = 7u64;
        move || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as f64 / f64::from(1u32 << 31)
        }
    }

    /// The records of `b` with their boxes.
    fn record_boxes<'a>(
        b: &'a Built,
        lo: DVec3,
        hi: DVec3,
        out: &mut Vec<(&'a PlaneRecord, DVec3, DVec3)>,
    ) {
        match b {
            Built::Record(r) => out.push((r, lo, hi)),
            Built::Split(k) => {
                for (i, c) in k.iter().enumerate() {
                    let (clo, chi) = child_box(lo, hi, i);
                    record_boxes(c, clo, chi, out);
                }
            }
            _ => {}
        }
    }

    /// Scenes per inner angle and depth of [`an_outline_corner_is_never_refused_early_and_its_records_keep_the_outline`].
    const CORNER_SCENES: usize = 10;

    /// An outline corner that only just reaches into a cell is not refused with the whole cell, and a record made for
    /// it is the corner and not its complement: on the record's plane a point of the sheet has d_b at most m + pb, and
    /// a point farther than m + pb from the sheet has d_b over 0 (the distances are to the faces, not to the record).
    #[test]
    fn an_outline_corner_is_never_refused_early_and_its_records_keep_the_outline() {
        let (lo, hi) = CORNER_CELL;
        let mut rnd = corner_rnd();
        let (mut on, mut off, mut errors) = (0, 0, 0);
        for ang in [15.0_f64, 25.0, 150.0, 165.0, 195.0, 210.0, 335.0, 345.0] {
            for dig in [1e-8, 1e-6, 1e-4, 1e-3] {
                let mut row = 0;
                for _ in 0..CORNER_SCENES {
                    let (faces, rims) = outline_corner(ang, dig, &mut rnd);
                    let b = build_cell(&faces, &rims, lo, hi, 0);
                    let mut early = Vec::new();
                    early_errors(&b, 0, &mut early);
                    assert!(early.is_empty(), "{ang} deg, {dig:e} in: {early:?}");
                    row += b.stats().errors;
                    let mut recs = Vec::new();
                    record_boxes(&b, lo, hi, &mut recs);
                    for (r, lo, hi) in recs {
                        let t = sheet_band(max_el(hi - lo));
                        if r.rims.is_empty() {
                            continue;
                        }
                        for g in grid(lo, hi) {
                            let x = g - r.planes[0].n * r.planes[0].eval(g);
                            if !(x.cmpge(lo).all() && x.cmple(hi).all()) {
                                continue;
                            }
                            let d = faces
                                .iter()
                                .map(|f| closest_dist(x, f.v[0], f.v[1], f.v[2]))
                                .fold(f64::INFINITY, law_min_f64);
                            let db = r.d_b(x);
                            if d <= position_bound(max_el(hi - lo)) {
                                on += 1;
                                assert!(
                                    db <= t,
                                    "{ang} deg, {dig:e} in: sheet at {x} has d_b {db:e}"
                                );
                            } else if d > t {
                                off += 1;
                                assert!(
                                    db > 0.0,
                                    "{ang} deg, {dig:e} in: {d:e} off the sheet, d_b {db:e}"
                                );
                            }
                        }
                    }
                }
                eprintln!("outline corner {ang} deg, {dig:e} in: {row} finest errors");
                errors += row;
            }
        }
        eprintln!(
            "outline corners: {errors} finest errors, {on} points on the sheet, {off} off it"
        );
        assert!(on > 1000 && off > 1000, "{on} on, {off} off");
    }

    /// A name, three segments (p, q, outward normal) in (u, v), and the closed form of the combine.
    pub type Profile = (
        &'static str,
        [((f64, f64), (f64, f64), (f64, f64)); 3],
        fn(f64, f64) -> f64,
    );

    /// The step and straddle profiles (height `H` at the corner b), in the coordinates (u, v) of a plane:
    /// a: v = 0 for u < 0 (solid below), b: u = 0 for v in [0, H] (solid towards u > 0), and c from (0, H) out to
    /// u = 1: v = H (the step, c parallel to a) or v = H + 2u (the straddle: c's line crosses a's at u = -H / 2,
    /// inside the cell, outside the region). Each: (segments (p, q, outward normal), the closed form by hand of the
    /// combine, which is min(v, max(-u, c(u, v))): a-b is concave, b-c convex, a and c do not meet in the region).
    pub fn chain_profiles() -> [Profile; 2] {
        const H: f64 = 0.1;
        const R5: f64 = 2.236_067_977_499_79;
        [
            (
                "step",
                [
                    ((-1.0, 0.0), (0.0, 0.0), (0.0, 1.0)),
                    ((0.0, 0.0), (0.0, H), (-1.0, 0.0)),
                    ((0.0, H), (1.0, H), (0.0, 1.0)),
                ],
                |u, v| v.min((-u).max(v - H)),
            ),
            (
                "straddle",
                [
                    ((-1.0, 0.0), (0.0, 0.0), (0.0, 1.0)),
                    ((0.0, 0.0), (0.0, H), (-1.0, 0.0)),
                    ((0.0, H), (1.0, H + 2.0), (-2.0 / R5, 1.0 / R5)),
                ],
                |u, v| v.min((-u).max((v - H - 2.0 * u) / R5)),
            ),
        ]
    }

    /// The Euclidean distance from `(u, v)` to the convex polygon `pc` (0 inside it), from its edges.
    pub fn polygon_distance(pc: &[(f64, f64)], u: f64, v: f64) -> f64 {
        let n = pc.len();
        let mut inside_l = true;
        let mut inside_r = true;
        let mut best = f64::INFINITY;
        for k in 0..n {
            let a = glam::DVec2::new(pc[k].0, pc[k].1);
            let e = glam::DVec2::new(pc[(k + 1) % n].0, pc[(k + 1) % n].1) - a;
            let x = glam::DVec2::new(u, v) - a;
            let cr = e.perp_dot(x);
            inside_l &= cr >= 0.0;
            inside_r &= cr <= 0.0;
            let t = (x.dot(e) / e.length_squared()).clamp(0.0, 1.0);
            best = best.min((x - e * t).length());
        }
        if inside_l || inside_r {
            0.0
        } else {
            best
        }
    }

    /// The two faces of the quad a b c d, wound so their normal points along `want`.
    pub fn quad_to(a: DVec3, b: DVec3, c: DVec3, d: DVec3, want: DVec3) -> [Face; 2] {
        let f = quad(a, b, c, d);
        if f[0].n.dot(want) > 0.0 {
            f
        } else {
            quad(a, d, c, b)
        }
    }

    /// The grid of 5 x 5 x 5 points inside the box.
    pub fn grid(lo: DVec3, hi: DVec3) -> Vec<DVec3> {
        let mut v = Vec::new();
        for i in 0..5 {
            for j in 0..5 {
                for k in 0..5 {
                    let f = |n: i32| (f64::from(n) + 0.5) / 5.0;
                    v.push(lo + (hi - lo) * DVec3::new(f(i), f(j), f(k)));
                }
            }
        }
        v
    }

    // oracle: a step and a straddle outline (closed forms by hand in chain_profiles) and their complements (s negated:
    // max(-v, min(u, -c))), as surface planes (the profile in x-z extruded along y) and as rim outlines (the profile
    // in x-y bounding a flat sheet z = 0). The cell holds both corners and, for the straddle, the point where c's line
    // crosses a's; a and c have no shared edge in either. Each builds one record at depth 0 with no error (for the
    // step both readings of the chain certify and are one function), the straddle's combine is MinMax (MaxMin for the
    // complement), and its s (surface) or d_b (outline) on a grid of the cell is the closed form within the
    // quantisation bound. Whole-set convexity refuses a-c in all of them; without the chain inference the
    // cells split
    /// The outline half compares `d_b` with the Euclidean distance to the sheet outside the outline: `d_b` rounds every
    /// convex corner, so at (-0.08, 0.13) on the step it is hypot(0.08, 0.03) = 0.0854, where the chain's sharp combine
    /// gave 0.08 (the expected value before the corners were rounded).
    #[test]
    fn steps_and_straddles_combine_by_their_chain_of_edges() {
        let (lo, hi) = (DVec3::new(-0.1, -0.1, -0.05), DVec3::new(0.1, 0.1, 0.15));
        let (lo_r, hi_r) = (DVec3::new(-0.1, -0.05, -0.1), DVec3::new(0.1, 0.15, 0.1));
        let mut failed: Vec<String> = Vec::new();
        let mut run = 0usize;
        for (name, segs, form) in chain_profiles() {
            for flip in [false, true] {
                run += 1;
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let sign = if flip { -1.0 } else { 1.0 };
                    // surface: (u, v) = (x, z), extruded along y
                    let faces: Vec<Face> = segs
                        .iter()
                        .flat_map(|&((pu, pv), (qu, qv), (nu, nv))| {
                            quad_to(
                                DVec3::new(pu, -1.0, pv),
                                DVec3::new(qu, -1.0, qv),
                                DVec3::new(qu, 1.0, qv),
                                DVec3::new(pu, 1.0, pv),
                                DVec3::new(nu, 0.0, nv) * sign,
                            )
                        })
                        .collect();
                    let b = build_cell(&faces, &[], lo, hi, 0);
                    let st = b.stats();
                    eprintln!("chain {name} surface flip {flip}: {st:?}");
                    assert!(
                        st.errors == 0 && st.depth == 0,
                        "{name} surface flip {flip}: {st:?}"
                    );
                    let r = rec_of(&b);
                    // the step's two readings (from a's end and from c's) are one function: only the straddle fixes the label
                    if name == "straddle" {
                        if flip {
                            assert!(
                                matches!(r.combine, Combine::MaxMin(..)),
                                "{name}: {:?}",
                                r.combine
                            );
                        } else {
                            assert!(
                                matches!(r.combine, Combine::MinMax(..)),
                                "{name}: {:?}",
                                r.combine
                            );
                        }
                    }
                    for x in grid(lo, hi) {
                        let want = sign * form(x.x, x.z);
                        assert!(
                            (r.s(x) - want).abs() <= QB,
                            "{name} surface flip {flip}: s({x}) = {} want {want}",
                            r.s(x)
                        );
                    }
                    // outline: (u, v) = (x, y), the sheet z = 0 on the side opposite the outward normal
                    let rims: Vec<RimSeg> = segs
                        .iter()
                        .map(|&((pu, pv), (qu, qv), (nu, nv))| {
                            let (a, b) = (DVec3::new(pu, pv, 0.0), DVec3::new(qu, qv, 0.0));
                            RimSeg {
                                a,
                                b,
                                n: DVec3::Z,
                                inner: 0.5 * (a + b) - DVec3::new(nu, nv, 0.0) * (0.5 * sign),
                            }
                        })
                        .collect();
                    // the sheet: the side of the outline opposite the outward normal, as two convex pieces (the part
                    // beside a, the part beside c), out to u in [-1, 1], v in [-1, 3]
                    let end = segs[2].1;
                    let pieces: [Vec<(f64, f64)>; 2] = if flip {
                        [
                            vec![(-1.0, 0.0), (0.0, 0.0), (0.0, 3.0), (-1.0, 3.0)],
                            vec![(0.0, 0.1), end, (1.0, 3.0), (0.0, 3.0)],
                        ]
                    } else {
                        [
                            vec![(-1.0, -1.0), (0.0, -1.0), (0.0, 0.0), (-1.0, 0.0)],
                            vec![(0.0, -1.0), (1.0, -1.0), end, (0.0, 0.1)],
                        ]
                    };
                    let sheet: Vec<Face> = pieces
                        .iter()
                        .flat_map(|pc| {
                            let v = |k: usize| DVec3::new(pc[k].0, pc[k].1, 0.0);
                            quad_to(v(0), v(1), v(2), v(3), DVec3::Z)
                        })
                        .collect();
                    let b = build_cell(&sheet, &rims, lo_r, hi_r, 0);
                    let st = b.stats();
                    eprintln!("chain {name} outline flip {flip}: {st:?}");
                    assert!(
                        st.errors == 0 && st.depth == 0,
                        "{name} outline flip {flip}: {st:?}"
                    );
                    let r = rec_of(&b);
                    let cb = r.rim_combine_of(0);
                    if name == "straddle" {
                        if flip {
                            assert!(matches!(cb, Some(Combine::MaxMin(..))), "{name}: {cb:?}");
                        } else {
                            assert!(matches!(cb, Some(Combine::MinMax(..))), "{name}: {cb:?}");
                        }
                    }
                    // oracle: on and inside the outline the chain's combine; outside it the Euclidean distance to the
                    // sheet (the convex pieces above), as d_b rounds every convex corner
                    for x in grid(lo_r, hi_r) {
                        let sharp = sign * form(x.x, x.y);
                        let want = if sharp > 0.0 {
                            pieces
                                .iter()
                                .map(|pc| polygon_distance(pc, x.x, x.y))
                                .fold(f64::INFINITY, f64::min)
                        } else {
                            sharp
                        };
                        assert!(
                            (r.d_b(x) - want).abs() <= QB,
                            "{name} outline flip {flip}: d_b({x}) = {} want {want}",
                            r.d_b(x)
                        );
                    }
                }));
                if let Err(e) = res {
                    let why = e
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| e.downcast_ref::<&str>().map(|t| (*t).to_string()))
                        .unwrap_or_default();
                    failed.push(format!("{name} flip {flip}: {why}"));
                }
            }
        }
        assert!(run > 0, "no variant ran");
        assert!(
            failed.is_empty(),
            "{} of {run} variants failed: {failed:#?}",
            failed.len()
        );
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

    /// The error leaves of a built tree with their boxes (children in x-major order, as [`Built::Split`]).
    fn error_leaves(b: &Built, lo: DVec3, hi: DVec3, out: &mut Vec<(String, DVec3, DVec3)>) {
        match b {
            Built::Split(ch) => {
                let m = 0.5 * (lo + hi);
                for (i, c) in ch.iter().enumerate() {
                    let pick = |bit: usize, l: f64, mid: f64, h: f64| {
                        if i & bit == 0 {
                            (l, mid)
                        } else {
                            (mid, h)
                        }
                    };
                    let (x0, x1) = pick(4, lo.x, m.x, hi.x);
                    let (y0, y1) = pick(2, lo.y, m.y, hi.y);
                    let (z0, z1) = pick(1, lo.z, m.z, hi.z);
                    error_leaves(c, DVec3::new(x0, y0, z0), DVec3::new(x1, y1, z1), out);
                }
            }
            Built::Error(e) => out.push((e.clone(), lo, hi)),
            _ => {}
        }
    }

    // an apex of 4 sharp creases (a square pyramid's tip, off the split grid): grouping reads the margin m(h), which
    // shrinks with the cell as the faces' spread near the tip does (deviation ~ h * angle), so the 4 faces never merge
    // and the tip's cell ends at D_MAX with 4 planes, more than a record holds (MAX_PLANES 3). That leaf is the named
    // refusal "apex: 4 planes" (a record for >= 4 independent planes is step-table row 5, not built yet); every other
    // leaf on the faces is a record
    #[test]
    fn a_four_crease_apex_is_refused_at_the_tip() {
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
        let (lo, hi) = (DVec3::splat(-0.05), DVec3::splat(0.05));
        let b = build_cell(&faces, &[], lo, hi, 0);
        let st = b.stats();
        let mut errs = Vec::new();
        error_leaves(&b, lo, hi, &mut errs);
        let apex = errs
            .iter()
            .filter(|(e, _, _)| e == "apex: 4 planes")
            .count();
        eprintln!(
            "four crease apex: {st:?}, error leaves {}, named apex refusals {apex}",
            errs.len()
        );
        assert!(st.records > 0 && st.depth == D_MAX, "{st:?}");
        assert_eq!(errs.len(), 1, "{errs:?}");
        let (e, elo, ehi) = &errs[0];
        assert_eq!(e, "apex: 4 planes");
        assert!(
            t.cmpge(*elo).all() && t.cmple(*ehi).all(),
            "the refused leaf {elo:?}..{ehi:?} holds the tip"
        );
    }

    /// A square layer z = `z` over [-1, 2]^2, facing +z (`up`) or -z.
    // oracle by hand: the chain path with the missing edge 2 (planes 0 and 1 share no edge) has b = 2 and
    // (a, c) = (0, 1); e[1] is the pair (0, 2) = a-b, e[0] the pair (1, 2) = b-c, so concave a-b and convex b-c give
    // min(p0, max(p2, p1)), built as MinMax(0, 2, 1) and stored as MinMax(0, 1, 2); the other two chains and the
    // 3-edge path are already ascending
    #[test]
    fn the_chain_with_the_missing_edge_2_is_stored_ascending() {
        let e = [Some(true), Some(false), None];
        assert_eq!(
            three_from_edges_any_order(e),
            Some(Combine::MinMax(0, 2, 1))
        );
        assert_eq!(three_from_edges(e), Some(Combine::MinMax(0, 1, 2)));
        let e = [Some(false), Some(true), None];
        assert_eq!(three_from_edges(e), Some(Combine::MaxMin(0, 1, 2)));
        for e in [
            [None, Some(true), Some(false)],
            [Some(true), None, Some(false)],
        ] {
            assert_eq!(three_from_edges(e), three_from_edges_any_order(e), "{e:?}");
        }
        for e in [
            [Some(true), Some(false), Some(false)],
            [Some(false), Some(true), Some(true)],
        ] {
            assert_eq!(three_from_edges(e), three_from_edges_any_order(e), "{e:?}");
        }
    }

    pub fn layer(z: f64, up: bool) -> Vec<Face> {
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
    }

    /// The cell the stacked layers are built in.
    pub const LAYER_CELL: (DVec3, DVec3) =
        (DVec3::new(0.0, 0.0, -0.05), DVec3::new(0.1, 0.1, 0.05));

    // two layers facing the same way 0.02 apart separate into different children once the cell is smaller than the gap
    // (0 errors)
    #[test]
    fn layers_facing_the_same_way_split_apart() {
        let (lo, hi) = LAYER_CELL;
        let mut same = layer(0.0, true);
        same.extend(layer(-0.02, true));
        let st = build_cell(&same, &[], lo, hi, 0).stats();
        eprintln!("same-facing layers: {st:?}");
        assert!(st.errors == 0 && st.depth >= 2, "{st:?}");
    }

    // oracle by hand: back-to-back layers are max of 2 planes (a slab), s = max(z, -z - 0.02): 0 on both layers,
    // -0.01 midway
    #[test]
    fn back_to_back_layers_are_a_slab_of_two_planes() {
        let (lo, hi) = LAYER_CELL;
        let mut slab = layer(0.0, true);
        slab.extend(layer(-0.02, false));
        let b = build_cell(&slab, &[], lo, hi, 0);
        eprintln!("slab: {:?}", b.stats());
        let r = rec_of(&b);
        assert_eq!(r.combine, Combine::Max2);
        assert!(
            r.s(DVec3::new(0.05, 0.05, 0.0)).abs() <= QB
                && r.s(DVec3::new(0.05, 0.05, -0.02)).abs() <= QB
        );
        assert!((r.s(DVec3::new(0.05, 0.05, -0.01)) + 0.01).abs() <= QB);
    }

    // a sheet crossing itself (an X of two planes, z = 0.003 facing +z and y = 0.004 facing +y, through the whole box,
    // crossing off the split grid): 4 half-sheets share the line, so the cell is refused as a crossing at the depth it
    // is first seen, never split to D_MAX (before this rule it split to depth 6 and failed there with no single side)
    #[test]
    fn a_self_crossing_is_refused_as_a_crossing() {
        let (lo, hi) = LAYER_CELL;
        let x = x_of(0.004, 0.003);
        assert!(x[2].n.y > 0.99, "the second plane's normal is +y");
        let (b, _, jc) = build_cell_census(&x, &[], lo, hi, 0, D_MAX);
        let st = b.stats();
        let mut why = Vec::new();
        errors_of(&b, &mut why);
        eprintln!("self-crossing X: {st:?}, {jc:?}, {why:?}");
        assert!(st.errors > 0 && jc.crossings == st.errors, "{st:?} {jc:?}");
        assert!(why.iter().all(|w| w.starts_with(CROSSING)), "{why:?}");
    }

    // oracle: exact rational arithmetic outside the crate (Python fractions, the vertices of the region listed by
    // hand-written enumeration). On the unit box with the near ordering's two cuts -0.8x + 0.6y >= 0.4 and
    // -0.8y + 0.6z >= 0.05 (the gaps themselves: the region where the ordering holds), p_i - p_j =
    // 0.8x - 0.6z + 0.6 is 0 at every corner and edge-cut vertex of the region, and 1/60 at the line-face vertex
    // (1/64, 11/16, 1) (the other line-face vertex (0, 2/3, 35/36) also gives 0): B = 1/60 > m only through the line
    // where the two cut planes meet the face z = 1
    #[test]
    fn the_pick_distance_reaches_a_line_face_vertex() {
        // the unit box: m = min(EPS_SEAM / 4, 5.5e-3) = 2.5e-3
        let m = margin(1.0);
        assert_eq!(m, EPS_SEAM / 4.0);
        let gaps = [
            (DVec3::new(-0.8, 0.6, 0.0), 0.4),
            (DVec3::new(0.0, -0.8, 0.6), 0.05),
        ];
        let pi = Plane {
            n: DVec3::new(0.8, 0.0, -0.6),
            d: -0.6,
        };
        let pj = Plane {
            n: DVec3::ZERO,
            d: 0.0,
        };
        let b = pick_distance(&pi, &pj, &gaps, DVec3::ZERO, DVec3::ONE)
            .expect("the region is not empty");
        eprintln!("pick distance at the line-face vertex: {b:e}");
        assert!((b - 1.0 / 60.0).abs() <= 1e-12 && b > m, "{b:e}");
    }

    // the decision at the boundary: m itself is refused (within R_PICK of m), a distance 2 R_PICK below m is the same
    // function; at the constant cap and at a small cell's m(h) alike
    #[test]
    fn a_pick_distance_at_the_margin_is_refused() {
        for m in [EPS_SEAM / 4.0, margin(0.01)] {
            assert!(!within_margin(m, m, R_PICK));
            assert!(!within_margin(m - 0.5 * R_PICK, m, R_PICK));
            assert!(within_margin(m - 2.0 * R_PICK, m, R_PICK));
            assert!(within_margin(0.0, m, R_PICK));
        }
    }

    // oracle (closed form): r_pick = R_PICK while the box's largest coordinate magnitude is below 8, and
    // R_PICK x (size / 8) above it. A unit box and a box reaching -7.5 keep 1e-9; a box at x in 800..800.25 (a part in mm)
    // gets 1e-9 x 800.25 / 8 = 1.0003125e-7, and one reaching z = -1600 gets 2e-7 (the sign does not lower it)
    #[test]
    fn the_pick_rounding_bound_grows_with_the_box_coordinates() {
        assert_eq!(r_pick(DVec3::ZERO, DVec3::ONE), R_PICK);
        assert_eq!(r_pick(DVec3::splat(-7.5), DVec3::splat(-7.25)), R_PICK);
        let far = r_pick(DVec3::new(800.0, 0.0, 0.0), DVec3::new(800.25, 0.25, 0.25));
        assert!((far - 1.000_312_5e-7).abs() < 1e-20, "{far:e}");
        let neg = r_pick(
            DVec3::new(0.0, 0.0, -1600.0),
            DVec3::new(0.25, 0.25, -1599.75),
        );
        assert!((neg - 2e-7).abs() < 1e-20, "{neg:e}");
    }

    // the X at offsets of its crossing line (y0, z0) against the split grid of LAYER_CELL (walls at multiples of
    // 0.1 / 2^k in y and at -0.05 + 0.1 j / 2^k in z): the original, just past a depth-5 wall, a depth-5 cell centre,
    // and three off-grid places. Each must be refused as a crossing (every error leaf, at least one), never split to
    // D_MAX; each prints its depth, its error count and the refused count, and the number of offsets run is asserted
    #[test]
    fn a_self_crossing_is_refused_at_every_offset_against_the_grid() {
        let (lo, hi) = LAYER_CELL;
        let offsets = [
            ("original", 0.004, 0.003),
            ("just past a wall", 0.00625 + 1e-5, 0.003),
            ("a depth-5 cell centre", 0.004_687_5, 0.001_562_5),
            ("off grid 1", 0.0507, -0.0213),
            ("off grid 2", 0.0371, 0.0123),
            ("near the far walls", 0.0991, 0.0449),
        ];
        let mut failed = Vec::new();
        let mut run = 0;
        for (name, y0, z0) in offsets {
            let x = x_of(y0, z0);
            let (b, nc, jc) = build_cell_census(&x, &[], lo, hi, 0, D_MAX);
            let st = b.stats();
            let [seen, empty, resolved, refused] = nc.as_array();
            eprintln!(
                "X {name} (y {y0}, z {z0}): {st:?}, {jc:?}, near orderings seen {seen} empty {empty} resolved {resolved} refused {refused}"
            );
            run += 1;
            let mut why = Vec::new();
            errors_of(&b, &mut why);
            if st.errors == 0
                || jc.crossings != st.errors
                || !why.iter().all(|w| w.starts_with(CROSSING))
            {
                failed.push(format!("{name}: {st:?} {jc:?} {why:?}"));
            }
        }
        assert_eq!(run, offsets.len(), "offsets run");
        assert!(
            failed.is_empty(),
            "{} of {run} offsets not refused as a crossing: {failed:#?}",
            failed.len()
        );
    }

    /// A box edge whose two sides are quads of two triangles each, a little twisted, is one edge and no contact. Two
    /// triangles that share one vertex only pass each other's plane by the rounding of that vertex; the line of their
    /// planes runs beside the edge (here up to 4 bands of the finest cell), where no face is. Over 45 to 135 degrees
    /// and random tilts, no cell on the edge is refused as a contact.
    #[test]
    fn a_twisted_box_edge_is_not_refused_as_a_crossing() {
        let mut seed = 11u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as f64 / f64::from(1u32 << 31)
        };
        let (mut cells, mut refused) = (0, Vec::new());
        for deg in [45.0_f64, 90.0, 135.0] {
            for h in [0.25, 0.5] {
                let h_min = h / f64::from(1u32 << D_MAX);
                for _ in 0..200 {
                    let x = DVec3::new(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).normalize();
                    let y = x.cross(DVec3::new(rnd(), rnd(), rnd() + 0.1)).normalize();
                    let z = x.cross(y);
                    let (s, c) = alice_det_math::sin_cos64(deg.to_radians());
                    let at = DVec3::new(rnd(), rnd(), rnd()) * 40.0;
                    let mut lift = || (8.0 * rnd() - 4.0) * edge_band(h_min);
                    let (la, lb) = (lift(), lift());
                    // the edge p0-p1, the far sides p2-p3 (lifted at p3) and p4-p5 (lifted at p4)
                    let (p0, p1) = (at, at + x * 26.0);
                    let (p2, p3) = (p0 + y * 2.9, p1 + y * 2.9 + z * la);
                    let g = y * c + z * s;
                    let m = z * c - y * s;
                    let (p4, p5) = (p0 + g * 2.1 - m * lb, p1 + g * 2.1);
                    let faces = [
                        Face::new(p2, p0, p1),
                        Face::new(p2, p1, p3),
                        Face::new(p5, p1, p0),
                        Face::new(p5, p0, p4),
                    ];
                    for k in 1..24 {
                        let c = p0 + x * (f64::from(k) + rnd()) + (y * rnd() + g * rnd()) * 0.2 * h;
                        let (lo, hi) = (c - DVec3::splat(0.5 * h), c + DVec3::splat(0.5 * h));
                        cells += 1;
                        if let Some(c) = unsplittable_contact(&faces, lo, hi, h_min) {
                            refused.push((deg, h, k, c));
                        }
                    }
                }
            }
        }
        assert!(
            refused.is_empty(),
            "{} of {cells} cells on a plain edge are refused, first {:?}",
            refused.len(),
            &refused[..refused.len().min(6)]
        );
    }

    /// A fold whose one side has a mesh edge beside the crease, `d` radii away, is a fold: on that edge the other side
    /// is still within the radius at a shallow angle, and the count there is 3. It is no contact and builds as records.
    #[test]
    fn a_mesh_edge_beside_a_crease_is_no_contact() {
        let (lo, hi) = TOOTH_CELL;
        let r = edge_band(max_el(hi - lo) / 64.0);
        let (mut refused, mut bad) = (Vec::new(), Vec::new());
        for deg in [3.0_f64, 5.0, 10.0, 20.0, 45.0] {
            for k in [1.2, 1.5, 3.0, 8.0] {
                let (s, c) = alice_det_math::sin_cos64(deg.to_radians());
                let at = |x: f64, y: f64| DVec3::new(x, y, 0.0);
                let mut f =
                    quad(at(-1.0, 0.0), at(2.0, 0.0), at(2.0, k * r), at(-1.0, k * r)).to_vec();
                f.extend(quad(
                    at(-1.0, k * r),
                    at(2.0, k * r),
                    at(2.0, 2.0),
                    at(-1.0, 2.0),
                ));
                f.extend(quad(
                    DVec3::new(-1.0, -2.0 * c, 2.0 * s),
                    DVec3::new(2.0, -2.0 * c, 2.0 * s),
                    at(2.0, 0.0),
                    at(-1.0, 0.0),
                ));
                // the same folded back over the strip: the two sides `deg` apart
                let back = quad(
                    at(-1.0, 0.0),
                    at(2.0, 0.0),
                    DVec3::new(2.0, 2.0 * c, 2.0 * s),
                    DVec3::new(-1.0, 2.0 * c, 2.0 * s),
                );
                let mut g = f[..4].to_vec();
                g.extend(back.iter().map(|t| Face::new(t.v[0], t.v[2], t.v[1])));
                if let Some(k3) = contact_of(&g, lo, hi) {
                    refused.push((deg, k, k3));
                }
                for (what, fs) in [("open", &f[..]), ("back", &g[..])] {
                    let st = build_cell_census(fs, &[], lo, hi, 0, D_MAX).0.stats();
                    if st.errors > 0 || st.records == 0 {
                        bad.push((what, deg, k, st));
                    }
                }
            }
        }
        assert!(
            refused.is_empty(),
            "{} of 20 refused: {refused:?}",
            refused.len()
        );
        assert!(bad.is_empty(), "{bad:?}");
    }

    /// Three sheets that end round one line, their rims 1.4 T apart, do not meet: on the line itself the circle of
    /// radius T cuts all three, but no sheet is there. A mesh edge outside the cell that points along the line makes it
    /// a candidate. With the rims on the line it is a contact.
    #[test]
    fn sheets_that_end_round_a_line_are_no_contact_on_it() {
        let (lo, hi) = TOOTH_CELL;
        let r = edge_band(max_el(hi - lo) / 64.0);
        for (gap, want) in [(0.8 * r, None), (0.0, Some(3))] {
            let mut f = vec![Face::new(
                DVec3::new(hi.x + 0.2 * r, 0.0, 0.0),
                DVec3::new(0.5, 0.0, 0.0),
                DVec3::new(0.5, 1.0, 0.0),
            )];
            for deg in [90.0_f64, 210.0, 330.0] {
                let (s, c) = alice_det_math::sin_cos64(deg.to_radians());
                let at = |x: f64, d: f64| DVec3::new(x, c * d, s * d);
                f.extend(quad(
                    at(-1.0, gap),
                    at(2.0, gap),
                    at(2.0, 2.0),
                    at(-1.0, 2.0),
                ));
            }
            assert_eq!(contact_of(&f, lo, hi), want, "rims {gap:e} off the line");
        }
    }

    /// A T whose stem is two layers at 0.3 of the least angle: the two are one arm, so it is a junction of 3. At 3
    /// times the least angle they are two arms.
    #[test]
    fn two_layers_under_the_least_angle_are_one_arm() {
        let (lo, hi) = TOOTH_CELL;
        let h_min = max_el(hi - lo) / 64.0;
        let sin_min = sin_theta_min(edge_band(h_min), h_min);
        for (k, want) in [(0.3, 3), (3.0, 4)] {
            let side = |y: f64, z: f64| {
                let at = |x: f64, t: f64| DVec3::new(x, y * t, z * t);
                quad(at(-1.0, 0.0), at(2.0, 0.0), at(2.0, 1.0), at(-1.0, 1.0))
            };
            let f = [
                side(2.0, 0.0),
                side(-2.0, 0.0),
                side(0.0, 2.0),
                side(2.0 * k * sin_min, 2.0),
            ]
            .concat();
            assert_eq!(contact_of(&f, lo, hi), Some(want), "{k} of the least angle");
        }
    }

    /// An X whose two sheets are quads with their diagonals across the line inside the cell: the faces on the line
    /// change there, and the contact is still refused.
    #[test]
    fn a_crossing_whose_diagonals_meet_its_line_in_the_cell_is_refused() {
        let (lo, hi) = TOOTH_CELL;
        for (a, b) in [(0.03, 0.07), (0.05, 0.05), (0.02, 0.051)] {
            let mut f = quad(
                DVec3::new(a - 1.0, -1.0, 0.0),
                DVec3::new(a + 1.0, -1.0, 0.0),
                DVec3::new(a + 1.0, 1.0, 0.0),
                DVec3::new(a - 1.0, 1.0, 0.0),
            )
            .to_vec();
            f.extend(quad(
                DVec3::new(b - 1.0, 0.0, -1.0),
                DVec3::new(b - 1.0, 0.0, 1.0),
                DVec3::new(b + 1.0, 0.0, 1.0),
                DVec3::new(b + 1.0, 0.0, -1.0),
            ));
            assert_eq!(contact_of(&f, lo, hi), Some(4), "diagonals at {a} and {b}");
        }
    }

    /// The reason prefix of a refused crossing.
    const CROSSING: &str = "refused: crossing: 4 half-sheets, this builder has no record for it";
    /// The reason prefix of a refused junction of 3 half-sheets.
    const JUNCTION3: &str = "refused: junction: 3 half-sheets, this builder has no record for it";

    /// The X of `a_self_crossing_is_refused_as_a_crossing` with its line at (y0, z0): the floor z = z0 facing +z
    /// and the wall y = y0 facing +y, both through the whole cell.
    fn x_of(y0: f64, z0: f64) -> Vec<Face> {
        let mut x = layer(z0, true);
        x.extend(quad(
            DVec3::new(-1.0, y0, -1.0),
            DVec3::new(-1.0, y0, 2.0),
            DVec3::new(2.0, y0, 2.0),
            DVec3::new(2.0, y0, -1.0),
        ));
        x
    }

    /// The groups of the polygons of `faces` in the box, as the build makes them.
    fn groups_in(faces: &[Face], lo: DVec3, hi: DVec3) -> Vec<Group> {
        group(cell_polys(faces, lo, hi), lo, hi)
    }

    /// The half-sheets of the contact no split of the box separates, the box the root of a build.
    fn contact_of(faces: &[Face], lo: DVec3, hi: DVec3) -> Option<usize> {
        unsplittable_contact(faces, lo, hi, max_el(hi - lo) / 64.0).map(|(k, _)| k)
    }

    /// Each record leaf of `b` (cell `lo`..`hi`) re-certified on its own box from `faces`: (records, failures).
    fn recertify(b: &Built, faces: &[Face], lo: DVec3, hi: DVec3, out: &mut (usize, Vec<String>)) {
        match b {
            Built::Split(kids) => {
                for (k, kid) in kids.iter().enumerate() {
                    let (clo, chi) = child_box(lo, hi, k);
                    recertify(kid, faces, clo, chi, out);
                }
            }
            Built::Record(r) => {
                out.0 += 1;
                let facets: Vec<Vec<Vec<DVec3>>> = groups_in(faces, lo, hi)
                    .into_iter()
                    .map(|g| g.polys)
                    .collect();
                if facets.len() != r.planes.len() {
                    out.1.push(format!(
                        "{lo:?}: {} groups, {} planes",
                        facets.len(),
                        r.planes.len()
                    ));
                } else if let Err(e) = certify(r, &facets, faces, lo, hi) {
                    out.1.push(format!("{lo:?}: {e}"));
                }
            }
            _ => {}
        }
    }

    // the X triangulated along its line (each sheet as two quads that meet on the line, so every facet is on one side
    // and touches the line with an edge): refused as a crossing, with the depth and count printed
    #[test]
    fn a_self_crossing_triangulated_along_its_line_is_refused() {
        let (lo, hi) = LAYER_CELL;
        let (y0, z0) = (0.0371, 0.0123);
        let mut x = quad(
            DVec3::new(-1.0, -1.0, z0),
            DVec3::new(2.0, -1.0, z0),
            DVec3::new(2.0, y0, z0),
            DVec3::new(-1.0, y0, z0),
        )
        .to_vec();
        x.extend(quad(
            DVec3::new(-1.0, y0, z0),
            DVec3::new(2.0, y0, z0),
            DVec3::new(2.0, 2.0, z0),
            DVec3::new(-1.0, 2.0, z0),
        ));
        for (za, zb) in [(-1.0, z0), (z0, 2.0)] {
            x.extend(quad(
                DVec3::new(-1.0, y0, za),
                DVec3::new(-1.0, y0, zb),
                DVec3::new(2.0, y0, zb),
                DVec3::new(2.0, y0, za),
            ));
        }
        assert!(x.iter().take(4).all(|f| f.n.z > 0.99) && x.iter().skip(4).all(|f| f.n.y > 0.99));
        let (b, _, jc) = build_cell_census(&x, &[], lo, hi, 0, D_MAX);
        let st = b.stats();
        let mut why = Vec::new();
        errors_of(&b, &mut why);
        eprintln!("X triangulated along its line: {st:?}, {jc:?}, {why:?}");
        assert!(st.errors > 0 && jc.crossings == st.errors, "{st:?} {jc:?}");
        assert!(why.iter().all(|w| w.starts_with(CROSSING)), "{why:?}");
    }

    // the T: the floor z = 0.003 across the cell and a wall y = 0.004 (+y) rising from the floor only: three
    // half-sheets on the line (the floor on both sides of the wall, the wall above it), refused as a junction of 3
    // (before this rule it split to D_MAX and failed there with no single side: 64 error leaves at depth 6)
    #[test]
    fn a_t_junction_is_refused_as_a_junction_of_three() {
        let (lo, hi) = LAYER_CELL;
        let mut t = layer(0.003, true);
        t.extend(quad(
            DVec3::new(-1.0, 0.004, 0.003),
            DVec3::new(-1.0, 0.004, 2.0),
            DVec3::new(2.0, 0.004, 2.0),
            DVec3::new(2.0, 0.004, 0.003),
        ));
        assert!(t.last().is_some_and(|f| f.n.y > 0.99), "the wall faces +y");
        let (b, _, jc) = build_cell_census(&t, &[], lo, hi, 0, D_MAX);
        let st = b.stats();
        let mut why = Vec::new();
        errors_of(&b, &mut why);
        eprintln!("T: {st:?}, {jc:?}, {why:?}");
        assert!(
            st.errors > 0 && jc.junctions_k3 == st.errors && jc.crossings == 0,
            "{st:?} {jc:?}"
        );
        assert!(why.iter().all(|w| w.starts_with(JUNCTION3)), "{why:?}");
    }

    /// The cell of the single-cell teeth: h = 0.1, its edge line along x through the middle.
    const TOOTH_CELL: (DVec3, DVec3) = (DVec3::new(0.0, -0.05, -0.05), DVec3::new(0.1, 0.05, 0.05));

    /// The floor z = 0 (+z) and a wall on it from (x0, 0, gap) to (x1, 0, 2), facing +y.
    fn slot(x0: f64, x1: f64, gap: f64) -> Vec<Face> {
        let mut f = layer(0.0, true);
        f.extend(quad_to(
            DVec3::new(x0, 0.0, gap),
            DVec3::new(x1, 0.0, gap),
            DVec3::new(x1, 0.0, 2.0),
            DVec3::new(x0, 0.0, 2.0),
            DVec3::Y,
        ));
        f
    }

    // the radius is the finest cell's T, 1/64 of this cell's (both margins are linear in h here). A wall whose foot
    // floats half of this cell's T above the floor is separated by a split; at half of the finest T it is a contact of
    // 3, at twice that it is none. The same for a plate: two layers 0.3 and 0.95 of this cell's T apart split
    #[test]
    fn a_contact_is_read_at_the_finest_cells_band() {
        let (lo, hi) = TOOTH_CELL;
        let h = max_el(hi - lo);
        let (t, t_min) = (edge_band(h), edge_band(h / 64.0));
        assert!((t / t_min - 64.0).abs() < 1e-9, "{t:e} {t_min:e}");
        let at = |gap: f64| contact_of(&slot(-1.0, 2.0, gap), lo, hi);
        assert_eq!(at(0.5 * t), None, "gap 0.5 T of this cell");
        assert_eq!(at(2.0 * t_min), None, "gap 2 T of the finest cell");
        assert_eq!(at(0.5 * t_min), Some(3), "gap 0.5 T of the finest cell");
        assert_eq!(at(0.0), Some(3), "no gap");
        for k in [0.3, 0.95] {
            let mut plate = layer(0.0, true);
            plate.extend(layer(-k * t, false));
            assert_eq!(contact_of(&plate, lo, hi), None, "plate {k} T");
        }
    }

    // what a split frees is not refused whole: a wall that ends at 0.3 h or 0.6 h, a line across a corner of the cell
    // (chord 0.3 h), a wall on an arc (radius 0.1, 0.5 and 2 h). A straight wall through the cell is
    #[test]
    fn only_a_contact_from_wall_to_wall_is_refused_early() {
        let (lo, hi) = TOOTH_CELL;
        let h = max_el(hi - lo);
        assert_eq!(contact_of(&slot(-1.0, 2.0, 0.0), lo, hi), Some(3));
        for k in [0.3, 0.6] {
            assert_eq!(
                contact_of(&slot(-1.0, k * h, 0.0), lo, hi),
                None,
                "ends {k} h"
            );
        }
        // the wall across the corner (hi.x, hi.y): x + y = hi.x + hi.y - c, whose chord is c sqrt 2
        let across = |chord: f64| {
            let (c, up) = (chord / 2f64.sqrt(), DVec3::Z);
            let mid = DVec3::new(hi.x - 0.5 * c, hi.y - 0.5 * c, 0.0);
            let u = DVec3::new(1.0, -1.0, 0.0).normalize();
            let mut f = layer(0.0, true);
            f.extend(quad_to(
                mid - u,
                mid + u,
                mid + u + up,
                mid - u + up,
                DVec3::new(1.0, 1.0, 0.0),
            ));
            contact_of(&f, lo, hi)
        };
        assert_eq!(across(0.3 * h), None, "chord 0.3 h");
        assert_eq!(across(0.7 * h), Some(3), "chord 0.7 h");
        for k in [0.1, 0.5, 2.0] {
            assert_eq!(contact_of(&arc_wall(k * h).0, lo, hi), None, "arc {k} h");
        }
    }

    /// The floor z = 0 and a wall standing on an arc of radius `r` tangent to the x axis at the middle of
    /// [`TOOTH_CELL`], in 64 facets over a turn of 1.4 each way; with the points of the arc's polyline.
    fn arc_wall(r: f64) -> (Vec<Face>, Vec<DVec3>) {
        let p: Vec<DVec3> = (-32..=32)
            .map(|i| {
                let (s, c) = alice_det_math::sin_cos64(1.4 * f64::from(i) / 32.0);
                DVec3::new(0.05 + r * s, r * (1.0 - c), 0.0)
            })
            .collect();
        let mut f = layer(0.0, true);
        for w in p.windows(2) {
            let up = DVec3::Z;
            let n = (w[1] - w[0]).cross(up);
            f.extend(quad_to(w[0], w[1], w[1] + up, w[0] + up, n));
        }
        (f, p)
    }

    // two faces that meet at one vertex only, joined into one fan by a third (no contact): the floor spans the line of
    // the x axis through the vertex, the second face leaves the vertex at `phi` to that line, tilted `th` about it.
    // Near the vertex they are close, but no line has 3 arms from wall to wall. The vertex inside the cell, close to a
    // wall, and outside
    #[test]
    fn a_corner_of_a_fan_is_no_contact() {
        let (lo, hi) = TOOTH_CELL;
        let h = max_el(hi - lo);
        let mut n = 0;
        for th in [5.0, 20.0, 35.0, 60.0, 90.0] {
            for phi in [1.0, 3.0, 6.0, 10.0, 20.0, 45.0] {
                for s in [0.98, 0.5, 0.1, -0.02, -0.3] {
                    let v = DVec3::new(s * h, 0.0, 0.0);
                    let (st, ct) = alice_det_math::sin_cos64(f64::to_radians(th));
                    let at = |deg: f64| {
                        let (sa, ca) = alice_det_math::sin_cos64(deg.to_radians());
                        v + 2.0 * DVec3::new(ca, sa * ct, sa * st)
                    };
                    let (a1, a2) = (
                        v + DVec3::new(2.0, -1.6, 0.0),
                        v + DVec3::new(2.0, 1.6, 0.0),
                    );
                    let (b1, b2) = (at(phi), at(phi + 70.0));
                    let fan = [
                        Face::new(v, a1, a2),
                        Face::new(v, b1, b2),
                        Face::new(v, a2, b2),
                    ];
                    assert_eq!(contact_of(&fan, lo, hi), None, "th {th} phi {phi} at {s} h");
                    n += 1;
                }
            }
        }
        assert_eq!(n, 150);
    }

    /// Two sheets meeting on the line through `c` along `u` (any direction): the floor holds `u` and the part of `w`
    /// across it, the other rises at `deg` to it from `gap` above the line, on one side (a T) or both (an X).
    struct Meeting {
        faces: Vec<Face>,
        c: DVec3,
        u: DVec3,
        floor: DVec3,
        wall: DVec3,
        foot: DVec3,
        x: bool,
    }

    impl Meeting {
        /// Distance to the nearer sheet (both reach far past the cell, the wall of a T only from its foot up).
        fn dist(&self, p: DVec3) -> f64 {
            let floor = (p - self.c).dot(self.u.cross(self.floor)).abs();
            let q = p - self.foot;
            let (along, off) = (q.dot(self.wall), q.dot(self.u.cross(self.wall)));
            let wall = if self.x || along >= 0.0 {
                off.abs()
            } else {
                (along * along + off * off).sqrt()
            };
            floor.law_min(wall)
        }
    }

    /// Points of a record's zero set in its cell: a grid of the cell dropped onto each plane, where the record is 0.
    fn zero_points(r: &PlaneRecord, lo: DVec3, hi: DVec3) -> Vec<DVec3> {
        let mut out = Vec::new();
        for pl in &r.planes {
            for k in 0..512u32 {
                let g = DVec3::new(f64::from(k & 7), f64::from((k >> 3) & 7), f64::from(k >> 6));
                let g = lo + (hi - lo) * (g + 0.5) / 8.0;
                let z = g - pl.n * (pl.eval(g) / pl.n.dot(pl.n));
                if z.cmpge(lo).all() && z.cmple(hi).all() && r.s(z).abs() <= 1e-12 {
                    out.push(z);
                }
            }
        }
        out
    }

    /// The point of a record's zero set nearest to `p`, for a record of one plane or of two joined by a max or a min
    /// (closed form). Two planes: plane i counts where the other is on the side the combine picks it, a half plane that
    /// ends at the crease; beyond the crease the nearest point is on that line.
    fn nearest_zero(r: &PlaneRecord, p: DVec3) -> DVec3 {
        let side = match r.combine {
            Combine::One => return p - r.planes[0].n * r.planes[0].eval(p),
            Combine::Max2 => 1.0,
            Combine::Min2 => -1.0,
            c => panic!("no closed form here for {c:?}"),
        };
        let of = |i: usize| {
            let (a, b) = (&r.planes[i], &r.planes[1 - i]);
            let foot = p - a.n * a.eval(p);
            let past = side * b.eval(foot);
            let across = b.n - a.n * a.n.dot(b.n);
            foot - across * (side * past.law_max(0.0) / across.dot(across))
        };
        let (a, b) = (of(0), of(1));
        if (p - a).length() <= (p - b).length() {
            a
        } else {
            b
        }
    }

    fn dist_to_zero_set(r: &PlaneRecord, p: DVec3) -> f64 {
        (p - nearest_zero(r, p)).length()
    }

    /// Two planes through the x axis: z = 0 and the same turned by `deg`, joined by `combine`.
    fn turned(deg: f64, combine: Combine) -> PlaneRecord {
        let (sin, cos) = alice_det_math::sin_cos64(deg.to_radians());
        let plane = |n| Plane { n, d: 0.0 };
        PlaneRecord {
            planes: vec![plane(DVec3::Z), plane(DVec3::new(0.0, -sin, cos))],
            combine,
            rims: Vec::new(),
            rim_combine: vec![RimSide::Inside; 2],
        }
    }

    // oracle: the zero set sampled along each plane (step 1e-3, the points where the record is 0). A sample is never
    // nearer than the true nearest point, and one lies within a step of it
    #[test]
    fn the_distance_to_a_two_plane_zero_set_is_the_sampled_one() {
        let step = 1e-3;
        for deg in [1.5, 4.0, 170.0f64] {
            for cb in [Combine::Max2, Combine::Min2] {
                let r = turned(deg, cb);
                let (sin, cos) = alice_det_math::sin_cos64(deg.to_radians());
                let set: Vec<DVec3> = [DVec3::Y, DVec3::new(0.0, cos, sin)]
                    .iter()
                    .flat_map(|d| (-3000..=3000).map(move |k| *d * (step * f64::from(k))))
                    .filter(|x| r.s(*x).abs() <= 1e-12)
                    .collect();
                assert!(set.len() > 5000, "{deg} {cb:?}: {} samples", set.len());
                let (mut n, mut beyond) = (0, 0);
                for k in 0..441 {
                    let p = DVec3::new(
                        0.0,
                        f64::from(k % 21 - 10) * 0.097 + 0.013,
                        f64::from(k / 21 - 10) * 0.097 - 0.029,
                    );
                    let got = dist_to_zero_set(&r, p);
                    let seen = set
                        .iter()
                        .fold(f64::INFINITY, |d, x| d.law_min((p - *x).length()));
                    assert!(
                        got <= seen + 1e-9 && seen <= got + step,
                        "{deg} deg {cb:?} {p}: {got} sampled {seen}"
                    );
                    n += 1;
                    beyond += usize::from(nearest_zero(&r, p).length() < 1e-9);
                }
                assert!(n == 441 && beyond < n, "{n} {beyond}");
            }
        }
    }

    // a fold whose crease runs through the middle of the cell, h / 2 of each side in it. The right record is within T
    // both ways. The wrong ones are off by about h / 2 sin(angle) at the walls, over 2T = 1.373e-2 h from 1.58 degrees
    // up: max and min swapped, and each plane dropped
    #[test]
    fn a_wrong_two_plane_record_fails_on_a_fold() {
        let h = 0.25 / 64.0;
        let (lo, hi) = (DVec3::splat(-0.5 * h), DVec3::splat(0.5 * h));
        let t = edge_band(h);
        for deg in [4.0, 12.0, 60.0f64] {
            let (sin, cos) = alice_det_math::sin_cos64(deg.to_radians());
            for (cb, swapped) in [
                (Combine::Max2, Combine::Min2),
                (Combine::Min2, Combine::Max2),
            ] {
                // on z = 0 the other plane reads -y sin: the max keeps y >= 0, the min y <= 0. The turned plane keeps the
                // opposite side
                let side = if cb == Combine::Max2 { 1.0 } else { -1.0 };
                let rays = [DVec3::Y * side, DVec3::new(0.0, cos, sin) * -side];
                let to_fold = |x: DVec3| {
                    let x = DVec3::new(0.0, x.y, x.z);
                    rays.iter().fold(f64::INFINITY, |d, e| {
                        d.law_min((x - *e * x.dot(*e).law_max(0.0)).length())
                    })
                };
                let off = |r: &PlaneRecord| {
                    let (mut face, mut zero, mut n) = (0.0f64, 0.0f64, 0);
                    for e in rays {
                        for k in 0..=200 {
                            let p = e * (h * 0.005 * f64::from(k));
                            if p.cmpge(lo).all() && p.cmple(hi).all() {
                                face = face.law_max(dist_to_zero_set(r, p));
                                n += 1;
                            }
                        }
                    }
                    let zs = zero_points(r, lo, hi);
                    assert!(n > 100 && zs.len() > 20, "{n} {}", zs.len());
                    for z in zs {
                        zero = zero.law_max(to_fold(z));
                    }
                    (face, zero)
                };
                let right = turned(deg, cb);
                let (face, zero) = off(&right);
                assert!(face.law_max(zero) <= 1e-12, "{deg} {cb:?}: {face} {zero}");
                let one = |i: usize| PlaneRecord {
                    planes: vec![right.planes[i]],
                    combine: Combine::One,
                    rims: Vec::new(),
                    rim_combine: vec![RimSide::Inside],
                };
                for (what, r) in [
                    ("swapped", turned(deg, swapped)),
                    ("first alone", one(0)),
                    ("second alone", one(1)),
                ] {
                    let (face, zero) = off(&r);
                    assert!(
                        face > 2.0 * t,
                        "{deg} {cb:?} {what}: {:.2} T, zero {:.2} T",
                        face / t,
                        zero / t
                    );
                }
            }
        }
    }

    // closed form: a right-angled edge at the origin. Over a side, off the edge, and inside the solid
    #[test]
    fn the_distance_to_a_two_plane_zero_set_is_the_edges() {
        let plane = |n| Plane { n, d: 0.0 };
        let mut r = PlaneRecord {
            planes: vec![plane(DVec3::X), plane(DVec3::Z)],
            combine: Combine::Max2,
            rims: Vec::new(),
            rim_combine: vec![RimSide::Inside; 2],
        };
        for (cb, flip) in [(Combine::Max2, 1.0), (Combine::Min2, -1.0)] {
            r.combine = cb;
            for (p, want) in [
                (DVec3::new(-2.0, 1.0, 0.5), 0.5),
                (DVec3::new(0.3, 1.0, -2.0), 0.3),
                (DVec3::new(3.0, 1.0, 4.0), 5.0),
                (DVec3::new(-3.0, 1.0, -4.0), 3.0),
            ] {
                let got = dist_to_zero_set(&r, p * flip);
                assert!((got - want).abs() < 1e-12, "{cb:?} {p}: {got}");
            }
        }
    }

    /// A record of the cell `lo`..`hi` against the two sheets, by the sheets' own formulas, both ways.
    #[derive(Debug, Default, Clone, Copy)]
    struct OffSheets {
        /// Points of a sheet whose nearest point of the zero set is outside the cell grown by T.
        outside: usize,
        /// The largest distance from a point of a sheet to the record's zero set, and the points read on the floor and on the wall.
        face: f64,
        on_floor: usize,
        on_wall: usize,
        /// The largest distance from a point of the record's zero set to the nearer sheet, and the points read.
        zero: f64,
        zeros: usize,
        /// How far the wall gets from the floor's plane inside the cell.
        rise: f64,
    }

    impl OffSheets {
        /// The record and the sheets are one surface to `t`, with points read on both sheets and on the zero set.
        fn within(&self, t: f64) -> bool {
            self.on_floor.min(self.on_wall).min(self.zeros) > 0 && self.face <= t && self.zero <= t
        }
    }

    /// The one-plane record `r` with a second plane across its first, through the middle of the cell.
    fn with_a_plane(r: &PlaneRecord, cb: Combine, lo: DVec3, hi: DVec3) -> PlaneRecord {
        let n = r.planes[0].n;
        let e = if n.x.abs() < 0.6 { DVec3::X } else { DVec3::Y };
        let n2 = n.cross(e).normalize();
        let mut two = r.clone();
        two.planes.push(Plane {
            n: n2,
            d: n2.dot(0.5 * (lo + hi)),
        });
        two.combine = cb;
        two
    }

    fn off_sheets(r: &PlaneRecord, s: &Meeting, lo: DVec3, hi: DVec3) -> OffSheets {
        let h = max_el(hi - lo);
        let mut o = OffSheets::default();
        let t0 = (0.5 * (lo + hi) - s.c).dot(s.u);
        let inside = |p: DVec3| p.cmpge(lo).all() && p.cmple(hi).all();
        let t = edge_band(h);
        let far = |p: DVec3| {
            let q = nearest_zero(r, p);
            usize::from(!(q.cmpge(lo - t).all() && q.cmple(hi + t).all()))
        };
        for i in -30..=30 {
            let on = s.u * (t0 + h * f64::from(i) / 30.0);
            for k in -60..=60 {
                let q = 2.0 * h * f64::from(k) / 60.0;
                let floor = s.c + on + s.floor * q;
                if inside(floor) {
                    o.on_floor += 1;
                    o.outside += far(floor);
                    o.face = o.face.law_max(dist_to_zero_set(r, floor));
                }
                let wall = s.foot + on + s.wall * q;
                if (s.x || k >= 0) && inside(wall) {
                    o.on_wall += 1;
                    o.outside += far(wall);
                    o.face = o.face.law_max(dist_to_zero_set(r, wall));
                    o.rise = o.rise.law_max((wall - s.c).dot(s.u.cross(s.floor)).abs());
                }
            }
        }
        for z in zero_points(r, lo, hi) {
            o.zeros += 1;
            o.zero = o.zero.law_max(s.dist(z));
        }
        o
    }

    fn meeting(c: DVec3, (u, w): (DVec3, DVec3), deg: f64, gap: f64, x: bool) -> Meeting {
        let u = u.normalize();
        let n = u.cross(w).normalize();
        let w = n.cross(u);
        let (sin, cos) = alice_det_math::sin_cos64(deg.to_radians());
        let (d, foot) = (w * cos + n * sin, c + n * gap);
        let back = if x { -d } else { DVec3::ZERO };
        let mut faces = quad_to(c - u - w, c + u - w, c + u + w, c - u + w, n).to_vec();
        faces.extend(quad_to(
            foot - u + back,
            foot + u + back,
            foot + u + d,
            foot - u + d,
            n * cos - w * sin,
        ));
        Meeting {
            faces,
            c,
            u,
            floor: w,
            wall: d,
            foot,
            x,
        }
    }

    /// Three line directions with the floor's other direction: along an axis, and two oblique ones.
    const LINES: [(DVec3, DVec3); 3] = [
        (DVec3::X, DVec3::Y),
        (DVec3::new(0.7, 0.2, 0.4), DVec3::new(-0.3, 0.9, 0.1)),
        (DVec3::new(0.1, -0.5, 0.8), DVec3::new(0.6, 0.6, 0.2)),
    ];

    // the least angle is sin = 2T / h = 2 (5.5e-3 + 1.3642e-3), 0.7866 degrees: below it the two layers are one arm,
    // above it a T has 3 and an X 4
    #[test]
    fn a_contact_counts_from_the_least_angle_up() {
        let (lo, hi) = (DVec3::splat(-0.125), DVec3::splat(0.125));
        let least =
            alice_det_math::asin64(sin_theta_min(edge_band(0.25 / 64.0), 0.25 / 64.0)).to_degrees();
        assert!((least - 0.7866).abs() < 1e-3, "{least}");
        let c = DVec3::new(0.0132, -0.0071, 0.0049);
        for line in LINES {
            for deg in [0.75, 0.85, 1.0, 1.1, 1.2, 5.0, 90.0] {
                for x in [false, true] {
                    let want = (deg > least).then_some(if x { 4 } else { 3 });
                    let got = contact_of(&meeting(c, line, deg, 0.0, x).faces, lo, hi);
                    assert_eq!(got, want, "{deg} deg, X {x}, {line:?}");
                }
            }
        }
    }

    // an X whose sheets are both cut along the line into strips, the cuts of the two apart (no edge is as long as half
    // the cell, no vertex is shared between the sheets), and a crease resting on a face: 4 arms
    #[test]
    fn a_contact_is_joined_across_edges() {
        let (lo, hi) = TOOTH_CELL;
        let mut x = Vec::new();
        for (dir, n, shift) in [(DVec3::Y, DVec3::Z, 0.0), (DVec3::Z, DVec3::Y, 0.007)] {
            for i in -8..16 {
                let (a, b) = (0.02 * f64::from(i) + shift, 0.02 * f64::from(i + 1) + shift);
                let (a, b) = (DVec3::X * a, DVec3::X * b);
                x.extend(quad_to(a, b, b + dir, a + dir, n));
                x.extend(quad_to(a, b, b - dir, a - dir, n));
            }
        }
        assert_eq!(contact_of(&x, lo, hi), Some(4), "cut X");
        assert_eq!(contact_of(&crease_on_a_floor(), lo, hi), Some(4), "crease");
    }

    /// The floor z = 0 and a fold whose crease, the x axis, rests on it: sides at 45 and 110 degrees.
    fn crease_on_a_floor() -> Vec<Face> {
        let mut f = layer(0.0, true);
        for (deg, n) in [(45.0, DVec3::Y), (110.0, -DVec3::Y)] {
            let (s, c) = alice_det_math::sin_cos64(f64::to_radians(deg));
            let d = DVec3::new(0.0, c, s);
            f.extend(quad_to(-DVec3::X, DVec3::X, DVec3::X + d, -DVec3::X + d, n));
        }
        f
    }

    /// The leaf of `b` at `x`, and its box.
    fn leaf_at(b: &Built, lo: DVec3, hi: DVec3, x: DVec3) -> (&Built, DVec3, DVec3) {
        let Built::Split(kids) = b else {
            return (b, lo, hi);
        };
        let (k, (clo, chi)) = (0..8)
            .map(|k| (k, child_box(lo, hi, k)))
            .find(|(_, (a, b))| x.cmpge(*a).all() && x.cmple(*b).all())
            .expect("a point of the cell is in a child");
        leaf_at(&kids[k], clo, chi, x)
    }

    /// The build of a cell 1/16 of a root cell (two splits left), with the early refusal or without it.
    fn build_small(f: &[Face], lo: DVec3, hi: DVec3, split_only: bool) -> Built {
        let mut t = Tally {
            split_only,
            ..Tally::default()
        };
        let b = build_into(f, &[], lo, hi, D_MAX - 2, D_MAX, &mut t);
        if split_only {
            let jc = t.junction;
            assert_eq!((jc.crossings, jc.junctions_k3), (0, 0), "no early refusal");
        }
        b
    }

    // the early refusal only saves splits. With it off, every point of the contact of a T or an X of any angle and foot
    // gap ends in an error cell, or in a record whose cell the wall only clips: there the two sheets are one surface to
    // T = m + pb of that cell, both ways (`OffSheets`, by the sheets' own formulas).
    // Where T comes from: a record's plane may pass T from a facet's points (m to fit, pb to store the plane), and both
    // sheets then lie within T of one plane. A wall that rises more than 2T / cos(a) over a floor point of the cell (a the
    // tilt of the plane from the floor) has no such record; the test asks for an error from 2T up, the stricter side. A record
    // of two planes has no such limit; it is held to the same distances (`dist_to_zero_set`).
    // Each such record is then tampered with and must fail: its planes moved by 2T, and, for one plane, a second one added.
    // Every record leaf, on the contact or not, also holds the faces in its box to T (points dense at the line).
    // 49 scenes x 3 line directions; the contact is read where the angle is at least the least one and the gap within
    // the finest band
    #[test]
    fn a_contact_only_split_ends_as_an_error_or_within_the_band() {
        let h = 0.25 / 16.0;
        let h_min = h / 4.0;
        let (lo, hi) = (DVec3::splat(-0.5 * h), DVec3::splat(0.5 * h));
        let c = DVec3::new(0.0132, -0.0071, 0.0049) / 16.0;
        let (mut scenes, mut in_error, mut on_record, mut zeros, mut in_records) = (0, 0, 0, 0, 0);
        let mut two = 0usize;
        for x in [false, true] {
            for deg in [0.3, 0.7, 1.5, 4.0, 12.0, 35.0, 90.0] {
                for gap in [0.0, 0.5, 0.9, 1.2, 2.0, 4.0] {
                    if x && gap > 0.0 {
                        continue;
                    }
                    scenes += 1;
                    for line in LINES {
                        let s = meeting(c, line, deg, gap * margin(h_min), x);
                        let b = build_small(&s.faces, lo, hi, true);
                        let inside = |p: DVec3| p.cmpgt(lo).all() && p.cmplt(hi).all();
                        for i in -60..=60 {
                            let on = s.u * (h * 0.0151 * f64::from(i));
                            if deg > 0.8 && gap <= 1.0 && inside(s.c + on) {
                                match leaf_at(&b, lo, hi, s.c + on) {
                                    (Built::Error(_), ..) => in_error += 1,
                                    (Built::Record(r), a, e) => {
                                        on_record += 1;
                                        let t = edge_band(max_el(e - a));
                                        let what = format!("{deg} deg gap {gap} X {x} at {on}");
                                        let o = off_sheets(r, &s, a, e);
                                        assert!(o.within(t), "{what}: {o:?}, T {t:e}");
                                        let one = r.planes.len() == 1;
                                        two += usize::from(!one);
                                        assert_eq!(o.outside, 0, "{what}: {o:?}");
                                        if !one {
                                            eprintln!(
                                                "two planes: {what}, rise {:.3} T, sheet to record {:.3} T, record to sheet {:.3} T",
                                                o.rise / t, o.face / t, o.zero / t
                                            );
                                        }
                                        assert!(
                                            !one || o.rise <= 2.0 * t,
                                            "{what}: {o:?}, T {t:e}"
                                        );
                                        let mut moved = r.clone();
                                        moved.planes.iter_mut().for_each(|p| p.d += 2.0 * t);
                                        let o2 = off_sheets(&moved, &s, a, e);
                                        assert!(o2.face > t, "{what}: moved by 2T, {o2:?}");
                                        // max shows the added plane below the first one, min above it: the first
                                        // plane may run along a wall of the cell, with room on one side only
                                        let added = [Combine::Max2, Combine::Min2].map(|cb| {
                                            if one {
                                                off_sheets(&with_a_plane(r, cb, a, e), &s, a, e)
                                                    .zero
                                            } else {
                                                f64::INFINITY
                                            }
                                        });
                                        assert!(
                                            added[0].law_max(added[1]) > t,
                                            "{what}: a plane added, {added:?}"
                                        );
                                        zeros += o.zeros;
                                    }
                                    (l, ..) => panic!("{deg} deg gap {gap} X {x} at {on}: {l:?}"),
                                }
                            }
                            for k in 0..40 {
                                let q = h * (0..k).fold(1.0, |q, _| 0.85 * q);
                                let mut ps = vec![
                                    s.c + on + s.floor * q,
                                    s.c + on - s.floor * q,
                                    s.foot + on + s.wall * q,
                                ];
                                if s.x {
                                    ps.push(s.foot + on - s.wall * q);
                                }
                                for p in ps.into_iter().filter(|p| inside(*p)) {
                                    let (l, a, e) = leaf_at(&b, lo, hi, p);
                                    if let Built::Record(r) = l {
                                        in_records += 1;
                                        let band = edge_band(max_el(e - a));
                                        let off = dist_to_zero_set(r, p);
                                        assert!(
                                            off <= band,
                                            "{deg} deg gap {gap} X {x}: {off:e} over {band:e} at {p}"
                                        );
                                    } else {
                                        assert!(
                                            !matches!(l, Built::Empty),
                                            "a face in an empty cell"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        eprintln!("contact, split only: {scenes} scenes, contact points {in_error} in errors, {on_record} in records, {two} of two planes ({zeros} zero-set points), {in_records} face points in records");
        assert_eq!(scenes, 49);
        assert!(
            in_error > 1000 && in_records > 10_000,
            "{in_error} {in_records}"
        );
        assert!(on_record == 0 || zeros > 0, "{on_record} {zeros}");
    }

    // the early refusal on, for a contact that crosses the cell whole: its line runs from wall to wall with a chord of at
    // least h / 2 (slabs, below), both sheets reach 1 from it, and the angle is 0.85 degrees or more. Every such cell is
    // refused at once, by name: 3 arms a junction, 4 a crossing. The line passes 5 x 5 x 5 points in and around the cell
    #[test]
    fn a_contact_across_the_whole_cell_is_refused_by_name() {
        let h = 0.25;
        let (lo, hi) = (DVec3::splat(-0.5 * h), DVec3::splat(0.5 * h));
        for (x, name) in [(false, JUNCTION3), (true, CROSSING)] {
            let (mut whole, mut short) = (0, 0);
            for deg in [0.85, 1.0, 1.2, 5.0, 35.0, 90.0] {
                for line in LINES {
                    for k in 0..125 {
                        let g =
                            DVec3::new(f64::from(k % 5), f64::from(k / 5 % 5), f64::from(k / 25));
                        let c = (g - 2.0) * 0.27 * h + DVec3::new(0.0011, -0.0007, 0.0005);
                        let u = line.0.normalize();
                        // |c + t u| <= h / 2 per axis
                        let (mut from, mut to) = (-1.0f64, 1.0f64);
                        for ax in 0..3 {
                            if u[ax] == 0.0 {
                                if c[ax].abs() > 0.5 * h {
                                    to = from;
                                }
                                continue;
                            }
                            let (p, q) = ((-0.5 * h - c[ax]) / u[ax], (0.5 * h - c[ax]) / u[ax]);
                            from = from.law_max(p.law_min(q));
                            to = to.law_min(p.law_max(q));
                        }
                        let f = meeting(c, line, deg, 0.0, x).faces;
                        let what = format!(
                            "{deg} deg X {x} through {c}, chord {:.3} h",
                            (to - from) / h
                        );
                        if to - from >= 0.5 * h {
                            whole += 1;
                            match build_cell(&f, &[], lo, hi, 0) {
                                Built::Error(e) => assert!(e.starts_with(name), "{what}: {e}"),
                                b => panic!("{what}: {b:?}"),
                            }
                        } else {
                            short += 1;
                            assert_eq!(contact_of(&f, lo, hi), None, "{what}");
                        }
                    }
                }
            }
            eprintln!(
                "whole contacts, X {x}: {whole} refused by name, {short} short ones not reported"
            );
            assert!(whole > 500 && short > 100, "{whole} {short}");
        }
    }

    // the check above on a wrong record: the floor alone, in a cell the wall crosses from its middle, at 1.5 degrees and
    // steeper (the wall rises h / 2 sin 1.5 = 1.9 T and more there)
    #[test]
    fn a_record_without_the_wall_fails_against_the_sheets() {
        let h = 0.25 / 64.0;
        let (lo, hi) = (DVec3::splat(-0.5 * h), DVec3::splat(0.5 * h));
        let t = edge_band(h);
        for x in [false, true] {
            for deg in [1.5, 4.0, 12.0, 35.0, 90.0] {
                for line in LINES {
                    let s = meeting(DVec3::ZERO, line, deg, 0.0, x);
                    let n = s.u.cross(s.floor);
                    let floor = PlaneRecord {
                        planes: vec![Plane { n, d: 0.0 }],
                        combine: Combine::One,
                        rims: Vec::new(),
                        rim_combine: vec![RimSide::Inside],
                    };
                    let o = off_sheets(&floor, &s, lo, hi);
                    assert!(o.zeros > 0 && o.zero <= t, "{deg} deg X {x}: {o:?}");
                    assert!(o.face > 1.8 * t, "{deg} deg X {x}: {o:?}, T {t:e}");
                }
            }
        }
    }

    // a curved contact and a crease resting on a face, with the early refusal and without: every point of the contact
    // is in an error cell
    #[test]
    fn a_curved_contact_and_a_resting_crease_end_as_errors() {
        let h = 0.1 / 16.0;
        let lo = DVec3::new(0.05 - 0.31 * h, -0.43 * h, -0.37 * h);
        let hi = lo + h;
        let mut n = 0;
        let arcs = [0.5, 2.0, 20.0].map(|k| arc_wall(k * h));
        let line: Vec<DVec3> = (0..=100).map(|i| DVec3::X * 0.001 * f64::from(i)).collect();
        for (f, p) in arcs.into_iter().chain([(crease_on_a_floor(), line)]) {
            for split_only in [false, true] {
                let b = build_small(&f, lo, hi, split_only);
                let mut here = 0;
                for w in p.windows(2) {
                    for i in 0..50 {
                        let x = w[0] + (w[1] - w[0]) * (f64::from(i) / 50.0);
                        if x.cmpgt(lo).all() && x.cmplt(hi).all() {
                            let (l, ..) = leaf_at(&b, lo, hi, x);
                            assert!(
                                matches!(l, Built::Error(_)),
                                "{x}, split only {split_only}: {l:?}"
                            );
                            here += 1;
                        }
                    }
                }
                assert!(here > 10, "{here} points of the contact in the cell");
                n += here;
            }
        }
        eprintln!("curved contacts and a crease: {n} points in error cells");
    }

    // a fold has 2 arms, also where its shared edge is lifted 0.9 m off the floor's plane by a narrow strip of the floor,
    // and where its two sides are cut at different places along the seam (no shared vertex)
    #[test]
    fn a_fold_is_no_contact() {
        let (lo, hi) = TOOTH_CELL;
        let h = max_el(hi - lo);
        let (e, dy) = (0.9 * margin(h), 0.01);
        let (s, c) = alice_det_math::sin_cos64(60f64.to_radians());
        let mut f = quad(
            DVec3::new(-1.0, 0.0, e),
            DVec3::new(2.0, 0.0, e),
            DVec3::new(2.0, dy, 0.0),
            DVec3::new(-1.0, dy, 0.0),
        )
        .to_vec();
        f.extend(quad(
            DVec3::new(-1.0, dy, 0.0),
            DVec3::new(2.0, dy, 0.0),
            DVec3::new(2.0, 1.0, 0.0),
            DVec3::new(-1.0, 1.0, 0.0),
        ));
        f.extend(quad(
            DVec3::new(-1.0, -c, e - s),
            DVec3::new(2.0, -c, e - s),
            DVec3::new(2.0, 0.0, e),
            DVec3::new(-1.0, 0.0, e),
        ));
        assert_eq!(contact_of(&f, lo, hi), None, "lifted");
        let mut seam = Vec::new();
        for (dir, n, shift) in [(DVec3::Y, DVec3::Z, 0.0), (DVec3::Z, DVec3::Y, 0.007)] {
            for i in -8..16 {
                let (a, b) = (0.02 * f64::from(i) + shift, 0.02 * f64::from(i + 1) + shift);
                let (a, b) = (DVec3::X * a, DVec3::X * b);
                seam.extend(quad_to(a, b, b + dir, a + dir, n));
            }
        }
        assert_eq!(contact_of(&seam, lo, hi), None, "unwelded seam");
    }

    /// An X of two sheets facing opposite ways (so they never group together), `sin` the sine of the
    /// angle between them, crossing on the line y = 0, z = 0 of [`TOOTH_CELL`].
    fn shallow_x(sin: f64) -> Vec<Face> {
        let cos = (1.0 - sin * sin).sqrt();
        let mut x = layer(0.0, true);
        let (p, q) = (
            DVec3::new(0.0, -2.0 * cos, -2.0 * sin),
            DVec3::new(0.0, 2.0 * cos, 2.0 * sin),
        );
        x.extend(quad(
            DVec3::new(-1.0, 0.0, 0.0) + p,
            DVec3::new(-1.0, 0.0, 0.0) + q,
            DVec3::new(2.0, 0.0, 0.0) + q,
            DVec3::new(2.0, 0.0, 0.0) + p,
        ));
        assert!(
            x[2].n.z < -0.99 && x[3].n.z < -0.99,
            "the second sheet faces -z"
        );
        x
    }

    // the least angle (sin = 2T / h): an X at 1.1 of it is refused as a crossing at its cell; at 0.9 of it the pair is
    // read as parallel (no crossing), and every record the build keeps certifies on its own box (the rest splits or
    // errs)
    #[test]
    fn an_x_at_the_least_angle_is_a_crossing_above_and_parallel_below() {
        let (lo, hi) = TOOTH_CELL;
        let h = max_el(hi - lo);
        let smin = sin_theta_min(edge_band(h), h);
        let above = contact_of(&shallow_x(1.1 * smin), lo, hi);
        let below = contact_of(&shallow_x(0.9 * smin), lo, hi);
        eprintln!("least angle sin {smin:e}: 1.1x {above:?}, 0.9x {below:?}");
        assert_eq!(above, Some(4), "1.1 theta_min");
        assert_eq!(below, None, "0.9 theta_min");
        let x = shallow_x(0.9 * smin);
        let (b, _, jc) = build_cell_census(&x, &[], lo, hi, 0, D_MAX);
        let mut checked = (0, Vec::new());
        recertify(&b, &x, lo, hi, &mut checked);
        let mut why = Vec::new();
        errors_of(&b, &mut why);
        eprintln!(
            "0.9 theta_min X: {:?}, {jc:?}, records re-certified {}, reasons {why:?}",
            b.stats(),
            checked.0
        );
        assert_eq!(jc.crossings, 0, "no crossing below the least angle");
        assert!(checked.0 > 0, "no record to re-certify: {:?}", b.stats());
        assert_eq!(
            b.stats().errors,
            0,
            "the pair below the least angle splits to records: {why:?}"
        );
        assert!(
            checked.1.is_empty(),
            "uncertified records: {:#?}",
            checked.1
        );
        assert!(!why.iter().any(|w| w.starts_with(CROSSING)), "{why:?}");
    }

    // the counts a build returns, over a set of scenes: the X (a crossing), the T (a junction of 3) and the X below
    // the least angle (splits after no single side); each count is compared above 0
    #[test]
    fn the_junction_counts_of_a_scene_set() {
        let (lo, hi) = LAYER_CELL;
        let (tlo, thi) = TOOTH_CELL;
        let mut t = layer(0.003, true);
        t.extend(quad(
            DVec3::new(-1.0, 0.004, 0.003),
            DVec3::new(-1.0, 0.004, 2.0),
            DVec3::new(2.0, 0.004, 2.0),
            DVec3::new(2.0, 0.004, 0.003),
        ));
        let smin = sin_theta_min(edge_band(max_el(thi - tlo)), max_el(thi - tlo));
        let mut sum = JunctionCounts::default();
        // each scene meets its rule at the root cell only (refused there, or split once there into children that
        // certify), so its own count is 1 and the others 0
        let one = |crossings, junctions_k3, no_single_side_splits| JunctionCounts {
            crossings,
            junctions_k3,
            no_single_side_splits,
            certify_splits: 0,
            eval_floor_ratio: 0.0,
            regroup: RegroupCounts::default(),
        };
        let counts = |j: JunctionCounts| JunctionCounts {
            eval_floor_ratio: 0.0,
            ..j
        };
        for (name, faces, l, u, want) in [
            ("X", x_of(0.004, 0.003), lo, hi, one(1, 0, 0)),
            ("T", t, lo, hi, one(0, 1, 0)),
            (
                "X at 0.9 theta_min",
                shallow_x(0.9 * smin),
                tlo,
                thi,
                one(0, 0, 1),
            ),
        ] {
            let jc = build_cell_census(&faces, &[], l, u, 0, D_MAX).2;
            eprintln!("{name}: {jc:?}");
            assert_eq!(counts(jc), want, "{name}");
            assert!(jc.eval_floor_ratio < 1.0, "{name}: {jc:?}");
            sum.crossings += jc.crossings;
            sum.junctions_k3 += jc.junctions_k3;
            sum.no_single_side_splits += jc.no_single_side_splits;
        }
        eprintln!("scene set: {sum:?}");
        assert!(
            sum.crossings > 0 && sum.junctions_k3 > 0 && sum.no_single_side_splits > 0,
            "{sum:?}"
        );
    }

    // oracle (closed form): a flat face z = c through a depth-6 cell of h = 0.25 at x, y, z = 800 (part coordinates in
    // mm). h6 = 0.25 / 64, m = 5.5e-3 h6 = 2.1484375e-5, m / 4 = 5.37109375e-6. The farthest corner is 800 + h6 on each
    // axis, |x| = sqrt(3) (800 + h6) = 1385.647...; |n| = 1 and |d| = c = 800 + h6 / 2. gamma_6 = 6.661e-16, so the bound
    // is 6.661e-16 x (1385.647 + 800.002) = 1.4559e-12 and the ratio 2.7106e-7: far below 1, the margin holds in f64.
    // The equality below re-derives the code's own formula at the stored plane, so it pins the wiring (the ratio is
    // taken at the farthest corner, over m / 4), not the bound; only the claim ratio < 1 is independent of the code
    #[test]
    fn the_f64_evaluation_error_stays_under_a_quarter_margin_at_part_coordinates() {
        let h6 = 0.25 / 64.0;
        let lo = DVec3::splat(800.0);
        let hi = lo + DVec3::splat(h6);
        let c = 800.0 + 0.5 * h6;
        let f = quad(
            DVec3::new(799.0, 799.0, c),
            DVec3::new(801.0, 799.0, c),
            DVec3::new(801.0, 801.0, c),
            DVec3::new(799.0, 801.0, c),
        );
        let (b, _, jc) = build_cell_census(&f, &[], lo, hi, 0, D_MAX);
        let Built::Record(rec) = &b else {
            panic!("{b:?}")
        };
        // the stored plane is the quantised one: its normal is tilted from +z by the code's step, which moves d by up
        // to ~0.4 at |x| = 800; the bound is taken at the stored n and d, as the reader evaluates them
        let p = &rec.planes[0];
        assert!(
            (p.n.z.abs() - 1.0).abs() < 1e-6 && (p.d.abs() - c).abs() < 1.0,
            "{p:?}"
        );
        let u = f64::EPSILON / 2.0;
        let g6 = 6.0 * u / (1.0 - 6.0 * u);
        let want =
            g6 * (p.n.length() * 3f64.sqrt() * (800.0 + h6) + p.d.abs()) / (5.5e-3 * h6 / 4.0);
        eprintln!(
            "eval floor ratio {:e}, closed form {want:e}",
            jc.eval_floor_ratio
        );
        assert!(jc.eval_floor_ratio > 0.0, "no record evaluated");
        assert!(
            (jc.eval_floor_ratio / want - 1.0).abs() < 1e-9,
            "{:e} vs {want:e}",
            jc.eval_floor_ratio
        );
        assert!(jc.eval_floor_ratio < 1.0);
    }

    // split-on-fail is counted per build: a sweep of 59 scenes (folds 10..170 degrees both ways, box_on_floor both
    // ways, pyramids of slope 0.1 / 0.3 / 1 / 3 at three tips, same-facing layer pairs 1e-5..3e-3 apart, the apex
    // leaf) found it only at the pyramid tip (0.013, 0.007, 0.004): 1 at slope 0.1, 7 at 0.3, 2 at 3, every other
    // scene 0, the containment measured against the plane's own facets. Measured to the sheet, the tip of slope 0.1
    // certifies whole (its one split was an "extra zero set" beside its facets but on the neighbour face): the zero sets
    // are checked against the pyramid by hand. Taking a group apart certifies two cells of slope 0.3 that split before, and
    // their children no longer fail (7 to 2). The pin: 0, 2, 2, and 0 on a fold and a box beside them
    #[test]
    fn split_on_fail_is_counted_where_the_record_fails_its_certificate() {
        let (lo, hi) = (DVec3::splat(-0.05), DVec3::splat(0.05));
        let tip = DVec3::new(0.013, 0.007, 0.004);
        for (k, want, again) in [(0.1, 0, 0), (0.3, 2, 2), (3.0, 2, 0)] {
            let (b, _, jc) = build_cell_census(&pyramid(tip, k), &[], lo, hi, 0, D_MAX);
            // closed form: the distance to a face (the sector of two edges from the tip) is the height over it when the
            // foot has both coordinates >= 0, else the distance to the nearer edge
            let e = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]
                .map(|(x, y)| DVec3::new(x, y, -k));
            let dist = |x: DVec3| {
                let q = x - tip;
                let ray = |e: DVec3| (q - e * (q.dot(e) / e.dot(e)).law_max(0.0)).length();
                (0..4).fold(f64::INFINITY, |d, i| {
                    let (a, b) = (e[i], e[(i + 1) % 4]);
                    let n = a.cross(b);
                    let inside = q.cross(b).dot(n) >= 0.0 && a.cross(q).dot(n) >= 0.0;
                    let here = if inside {
                        q.dot(n).abs() / n.length()
                    } else {
                        ray(a).law_min(ray(b))
                    };
                    d.law_min(here)
                })
            };
            let (leaves, points) = zero_set_is_near(&b, lo, hi, &dist);
            eprintln!("pyramid slope {k}: {leaves} records, {points} points");
            assert!(
                leaves > 0 && points >= leaves,
                "{leaves} records, {points} points"
            );
            eprintln!("pyramid slope {k}: {jc:?}");
            assert_eq!(jc.certify_splits, want, "slope {k}");
            assert_eq!(jc.regroup.certified, again, "slope {k}");
        }
        let (flo, fhi) = (
            DVec3::new(0.0, -0.125, -0.125),
            DVec3::new(0.25, 0.125, 0.125),
        );
        assert_eq!(
            build_cell_census(&fold(60.0, true), &[], flo, fhi, 0, D_MAX)
                .2
                .certify_splits,
            0
        );
        let b = DVec3::splat(0.1);
        assert_eq!(
            build_cell_census(&box_on_floor(false), &[], -b, b, 0, D_MAX)
                .2
                .certify_splits,
            0
        );
    }

    /// The straddle of [`chain_profiles`] (`flip`: its complement) as surface faces extruded along y.
    fn straddle_faces(flip: bool) -> Vec<Face> {
        let sign = if flip { -1.0 } else { 1.0 };
        let [_, (name, segs, _)] = chain_profiles();
        assert_eq!(name, "straddle");
        segs.iter()
            .flat_map(|&((pu, pv), (qu, qv), (nu, nv))| {
                quad_to(
                    DVec3::new(pu, -1.0, pv),
                    DVec3::new(qu, -1.0, qv),
                    DVec3::new(qu, 1.0, qv),
                    DVec3::new(pu, 1.0, pv),
                    DVec3::new(nu, 0.0, nv) * sign,
                )
            })
            .collect()
    }

    // oracle (closed form by hand, chain_profiles): s = min(a, max(b, c)) with a = v, b = -u, c = (v - 0.1 - 2u) / sqrt 5,
    // and its negation for the complement. The other association max(min(a, b), c) is another solid: at
    // (u, v) = (-0.06, 0), on a's face, c = 0.02 / sqrt 5 = 8.9e-3 > m, so a's face is not on its zero set. In the first
    // cell a's face (0.1 long) is larger than c's (0.056), in the second smaller (0.06 against 0.089): the groups are
    // ordered by area, so a has the lower number in one and the higher in the other. At the deepest split a cell is a
    // record or an error, so a combine read from one end only is an error in one of the two cells
    #[test]
    fn a_chain_builds_whichever_end_has_the_lower_number() {
        let cells = [
            (DVec3::new(-0.1, -0.1, -0.05), DVec3::new(0.1, 0.1, 0.15)),
            (DVec3::new(-0.06, -0.1, -0.02), DVec3::new(0.14, 0.1, 0.18)),
        ];
        let form = chain_profiles()[1].2;
        let mut a_first = Vec::new();
        for (lo, hi) in cells {
            for flip in [false, true] {
                let sign = if flip { -1.0 } else { 1.0 };
                let b = build_cell(&straddle_faces(flip), &[], lo, hi, D_MAX);
                let Built::Record(r) = &b else {
                    panic!("cell {lo:?} flip {flip}: {b:?}");
                };
                let at = |n: DVec3| r.planes.iter().position(|p| p.n.dot(n * sign) > 0.99);
                let (a, c) = (at(DVec3::Z), at(DVec3::new(-2.0, 0.0, 1.0).normalize()));
                a_first.push(a.expect("plane a") < c.expect("plane c"));
                for x in grid(lo, hi) {
                    let want = sign * form(x.x, x.z);
                    assert!(
                        (r.s(x) - want).abs() <= QB,
                        "cell {lo:?} flip {flip}: s({x}) = {} want {want}",
                        r.s(x)
                    );
                }
            }
        }
        assert_eq!(
            a_first,
            [true, true, false, false],
            "both numberings are built"
        );
    }

    // the same cell with its planes numbered in each of the 6 orders gives the closed form of the straddle every time
    #[test]
    fn the_record_of_a_chain_does_not_depend_on_the_plane_numbers() {
        let (lo, hi) = (DVec3::new(-0.1, -0.1, -0.05), DVec3::new(0.1, 0.1, 0.15));
        let form = chain_profiles()[1].2;
        for flip in [false, true] {
            let sign = if flip { -1.0 } else { 1.0 };
            let faces = straddle_faces(flip);
            for (gs, order) in in_every_order(&group(cell_polys(&faces, lo, hi), lo, hi)) {
                let rec = cell_sheet(&faces, lo, hi)
                    .record(&gs, &mut NearCounts::default())
                    .unwrap_or_else(|e| panic!("order {order:?} flip {flip}: {}", e.why()));
                for x in grid(lo, hi) {
                    let want = sign * form(x.x, x.z);
                    assert!(
                        (rec.s(x) - want).abs() <= QB,
                        "order {order:?} flip {flip}: s({x}) = {} want {want}",
                        rec.s(x)
                    );
                }
            }
        }
    }

    // oracle by hand: the straddle with a hole in a's face, u in [-0.05, 0] for y > 0. On the hole v = 0, b = -u >= 0 and
    // c = (-0.1 - 2u) / sqrt 5 <= 0, so min(a, max(b, c)) and max(min(a, b), c) are both 0 there, and the middle of the hole
    // is 0.025 from the nearest face, past the margin: neither certifies. The refusal is the certificate's in every numbering
    #[test]
    fn a_chain_of_which_neither_association_certifies_is_refused_by_the_certificate() {
        let (lo, hi) = (DVec3::new(-0.1, -0.1, -0.05), DVec3::new(0.1, 0.1, 0.15));
        let p = |x: f64, y: f64| DVec3::new(x, y, 0.0);
        let mut faces: Vec<Face> = straddle_faces(false)
            .into_iter()
            .filter(|f| f.n.z < 0.99)
            .collect();
        assert_eq!(faces.len(), 4, "b and c");
        faces.extend(quad_to(
            p(-1.0, -1.0),
            p(0.0, -1.0),
            p(0.0, 0.0),
            p(-1.0, 0.0),
            DVec3::Z,
        ));
        faces.extend(quad_to(
            p(-1.0, 0.0),
            p(-0.05, 0.0),
            p(-0.05, 1.0),
            p(-1.0, 1.0),
            DVec3::Z,
        ));
        for (gs, order) in in_every_order(&group(cell_polys(&faces, lo, hi), lo, hi)) {
            match cell_sheet(&faces, lo, hi).record(&gs, &mut NearCounts::default()) {
                Err(Unmade::Certificate(_)) => {}
                other => panic!("order {order:?}: {:?}", other.map_err(Unmade::why)),
            }
        }
    }

    /// The cell of `faces` without an outline.
    fn cell_sheet(faces: &[Face], lo: DVec3, hi: DVec3) -> CellSheet<'_> {
        CellSheet {
            rims: &[],
            sheet: faces,
            lo,
            hi,
            h_min: max_el(hi - lo),
        }
    }

    /// Three groups in each of their 6 orders, with the order.
    fn in_every_order(gs: &[Group]) -> Vec<(Vec<Group>, [usize; 3])> {
        assert_eq!(gs.len(), 3, "three groups");
        [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ]
        .into_iter()
        .map(|o| (o.iter().map(|&i| gs[i].clone()).collect(), o))
        .collect()
    }

    /// The distinct error reasons of a built tree's leaves.
    fn errors_of(b: &Built, out: &mut Vec<String>) {
        match b {
            Built::Split(c) => c.iter().for_each(|k| errors_of(k, out)),
            Built::Error(e) if !out.contains(e) => out.push(e.clone()),
            _ => {}
        }
    }

    // oracle: a cell where two distinct functions certify, written by hand (cell [0, 0.2]^3). Planes a = 0.06 - x,
    // b = (x + y + z - 0.12) / sqrt(3), c = x - 0.13; the solid s = min(b, max(a, c)): an outside corner cut at
    // x + y + z = 0.12, then a gap slab 0.06 < x < 0.13. The facets are its zero set in the cell. The other function
    // max(min(a, b), c) is the same solid: it differs from the first only where c > b, and there both are positive (at
    // (0.2, 0, 0): 0.046 and 0.07), so its zero set and the plane it selects on each facet are the same and it certifies
    // too. Only the value tells them apart, and where they differ the distance to the drawn faces is c (the c face is
    // the nearest; the b plane has no face past x = 0.06), so the points that separate the two pick the second form,
    // which is what the edge rule gives. The independent check
    // is tests/oracles/plane_cell_two_functions.py (a grid of 81^3 points on the unit-scale copy, no code of this
    // crate): the two differ at 1297 points with 0 sign mismatches and |f| >= 0.072 there (0.014 at this scale, over
    // EPS_SEAM / 4); each selects all three planes on its zero set; the ordering a < b < c occurs (least gap 0.024) and
    // the two absent orderings sit at -0.013 and -0.017, beyond EPS_SEAM / 4, so the cell is not refused. On a < b < c
    // the first picks b and the second c. The count is 2, so the build splits the cell instead of keeping a record
    #[test]
    fn a_cell_where_two_distinct_functions_certify_is_split() {
        const R3: f64 = 1.732_050_807_568_877_2;
        let fa = |x: DVec3| 0.06 - x.x;
        let fb = |x: DVec3| (x.x + x.y + x.z - 0.12) / R3;
        let fc = |x: DVec3| x.x - 0.13;
        let f1 = |x: DVec3| fb(x).min(fa(x).max(fc(x)));
        let f2 = |x: DVec3| fa(x).min(fb(x)).max(fc(x));
        let (lo, hi) = (DVec3::ZERO, DVec3::splat(0.2));
        let p = |x: f64, y: f64, z: f64| DVec3::new(x, y, z);
        let tri = |a: DVec3, b: DVec3, c: DVec3, want: DVec3| {
            let f = Face::new(a, b, c);
            if f.n.dot(want) > 0.0 {
                f
            } else {
                Face::new(a, c, b)
            }
        };
        let nb = DVec3::ONE / R3;
        let mut faces = quad_to(
            p(0.0, 0.12, 0.0),
            p(0.06, 0.06, 0.0),
            p(0.06, 0.0, 0.06),
            p(0.0, 0.0, 0.12),
            nb,
        )
        .to_vec();
        faces.extend(quad_to(
            p(0.06, 0.06, 0.0),
            p(0.06, 0.2, 0.0),
            p(0.06, 0.2, 0.2),
            p(0.06, 0.0, 0.2),
            -DVec3::X,
        ));
        faces.push(tri(
            p(0.06, 0.06, 0.0),
            p(0.06, 0.0, 0.2),
            p(0.06, 0.0, 0.06),
            -DVec3::X,
        ));
        faces.extend(quad_to(
            p(0.13, 0.0, 0.0),
            p(0.13, 0.2, 0.0),
            p(0.13, 0.2, 0.2),
            p(0.13, 0.0, 0.2),
            DVec3::X,
        ));
        let facets = facets_in(&faces, lo, hi);
        assert_eq!(facets.len(), 3, "three groups");
        let planes: Vec<Plane> = {
            group(cell_polys(&faces, lo, hi), lo, hi)
                .iter()
                .map(|g| g.plane)
                .collect()
        };
        let mut recs = make_records(&planes, &facets, &[], lo, hi, max_el(hi - lo))
            .expect("a record from the edge rule");
        assert_eq!(recs.len(), 2, "no outline, both associations of the chain");
        let rec = recs.remove(0);
        certify(&rec, &facets, &faces, lo, hi).expect("the edge rule's record certifies");
        // A record's planes are its groups' planes quantised, each moved at most pb = position_bound(h) inside the cell,
        // and max / min are 1-Lipschitz in each term, so |s - f| <= pb for the function f the record stands for. A
        // record is told apart from f1 and f2 only where |f1 - f2| > 2 pb; elsewhere the two are indistinguishable.
        let pb = position_bound(max_el(hi - lo));
        let n = 81;
        let apart: Vec<DVec3> = (0..n * n * n)
            .map(|t| {
                let (i, j, k) = (t / (n * n), (t / n) % n, t % n);
                lo + (hi - lo) * DVec3::new(f64::from(i), f64::from(j), f64::from(k))
                    / f64::from(n - 1)
            })
            .filter(|x| (f1(*x) - f2(*x)).abs() > 2.0 * pb)
            .collect();
        eprintln!(
            "two functions: pb {pb:.4e}, points of 81^3 where |f1 - f2| > 2 pb: {}",
            apart.len()
        );
        assert!(!apart.is_empty(), "no point tells f1 from f2");
        // the 5^3 grid used elsewhere has no such point here: on it the two combines are indistinguishable
        let g5 = grid(lo, hi);
        let g5_apart = g5
            .iter()
            .filter(|x| (f1(**x) - f2(**x)).abs() > 2.0 * pb)
            .count();
        assert_eq!(
            g5_apart, 0,
            "the 5^3 grid separates f1 and f2 at {g5_apart} points"
        );
        let near = |r: &PlaneRecord, f: &dyn Fn(DVec3) -> f64| {
            apart.iter().all(|x| (r.s(*x) - f(*x)).abs() <= pb)
        };
        // oracle: the unsigned distance to the drawn faces, by brute force over every triangle (closest point on a
        // triangle by its Voronoi regions, Ericson 2005 5.1.5), with no plane, group or combine code of this module
        let tri_dist = |x: DVec3, t: &[DVec3; 3]| -> f64 {
            let (a, b, c) = (t[0], t[1], t[2]);
            let (ab, ac, ap) = (b - a, c - a, x - a);
            let (d1, d2) = (ab.dot(ap), ac.dot(ap));
            if d1 <= 0.0 && d2 <= 0.0 {
                return (x - a).length();
            }
            let bp = x - b;
            let (d3, d4) = (ab.dot(bp), ac.dot(bp));
            if d3 >= 0.0 && d4 <= d3 {
                return (x - b).length();
            }
            let vc = d1 * d4 - d3 * d2;
            if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
                return (x - (a + ab * (d1 / (d1 - d3)))).length();
            }
            let cp = x - c;
            let (d5, d6) = (ab.dot(cp), ac.dot(cp));
            if d6 >= 0.0 && d5 <= d6 {
                return (x - c).length();
            }
            let vb = d5 * d2 - d1 * d6;
            if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
                return (x - (a + ac * (d2 / (d2 - d6)))).length();
            }
            let va = d3 * d6 - d5 * d4;
            if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
                let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
                return (x - (b + (c - b) * w)).length();
            }
            let den = 1.0 / (va + vb + vc);
            (x - (a + ab * (vb * den) + ac * (vc * den))).length()
        };
        let dist = |x: DVec3| {
            faces
                .iter()
                .map(|f| tri_dist(x, &f.v))
                .fold(f64::INFINITY, f64::min)
        };
        // on every separating point the second form is the distance and the first is not
        for x in &apart {
            let d = dist(*x);
            assert!(
                (f2(*x) - d).abs() <= 1e-12,
                "f2 {} vs distance {d} at {x:?}",
                f2(*x)
            );
            assert!(
                (f1(*x) - d).abs() > 2.0 * pb,
                "f1 {} vs distance {d} at {x:?}",
                f1(*x)
            );
            let s = rec.s(*x);
            assert!(
                s > 0.0 && (s - d).abs() <= pb,
                "the edge rule's record {:?} gives {s} against the distance {d} at {x:?}",
                rec.combine
            );
        }
        // every certifying combine is one of the two hand forms, each exactly once
        let (mut is1, mut is2, mut other) = (0, 0, Vec::new());
        for cb in all_combines(3) {
            let alt = PlaneRecord {
                combine: cb,
                ..rec.clone()
            };
            if certify(&alt, &facets, &faces, lo, hi).is_ok() {
                if near(&alt, &f1) {
                    is1 += 1;
                } else if near(&alt, &f2) {
                    is2 += 1;
                } else {
                    other.push(cb);
                }
            }
        }
        eprintln!("two functions: certifying as f1 {is1}, as f2 {is2}, other {other:?}");
        assert!(
            is1 == 1 && is2 == 1 && other.is_empty(),
            "f1 {is1} f2 {is2} other {other:?}"
        );
        let k = certifying_functions(&rec, &facets, &faces, lo, hi, &mut NearCounts::default())
            .expect("orderings in the cell");
        assert_eq!(k, 2, "{k} distinct functions certify");
        // refused by name whichever end of the chain has the lower number
        for (gs, order) in in_every_order(&group(cell_polys(&faces, lo, hi), lo, hi)) {
            let why = cell_sheet(&faces, lo, hi)
                .record(&gs, &mut NearCounts::default())
                .map_err(Unmade::why);
            assert_eq!(
                why.as_ref().map_err(String::as_str).err(),
                Some("2 distinct functions certify"),
                "order {order:?}: {why:?}"
            );
        }
        let b = build_cell(&faces, &[], lo, hi, 0);
        eprintln!("two functions: build {:?}", b.stats());
        assert!(
            !matches!(b, Built::Record(_)),
            "the root must not keep a record: {:?}",
            b.stats()
        );
    }

    /// oracle: integer arithmetic. a = 2^53 - 1 and b = 2^52 + 3 are exact in f64 and their product fits i128, so
    /// p + e must equal a x b exactly as integers (p and e are integers here: |e| >= 1 is below 2^53).
    #[test]
    fn two_product_is_exact_against_integers() {
        for (a, b) in [
            ((1i64 << 53) - 1, (1i64 << 52) + 3),
            (987_654_321_987, 123_456_789_123),
            (-(1i64 << 50) - 7, 3_000_000_019),
            // both operands with a full 53-bit mantissa (odd, between 2^52 and 2^53): with the split constant one power
            // of two low (2^26 + 1) the high halves carry 27 bits, their product needs up to 54 and rounds, and e is
            // off for these three (found by an exact-rational search over random odd operands; about 1 in 6 such pairs
            // is off, structured ones such as (2^53 - 1)(2^53 - 3) are not)
            (8_014_687_441_826_739, 6_902_491_098_965_293),
            (7_617_391_788_518_457, 8_252_212_815_878_517),
            (-6_213_613_670_442_315, 7_063_079_316_197_149),
        ] {
            let (p, e) = two_product(a as f64, b as f64);
            assert_eq!(
                p as i128 + e as i128,
                i128::from(a) * i128::from(b),
                "{a} x {b}: p {p} e {e}"
            );
        }
    }

    // oracle (closed form, by hand): m(h) = min(EPS_SEAM / 4, 5.5e-3 h). At h = 0.25, 5.5e-3 x 0.25 = 1.375e-3 < 2.5e-3;
    // at h = 1, 5.5e-3 > 2.5e-3 so the cap; the cap is reached at h = 2.5e-3 / 5.5e-3 = 0.4545. The quantisation bound
    // pb(h) = 1.3642e-3 h is at most m(h) / 4 below the cap (1.3642e-3 / 5.5e-3 = 0.248) and passes it above
    // h = 2.5e-3 / 4 / 1.3642e-3 = 0.458.
    #[test]
    fn the_margin_is_linear_in_h_up_to_its_cap() {
        assert!((margin(0.25) - 1.375e-3).abs() < 1e-18, "{}", margin(0.25));
        assert_eq!(margin(1.0), 2.5e-3);
        assert!((margin(0.01) - 5.5e-5).abs() < 1e-19, "{}", margin(0.01));
        assert!(margin(0.45) < EPS_SEAM / 4.0 && margin(0.46) == EPS_SEAM / 4.0);
        for h in [1e-4, 1e-3, 0.0047, 0.0375, 0.25, 0.3, 0.45, 0.458] {
            assert!(
                position_bound(h) <= margin(h) / 4.0,
                "h {h}: pb {} m {}",
                position_bound(h),
                margin(h)
            );
        }
        assert!(position_bound(0.47) > margin(0.47) / 4.0);
    }

    /// Every bit of a grouping: per group its plane and its polygons' vertices, in order.
    fn group_bits(gs: &[Group]) -> Vec<u64> {
        gs.iter()
            .flat_map(|g| {
                let mut v = vec![g.plane.n.x, g.plane.n.y, g.plane.n.z, g.plane.d];
                for p in &g.polys {
                    v.push(f64::from(u32::try_from(p.len()).expect("small")));
                    v.extend(p.iter().flat_map(|x| [x.x, x.y, x.z]));
                }
                v
            })
            .map(f64::to_bits)
            .collect()
    }

    /// The polygons of `faces` in the box, in the faces' order, as the build hands them to [`group`].
    fn polys_in(faces: &[Face], lo: DVec3, hi: DVec3) -> Vec<(Vec<DVec3>, DVec3)> {
        cell_polys(faces, lo, hi)
    }

    /// The tip of a 45 degree square pyramid (base [0, 2]^2, apex (1, 1, 1)) and a box of edge 0.0047 around it, off
    /// the split grid: the apex leaf of the census scene.
    fn apex_leaf() -> (Vec<Face>, DVec3, DVec3) {
        let p = |x: f64, y: f64, z: f64| DVec3::new(x, y, z);
        let v = [
            p(0., 0., 0.),
            p(2., 0., 0.),
            p(2., 2., 0.),
            p(0., 2., 0.),
            p(1., 1., 1.),
        ];
        let faces = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
            .iter()
            .map(|t: &[usize; 3]| Face::new(v[t[0]], v[t[1]], v[t[2]]))
            .collect();
        let lo = p(0.9981, 0.9973, 0.9969);
        (faces, lo, lo + DVec3::splat(0.0047))
    }

    // the grouping is a function of the polygons as a set: reversing, rotating or swapping neighbours in the input gives
    // the same groups bit for bit (planes and polygons in order). Scenes with equal-area pieces (a quad's two triangles)
    // are included, where an input-index tie-break would order them by position in the input.
    #[test]
    fn grouping_does_not_depend_on_the_facet_order() {
        let (apex, alo, ahi) = apex_leaf();
        let (llo, lhi) = LAYER_CELL;
        let mut x = layer(0.0123, true);
        x.extend(quad(
            DVec3::new(-1.0, 0.0371, -1.0),
            DVec3::new(-1.0, 0.0371, 2.0),
            DVec3::new(2.0, 0.0371, 2.0),
            DVec3::new(2.0, 0.0371, -1.0),
        ));
        let flat = quad(
            DVec3::new(-1.0, -1.0, 0.1),
            DVec3::new(2.0, -1.0, 0.1),
            DVec3::new(2.0, 2.0, 0.1),
            DVec3::new(-1.0, 2.0, 0.1),
        )
        .to_vec();
        let scenes: Vec<(&str, Vec<Face>, DVec3, DVec3)> = vec![
            (
                "fold",
                fold(60.0, true),
                DVec3::new(0.0, -0.125, -0.125),
                DVec3::new(0.25, 0.125, 0.125),
            ),
            (
                "box on floor",
                box_on_floor(false),
                DVec3::splat(-0.1),
                DVec3::splat(0.1),
            ),
            ("flat", flat, DVec3::ZERO, DVec3::splat(0.25)),
            ("X", x, llo, lhi),
            ("apex leaf", apex, alo, ahi),
        ];
        let mut compared = 0;
        for (name, faces, lo, hi) in &scenes {
            let polys = polys_in(faces, *lo, *hi);
            assert!(polys.len() >= 2, "{name}: {} polygons", polys.len());
            let want = group_bits(&group(polys.clone(), *lo, *hi));
            let n = polys.len();
            let mut perms: Vec<Vec<usize>> = vec![(0..n).rev().collect()];
            for k in 1..n {
                perms.push((0..n).map(|i| (i + k) % n).collect());
            }
            perms.push(
                (0..n)
                    .map(|i| {
                        if i % 2 == 0 {
                            (i + 1).min(n - 1)
                        } else {
                            i - 1
                        }
                    })
                    .collect(),
            );
            for perm in &perms {
                let q: Vec<_> = perm.iter().map(|&i| polys[i].clone()).collect();
                assert_eq!(
                    group_bits(&group(q, *lo, *hi)),
                    want,
                    "{name}: order {perm:?}"
                );
                compared += 1;
            }
        }
        assert!(compared >= 10, "{compared} orders compared");
    }

    // group() is a function of its arguments: the apex leaf's grouping after building a cell of another size equals a
    // fresh one bit for bit (a margin kept from the last build would read the other cell's h)
    #[test]
    fn grouping_after_building_another_cell_is_bit_equal() {
        let (faces, lo, hi) = apex_leaf();
        // the leaf's own margin, m(0.0047) = 2.585e-5, keeps the pyramid's 4 faces apart (45 degree creases); a margin
        // read from a larger cell (1.1e-3 to 2.5e-3) merges them
        assert_eq!(group(polys_in(&faces, lo, hi), lo, hi).len(), 4);
        let fresh = group_bits(&group(polys_in(&faces, lo, hi), lo, hi));
        assert!(!fresh.is_empty());
        for (other, olo, ohi) in [
            (
                fold(60.0, true),
                DVec3::new(0.0, -0.125, -0.125),
                DVec3::new(0.25, 0.125, 0.125),
            ),
            (box_on_floor(false), DVec3::splat(-0.1), DVec3::splat(0.1)),
        ] {
            let b = build_cell(&other, &[], olo, ohi, 0);
            assert!(b.stats().records > 0, "{:?}", b.stats());
            assert_eq!(group_bits(&group(polys_in(&faces, lo, hi), lo, hi)), fresh);
        }
    }

    /// A square pyramid with its tip at `t` and slope `k` (its 4 faces fall by `k` per unit outward), as 4 triangles.
    fn pyramid(t: DVec3, k: f64) -> Vec<Face> {
        let c = [
            DVec3::new(1.0, 1.0, -k),
            DVec3::new(-1.0, 1.0, -k),
            DVec3::new(-1.0, -1.0, -k),
            DVec3::new(1.0, -1.0, -k),
        ]
        .map(|v| v + t);
        (0..4).map(|i| Face::new(t, c[i], c[(i + 1) % 4])).collect()
    }

    /// A ridge along `u` through `c` and its two sides, falling by `down[0]` and `down[1]` degrees from the plane with
    /// normal `n`, long enough to leave any cell of the tests. `up`: the sides rise instead (a valley), facing the same way.
    fn ridge(c: DVec3, u: DVec3, n: DVec3, down: [f64; 2], up: bool) -> Vec<Face> {
        let w = n.cross(u);
        let mut f = Vec::new();
        for (side, deg) in [(1.0, down[0]), (-1.0, down[1])] {
            let (s, k) = alice_det_math::sin_cos64(f64::to_radians(deg));
            let d = w * (side * k) + n * if up { s } else { -s };
            let (a, b) = (c - u, c + u);
            f.extend(quad_to(a, b, b + d, a + d, n));
        }
        f
    }

    /// A cell whose wall z = `lo.z` the crest of a ridge passes by `height`, 50 degrees between its sides.
    fn ridge_at_the_wall(height: f64, up: bool) -> (Vec<Face>, DVec3, DVec3) {
        let (lo, hi) = (DVec3::splat(-0.0625), DVec3::splat(0.0625));
        let z = if up { hi.z - height } else { lo.z + height };
        let c = DVec3::new(0.0071, -0.0043, z);
        (ridge(c, DVec3::Y, DVec3::Z, [20.0, 30.0], up), lo, hi)
    }

    // a fold of 50 degrees whose crease passes the cell's wall by 0.5 m or 0.9 m: both sides lie within the margin of one
    // plane, which then crosses the whole cell. The two sides are tried as two planes, and the record is the fold: its
    // zero set is within T of the sheet by the sides' own formulas, and every sheet point of the cell within T of it.
    // Which side is convex is read from a point more than m off the other plane. The farthest one is
    // height sin(50) / sin(20) = 2.24 height off, so the crease must pass the wall by 0.45 m; below that the cell splits
    #[test]
    fn a_fold_cut_by_a_wall_is_two_planes() {
        let mut points = 0;
        for up in [false, true] {
            let h = 0.125;
            for height in [0.5 * margin(h), 0.9 * margin(h)] {
                let (f, lo, hi) = ridge_at_the_wall(height, up);
                let gs = groups_in(&f, lo, hi);
                assert_eq!(gs.len(), 1, "the margin merges the two sides");
                let (b, _, jc) = build_cell_census(&f, &[], lo, hi, 0, D_MAX);
                let want = RegroupCounts {
                    tried: 1,
                    certified: 1,
                    ..RegroupCounts::default()
                };
                assert_eq!(jc.regroup, want, "height {height:e}, up {up}");
                assert_eq!(jc.certify_splits, 0, "height {height:e}, up {up}");
                let Built::Record(r) = &b else {
                    panic!("height {height:e}, up {up}: no record at the root");
                };
                assert_eq!(r.planes.len(), 2);
                let t = edge_band(h);
                let c = f[0].v[0] + DVec3::Y;
                // the sides as rays from the crease in the plane across it
                let rays = [(1.0, 20.0), (-1.0, 30.0)].map(|(side, deg): (f64, f64)| {
                    let (s, k) = alice_det_math::sin_cos64(deg.to_radians());
                    DVec3::new(side * k, 0.0, if up { s } else { -s })
                });
                // quad_to starts at c - u, whatever its winding: check the crease point before using it
                assert!(
                    (c - DVec3::new(0.0071, -0.0043, c.z)).length() < 1e-12,
                    "{c:?}"
                );
                for x in zero_points(r, lo, hi) {
                    let q = DVec3::new(x.x - c.x, 0.0, x.z - c.z);
                    let d = rays
                        .map(|e| (q - e * q.dot(e).law_max(0.0)).length())
                        .into_iter()
                        .fold(f64::INFINITY, law_min_f64);
                    assert!(d <= t, "zero set {d:e} off the fold at {x:?}");
                    points += 1;
                }
                for e in rays {
                    for k in 0..=8 {
                        for y in [-0.05, 0.0, 0.05] {
                            let x =
                                c + e * (height / e.z.abs() * f64::from(k) / 8.0) + DVec3::Y * y;
                            let d = dist_to_zero_set(r, x);
                            assert!(d <= t, "the fold at {x:?} is {d:e} off the record");
                            points += 1;
                        }
                    }
                }
            }
        }
        assert!(points > 4 * 54, "{points} points");
    }

    // the same fold below 0.45 m: no point tells the convex side, so the try has no record and the cell splits, into
    // records only
    #[test]
    fn a_fold_too_low_to_read_its_side_splits() {
        for up in [false, true] {
            let (f, lo, hi) = ridge_at_the_wall(0.4 * margin(0.125), up);
            let (b, _, jc) = build_cell_census(&f, &[], lo, hi, 0, D_MAX);
            let (st, c) = (b.stats(), jc.regroup);
            assert!(matches!(b, Built::Split(_)), "up {up}: {st:?}");
            assert!(
                st.errors == 0 && st.records > 0,
                "up {up}: {st:?}, {:?}",
                error_texts(&b)
            );
            assert!(c.no_record > 0 && c.certified > 0, "up {up}: {c:?}");
        }
    }

    /// The texts of the error leaves of `b`.
    fn error_texts(b: &Built) -> Vec<String> {
        let mut out = Vec::new();
        errors_of(b, &mut out);
        out
    }

    // a try that fails leaves the first refusal as it was, and the split: a pyramid's tip past the wall by 0.9 m takes 4
    // planes, one more than a record holds. At the finest cell the error names the zero set, not the planes
    #[test]
    fn a_failed_second_try_keeps_the_first_refusal() {
        let (lo, hi) = (DVec3::splat(-0.0625), DVec3::splat(0.0625));
        let tip = DVec3::new(0.0071, -0.0043, lo.z + 0.9 * margin(0.125));
        let f = pyramid(tip, 0.5);
        assert_eq!(groups_in(&f, lo, hi).len(), 1, "the margin merges the tip");
        let (b, _, jc) = build_cell_census(&f, &[], lo, hi, 0, 0);
        let want = RegroupCounts {
            tried: 1,
            apex: 1,
            ..RegroupCounts::default()
        };
        assert_eq!(jc.regroup, want);
        let Built::Error(why) = &b else {
            panic!("expected the first refusal, got {b:?}");
        };
        assert!(why.starts_with("extra zero set"), "{why}");
        let (b, _, jc) = build_cell_census(&f, &[], lo, hi, 0, D_MAX);
        let c = jc.regroup;
        assert!(matches!(b, Built::Split(_)), "the cell splits");
        assert_eq!(
            c.tried,
            c.certified + c.apex + c.parallel + c.no_record + c.certificate + c.functions
        );
    }

    // taking a group apart joins two polygons only below the least angle AND within the position bound: folds around the angle,
    // flat layers closer than the distance and farther than twice it
    #[test]
    fn ungrouping_keeps_the_angle_and_the_distance() {
        let h = 0.125;
        let (pb, smin) = (position_bound(h), sin_theta_min(edge_band(h), h));
        let (lo, hi) = (DVec3::splat(-0.0625), DVec3::splat(0.0625));
        let parts = |f: &[Face]| {
            let gs = groups_in(f, lo, hi);
            assert_eq!(gs.len(), 1, "one group at the margin");
            ungroup(&gs[0], h).len()
        };
        for (k, want) in [(0.5, 1), (0.95, 1), (1.05, 2), (4.0, 2)] {
            // a crease 0.3 pb above the wall z = lo.z, the sides turned by k smin in all: each strip is lower than pb
            let deg = 0.5 * alice_det_math::asin64(k * smin).to_degrees();
            let c = DVec3::new(0.0, 0.0, lo.z + 0.3 * pb);
            assert_eq!(
                parts(&ridge(c, DVec3::Y, DVec3::Z, [deg, deg], false)),
                want,
                "{k} of the least sine"
            );
        }
        for (k, want) in [(0.9, 1), (2.1, 2)] {
            // two flat sheets k pb apart, facing the same way: any plane between them is within k pb of both, and none is
            // within k pb / 2
            let mut f = layer(0.0, true);
            f.extend(layer(k * pb, true));
            assert_eq!(parts(&f), want, "{k} pb apart");
        }
    }

    // the near-ordering counts are a value of each build: building A and then B gives B the counts of a fresh B. Under
    // the margin m(h) a near ordering needs two planes within m of each other over a whole cell, which a sweep of 178
    // scenes (folds 10..170 degrees, slabs and same-facing layer pairs with gaps 1e-5..1e-2, box_on_floor, pyramids)
    // found only at shallow pyramid tips (slope 0.1): those three tips see 2 each, every other scene 0. The scenes are
    // those three; all must see some, or the comparison has nothing to tell apart.
    #[test]
    fn two_builds_do_not_mix_their_near_counts() {
        let (lo, hi) = (DVec3::splat(-0.05), DVec3::splat(0.05));
        let seeing: Vec<(Vec<Face>, NearCounts)> = [
            DVec3::new(0.013, 0.007, 0.004),
            DVec3::new(0.0021, -0.0033, 0.0011),
            DVec3::new(-0.017, 0.011, -0.006),
        ]
        .into_iter()
        .map(|tip| {
            let f = pyramid(tip, 0.1);
            let nc = build_cell_counted(&f, &[], lo, hi, 0, D_MAX).1;
            eprintln!("near counts: tip {tip:?} {nc:?}");
            (f, nc)
        })
        .filter(|(_, nc)| nc.seen > 0)
        .collect();
        assert_eq!(
            seeing.len(),
            3,
            "{} scenes with near orderings",
            seeing.len()
        );
        for (a, (fa, ca)) in seeing.iter().enumerate() {
            for (fb, cb) in seeing.iter().skip(a + 1) {
                let after_a = {
                    let _ = build_cell_counted(fa, &[], lo, hi, 0, D_MAX);
                    build_cell_counted(fb, &[], lo, hi, 0, D_MAX).1
                };
                assert_eq!(after_a, *cb);
                assert_eq!(build_cell_counted(fa, &[], lo, hi, 0, D_MAX).1, *ca);
            }
        }
    }
}
