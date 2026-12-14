//! Building the kink cells of a sheet and writing the ASKC sidecar ([`super::kink`]), shared by every builder.
//!
//! Input: the sheet's own local mesh (vertices, faces in winding order, the builder's rim edges = its `d_b` boundary,
//! the slab `H`) and the built [`Sheet`] (its levels and stored `s` nodes). The normals are derived here, one definition
//! for every builder (Bærentzen & Aanæs): face normal = normalized `cross(v1 - v0, v2 - v0)`; edge pseudonormal = the sum
//! of the adjacent faces' normals (a boundary edge has one), per face by the opposite corner; vertex pseudonormal = the
//! corner-angle-weighted sum of the incident faces' normals (both unnormalized, as the builder holds them).
//!
//! Two covers, both chosen by shape (no sampling):
//! - `d_b` cells: every cell of the answering level the rim crosses (each rim segment walked at `h_min / 8`, with its
//!   ends), and its 26 neighbours on that level.
//! - s cells: every triangle is rasterised into the cells of every level whose brick is active (triangle-box
//!   separating-axis test). For a surface cell with stored corner values `s_i`, every face `f` crossing it gives
//!   `dev_f = max_i |s_i - n_f.(node_i - a_f)|` (trilinear reproduces the plane, so `|interp(x)| <= dev_f` for `x` on
//!   `f` in the cell; `s_i` are the stored values, so the quantisation is already inside `dev_f`) and `g_f = sum_k min(n_fk lo_k, n_fk hi_k)` (`lo`, `hi`: the min / max of the cell's 4 edge
//!   differences over `h` per axis, the bounds of the interpolant's gradient), and the cell is an s cell when for
//!   some `f` `g_f <= 0` or `dev_f / g_f > eps`: the interpolant's zero may lie farther than `eps` from the surface.
//!
//! References per cell (centre `c`, diagonal `D`, `d_c` = distance from `c` to the sheet, `rho` = distance from `c` to
//! the rim): triangles whose bounding sphere (centroid, farthest corner) reaches within `R1 = d_c + D`; for `d_b`
//! cells also the rim segments whose sphere reaches within `R1 + min(rho + R1, H)`. Every triangle and rim segment the
//! exact value of any point of the cell can use is among them.

use crate::compiled::real::{law_max_f64, law_min_f64, LawMinMax};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Write};

use glam::DVec3;

use super::kink::{CELL_ATTR, CELL_DB, CELL_S};
use super::{Sheet, BRICK};

/// One sheet's own mesh, as its builder holds it.
#[derive(Debug, Clone, Copy)]
pub struct SheetGeom<'a> {
    /// Vertices (world mm).
    pub verts: &'a [DVec3],
    /// Faces in winding order (the face normal's side).
    pub faces: &'a [[u32; 3]],
    /// The builder's rim edges (its `d_b` boundary), any vertex order.
    pub rim: &'a [[u32; 2]],
    /// The slab `H` of the inside `d_b`.
    pub slab: f64,
    /// Per face: the corner UVs, when the sheet carries UV channels (the march takes them in flagged cells).
    pub uv: Option<&'a [[[f64; 2]; 3]]>,
    /// Per face: the corner author normals, when the sheet carries them.
    pub nrm: Option<&'a [[[f64; 3]; 3]]>,
}

/// What [`kink_sheet`] found, for the build report.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KinkStats {
    /// Surface cells (summed over levels).
    pub surface: usize,
    /// s cells.
    pub s_cells: usize,
    /// Of them, cells flagged because the slope bound was not positive.
    pub s_slope_le0: usize,
    /// `d_b` cells.
    pub db_cells: usize,
    /// Cells with both the `d_b` and the s flag.
    pub both: usize,
    /// Attribute cells (exact UV / author normal, around the seams).
    pub attr_cells: usize,
    /// References (triangles and segments).
    pub refs: usize,
}

/// A sheet's kink cells in file form (the ASKC v2 record of one sheet).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct KinkRecord {
    slab: f64,
    origin: DVec3,
    verts: Vec<[f32; 3]>,
    vn: Vec<[f32; 3]>,
    rim_v: Vec<bool>,
    faces: Vec<[u32; 3]>,
    fnorm: Vec<[f32; 3]>,
    rim_mask: Vec<u32>,
    epn: Vec<[[f32; 3]; 3]>,
    face_uv: Vec<[[f32; 2]; 3]>,
    face_nrm: Vec<[[f32; 3]; 3]>,
    segs: Vec<[u32; 2]>,
    /// Per level: (brick, mask, first) in brick order.
    levels: Vec<Vec<(u32, [u32; 16], u32)>>,
    /// (off, ntri, nseg, flags).
    cells: Vec<(u32, u16, u16, u32)>,
    refs: Vec<u32>,
}

impl KinkRecord {
    /// Of the cells carrying any bit of `flags`: how many there are and how many triangle and segment references they
    /// hold. In the ASKC file a cell entry takes 12 bytes and a reference 4, so `12 * cells + 4 * refs` is what those
    /// cells cost in the sidecar (a plane record that covers them stands for these bytes).
    #[must_use]
    pub fn flagged_cells(&self, flags: u32) -> (usize, usize) {
        self.cells
            .iter()
            .filter(|c| c.3 & flags != 0)
            .fold((0, 0), |(n, r), c| {
                (n + 1, r + usize::from(c.1) + usize::from(c.2))
            })
    }
}

const fn key(a: u32, b: u32) -> (u32, u32) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Distance from `p` to the triangle `a b c` (Ericson, Real-Time Collision Detection 5.1.5).
pub(super) fn closest_dist(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> f64 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length();
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return (p - (a + ab * (d1 / (d1 - d3)))).length();
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return (p - (a + ac * (d2 / (d2 - d6)))).length();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return (p - (b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))))).length();
    }
    let den = 1.0 / (va + vb + vc);
    (p - (a + ab * (vb * den) + ac * (vc * den))).length()
}

fn seg_dist(q: DVec3, a: DVec3, b: DVec3) -> f64 {
    let e = b - a;
    let ee = e.length_squared();
    let t = if ee > 0.0 {
        ((q - a).dot(e) / ee).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (q - (a + e * t)).length()
}

/// Triangle vs axis-aligned cube (centre `c`, half size `e`), separating axes (Akenine-Möller).
fn tri_box(v: [DVec3; 3], c: DVec3, e: f64) -> bool {
    let [a, b, d] = v.map(|x| x - c);
    for k in 0..3 {
        let (lo, hi) = (
            a[k].law_min(b[k]).law_min(d[k]),
            a[k].law_max(b[k]).law_max(d[k]),
        );
        if lo > e || hi < -e {
            return false;
        }
    }
    let n = (v[1] - v[0]).cross(v[2] - v[0]);
    if a.dot(n).abs() > e * n.abs().element_sum() + 1e-12 {
        return false;
    }
    for ed in [v[1] - v[0], v[2] - v[1], v[0] - v[2]] {
        for k in 0..3 {
            let mut u = DVec3::ZERO;
            u[k] = 1.0;
            let ax = u.cross(ed);
            if ax == DVec3::ZERO {
                continue;
            }
            let (pa, pb, pd) = (a.dot(ax), b.dot(ax), d.dot(ax));
            let r = e * ax.abs().element_sum();
            if pa.law_min(pb).law_min(pd) > r + 1e-12 || pa.law_max(pb).law_max(pd) < -r - 1e-12 {
                return false;
            }
        }
    }
    true
}

/// The normals of [module docs](self): face normals, edge pseudonormals by the opposite corner, vertex pseudonormals.
#[must_use]
pub fn derived_normals(geom: &SheetGeom) -> (Vec<DVec3>, Vec<[DVec3; 3]>, Vec<DVec3>) {
    let (vs, fs) = (geom.verts, geom.faces);
    let fnrm: Vec<DVec3> = fs
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| vs[i as usize]);
            (b - a).cross(c - a).normalize()
        })
        .collect();
    let mut en: BTreeMap<(u32, u32), DVec3> = BTreeMap::new();
    let mut vn = vec![DVec3::ZERO; vs.len()];
    for (i, t) in fs.iter().enumerate() {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *en.entry(key(a, b)).or_insert(DVec3::ZERO) += fnrm[i];
        }
        for j in 0..3 {
            let e1 = vs[t[(j + 1) % 3] as usize] - vs[t[j] as usize];
            let e2 = vs[t[(j + 2) % 3] as usize] - vs[t[j] as usize];
            let ang =
                alice_det_math::acos64((e1.dot(e2) / (e1.length() * e2.length())).clamp(-1.0, 1.0));
            vn[t[j] as usize] += ang * fnrm[i];
        }
    }
    let epn: Vec<[DVec3; 3]> = fs
        .iter()
        .map(|t| core::array::from_fn(|j| en[&key(t[(j + 1) % 3], t[(j + 2) % 3])]))
        .collect();
    (fnrm, epn, vn)
}

/// The level's active brick number at brick coordinates `b`, if any.
fn brick_at(lv: &super::Level, b: [i64; 3]) -> Option<usize> {
    if b.iter()
        .zip(lv.nb.iter())
        .any(|(&x, &n)| x < 0 || x >= i64::from(n))
    {
        return None;
    }
    let (x, y, z) = (b[0] as usize, b[1] as usize, b[2] as usize);
    let k = lv.index[(x * lv.nb[1] as usize + y) * lv.nb[2] as usize + z];
    (k >= 0).then_some(k as usize)
}

const fn floor_div(a: i64, b: i64) -> i64 {
    a.div_euclid(b)
}

/// Mark every cell of the answering level that `edges` cross (each walked at `h_min / 8`, with its ends), and its 26
/// neighbours on that level, with `flag` (each cell keeps the index of its active brick, found when it is marked).
fn mark_x1(
    cells: &mut KinkCells,
    vs: &[DVec3],
    levels: &[super::Level],
    edges: &[[u32; 2]],
    flag: u32,
) {
    if edges.is_empty() {
        return;
    }
    let b = BRICK as i64;
    let hmin = levels
        .iter()
        .map(|l| f64::from(l.h))
        .fold(f64::INFINITY, law_min_f64);
    for e in edges {
        let (pa, pb) = (vs[e[0] as usize], vs[e[1] as usize]);
        let n = (((pb - pa).length() / (hmin / 8.0)).ceil() as usize + 1).max(2);
        for i in 0..n {
            let p = pa + (pb - pa) * (i as f64 / (n - 1) as f64);
            for (li, lv) in levels.iter().enumerate() {
                let (h, lo) = (f64::from(lv.h), lv.lo.as_dvec3());
                let u = ((p - lo) / h).floor();
                let g = [u.x as i64, u.y as i64, u.z as i64];
                if brick_at(lv, g.map(|x| floor_div(x, b))).is_none() {
                    continue;
                }
                let prior = levels[..li].iter().any(|m| {
                    let w = ((p - m.lo.as_dvec3()) / (f64::from(m.h) * BRICK as f64)).floor();
                    brick_at(m, [w.x as i64, w.y as i64, w.z as i64]).is_some()
                });
                if prior {
                    continue;
                }
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            let gg = [g[0] + dx, g[1] + dy, g[2] + dz];
                            if let Some(k) = brick_at(lv, gg.map(|x| floor_div(x, b))) {
                                cells.entry((li, gg)).or_insert((k, 0)).1 |= flag;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// (level, cell) -> (the index of the cell's active brick on that level, the cell's flags): a cell enters only when its
/// brick is active, and its brick index is taken then, so every later reader has it without looking it up again.
type KinkCells = BTreeMap<(usize, [i64; 3]), (usize, u32)>;

/// One entry of [`KinkCells`] taken out of the map: ((level, cell), (brick index, flags)).
type KinkCell = ((usize, [i64; 3]), (usize, u32));

/// Edge (sorted vertex pair) -> its faces, each with the corners of the edge's two vertices.
type EdgeFaces = BTreeMap<(u32, u32), Vec<(usize, usize, usize)>>;

/// The attribute seams of a sheet: interior edges (two faces) whose faces carry different corner UVs or author normals
/// at one of the edge's vertices (by more than 1e-6).
#[must_use]
pub fn seams(geom: &SheetGeom) -> Vec<[u32; 2]> {
    if geom.uv.is_none() && geom.nrm.is_none() {
        return Vec::new();
    }
    // (edge) -> [(face, corner of a, corner of b)]
    let mut by_edge: EdgeFaces = BTreeMap::new();
    for (f, t) in geom.faces.iter().enumerate() {
        for j in 0..3 {
            let (a, c) = (t[j], t[(j + 1) % 3]);
            let (ka, kb, ja, jb) = if a < c {
                (a, c, j, (j + 1) % 3)
            } else {
                (c, a, (j + 1) % 3, j)
            };
            by_edge.entry((ka, kb)).or_default().push((f, ja, jb));
        }
    }
    let differ = |f0: usize, c0: usize, f1: usize, c1: usize| {
        let uv = geom
            .uv
            .is_some_and(|u| (0..2).any(|k| (u[f0][c0][k] - u[f1][c1][k]).abs() > 1e-6));
        let nr = geom
            .nrm
            .is_some_and(|n| (0..3).any(|k| (n[f0][c0][k] - n[f1][c1][k]).abs() > 1e-6));
        uv || nr
    };
    by_edge
        .into_iter()
        .filter(|(_, fs)| {
            fs.len() == 2
                && (differ(fs[0].0, fs[0].1, fs[1].0, fs[1].1)
                    || differ(fs[0].0, fs[0].2, fs[1].0, fs[1].2))
        })
        .map(|((a, c), _)| [a, c])
        .collect()
}

/// Build one sheet's kink cells ([module docs](self)). `None` when the sheet has no flagged cell.
#[must_use]
pub fn kink_sheet(geom: &SheetGeom, sheet: &Sheet, eps: f64) -> (Option<KinkRecord>, KinkStats) {
    let (vs, fs) = (geom.verts, geom.faces);
    let nf = fs.len();
    let mut st = KinkStats::default();
    if nf == 0 {
        return (None, st);
    }
    let (fnrm, epn, vn) = derived_normals(geom);
    let rimset: BTreeSet<(u32, u32)> = geom.rim.iter().map(|e| key(e[0], e[1])).collect();
    let mut rim_v = vec![false; vs.len()];
    for e in geom.rim {
        rim_v[e[0] as usize] = true;
        rim_v[e[1] as usize] = true;
    }
    let levels = &sheet.levels;
    let b = BRICK as i64;
    // d_b cells: X+1 around the rim
    let mut cells: KinkCells = BTreeMap::new();
    mark_x1(&mut cells, vs, levels, geom.rim, CELL_DB);
    // attribute cells: X+1 around the seams (interior edges whose two faces disagree on a shared corner's UV or author
    // normal): there the interpolated attribute blends the two sides, so the march takes the exact closest point's
    mark_x1(&mut cells, vs, levels, &seams(geom), CELL_ATTR);
    // s cells: the raster of every triangle, flagged by the position bound
    mark_s_cells(&mut cells, &mut st, vs, fs, &fnrm, levels, &|_| eps);
    if cells.is_empty() {
        return (None, st);
    }
    // order: level, active brick, cell
    let mut cl: Vec<KinkCell> = cells.into_iter().collect();
    cl.sort_by_key(|&((li, g), (k, _))| {
        let cc = g.map(|q| q - floor_div(q, b) * b);
        (li, k, cc)
    });
    // references
    let tc: Vec<DVec3> = fs
        .iter()
        .map(|t| t.map(|i| vs[i as usize]).iter().sum::<DVec3>() / 3.0)
        .collect();
    let tr: Vec<f64> = fs
        .iter()
        .zip(&tc)
        .map(|(t, c)| {
            t.iter()
                .map(|&i| (vs[i as usize] - *c).length())
                .fold(0.0, law_max_f64)
        })
        .collect();
    let segs: Vec<[u32; 2]> = geom.rim.to_vec();
    let mut rec = KinkRecord {
        slab: geom.slab,
        ..KinkRecord::default()
    };
    let mut refs = Vec::new();
    let mut recs = Vec::new();
    let mut lvrec: Vec<BTreeMap<usize, Vec<(usize, usize)>>> = vec![BTreeMap::new(); levels.len()];
    for (i, &((li, g), (k, _))) in cl.iter().enumerate() {
        let cc = g.map(|q| q - floor_div(q, b) * b);
        lvrec[li]
            .entry(k)
            .or_default()
            .push(((cc[0] * 64 + cc[1] * 8 + cc[2]) as usize, i));
    }
    let mut first_of: BTreeMap<(usize, usize), u32> = BTreeMap::new();
    for (li, bricks) in lvrec.iter().enumerate() {
        for (k, list) in bricks {
            first_of.insert((li, *k), recs.len() as u32);
            for &(_, i) in list {
                let ((li2, g), (_, flags)) = cl[i];
                let lv = &levels[li2];
                let h = f64::from(lv.h);
                let c = lv.lo.as_dvec3()
                    + (DVec3::new(g[0] as f64, g[1] as f64, g[2] as f64) + 0.5) * h;
                let dd = h * 3f64.sqrt();
                let dc = fs
                    .iter()
                    .map(|t| {
                        closest_dist(c, vs[t[0] as usize], vs[t[1] as usize], vs[t[2] as usize])
                    })
                    .fold(f64::INFINITY, law_min_f64);
                let r1 = dc + dd;
                let tl: Vec<u32> = (0..nf)
                    .filter(|&j| (tc[j] - c).length() <= r1 + tr[j])
                    .map(|j| j as u32)
                    .collect();
                let sl: Vec<u32> = if flags & CELL_DB != 0 {
                    let rho = segs
                        .iter()
                        .map(|e| seg_dist(c, vs[e[0] as usize], vs[e[1] as usize]))
                        .fold(f64::INFINITY, law_min_f64);
                    let r2 = r1 + (rho + r1).law_min(geom.slab);
                    segs.iter()
                        .enumerate()
                        .filter(|(_, e)| {
                            let (pa, pb) = (vs[e[0] as usize], vs[e[1] as usize]);
                            ((pa + pb) / 2.0 - c).length() <= r2 + (pa - pb).length() / 2.0
                        })
                        .map(|(j, _)| j as u32)
                        .collect()
                } else {
                    Vec::new()
                };
                recs.push((refs.len() as u32, tl.len() as u16, sl.len() as u16, flags));
                refs.extend(tl);
                refs.extend(sl);
            }
        }
    }
    for (li, bricks) in lvrec.iter().enumerate() {
        let mut lvl = Vec::new();
        for (k, list) in bricks {
            let mut m = [0u32; 16];
            for &(cidx, _) in list {
                m[cidx / 32] |= 1 << (cidx % 32);
            }
            lvl.push((*k as u32, m, first_of[&(li, *k)]));
        }
        rec.levels.push(lvl);
    }
    let org = vs
        .iter()
        .fold(DVec3::INFINITY, |a, v| a.law_min(*v))
        .floor();
    rec.origin = org;
    rec.verts = vs.iter().map(|v| (*v - org).as_vec3().to_array()).collect();
    rec.vn = vn.iter().map(|v| v.as_vec3().to_array()).collect();
    rec.rim_v = rim_v;
    rec.faces = fs.to_vec();
    rec.fnorm = fnrm.iter().map(|v| v.as_vec3().to_array()).collect();
    rec.rim_mask = fs
        .iter()
        .map(|t| {
            u32::from(rimset.contains(&key(t[0], t[1])))
                | (u32::from(rimset.contains(&key(t[1], t[2]))) << 1)
                | (u32::from(rimset.contains(&key(t[2], t[0]))) << 2)
        })
        .collect();
    rec.epn = epn
        .iter()
        .map(|e| e.map(|v| v.as_vec3().to_array()))
        .collect();
    rec.face_uv = geom
        .uv
        .map(|u| u.iter().map(|t| t.map(|c| c.map(|x| x as f32))).collect())
        .unwrap_or_default();
    rec.face_nrm = geom
        .nrm
        .map(|u| u.iter().map(|t| t.map(|c| c.map(|x| x as f32))).collect())
        .unwrap_or_default();
    rec.segs = segs;
    st.s_cells = recs.iter().filter(|r| r.3 & CELL_S != 0).count();
    st.db_cells = recs.iter().filter(|r| r.3 & CELL_DB != 0).count();
    st.both = recs
        .iter()
        .filter(|r| r.3 & (CELL_DB | CELL_S) == CELL_DB | CELL_S)
        .count();
    st.attr_cells = recs.iter().filter(|r| r.3 & CELL_ATTR != 0).count();
    st.refs = refs.len();
    rec.cells = recs;
    rec.refs = refs;
    (Some(rec), st)
}

/// The s cells of a sheet: every surface cell whose trilinear `s` may put its zero farther than `eps_at(h)` from the
/// faces crossing it (the position bound of the module doc; `h` the level's cell size), flagged in `cells` with
/// [`CELL_S`]; counts into `st`.
fn mark_s_cells(
    cells: &mut KinkCells,
    st: &mut KinkStats,
    vs: &[DVec3],
    fs: &[[u32; 3]],
    fnrm: &[DVec3],
    levels: &[super::Level],
    eps_at: &dyn Fn(f64) -> f64,
) {
    let b = BRICK as i64;
    for (li, lv) in levels.iter().enumerate() {
        let (h, lo) = (f64::from(lv.h), lv.lo.as_dvec3());
        let eps = eps_at(h);
        // cell -> (its active brick, the faces whose triangle meets it)
        let mut pairs: BTreeMap<[i64; 3], (usize, Vec<usize>)> = BTreeMap::new();
        for (f, t) in fs.iter().enumerate() {
            let v = t.map(|i| vs[i as usize]);
            let mn = ((v[0].law_min(v[1]).law_min(v[2]) - lo) / h).floor();
            let mx = ((v[0].law_max(v[1]).law_max(v[2]) - lo) / h).floor();
            for x in mn.x as i64..=mx.x as i64 {
                for y in mn.y as i64..=mx.y as i64 {
                    for z in mn.z as i64..=mx.z as i64 {
                        let g = [x, y, z];
                        let Some(k) = brick_at(lv, g.map(|q| floor_div(q, b))) else {
                            continue;
                        };
                        let c = lo + (DVec3::new(x as f64, y as f64, z as f64) + 0.5) * h;
                        if tri_box(v, c, h / 2.0) {
                            pairs.entry(g).or_insert_with(|| (k, Vec::new())).1.push(f);
                        }
                    }
                }
            }
        }
        st.surface += pairs.len();
        let ch = &lv.channels[0];
        for (g, &(k, ref flist)) in &pairs {
            let row = ch.rows[k];
            if row < 0 {
                // a surface cell whose brick stores no s: no certified bound, flag it
                cells.entry((li, *g)).or_insert((k, 0)).1 |= CELL_S;
                st.s_slope_le0 += 1;
                continue;
            }
            let r = row as usize;
            let (sc, off) = (f64::from(ch.scale[r]), f64::from(ch.offset[r]));
            let cc = g.map(|q| q - floor_div(q, b) * b);
            let mut s8 = [0.0f64; 8];
            let mut nodes = [DVec3::ZERO; 8];
            for (i, (sv, nd)) in s8.iter_mut().zip(nodes.iter_mut()).enumerate() {
                let (dx, dy, dz) = ((i >> 2) & 1, (i >> 1) & 1, i & 1);
                let n = super::NODES;
                let qi = r * n * n * n
                    + ((cc[0] as usize + dx) * n + cc[1] as usize + dy) * n
                    + cc[2] as usize
                    + dz;
                *sv = f64::from(ch.q[qi]) * sc + off;
                *nd = lo
                    + DVec3::new(
                        (g[0] + dx as i64) as f64,
                        (g[1] + dy as i64) as f64,
                        (g[2] + dz as i64) as f64,
                    ) * h;
            }
            let at = |dx: usize, dy: usize, dz: usize| s8[(dx << 2) | (dy << 1) | dz];
            let mut glo = [f64::INFINITY; 3];
            let mut ghi = [f64::NEG_INFINITY; 3];
            for u in 0..2 {
                for w in 0..2 {
                    let d = [
                        (at(1, u, w) - at(0, u, w)) / h,
                        (at(u, 1, w) - at(u, 0, w)) / h,
                        (at(u, w, 1) - at(u, w, 0)) / h,
                    ];
                    for k3 in 0..3 {
                        glo[k3] = glo[k3].law_min(d[k3]);
                        ghi[k3] = ghi[k3].law_max(d[k3]);
                    }
                }
            }
            let mut flag = false;
            let mut slope = false;
            for &f in flist {
                let n = fnrm[f];
                let a = vs[fs[f][0] as usize];
                let dev = s8
                    .iter()
                    .zip(&nodes)
                    .map(|(sv, nd)| (sv - n.dot(*nd - a)).abs())
                    .fold(0.0, law_max_f64);
                let gf: f64 = (0..3)
                    .map(|k3| (n[k3] * glo[k3]).law_min(n[k3] * ghi[k3]))
                    .sum();
                if gf <= 0.0 {
                    flag = true;
                    slope = true;
                } else if dev / gf > eps {
                    flag = true;
                }
            }
            if flag {
                cells.entry((li, *g)).or_insert((k, 0)).1 |= CELL_S;
                if slope {
                    st.s_slope_le0 += 1;
                }
            }
        }
    }
}

/// The box of level cell `g` (the cell's integer coordinates on its level).
///
/// Per axis `lo = f64(level.lo) + f64(g) * f64(level.h)` (the product rounded, then the sum) and
/// `hi = lo + f64(level.h)`. Every record cell is built and read back in this box, so the plane codes stored for it
/// decode to the same bits in the builder and in a reader. Every step is exact in f64 for a level that passes
/// [`super::build::level_grid_exact`] (about `|L| / h < 2^29`); a sheet refuses a level past it by name.
#[must_use]
pub fn cell_box(lv: &super::Level, g: [i64; 3]) -> (DVec3, DVec3) {
    let h = f64::from(lv.h);
    let lo = lv.lo.as_dvec3() + DVec3::new(g[0] as f64, g[1] as f64, g[2] as f64) * h;
    (lo, lo + DVec3::splat(h))
}

/// The level cell of cell `cell` (`x * 64 + y * 8 + z`) of active brick `brick`, `None` when the level has no such
/// active brick or the cell number is past the brick.
#[must_use]
pub fn brick_cell(lv: &super::Level, brick: usize, cell: usize) -> Option<[i64; 3]> {
    let b = BRICK;
    if cell >= b * b * b {
        return None;
    }
    let p = lv
        .index
        .iter()
        .position(|&k| usize::try_from(k).ok() == Some(brick))?;
    let (n1, n2) = (lv.nb[1] as usize, lv.nb[2] as usize);
    let bxyz = [p / (n1 * n2), (p / n2) % n1, p % n2];
    let cxyz = [cell / (b * b), (cell / b) % b, cell % b];
    Some([0, 1, 2].map(|i| (bxyz[i] * b + cxyz[i]) as i64))
}

/// A sheet's record cells, the cells a plane record covers.
///
/// Every s cell and every `d_b` cell around the rim, as (level, active brick, level cell), in level, brick, cell order
/// (the order of the ASKC and ASPL indexes). An s cell is a surface cell whose trilinear `s` may put its zero farther
/// than `position_bound(h)` ([`super::plane_cell::position_bound`]) from a face crossing it, `h` the cell's own level
/// size (or whose `s` slope along a face normal may be `<= 0`): the bound a record holds its own planes to. So in
/// every surface cell left to the interpolation, the zero lies within `position_bound(h)` of the surface, and the two
/// sides of a face between a record cell and an interpolated cell disagree by at most `2 position_bound(h)`: a sign
/// change taken there lies within that distance of the surface (a constant cover tolerance above the record's bound
/// leaves interpolated cells whose zero misses the surface by more, and a record face beside one makes a false zero).
#[must_use]
pub fn record_cells(geom: &SheetGeom, sheet: &Sheet) -> Vec<(usize, usize, [i64; 3])> {
    if geom.faces.is_empty() {
        return Vec::new();
    }
    let (fnrm, _, _) = derived_normals(geom);
    let mut cells: KinkCells = BTreeMap::new();
    let mut st = KinkStats::default();
    mark_x1(&mut cells, geom.verts, &sheet.levels, geom.rim, CELL_DB);
    mark_s_cells(
        &mut cells,
        &mut st,
        geom.verts,
        geom.faces,
        &fnrm,
        &sheet.levels,
        &super::plane_cell::position_bound,
    );
    let b = BRICK as i64;
    let mut out: Vec<(usize, usize, [i64; 3])> = cells
        .into_iter()
        .filter(|(_, (_, flags))| flags & (CELL_S | CELL_DB) != 0)
        .map(|((li, g), (k, _))| (li, k, g))
        .collect();
    out.sort_by_key(|&(li, k, g)| (li, k, g.map(|q| q - floor_div(q, b) * b)));
    out
}

/// The boxes (lower corner, size) of a sheet's s cells, the cells where the trilinear `s` cannot follow the surface
/// within `eps` (the ASKC kink cover). In level, cell order.
#[must_use]
pub fn s_cell_boxes(geom: &SheetGeom, sheet: &Sheet, eps: f64) -> Vec<(DVec3, f64)> {
    if geom.faces.is_empty() {
        return Vec::new();
    }
    let (fnrm, _, _) = derived_normals(geom);
    let mut cells: KinkCells = BTreeMap::new();
    let mut st = KinkStats::default();
    mark_s_cells(
        &mut cells,
        &mut st,
        geom.verts,
        geom.faces,
        &fnrm,
        &sheet.levels,
        &|_| eps,
    );
    cells
        .keys()
        .map(|&(li, g)| {
            let lv = &sheet.levels[li];
            (cell_box(lv, g).0, f64::from(lv.h))
        })
        .collect()
}

/// The boxes (lower corner, size) of the s cells a plane record covers, in level, cell order.
///
/// The rule is [`record_cells`]'s: the trilinear `s` cannot follow the surface within `position_bound(h)` of the
/// cell's level.
#[must_use]
pub fn record_s_cell_boxes(geom: &SheetGeom, sheet: &Sheet) -> Vec<(DVec3, f64)> {
    if geom.faces.is_empty() {
        return Vec::new();
    }
    let (fnrm, _, _) = derived_normals(geom);
    let mut cells: KinkCells = BTreeMap::new();
    let mut st = KinkStats::default();
    mark_s_cells(
        &mut cells,
        &mut st,
        geom.verts,
        geom.faces,
        &fnrm,
        &sheet.levels,
        &super::plane_cell::position_bound,
    );
    cells
        .keys()
        .map(|&(li, g)| {
            let lv = &sheet.levels[li];
            (cell_box(lv, g).0, f64::from(lv.h))
        })
        .collect()
}

/// Write the ASKC v4 sidecar (v2 plus per sheet the attribute flags and per face the corner UVs / author normals, and
/// this crate's semantics identifier after the version).
///
/// One record per sheet of the ASHF file, in file order, each with its slab and level count (a `None` record: the
/// sheet has no flagged cell, written as empty levels).
pub fn write_askc<W: Write>(
    w: &mut W,
    sheets: &[(Option<KinkRecord>, f64, usize)],
) -> io::Result<u64> {
    write_askc_with_provenance(w, sheets, &crate::provenance::Provenance::sdf())
}

/// [`write_askc`] with the caller's semantics identifier in the header.
///
/// # Errors
///
/// As [`write_askc`].
pub fn write_askc_with_provenance<W: Write>(
    w: &mut W,
    sheets: &[(Option<KinkRecord>, f64, usize)],
    provenance: &crate::provenance::Provenance,
) -> io::Result<u64> {
    let mut n = 0u64;
    let mut put = |w: &mut W, b: &[u8]| -> io::Result<()> {
        n += b.len() as u64;
        w.write_all(b)
    };
    put(w, &super::kink::ASKC_MAGIC)?;
    put(w, &super::kink::ASKC_VERSION.to_le_bytes())?;
    put(
        w,
        &provenance.slot_for(crate::provenance::StoredForm::KinkCells),
    )?;
    put(w, &(sheets.len() as u32).to_le_bytes())?;
    for (rec, slab, nlev) in sheets {
        let Some(r) = rec else {
            put(w, &(*slab as f32).to_le_bytes())?;
            for _ in 0..3 {
                put(w, &0f64.to_le_bytes())?;
            }
            put(w, &0u32.to_le_bytes())?;
            for _ in 0..3 {
                put(w, &0u32.to_le_bytes())?;
            }
            put(w, &(*nlev as u32).to_le_bytes())?;
            for _ in 0..*nlev {
                put(w, &0u32.to_le_bytes())?;
            }
            put(w, &0u32.to_le_bytes())?;
            put(w, &0u32.to_le_bytes())?;
            continue;
        };
        put(w, &(r.slab as f32).to_le_bytes())?;
        for x in [r.origin.x, r.origin.y, r.origin.z] {
            put(w, &x.to_le_bytes())?;
        }
        let attr = u32::from(!r.face_uv.is_empty()) | (u32::from(!r.face_nrm.is_empty()) << 1);
        put(w, &attr.to_le_bytes())?;
        put(w, &(r.verts.len() as u32).to_le_bytes())?;
        for ((v, vn), rim) in r.verts.iter().zip(&r.vn).zip(&r.rim_v) {
            for x in v.iter().chain(vn) {
                put(w, &x.to_le_bytes())?;
            }
            put(w, &u32::from(*rim).to_le_bytes())?;
        }
        put(w, &(r.faces.len() as u32).to_le_bytes())?;
        for (fi, (((f, nrm), m), e)) in r
            .faces
            .iter()
            .zip(&r.fnorm)
            .zip(&r.rim_mask)
            .zip(&r.epn)
            .enumerate()
        {
            for x in f {
                put(w, &x.to_le_bytes())?;
            }
            for x in nrm {
                put(w, &x.to_le_bytes())?;
            }
            put(w, &m.to_le_bytes())?;
            for x in e.iter().flatten() {
                put(w, &x.to_le_bytes())?;
            }
            if let Some(t) = r.face_uv.get(fi) {
                for x in t.iter().flatten() {
                    put(w, &x.to_le_bytes())?;
                }
            }
            if let Some(t) = r.face_nrm.get(fi) {
                for x in t.iter().flatten() {
                    put(w, &x.to_le_bytes())?;
                }
            }
        }
        put(w, &(r.segs.len() as u32).to_le_bytes())?;
        for s in &r.segs {
            put(w, &s[0].to_le_bytes())?;
            put(w, &s[1].to_le_bytes())?;
        }
        put(w, &(r.levels.len() as u32).to_le_bytes())?;
        for lv in &r.levels {
            put(w, &(lv.len() as u32).to_le_bytes())?;
            for (bk, m, first) in lv {
                put(w, &bk.to_le_bytes())?;
                for x in m {
                    put(w, &x.to_le_bytes())?;
                }
                put(w, &first.to_le_bytes())?;
            }
        }
        put(w, &(r.cells.len() as u32).to_le_bytes())?;
        for (off, nt, ns, fl) in &r.cells {
            put(w, &off.to_le_bytes())?;
            put(w, &nt.to_le_bytes())?;
            put(w, &ns.to_le_bytes())?;
            put(w, &fl.to_le_bytes())?;
        }
        put(w, &(r.refs.len() as u32).to_le_bytes())?;
        for x in &r.refs {
            put(w, &x.to_le_bytes())?;
        }
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sheet_field::kink::KinkSheet;

    #[test]
    fn flagged_cells_by_hand() {
        // oracle, counted by hand from the cell table (off, ntri, nseg, flags):
        //   c0 = (0, 2, 1, S)      c1 = (3, 1, 0, DB)      c2 = (4, 0, 2, S | DB)      c3 = (6, 3, 0, ATTR)
        // S: c0 + c2 -> 2 cells, 2 + 1 + 0 + 2 = 5 refs   DB: c1 + c2 -> 2 cells, 1 + 0 + 2 = 3 refs
        // S | DB: c0 + c1 + c2 -> 3 cells, 6 refs         ATTR: c3 -> 1 cell, 3 refs   none (0): 0 cells
        let rec = KinkRecord {
            cells: vec![
                (0, 2, 1, CELL_S),
                (3, 1, 0, CELL_DB),
                (4, 0, 2, CELL_S | CELL_DB),
                (6, 3, 0, CELL_ATTR),
            ],
            ..KinkRecord::default()
        };
        assert_eq!(rec.flagged_cells(CELL_S), (2, 5));
        assert_eq!(rec.flagged_cells(CELL_DB), (2, 3));
        assert_eq!(rec.flagged_cells(CELL_S | CELL_DB), (3, 6));
        assert_eq!(rec.flagged_cells(CELL_ATTR), (1, 3));
        assert_eq!(rec.flagged_cells(0), (0, 0));
    }

    #[test]
    fn derived_normals_by_hand_and_the_point_evaluator() {
        // oracle: a unit right triangle in z = 0 (normal +z), one rim edge ab (y = 0); by hand: face n = +z, every edge
        // pseudonormal = +z (one face each), vertex pseudonormals = corner angle x +z (pi/2 at a, pi/4 at b and c)
        let verts = [DVec3::ZERO, DVec3::X, DVec3::Y];
        let faces = [[0u32, 1, 2]];
        let rim = [[0u32, 1]];
        let g = SheetGeom {
            verts: &verts,
            faces: &faces,
            rim: &rim,
            slab: 0.1,
            uv: None,
            nrm: None,
        };
        let (fnrm, epn, vn) = derived_normals(&g);
        assert!((fnrm[0] - DVec3::Z).length() < 1e-12);
        assert!(epn[0].iter().all(|e| (*e - DVec3::Z).length() < 1e-12));
        let q = std::f64::consts::FRAC_PI_4;
        for (v, w) in vn.iter().zip([2.0 * q, q, q]) {
            assert!((*v - w * DVec3::Z).length() < 1e-12, "{v}");
        }
        let ks = KinkSheet::from_geom(&g);
        // beyond the rim edge, 0.3 above the plane: s = r.n = 0.3, d_b = in-plane 0.25, distance 0.39051
        let (s, db, ud) = ks
            .eval_all(DVec3::new(0.5, -0.25, 0.3), &[0], &[0])
            .unwrap();
        assert!(
            (s - 0.3).abs() < 1e-12
                && (db - 0.25).abs() < 1e-12
                && (ud - (0.0625f64 + 0.09).sqrt()).abs() < 1e-12,
            "{s} {db} {ud}"
        );
        // inside, 0.05 from the rim, 0.02 below: s = -0.02, d_b = -min(0.05, 0.1 - 0.02) = -0.05
        let (s, db, _) = ks
            .eval_all(DVec3::new(0.3, 0.05, -0.02), &[0], &[0])
            .unwrap();
        assert!(
            (s + 0.02).abs() < 1e-12 && (db + 0.05).abs() < 1e-12,
            "{s} {db}"
        );
        assert!(ks.eval_all(DVec3::ZERO, &[], &[]).is_none());
    }
}
