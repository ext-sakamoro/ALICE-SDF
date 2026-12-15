//! plane_census_diag (measurement only, never landed): plane_census plus leaf widths, depth-6 leaves per root h and
//! the error reasons in full.
//!
//! plane_census <field.ashf> <geom.asgm> [eps]: how the plane records would cover a field's record cells. Per sheet,
//! the record cells (`kink_build::record_cells`: the s cells, where the trilinear `s` cannot follow the surface within
//! `eps`, and the d_b cells around the rim) are built by `plane_file::sheet_cells_to`, the function the ASPL writer
//! builds with (to `PLANE_D_MAX`, default `D_MAX`). Reports, over all sheets: record cells, leaf records, planes,
//! records per plane count (1 / 2 / 3), the deepest split per cell (0..=D_MAX), build errors with their first reasons,
//! the near orderings of the build, the ASKC bytes the records stand for (the same cells' entries and references), and
//! the bytes of the records (5 per surface or rim plane + 1 combine byte per record + 1 rim combine byte per surface
//! plane with rim planes + 1 child mask per split node). The geometry file is the one askc_build reads (ASGM v1 / v2).

use std::io::{BufReader, Read};

use alice_sdf::sheet_field::kink::{CELL_DB, CELL_S};
use alice_sdf::sheet_field::kink_build::{kink_sheet, s_cell_boxes, SheetGeom};
use alice_sdf::sheet_field::plane_cell::{child_box, Built, D_MAX, GROUP_TOL};
use alice_sdf::sheet_field::plane_file::sheet_cells_to;
use alice_sdf::sheet_field::stream::AshfIndex;
use glam::DVec3;
use rayon::prelude::*;

/// Where segment p-q meets triangle a-b-c (Moller-Trumbore with the segment's parameter in [0, 1]), if it does.
fn seg_tri(p: DVec3, q: DVec3, a: DVec3, b: DVec3, c: DVec3) -> Option<DVec3> {
    let d = q - p;
    let (e1, e2) = (b - a, c - a);
    let h = d.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1e-18 {
        return None;
    }
    let f = 1.0 / det;
    let s = p - a;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qv = s.cross(e1);
    let v = f * d.dot(qv);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * e2.dot(qv);
    (0.0..=1.0).contains(&t).then(|| p + d * t)
}

/// Whether two triangles of one sheet that share no vertex cross at a point inside the box lo..hi. Two triangles that
/// are not coplanar meet in a segment whose ends are points where an edge of one pierces the other; the segment, not
/// only its ends, is tested against the box (slab test), so a crossing line that passes through the box with both ends
/// outside it counts.
/// The triangle clipped to the box (Sutherland-Hodgman over the 6 faces), for the independent group count.
fn clip_tri(t: [DVec3; 3], lo: DVec3, hi: DVec3) -> Vec<DVec3> {
    let mut poly = t.to_vec();
    for a in 0..3 {
        for (bound, keep_ge) in [(lo[a], true), (hi[a], false)] {
            let inside = |p: DVec3| {
                if keep_ge {
                    p[a] >= bound
                } else {
                    p[a] <= bound
                }
            };
            let mut out = Vec::new();
            for i in 0..poly.len() {
                let (p, q) = (poly[i], poly[(i + 1) % poly.len()]);
                if inside(p) {
                    out.push(p);
                }
                if inside(p) != inside(q) {
                    let t = (bound - p[a]) / (q[a] - p[a]);
                    out.push(p + (q - p) * t);
                }
            }
            poly = out;
            if poly.is_empty() {
                return poly;
            }
        }
    }
    poly
}

/// Independent count of the planes the mesh shows in a box (not the builder's grouping): the triangles whose clip
/// has area, clustered so a triangle joins a cluster when its normal faces the same way (dot > 0.5) and every clipped
/// vertex lies within GROUP_TOL of the cluster's first plane.
fn plane_groups(tris: &[[DVec3; 3]], lo: DVec3, hi: DVec3) -> usize {
    let mut planes: Vec<(DVec3, f64)> = Vec::new();
    for t in tris {
        let q = clip_tri(*t, lo, hi);
        if q.len() < 3 {
            continue;
        }
        let mut a2 = DVec3::ZERO;
        for i in 1..q.len() - 1 {
            a2 += (q[i] - q[0]).cross(q[i + 1] - q[0]);
        }
        let len = a2.length();
        if len <= 1e-18 {
            continue;
        }
        let n = (t[1] - t[0]).cross(t[2] - t[0]).normalize();
        let hit = planes
            .iter()
            .any(|(m, d)| m.dot(n) > 0.5 && q.iter().all(|v| (m.dot(*v) - d).abs() <= GROUP_TOL));
        if !hit {
            planes.push((n, n.dot(t[0])));
        }
    }
    planes.len()
}

fn crosses_in(t1: [DVec3; 3], t2: [DVec3; 3], lo: DVec3, hi: DVec3) -> bool {
    let mut pts: Vec<DVec3> = Vec::new();
    for (ta, tb) in [(t1, t2), (t2, t1)] {
        for k in 0..3 {
            if let Some(x) = seg_tri(ta[k], ta[(k + 1) % 3], tb[0], tb[1], tb[2]) {
                pts.push(x);
            }
        }
    }
    let Some(&p) = pts.first() else {
        return false;
    };
    // the two pierce points farthest apart are the ends of the crossing segment
    let q = pts
        .iter()
        .copied()
        .max_by(|a, b| {
            (*a - p)
                .length_squared()
                .total_cmp(&(*b - p).length_squared())
        })
        .unwrap_or(p);
    let r = pts
        .iter()
        .copied()
        .max_by(|a, b| {
            (*a - q)
                .length_squared()
                .total_cmp(&(*b - q).length_squared())
        })
        .unwrap_or(q);
    seg_meets_box(q, r, lo, hi)
}

/// Faces by their box on a grid of the smallest record cell edge `cell_e` (the key box), for the crossing count.
///
/// The faces are held on a coarse grid of 2^shift keys a side, sized to the faces' typical key extent, so a face sits
/// in a few coarse cells however small the record cells are (one bucket per key filled the memory on the finest
/// sheets). A query keeps the faces whose key box meets its own, the set a bucket per key gives.
struct FaceIndex {
    cell_e: f64,
    shift: i32,
    boxes: Vec<(glam::IVec3, glam::IVec3)>,
    buckets: std::collections::HashMap<glam::IVec3, Vec<usize>>,
}

impl FaceIndex {
    fn new(tris: impl Iterator<Item = [DVec3; 3]>, cell_e: f64) -> Self {
        let key = |x: DVec3| (x / cell_e).floor().as_ivec3();
        let boxes: Vec<(glam::IVec3, glam::IVec3)> = tris
            .map(|v| (key(v[0].min(v[1]).min(v[2])), key(v[0].max(v[1]).max(v[2]))))
            .collect();
        let mut ext: Vec<i32> = boxes.iter().map(|(a, b)| (*b - *a).max_element()).collect();
        ext.sort_unstable();
        let typical = ext.get(ext.len() / 2).copied().unwrap_or(0).max(1);
        // 2^shift > typical, so a typical face spans at most 2 coarse cells a side
        let shift = (32 - typical.unsigned_abs().leading_zeros()).min(30) as i32;
        let mut buckets: std::collections::HashMap<glam::IVec3, Vec<usize>> =
            std::collections::HashMap::new();
        for (fi, (a, b)) in boxes.iter().enumerate() {
            let (ca, cb) = (*a >> shift, *b >> shift);
            for x in ca.x..=cb.x {
                for y in ca.y..=cb.y {
                    for z in ca.z..=cb.z {
                        buckets
                            .entry(glam::IVec3::new(x, y, z))
                            .or_default()
                            .push(fi);
                    }
                }
            }
        }
        Self {
            cell_e,
            shift,
            boxes,
            buckets,
        }
    }

    /// The faces whose key box meets the key box of [lo, hi), sorted and without repeats. The query box is half-open:
    /// a face lying in the plane x = hi has its key box start at the next key, so it belongs to the cell above.
    fn faces_in(&self, lo: DVec3, hi: DVec3) -> Vec<usize> {
        let key = |x: DVec3| (x / self.cell_e).floor().as_ivec3();
        let (a, b) = (key(lo), key(hi - DVec3::splat(self.cell_e * 1e-9)));
        let (ca, cb) = (a >> self.shift, b >> self.shift);
        let mut fs: Vec<usize> = Vec::new();
        for x in ca.x..=cb.x {
            for y in ca.y..=cb.y {
                for z in ca.z..=cb.z {
                    if let Some(v) = self.buckets.get(&glam::IVec3::new(x, y, z)) {
                        fs.extend(v);
                    }
                }
            }
        }
        fs.sort_unstable();
        fs.dedup();
        fs.retain(|&fi| {
            let (fa, fb) = self.boxes[fi];
            fa.cmple(b).all() && fb.cmpge(a).all()
        });
        fs
    }
}

/// Whether two faces of the index that share no vertex cross inside the closed box lo..hi. A per-cell flag compared
/// with the same cell's build ("no single side"), whose facets are clipped to the closed box: a crossing on the face two
/// cells share touches both and flags both. The census reports cells with a crossing, not crossings, so nothing counts
/// one crossing twice.
fn cell_has_crossing(
    idx: &FaceIndex,
    faces: &[[u32; 3]],
    verts: &[DVec3],
    lo: DVec3,
    hi: DVec3,
) -> bool {
    let fs = idx.faces_in(lo, hi);
    let tri = |i: usize| faces[i].map(|k| verts[k as usize]);
    for (i, &fa) in fs.iter().enumerate() {
        for &fb in &fs[i + 1..] {
            if faces[fa].iter().any(|k| faces[fb].contains(k)) {
                continue;
            }
            if crosses_in(tri(fa), tri(fb), lo, hi) {
                return true;
            }
        }
    }
    false
}

/// Whether the closed segment a..b meets the closed box lo..hi (slab test).
fn seg_meets_box(a: DVec3, b: DVec3, lo: DVec3, hi: DVec3) -> bool {
    let d = b - a;
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for k in 0..3 {
        if d[k] == 0.0 {
            if a[k] < lo[k] || a[k] > hi[k] {
                return false;
            }
        } else {
            let (u, v) = ((lo[k] - a[k]) / d[k], (hi[k] - a[k]) / d[k]);
            t0 = t0.max(u.min(v));
            t1 = t1.min(u.max(v));
            if t0 > t1 {
                return false;
            }
        }
    }
    true
}

fn u32_at(b: &[u8], o: &mut usize) -> u32 {
    let v = u32::from_le_bytes(b[*o..*o + 4].try_into().expect("4 bytes"));
    *o += 4;
    v
}

fn f64_at(b: &[u8], o: &mut usize) -> f64 {
    let v = f64::from_le_bytes(b[*o..*o + 8].try_into().expect("8 bytes"));
    *o += 8;
    v
}

#[derive(Default, Clone)]
struct Tally {
    cells: u64,
    records: u64,
    planes: u64,
    by_planes: [u64; 4],
    by_depth: [u64; 16],
    errors: u64,
    bytes: u64,
    reasons: Vec<String>,
    /// error leaves: (lower corner, size, reason)
    errs: Vec<([f64; 3], f64, String)>,
    /// error leaves with 4 or more independent plane groups, and of them the refused or extra-zero-set ones
    g4: u64,
    g4_refused_or_extra: u64,
    /// error leaves where the builder merged facets of distinct mesh planes into one group and certify then failed
    merged_fail: u64,
    /// leaves (record / empty / error) and the narrowest leaf edge seen
    leaves: u64,
    min_w: f64,
    /// leaves narrower than GROUP_TOL, and how many of them are errors
    narrow: u64,
    narrow_err: u64,
    /// leaves at depth 6, keyed by the root cell edge h (bits)
    d6_by_h: std::collections::BTreeMap<u64, u64>,
    /// error reasons, all of them, counted
    why: std::collections::BTreeMap<String, u64>,
    /// root cells with at least one "no single side" error leaf
    cells_no_side: u64,
    /// one line per root cell: lower corner, edge, proxy flag, independent crossing flag, error reasons
    cell_lines: Vec<String>,
    /// root cells where the sheet's own mesh crosses itself (independent of the build)
    cells_cross: u64,
    /// both / crossing only / no-single-side only
    agree: [u64; 3],
}

impl Tally {
    fn add(&mut self, o: &Self) {
        if o.leaves > 0 {
            self.min_w = if self.leaves == 0 {
                o.min_w
            } else {
                self.min_w.min(o.min_w)
            };
        }
        self.leaves += o.leaves;
        self.narrow += o.narrow;
        self.narrow_err += o.narrow_err;
        self.cells_no_side += o.cells_no_side;
        self.cells_cross += o.cells_cross;
        self.g4 += o.g4;
        self.merged_fail += o.merged_fail;
        self.g4_refused_or_extra += o.g4_refused_or_extra;
        for i in 0..3 {
            self.agree[i] += o.agree[i];
        }
        for (k, v) in &o.d6_by_h {
            *self.d6_by_h.entry(*k).or_default() += v;
        }
        for (k, v) in &o.why {
            *self.why.entry(k.clone()).or_default() += v;
        }
        self.cells += o.cells;
        self.records += o.records;
        self.planes += o.planes;
        self.errors += o.errors;
        self.bytes += o.bytes;
        for i in 0..4 {
            self.by_planes[i] += o.by_planes[i];
        }
        for i in 0..self.by_depth.len() {
            self.by_depth[i] += o.by_depth[i];
        }
        for r in &o.reasons {
            if self.reasons.len() < 8 {
                self.reasons.push(r.clone());
            }
        }
        self.errs.extend(o.errs.iter().cloned());
        self.cell_lines.extend(o.cell_lines.iter().cloned());
    }

    fn leaf(&mut self, lo: DVec3, hi: DVec3, depth: u32, root_h: f64, err: bool) {
        let w = hi.x - lo.x;
        self.leaves += 1;
        self.min_w = if self.leaves == 1 {
            w
        } else {
            self.min_w.min(w)
        };
        if w < GROUP_TOL {
            self.narrow += 1;
            self.narrow_err += u64::from(err);
        }
        if depth == 6 {
            *self.d6_by_h.entry(root_h.to_bits()).or_default() += 1;
        }
    }

    fn walk_d(&mut self, b: &Built, lo: DVec3, hi: DVec3, depth: u32, root_h: f64) {
        match b {
            Built::Split(c) => {
                for (k, x) in c.iter().enumerate() {
                    let (clo, chi) = child_box(lo, hi, k);
                    self.walk_d(x, clo, chi, depth + 1, root_h);
                }
            }
            Built::Error(e) => {
                self.leaf(lo, hi, depth, root_h, true);
                *self.why.entry(e.clone()).or_default() += 1;
            }
            _ => self.leaf(lo, hi, depth, root_h, false),
        }
    }

    fn walk(&mut self, b: &Built, lo: DVec3, hi: DVec3) {
        match b {
            Built::Empty => {}
            Built::Record(r) => {
                self.records += 1;
                self.planes += r.planes.len() as u64;
                self.by_planes[r.planes.len()] += 1;
                // design §2 Bytes: 5 per plane (surface and rim), 1 combine byte for the surface planes, 1 per surface
                // plane that carries rim planes (its rim combine); a rim corner (2 surface + 2 rim planes) is 22
                let rim_combines = (0..r.planes.len())
                    .filter(|&i| r.rim_combine_of(i).is_some())
                    .count() as u64;
                self.bytes += 1 + 5 * (r.planes.len() + r.rims.len()) as u64 + rim_combines;
            }
            Built::Split(c) => {
                self.bytes += 1;
                for (k, x) in c.iter().enumerate() {
                    let (clo, chi) = child_box(lo, hi, k);
                    self.walk(x, clo, chi);
                }
            }
            Built::Error(e) => {
                self.errors += 1;
                self.errs.push((lo.to_array(), hi.x - lo.x, e.clone()));
                if self.reasons.len() < 8 {
                    self.reasons.push(e.clone());
                }
            }
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        return Err("usage: plane_census <field.ashf> <geom.asgm> [eps]".into());
    }
    let eps: f64 = a.get(3).map_or(Ok(0.01), |s| s.parse())?;
    // PLANE_D_MAX: the deepest split for this census (default the build's D_MAX), at most 15
    let d_max: u32 = std::env::var("PLANE_D_MAX")
        .ok()
        .map_or(Ok(D_MAX), |v| v.parse())?
        .min(15);
    let mut fh = BufReader::new(std::fs::File::open(&a[1])?);
    let ix = AshfIndex::scan(&mut fh)?;
    let mut g = Vec::new();
    std::fs::File::open(&a[2])?.read_to_end(&mut g)?;
    if &g[..4] != b"ASGM" {
        return Err("not an ASGM file".into());
    }
    let mut o = 4;
    let gver = u32_at(&g, &mut o);
    let ns = u32_at(&g, &mut o) as usize;
    // the cell and error lines go to their files per sheet, in sheet order (the order the whole-part tally kept), so
    // no part-wide list of lines is held; the sheets are read one at a time below for the same reason
    let mut cells_out = match std::env::var("PLANE_CENSUS_CELLS") {
        Ok(path) => Some((std::io::BufWriter::new(std::fs::File::create(&path)?), path)),
        Err(_) => None,
    };
    let mut errs_out = match std::env::var("PLANE_CENSUS_ERRORS") {
        Ok(path) => Some((std::io::BufWriter::new(std::fs::File::create(&path)?), path)),
        Err(_) => None,
    };
    let (mut n_cell_lines, mut n_errs) = (0usize, 0usize);
    let mut tot = Tally::default();
    // the edge length h of the record cells, counted per cell (the budget is stated at this h)
    let mut cell_h: std::collections::BTreeMap<u64, usize> = std::collections::BTreeMap::new();
    // the ASKC bytes the records stand for: the s cells' entries (12 bytes) and their references (4 bytes each)
    let (mut askc_cells, mut askc_refs) = (0usize, 0usize);
    // near orderings of the build: seen, resolved, refused
    let mut tot_near = [0usize; 3];
    let mut s_cells = 0usize;
    // the largest coordinate magnitude of the part, for the evaluation bound of n.x - d
    let mut max_abs = 0.0f64;
    for si in 0..ns {
        let one = ix.read_sheets(&mut fh, si..si + 1)?;
        let Some(sh) = one.first() else {
            return Err(format!("sheet {si}: not read").into());
        };
        let slab = f64_at(&g, &mut o);
        let nv = u32_at(&g, &mut o) as usize;
        let verts: Vec<DVec3> = (0..nv)
            .map(|_| DVec3::new(f64_at(&g, &mut o), f64_at(&g, &mut o), f64_at(&g, &mut o)))
            .collect();
        max_abs = verts
            .iter()
            .fold(max_abs, |m, v| m.max(v.abs().max_element()));
        let nf = u32_at(&g, &mut o) as usize;
        let faces: Vec<[u32; 3]> = (0..nf)
            .map(|_| [u32_at(&g, &mut o), u32_at(&g, &mut o), u32_at(&g, &mut o)])
            .collect();
        let nr = u32_at(&g, &mut o) as usize;
        let rim: Vec<[u32; 2]> = (0..nr)
            .map(|_| [u32_at(&g, &mut o), u32_at(&g, &mut o)])
            .collect();
        let attr = if gver >= 2 { u32_at(&g, &mut o) } else { 0 };
        if attr & 1 == 1 {
            o += nf * 6 * 8;
        }
        if attr & 2 == 2 {
            o += nf * 9 * 8;
        }
        let geom = SheetGeom {
            verts: &verts,
            faces: &faces,
            rim: &rim,
            slab,
            uv: None,
            nrm: None,
        };
        // the record cells (s cells and the d_b cells around the rim) from the level index, built as the ASPL writer
        // builds them (the same production function), to this census's split depth
        let (cells, near) = sheet_cells_to(&geom, sh, eps, d_max)?;
        // the s cells alone (the cells the trilinear s cannot follow), with their edge length h
        for (_, h) in s_cell_boxes(&geom, sh, eps) {
            s_cells += 1;
            *cell_h.entry(h.to_bits()).or_default() += 1;
        }
        for (t, v) in tot_near.iter_mut().zip(near) {
            *t += v;
        }
        if cells.is_empty() {
            continue;
        }
        if let (Some(rec), _) = kink_sheet(&geom, sh, eps) {
            let (n, r) = rec.flagged_cells(CELL_S | CELL_DB);
            askc_cells += n;
            askc_refs += r;
        }
        let cell_e = cells
            .iter()
            .map(|c| c.hi.x - c.lo.x)
            .fold(f64::INFINITY, f64::min);
        let idx = FaceIndex::new(faces.iter().map(|f| f.map(|i| verts[i as usize])), cell_e);
        let faces_in = |lo: DVec3, hi: DVec3| idx.faces_in(lo, hi);
        let cross_in = |lo: DVec3, hi: DVec3| cell_has_crossing(&idx, &faces, &verts, lo, hi);
        let part: Tally = cells
            .par_iter()
            .map(|c| {
                let mut t = Tally {
                    cells: 1,
                    ..Tally::default()
                };
                t.by_depth[c.built.stats().depth as usize] += 1;
                t.walk(&c.built, c.lo, c.hi);
                // each error leaf with its independent plane-group count (the leaf box is lo..lo + h)
                for (elo, eh, e) in &mut t.errs {
                    let (lo, hi) = (
                        DVec3::from_array(*elo),
                        DVec3::from_array(*elo) + DVec3::splat(*eh),
                    );
                    let tris: Vec<[DVec3; 3]> = faces_in(lo, hi)
                        .into_iter()
                        .map(|i| faces[i].map(|k| verts[k as usize]))
                        .collect();
                    let g = plane_groups(&tris, lo, hi);
                    if e.starts_with("merged group:") {
                        t.merged_fail += 1;
                    }
                    if g >= 4 {
                        t.g4 += 1;
                        if e.contains("refused") || e.contains("extra zero set") {
                            t.g4_refused_or_extra += 1;
                        }
                    }
                    *e = format!("groups {g}: {e}");
                }
                t.walk_d(&c.built, c.lo, c.hi, 0, c.hi.x - c.lo.x);
                let side = t.why.keys().any(|k| k.contains("no single side"));
                let cross = cross_in(c.lo, c.hi);
                t.cells_no_side = u64::from(side);
                t.cells_cross = u64::from(cross);
                t.cell_lines.push(format!(
                    "{} {} {} {} {} {} {}",
                    c.lo.x,
                    c.lo.y,
                    c.lo.z,
                    c.hi.x - c.lo.x,
                    u8::from(side),
                    u8::from(cross),
                    t.why.keys().cloned().collect::<Vec<_>>().join("|")
                ));
                t.agree = [
                    u64::from(side && cross),
                    u64::from(cross && !side),
                    u64::from(side && !cross),
                ];
                t
            })
            .reduce(Tally::default, |mut x, y| {
                x.add(&y);
                x
            });
        tot.add(&part);
        n_cell_lines += tot.cell_lines.len();
        n_errs += tot.errs.len();
        if let Some((w, _)) = cells_out.as_mut() {
            use std::io::Write as _;
            for l in &tot.cell_lines {
                writeln!(w, "{l}")?;
            }
        }
        if let Some((w, _)) = errs_out.as_mut() {
            use std::io::Write as _;
            for (lo, h, e) in &tot.errs {
                writeln!(w, "{} {} {} {} {e}", lo[0], lo[1], lo[2], h)?;
            }
        }
        tot.cell_lines.clear();
        tot.errs.clear();
    }
    if o != g.len() {
        return Err(format!("geometry: {} trailing bytes", g.len() - o).into());
    }
    println!(
        "[plane_census] {ns} sheets: record cells (s and d_b) {}, records {}, planes {}, records by planes 1/2/3 {}/{}/{}, build errors {}, record bytes {}",
        tot.cells, tot.records, tot.planes, tot.by_planes[1], tot.by_planes[2], tot.by_planes[3], tot.errors, tot.bytes
    );
    println!(
        "[plane_census] replaced ASKC: s and d_b cells {askc_cells}, references {askc_refs}, bytes {} (12 per cell + 4 per reference)",
        12 * askc_cells + 4 * askc_refs
    );
    println!(
        "[plane_census] near orderings: seen {}, resolved {}, refused {}",
        tot_near[0], tot_near[1], tot_near[2]
    );
    println!(
        "[plane_census] s cells {s_cells}, s cell h: {}",
        cell_h
            .iter()
            .map(|(b, n)| format!("{} x {n}", f64::from_bits(*b)))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!(
        "[plane_census] D_MAX {d_max}: deepest split per cell 0..{d_max}: {:?}",
        &tot.by_depth[..=d_max as usize]
    );
    println!(
        "[plane_census_diag] leaves {}, narrowest leaf edge {:.6e}, leaves narrower than GROUP_TOL ({GROUP_TOL:.4e}) {} of which errors {}",
        tot.leaves, tot.min_w, tot.narrow, tot.narrow_err
    );
    println!(
        "[plane_census_diag] depth-6 leaves by root cell edge: {}",
        tot.d6_by_h
            .iter()
            .map(|(b, n)| format!("{} x {n}", f64::from_bits(*b)))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!(
        "[plane_census_diag] root cells with a no-single-side error leaf: {}",
        tot.cells_no_side
    );
    println!(
        "[plane_census_diag] root cells where the sheet mesh crosses itself (independent): {}; both {}, crossing only {}, no-single-side only {}",
        tot.cells_cross, tot.agree[0], tot.agree[1], tot.agree[2]
    );
    // evaluation bound (f32 path, gamma_6): e = gamma_6 (|n| |x| + |d|) with |n| = 1, |x| <= sqrt(3) max_abs and
    // |d| <= sqrt(3) max_abs + GROUP_TOL (a fitted plane passes within GROUP_TOL of the part's vertices); the A' margin
    // at the narrowest leaf is m = min(K h, EPS_SEAM / 4) with K = 5.5e-3 (the arm's ARM_K, restated here)
    {
        let u = f64::from(f32::EPSILON) / 2.0;
        let g6 = 6.0 * u / (1.0 - 6.0 * u);
        let xn = 3f64.sqrt() * max_abs;
        let e = g6 * (2.0 * xn + GROUP_TOL);
        let m = (5.5e-3 * tot.min_w).min(alice_sdf::sheet_field::plane_cell::EPS_SEAM / 4.0);
        println!(
            "[plane_census_diag] evaluation bound: max|x| {max_abs:.6e}, gamma_6 {g6:.6e}, e {e:.6e}, narrowest leaf {:.6e}, m(h) {m:.6e}, m/4 {:.6e}, e <= m/4 {}",
            tot.min_w,
            m / 4.0,
            if e <= m / 4.0 { "OK" } else { "FAIL" }
        );
    }
    if let Some((mut w, path)) = cells_out.take() {
        use std::io::Write as _;
        // the whole-part form wrote the lines joined by newlines plus one newline, so an empty list was one newline
        if n_cell_lines == 0 {
            writeln!(w)?;
        }
        w.flush()?;
        println!("[plane_census_diag] {n_cell_lines} root cells written to {path}");
    }
    for (k, v) in &tot.why {
        println!("[plane_census_diag] error reason x {v}: {k}");
    }
    for r in &tot.reasons {
        println!("[plane_census] error: {r}");
    }
    println!(
        "[plane_census_diag] error leaves where a merged group failed certify: {}",
        tot.merged_fail
    );
    println!(
        "[plane_census_diag] error leaves with >= 4 plane groups (independent count): {}, of them refused or extra zero set: {}",
        tot.g4, tot.g4_refused_or_extra
    );
    if let Some((mut w, path)) = errs_out.take() {
        use std::io::Write as _;
        w.flush()?;
        println!("[plane_census] {n_errs} error leaves written to {path}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(x: f64, y: f64, z: f64) -> DVec3 {
        DVec3::new(x, y, z)
    }

    // two triangles of an X (one in z = 0.5, one in y = 0.5) cross along a segment inside the unit box
    #[test]
    fn an_x_crosses_inside_the_box_and_not_in_a_box_beside_it() {
        let a = [v(-1.0, -1.0, 0.5), v(2.0, -1.0, 0.5), v(0.5, 2.0, 0.5)];
        let b = [v(-1.0, 0.5, -1.0), v(2.0, 0.5, -1.0), v(0.5, 0.5, 2.0)];
        assert!(crosses_in(a, b, DVec3::ZERO, DVec3::ONE));
        assert!(!crosses_in(a, b, v(0.0, 0.6, 0.0), v(1.0, 1.0, 1.0)));
    }

    // parallel triangles 0.1 apart, and a fold that meets only at a shared edge's line outside the box: no crossing
    #[test]
    fn parallel_and_separated_triangles_do_not_cross() {
        let a = [v(0.0, 0.0, 0.5), v(1.0, 0.0, 0.5), v(0.0, 1.0, 0.5)];
        let b = [v(0.0, 0.0, 0.6), v(1.0, 0.0, 0.6), v(0.0, 1.0, 0.6)];
        assert!(!crosses_in(a, b, DVec3::ZERO, DVec3::ONE));
        let c = [v(0.0, 0.0, 0.5), v(1.0, 0.0, 0.5), v(0.5, 0.0, 1.0)];
        let d = [v(0.0, 0.2, 0.0), v(1.0, 0.2, 0.0), v(0.5, 0.2, 0.4)];
        assert!(!crosses_in(c, d, DVec3::ZERO, DVec3::ONE));
    }
}

#[cfg(test)]
mod group_count_tests {
    use super::*;

    fn pyramid() -> Vec<[DVec3; 3]> {
        let p = |x: f64, y: f64, z: f64| DVec3::new(x, y, z);
        let v = [
            p(0., 0., 0.),
            p(2., 0., 0.),
            p(2., 2., 0.),
            p(0., 2., 0.),
            p(1., 1., 1.),
        ];
        [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
            .iter()
            .map(|t: &[usize; 3]| [v[t[0]], v[t[1]], v[t[2]]])
            .collect()
    }

    #[test]
    fn the_pyramid_tip_shows_4_groups_a_face_interior_1_a_crease_2() {
        let tris = pyramid();
        let b = |c: DVec3, r: f64| (c - DVec3::splat(r), c + DVec3::splat(r));
        let (lo, hi) = b(DVec3::new(1.0, 1.0, 1.0), 0.01);
        assert_eq!(plane_groups(&tris, lo, hi), 4);
        // the face y = 0 side, x = 1, z = 0.5: on the face (y = z / 1 slope) away from its creases
        let (lo, hi) = b(DVec3::new(1.0, 0.5, 0.5), 0.01);
        assert_eq!(plane_groups(&tris, lo, hi), 1);
        // the crease between faces 0 and 1 at (1.5, 0.5, 0.5)
        let (lo, hi) = b(DVec3::new(1.5, 0.5, 0.5), 0.01);
        assert_eq!(plane_groups(&tris, lo, hi), 2);
        // a box off the mesh
        let (lo, hi) = b(DVec3::new(5.0, 5.0, 5.0), 0.01);
        assert_eq!(plane_groups(&tris, lo, hi), 0);
    }
}

#[cfg(test)]
mod face_index_tests {
    use super::*;

    fn v(x: f64, y: f64, z: f64) -> DVec3 {
        DVec3::new(x, y, z)
    }

    fn index(tris: &[[DVec3; 3]]) -> (FaceIndex, Vec<[u32; 3]>, Vec<DVec3>) {
        let verts: Vec<DVec3> = tris.iter().flatten().copied().collect();
        let faces: Vec<[u32; 3]> = (0..tris.len() as u32)
            .map(|i| [3 * i, 3 * i + 1, 3 * i + 2])
            .collect();
        (FaceIndex::new(tris.iter().copied(), 1.0), faces, verts)
    }

    // cells [0, 1]^3 and [1, 2] x [0, 1]^2 share the plane x = 1 and, with shift 1, one coarse cell. Face 0 lies in
    // that plane; face 1 lies in z = 0.4 across it, and its interior crosses face 0 on the segment x = 1, z = 0.4,
    // y in [0.4, 0.56]. The crossing is on the shared plane: the half-open query gives it to the upper cell only. A
    // query that keeps every face of its coarse cell (no key-box filter) would count it in the lower cell as well
    #[test]
    fn a_crossing_on_the_shared_plane_belongs_to_the_upper_cell_only() {
        let tris = [
            [v(1.0, 0.1, 0.1), v(1.0, 0.9, 0.1), v(1.0, 0.5, 0.9)],
            [v(0.6, 0.4, 0.4), v(1.4, 0.4, 0.4), v(0.9, 0.6, 0.4)],
        ];
        let (idx, faces, verts) = index(&tris);
        assert_eq!(idx.shift, 1);
        let (lo, mid, hi) = (DVec3::ZERO, v(1.0, 1.0, 1.0), v(2.0, 1.0, 1.0));
        let (up_lo, up_hi) = (v(1.0, 0.0, 0.0), hi);
        assert_eq!(idx.faces_in(lo, mid), vec![1]);
        assert_eq!(idx.faces_in(up_lo, up_hi), vec![0, 1]);
        // the pair crosses inside either closed box, so only the face set decides the owner
        assert!(
            crosses_in(tris[0], tris[1], lo, mid) && crosses_in(tris[0], tris[1], up_lo, up_hi)
        );
        assert!(!cell_has_crossing(&idx, &faces, &verts, lo, mid));
        assert!(cell_has_crossing(&idx, &faces, &verts, up_lo, up_hi));
    }

    // two faces that both straddle x = 1 and cross only on a segment lying in x = 1: both cells hold both faces and
    // both flag the crossing (a per-cell flag on closed boxes, as the build clips facets; the census counts cells)
    #[test]
    fn a_crossing_on_the_shared_plane_flags_both_cells() {
        // face 0 lies in z = 0.4 across x = 1; face 1 meets z = 0.4 on x = 1, y 0.375..0.525, so the two cross on
        // x = 1, y 0.4..0.525 only: on the plane the two cells share
        let tris = [
            [v(0.6, 0.4, 0.4), v(1.4, 0.4, 0.4), v(0.9, 0.6, 0.4)],
            [v(0.7, 0.3, 0.1), v(1.3, 0.45, 0.7), v(0.7, 0.6, 0.1)],
        ];
        let (idx, faces, verts) = index(&tris);
        let (lower, upper) = (
            (DVec3::ZERO, v(1.0, 1.0, 1.0)),
            (v(1.0, 0.0, 0.0), v(2.0, 1.0, 1.0)),
        );
        assert_eq!(idx.faces_in(lower.0, lower.1), vec![0, 1]);
        assert_eq!(idx.faces_in(upper.0, upper.1), vec![0, 1]);
        assert!(cell_has_crossing(&idx, &faces, &verts, lower.0, lower.1));
        assert!(cell_has_crossing(&idx, &faces, &verts, upper.0, upper.1));
        // a cell that stops short of x = 1 holds no part of the crossing
        assert!(!cell_has_crossing(
            &idx,
            &faces,
            &verts,
            DVec3::ZERO,
            v(0.99, 1.0, 1.0)
        ));
    }
}
