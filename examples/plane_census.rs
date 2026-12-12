//! plane_census <field.ashf> <geom.asgm> [eps]: how the plane records would cover a field's s cells. Per sheet, every s
//! cell (`kink_build::s_cell_boxes`, the cells where the trilinear `s` cannot follow the surface within `eps`) gets
//! `plane_cell::build_cell` from the sheet's faces near it. Reports, over all sheets: s cells, leaf records, planes,
//! records per plane count (1 / 2 / 3), the deepest split per cell (0..=D_MAX), build errors with their first reasons, and
//! the ASKC bytes the records stand for (the s cells' entries and references), and the bytes of the records (5 per surface or rim plane + 1 combine byte per record + 1 rim combine byte per surface plane
//! with rim planes + 1 child mask per split node). The geometry file is
//! the one askc_build reads (ASGM v1 / v2).

use std::io::{BufReader, Read};

use alice_sdf::sheet_field::kink::CELL_S;
use alice_sdf::sheet_field::kink_build::{kink_sheet, s_cell_boxes, SheetGeom};
use alice_sdf::sheet_field::plane_cell::{build_cell_to, Built, Face, RimSeg, D_MAX};
use alice_sdf::sheet_field::stream::AshfIndex;
use glam::DVec3;
use rayon::prelude::*;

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
}

impl Tally {
    fn add(&mut self, o: &Self) {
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
                let m = 0.5 * (lo + hi);
                for (k, x) in c.iter().enumerate() {
                    let pick = |bit: usize, a: usize| {
                        if k >> bit & 1 == 0 {
                            (lo[a], m[a])
                        } else {
                            (m[a], hi[a])
                        }
                    };
                    let (px, py, pz) = (pick(2, 0), pick(1, 1), pick(0, 2));
                    self.walk(
                        x,
                        DVec3::new(px.0, py.0, pz.0),
                        DVec3::new(px.1, py.1, pz.1),
                    );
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
    let sheets = ix.read_sheets(&mut fh, 0..ns)?;
    let mut tot = Tally::default();
    // the edge length h of the record cells, counted per cell (the budget is stated at this h)
    let mut cell_h: std::collections::BTreeMap<u64, usize> = std::collections::BTreeMap::new();
    // the ASKC bytes the records stand for: the s cells' entries (12 bytes) and their references (4 bytes each)
    let (mut askc_cells, mut askc_refs) = (0usize, 0usize);
    for sh in &sheets {
        let slab = f64_at(&g, &mut o);
        let nv = u32_at(&g, &mut o) as usize;
        let verts: Vec<DVec3> = (0..nv)
            .map(|_| DVec3::new(f64_at(&g, &mut o), f64_at(&g, &mut o), f64_at(&g, &mut o)))
            .collect();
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
        let boxes = s_cell_boxes(&geom, sh, eps);
        for &(_, h) in &boxes {
            *cell_h.entry(h.to_bits()).or_default() += 1;
        }
        if boxes.is_empty() {
            continue;
        }
        if let (Some(rec), _) = kink_sheet(&geom, sh, eps) {
            let (n, r) = rec.flagged_cells(CELL_S);
            askc_cells += n;
            askc_refs += r;
        }
        let fl: Vec<Face> = faces
            .iter()
            .map(|t| {
                Face::new(
                    verts[t[0] as usize],
                    verts[t[1] as usize],
                    verts[t[2] as usize],
                )
            })
            .collect();
        // each rim edge with its one face (the face holding both ends): that face's normal and its third corner
        let segs: Vec<RimSeg> = rim
            .iter()
            .filter_map(|e| {
                let t = faces
                    .iter()
                    .find(|t| t.contains(&e[0]) && t.contains(&e[1]))?;
                let third = *t.iter().find(|&&v| v != e[0] && v != e[1])?;
                let f = Face::new(
                    verts[t[0] as usize],
                    verts[t[1] as usize],
                    verts[t[2] as usize],
                );
                Some(RimSeg {
                    a: verts[e[0] as usize],
                    b: verts[e[1] as usize],
                    n: f.n,
                    inner: verts[third as usize],
                })
            })
            .collect();
        assert_eq!(segs.len(), rim.len(), "a rim edge without its face");
        let part: Tally = boxes
            .par_iter()
            .map(|&(lo, h)| {
                let hi = lo + DVec3::splat(h);
                let near: Vec<Face> = fl
                    .iter()
                    .filter(|f| {
                        let mn = f.v[0].min(f.v[1]).min(f.v[2]);
                        let mx = f.v[0].max(f.v[1]).max(f.v[2]);
                        mn.cmple(hi).all() && mx.cmpge(lo).all()
                    })
                    .copied()
                    .collect();
                let rs: Vec<RimSeg> = segs
                    .iter()
                    .filter(|s| s.a.min(s.b).cmple(hi).all() && s.a.max(s.b).cmpge(lo).all())
                    .copied()
                    .collect();
                let b = build_cell_to(&near, &rs, lo, hi, 0, d_max);
                let mut t = Tally {
                    cells: 1,
                    ..Tally::default()
                };
                t.by_depth[b.stats().depth as usize] += 1;
                t.walk(&b, lo, hi);
                t
            })
            .reduce(Tally::default, |mut x, y| {
                x.add(&y);
                x
            });
        tot.add(&part);
    }
    if o != g.len() {
        return Err(format!("geometry: {} trailing bytes", g.len() - o).into());
    }
    println!(
        "[plane_census] {ns} sheets: s cells {}, records {}, planes {}, records by planes 1/2/3 {}/{}/{}, build errors {}, record bytes {}",
        tot.cells, tot.records, tot.planes, tot.by_planes[1], tot.by_planes[2], tot.by_planes[3], tot.errors, tot.bytes
    );
    println!(
        "[plane_census] replaced ASKC: s cells {askc_cells}, references {askc_refs}, bytes {} (12 per cell + 4 per reference)",
        12 * askc_cells + 4 * askc_refs
    );
    println!(
        "[plane_census] record cell h: {}",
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
    for r in &tot.reasons {
        println!("[plane_census] error: {r}");
    }
    if let Ok(path) = std::env::var("PLANE_CENSUS_ERRORS") {
        let txt = tot.errs.iter().fold(String::new(), |mut acc, (lo, h, e)| {
            use std::fmt::Write as _;
            let _ = writeln!(acc, "{} {} {} {} {e}", lo[0], lo[1], lo[2], h);
            acc
        });
        std::fs::write(&path, txt)?;
        println!(
            "[plane_census] {} error leaves written to {path}",
            tot.errs.len()
        );
    }
    Ok(())
}
