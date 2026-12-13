//! A curved ridge through the plane-record build (step 2 of the SDF-native plan): two cylinders of radius
//! `R = 2` mm mitred at a 60 degree bend (a pipe elbow), so the crease is the ellipse in the mitre plane and the angle
//! between the two sides' normals runs from 0 (at the sides) to 60 degrees (at the outer, convex, and the inner,
//! concave, points). Every root cell (edge `H0 = 0.25` mm, the record level) that the crease passes through is built
//! with [`build_cell`] at the build's [`D_MAX`].
//!
//! Gates: 0 build errors, depth <= [`D_MAX`], and the record bytes (counted as the plane-record file stores them) at
//! most the bound derived below. The bound is computed from the geometry and the constants only, never from the build.
//!
//! # The byte bound (derived before the run)
//!
//! Inputs: `R = 2`, the grouping tolerance `m = EPS_SEAM / 4 = 0.0025`, the root cell edge `H0 = 0.25`.
//!
//! 1. Depth. Inside a cell of edge `s`, the part of one cylinder is grouped into one plane when every vertex is within
//!    `m` of the group's least-squares plane. The facet vertices lie on the cylinder, and any chord of the cylinder
//!    inside the cell is at most the cell diagonal `s sqrt(3)`; the cylinder departs from the plane through that chord
//!    by at most the sagitta `c^2 / (8 R)` (Frisken 2000, depth from feature size). So one plane per side holds once
//!    `3 s^2 / (8 R) <= m`, i.e. `s <= sqrt(8 R m / 3) = 0.11547`. The edges are `0.25, 0.125, 0.0625` at depth
//!    `0, 1, 2`: 0.125 is above 0.11547, 0.0625 below, so `d = 2`. A cell at depth `d` holds at most 2 sides of the
//!    crease (one plane each), within `MAX_PLANES = 3`.
//! 2. Bytes of one root cell's tree, at most the full tree of depth `d`, counted by the plane-record file's node rule
//!    (file format rev 7, unchanged from rev 6): a split node is 2 bytes (header, child mask); a leaf is
//!    `1 + 5 * (s + r) + 1 + s + r` bytes for `s` surface and `r` rim planes (header, planes, combine, one rim-combine
//!    byte per surface plane, one pairing byte per rim plane), no rim planes here. Full tree:
//!    `2 * sum_{k < d} 8^k + 8^d * (2 + 6 * MAX_PLANES) = 2 * (1 + 8) + 64 * 20 = 1298`.
//! 3. Bound for the scene: `N0 * 1298`, `N0` the number of root cells the crease passes through (counted from the
//!    crease samples, not from the build).
//!
//! This is an upper bound under one assumption, which the run checks: no cell needs to split below `d` for a reason
//! other than curvature (a crease crossing, a failed certificate). A tree deeper than `d` is reported, not absorbed.
//!
//! Teeth, by assert: the measured bytes are above the bound at `d - 1` (the depth term carries weight); the bound's
//! per-cell tree bytes equal the hand count 1298 (a budget raised in the code goes red). The same 1298 is the byte
//! length an independent file parser measures on a hand-made depth-2 full tree (kept with that parser), so this
//! count and the file cannot drift apart.
//!
//! Diagnostics printed with the result: records by depth and plane count, and the deepest record per root cell by the
//! crease angle in that cell (the angle between the two sides' normals at the crease samples it holds).

use alice_sdf::sheet_field::plane_cell::{
    build_cell, build_cell_to, Built, Face, D_MAX, EPS_SEAM, MAX_PLANES,
};
use glam::DVec3;

const R: f64 = 2.0;
const H0: f64 = 0.25;
/// The bend between the two arms (rad).
const BEND: f64 = std::f64::consts::PI / 3.0;
/// Facets around the circumference and the axial step (mm); the arm length past the crease (mm).
const N_THETA: usize = 512;
const AX_STEP: f64 = 0.05;
const ARM: f64 = 1.5;
/// Grid offset of the root cells, so no crease sample lies on a cell face by construction.
const GRID_O: DVec3 = DVec3::new(0.0371, 0.0193, 0.0117);
/// The hand-counted bytes of one root cell's full tree at depth 2 (doc step 2).
const TREE_BYTES_HAND: u64 = 1298;

struct Elbow {
    faces: Vec<Face>,
    crease: Vec<DVec3>,
    /// the angle between the two sides' normals at each crease sample (rad)
    crease_angle: Vec<f64>,
}

/// The two arms, each meshed only on its side of the mitre plane, sharing the crease vertices.
fn elbow() -> Elbow {
    let a = DVec3::X;
    let d = DVec3::new(BEND.cos(), BEND.sin(), 0.0);
    let u_a = DVec3::Z.cross(a);
    let u_b = DVec3::Z.cross(d);
    // the crease point at angle t: on arm A at axis parameter s_c = -R cos t tan(BEND / 2), on arm B at -s_c
    let half = (BEND / 2.0).tan();
    let rows = (ARM / AX_STEP).round() as usize;
    let mut verts_a: Vec<Vec<DVec3>> = vec![Vec::with_capacity(N_THETA); rows + 1];
    let mut verts_b: Vec<Vec<DVec3>> = vec![Vec::with_capacity(N_THETA); rows + 1];
    let mut crease = Vec::with_capacity(N_THETA);
    let mut crease_angle = Vec::with_capacity(N_THETA);
    for k in 0..N_THETA {
        let t = std::f64::consts::TAU * k as f64 / N_THETA as f64;
        let (c, sn) = (t.cos(), t.sin());
        let s_c = -R * c * half;
        let q = R * c * u_a + R * sn * DVec3::Z + s_c * a;
        crease.push(q);
        let (n_a, n_b) = (c * u_a + sn * DVec3::Z, c * u_b + sn * DVec3::Z);
        crease_angle.push(n_a.dot(n_b).clamp(-1.0, 1.0).acos());
        for j in 0..=rows {
            let off = j as f64 * AX_STEP;
            if j == 0 {
                verts_a[0].push(q);
                verts_b[0].push(q);
            } else {
                verts_a[j].push(R * c * u_a + R * sn * DVec3::Z + (s_c - off) * a);
                verts_b[j].push(R * c * u_b + R * sn * DVec3::Z + (-s_c + off) * d);
            }
        }
    }
    let mut faces = Vec::new();
    for (vs, axis) in [(&verts_a, a), (&verts_b, d)] {
        for j in 0..rows {
            for k in 0..N_THETA {
                let k1 = (k + 1) % N_THETA;
                let (p00, p01, p10, p11) = (vs[j][k], vs[j][k1], vs[j + 1][k], vs[j + 1][k1]);
                for tri in [[p00, p10, p11], [p00, p11, p01]] {
                    let mut f = Face::new(tri[0], tri[1], tri[2]);
                    // outward: along the radial direction of the face centre off its arm's axis
                    let cen = (tri[0] + tri[1] + tri[2]) / 3.0;
                    let radial = cen - axis * cen.dot(axis);
                    if f.n.dot(radial) < 0.0 {
                        f = Face::new(tri[0], tri[2], tri[1]);
                    }
                    faces.push(f);
                }
            }
        }
    }
    Elbow {
        faces,
        crease,
        crease_angle,
    }
}

fn cell_of(p: DVec3) -> [i64; 3] {
    let g = ((p - GRID_O) / H0).floor();
    [g.x as i64, g.y as i64, g.z as i64]
}

/// The root cells the crease passes through: its polygon sampled at 1/64 of a cell.
fn crease_cells(crease: &[DVec3]) -> Vec<[i64; 3]> {
    let mut cells = std::collections::BTreeSet::new();
    for k in 0..crease.len() {
        let (p, q) = (crease[k], crease[(k + 1) % crease.len()]);
        let n = ((q - p).length() / (H0 / 64.0)).ceil().max(1.0) as usize;
        for i in 0..=n {
            cells.insert(cell_of(p.lerp(q, i as f64 / n as f64)));
        }
    }
    cells.into_iter().collect()
}

/// The deepest split the curvature alone asks for (doc step 1).
fn curvature_depth() -> u32 {
    let s_max = (8.0 * R * (EPS_SEAM / 4.0) / 3.0).sqrt();
    let mut d = 0;
    while H0 / f64::from(1u32 << d) > s_max {
        d += 1;
    }
    d
}

/// Bytes of the full tree of depth `d` with 3-plane leaves (doc step 2).
fn tree_bytes(d: u32) -> u64 {
    let splits: u64 = (0..d).map(|k| 8u64.pow(k)).sum();
    2 * splits + 8u64.pow(d) * leaf_bytes(MAX_PLANES as u64, 0)
}

/// File bytes of one leaf with `s` surface and `r` rim planes (doc step 2).
fn leaf_bytes(s: u64, r: u64) -> u64 {
    1 + 5 * (s + r) + 1 + s + r
}

#[derive(Default)]
struct Count {
    bytes: u64,
    records: u64,
    two_plane: u64,
    errors: u64,
    depth: u32,
    max_angle: f64,
    deeper_than_d: u64,
    /// records by (depth, plane count)
    by_depth: std::collections::BTreeMap<(u32, usize), u64>,
    /// deepest record depth in the current root cell
    cell_depth: u32,
}

/// Count the Error leaves of a build by the reason's words (digits and signs dropped, so values do not split a kind).
fn reasons(b: &Built, why: &mut std::collections::BTreeMap<String, u64>) {
    match b {
        Built::Error(s) => {
            let k: String = s
                .split_whitespace()
                .filter(|w| !w.chars().any(|ch| ch.is_ascii_digit()))
                .take(8)
                .collect::<Vec<_>>()
                .join(" ");
            *why.entry(k).or_default() += 1;
        }
        Built::Split(ch) => ch.iter().for_each(|x| reasons(x, why)),
        _ => {}
    }
}

fn walk(b: &Built, depth: u32, d: u32, c: &mut Count) {
    c.depth = c.depth.max(depth);
    match b {
        Built::Empty => {}
        Built::Record(r) => {
            assert!(r.rims.is_empty(), "no rim in this scene: {r:?}");
            c.records += 1;
            c.bytes += leaf_bytes(r.planes.len() as u64, 0);
            *c.by_depth.entry((depth, r.planes.len())).or_default() += 1;
            c.cell_depth = c.cell_depth.max(depth);
            if depth > d {
                c.deeper_than_d += 1;
            }
            if r.planes.len() >= 2 {
                c.two_plane += 1;
                for i in 0..r.planes.len() {
                    for j in i + 1..r.planes.len() {
                        let ang = r.planes[i].n.dot(r.planes[j].n).clamp(-1.0, 1.0).acos();
                        c.max_angle = c.max_angle.max(ang);
                    }
                }
            }
        }
        Built::Split(ch) => {
            c.bytes += 2;
            ch.iter().for_each(|x| walk(x, depth + 1, d, c));
        }
        Built::Error(_) => c.errors += 1,
    }
}

/// Diagnostic: for one root cell, the builder's verdict on every box down the split tree (stop at a certified box).
fn dump(faces: &[Face], lo: DVec3, hi: DVec3, k: u32, path: &str) {
    let near: Vec<Face> = faces
        .iter()
        .filter(|f| {
            let mn = f.v[0].min(f.v[1]).min(f.v[2]);
            let mx = f.v[0].max(f.v[1]).max(f.v[2]);
            mn.cmple(hi).all() && mx.cmpge(lo).all()
        })
        .copied()
        .collect();
    match build_cell_to(&near, &[], lo, hi, 0, 0) {
        Built::Empty => {}
        Built::Record(r) => println!(
            "[ridge-dump] d{k} {path} lo {:.6} {:.6} {:.6} record planes {} normals {:?}",
            lo.x,
            lo.y,
            lo.z,
            r.planes.len(),
            r.planes.iter().map(|p| p.n).collect::<Vec<_>>()
        ),
        Built::Split(_) => println!("[ridge-dump] d{k} {path} split (more than MAX_PLANES groups)"),
        Built::Error(s) => {
            println!(
                "[ridge-dump] d{k} {path} lo {:.6} {:.6} {:.6} faces {} uncertified: {s}",
                lo.x,
                lo.y,
                lo.z,
                near.len()
            );
            if k < D_MAX {
                let h = (hi - lo) / 2.0;
                for i in 0..8u32 {
                    let o = DVec3::new(
                        f64::from(i >> 2 & 1),
                        f64::from(i >> 1 & 1),
                        f64::from(i & 1),
                    ) * h;
                    dump(&near, lo + o, lo + o + h, k + 1, &format!("{path}{i}"));
                }
            }
        }
    }
}

// oracle: the byte bound of the module doc (sagitta depth, full tree of depth d), not the build's output
#[test]
fn a_curved_60_degree_ridge_builds_without_errors_within_the_derived_bytes() {
    let d = curvature_depth();
    assert_eq!(
        d, 2,
        "doc step 1: 0.125 > sqrt(8 R m / 3) = 0.11547 >= 0.0625"
    );
    assert_eq!(
        tree_bytes(d),
        TREE_BYTES_HAND,
        "doc step 2: the per-cell bound is the hand count"
    );

    let e = elbow();
    // the scene holds the crease it is meant to test: the two sides' normals meet at up to BEND at the crease
    let cells = crease_cells(&e.crease);
    let n0 = cells.len() as u64;
    assert!(n0 > 0, "0 root cells compared");

    let mut c = Count::default();
    let mut why: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    let mut why_deep: std::collections::BTreeMap<u32, std::collections::BTreeMap<String, u64>> =
        std::collections::BTreeMap::new();
    let mut by_angle: std::collections::BTreeMap<usize, [u64; 8]> =
        std::collections::BTreeMap::new();
    for g in &cells {
        let lo = GRID_O + DVec3::new(g[0] as f64, g[1] as f64, g[2] as f64) * H0;
        let hi = lo + DVec3::splat(H0);
        let near: Vec<Face> = e
            .faces
            .iter()
            .filter(|f| {
                let mn = f.v[0].min(f.v[1]).min(f.v[2]);
                let mx = f.v[0].max(f.v[1]).max(f.v[2]);
                mn.cmple(hi).all() && mx.cmpge(lo).all()
            })
            .copied()
            .collect();
        if std::env::var("RIDGE_DUMP").is_ok_and(|v| {
            v.split(';')
                .any(|x| x == format!("{},{},{}", g[0], g[1], g[2]))
        }) {
            dump(&near, lo, hi, 0, "r");
        }
        c.cell_depth = 0;
        walk(&build_cell(&near, &[], lo, hi, 0), 0, d, &mut c);
        // the builder's own reason for each cell it cannot certify by depth d (diagnostic, the build at D_MAX gates)
        reasons(&build_cell_to(&near, &[], lo, hi, 0, d), &mut why);
        for dd in 3..D_MAX {
            reasons(
                &build_cell_to(&near, &[], lo, hi, 0, dd),
                why_deep.entry(dd).or_default(),
            );
        }
        // the largest crease angle among the samples in this cell
        let ang = e
            .crease_angle
            .iter()
            .zip(&e.crease)
            .filter(|(_, p)| cell_of(**p) == *g)
            .map(|(a, _)| *a)
            .fold(0.0_f64, f64::max);
        println!(
            "[ridge-root] {} {} {} deepest {} max_angle_deg {:.3}",
            g[0],
            g[1],
            g[2],
            c.cell_depth,
            ang.to_degrees()
        );
        let bin = ((ang.to_degrees() / 15.0) as usize).min(3);
        let row = by_angle.entry(bin).or_insert([0u64; 8]);
        row[c.cell_depth.min(7) as usize] += 1;
    }
    let mut depth_rows = String::new();
    for ((dp, np), k) in &c.by_depth {
        depth_rows += &format!(" d{dp}/p{np}:{k}");
    }
    let mut angle_rows = String::new();
    for (bin, row) in &by_angle {
        angle_rows += &format!(
            " [{}-{} deg: cells by deepest depth {row:?}]",
            bin * 15,
            bin * 15 + 15
        );
    }
    println!("[ridge] records by depth/planes:{depth_rows}");
    println!("[ridge] root cells by crease angle:{angle_rows}");
    println!("[ridge] uncertified at depth {d} by reason: {why:?}");
    for (dd, w) in &why_deep {
        println!("[ridge] uncertified at depth {dd} by reason: {w:?}");
    }
    let bound = n0 * tree_bytes(d);
    let tight = n0 * tree_bytes(d - 1);
    println!(
        "[ridge] root cells {n0}, records {}, 2+ plane records {}, max angle {:.2} deg, errors {}, depth {}, \
         records below depth {d}: {}, bytes {} (bound {bound}, bound at d-1 {tight})",
        c.records,
        c.two_plane,
        c.max_angle.to_degrees(),
        c.errors,
        c.depth,
        c.deeper_than_d,
        c.bytes
    );
    assert!(c.records > 0, "0 records");
    assert!(
        c.two_plane > 0 && c.max_angle.to_degrees() > 50.0,
        "the crease is not in the records: {} two-plane records, max angle {:.2} deg",
        c.two_plane,
        c.max_angle.to_degrees()
    );
    assert_eq!(c.errors, 0, "build errors on the ridge");
    assert!(c.depth <= D_MAX, "depth {} over D_MAX", c.depth);
    assert_eq!(
        c.deeper_than_d, 0,
        "records below the curvature depth {d}: the bound's assumption does not hold"
    );
    assert!(
        c.bytes <= bound,
        "bytes {} over the derived bound {bound}",
        c.bytes
    );
    assert!(
        c.bytes > tight,
        "bytes {} within the bound at d - 1 ({tight}): the depth term carries no weight",
        c.bytes
    );
}
