//! A curved ridge through the plane-record build (step 2 of the SDF-native plan): two cylinders of radius
//! `R = 2` mm mitred at a 60 degree bend (a pipe elbow), so the crease is the ellipse in the mitre plane and the angle
//! between the two sides' normals runs from 0 (at the sides) to 60 degrees (at the outer, convex, and the inner,
//! concave, points). Every root cell (edge `H0 = 0.25` mm, the record level) that the crease passes through is built
//! with [`build_cell`] at the build's [`D_MAX`].
//!
//! Gates (the record's rule twin): every root cell's tree depth and bytes equal the values that the certificate's
//! written rule gives for this mesh, computed apart from the build (shinano-sdf-gates `law/ridge/ridge_pred.py`, its
//! own code, each constant citing its line of the text; its table is `tests/data/plane_ridge_roots.tsv`). The root set
//! is the same on both sides, 0 build errors (OVER = 0), and the table compares at least one root. This checks that
//! the build splits exactly where its written rule says. It does not prove the depth a surface needs.
//!
//! OVER = 0 is a property of this scene, not of the rule: a single plane always certifies once its box diagonal is
//! within m (`s sqrt(3) <= m`), which is depth 8 at `H0 = 0.25`, past [`D_MAX`] = 6.
//!
//! Bytes are counted by the plane-record file's node rule (file format rev 7, unchanged from rev 6): a split node is
//! 2 bytes (header, child mask); a leaf is `1 + 5 * (s + r) + 1 + s + r` bytes for `s` surface and `r` rim planes
//! (header, planes, combine, one rim-combine byte per surface plane, one pairing byte per rim plane); no rim here.
//!
//! The earlier curvature bound (depth 2 from the sagitta, `N0 * 1298` bytes) is superseded: the certificate's
//! no-extra-zero-set condition splits below the curvature depth (measured 491 records below depth 2), so that bound
//! did not hold. The curvature depth and the reasons per depth are still printed.
//!
//! Diagnostics printed with the result: records by depth and plane count, and the deepest record per root cell by the
//! crease angle in that cell (the angle between the two sides' normals at the crease samples it holds).

use alice_sdf::sheet_field::plane_cell::{
    build_cell, build_cell_to, position_bound, quantise, Built, Face, Plane, D_MAX, EPS_SEAM,
    MAX_PLANES,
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
/// The rule twin's per-root table (x, y, z, depth, bytes), written by shinano-sdf-gates `law/ridge/ridge_pred.py`.
const PRED_ROOTS: &str = include_str!("data/plane_ridge_roots.tsv");

struct Elbow {
    faces: Vec<Face>,
    crease: Vec<DVec3>,
    /// the angle between the two sides' normals at each crease sample (rad)
    crease_angle: Vec<f64>,
}

/// The two arms, each meshed only on its side of the mitre plane, sharing the crease vertices.
#[allow(
    clippy::disallowed_methods,
    reason = "the scene mesh is the input: built with the platform libm as the rule twin builds it (Python math)"
)]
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

/// The root cells the crease passes through: every cell whose closed box meets a closed edge of the crease polygon
/// (slab clipping of the segment against the box, exact up to the rounding of the slab parameters).
fn crease_cells(crease: &[DVec3]) -> Vec<[i64; 3]> {
    let mut cells = std::collections::BTreeSet::new();
    for k in 0..crease.len() {
        segment_cells(crease[k], crease[(k + 1) % crease.len()], &mut cells);
    }
    cells.into_iter().collect()
}

/// The cells whose closed box the closed segment `p`-`q` meets.
fn segment_cells(p: DVec3, q: DVec3, cells: &mut std::collections::BTreeSet<[i64; 3]>) {
    let (a, b) = (cell_of(p.min(q)), cell_of(p.max(q)));
    let dv = q - p;
    for x in a[0] - 1..=b[0] + 1 {
        for y in a[1] - 1..=b[1] + 1 {
            for z in a[2] - 1..=b[2] + 1 {
                let lo = GRID_O + DVec3::new(x as f64, y as f64, z as f64) * H0;
                let hi = lo + DVec3::splat(H0);
                let (mut t0, mut t1) = (0.0_f64, 1.0_f64);
                let mut meets = true;
                for ax in 0..3 {
                    let (o, d, l, h) = (p[ax], dv[ax], lo[ax], hi[ax]);
                    if d == 0.0 {
                        if o < l || o > h {
                            meets = false;
                            break;
                        }
                        continue;
                    }
                    let (ta, tb) = ((l - o) / d, (h - o) / d);
                    t0 = t0.max(ta.min(tb));
                    t1 = t1.min(ta.max(tb));
                    if t0 > t1 {
                        meets = false;
                        break;
                    }
                }
                if meets {
                    cells.insert([x, y, z]);
                }
            }
        }
    }
}

/// The earlier root set: the crease polygon sampled at 1/64 of a cell (kept to print how it compares).
fn crease_cells_sampled(crease: &[DVec3]) -> Vec<[i64; 3]> {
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

// oracle: a hand-built segment that cuts the corner of cell (0, 0, 0) over a length (1/10 of a sample step) times
// sqrt(2), with its 4 sample points (spacing just under 3/64 of a cell over the whole length) all outside that cell:
// the cell is in the exact set, and the 1/64 sampler misses it. This is the only test that catches a sampled root set:
// on the ridge scene the sampled and exact sets are equal (82 cells), so the rule-twin comparison does not cover it
#[test]
fn a_crease_edge_clipping_a_cell_corner_under_one_sample_step_keeps_the_cell() {
    let s = H0 / 64.0;
    let delta = s / 10.0;
    let len = 3.0 * s * (1.0 - 1e-9);
    let a = (len / std::f64::consts::SQRT_2 - delta) / 2.0;
    let c = GRID_O + DVec3::new(H0, H0, H0 / 2.0);
    let p = c + DVec3::new(-delta - a, a, 0.0);
    let q = c + DVec3::new(a, -delta - a, 0.0);
    assert!(
        ((q - p).length() - len).abs() < 1e-15,
        "the segment length is the planned one"
    );
    let exact = crease_cells(&[p, q]);
    let sampled = crease_cells_sampled(&[p, q]);
    println!("[ridge-corner] exact {exact:?} sampled {sampled:?}");
    assert!(
        !sampled.contains(&[0, 0, 0]),
        "the scene is not a corner clip under one sample step: the sampler sees the cell"
    );
    assert!(
        exact.contains(&[0, 0, 0]),
        "a crease edge through the corner of cell (0, 0, 0) is not in the root set"
    );
}

/// The deepest split the curvature alone asks for (doc step 1).
fn curvature_depth() -> u32 {
    let s_max = (8.0 * R * (EPS_SEAM / 4.0) / 3.0).sqrt();
    (0..32)
        .find(|&d| H0 / f64::from(1u32 << d) <= s_max)
        .expect("a depth within 32 halvings")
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

#[allow(
    clippy::disallowed_methods,
    reason = "the crease angle is a diagnostic, printed and gated against 50 deg, never compared bit for bit"
)]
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
            for x in ch {
                walk(x, depth + 1, d, c);
            }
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

// oracle: the rule twin's per-root table (the certificate's written rule on this mesh, computed apart from the build)
#[test]
fn a_curved_60_degree_ridge_splits_where_the_certificate_rule_says() {
    // the superseded curvature depth, printed as a diagnostic (doc)
    let d = curvature_depth();
    println!(
        "[ridge] curvature depth {d}; full 3-plane tree at that depth {} bytes (hand count {TREE_BYTES_HAND})",
        tree_bytes(d)
    );

    let e = elbow();
    // the scene holds the crease it is meant to test: the two sides' normals meet at up to BEND at the crease
    let cells = crease_cells(&e.crease);
    let sampled = crease_cells_sampled(&e.crease);
    println!(
        "[ridge] root set: exact {} cells, 1/64 sampled {} cells, only exact {:?}, only sampled {:?}",
        cells.len(),
        sampled.len(),
        cells.iter().filter(|g| !sampled.contains(*g)).collect::<Vec<_>>(),
        sampled.iter().filter(|g| !cells.contains(*g)).collect::<Vec<_>>()
    );
    let n0 = cells.len() as u64;
    assert!(n0 > 0, "0 root cells compared");

    let mut c = Count::default();
    let mut per_root: Vec<([i64; 3], u32, u64)> = Vec::new();
    let mut why: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    let mut why_deep: std::collections::BTreeMap<u32, std::collections::BTreeMap<String, u64>> =
        std::collections::BTreeMap::new();
    let mut by_angle: std::collections::BTreeMap<usize, [u64; 8]> =
        std::collections::BTreeMap::new();
    let mut sampled_bound = Dense::default();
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
        let bytes_before = c.bytes;
        let built = build_cell(&near, &[], lo, hi, 0);
        walk(&built, 0, d, &mut c);
        dense(&built, &near, lo, hi, &mut sampled_bound);
        per_root.push((*g, c.cell_depth, c.bytes - bytes_before));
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
    println!(
        "[ridge] root cells {n0}, records {}, 2+ plane records {}, max angle {:.2} deg, errors {}, depth {}, \
         records below the curvature depth {d}: {}, bytes {}",
        c.records,
        c.two_plane,
        c.max_angle.to_degrees(),
        c.errors,
        c.depth,
        c.deeper_than_d,
        c.bytes
    );
    for (g, dp, by) in &per_root {
        println!(
            "[ridge-root-bytes] {} {} {} depth {dp} bytes {by}",
            g[0], g[1], g[2]
        );
    }
    assert!(c.records > 0, "0 records");
    assert!(
        c.two_plane > 0 && c.max_angle.to_degrees() > 50.0,
        "the crease is not in the records: {} two-plane records, max angle {:.2} deg",
        c.two_plane,
        c.max_angle.to_degrees()
    );
    assert_eq!(c.errors, 0, "build errors on the ridge (OVER)");
    // m bounds the value |s|; near a convex edge of angle theta the distance to the surface is up to |s| / cos(theta / 2)
    println!(
        "[ridge-dense] {} points on {} certified facets, max |s| / (m + pb + err) {:.6}, max |s| / (max(dev, m) + err) \
         {:.6} (slack note), max dev {:.4} m; theta_max {:.3} deg, distance factor 1 / cos(theta_max / 2) {:.4}",
        sampled_bound.points,
        sampled_bound.facets,
        sampled_bound.max_ratio,
        sampled_bound.max_ratio_dev,
        sampled_bound.max_dev,
        c.max_angle.to_degrees(),
        distance_factor(c.max_angle)
    );
    assert!(sampled_bound.points > 0, "0 facet points compared");
    assert!(
        sampled_bound.max_ratio <= 1.0,
        "a certified facet point is past m + pb + f32: ratio {}",
        sampled_bound.max_ratio
    );
    assert!(c.depth <= D_MAX, "depth {} over D_MAX", c.depth);
    // the rule twin: the same root set, and per root the same depth and bytes
    let want: Vec<([i64; 3], u32, u64)> = PRED_ROOTS
        .lines()
        .skip(1)
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            let n = |i: usize| f[i].parse::<i64>().expect("table integer");
            ([n(0), n(1), n(2)], n(3) as u32, n(4) as u64)
        })
        .collect();
    assert!(!want.is_empty(), "0 roots in the rule twin's table");
    let got_set: Vec<[i64; 3]> = per_root.iter().map(|x| x.0).collect();
    let want_set: Vec<[i64; 3]> = want.iter().map(|x| x.0).collect();
    assert_eq!(got_set, want_set, "root set differs from the rule twin's");
    let off: Vec<_> = per_root
        .iter()
        .zip(&want)
        .filter(|(a, b)| a.1 != b.1 || a.2 != b.2)
        .map(|(a, b)| (a.0, (a.1, a.2), (b.1, b.2)))
        .collect();
    println!(
        "[ridge] rule twin: {} roots compared, {} differ (root, build (depth, bytes), twin (depth, bytes)): {off:?}",
        want.len(),
        off.len()
    );
    assert!(
        off.is_empty(),
        "{} roots differ from the rule twin",
        off.len()
    );
}

/// The sampled bound check (rule: on a certified record, every facet point has |s| <= max(dev, m) and dev <= m + pb).
#[derive(Default)]
struct Dense {
    points: u64,
    facets: u64,
    max_ratio: f64,
    /// |s| / (max(dev, m) + err), the slack against the record's own grouping deviation
    max_ratio_dev: f64,
    /// the largest record grouping deviation seen, in m
    max_dev: f64,
}

/// The convex polygon `p` clipped to the box [lo, hi].
fn clip_to_box(p: &[DVec3], lo: DVec3, hi: DVec3) -> Vec<DVec3> {
    let mut q = p.to_vec();
    for axis in 0..3 {
        for (bound, keep_below) in [(lo[axis], false), (hi[axis], true)] {
            let side = |v: DVec3| {
                if keep_below {
                    bound - v[axis]
                } else {
                    v[axis] - bound
                }
            };
            let mut out = Vec::new();
            for k in 0..q.len() {
                let (a, b) = (q[k], q[(k + 1) % q.len()]);
                let (sa, sb) = (side(a), side(b));
                if sa >= 0.0 {
                    out.push(a);
                }
                if (sa < 0.0 && sb > 0.0) || (sb < 0.0 && sa > 0.0) {
                    out.push(a + (b - a) * (sa / (sa - sb)));
                }
            }
            q = out;
            if q.len() < 3 {
                return Vec::new();
            }
        }
    }
    q
}

/// Vertices, edge midpoints and an interior grid (4 per side of each fan triangle) of a convex polygon.
fn samples(q: &[DVec3]) -> Vec<DVec3> {
    let mut s: Vec<DVec3> = q.to_vec();
    for k in 0..q.len() {
        s.push((q[k] + q[(k + 1) % q.len()]) / 2.0);
    }
    for j in 1..q.len() - 1 {
        let (a, b, c) = (q[0], q[j], q[j + 1]);
        for i in 1..4 {
            for r in 1..4 - i {
                s.push(a + (b - a) * (f64::from(i) / 4.0) + (c - a) * (f64::from(r) / 4.0));
            }
        }
    }
    s
}

/// For every record of `b` (box [lo, hi]), every face clipped to its box, sampled: |s| against m + pb(h) plus the
/// evaluation error of s, and (slack note) against max(dev, m) plus that error, dev the record's grouping deviation
/// (each face's vertices against the record plane nearest its normal).
///
/// The path the bound covers is the one that evaluates a record: `PlaneRecord::s` (src/sheet_field/plane_cell.rs:334)
/// -> `Plane::eval` (:54, `n.dot(x) - d` in f64) -> `combine_eval` (:239, max / min, exact). ALICE-SDF has no other
/// reader of a record. glam 0.29.3 `DVec3::dot` (src/f64/dvec3.rs:203-205) is `(x*x' + y*y') + z*z'`, no fused
/// multiply-add. Inputs x, n, d are f64 and exact. Rounding count: the x and y terms carry the product, 2 additions
/// and the subtraction of d, 4 factors (1 + delta); the z term 3; the d term 1. So |fl(p) - p| <= gamma_4 (sum
/// |n_k x_k| + |d|), gamma_k = k u / (1 - k u), u = 2^-53 (Higham, Accuracy and Stability of Numerical Algorithms,
/// 3.1); max and min add no error.
fn dense(b: &Built, faces: &[Face], lo: DVec3, hi: DVec3, acc: &mut Dense) {
    match b {
        Built::Record(r) => {
            let m = EPS_SEAM / 4.0;
            let pb = position_bound((hi - lo).max_element());
            let u = f64::EPSILON / 2.0; // 2^-53, f64 unit roundoff
            let g4 = 4.0 * u / (1.0 - 4.0 * u);
            let clipped: Vec<(Vec<DVec3>, usize)> = faces
                .iter()
                .filter_map(|f| {
                    let q = clip_to_box(&f.v, lo, hi);
                    let own = (0..r.planes.len())
                        .max_by(|&a, &b| f.n.dot(r.planes[a].n).total_cmp(&f.n.dot(r.planes[b].n)))
                        .expect("a record has a plane");
                    (!q.is_empty()).then_some((q, own))
                })
                .collect();
            let dev = clipped
                .iter()
                .flat_map(|(q, own)| q.iter().map(|v| r.planes[*own].eval(*v).abs()))
                .fold(0.0, f64::max);
            acc.max_dev = acc.max_dev.max(dev / m);
            for (q, _) in &clipped {
                acc.facets += 1;
                for x in samples(q) {
                    let err = r
                        .planes
                        .iter()
                        .map(|p| g4 * ((p.n * x).abs().element_sum() + p.d.abs()))
                        .fold(0.0, f64::max);
                    let s = r.s(x).abs();
                    acc.points += 1;
                    acc.max_ratio = acc.max_ratio.max(s / (m + pb + err));
                    acc.max_ratio_dev = acc.max_ratio_dev.max(s / (dev.max(m) + err));
                }
            }
        }
        Built::Split(ch) => {
            let h = (hi - lo) / 2.0;
            for (i, c) in ch.iter().enumerate() {
                let i = i as u32;
                let o = DVec3::new(
                    f64::from(i >> 2 & 1),
                    f64::from(i >> 1 & 1),
                    f64::from(i & 1),
                ) * h;
                dense(c, faces, lo + o, lo + o + h, acc);
            }
        }
        _ => {}
    }
}

/// 1 / cos(theta / 2): how much farther than |s| a facet point can be from the zero set near an edge of angle theta.
#[allow(
    clippy::disallowed_methods,
    reason = "a printed diagnostic of the value-to-distance factor, never compared bit for bit"
)]
fn distance_factor(theta: f64) -> f64 {
    1.0 / (theta / 2.0).cos()
}

/// A quad as two faces, wound a b c / a c d.
fn quad(a: DVec3, b: DVec3, c: DVec3, d: DVec3, out: &mut Vec<Face>) {
    out.push(Face::new(a, b, c));
    out.push(Face::new(a, c, d));
}

// oracle: the rule twin (shinano-sdf-gates law/ridge/coverage_cells.py, the certificate's coverage rule read as the
// other planes' signs on a facet) on these four cells: max2_099 (0, 14), max2_101 (2, 142), min2_099 (0, 14),
// min2_101 (1, 46); the 1.01 m cells refused by coverage at depth 0, the 0.99 m cells one record.
#[test]
fn coverage_cells_inside_the_quantisation_band() {
    // a top plane z = Z0 meets a side plane n = unit(1, TY, TZ) through (X0, 0, Z0) in a convex edge; the top's last
    // strip runs from W before the crease down to Z0 - DZ, its outer edge at side value E. E puts the quantised side
    // plane at 0.99 m or 1.01 m at the strip's critical outer vertex while the fitted value stays below m, so only
    // coverage can decide. Min2 is the same mesh wound the other way.
    const TY: f64 = 0.0196;
    const TZ: f64 = 0.0245;
    const X0: f64 = 0.0739;
    const Z0: f64 = 0.2263;
    const W: f64 = 0.05;
    const DZ: f64 = 0.0024;
    let (y0, y1, xl, zb) = (-0.1, 0.35, -0.1, -0.1);
    let n = DVec3::new(1.0, TY, TZ).normalize();
    let d = n.dot(DVec3::new(X0, 0.0, Z0));
    let xon = |y: f64, z: f64, e: f64| (d + e - n.y * y - n.z * z) / n.x;
    let v = DVec3::new;
    let cells: [(&str, f64, bool, (u32, u64)); 4] = [
        ("max2_099", 0.002_444_155_235_269_232_4, false, (0, 14)),
        ("max2_101", 0.002_494_155_565_761_438_6, false, (2, 142)),
        ("min2_099", 0.002_422_008_232_587_918_8, true, (0, 14)),
        ("min2_101", 0.002_472_008_301_955_378, true, (1, 46)),
    ];
    let mut acc = Dense::default();
    let mut off = Vec::new();
    for (name, e, flip, want) in cells {
        let xs = xon(0.0, Z0, 0.0);
        let mut faces = Vec::new();
        quad(
            v(xl, y0, Z0),
            v(xs - W, y0, Z0),
            v(xs - W, y1, Z0),
            v(xl, y1, Z0),
            &mut faces,
        );
        quad(
            v(xs - W, y0, Z0),
            v(xon(y0, Z0 - DZ, e), y0, Z0 - DZ),
            v(xon(y1, Z0 - DZ, e), y1, Z0 - DZ),
            v(xs - W, y1, Z0),
            &mut faces,
        );
        quad(
            v(xon(y0, zb, 0.0), y0, zb),
            v(xon(y1, zb, 0.0), y1, zb),
            v(xon(y1, Z0, 0.0), y1, Z0),
            v(xon(y0, Z0, 0.0), y0, Z0),
            &mut faces,
        );
        if flip {
            faces = faces
                .iter()
                .map(|f| Face::new(f.v[2], f.v[1], f.v[0]))
                .collect();
        }
        let (lo, hi) = (DVec3::ZERO, DVec3::splat(H0));
        // the cell is inside the band: the quantised side plane (public quantise, as the build stores it) at the
        // strip's critical outer vertex is target * m, the fitted value there below m; else the tooth does not run
        let m = EPS_SEAM / 4.0;
        let side = if flip {
            Plane { n: -n, d: -d }
        } else {
            Plane { n, d }
        };
        let q = quantise(&side, DVec3::splat(H0 / 2.0), H0)
            .expect("the side plane within the cell's offset range")
            .1;
        let outer = [0.0, H0].map(|y| v(xon(y, Z0 - DZ, e), y, Z0 - DZ));
        let qv = outer.map(|x| q.eval(x));
        let crit = if flip {
            -qv[0].min(qv[1])
        } else {
            qv[0].max(qv[1])
        } / m;
        let fitted = outer
            .map(|x| side.eval(x).abs())
            .iter()
            .fold(0.0_f64, |a, b| a.max(*b))
            / m;
        let band = if name.ends_with("_101") {
            (1.005, 1.015)
        } else {
            (0.985, 0.995)
        };
        println!(
            "[ridge-coverage-cell] {name} quantised side value {crit:.6} m, fitted {fitted:.6} m"
        );
        assert!(
            crit >= band.0 && crit <= band.1 && fitted < 1.0,
            "{name} is out of the quantisation band: quantised {crit} m (want {band:?}), fitted {fitted} m (want < 1)"
        );
        let root = build_cell_to(&faces, &[], lo, hi, 0, 0);
        let refused = matches!(&root, Built::Error(s) if s.starts_with("coverage"));
        let built = build_cell(&faces, &[], lo, hi, 0);
        let mut c = Count::default();
        walk(&built, 0, 0, &mut c);
        let mut one = Dense::default();
        dense(&built, &faces, lo, hi, &mut one);
        if !name.ends_with("_101") {
            // the 0.99 m sibling of each 1.01 m cell (E differs by 5e-5): one record at depth 0, so grouping, combine,
            // outline and the extra-zero-set condition all pass on this geometry and no other reason fires there
            println!(
                "[ridge-coverage-cell] {name} depth 0: record, grouping dev {:.4} m, extra zero set passed",
                one.max_dev
            );
            assert!(
                matches!(&root, Built::Record(_)),
                "{name}: the 0.99 m cell is not one record at depth 0: {root:?}"
            );
        }
        acc.points += one.points;
        acc.facets += one.facets;
        acc.max_ratio = acc.max_ratio.max(one.max_ratio);
        acc.max_ratio_dev = acc.max_ratio_dev.max(one.max_ratio_dev);
        acc.max_dev = acc.max_dev.max(one.max_dev);
        println!(
            "[ridge-coverage-cell] {name} depth {} bytes {} errors {} root refused by coverage {refused}",
            c.depth, c.bytes, c.errors
        );
        let refuse_want = name.ends_with("_101");
        if (c.depth, c.bytes) != want || c.errors != 0 || refused != refuse_want {
            off.push((name, (c.depth, c.bytes), want, refused));
        }
    }
    println!(
        "[ridge-coverage-cell] dense {} points, max |s| / (m + pb + err) {:.6}, max |s| / (max(dev, m) + err) {:.6} \
         (slack note)",
        acc.points, acc.max_ratio, acc.max_ratio_dev
    );
    assert!(
        acc.points > 0,
        "0 facet points compared on the coverage cells"
    );
    assert!(
        acc.max_ratio <= 1.0,
        "a coverage cell point past m + pb + f32"
    );
    assert!(
        off.is_empty(),
        "coverage cells differ from the rule twin (name, build, twin, refused): {off:?}"
    );
}
