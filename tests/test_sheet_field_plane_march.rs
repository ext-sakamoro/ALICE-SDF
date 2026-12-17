//! The CPU march reading plane records (ASPL) in place of triangles.
//!
//! Each scene is a fold of two strips built on a level whose corner and cell size are not powers of 2; its record cells
//! are written with `write_aspl`, read back with `AsplFile::from_bytes` and attached with `attach_planes`. The field then
//! holds no kink sheet: every `s` / `d_b` in a record cell is the record's.
//!
//! Oracles (each states where its expected value comes from):
//! - leaf pick: the value at a point equals the value of the leaf found by a brute-force search over every
//!   leaf box of the decoded tree (half-open boxes, the root's upper faces closed), at the point clamped into the cell
//!   box; points on cell faces, on every split plane, inside, and just outside the cell box.
//! - empty boxes: inside a box no face crosses, `d_b` is the outside constant and the march accepts nothing.
//! - step bound: on the rim scene at 45 degrees and the concave (min) fold, the march's first hit equals the
//!   first accepted crossing found by stepping the ray at 1e-4 cell sizes over the decoded leaves (independent of the
//!   march's steps and bounds).
//! - provenance: the tag of every sample in a record cell is `Record`; attach refuses a sheet holding kink
//!   cells, records built on another level index, and a file with fewer sheets.

use alice_sdf::sheet_field::build::{level_from_fn, sheet};
use alice_sdf::sheet_field::kink::{KinkFile, KinkSheet};
use alice_sdf::sheet_field::kink_build::{kink_sheet, write_askc, SheetGeom};
use alice_sdf::sheet_field::plane_cell::{
    band, build_cell_counted, cell_centre_size, child_box, Built, Face, PlaneRecord, D_B_OUTSIDE,
    D_MAX, EPS_SEAM,
};
use alice_sdf::sheet_field::plane_file::{sheet_cells, write_aspl, AsplFile, AsplSheet};
use alice_sdf::sheet_field::plane_march::{
    attach_planes, take_empty_face_refusals, take_record_march_cost, take_root_work, tree_value,
    EvalSource,
};
use alice_sdf::sheet_field::{MarchResult, RootMode, Sheet, SheetField, ValidRule, BRICK, JUMP_S};
use glam::{DVec3, Vec3};

const H: f32 = 0.3;

fn dsin(x: f64) -> f64 {
    f64::from(alice_det_math::sin_cos(x as f32).0)
}

fn dcos(x: f64) -> f64 {
    f64::from(alice_det_math::sin_cos(x as f32).1)
}

/// Two 3 x 1 strips meeting at the x axis at `phi` (a sharp fold), with their rim.
fn fold(phi: f64) -> (Vec<DVec3>, Vec<[u32; 3]>, Vec<[u32; 2]>) {
    let (c, s) = (dcos(phi), dsin(phi));
    let v = vec![
        DVec3::new(0.0, 0.0, 0.0),
        DVec3::new(3.0, 0.0, 0.0),
        DVec3::new(0.0, 1.0, 0.0),
        DVec3::new(3.0, 1.0, 0.0),
        DVec3::new(0.0, c, s),
        DVec3::new(3.0, c, s),
    ];
    let f = vec![[0, 1, 2], [1, 3, 2], [0, 4, 1], [1, 4, 5]];
    let rim = vec![[0, 2], [2, 3], [3, 1], [0, 4], [4, 5], [5, 1]];
    (v, f, rim)
}

/// A built fold scene: the sheet (no records attached), its stored records and the file read back.
struct Scene {
    sheet: Sheet,
    stored: AsplSheet,
    file: AsplFile,
}

fn scene(phi_deg: f64) -> Scene {
    scene_db(phi_deg, None)
}

/// A mesh reflected in z about z = 0.043, which maps the level's z grid (-1.007 + 0.3 k) onto itself, with its winding
/// reversed so each face keeps its side: an empty box below a leaf becomes one above it, on the same kind of cell face.
fn mirrored_z(
    (v, f, rim): (Vec<DVec3>, Vec<[u32; 3]>, Vec<[u32; 2]>),
) -> (Vec<DVec3>, Vec<[u32; 3]>, Vec<[u32; 2]>) {
    (
        v.into_iter()
            .map(|p| DVec3::new(p.x, p.y, 0.086 - p.z))
            .collect(),
        f.into_iter().map(|[a, b, c]| [a, c, b]).collect(),
        rim,
    )
}

/// The fold -135 scene reflected by [`mirrored_z`]: the empty box lies above the leaf.
fn scene_mirrored(phi_deg: f64) -> Scene {
    scene_mesh(mirrored_z(fold(phi_deg.to_radians())), None)
}

/// [`scene`] with the level's trilinear d_b channel set to `db` everywhere when given (a constant row quantises to a
/// d_b step of 0); the records are built from the faces and rims as before.
fn scene_db(phi_deg: f64, db: Option<f32>) -> Scene {
    scene_mesh(fold(phi_deg.to_radians()), db)
}

fn scene_mesh((v, f, rim): (Vec<DVec3>, Vec<[u32; 3]>, Vec<[u32; 2]>), db: Option<f32>) -> Scene {
    let geom = SheetGeom {
        verts: &v,
        faces: &f,
        rim: &rim,
        slab: 2.0 * f64::from(H),
        uv: None,
        nrm: None,
    };
    let ks = KinkSheet::from_geom(&geom);
    let tris: Vec<u32> = (0..f.len() as u32).collect();
    let segs: Vec<u32> = (0..rim.len() as u32).collect();
    let lv = level_from_fn(
        Vec3::new(-1.013, -1.021, -1.007),
        H,
        [3, 2, 2],
        |_c, _e| true,
        |p| {
            let (s, d, _) = ks.eval_all(p.as_dvec3(), &tris, &segs).expect("faces");
            vec![s as f32, db.unwrap_or(d as f32)]
        },
    )
    .expect("level");
    let sh = sheet(vec![lv]).expect("sheet");
    let (cells, _) = sheet_cells(&geom, &sh).expect("cells");
    let stored = AsplSheet::from_cells(&sh, &cells).unwrap_or_else(|e| panic!("{}", e.message()));
    let mut bytes = Vec::new();
    write_aspl(&mut bytes, std::slice::from_ref(&stored)).expect("write");
    let file = AsplFile::from_bytes(&bytes).unwrap_or_else(|e| panic!("{}", e.message()));
    Scene {
        sheet: sh,
        stored,
        file,
    }
}

fn with_planes(sc: &Scene) -> Sheet {
    let mut sh = sc.sheet.clone();
    attach_planes(&sc.file, std::slice::from_mut(&mut sh), 0).expect("attach");
    sh
}

/// A stored cell: (level, brick, cell), its box corners and its tree.
type StoredCell = ((usize, usize, usize), DVec3, DVec3, Built);

/// Every stored cell: (level, brick, cell), its box and its decoded tree (decoded here, not by the march's reader).
fn stored_cells(sc: &Scene) -> Vec<StoredCell> {
    let boxes = sc.stored.cell_boxes(&sc.sheet).expect("boxes");
    let mut keys = Vec::new();
    for (li, bricks) in sc.stored.levels.iter().enumerate() {
        for br in bricks {
            for c in (0..BRICK * BRICK * BRICK).filter(|c| br.mask[c / 32] >> (c % 32) & 1 == 1) {
                keys.push((li, br.brick as usize, c));
            }
        }
    }
    assert_eq!(keys.len(), boxes.len());
    keys.into_iter()
        .zip(boxes)
        .map(|(k, (lo, hi, t))| (k, lo, hi, t.to_built(lo, hi)))
        .collect()
}

/// Every leaf of a tree with its box (record leaves and empty boxes).
fn leaves<'a>(
    b: &'a Built,
    lo: DVec3,
    hi: DVec3,
    out: &mut Vec<(DVec3, DVec3, Option<&'a PlaneRecord>)>,
) {
    match b {
        Built::Split(kids) => {
            for (k, kid) in kids.iter().enumerate() {
                let (clo, chi) = child_box(lo, hi, k);
                leaves(kid, clo, chi, out);
            }
        }
        Built::Record(r) => out.push((lo, hi, Some(r))),
        _ => out.push((lo, hi, None)),
    }
}

/// The brute-force leaf of `x` (inside the root box `rlo`..`rhi`): the one leaf box holding `x` half-open per axis,
/// the root's upper faces closed.
fn brute_leaf<'a>(
    all: &[(DVec3, DVec3, Option<&'a PlaneRecord>)],
    x: DVec3,
    rhi: DVec3,
) -> (DVec3, DVec3, Option<&'a PlaneRecord>) {
    let inside =
        |v: f64, lo: f64, hi: f64, root_hi: f64| v >= lo && (v < hi || (v == hi && hi == root_hi));
    let found: Vec<_> = all
        .iter()
        .filter(|(lo, hi, _)| {
            inside(x.x, lo.x, hi.x, rhi.x)
                && inside(x.y, lo.y, hi.y, rhi.y)
                && inside(x.z, lo.z, hi.z, rhi.z)
        })
        .collect();
    assert_eq!(
        found.len(),
        1,
        "point {x:?}: {} leaf boxes hold it",
        found.len()
    );
    *found[0]
}

fn clamp(x: DVec3, lo: DVec3, hi: DVec3) -> DVec3 {
    x.max(lo).min(hi)
}

/// Deterministic points in [0, 1)^3 (a 64-bit LCG).
fn unit_points(n: usize, seed: u64) -> Vec<DVec3> {
    let mut s = seed;
    let mut next = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n).map(|_| DVec3::new(next(), next(), next())).collect()
}

/// The split planes of a tree (each split node's midpoint), to put points on them.
fn split_mids(b: &Built, lo: DVec3, hi: DVec3, out: &mut Vec<DVec3>) {
    if let Built::Split(kids) = b {
        out.push((lo + hi) * 0.5);
        for (k, kid) in kids.iter().enumerate() {
            let (clo, chi) = child_box(lo, hi, k);
            split_mids(kid, clo, chi, out);
        }
    }
}

#[test]
fn record_value_is_the_brute_force_leaf_at_the_clamped_point() {
    let mut compared = 0usize;
    let mut on_split = 0usize;
    let mut outside = 0usize;
    for phi in [20.0, 60.0, 120.0, -60.0] {
        let sc = scene(phi);
        let sh = with_planes(&sc);
        let ps = sh.planes.as_ref().expect("planes");
        for ((l, b, c), lo, hi, tree) in stored_cells(&sc) {
            let mut all = Vec::new();
            leaves(&tree, lo, hi, &mut all);
            let mut mids = Vec::new();
            split_mids(&tree, lo, hi, &mut mids);
            let size = hi - lo;
            let mut pts: Vec<(DVec3, bool)> =
                unit_points(600, (l * 1_000_000 + b * 1000 + c) as u64)
                    .into_iter()
                    .map(|u| (lo + u * size, false))
                    .collect();
            // on every split plane: the midpoint, and points on each of its three planes
            for (m, u) in mids.iter().zip(unit_points(mids.len(), 7)) {
                let q = lo + u * size;
                pts.push((*m, true));
                pts.push((DVec3::new(m.x, q.y, q.z), true));
                pts.push((DVec3::new(q.x, m.y, q.z), true));
                pts.push((DVec3::new(q.x, q.y, m.z), true));
            }
            // on the cell's faces and corners
            for u in unit_points(60, 11) {
                let q = lo + u * size;
                pts.push((DVec3::new(lo.x, q.y, q.z), false));
                pts.push((DVec3::new(hi.x, q.y, q.z), false));
                pts.push((DVec3::new(q.x, lo.y, q.z), false));
                pts.push((DVec3::new(q.x, q.y, hi.z), false));
            }
            pts.push((lo, false));
            pts.push((hi, false));
            // just outside the box (the f32 lookup can name a cell whose f64 box misses the point by a rounding)
            let e = 1e-7 * size.x;
            for u in unit_points(40, 13) {
                let q = lo + u * size;
                pts.push((DVec3::new(lo.x - e, q.y, q.z), false));
                pts.push((DVec3::new(q.x, hi.y + e, q.z), false));
                outside += 2;
            }
            for (x, split) in pts {
                let got = ps.value_at(l, b, c, x).expect("a record cell");
                let xc = clamp(x, lo, hi);
                let (blo, bhi, rec) = brute_leaf(&all, xc, hi);
                let bd = (xc - blo).min(bhi - xc).min_element().max(0.0);
                let (s, db, reach) = match rec {
                    Some(r) => (r.s(xc), r.d_b(xc), r.s(xc).abs().min(bd)),
                    None => (bd, D_B_OUTSIDE, bd),
                };
                assert_eq!(
                    [got.s, got.db, got.reach].map(f64::to_bits),
                    [s, db, reach].map(f64::to_bits),
                    "fold {phi}: cell ({l}, {b}, {c}) at {x:?}: march ({}, {}, {}) vs brute ({s}, {db}, {reach})",
                    got.s,
                    got.db,
                    got.reach
                );
                assert_eq!(got.leaf, rec.is_some());
                compared += 1;
                on_split += usize::from(split);
            }
        }
    }
    // the fold records are single leaves (no split): the split planes are pinned by the split tree test below
    assert!(
        compared > 0 && outside > 0,
        "compared {compared}, outside {outside}"
    );
    println!("record march leaf pick: {compared} points bit-equal ({on_split} on split planes, {outside} outside the box)");
}

// five strips folded up and down along x, four creases in the box off the dyadic grid: more planes than one record holds,
// so the box splits and every leaf is certified. The descent of `tree_value` (clamp to the box, the upper child on a
// split plane) against the brute-force leaf of the clamped point
#[test]
fn tree_value_on_a_split_tree_is_the_brute_force_leaf() {
    let xs = [-0.5, -0.036, -0.012, 0.014, 0.038, 0.5];
    let at =
        |i: usize, y: f64| DVec3::new(xs[i], y, if i.is_multiple_of(2) { -0.014 } else { -0.007 });
    let faces: Vec<Face> = (0..5)
        .flat_map(|i| {
            let (a, b, c, d) = (at(i, -1.0), at(i + 1, -1.0), at(i + 1, 1.0), at(i, 1.0));
            [Face::new(a, b, c), Face::new(a, c, d)]
        })
        .collect();
    let (lo, hi) = (DVec3::splat(-0.05), DVec3::splat(0.05));
    let tree = build_cell_counted(&faces, &[], lo, hi, 0, D_MAX).0;
    let st = tree.stats();
    assert!(st.errors == 0 && st.depth >= 1, "{st:?}");
    let mut all = Vec::new();
    leaves(&tree, lo, hi, &mut all);
    let mut mids = Vec::new();
    split_mids(&tree, lo, hi, &mut mids);
    let size = hi - lo;
    let mut pts: Vec<DVec3> = unit_points(4000, 3)
        .into_iter()
        .map(|u| lo + u * size)
        .collect();
    let mut on_split = 0usize;
    for (m, u) in mids.iter().zip(unit_points(mids.len(), 5)) {
        let q = lo + u * size;
        pts.extend([
            *m,
            DVec3::new(m.x, q.y, q.z),
            DVec3::new(q.x, m.y, q.z),
            DVec3::new(q.x, q.y, m.z),
        ]);
        on_split += 4;
    }
    let mut outside = 0usize;
    for u in unit_points(200, 9) {
        let q = lo + u * size;
        pts.extend([
            DVec3::new(lo.x - 0.01, q.y, q.z),
            DVec3::new(q.x, hi.y + 0.01, q.z),
            DVec3::new(q.x, q.y, hi.z + 1e-9),
        ]);
        outside += 3;
    }
    let mut records = 0usize;
    for x in &pts {
        // `tree_value` takes a point already in the box (`value_at` clamps first): the outside points land on its faces
        let xc = clamp(*x, lo, hi);
        let got = tree_value(&tree, xc, lo, hi);
        let (blo, bhi, rec) = brute_leaf(&all, xc, hi);
        let bd = (xc - blo).min(bhi - xc).min_element().max(0.0);
        let want = match rec {
            Some(r) => [r.s(xc), r.d_b(xc), r.s(xc).abs().min(bd)],
            None => [bd, D_B_OUTSIDE, bd],
        };
        assert_eq!(
            [got.s, got.db, got.reach].map(f64::to_bits),
            want.map(f64::to_bits),
            "at {x:?}: ({}, {}, {}) vs {want:?}",
            got.s,
            got.db,
            got.reach
        );
        assert_eq!(got.leaf, rec.is_some());
        records += usize::from(rec.is_some());
    }
    assert!(
        !mids.is_empty() && on_split > 0 && outside > 0 && records > 0,
        "splits {}, on split planes {on_split}, outside {outside}, record leaves {records}",
        mids.len()
    );
    println!(
        "split tree (depth {}): {} points bit-equal ({on_split} on split planes, {outside} outside, {records} in record leaves)",
        st.depth,
        pts.len()
    );
}

#[test]
fn samples_in_record_cells_are_tagged_record_and_empty_boxes_never_accept() {
    let (mut tagged, mut empty_pts) = (0usize, 0usize);
    // -135: the concave fold whose records split, so the trees hold empty boxes
    for phi in [20.0, 60.0, 120.0, -60.0, -135.0] {
        let sc = scene(phi);
        let sh = with_planes(&sc);
        for (_, lo, hi, tree) in stored_cells(&sc) {
            let mut all = Vec::new();
            leaves(&tree, lo, hi, &mut all);
            for (blo, bhi, rec) in all {
                // interior points only: on a shared face the f32 lookup may name the neighbour cell
                for u in unit_points(20, 17) {
                    let x = blo + (bhi - blo) * (0.1 + 0.8 * u);
                    let p = x.as_vec3();
                    let smp = sh.sample(p, ValidRule::CellV1);
                    // the f32 point may round into a neighbouring cell; count only points that stay in this leaf box
                    let xp = p.as_dvec3();
                    if xp.cmplt(blo).any() || xp.cmpge(bhi).any() {
                        continue;
                    }
                    assert_eq!(smp.source, EvalSource::Record, "fold {phi} at {p:?}");
                    tagged += 1;
                    if rec.is_none() {
                        assert_eq!(smp.db, D_B_OUTSIDE as f32);
                        assert!(f64::from(smp.db) > EPS_SEAM && smp.s >= 0.0);
                        empty_pts += 1;
                    }
                }
            }
        }
    }
    assert!(tagged > 0, "0 samples tagged");
    assert!(empty_pts > 0, "0 samples in empty boxes");
    println!("record march: {tagged} samples tagged Record, {empty_pts} in empty boxes");
}

/// The first accepted crossing along the ray from stepping it at `dt`: a sign change of `s` between two samples, taken
/// at the midpoint when the midpoint's leaf accepts it (|s| <= JUMP_S, d_b <= band(h), h the leaf box's edge). Record cells are read from the
/// decoded leaves by brute force; elsewhere from the sheet's own sample (the trilinear field).
fn reference_first_accept(
    sc: &Scene,
    sh: &Sheet,
    o: Vec3,
    d: Vec3,
    tmax: f64,
    dt: f64,
) -> Option<f64> {
    let cells = stored_cells(sc);
    let leaf_sets: Vec<_> = cells
        .iter()
        .map(|(_, lo, hi, t)| {
            let mut all = Vec::new();
            leaves(t, *lo, *hi, &mut all);
            (*lo, *hi, all)
        })
        .collect();
    // (s, whether a crossing there is accepted, whether x is in an empty box): a record leaf by its record (|s| <=
    // JUMP_S, d_b <= band(h)), an empty box never, elsewhere the march's acceptance of the trilinear sample (unmasked,
    // |s| <= JUMP_S, d_b <= step / 2)
    let value = |t: f64| -> (f64, bool, bool) {
        let x = o.as_dvec3() + d.as_dvec3() * t;
        for (lo, hi, all) in &leaf_sets {
            if x.cmpge(*lo).all() && x.cmplt(*hi).all() {
                let (blo, bhi, rec) = brute_leaf(all, x, *hi);
                return match rec {
                    // the record's acceptance (PlaneRecord::accepts): |s| <= tau_s, d_b <= band(h)
                    Some(r) => {
                        let s = r.s(x);
                        let w = band(cell_centre_size(blo, bhi).1);
                        (s, s.abs() <= f64::from(JUMP_S) && r.d_b(x) <= w, false)
                    }
                    None => ((x - blo).min(bhi - x).min_element(), false, true),
                };
            }
        }
        let s = sh.sample(x.as_vec3(), ValidRule::CellV1);
        let ok = s.inside && !s.masked && s.s.abs() <= JUMP_S && s.db <= 0.5 * s.db_step;
        (f64::from(if s.inside { s.s } else { s.g }), ok, false)
    };
    let n = (tmax / dt) as usize;
    let (mut prev, _, mut prev_empty) = value(0.0);
    for i in 1..=n {
        let t = i as f64 * dt;
        let (cur, _, cur_empty) = value(t);
        // a sign change with either step end in an empty box is the empty box's +bd against a leaf's s,
        // never a crossing (refused wherever the midpoint falls)
        if (prev < 0.0) != (cur < 0.0) && !prev_empty && !cur_empty && value(t - 0.5 * dt).1 {
            return Some(t - 0.5 * dt);
        }
        (prev, prev_empty) = (cur, cur_empty);
    }
    None
}

/// Rays at 1-30 degrees to the fold's faces crossing the record cells; the march's first hit against the reference.
fn march_matches_reference(phi: f64, label: &str) -> (usize, usize) {
    let sc = scene(phi);
    let sh = with_planes(&sc);
    let field = SheetField::new(vec![sh.clone()], ValidRule::CellV1);
    let (mut rays, mut hits) = (0usize, 0usize);
    let dt = 1e-4 * f64::from(H);
    let mut bad = Vec::new();
    for (i, ang) in [1.0f64, 5.0, 15.0, 30.0].iter().enumerate() {
        for (j, x0) in [0.7f32, 1.3, 2.1].iter().enumerate() {
            for side in [-1.0f32, 1.0] {
                // start off the fold line, aim through the fold region at `ang` to the first strip (z = 0 plane)
                let a = ang.to_radians();
                let d = Vec3::new(0.11 * side, dcos(a) as f32, -(dsin(a) as f32)).normalize();
                let o = Vec3::new(*x0, -0.45 + 0.05 * j as f32, 0.2 * side + 0.03 * i as f32);
                let tmax = 2.0f32;
                let want = reference_first_accept(&sc, &sh, o, d, f64::from(tmax), dt);
                let got = match field.march_decided(o, d, tmax).expect("decided") {
                    MarchResult::Hit(h) => Some(f64::from(h.t)),
                    MarchResult::Miss => None,
                    MarchResult::Undecided => panic!("undecided"),
                };
                rays += 1;
                match (want, got) {
                    (Some(w), Some(g)) if (w - g).abs() <= dt + f64::from(f32::EPSILON) * 4.0 => {
                        hits += 1;
                    }
                    (None, None) => {}
                    (w, g) => bad.push(format!(
                        "{label} ang {ang} x0 {x0} side {side}: reference {w:?}, march {g:?}"
                    )),
                }
            }
        }
    }
    assert!(hits > 0, "{label}: 0 hits compared over {rays} rays");
    assert!(
        bad.is_empty(),
        "{label}: {} of {rays} rays differ:\n{}",
        bad.len(),
        bad.join("\n")
    );
    (rays, hits)
}

#[test]
fn march_first_hit_matches_the_stepped_reference_on_the_rim_45_scene() {
    let (rays, hits) = march_matches_reference(45.0, "rim 45");
    println!(
        "record march rim 45: {rays} rays agree with the reference ({hits} hits, {} misses)",
        rays - hits
    );
}

#[test]
fn march_first_hit_matches_the_stepped_reference_on_the_concave_fold() {
    let (rays, hits) = march_matches_reference(-135.0, "min2 switch");
    println!(
        "record march min2 switch: {rays} rays agree with the reference ({hits} hits, {} misses)",
        rays - hits
    );
}

#[test]
fn attach_refuses_mixed_foreign_and_short_files() {
    let sc = scene(60.0);
    // a sheet that already holds kink cells
    let (v, f, rim) = fold(60f64.to_radians());
    let geom = SheetGeom {
        verts: &v,
        faces: &f,
        rim: &rim,
        slab: 2.0 * f64::from(H),
        uv: None,
        nrm: None,
    };
    let mut with_kink = sc.sheet.clone();
    with_kink.kink = Some(std::sync::Arc::new(KinkSheet::from_geom(&geom)));
    let e = attach_planes(&sc.file, std::slice::from_mut(&mut with_kink), 0).expect_err("mixed");
    assert!(e.contains("never both"), "{e}");
    assert!(with_kink.planes.is_none());
    // records built on another level index: a field one cell shifted
    let mut shifted = sc.sheet.clone();
    shifted.levels[0].lo += Vec3::splat(H);
    let e = attach_planes(&sc.file, std::slice::from_mut(&mut shifted), 0).expect_err("foreign");
    assert!(e.contains("another level index"), "{e}");
    assert!(shifted.planes.is_none());
    // a file with fewer sheets than asked
    let mut two = vec![sc.sheet.clone(), sc.sheet.clone()];
    let e = attach_planes(&sc.file, &mut two, 0).expect_err("short");
    assert!(e.contains("of 1"), "{e}");
    // a sheet holding both is refused by validation too
    let mut both = with_planes(&sc);
    both.kink = Some(std::sync::Arc::new(KinkSheet::from_geom(&geom)));
    assert!(both.validate().is_err());
}

// attach_planes is all-or-nothing: when one sheet of the call is refused, no sheet of the call takes records, so a
// field is never left with records on some sheets and the interpolated path on the others. Two refusals of the 2nd of
// 2 sheets: one found before any record is built (the sheet holds kink cells) and one found while building (the sheet
// sits on another level index). Mutants that set `planes` inside either loop leave the 1st sheet with records: red
#[test]
fn attach_refused_on_the_second_sheet_leaves_the_first_unchanged() {
    let sc = scene(60.0);
    let file = AsplFile {
        sheets: vec![sc.stored.clone(), sc.stored.clone()],
    };
    // control: both sheets plain, both take records
    let mut ok = vec![sc.sheet.clone(), sc.sheet.clone()];
    attach_planes(&file, &mut ok, 0).expect("two plain sheets");
    assert!(ok.iter().all(|s| s.planes.is_some()));
    // the 2nd holds kink cells
    let (v, f, rim) = fold(60f64.to_radians());
    let geom = SheetGeom {
        verts: &v,
        faces: &f,
        rim: &rim,
        slab: 2.0 * f64::from(H),
        uv: None,
        nrm: None,
    };
    let mut with_kink = sc.sheet.clone();
    with_kink.kink = Some(std::sync::Arc::new(KinkSheet::from_geom(&geom)));
    let mut pair = vec![sc.sheet.clone(), with_kink];
    let e = attach_planes(&file, &mut pair, 0).expect_err("2nd holds kink");
    assert!(e.contains("sheet 1") && e.contains("never both"), "{e}");
    assert!(
        pair[0].planes.is_none(),
        "kink refusal: the 1st sheet took records"
    );
    assert!(pair[1].planes.is_none());
    // the 2nd sits on another level index
    let mut shifted = sc.sheet.clone();
    shifted.levels[0].lo += Vec3::splat(H);
    let mut pair = vec![sc.sheet, shifted];
    let e = attach_planes(&file, &mut pair, 0).expect_err("2nd foreign");
    assert!(
        e.contains("sheet 1") && e.contains("another level index"),
        "{e}"
    );
    assert!(
        pair[0].planes.is_none(),
        "foreign refusal: the 1st sheet took records"
    );
    assert!(pair[1].planes.is_none());
}

// The record run with the triangle path compiled out must give the same hits as the run with it
// compiled in. Both builds print this digest over every ray's (scene, outcome, t bits, sheet); the job that runs the
// two builds compares the two lines (a hit count of 0 fails here, so an empty digest cannot match)
#[test]
fn record_march_hits_digest_for_the_feature_off_comparison() {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    let (mut rays, mut hits) = (0usize, 0usize);
    for phi in [20.0f64, 60.0, 120.0, -60.0, 45.0, -135.0] {
        let sc = scene(phi);
        let field = SheetField::new(vec![with_planes(&sc)], ValidRule::CellV1);
        for ang in [1.0f64, 3.0, 5.0, 15.0, 30.0, 60.0] {
            for x0 in [0.4f32, 0.7, 1.0, 1.3, 1.7, 2.1] {
                for side in [-1.0f32, 1.0] {
                    let a = ang.to_radians();
                    let d = Vec3::new(0.11 * side, dcos(a) as f32, -(dsin(a) as f32)).normalize();
                    let o = Vec3::new(x0, -0.45, 0.2 * side);
                    let (kind, t, s) = match field.march_decided(o, d, 2.0).expect("decided") {
                        MarchResult::Hit(hit) => {
                            hits += 1;
                            (1u8, hit.t.to_bits(), hit.sheet as u32)
                        }
                        MarchResult::Miss => (0, 0, 0),
                        MarchResult::Undecided => panic!("fold {phi}: undecided"),
                    };
                    h.update(phi.to_bits().to_le_bytes());
                    h.update([kind]);
                    h.update(t.to_le_bytes());
                    h.update(s.to_le_bytes());
                    rays += 1;
                }
            }
        }
    }
    assert!(hits > 0 && hits < rays, "{hits} hits of {rays} rays");
    let hex = h.finalize().iter().fold(String::new(), |mut s, b| {
        use std::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
        s
    });
    println!(
        "record march digest {hex} rays {rays} hits {hits} triangle-cells {}",
        cfg!(feature = "triangle-cells")
    );
}

// the kink file refuses a sheet that already holds plane records (the mirror of `attach_planes` refusing a sheet that
// holds kink cells): one source per sheet, whichever sidecar is attached second
#[test]
fn kink_attach_refuses_a_sheet_that_holds_plane_records() {
    let sc = scene(60.0);
    let (v, f, rim) = fold(60f64.to_radians());
    let geom = SheetGeom {
        verts: &v,
        faces: &f,
        rim: &rim,
        slab: 2.0 * f64::from(H),
        uv: None,
        nrm: None,
    };
    let (rec, _) = kink_sheet(&geom, &sc.sheet, 0.01);
    assert!(rec.is_some(), "the fold has kink cells to write");
    let mut bytes = Vec::new();
    write_askc(
        &mut bytes,
        &[(rec, 2.0 * f64::from(H), sc.sheet.levels.len())],
    )
    .expect("write");
    let kf = KinkFile::read(&mut &bytes[..]).expect("read");
    // the plain sheet takes the kink file (the refusal is the records' doing, not the file's)
    let mut plain = sc.sheet.clone();
    kf.attach(std::slice::from_mut(&mut plain), 0)
        .expect("a sheet without records");
    assert!(plain.kink.is_some());
    let mut recorded = with_planes(&sc);
    let e = kf
        .attach(std::slice::from_mut(&mut recorded), 0)
        .expect_err("records and kink cells");
    assert!(e.to_string().contains("never both"), "{e}");
    assert!(recorded.kink.is_none());
}

// with triangle-cells compiled out the march holds no triangle evaluation, so a field whose sheet holds kink cells is
// refused at validation; with the feature on the same sheet validates. The triangle-cells-off lane runs this file in
// both builds, so each arm runs. A build without the refusal validates the kink sheet with the feature off: red
#[test]
fn a_sheet_with_kink_cells_validates_only_with_triangle_cells() {
    let sc = scene(60.0);
    let (v, f, rim) = fold(60f64.to_radians());
    let geom = SheetGeom {
        verts: &v,
        faces: &f,
        rim: &rim,
        slab: 2.0 * f64::from(H),
        uv: None,
        nrm: None,
    };
    let (rec, _) = kink_sheet(&geom, &sc.sheet, 0.01);
    assert!(rec.is_some(), "the fold has kink cells to write");
    let mut bytes = Vec::new();
    write_askc(
        &mut bytes,
        &[(rec, 2.0 * f64::from(H), sc.sheet.levels.len())],
    )
    .expect("write");
    let kf = KinkFile::read(&mut &bytes[..]).expect("read");
    let mut sh = sc.sheet;
    kf.attach(std::slice::from_mut(&mut sh), 0)
        .expect("a sheet without records");
    assert!(sh.kink.is_some());
    let r = sh.validate();
    #[cfg(feature = "triangle-cells")]
    r.expect("a kink sheet validates with triangle-cells");
    #[cfg(not(feature = "triangle-cells"))]
    {
        let e = r.expect_err("a kink sheet without triangle-cells");
        assert!(
            e.to_string().contains("no triangle-cells evaluation"),
            "{e}"
        );
    }
}

/// The first hit along each ray, march against the stepped reference; returns (rays, hits) and fails on any difference.
fn march_against_reference(sc: &Scene, rays: &[(Vec3, Vec3, f32)], label: &str) -> (usize, usize) {
    let sh = with_planes(sc);
    let field = SheetField::new(vec![sh.clone()], ValidRule::CellV1);
    let dt = 1e-4 * f64::from(H);
    let (mut hits, mut bad) = (0usize, Vec::new());
    for &(o, d, tmax) in rays {
        let want = reference_first_accept(sc, &sh, o, d, f64::from(tmax), dt);
        let got = match field.march_decided(o, d, tmax).expect("decided") {
            MarchResult::Hit(h) => Some(f64::from(h.t)),
            MarchResult::Miss => None,
            MarchResult::Undecided => panic!("{label}: undecided"),
        };
        match (want, got) {
            (Some(w), Some(g)) if (w - g).abs() <= dt + f64::from(f32::EPSILON) * 4.0 => hits += 1,
            (None, None) => {}
            (w, g) => bad.push(format!(
                "{label} o {o:?} d {d:?}: reference {w:?}, march {g:?}"
            )),
        }
    }
    assert!(
        bad.is_empty(),
        "{label}: {} of {} rays differ:\n{}",
        bad.len(),
        rays.len(),
        bad.join("\n")
    );
    (rays.len(), hits)
}

// the step is min(|s|, bd), a lower bound of the distance to the leaf's zero set: rays that cross the
// fold's crease a short way past its line pass through the thin wedge between the two faces, so their first hit is
// followed within a small fraction of a cell by a second crossing. A step larger than |s| (sqrt(s^2 + bd^2), say) jumps
// both crossings and the sign it sees at the far end is the sign it left: the hit is lost. The reference steps at
// 1e-4 h; the rays where the two crossings lie within h / 8 are counted and must exist
#[test]
fn grazing_rays_through_the_crease_wedge_keep_their_first_hit() {
    let (mut rays_all, mut hits_all, mut thin) = (0usize, 0usize, 0usize);
    let dt = 1e-4 * f64::from(H);
    for phi in [20.0f64, 60.0, -60.0, -135.0] {
        let sc = scene(phi);
        let sh = with_planes(&sc);
        // the wedge's bisector in the y-z plane, both ways (the faces' wedge and the opposite one)
        let half = (0.5 * phi).to_radians();
        let mut rays = Vec::new();
        for flip in [1.0f64, -1.0] {
            let bis = DVec3::new(0.0, dcos(half), dsin(half)) * flip;
            let across = DVec3::new(0.0, -bis.z, bis.y);
            for off in [0.004f64, 0.012, 0.03] {
                for x0 in [0.9f64, 1.7] {
                    // a ray across the bisector at `off` from the crease, from 0.4 to one side to 0.4 to the other
                    let c = DVec3::new(x0, 0.0, 0.0) + bis * off;
                    let o = c - across * 0.4;
                    rays.push((o.as_vec3(), across.as_vec3(), 0.8f32));
                }
            }
        }
        for &(o, d, tmax) in &rays {
            if let Some(w) = reference_first_accept(&sc, &sh, o, d, f64::from(tmax), dt) {
                let o2 = o + d * (w + dt) as f32;
                if let Some(w2) = reference_first_accept(&sc, &sh, o2, d, f64::from(tmax) - w, dt) {
                    if w2 + dt < f64::from(H) / 8.0 {
                        thin += 1;
                    }
                }
            }
        }
        let (r, h) = march_against_reference(&sc, &rays, &format!("crease wedge {phi}"));
        rays_all += r;
        hits_all += h;
    }
    println!("record march crease wedge: {rays_all} rays agree with the reference ({hits_all} hits, {thin} with a second crossing within h/8)");
    assert!(hits_all > 0, "0 hits");
    assert!(
        thin > 0,
        "no ray crosses the wedge twice within h/8 (the step bound is not exercised)"
    );
}

// an empty box reads s = +bd and never accepts: rays along the axes through points in the empty boxes of
// the concave fold's split records cross an empty box's face into a record leaf where s < 0; the march bisects that
// sign change and refuses it (counted), and its first hit agrees with the reference, which never accepts in an empty
// box. An empty box that read s < 0 or accepted would hit at the face
#[test]
fn rays_across_empty_box_faces_refuse_the_spurious_crossing() {
    let sc = scene(-135.0);
    let mut starts = Vec::new();
    for (_, lo, hi, tree) in stored_cells(&sc) {
        let mut all = Vec::new();
        leaves(&tree, lo, hi, &mut all);
        for (blo, bhi, rec) in all {
            if rec.is_none() && starts.len() < 6 {
                starts.push(0.5 * (blo + bhi));
            }
        }
    }
    assert!(!starts.is_empty(), "no empty box in the scene's records");
    let mut rays = Vec::new();
    for x in &starts {
        for dir in [
            DVec3::X,
            DVec3::Y,
            DVec3::Z,
            -DVec3::X,
            -DVec3::Y,
            -DVec3::Z,
        ] {
            // start 0.1 before the box, inside the level (outside it the walk steps by the band bound, max(box
            // distance, 3 coarse cells), which this fixture level, with surface near its boundary, does not honour)
            rays.push(((*x - dir * 0.1).as_vec3(), dir.as_vec3(), 0.4f32));
        }
    }
    let _ = take_record_march_cost();
    let (rays_n, hits) = march_against_reference(&sc, &rays, "empty box faces");
    let cost = take_record_march_cost();
    let refused = cost.empty_face_refusals;
    // the walk fallback across a record / non-record face: its skip reads the side the f32 crossing rounds to, so it
    // is pinned that the bracket accepts none (the lol bundle pins the same)
    println!(
        "fallback brackets across a record / non-record face: {}, accepted {}",
        cost.fallback_face_crossings, cost.fallback_face_accepts
    );
    assert!(
        cost.fallback_face_crossings > 0,
        "no fallback bracket across a record / non-record face was judged"
    );
    assert_eq!(
        cost.fallback_face_accepts, 0,
        "fallback brackets across a record / non-record face accepted"
    );
    println!("record march empty box faces: {rays_n} rays from {} empty boxes agree with the reference ({hits} hits), {refused} crossings refused at an empty box's face", starts.len());
    assert!(
        refused > 0,
        "no crossing refused at an empty box's face (the rule is not exercised)"
    );
}

// a record crossing is accepted by the record (PlaneRecord::accepts: |s| <= tau_s, d_b <= band(h)), not by
// the level's trilinear d_b step: in a brick whose d_b row is constant (step 0) a ray 0.0004 past the rim of the fold's
// face z = 0 hits that face at z = 0, and rays 0.005 and 0.03 past it miss: band(h) = 1.24e-3 at h = 0.3 (by hand:
// 1.65e-3 - 4.09e-4) and at most EPS_SEAM / 4 at any h. A march that accepted a record crossing by d_b <= step / 2
// would refuse the first (0.0004 > 0), one that accepted it by d_b <= EPS_SEAM would take the second
#[test]
fn a_record_crossing_past_the_rim_within_the_band_is_accepted_where_the_db_step_is_zero() {
    let sc = scene_db(60.0, Some(-1.0));
    let sh = with_planes(&sc);
    let field = SheetField::new(vec![sh.clone()], ValidRule::CellV1);
    let d = Vec3::new(0.0, 0.0, -1.0);
    let o = Vec3::new(-0.0004, 0.5, 0.4);
    let at = Vec3::new(-0.0004, 0.5, 0.0);
    let smp = sh.sample(at, ValidRule::CellV1);
    assert_eq!(smp.source, EvalSource::Record);
    assert_eq!(smp.db_step, 0.0, "the brick's d_b step");
    assert!(
        smp.db > 0.0 && f64::from(smp.db) <= band(f64::from(H)),
        "d_b at the crossing {}",
        smp.db
    );
    let hit = match field.march_decided(o, d, 0.8).expect("decided") {
        MarchResult::Hit(h) => h.t,
        other => panic!("0.0004 past the rim: {other:?}"),
    };
    // oracle: the face z = 0, 0.4 below the origin (the record's plane, quantised: within 2^-12 of a cell)
    assert!((hit - 0.4).abs() <= H / 4096.0, "hit at t {hit}");
    for past in [0.005f32, 0.03] {
        let far = Vec3::new(-past, 0.5, 0.4);
        let smp = sh.sample(Vec3::new(-past, 0.5, 0.0), ValidRule::CellV1);
        assert_eq!(smp.source, EvalSource::Record);
        assert!(
            f64::from(smp.db) > EPS_SEAM / 4.0,
            "d_b {past} past the rim {}",
            smp.db
        );
        assert!(
            matches!(
                field.march_decided(far, d, 0.8).expect("decided"),
                MarchResult::Miss
            ),
            "{past} past the rim is a hit"
        );
    }
    // the edge of the band: rays every 0.05 band from the rim to twice the band hit exactly where d_b is within it. The
    // width is the number worked out by hand above, not a call of `band`
    const W: f64 = 1.2407e-3;
    // rays judged with a hit and with a miss, and those of each within a tenth of the band from its edge
    let (mut hits, mut misses, mut near_in, mut near_out) = (0, 0, 0, 0);
    for i in 1..=40 {
        let past = (0.05 * W * f64::from(i)) as f32;
        let db = f64::from(sh.sample(Vec3::new(-past, 0.5, 0.0), ValidRule::CellV1).db);
        if (db - W).abs() < 1e-6 {
            continue;
        }
        let r = field
            .march_decided(Vec3::new(-past, 0.5, 0.4), d, 0.8)
            .expect("decided");
        let hit = matches!(r, MarchResult::Hit(_));
        assert_eq!(hit, db < W, "{past} past the rim, d_b {db}: {r:?}");
        if hit {
            hits += 1;
            near_in += usize::from(db >= 0.9 * W);
        } else {
            misses += 1;
            near_out += usize::from(db <= 1.1 * W);
        }
    }
    println!("band edge: {hits} hits ({near_in} within a tenth of the edge), {misses} misses ({near_out})");
    assert!(
        near_in > 0 && near_out > 0,
        "no ray next to the band's edge: {near_in} inside, {near_out} outside"
    );
}

// on the walk an empty-face sign change is refused and the leaf's own root is searched from the face: the
// concave fold's ray that runs 3e-8 beside an empty box's face (x = -0.0005, a depth-3 split plane) and enters a record
// leaf where s = -0.0166 (|s| <= tau_s, d_b <= band(h), so the record alone would accept there) must hit the face
// z = y at the stepped reference's t, from every start along it: a walk that accepted at the empty face hits early
// (t 0.4125), one that stopped after the refusal misses
#[test]
fn the_ray_beside_an_empty_box_hits_the_leaf_root_from_every_start() {
    let sc = scene(-135.0);
    let sh = with_planes(&sc);
    let field = SheetField::new(vec![sh.clone()], ValidRule::CellV1);
    // inside the level (z >= -1.007): outside it the walk steps by the band bound, which this fixture does not honour
    let o = Vec3::new(-0.000_499_971_2, -0.6835, -0.9);
    let d = Vec3::Z;
    let dt = 1e-4 * f64::from(H);
    let want = reference_first_accept(&sc, &sh, o, d, 0.4, dt).expect("the reference hits");
    let mut got = Vec::new();
    for t0 in [0.0f32, 0.1, 0.19] {
        let t = match field
            .march_decided(o + d * t0, d, 0.4 - t0)
            .expect("decided")
        {
            MarchResult::Hit(h) => f64::from(t0) + f64::from(h.t),
            other => panic!("from t0 {t0}: {other:?}"),
        };
        assert!(
            (t - want).abs() <= dt + 4.0 * f64::from(f32::EPSILON),
            "from t0 {t0}: march {t}, reference {want}"
        );
        got.push((t0, t));
    }
    let spread = got.iter().map(|g| g.1).fold(f64::NEG_INFINITY, f64::max)
        - got.iter().map(|g| g.1).fold(f64::INFINITY, f64::min);
    println!("record march beside an empty box: reference {want}, march {got:?}, spread over starts {spread:e}");
}

// the leaf's own root a hair past the empty box's face: the same ray as above moved along y so the
// face z = y crosses 0.001..0.006 past the empty/leaf face z = -0.707, inside one floor step and one cell; a walk
// that stops after refusing the empty face's sign change loses that root
#[test]
fn the_leaf_root_just_past_an_empty_face_is_found_after_the_refusal() {
    let sc = scene(-135.0);
    let sh = with_planes(&sc);
    let field = SheetField::new(vec![sh.clone()], ValidRule::CellV1);
    let d = Vec3::Z;
    let dt = 1e-4 * f64::from(H);
    let _ = take_empty_face_refusals();
    let _ = take_root_work();
    let mut rows = Vec::new();
    let mut work = Vec::new();
    for y in [-0.701f32, -0.702, -0.703, -0.704, -0.705, -0.706] {
        let o = Vec3::new(-0.000_499_971_2, y, -0.9);
        let want = reference_first_accept(&sc, &sh, o, d, 0.4, dt).expect("the reference hits");
        let t = match field.march_decided(o, d, 0.4).expect("decided") {
            MarchResult::Hit(h) => f64::from(h.t),
            other => panic!("y {y}: {other:?}, reference {want}"),
        };
        assert!(
            (t - want).abs() <= dt + 4.0 * f64::from(f32::EPSILON),
            "y {y}: march {t}, reference {want}"
        );
        rows.push((y, want - 0.193));
        work.push(take_root_work());
    }
    println!(
        "record march root past an empty face: (cell walks, exact s samples) per ray {work:?}"
    );
    let refused = take_empty_face_refusals();
    assert!(refused > 0, "no sign change was refused at the empty face");
    println!(
        "record march root past an empty face: (y, hit past the face) {rows:?}, {refused} refusals"
    );
}

// the empty-box refusal of a bisected bracket, called directly: in the march no bracket with an
// end in an empty box reaches it (record cells skip the g-bisection fallback after a clear walk, and the walk and the
// cell search refuse the empty box's face themselves; the mutant accepting an empty end is red only here), so only this
// test reaches it. The fold -135 scene, x = -0.0005: z < -0.707 is an empty box beside the face x = -0.0005,
// z >= -0.707 a record leaf whose s is about -0.0166 at its face and crosses 0 at z = y = -0.6835.
#[test]
fn a_bracket_with_one_end_in_an_empty_box_is_refused_where_called_directly() {
    let sc = scene(-135.0);
    let sh = with_planes(&sc);
    let at = |z: f32| Vec3::new(-0.000_499_971_2, -0.6835, z);
    let (empty, leaf, past) = (at(-0.72), at(-0.705), at(-0.68));
    // the ends are what the comment says they are, read from the stored trees by brute force (not by the march)
    let cells = stored_cells(&sc);
    let probe = |p: Vec3| -> Option<f64> {
        let x = p.as_dvec3();
        let (_, lo, hi, t) = cells
            .iter()
            .find(|(_, lo, hi, _)| x.cmpge(*lo).all() && x.cmplt(*hi).all())
            .expect("a record cell");
        let mut all = Vec::new();
        leaves(t, *lo, *hi, &mut all);
        brute_leaf(&all, x, *hi).2.map(|r| r.s(x))
    };
    assert!(probe(empty).is_none(), "z -0.72 is not an empty box");
    let (sl, sp) = (probe(leaf), probe(past));
    assert!(
        sl.is_some_and(|v| v < 0.0) && sp.is_some_and(|v| v > 0.0),
        "leaf ends {sl:?} {sp:?}"
    );
    // empty | leaf with the midpoint in the leaf (whose |s| <= tau_s and d_b <= EPS_SEAM, so the leaf alone accepts)
    assert!(!sh.bracket_crossing_inside_hook(empty, leaf, leaf, ValidRule::CellV1));
    assert!(!sh.bracket_crossing_inside_hook(leaf, empty, leaf, ValidRule::CellV1));
    // leaf | leaf of one sign: the reach clamp's zero, refused
    assert!(!sh.bracket_crossing_inside_hook(leaf, at(-0.70), leaf, ValidRule::CellV1));
    // leaf | leaf across the leaf's own root: accepted
    assert!(sh.bracket_crossing_inside_hook(leaf, past, at(-0.6835), ValidRule::CellV1));
}

// the march's sign test reads the sign of s: in a record leaf g = sign(s) reach, and reach = min(|s|, bd) is 0 on the
// leaf box's face, so a leaf with s < 0 gave g = -0 there, which (g < 0) reads as not negative. A fixed step that lands
// exactly on that face (the fold -135 leaf z >= -0.707 beside the empty box, ray x = -0.0005) then compares the empty
// box's +bd before it and the face's -0 as one sign, and the face's -0 with the positive s past the leaf's root
// (z = y = -0.704, 0.003 past the face, inside the next step) as one sign again: the root is skipped. The stepped
// reference (which reads s) hits it.
#[test]
fn a_fixed_step_on_a_negative_leaf_face_keeps_the_root_just_past_it() {
    let sc = scene(-135.0);
    let sh = with_planes(&sc);
    let field = SheetField::new(vec![sh.clone()], ValidRule::CellV1);
    let face = -0.707f32;
    let (h, k) = (0.01f32, 20u32);
    let t_face = (f64::from(k) * f64::from(h)) as f32;
    let o = Vec3::new(-0.000_499_971_2, -0.704, face - t_face);
    let d = Vec3::Z;
    let p_face = o + d * t_face;
    // the precondition: step k lands on the face, in the leaf, with s < 0 and reach 0
    let at = sh.sample(p_face, ValidRule::CellV1);
    assert_eq!(p_face.z, face, "step {k} is not on the face");
    assert!(at.s < 0.0 && at.f == 0.0, "the face sample {at:?}");
    let dt = 1e-4 * f64::from(H);
    let want = reference_first_accept(&sc, &sh, o, d, 0.4, dt).expect("the reference hits");
    let got = match field.march_fixed_step(o, d, 0.4, h) {
        MarchResult::Hit(hh) => f64::from(hh.t),
        other => panic!("fixed step: {other:?}, reference {want}"),
    };
    assert!(
        (got - want).abs() <= dt + 4.0 * f64::from(f32::EPSILON),
        "fixed step {got}, reference {want} (face at {t_face})"
    );
    println!("record march fixed step on a negative leaf face: hit {got}, reference {want}, face at {t_face}, g there {:e}", at.g);
}

// the sheets without plane records march as before the record fixes: a digest of first hits over a ray grid on the
// fold and rim scenes' plain sheets (no records attached), in the three march modes, printed for the before / after
// comparison of a change confined to record cells
#[test]
fn plain_sheet_march_digest() {
    let mut digest = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |x: u64| {
        digest ^= x;
        digest = digest.wrapping_mul(0x0000_0100_0000_01b3);
    };
    let mut n = 0usize;
    for phi in [60.0, -135.0, 20.0] {
        let sc = scene(phi);
        let field = SheetField::new(vec![sc.sheet.clone()], ValidRule::CellV1);
        let mut ff = field.clone();
        ff.set_root_mode(RootMode::FixedFloor);
        for i in 0..12 {
            for j in 0..12 {
                let o = Vec3::new(-0.9 + 0.15 * i as f32, -0.9 + 0.15 * j as f32, -0.95);
                let d =
                    Vec3::new(0.05 * (i as f32 - 6.0), 0.03 * (j as f32 - 6.0), 1.0).normalize();
                for r in [
                    field
                        .march_decided(o, d, 2.0)
                        .unwrap_or(MarchResult::Undecided),
                    ff.march_decided(o, d, 2.0)
                        .unwrap_or(MarchResult::Undecided),
                    field.march_fixed_step(o, d, 2.0, 0.005),
                ] {
                    n += 1;
                    match r {
                        MarchResult::Hit(h) => eat(u64::from(h.t.to_bits()) << 1 | 1),
                        MarchResult::Miss => eat(2),
                        MarchResult::Undecided => eat(4),
                    }
                }
            }
        }
    }
    assert!(n > 0);
    println!("plain sheet march digest: {digest:016x} over {n} marches");
}

// exact_cell_root's and the walk's contract: Clear means no accepted root in the span. On the fold -135 scene the
// record leaf z >= -0.707 (its own root at z = y = -0.704) starts a cell whose neighbour below holds the empty box. The
// walk reaches that cell with its start rounded a hair before the face, so exact_cell_root's first sample is the empty
// box (+bd) against the leaf's s < 0: the bracket is refused and the search goes on to the root. The walk
// over the same face refuses it by its face rule and then searches the cell. Both answer Root, never Clear.
#[test]
fn a_cell_span_with_an_empty_face_and_then_a_root_returns_the_root() {
    let sc = scene(-135.0);
    let sh = with_planes(&sc);
    let x = -0.000_499_971_2f32;
    let cells = stored_cells(&sc);
    let inside = |p: DVec3| {
        cells
            .iter()
            .position(|(_, lo, hi, _)| p.cmpge(*lo).all() && p.cmplt(*hi).all())
    };
    // the record value by brute force: None in an empty box
    let probe = |p: DVec3| -> Option<f64> {
        let (_, lo, hi, t) = &cells[inside(p).expect("a record cell")];
        let mut all = Vec::new();
        leaves(t, *lo, *hi, &mut all);
        brute_leaf(&all, p, *hi).2.map(|r| r.s(p))
    };
    // the empty-box face along each candidate ray (the rays of the test above, whose marches count refusals): the last
    // brute-force sample in an empty box before the leaf's root, found by stepping 1e-5; the first ray whose root lies
    // in the cell just past that face
    let o_z = -0.9f32;
    let found = [-0.701f32, -0.702, -0.703, -0.704, -0.705, -0.706, -0.6835]
        .into_iter()
        .find_map(|y| {
            // the f32 points the march samples: o + d t
            let at = |t: f64| (Vec3::new(x, y, o_z) + Vec3::Z * t as f32).as_dvec3();
            let n = ((f64::from(y) - f64::from(o_z)) / 1e-5) as usize;
            let mut face = None;
            for i in 0..n {
                let t = i as f64 * 1e-5;
                let (here, next) = (at(t), at(t + 1e-5));
                if inside(here).is_some()
                    && probe(here).is_none()
                    && inside(next).is_some()
                    && probe(next).is_some_and(|v| v < 0.0)
                {
                    face = Some(t);
                }
            }
            // t: the last empty sample before the leaf
            let t_empty = face?;
            let k = inside(at(t_empty + 1e-5))?;
            let hi = cells[k].2;
            (f64::from(y) < hi.z).then_some((y, t_empty, k))
        });
    let (y, ta, k) =
        found.expect("no candidate ray has an empty face with the root in the cell past it");
    let hi = cells[k].2;
    let len = cells[k].2.z - cells[k].1.z;
    let o = Vec3::new(x, y, o_z);
    let d = Vec3::Z;
    let p_a = (o + d * ta as f32).as_dvec3();
    // the preconditions: the span's first sample is in an empty box, the root is past the face in the same cell
    assert!(
        probe(p_a).is_none(),
        "the start {p_a} is not in an empty box"
    );
    println!(
        "empty face after t {ta} on the ray y {y}, cell {:?}..{hi:?}",
        cells[k].1
    );
    let tb = (hi.z - f64::from(o_z)) - 1e-4 * len;
    let dt = 1e-4 * f64::from(H);
    let tol = dt + 4.0 * f64::from(f32::EPSILON);
    let want = reference_first_accept(&sc, &sh, o, d, tb, dt).expect("the reference hits");
    let got = sh.exact_cell_root_hook(o, d, ta, tb, len, ValidRule::CellV1);
    let Some(Some(t)) = got else {
        panic!("exact_cell_root: {got:?}, reference root at {want}");
    };
    assert!(
        (f64::from(t) - want).abs() <= tol,
        "exact_cell_root root {t}, reference {want}"
    );
    let w = sh.walk_first_root_hook(o, d, 0.0, tb as f32, ValidRule::CellV1);
    let Some(Some(tw)) = w else {
        panic!("walk: {w:?}, reference root at {want}");
    };
    assert!(
        (f64::from(tw) - want).abs() <= tol,
        "walk root {tw}, reference {want}"
    );
}

// the walk's face rule, crossing a face in - direction (the half-open cell lookup gives a face point to the cell on its
// + side, so a ray leaving a cell through its lower face reads the cell it leaves there, and the values before and
// after the face come from two cells): fold -135, -Z rays from the leaf below its root (z = y = -0.6835) into the empty
// box under z = -0.707. The sign change at the face is the empty box's +bd against the leaf's s < 0, refused;
// the walk is clear, as the stepped reference.
#[test]
fn a_walk_from_the_leaf_into_the_empty_box_refuses_the_face() {
    let sc = scene(-135.0);
    let sh = with_planes(&sc);
    let dt = 1e-4 * f64::from(H);
    let _ = take_record_march_cost();
    let mut rows = Vec::new();
    for z0 in [-0.7055f32, -0.7065, -0.7069] {
        let o = Vec3::new(-0.000_499_971_2, -0.6835, z0);
        let w = sh.walk_first_root_hook(o, -Vec3::Z, 0.0, 0.05, ValidRule::CellV1);
        let refused = take_record_march_cost().walk_face_refusals;
        let want = reference_first_accept(&sc, &sh, o, -Vec3::Z, 0.05, dt);
        rows.push((z0, w, refused, want));
        assert_eq!(want, None, "the reference hits from z0 {z0}");
        assert_eq!(w, Some(None), "the walk from z0 {z0}: {w:?}");
        assert!(refused > 0, "the face rule did not refuse from z0 {z0}");
    }
    println!("walk leaf -> empty box (-Z): (z0, walk, face refusals, reference) {rows:?}");
}

// the other crossing: the fold -135 scene reflected in z (the empty box above the leaf), -Z rays from above through the
// empty box into the leaf. The face rule refuses the empty box's +bd against the leaf's s < 0 and the walk then searches
// the leaf cell it entered: its root (z = 0.086 + 0.6835 on the ray y = -0.6835) is the walk's answer, as the reference's.
#[test]
fn a_walk_from_the_empty_box_into_the_leaf_refuses_the_face_and_finds_the_leaf_root() {
    let sc = scene_mirrored(-135.0);
    let sh = with_planes(&sc);
    let dt = 1e-4 * f64::from(H);
    let tol = dt + 4.0 * f64::from(f32::EPSILON);
    let _ = take_record_march_cost();
    let mut rows = Vec::new();
    for z0 in [0.80f32, 0.82, 0.85] {
        let o = Vec3::new(-0.000_499_971_2, -0.6835, z0);
        let w = sh.walk_first_root_hook(o, -Vec3::Z, 0.0, 0.2, ValidRule::CellV1);
        let refused = take_record_march_cost().walk_face_refusals;
        let want = reference_first_accept(&sc, &sh, o, -Vec3::Z, 0.2, dt);
        rows.push((z0, w, refused, want));
        let want = want.unwrap_or_else(|| panic!("the reference misses from z0 {z0}"));
        let Some(Some(t)) = w else {
            panic!("the walk from z0 {z0}: {w:?}, reference {want}");
        };
        assert!(
            (f64::from(t) - want).abs() <= tol,
            "walk {t}, reference {want} from z0 {z0}"
        );
        assert!(refused > 0, "the face rule did not refuse from z0 {z0}");
    }
    println!(
        "walk empty box -> leaf (-Z, mirrored): (z0, walk, face refusals, reference) {rows:?}"
    );
}
