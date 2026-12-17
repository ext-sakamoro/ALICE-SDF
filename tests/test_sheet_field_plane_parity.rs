//! The record march (ASPL) against the kink-cell march (ASKC) and against the mesh, on synthetic scenes.
//!
//! Truth is the mesh itself, computed here apart from the field and its builders: the first ray-triangle intersection
//! (f64, Moller-Trumbore) and the distance from a hit point to the nearest triangle (f64, closest point on a triangle).
//! A march hit is "on the surface" when its point lies within `EPS_SEAM` of the mesh.
//!
//! Oracles:
//! - parity (fold / kink / rim / mirrored rim): ASPL and ASKC with exact s cells agree on hit or miss for every ray,
//!   and both hits lie within `EPS_SEAM` of the mesh; per scene the records lie no farther from the mesh than the kink
//!   cells, hits inside record cells lie within `position_bound(h)` of the mesh (and there are some), and no record
//!   stop is a face jump (its own `s` jumps across it by more than `position_bound(h)`, or it lies beyond
//!   `EPS_SEAM / 4` from the mesh); the kink cells' count of the same is printed. The record cover leaves no surface
//!   root to the interpolation (no record stop without a record on either side), every scene has hits, and every
//!   record stop lies within `2 position_bound(h)` of the mesh (the cover's seam bound, `kink_build::record_cells`). The gap along the ray is printed only: on a ray
//!   at 2 degrees a normal offset of 0.0004 is a gap of 0.011 along it (the kink cells' interpolated `s` sits 0.0004
//!   to 0.003 off face A, measured).
//! - the ridge class (a sharp convex fold, rays a few degrees above one face heading to the fold): ASKC without exact
//!   s cells puts hits beyond `EPS_SEAM` from the mesh (the scene shows the defect), the records put none.
//! - the hole class (grazing rays onto a strip near its rim): ASKC with exact `d_b` cells and interpolated `s` misses
//!   rays the mesh hits (the scene shows the defect), the records miss none.
//! - the error side: rays aimed at face A's plane 0.0004 to 0.03 past its rim miss the mesh; record hits there are
//!   counted (some within the accepted band of the rim, so the acceptance is exercised) and none lies farther than
//!   `margin(H) + position_bound(H)` from the mesh.

use alice_sdf::sheet_field::build::{level_from_fn, sheet};
use alice_sdf::sheet_field::kink::{KinkFile, KinkSheet};
use alice_sdf::sheet_field::kink_build::{kink_sheet, write_askc, SheetGeom};
use alice_sdf::sheet_field::plane_cell::{margin, position_bound, EPS_SEAM};
use alice_sdf::sheet_field::plane_file::{sheet_cells, write_aspl, AsplFile, AsplSheet};
use alice_sdf::sheet_field::plane_march::{attach_planes, take_record_march_cost, EvalSource};
use alice_sdf::sheet_field::{MarchResult, RootMode, Sheet, SheetField, ValidRule};
use glam::{DVec3, Vec3};

const H: f32 = 0.3;

type Mesh = (Vec<DVec3>, Vec<[u32; 3]>, Vec<[u32; 2]>);

fn dsin(x: f64) -> f64 {
    f64::from(alice_det_math::sin_cos(x as f32).0)
}

fn dcos(x: f64) -> f64 {
    f64::from(alice_det_math::sin_cos(x as f32).1)
}

/// Two 3 x 1 strips meeting at the x axis at `phi` (a sharp fold), with their rim.
fn fold(phi: f64) -> Mesh {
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

/// A mesh reflected in z about z = 0.043 (maps the level's z grid -1.007 + 0.3 k onto itself), winding reversed so
/// each face keeps its side.
fn mirrored_z((v, f, rim): Mesh) -> Mesh {
    (
        v.into_iter()
            .map(|p| DVec3::new(p.x, p.y, 0.086 - p.z))
            .collect(),
        f.into_iter().map(|[a, b, c]| [a, c, b]).collect(),
        rim,
    )
}

/// Which side-file the field carries.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Side {
    /// plane records (ASPL), no kink cells
    Records,
    /// kink cells with exact `d_b` in rim cells and exact `s` in the s cells (cover eps 0.01)
    KinkExactS,
    /// kink cells with exact `d_b` only (the s cover switched off), `s` interpolated
    KinkDbOnly,
}

/// The field of `mesh` on one level (corner and cell size not powers of 2), carrying `side`.
fn field(mesh: &Mesh, side: Side) -> SheetField {
    field_and_sheet(mesh, side).0
}

/// The field and a copy of its one sheet (with the side-file attached), to read the sheet's own `s` and its source.
fn field_and_sheet(mesh: &Mesh, side: Side) -> (SheetField, Sheet) {
    let (v, f, rim) = mesh;
    let geom = SheetGeom {
        verts: v,
        faces: f,
        rim,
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
            vec![s as f32, d as f32]
        },
    )
    .expect("level");
    let mut sh: Vec<Sheet> = vec![sheet(vec![lv]).expect("sheet")];
    match side {
        Side::Records => {
            let (cells, _) = sheet_cells(&geom, &sh[0]).expect("cells");
            let stored =
                AsplSheet::from_cells(&sh[0], &cells).unwrap_or_else(|e| panic!("{}", e.message()));
            let mut bytes = Vec::new();
            write_aspl(&mut bytes, std::slice::from_ref(&stored)).expect("write");
            let file = AsplFile::from_bytes(&bytes).unwrap_or_else(|e| panic!("{}", e.message()));
            attach_planes(&file, &mut sh, 0).expect("attach");
        }
        Side::KinkExactS | Side::KinkDbOnly => {
            let eps = if side == Side::KinkExactS { 0.01 } else { 1e9 };
            let (rec, _) = kink_sheet(&geom, &sh[0], eps);
            let mut bytes = Vec::new();
            write_askc(&mut bytes, &[(rec, geom.slab, 1)]).expect("askc");
            KinkFile::read(&mut bytes.as_slice())
                .expect("read")
                .attach(&mut sh, 0)
                .expect("attach");
        }
    }
    let copy = sh[0].clone();
    let mut fld = SheetField::new(sh, ValidRule::CellV1);
    fld.set_root_mode(RootMode::CellWalk);
    (fld, copy)
}

/// The first intersection of the ray with the mesh's triangles (f64, Moller-Trumbore), within `tmax`.
fn truth_t(mesh: &Mesh, o: Vec3, d: Vec3, tmax: f64) -> Option<f64> {
    let (o, d) = (o.as_dvec3(), d.as_dvec3());
    let mut best: Option<f64> = None;
    for &[a, b, c] in &mesh.1 {
        let (p0, p1, p2) = (mesh.0[a as usize], mesh.0[b as usize], mesh.0[c as usize]);
        let (e1, e2) = (p1 - p0, p2 - p0);
        let pv = d.cross(e2);
        let det = e1.dot(pv);
        if det.abs() < 1e-14 {
            continue;
        }
        let inv = 1.0 / det;
        let tv = o - p0;
        let u = tv.dot(pv) * inv;
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let qv = tv.cross(e1);
        let w = d.dot(qv) * inv;
        if w < 0.0 || u + w > 1.0 {
            continue;
        }
        let t = e2.dot(qv) * inv;
        if t >= 0.0 && t <= tmax && best.is_none_or(|bt| t < bt) {
            best = Some(t);
        }
    }
    best
}

/// The closest point to `p` on the triangle (a, b, c) (Ericson, Real-Time Collision Detection 5.1.5), in f64.
fn closest_on_triangle(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> DVec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let den = 1.0 / (va + vb + vc);
    a + ab * (vb * den) + ac * (vc * den)
}

/// The distance from `p` to the nearest triangle of the mesh.
fn mesh_distance(mesh: &Mesh, p: DVec3) -> f64 {
    mesh.1
        .iter()
        .map(|&[a, b, c]| {
            let q = closest_on_triangle(
                p,
                mesh.0[a as usize],
                mesh.0[b as usize],
                mesh.0[c as usize],
            );
            (p - q).length()
        })
        .fold(f64::INFINITY, f64::min)
}

fn march(fld: &SheetField, o: Vec3, d: Vec3, tmax: f32) -> Option<f32> {
    match fld.march_decided(o, d, tmax).expect("decided") {
        MarchResult::Hit(h) => Some(h.t),
        MarchResult::Miss => None,
        MarchResult::Undecided => panic!("undecided at {o} {d}"),
    }
}

/// The rays of one scene: from above face A (z = 0 plane, y in 0..1) towards the fold at the given angles, and
/// grazing rays along +y across the far rim (y = 1) at the given angles. (origin, direction, tmax)
fn rays(angles_deg: &[f64], up: f32) -> Vec<(Vec3, Vec3, f32)> {
    let mut out = Vec::new();
    for &ang in angles_deg {
        let b = ang.to_radians();
        // heading to the fold (-y) and down onto face A
        let to_fold = Vec3::new(0.0, -dcos(b) as f32, -up * dsin(b) as f32);
        // heading across the far rim (+y) and down onto face A
        let to_rim = Vec3::new(0.0, dcos(b) as f32, -up * dsin(b) as f32);
        for i in 1..12 {
            for j in 1..12 {
                let q = DVec3::new(0.25 * f64::from(i), 0.08 * f64::from(j), 0.0);
                for d in [to_fold, to_rim] {
                    let o = (q - d.as_dvec3() * 0.5).as_vec3();
                    out.push((o, d, 1.0));
                }
            }
        }
    }
    out
}

/// Per field, over the rays: (rays, truth hits, march hits, hits beyond EPS_SEAM from the mesh, truth hits the march
/// misses)
#[derive(Debug, Default, Clone, Copy)]
struct Tally {
    rays: usize,
    truth_hits: usize,
    hits: usize,
    beyond_eps: usize,
    holes: usize,
}

fn tally(mesh: &Mesh, fld: &SheetField, rays: &[(Vec3, Vec3, f32)]) -> Tally {
    let mut t = Tally::default();
    for &(o, d, tmax) in rays {
        t.rays += 1;
        let want = truth_t(mesh, o, d, f64::from(tmax));
        let got = march(fld, o, d, tmax);
        t.truth_hits += usize::from(want.is_some());
        if let Some(g) = got {
            t.hits += 1;
            let far = mesh_distance(mesh, (o + d * g).as_dvec3()) > EPS_SEAM;
            t.beyond_eps += usize::from(far);
        } else if want.is_some() {
            t.holes += 1;
        }
    }
    t
}

/// The scenes of the parity oracle: (name, mesh).
fn parity_scenes() -> Vec<(String, Mesh)> {
    let mut out: Vec<(String, Mesh)> = [60.0f64, 120.0, -60.0, -135.0]
        .iter()
        .map(|p| (format!("fold{p}"), fold(p.to_radians())))
        .collect();
    out.push(("kink20".into(), fold(20f64.to_radians())));
    out.push(("rim60".into(), fold(60f64.to_radians())));
    out.push(("rim60_mirror".into(), mirrored_z(fold(60f64.to_radians()))));
    out
}

/// The sheet's own `s` and whether it is a record's, at `p` (the field's `f` is unsigned: in a record cell it is the
/// reach `min(|s|, box distance)`).
fn own_s(sheet: &Sheet, p: Vec3) -> (f64, bool) {
    let v = sheet.sample(p, ValidRule::CellV1);
    (f64::from(v.s), v.source == EvalSource::Record)
}

/// The `s` jump across a stop at `t`: the sheet's own `s` read a hair before and after it along the ray. Over `2 HAIR`
/// a continuous `s` (slope at most 1) moves at most 2e-6, far below any bound judged here.
const HAIR: f32 = 1e-6;

/// The `s` jump across a stop, and whether a record answers on at least one side of it.
fn s_jump(sheet: &Sheet, o: Vec3, d: Vec3, t: f32) -> (f64, bool) {
    let (a, ra) = own_s(sheet, o + d * (t - HAIR));
    let (b, rb) = own_s(sheet, o + d * (t + HAIR));
    ((b - a).abs(), ra || rb)
}

/// What the parity of one scene measured.
#[derive(Debug, Default)]
struct SceneParity {
    split: usize,
    rec_max: f64,
    kink_max: f64,
    rec_cell_max: f64,
    rec_cell_hits: usize,
    gap_max: f64,
    rec_jumps: usize,
    kink_jumps: usize,
    interp_stops: usize,
    interp_max: f64,
    hits: usize,
    stop_max: f64,
}

#[test]
fn records_and_exact_kink_cells_agree_on_every_ray() {
    // a record cell holds the planes within position_bound(h) (bound 3, plane_cell); a stop with a record on at least
    // one side is a face jump when the s read on its two sides jumps by more than that, or when it lies beyond
    // EPS_SEAM / 4 (the certificate margin) from the mesh. Stops with no record on either side are interpolated cells:
    // counted and printed apart (the interpolated field, the same one the kink cells read there)
    let pb = position_bound(f64::from(H));
    let (mut n, mut both) = (0usize, 0usize);
    // the cover puts every surface cell's interpolated zero within pb of the surface, and a record's within pb, so a
    // stop on either side of a record/interpolated face lies within 2 pb of the mesh (record_cells)
    let stop_bound = 2.0 * pb;
    let mut split = Vec::new();
    let mut fails = Vec::new();
    let (mut rec_jumps, mut kink_jumps) = (0usize, 0usize);
    for (name, mesh) in parity_scenes() {
        let up = if name.ends_with("_mirror") { -1.0 } else { 1.0 };
        let lift = Vec3::new(0.0, 0.0, if up < 0.0 { 0.086 } else { 0.0 });
        let ((rec, rs), (kink, ks)) = (
            field_and_sheet(&mesh, Side::Records),
            field_and_sheet(&mesh, Side::KinkExactS),
        );
        let mut m = SceneParity::default();
        // the mirrored scene's face A lies at z = 0.086: lift the origins with it
        for (o, d, tmax) in rays(&[2.0, 5.0, 15.0, 45.0], up) {
            let o = o + lift;
            n += 1;
            match (march(&rec, o, d, tmax), march(&kink, o, d, tmax)) {
                (Some(a), Some(b)) => {
                    both += 1;
                    let (pa, pb_) = (o + d * a, o + d * b);
                    let (da, db) = (
                        mesh_distance(&mesh, pa.as_dvec3()),
                        mesh_distance(&mesh, pb_.as_dvec3()),
                    );
                    m.rec_max = m.rec_max.max(da);
                    m.hits += 1;
                    m.stop_max = m.stop_max.max(da);
                    m.kink_max = m.kink_max.max(db);
                    m.gap_max = m.gap_max.max(f64::from((a - b).abs()));
                    if own_s(&rs, pa).1 {
                        m.rec_cell_hits += 1;
                        m.rec_cell_max = m.rec_cell_max.max(da);
                    }
                    if da > EPS_SEAM || db > EPS_SEAM {
                        m.split += 1;
                        split.push(format!(
                            "{name} {o} {d}: records t {a} at {da:.6}, kink t {b} at {db:.6} from the mesh"
                        ));
                    }
                    let margin = EPS_SEAM / 4.0;
                    let (ja, on_record) = s_jump(&rs, o, d, a);
                    if on_record {
                        m.rec_jumps += usize::from(ja > pb || da > margin);
                    } else {
                        m.interp_stops += 1;
                        m.interp_max = m.interp_max.max(da);
                    }
                    let (jb, _) = s_jump(&ks, o, d, b);
                    m.kink_jumps += usize::from(jb > pb || db > margin);
                }
                (None, None) => {}
                (a, b) => {
                    m.split += 1;
                    let want = truth_t(&mesh, o, d, f64::from(tmax));
                    split.push(format!(
                        "{name} {o} {d}: records {a:?}, kink {b:?}, mesh {want:?}"
                    ));
                }
            }
        }
        println!("parity {name}: {m:?} (position_bound {pb:.6})");
        if m.rec_max > m.kink_max {
            fails.push(format!(
                "records farther from the mesh than the kink cells: {name} {:.6} > {:.6}",
                m.rec_max, m.kink_max
            ));
        }
        if m.rec_cell_hits == 0 {
            fails.push(format!("no hit inside a record cell: {name}"));
        }
        if m.rec_cell_max > pb {
            fails.push(format!(
                "a hit inside a record cell beyond position_bound from the mesh: {name} {:.6} > {pb:.6}",
                m.rec_cell_max
            ));
        }
        if m.hits == 0 {
            fails.push(format!("no hit compared: {name}"));
        }
        if m.interp_stops > 0 {
            fails.push(format!(
                "interp stops (a record stop with no record on either side; the cover leaves the root to the interpolation): {name} {} up to {:.6}",
                m.interp_stops, m.interp_max
            ));
        }
        if m.stop_max > stop_bound {
            fails.push(format!(
                "a record stop beyond 2 position_bound from the mesh: {name} {:.6} > {stop_bound:.6}",
                m.stop_max
            ));
        }
        if m.rec_jumps > 0 {
            fails.push(format!(
                "record face jumps (a record on a side, s jump > position_bound or beyond EPS_SEAM / 4): {name} {}",
                m.rec_jumps
            ));
        }
        rec_jumps += m.rec_jumps;
        kink_jumps += m.kink_jumps;
    }
    println!(
        "parity: {n} rays, {both} hit in both, {} split, face jumps records {rec_jumps} kink {kink_jumps}",
        split.len()
    );
    assert!(both > 0, "the parity compared no hit");
    if !split.is_empty() {
        fails.push(format!(
            "{} of {n} rays split (hit/miss differs or a hit beyond EPS_SEAM from the mesh):\n{}",
            split.len(),
            split
                .iter()
                .take(30)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        ));
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

// the ridge class (the ear's convex ridge): a sharp fold (20 degrees inside), rays 2 and 5 degrees above face A heading
// to the fold. Interpolated s cannot follow the fold; without exact s cells hits land off the surface.
#[test]
fn the_sharp_ridge_is_hit_on_the_surface_with_records() {
    let mesh = fold(20f64.to_radians());
    let rs = rays(&[2.0, 5.0], 1.0);
    let db_only = tally(&mesh, &field(&mesh, Side::KinkDbOnly), &rs);
    let rec = tally(&mesh, &field(&mesh, Side::Records), &rs);
    println!("ridge: kink d_b only {db_only:?}");
    println!("ridge: records {rec:?}");
    assert!(rec.truth_hits > 0, "the mesh is hit by no ray");
    assert!(
        db_only.beyond_eps + db_only.holes > 0,
        "the scene does not show the ridge defect without exact s cells"
    );
    assert_eq!(
        rec.beyond_eps, 0,
        "record hits beyond EPS_SEAM from the mesh"
    );
    assert_eq!(rec.holes, 0, "rays the mesh hits and the records miss");
}

// the hole class (a grazing ray onto a strip near its rim, exact d_b beside interpolated s): rays 1 and 2 degrees above
// face A heading across the far rim at y = 1.
#[test]
fn grazing_rays_near_the_rim_leave_no_hole_with_records() {
    let mut rows = Vec::new();
    let (mut db_bad, mut rec_bad, mut truth) = (0usize, 0usize, 0usize);
    for phi in [20.0f64, 60.0, 120.0, -60.0] {
        let mesh = fold(phi.to_radians());
        let rs = rays(&[0.5, 1.0, 2.0], 1.0);
        let db_only = tally(&mesh, &field(&mesh, Side::KinkDbOnly), &rs);
        let rec = tally(&mesh, &field(&mesh, Side::Records), &rs);
        db_bad += db_only.holes;
        rec_bad += rec.holes;
        truth += rec.truth_hits;
        rows.push((phi, db_only.holes, rec.holes, rec.truth_hits));
    }
    println!("hole class (phi, kink d_b only holes, record holes, mesh hits): {rows:?}");
    assert!(truth > 0, "the mesh is hit by no ray");
    assert!(
        db_bad > 0,
        "the scenes do not show the hole without exact s"
    );
    assert_eq!(rec_bad, 0, "rays the mesh hits and the records miss");
}

// the error side: rays aimed at face A's plane just past its rim (y = 1 + delta), which miss the mesh. A record hit
// there is accepted only for d_b <= band(h), so it lies at most margin(h) past the rim in the plane and position_bound(h)
// off it: none may lie farther than their sum at h = H (2.06e-3; both grow with h, so a split leaf is nearer) from the
// mesh. The delta 0.0004 (below band(h) - position_bound(h) = 8.3e-4 at H) shows the acceptance is live.
fn past_rim_rays(up: f32, lift: f32) -> Vec<(Vec3, Vec3, f32, f64)> {
    let mut out = Vec::new();
    for ang in [2.0f64, 5.0, 15.0] {
        let b = ang.to_radians();
        let d = Vec3::new(0.0, dcos(b) as f32, -up * dsin(b) as f32);
        for i in 1..12 {
            for delta in [0.0004f64, 0.002, 0.005, 0.015, 0.02, 0.03] {
                let q = DVec3::new(0.25 * f64::from(i), 1.0 + delta, f64::from(lift));
                out.push(((q - d.as_dvec3() * 0.5).as_vec3(), d, 1.0, delta));
            }
        }
    }
    out
}

#[test]
fn record_hits_past_the_rim_stay_within_the_margin() {
    let bound = margin(f64::from(H)) + position_bound(f64::from(H));
    let (mut judged, mut near_hits, mut far) = (0usize, 0usize, 0usize);
    let mut rows = Vec::new();
    let _ = take_record_march_cost();
    for (name, mesh) in parity_scenes() {
        let up = if name.ends_with("_mirror") { -1.0 } else { 1.0 };
        let lift = if up < 0.0 { 0.086 } else { 0.0 };
        let rec = field(&mesh, Side::Records);
        let (mut j, mut nh, mut fh) = (0usize, 0usize, 0usize);
        for (o, d, tmax, delta) in past_rim_rays(up, lift) {
            if truth_t(&mesh, o, d, f64::from(tmax)).is_some() {
                continue;
            }
            j += 1;
            if let Some(t) = march(&rec, o, d, tmax) {
                let dist = mesh_distance(&mesh, (o + d * t).as_dvec3());
                nh += usize::from(delta <= 0.0004);
                fh += usize::from(dist > bound);
            }
        }
        rows.push((name, j, nh, fh));
        judged += j;
        near_hits += nh;
        far += fh;
    }
    println!("error side (scene, rays missing the mesh, hits with delta <= 0.0004, hits beyond {bound:.2e}): {rows:?}");
    println!("error side: {judged} rays judged, {near_hits} near-rim hits, {far} beyond the bound");
    assert!(judged > 0, "no ray past the rim was judged");
    assert!(
        near_hits > 0,
        "no hit within the band past the rim: the acceptance is not exercised"
    );
    assert_eq!(
        far, 0,
        "record hits past the rim beyond margin + position_bound from the mesh"
    );
    let cost = take_record_march_cost();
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
}
