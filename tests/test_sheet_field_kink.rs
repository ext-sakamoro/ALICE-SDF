//! Kink cells end to end (sheet_field::kink, kink_build): a thin tapered strip (a hair tip) whose interpolated `d_b`
//! reads "beyond the rim" on its own surface near the tip, so rays onto the strip miss without the sidecar; with the
//! shared cover (exact `d_b` in the rim cells, exact `s` in the s cells) every ray hits within 0.05 of the strip.
//!
//! Oracle: the strip is the plane z = 0 inside its outline, so a ray straight down from z = 0.5 at a point at least
//! `INSET` inside the outline hits at t = 0.5 exactly. The node values come from the shared point evaluator
//! (`KinkSheet::from_geom` + `eval_all`), the same definition the builders use.
//! - Without the sidecar the defect must show (at least one miss): otherwise the scene does not exercise the cells.
//! - With it: 0 misses, CPU march (cell walk) and the fixed-step reference agree on every ray, the GPU (when a device
//!   is present; `ALICE_SDF_REQUIRE_GPU` makes its absence a failure) equals the CPU.

use alice_sdf::sheet_field::build::{band, level_from_fn, sheet};
use alice_sdf::sheet_field::kink::{KinkError, KinkFile, KinkSheet, ASKC_VERSION};
use alice_sdf::sheet_field::kink_build::{
    kink_sheet, s_cell_boxes, write_askc, write_askc_with_provenance, SheetGeom,
};
use alice_sdf::sheet_field::{MarchResult, RootMode, SheetField, ValidRule, BRICK, NODES};
use glam::{DVec3, Vec3};

/// sin and cos through the crate's deterministic f32 functions (the same bits on every platform)
fn dsin(x: f64) -> f64 {
    f64::from(alice_det_math::sin_cos(x as f32).0)
}

fn dcos(x: f64) -> f64 {
    f64::from(alice_det_math::sin_cos(x as f32).1)
}

const H: f32 = 0.25;
const LEN: f64 = 3.0;
const W0: f64 = 0.24;
const INSET: f64 = 0.01;

/// The strip in z = 0: x from 0 to LEN, half width from W0/2 at x = 0 to 0 at the tip, in segments of 0.5.
fn strip() -> (Vec<DVec3>, Vec<[u32; 3]>, Vec<[u32; 2]>) {
    let n = 6usize;
    let mut v = Vec::new();
    for i in 0..=n {
        let x = LEN * i as f64 / n as f64;
        let hw = 0.5 * W0 * (1.0 - x / LEN);
        v.push(DVec3::new(x, -hw, 0.0));
        v.push(DVec3::new(x, hw, 0.0));
    }
    let mut f = Vec::new();
    for i in 0..n as u32 {
        let (a, b, c, d) = (2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3);
        f.push([a, c, b]);
        if i + 1 < n as u32 {
            f.push([b, c, d]);
        }
    }
    // the outline (every edge with one face); the last two tip vertices coincide in position but are separate indices
    let mut rim = Vec::new();
    for i in 0..n as u32 {
        rim.push([2 * i, 2 * i + 2]);
        if i + 1 < n as u32 {
            rim.push([2 * i + 1, 2 * i + 3]);
        }
    }
    rim.push([0, 1]);
    rim.push([2 * n as u32 - 1, 2 * n as u32]);
    (v, f, rim)
}

fn field(with_kink: bool) -> SheetField {
    let (v, f, rim) = strip();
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
        [3, 1, 1],
        |_c, _e| true,
        |p| {
            let (s, db, _) = ks.eval_all(p.as_dvec3(), &tris, &segs).expect("faces");
            vec![s as f32, db as f32]
        },
    )
    .unwrap();
    let mut sh = vec![sheet(vec![lv]).unwrap()];
    if with_kink {
        let (rec, st) = kink_sheet(&geom, &sh[0], 0.01);
        assert!(st.db_cells > 0 && st.surface > 0, "{st:?}");
        let mut bytes = Vec::new();
        write_askc(&mut bytes, &[(rec, geom.slab, 1)]).unwrap();
        KinkFile::read(&mut bytes.as_slice())
            .unwrap()
            .attach(&mut sh, 0)
            .unwrap();
    }
    let mut fld = SheetField::new(sh, ValidRule::CellV1);
    fld.set_root_mode(RootMode::CellWalk);
    fld
}

/// Points of the strip at least INSET inside its outline.
fn probes() -> Vec<Vec3> {
    let mut out = Vec::new();
    for i in 1..300 {
        let x = 0.01 * f64::from(i);
        let hw = 0.5 * W0 * (1.0 - x / LEN) - INSET;
        if hw <= 0.0 {
            continue;
        }
        for j in -4..=4 {
            out.push(Vec3::new(x as f32, (hw * f64::from(j) / 4.0) as f32, 0.5));
        }
    }
    out
}

const fn hit_t(m: &MarchResult) -> Option<f32> {
    match m {
        MarchResult::Hit(h) => Some(h.t),
        _ => None,
    }
}

#[test]
fn rays_onto_a_thin_tip_hit_with_the_kink_cells_and_miss_without() {
    let dir = Vec3::new(0.0, 0.0, -1.0);
    let ps = probes();
    assert!(ps.len() > 1000, "{}", ps.len());
    let base = field(false);
    let miss_base = ps
        .iter()
        .filter(|o| {
            hit_t(&base.march_decided(**o, dir, 1.0).unwrap())
                .is_none_or(|t| (t - 0.5).abs() > 0.05)
        })
        .count();
    assert!(
        miss_base > 0,
        "the scene does not show the defect without the sidecar (0 of {} rays miss)",
        ps.len()
    );
    let fk = field(true);
    let mut miss = 0;
    for o in &ps {
        let m = hit_t(&fk.march_decided(*o, dir, 1.0).unwrap());
        let r = hit_t(&fk.march_fixed_step(*o, dir, 1.0, 0.0005));
        if m.is_none_or(|t| (t - 0.5).abs() > 0.05) {
            miss += 1;
        }
        match (m, r) {
            (Some(a), Some(b)) => assert!((a - b).abs() <= 1e-3, "{o}: march {a} fixed {b}"),
            (a, b) => assert_eq!(a.is_some(), b.is_some(), "{o}: march {a:?} fixed {b:?}"),
        }
    }
    assert_eq!(
        miss,
        0,
        "with the sidecar {miss} of {} rays miss (without: {miss_base})",
        ps.len()
    );
    eprintln!(
        "kink e2e: {} rays, misses without the sidecar {miss_base}, with it 0",
        ps.len()
    );
    gpu_equals_cpu(&fk, &ps, dir);
}

#[cfg(feature = "gpu")]
fn gpu_equals_cpu(fk: &SheetField, ps: &[Vec3], dir: Vec3) {
    use alice_sdf::sheet_field::gpu::GpuSheetField;
    let g = match GpuSheetField::new_with_mode(fk, RootMode::CellWalk) {
        Ok(g) => g,
        Err(e) => {
            assert!(
                std::env::var("ALICE_SDF_REQUIRE_GPU").is_err(),
                "ALICE_SDF_REQUIRE_GPU set but no GPU: {e}"
            );
            eprintln!("gpu-test: skipped (no GPU: {e})");
            return;
        }
    };
    let gm = g.march_batch_decided(ps, dir, 1.0).unwrap();
    for (o, gr) in ps.iter().zip(&gm) {
        let c = hit_t(&fk.march_decided(*o, dir, 1.0).unwrap());
        let gt = hit_t(gr);
        match (c, gt) {
            (Some(a), Some(b)) => assert!((a - b).abs() <= 1e-3, "{o}: cpu {a} gpu {b}"),
            (a, b) => assert_eq!(a.is_some(), b.is_some(), "{o}: cpu {a:?} gpu {b:?}"),
        }
    }
    eprintln!("gpu-test: {} rays, GPU = CPU", ps.len());
}

#[cfg(not(feature = "gpu"))]
const fn gpu_equals_cpu(_: &SheetField, _: &[Vec3], _: Vec3) {}

/// A sheet folded along the x axis: face A in z = 0 (y from 0 to 1), face B from the fold edge at dihedral `phi` to A
/// (the inside angle of the fold). Rays come down onto A at a shallow angle `beta` above A, heading towards the fold.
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
    // A: 0 1 2 / 1 3 2 (normal +z); B: the fold edge 0-1 and the far edge 4-5, normal pointing away from A's inside
    let f = vec![[0, 1, 2], [1, 3, 2], [0, 4, 1], [1, 4, 5]];
    let rim = vec![[0, 2], [2, 3], [3, 1], [0, 4], [4, 5], [5, 1]];
    (v, f, rim)
}

fn fold_field(phi: f64, with_kink: bool, s_cells: bool) -> SheetField {
    let (v, f, rim) = fold(phi);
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
            let (s, db, _) = ks.eval_all(p.as_dvec3(), &tris, &segs).expect("faces");
            vec![s as f32, db as f32]
        },
    )
    .unwrap();
    let mut sh = vec![sheet(vec![lv]).unwrap()];
    if with_kink {
        let (rec, _) = kink_sheet(&geom, &sh[0], if s_cells { 0.01 } else { 1e9 });
        let mut bytes = Vec::new();
        write_askc(&mut bytes, &[(rec, geom.slab, 1)]).unwrap();
        KinkFile::read(&mut bytes.as_slice())
            .unwrap()
            .attach(&mut sh, 0)
            .unwrap();
    }
    let mut fld = SheetField::new(sh, ValidRule::CellV1);
    fld.set_root_mode(RootMode::CellWalk);
    fld
}

/// The s cells' tooth: a sharp fold (inside angle 20 degrees), rays 5 degrees above face A heading to the fold. The
/// interpolated s cannot follow the fold, so the zero lies off the surface by more than the cover's eps (0.01) along
/// the normal; the s cells (the same sidecar with the s cover) put every hit within eps. Measured once over a sweep of
/// fold angles 20 / 35 / 60 / 90 and ray angles 1 / 2 / 5 degrees: with s cells 0 everywhere, without them up to 1652 of
/// 2301 (the sharp folds); this is one of the sharpest.
#[test]
fn rays_near_a_sharp_fold_stay_within_eps_with_the_s_cells() {
    let (phi, b) = (20f64.to_radians(), 5f64.to_radians());
    let dir = Vec3::new(0.0, -dcos(b) as f32, -dsin(b) as f32);
    let (no_s, with_s) = (fold_field(phi, true, false), fold_field(phi, true, true));
    let (mut m0, mut m1, mut n) = (0, 0, 0);
    for i in 1..60 {
        for j in 1..40 {
            let q = DVec3::new(0.05 * f64::from(i), 0.05 + 0.015 * f64::from(j), 0.0);
            let o = (q - dir.as_dvec3() * 0.5).as_vec3();
            let off = |m: &MarchResult| {
                hit_t(m).map_or(f32::INFINITY, |t| (t - 0.5).abs() * dsin(b) as f32)
            };
            n += 1;
            if off(&no_s.march_decided(o, dir, 1.0).unwrap()) > 0.01 {
                m0 += 1;
            }
            let m = with_s.march_decided(o, dir, 1.0).unwrap();
            if off(&m) > 0.01 {
                m1 += 1;
            }
            let r = with_s.march_fixed_step(o, dir, 1.0, 0.0005);
            match (hit_t(&m), hit_t(&r)) {
                (Some(a), Some(c)) => assert!((a - c).abs() <= 1e-3, "{o}: march {a} fixed {c}"),
                (a, c) => assert_eq!(a.is_some(), c.is_some(), "{o}: march {a:?} fixed {c:?}"),
            }
        }
    }
    assert!(
        m0 > 0,
        "the fold does not show the defect without the s cells (0 of {n})"
    );
    assert_eq!(
        m1, 0,
        "with the s cells {m1} of {n} hits lie beyond eps (without: {m0})"
    );
    eprintln!("fold e2e: {n} rays, beyond eps without s cells {m0}, with 0");
}

/// A square sheet in the plane `z = z0` (normal +z), or with `vertical` the plane `y = y0` (normal +y), on one level whose
/// grid starts at `lo`; channels from the exact distance (no kink cells: the cell walk alone is under test).
#[cfg(feature = "gpu")]
fn plane_field(lo: Vec3, nb: [u32; 3], vertical: bool, at: f32) -> SheetField {
    let lv = level_from_fn(
        lo,
        H,
        nb,
        |_c, _e| true,
        |p| {
            let (s, u, v) = if vertical {
                (p.y - at, p.x, p.z)
            } else {
                (p.z - at, p.x, p.y)
            };
            let (cu, cv) = if vertical {
                (
                    lo.x + 8.0 * H * nb[0] as f32 / 2.0,
                    lo.z + 8.0 * H * nb[2] as f32 / 2.0,
                )
            } else {
                (
                    lo.x + 8.0 * H * nb[0] as f32 / 2.0,
                    lo.y + 8.0 * H * nb[1] as f32 / 2.0,
                )
            };
            let half = 1.5f32;
            let (du, dv) = ((u - cu).abs() - half, (v - cv).abs() - half);
            vec![
                s,
                Vec3::new(du.max(0.0), dv.max(0.0), 0.0).length() + du.max(dv).min(0.0),
            ]
        },
    )
    .unwrap();
    let mut f = SheetField::new(vec![sheet(vec![lv]).unwrap()], ValidRule::CellV1);
    f.set_root_mode(RootMode::CellWalk);
    f
}

/// Two ways the GPU cell walk once spun in one cell to its cap (the ray then came back undecided while the CPU, in f64,
/// decided it): (a) a ray along a cell face plane whose direction carries a 1e-16 residue in that axis (cos 90 degrees),
/// (b) a field far from the origin of the coordinates (z near 1360 mm, an f32 ulp of 1.2e-4 mm) with rays starting a
/// few mm away (t small), where a hair of 4 ulp of t past a face does not move the f32 point. Every ray must be decided
/// and equal the CPU.
#[cfg(feature = "gpu")]
#[test]
fn the_gpu_cell_walk_decides_rays_on_face_planes_and_far_from_the_origin() {
    use alice_sdf::sheet_field::gpu::GpuSheetField;
    let cases: Vec<(&str, SheetField, Vec<Vec3>, Vec3)> = vec![
        {
            // (a) vertical sheet y = 1.0; rays head -y with a 1e-16 x residue, origins exactly on x cell faces
            let lo = Vec3::new(-2.0, -1.0, -2.0);
            let f = plane_field(lo, [2, 2, 2], true, 1.0);
            let o: Vec<Vec3> = (0..16)
                .flat_map(|i| {
                    (0..16).map(move |j| {
                        Vec3::new(lo.x + H * (i + 2) as f32, 2.9, lo.z + 0.5 + 0.17 * j as f32)
                    })
                })
                .collect();
            ("face plane", f, o, Vec3::new(-1.224_646_8e-16, -1.0, 0.0))
        },
        {
            // (b) horizontal sheet at z = 1360.0, rays from 3 mm above at 30 degrees below the horizontal
            let lo = Vec3::new(-2.013, -2.021, 1358.0);
            let f = plane_field(lo, [2, 2, 2], false, 1360.0);
            let d = Vec3::new(0.0, 0.866_025_4, -0.5);
            let o: Vec<Vec3> = (0..16)
                .flat_map(|i| {
                    (0..16).map(move |j| {
                        Vec3::new(-1.0 + 0.13 * i as f32, -2.0 + 0.09 * j as f32, 1361.5)
                    })
                })
                .collect();
            ("far from the origin", f, o, d)
        },
        {
            // (c) horizontal sheet at z = 468.3 seen from 470 mm away (t ~ 470, an ulp of t ~ 3e-5 mm against a 0.01
            // mm floor step): over 4096 rays at irregular offsets some floor steps end an ulp after the surface, where
            // the f32 walk places the root past the step's end; the step's end signs must still decide the crossing
            let lo = Vec3::new(-2.0, -2.0, 466.3);
            let f = plane_field(lo, [2, 2, 2], false, 468.3);
            let d = Vec3::new(0.0, 0.866_025_4, -0.5);
            let o: Vec<Vec3> = (0..64)
                .flat_map(|i| {
                    (0..64).map(move |j| {
                        Vec3::new(
                            -1.2 + 0.0371 * i as f32,
                            -1.2 + 0.0293 * j as f32 + 0.000_37 * i as f32,
                            468.3,
                        ) - d * 470.0
                    })
                })
                .collect();
            ("span end an ulp past the surface", f, o, d)
        },
    ];
    for (name, f, o, d) in cases {
        let g = match GpuSheetField::new_with_mode(&f, RootMode::CellWalk) {
            Ok(g) => g,
            Err(e) => {
                assert!(
                    std::env::var("ALICE_SDF_REQUIRE_GPU").is_err(),
                    "ALICE_SDF_REQUIRE_GPU set but no GPU: {e}"
                );
                eprintln!("gpu-test: skipped (no GPU: {e})");
                return;
            }
        };
        let tmax = if name.starts_with("span end") {
            480.0
        } else {
            6.0
        };
        let gm = g.march_batch_decided(&o, d, tmax).unwrap();
        let undecided = gm
            .iter()
            .filter(|m| matches!(m, MarchResult::Undecided))
            .count();
        assert_eq!(
            undecided,
            0,
            "{name}: {undecided} of {} rays undecided on the GPU",
            o.len()
        );
        let mut hits = 0;
        for (oo, gr) in o.iter().zip(&gm) {
            let c = f.march_decided(*oo, d, tmax).unwrap();
            match (hit_t(&c), hit_t(gr)) {
                (Some(a), Some(b)) => {
                    hits += 1;
                    assert!((a - b).abs() <= 1e-3, "{name} {oo}: cpu {a} gpu {b}");
                }
                (a, b) => assert_eq!(a.is_some(), b.is_some(), "{name} {oo}: cpu {a:?} gpu {b:?}"),
            }
        }
        assert!(
            hits > 0,
            "{name}: no ray hit (the scene does not reach the walk)"
        );
        eprintln!(
            "gpu-test {name}: {} rays, {hits} hits, 0 undecided, GPU = CPU",
            o.len()
        );
    }
}

/// A flat strip (z = 0, x from 0 to 3, y from -0.3 to 0.3) cut at x = 1.5 into two halves whose UVs disagree there (a
/// seam: u = x / 3 on the left, x / 3 + 10 on the right, v = y): the stored UV channels interpolate across the seam.
fn seam_field(with_kink: bool) -> SheetField {
    let v = vec![
        DVec3::new(0.0, -0.3, 0.0),
        DVec3::new(1.5, -0.3, 0.0),
        DVec3::new(3.0, -0.3, 0.0),
        DVec3::new(0.0, 0.3, 0.0),
        DVec3::new(1.5, 0.3, 0.0),
        DVec3::new(3.0, 0.3, 0.0),
    ];
    let f = vec![[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]];
    let rim = vec![[0, 1], [1, 2], [2, 5], [5, 4], [4, 3], [3, 0]];
    let uv_of = |vi: u32, right: bool| {
        let p = v[vi as usize];
        [p.x / 3.0 + if right { 10.0 } else { 0.0 }, p.y]
    };
    let uv: Vec<[[f64; 2]; 3]> = f
        .iter()
        .enumerate()
        .map(|(i, t)| t.map(|c| uv_of(c, i >= 2)))
        .collect();
    let geom = SheetGeom {
        verts: &v,
        faces: &f,
        rim: &rim,
        slab: 2.0 * f64::from(H),
        uv: Some(&uv),
        nrm: None,
    };
    let ks = KinkSheet::from_geom(&geom);
    let tris: Vec<u32> = (0..f.len() as u32).collect();
    let segs: Vec<u32> = (0..rim.len() as u32).collect();
    let lv = level_from_fn(
        Vec3::new(-1.013, -1.021, -1.007),
        H,
        [3, 1, 1],
        |_c, _e| true,
        |p| {
            let (s, db, _) = ks.eval_all(p.as_dvec3(), &tris, &segs).expect("faces");
            let (uvp, _) = ks.eval_attributes(p.as_dvec3(), &tris).expect("faces");
            let [u, w] = uvp.expect("uv");
            vec![s as f32, db as f32, u, w]
        },
    )
    .unwrap();
    let mut sh = vec![sheet(vec![lv]).unwrap()];
    if with_kink {
        let (rec, st) = kink_sheet(&geom, &sh[0], 0.01);
        assert!(st.attr_cells > 0, "{st:?}");
        let mut bytes = Vec::new();
        write_askc(&mut bytes, &[(rec, geom.slab, 1)]).unwrap();
        KinkFile::read(&mut bytes.as_slice())
            .unwrap()
            .attach(&mut sh, 0)
            .unwrap();
    }
    let mut fld = SheetField::new(sh, ValidRule::CellV1);
    fld.set_root_mode(RootMode::CellWalk);
    fld
}

/// The attribute cells' tooth: rays straight down near the seam. The hit's UV must be the analytic UV of the half it
/// lies on (to 1e-3); the interpolated channels blend the two halves near the seam, the attribute cells do not.
#[test]
fn uv_at_a_seam_is_the_hit_face_s_with_the_attribute_cells() {
    let dir = Vec3::new(0.0, 0.0, -1.0);
    let (plain, kinked) = (seam_field(false), seam_field(true));
    let (mut bad0, mut bad1, mut n) = (0, 0, 0);
    for i in 0..60 {
        for j in -3..=3 {
            let x = 1.2 + 0.01 * f64::from(i) + 0.000_37;
            let o = Vec3::new(x as f32, (0.08 * f64::from(j)) as f32, 0.5);
            let truth = x / 3.0 + if x > 1.5 { 10.0 } else { 0.0 };
            n += 1;
            for (fld, bad) in [(&plain, &mut bad0), (&kinked, &mut bad1)] {
                match fld.march_decided(o, dir, 1.0).unwrap() {
                    MarchResult::Hit(h) => {
                        let u = f64::from(h.uv.expect("uv")[0]);
                        if (u - truth).abs() > 1e-3 {
                            *bad += 1;
                        }
                    }
                    _ => *bad += 1,
                }
            }
        }
    }
    assert!(
        bad0 > 0,
        "the interpolated UV does not show the seam (0 of {n})"
    );
    assert_eq!(
        bad1, 0,
        "with the attribute cells {bad1} of {n} hits read a wrong UV (without: {bad0})"
    );
    eprintln!("seam e2e: {n} rays, wrong UV without the attribute cells {bad0}, with 0");
}

/// The step margin's tooth: a fold of 60 degrees with rays climbing into it at 15 degrees from 400 mm away (t large, as
/// in a camera view). Without the margin a full step taken from an interpolated value can pass a crossing the field
/// shows (2 of 1560 rays in this scene, measured once); with it the march equals the fixed-step reference on every ray.
#[test]
fn rays_from_far_into_a_fold_equal_the_fixed_step_reference() {
    let back = 400.0f32;
    let b = 15f64.to_radians();
    let dir = Vec3::new(0.0, -dcos(b) as f32, dsin(b) as f32);
    let f = fold_field(60f64.to_radians(), true, true);
    let mut bad = 0;
    let mut n = 0;
    for i in 1..40 {
        for j in 0..40 {
            let o = Vec3::new(0.075 * i as f32, 1.2, -0.3 + 0.015 * j as f32) - dir * back;
            let m = hit_t(&f.march_decided(o, dir, back + 3.0).unwrap());
            let r = hit_t(&f.march_fixed_step(o + dir * (back - 0.5), dir, 3.5, 0.0005))
                .map(|t| t + back - 0.5);
            n += 1;
            let same = match (m, r) {
                (Some(x), Some(y)) => (x - y).abs() <= 2e-3,
                (None, None) => true,
                _ => false,
            };
            if !same {
                bad += 1;
            }
        }
    }
    assert_eq!(
        bad, 0,
        "the march differs from the fixed-step reference on {bad} of {n} rays"
    );
}

/// The sidecar carries this crate's semantics identifier after the version: read back it is accepted; written under
/// another identifier, or relabelled as a version without one (1 to 3), or as an unknown version, it is refused
#[test]
fn a_sidecar_carries_the_semantics_identifier_and_another_is_refused() {
    let records = [(None, 0.01, 0)];
    let mut own = Vec::new();
    write_askc(&mut own, &records).unwrap();
    assert!(KinkFile::read(&mut own.as_slice()).is_ok());
    let other = alice_sdf::provenance::Provenance::new([7u8; 32]);
    let mut foreign = Vec::new();
    write_askc_with_provenance(&mut foreign, &records, &other).unwrap();
    assert_eq!(
        foreign[8..40],
        [7u8; 32],
        "the identifier sits after the version"
    );
    assert_eq!(foreign[40..], own[40..], "only the identifier differs");
    match KinkFile::read(&mut foreign.as_slice()) {
        Err(KinkError::Semantics(e)) => assert!(e.to_string().contains(&other.hex()), "{e}"),
        other => panic!("another identifier was not refused: {other:?}"),
    }
    for v in [1u32, 3, ASKC_VERSION + 1] {
        let mut bad = own.clone();
        bad[4..8].copy_from_slice(&v.to_le_bytes());
        assert!(
            matches!(
                KinkFile::read(&mut bad.as_slice()),
                Err(KinkError::Format(_))
            ),
            "version {v} was not refused"
        );
    }
}

/// Whether the cell a point lies in reads an attribute corner of weight > 0 that the band does not store.
fn outside_band(fld: &SheetField, p: Vec3) -> bool {
    use alice_sdf::sheet_field::{BAND_WORDS, BRICK, NODES};
    let lv = &fld.sheets[0].levels[0];
    let u = (p - lv.lo) / lv.h;
    let b = BRICK as f32;
    let bi = [(u.x / b).floor(), (u.y / b).floor(), (u.z / b).floor()];
    if bi
        .iter()
        .zip(lv.nb.iter())
        .any(|(&q, &n)| q < 0.0 || q >= n as f32)
    {
        return false;
    }
    let (bx, by, bz) = (bi[0] as usize, bi[1] as usize, bi[2] as usize);
    let Ok(k) = usize::try_from(lv.index[(bx * lv.nb[1] as usize + by) * lv.nb[2] as usize + bz])
    else {
        return false;
    };
    let w = [u.x - bi[0] * b, u.y - bi[1] * b, u.z - bi[2] * b];
    let c = w.map(|x| (x.floor() as usize).min(BRICK - 1));
    let t = [w[0] - c[0] as f32, w[1] - c[1] as f32, w[2] - c[2] as f32];
    (0..8usize).any(|d| {
        let (dx, dy, dz) = (d >> 2 & 1, d >> 1 & 1, d & 1);
        let wt = (if dx == 1 { t[0] } else { 1.0 - t[0] })
            * (if dy == 1 { t[1] } else { 1.0 - t[1] })
            * (if dz == 1 { t[2] } else { 1.0 - t[2] });
        let i = ((c[0] + dx) * NODES + c[1] + dy) * NODES + c[2] + dz;
        wt > 0.0 && lv.band[k * BAND_WORDS + i / 32] >> (i % 32) & 1 == 0
    })
}

/// The sharp fold of [`fold`] with UV channels (u = x / 3 and v = y + z, linear on both faces, so the exact UV of a
/// point on the sheet is known in closed form) stored as a band, and its kink cells with the s cover; `kink_uv` gives
/// the kink cells the faces' UVs.
fn banded_fold(phi: f64, kink_uv: bool, eps_steps: f32, cap: f32) -> Result<SheetField, KinkError> {
    let (v, f, rim) = fold(phi);
    let uv_of = |c: u32| {
        let p = v[c as usize];
        [p.x / 3.0, p.y + p.z]
    };
    let uv: Vec<[[f64; 2]; 3]> = f.iter().map(|t| t.map(uv_of)).collect();
    let geom = SheetGeom {
        verts: &v,
        faces: &f,
        rim: &rim,
        slab: 2.0 * f64::from(H),
        uv: kink_uv.then_some(&uv[..]),
        nrm: None,
    };
    let with_uv = SheetGeom {
        uv: Some(&uv),
        ..geom
    };
    let ks = KinkSheet::from_geom(&with_uv);
    let tris: Vec<u32> = (0..f.len() as u32).collect();
    let segs: Vec<u32> = (0..rim.len() as u32).collect();
    let lv = level_from_fn(
        Vec3::new(-1.013, -1.021, -1.007),
        H,
        [3, 2, 2],
        |_c, _e| true,
        |p| {
            let (s, db, _) = ks.eval_all(p.as_dvec3(), &tris, &segs).expect("faces");
            let (uvp, _) = ks.eval_attributes(p.as_dvec3(), &tris).expect("faces");
            let [u, w] = uvp.expect("uv");
            vec![(s as f32).clamp(-cap, cap), db as f32, u, w]
        },
    )
    .unwrap();
    // the lower-bound contract: at every stored node |stored s| <= |exact s| (to half a quantization step), so the
    // truncation can only shorten the march's steps, never carry it over the surface
    {
        use alice_sdf::sheet_field::{BRICK, NODES};
        let ch = &lv.channels[0];
        let mut nodes = 0usize;
        for bx in 0..lv.nb[0] as usize {
            for by in 0..lv.nb[1] as usize {
                for bz in 0..lv.nb[2] as usize {
                    let k = lv.index[(bx * lv.nb[1] as usize + by) * lv.nb[2] as usize + bz];
                    let Ok(k) = usize::try_from(k) else { continue };
                    let Ok(r) = usize::try_from(ch.rows[k]) else {
                        continue;
                    };
                    for n in 0..NODES * NODES * NODES {
                        let (x, y, z) = (n / (NODES * NODES), n / NODES % NODES, n % NODES);
                        let q = lv.lo
                            + Vec3::new(
                                (bx * BRICK + x) as f32,
                                (by * BRICK + y) as f32,
                                (bz * BRICK + z) as f32,
                            ) * lv.h;
                        let (exact, _, _) = ks.eval_all(q.as_dvec3(), &tris, &segs).expect("faces");
                        let stored = f32::from(ch.q[r * NODES * NODES * NODES + n]) * ch.scale[r]
                            + ch.offset[r];
                        assert!(
                            f64::from(stored.abs())
                                <= exact.abs() + f64::from(ch.scale[r].abs()) * 0.5 + 1e-6,
                            "node {q}: stored s {stored} over the exact distance {exact}"
                        );
                        nodes += 1;
                    }
                }
            }
        }
        assert!(nodes > 0, "no stored node was checked");
    }
    let mut sh = vec![sheet(vec![band(&lv, eps_steps).unwrap()]).unwrap()];
    let (rec, _) = kink_sheet(&geom, &sh[0], 0.01);
    let mut bytes = Vec::new();
    write_askc(&mut bytes, &[(rec, geom.slab, 1)]).unwrap();
    KinkFile::read(&mut bytes.as_slice())
        .unwrap()
        .attach(&mut sh, 0)?;
    let mut fld = SheetField::new(sh, ValidRule::CellV1);
    fld.set_root_mode(RootMode::CellWalk);
    Ok(fld)
}

/// The scanned field's mechanism: at a sharp fold the stored s, interpolated from its corners, cannot follow the
/// surface, so in cells near the fold all 8 stored corners keep one sign while the kink cells' exact s puts the
/// surface inside them (the s cover flags them because the interpolated zero lies more than its eps off the surface).
/// A band keeps the nodes of cells whose stored s comes within eps quantization steps of 0, so such a cell reads a
/// corner of weight > 0 the band does not store. The stored s is truncated to +-2 cells (still a lower bound of the
/// distance): the brick's quantization step is then small against the fold's interpolation error, as in the scanned
/// bricks, and the case holds at the production band eps of 2 steps (1652 of 2301 hits; untruncated it holds only up
/// to 1 step). At band eps 0, 1 and 2 every hit reads the kink face's UV (u = x / 3, closed form, the faces' UV is
/// linear) on the CPU and the GPU, with 0 band misses; on the GPU the kink face's UV must clear the band corners'
/// miss, or those hits lose their UV.
#[test]
fn a_kink_hit_outside_the_band_reads_the_kink_face_uv_on_both_sides() {
    let (phi, b) = (20f64.to_radians(), 5f64.to_radians());
    let dir = Vec3::new(0.0, -dcos(b) as f32, -dsin(b) as f32);
    let mut os = Vec::new();
    for i in 1..60 {
        for j in 1..40 {
            let q = DVec3::new(0.05 * f64::from(i), 0.05 + 0.015 * f64::from(j), 0.0);
            os.push((q - dir.as_dvec3() * 0.5).as_vec3());
        }
    }
    for eps in [0.0f32, 1.0, 2.0] {
        let fld = banded_fold(phi, true, eps, 2.0 * H)
            .expect("kink cells with face UVs attach to a banded sheet");
        let cpu: Vec<MarchResult> = os
            .iter()
            .map(|o| fld.march_decided(*o, dir, 1.0).unwrap())
            .collect();
        let (mut outside, mut hits) = (0, 0);
        for (o, m) in os.iter().zip(&cpu) {
            let MarchResult::Hit(h) = m else { continue };
            hits += 1;
            let p = *o + dir * h.t;
            let uv =
                h.uv.unwrap_or_else(|| panic!("eps {eps} {o}: no UV at a hit"));
            assert!(
                (uv[0] - p.x / 3.0).abs() <= 1e-3,
                "eps {eps} {o}: u {} at x {}",
                uv[0],
                p.x
            );
            if outside_band(&fld, p) {
                outside += 1;
            }
        }
        assert!(hits > 100, "eps {eps}: {hits} hits");
        assert!(
            outside > 0,
            "eps {eps}: no hit lies in a cell outside the band (the scene has no tooth)"
        );
        eprintln!("kink band eps {eps}: {hits} hits, {outside} in cells outside the band");
        #[cfg(feature = "gpu")]
        match alice_sdf::sheet_field::gpu::GpuSheetField::new(&fld) {
            Ok(g) => {
                let r = g
                    .march_batch_decided(&os, dir, 1.0)
                    .expect("no band miss fails the batch");
                assert_eq!(g.last_march_stats().band_misses, 0, "eps {eps}");
                for ((o, a), c) in os.iter().zip(&r).zip(&cpu) {
                    match (a, c) {
                        (MarchResult::Hit(x), MarchResult::Hit(y)) => {
                            let (u, w) = (x.uv.expect("gpu uv"), y.uv.expect("cpu uv"));
                            assert!(
                                (u[0] - w[0]).abs() <= 2e-4 && (u[1] - w[1]).abs() <= 2e-4,
                                "eps {eps} {o}: {u:?} {w:?}"
                            );
                        }
                        (a, c) => assert_eq!(
                            std::mem::discriminant(a),
                            std::mem::discriminant(c),
                            "eps {eps} {o}"
                        ),
                    }
                }
            }
            Err(e) => {
                assert!(
                    std::env::var("ALICE_SDF_REQUIRE_GPU").is_err(),
                    "ALICE_SDF_REQUIRE_GPU set but no GPU: {e}"
                );
                eprintln!("gpu-test: skipped (no GPU: {e})");
            }
        }
    }
}

/// Attaching kink cells without face UVs to a sheet that stores its UV as a band is refused, naming the sheet and the
/// channel: such a sheet would read UV nodes the band does not store at a kink hit.
#[test]
fn kink_cells_without_the_banded_attributes_are_refused_at_attach() {
    match banded_fold(20f64.to_radians(), false, 2.0, 2.0 * H) {
        Err(KinkError::Format(m)) => {
            assert!(
                m.contains("sheet 0") && m.contains("channel 2") && m.contains("face UVs"),
                "{m}"
            );
        }
        Err(e) => panic!("refused as another error: {e}"),
        Ok(_) => panic!("kink cells without face UVs were attached to a banded sheet"),
    }
}

/// `s_cell_boxes` lists exactly the cells `kink_sheet` flags with the s flag (the same marking, shared): on the sharp fold
/// the counts agree and are non-zero, and every box has the level's cell size.
#[test]
fn s_cell_boxes_are_the_s_cells_kink_sheet_flags() {
    let (v, f, rim) = fold(20f64.to_radians());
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
            let (s, db, _) = ks.eval_all(p.as_dvec3(), &tris, &segs).expect("faces");
            vec![s as f32, db as f32]
        },
    )
    .unwrap();
    let sh = sheet(vec![lv]).unwrap();
    let (_, st) = kink_sheet(&geom, &sh, 0.01);
    let boxes = s_cell_boxes(&geom, &sh, 0.01);
    assert!(st.s_cells > 0, "{st:?}");
    assert_eq!(boxes.len(), st.s_cells, "{st:?}");
    assert!(boxes.iter().all(|(_, h)| (*h - f64::from(H)).abs() < 1e-12));
}

/// Separating-axis test of a triangle against an axis-aligned cube (centre `c`, half size `e`), the 13 axes of
/// Akenine-Moller 2001 written here from the paper (not the builder's `tri_box`), exact for the fold scene because no
/// vertex or face lies on a cell boundary (fold at x 0..3, y 0..1, z 0; boundaries at -1.013 + 0.25 i etc.).
fn tri_meets_cube(t: [DVec3; 3], c: DVec3, e: f64) -> bool {
    let p = t.map(|x| x - c);
    let sep = |ax: DVec3| {
        if ax.length_squared() == 0.0 {
            return false;
        }
        let r = e * (ax.x.abs() + ax.y.abs() + ax.z.abs());
        let d = p.map(|q| q.dot(ax));
        d[0].min(d[1]).min(d[2]) > r || d[0].max(d[1]).max(d[2]) < -r
    };
    let edges = [p[1] - p[0], p[2] - p[1], p[0] - p[2]];
    let axes = [DVec3::X, DVec3::Y, DVec3::Z];
    if axes.iter().any(|&a| sep(a)) || sep(edges[0].cross(edges[1])) {
        return false;
    }
    !edges
        .iter()
        .any(|ed| axes.iter().any(|&a| sep(a.cross(*ed))))
}

/// The fold scene's slope cells, counted from the geometry without the builder: a cell that a face meets is a slope
/// cell when the stored field cannot be shown to rise along that face's normal inside the cell, i.e. the lower bound of
/// `n . grad` over the cell, `sum_k min(n_k lo_k, n_k hi_k)` with `lo_k / hi_k` the least / greatest of the 4 edge
/// differences along axis k, is `<= 0` (the s-cell rule of the kink_build module doc). The node values here are the exact
/// signed distance from the sheet's own triangles (`eval_all`), not the field's stored bytes. Why the fold has them: the
/// sheet is open, so s changes sign across the bisector of the 20 degree wedge (closest point on A above it, on B below
/// it); a cell met by A whose nodes straddle the bisector has a falling edge along A's normal +z.
fn fold_slope_cells(
    v: &[DVec3],
    f: &[[u32; 3]],
    s_at: &dyn Fn(DVec3) -> f64,
    lo: DVec3,
    h: f64,
    cells: [i64; 3],
) -> usize {
    let mut n = 0;
    for x in 0..cells[0] {
        for y in 0..cells[1] {
            for z in 0..cells[2] {
                let g = DVec3::new(x as f64, y as f64, z as f64);
                let c = lo + (g + 0.5) * h;
                let faces: Vec<[DVec3; 3]> = f
                    .iter()
                    .map(|t| t.map(|i| v[i as usize]))
                    .filter(|t| tri_meets_cube(*t, c, h / 2.0))
                    .collect();
                if faces.is_empty() {
                    continue;
                }
                let node = |i: usize, j: usize, k: usize| {
                    s_at(lo + (g + DVec3::new(i as f64, j as f64, k as f64)) * h)
                };
                let (mut glo, mut ghi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                for u in 0..2 {
                    for w in 0..2 {
                        let d = [
                            (node(1, u, w) - node(0, u, w)) / h,
                            (node(u, 1, w) - node(u, 0, w)) / h,
                            (node(u, w, 1) - node(u, w, 0)) / h,
                        ];
                        for k in 0..3 {
                            glo[k] = glo[k].min(d[k]);
                            ghi[k] = ghi[k].max(d[k]);
                        }
                    }
                }
                let slope = faces.iter().any(|t| {
                    let nn = (t[1] - t[0]).cross(t[2] - t[0]).normalize();
                    (0..3)
                        .map(|k| (nn[k] * glo[k]).min(nn[k] * ghi[k]))
                        .sum::<f64>()
                        <= 0.0
                });
                n += usize::from(slope);
            }
        }
    }
    n
}

/// What a plane record stands for in the sidecar (the census's replaced bytes), on a built record. `flagged_cells(CELL_S)`
/// counts the cells `s_cell_boxes` returns (consistency with the builder: both use its s-cell marking; the hand-counted
/// oracle of `flagged_cells` itself is `flagged_cells_by_hand` in the module's unit tests), its references over every flag
/// add up to the builder's reference total, and at eps 1e9 the record's s cells are the slope cells counted from the
/// geometry by `fold_slope_cells` (independent of the builder): the builder flags `g_f <= 0` whatever eps is, and the
/// deviation test `dev / g_f > eps` never fires at 1e9. Fewer cells than at eps 0.01, where deviation cells add.
#[test]
fn flagged_cells_count_the_s_cells_and_their_references() {
    use alice_sdf::sheet_field::kink::{CELL_ATTR, CELL_DB, CELL_S};
    let (v, f, rim) = fold(20f64.to_radians());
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
            let (s, db, _) = ks.eval_all(p.as_dvec3(), &tris, &segs).expect("faces");
            vec![s as f32, db as f32]
        },
    )
    .unwrap();
    let sh = sheet(vec![lv]).unwrap();
    let (rec, st) = kink_sheet(&geom, &sh, 0.01);
    let rec = rec.expect("a record");
    let (n_s, r_s) = rec.flagged_cells(CELL_S);
    let boxes = s_cell_boxes(&geom, &sh, 0.01).len();
    assert!(boxes > 0, "the sharp fold has s cells");
    assert_eq!(n_s, boxes, "s cells: flagged {n_s} vs marked {boxes}");
    assert!(
        r_s > 0 && r_s <= st.refs,
        "s references {r_s} of {}",
        st.refs
    );
    let (_, r_all) = rec.flagged_cells(CELL_S | CELL_DB | CELL_ATTR);
    assert_eq!(
        r_all, st.refs,
        "every cell's references add up to the total"
    );
    assert_eq!(rec.flagged_cells(0), (0, 0));
    let (loose, st_loose) = kink_sheet(&geom, &sh, 1e9);
    let loose = loose.expect("the rim's d_b cells keep a record at eps 1e9");
    assert!(st_loose.db_cells > 0, "{st_loose:?}");
    let (n_loose, _) = loose.flagged_cells(CELL_S);
    eprintln!(
        "flagged_cells: eps 0.01 s cells {n_s} refs {r_s}; eps 1e9 s cells {n_loose} slope cells {} d_b cells {}",
        st_loose.s_slope_le0, st_loose.db_cells
    );
    let s_at = |p: DVec3| ks.eval_all(p, &tris, &segs).expect("faces").0;
    let by_geometry = fold_slope_cells(
        &v,
        &f,
        &s_at,
        // the level's own origin (f32, as level_from_fn stores it): 3 x 2 x 2 bricks of 8 cells
        Vec3::new(-1.013, -1.021, -1.007).as_dvec3(),
        f64::from(H),
        [24, 16, 16],
    );
    eprintln!("flagged_cells: slope cells from the geometry {by_geometry}");
    assert!(by_geometry > 0, "the 20 degree fold has slope cells");
    assert_eq!(
        n_loose, by_geometry,
        "at eps 1e9 the s cells are the slope cells: record {n_loose}, geometry {by_geometry}"
    );
    assert!(
        n_loose < n_s,
        "eps 0.01 adds deviation cells: {n_loose} vs {n_s}"
    );
}

/// The zero of the strip field's `g` along +z through `(1, 0)`, by bisecting the sign of `eval` (eval only).
fn strip_zero_z(f: &SheetField) -> f32 {
    let neg = |z: f64| f.eval(Vec3::new(1.0, 0.0, z as f32)).1 < 0.0;
    let (mut lo, mut hi) = (-0.05f64, 0.05f64);
    let na = neg(lo);
    assert_ne!(na, neg(hi), "no sign change of g along z at (1, 0)");
    for _ in 0..60 {
        let m = lo.midpoint(hi);
        if neg(m) == na {
            lo = m;
        } else {
            hi = m;
        }
    }
    lo.midpoint(hi) as f32
}

/// `accepts_within` on the strip (face normal +z: winding a c b gives (c - a) x (b - a) along +z), at the point
/// x = 1, y = 0 (half width 0.08 there, so the rim is 0.08 away and d_b accepts), eps = 0.01. The acceptance logic is
/// judged against the field: `z_f` is the zero of the field's own `g` along +z at (1, 0) (eval bisection), and
/// q = (1, 0, z_f + dz), so the zero along n = +z is at signed offset -dz from q and the window is [-eps, +eps]
/// around q. Expected values:
///
/// - dz = 0: the zero is at q -> accepted;
/// - dz = +0.005: the zero is 0.005 behind q (inside the window's near half) -> accepted;
/// - dz = -0.008: the zero is 0.008 ahead of q (inside the far half, beyond eps / 2) -> accepted;
/// - dz = +0.02 and -0.02: the zero is 0.02 away, outside the window -> not accepted;
/// - eps = 0, NaN or negative, n of length 2 or NaN -> refused.
///
/// Teeth: the window starting at q (not q - eps n) misses the +0.005 case; a window of length eps misses -0.008; a
/// march that does not sample the end of its window misses dz = 0 when the zero falls in the last step.
/// Where the field puts its zero against the geometric plane z = 0 is a separate defect, judged by
/// `accepts_within_at_the_geometric_plane_on_the_strip`.
#[test]
fn accepts_within_on_the_strip() {
    let f = field(true);
    let n = Vec3::Z;
    let z_f = strip_zero_z(&f);
    eprintln!("strip: the field's zero at (1, 0) is z = {z_f:+.6e}");
    let at = |dz: f32| {
        f.accepts_within(Vec3::new(1.0, 0.0, z_f + dz), n, 0.01)
            .expect("decided")
    };
    for (dz, want) in [
        (0.0, true),
        (0.005, true),
        (-0.008, true),
        (0.02, false),
        (-0.02, false),
    ] {
        assert_eq!(
            at(dz),
            want,
            "q at the field's zero + {dz}: expected {want}"
        );
    }
    assert!(f.accepts_within(Vec3::new(1.0, 0.0, 0.0), n, 0.0).is_err());
    assert!(f
        .accepts_within(Vec3::new(1.0, 0.0, 0.0), n, f32::NAN)
        .is_err());
    assert!(f
        .accepts_within(Vec3::new(1.0, 0.0, 0.0), n, -0.01)
        .is_err());
    assert!(f
        .accepts_within(Vec3::new(1.0, 0.0, 0.0), n * 2.0, 0.01)
        .is_err());
    assert!(f
        .accepts_within(
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, f32::NAN),
            0.01
        )
        .is_err());
}

/// Where the strip's zero at (1, 0) comes from (item 47 of the plan): the field's `g` along z is the trilinear of the
/// stored node values, so its zero is predicted from the stored bytes alone (`offset + q * scale` per node, then
/// the trilinear in f64, here bilinear in x, y and then linear in z inside the node interval holding the zero).
/// The same prediction from the exact node values `s(node)` (the sheet evaluator, before quantisation) gives the
/// discretisation term. So: measured zero (eval bisection) = predicted from bytes (within 1e-6); quantisation term =
/// bytes - exact; discretisation term = exact - 0. All three print. Asserted: the measured zero matches the bytes,
/// and the quantisation term is within half a level over the slope (scale / 2 / |dg/dz|).
#[test]
fn the_strip_zero_is_the_zero_of_the_stored_node_values() {
    let f = field(false);
    let (v, fa, rim) = strip();
    let geom = SheetGeom {
        verts: &v,
        faces: &fa,
        rim: &rim,
        slab: 2.0 * f64::from(H),
        uv: None,
        nrm: None,
    };
    let ks = KinkSheet::from_geom(&geom);
    let tris: Vec<u32> = (0..fa.len() as u32).collect();
    let segs: Vec<u32> = (0..rim.len() as u32).collect();
    let lv = &f.sheets[0].levels[0];
    let ch = &lv.channels[0];
    assert_eq!(ch.nodes as usize, NODES, "s is stored on every node");
    let (lo, h) = (lv.lo.as_dvec3(), f64::from(lv.h));
    let (px, py) = (1.0f64, 0.0f64);
    let u = (px - lo.x) / h;
    let w = (py - lo.y) / h;
    let (ix, iy) = (u.floor() as usize, w.floor() as usize);
    let (fx, fy) = (u - ix as f64, w - iy as f64);
    // the stored value and the exact value of node (i, j, k) in level node coordinates
    let stored = |i: usize, j: usize, k: usize| -> f64 {
        let (bx, by, bz) = (i / BRICK, j / BRICK, k / BRICK);
        // a node on a brick face belongs to both bricks; take the lower one's last node when it exists
        let pick = |n: usize, b: usize| {
            if b > 0 && n.is_multiple_of(BRICK) {
                (b - 1, BRICK)
            } else {
                (b, n - b * BRICK)
            }
        };
        let ((bx, lx), (by, ly), (bz, lz)) = (pick(i, bx), pick(j, by), pick(k, bz));
        let nb = lv.nb;
        let act = lv.index[(bx * nb[1] as usize + by) * nb[2] as usize + bz];
        assert!(act >= 0, "brick ({bx}, {by}, {bz}) is inactive");
        let row = ch.rows[act as usize];
        assert!(row >= 0, "s dropped brick {act}");
        let q = ch.q[row as usize * NODES * NODES * NODES + (lx * NODES + ly) * NODES + lz];
        f64::from(ch.offset[row as usize]) + f64::from(q) * f64::from(ch.scale[row as usize])
    };
    let exact = |i: usize, j: usize, k: usize| -> f64 {
        let p = lo + DVec3::new(i as f64, j as f64, k as f64) * h;
        ks.eval_all(p, &tris, &segs).expect("faces").0
    };
    let column = |val: &dyn Fn(usize, usize, usize) -> f64, k: usize| -> f64 {
        let a = val(ix, iy, k) * (1.0 - fx) + val(ix + 1, iy, k) * fx;
        let b = val(ix, iy + 1, k) * (1.0 - fx) + val(ix + 1, iy + 1, k) * fx;
        a * (1.0 - fy) + b * fy
    };
    let zero = |val: &dyn Fn(usize, usize, usize) -> f64| -> (f64, f64) {
        let k_hi = (lv.nb[2] as usize) * BRICK;
        let k = (0..k_hi)
            .find(|&k| (column(val, k) < 0.0) != (column(val, k + 1) < 0.0))
            .expect("a sign change along z");
        let (g0, g1) = (column(val, k), column(val, k + 1));
        let t = g0 / (g0 - g1);
        (lo.z + (k as f64 + t) * h, (g1 - g0) / h)
    };
    let (z_bytes, slope) = zero(&stored);
    let (z_exact, _) = zero(&exact);
    let z_meas = f64::from(strip_zero_z(&f));
    let act = lv.index[((ix / BRICK) * lv.nb[1] as usize + iy / BRICK) * lv.nb[2] as usize
        + ((z_bytes - lo.z) / h) as usize / BRICK];
    let sc = f64::from(ch.scale[ch.rows[act as usize] as usize]);
    eprintln!(
        "strip zero at (1, 0): measured {z_meas:+.6e}, from bytes {z_bytes:+.6e}, from exact nodes {z_exact:+.6e}; \
         quantisation term {:+.6e} (bound {:.6e}, scale {sc:.6e}), discretisation term {z_exact:+.6e}",
        z_bytes - z_exact,
        sc / 2.0 / slope.abs()
    );
    assert!(
        (z_meas - z_bytes).abs() <= 1e-6,
        "eval's zero {z_meas:e} is not the stored nodes' zero {z_bytes:e}"
    );
    assert!(
        (z_bytes - z_exact).abs() <= sc / 2.0 / slope.abs() + 1e-6,
        "quantisation term {:e} beyond half a level over the slope",
        z_bytes - z_exact
    );
}

/// `accepts_within` against the geometric plane z = 0 of the strip (q = (1, 0, z0), the zero at signed offset -z0):
/// z0 = 0, +0.005 and -0.008 accepted, +-0.02 not. The stored field puts its zero about 3.9e-3 above the plane (the
/// u8 quantisation of the side channel, `tests/test_sheet_field_quantise_zero.rs`), so z0 = -0.008 is refused.
#[test]
#[ignore = "src gap: sheet-field-quantised-zero: the stored zero is up to half a quantisation level off the plane"]
fn accepts_within_at_the_geometric_plane_on_the_strip() {
    let f = field(true);
    let at = |z0: f32| {
        f.accepts_within(Vec3::new(1.0, 0.0, z0), Vec3::Z, 0.01)
            .expect("decided")
    };
    for (z0, want) in [
        (0.0, true),
        (0.005, true),
        (-0.008, true),
        (0.02, false),
        (-0.02, false),
    ] {
        assert_eq!(at(z0), want, "q z {z0}: expected {want}");
    }
}
