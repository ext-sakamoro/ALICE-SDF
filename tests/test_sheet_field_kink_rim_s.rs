//! Exact s in the rim cells (sheet_field::kink_build): a crossing in a `d_b` cell is accepted by the exact `d_b`, so its
//! position along the ray must come from the same triangles. With only the `d_b` exact, the interpolated s can put the
//! zero of a grazing ray past the rim: the exact `d_b` there exceeds step / 2 and the sheet misses its own face.
//!
//! Scene: a sheet folded along the x axis (face A in z = 0 for y in 0..1, face B rising from the fold at 20 degrees), so
//! near A's far rim (y = 1) the stored s follows B, not A, and its trilinear zero bends away from A. Rays come down onto A
//! near that rim at a shallow angle heading towards it. The s cover is switched off (`eps` = 1e9) so only the rim rule
//! decides which cells carry the exact s.
//!
//! Oracle: A is the plane z = 0, so a ray from `q - dir * 0.5` with `q` on A at least `INSET` inside the rim hits at
//! t = 0.5 exactly (geometry, not the field). Every ray must hit within 0.01 of A (along A's normal), the cell walk must
//! agree with the fixed-step reference, and every `d_b` cell must also be an s cell. Red before the rule (measured on
//! the builder without it): see the counts in the assertion messages.

use alice_sdf::sheet_field::build::{level_from_fn, sheet};
use alice_sdf::sheet_field::kink::{KinkFile, KinkSheet};
use alice_sdf::sheet_field::kink_build::{kink_sheet, write_askc, KinkStats, SheetGeom};
use alice_sdf::sheet_field::{MarchResult, RootMode, SheetField, ValidRule};
use glam::{DVec3, Vec3};

fn dsin(x: f64) -> f64 {
    f64::from(alice_det_math::sin_cos(x as f32).0)
}

fn dcos(x: f64) -> f64 {
    f64::from(alice_det_math::sin_cos(x as f32).1)
}

const H: f32 = 0.25;
const INSET: f64 = 0.002;

/// Face A: z = 0, y in 0..1, x in 0..3 (normal +z); face B from the fold edge (y = 0) at dihedral `phi` to A.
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

fn field(phi: f64) -> (SheetField, KinkStats) {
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
    // eps 1e9: no cell is an s cell by the position bound, so the rim rule alone decides the exact s
    let (rec, st) = kink_sheet(&geom, &sh[0], 1e9);
    let mut bytes = Vec::new();
    write_askc(&mut bytes, &[(rec, geom.slab, 1)]).unwrap();
    KinkFile::read(&mut bytes.as_slice())
        .unwrap()
        .attach(&mut sh, 0)
        .unwrap();
    let mut fld = SheetField::new(sh, ValidRule::CellV1);
    fld.set_root_mode(RootMode::CellWalk);
    (fld, st)
}

const fn hit_t(m: &MarchResult) -> Option<f32> {
    match m {
        MarchResult::Hit(h) => Some(h.t),
        _ => None,
    }
}

#[test]
fn grazing_rays_at_a_rim_hit_the_face_with_exact_s_in_the_rim_cells() {
    let (fld, st) = field(20f64.to_radians());
    assert!(st.db_cells > 0, "the scene has no d_b cells: {st:?}");
    let mut n = 0;
    let mut bad = Vec::new();
    for b_deg in [2.0f64, 5.0, 10.0] {
        let b = b_deg.to_radians();
        // heading towards A's far rim (+y), descending onto A
        let dir = Vec3::new(0.0, dcos(b) as f32, -dsin(b) as f32);
        for i in 1..30 {
            for j in 0..40 {
                let q = DVec3::new(0.1 * f64::from(i), 1.0 - INSET - 0.005 * f64::from(j), 0.0);
                let o = (q - dir.as_dvec3() * 0.5).as_vec3();
                n += 1;
                let m = fld.march_decided(o, dir, 1.0).unwrap();
                let off = hit_t(&m).map_or(f32::INFINITY, |t| (t - 0.5).abs() * dsin(b) as f32);
                if off > 0.01 {
                    bad.push((b_deg, q.y, hit_t(&m)));
                }
                let r = fld.march_fixed_step(o, dir, 1.0, 0.0005);
                match (hit_t(&m), hit_t(&r)) {
                    (Some(a), Some(c)) => {
                        assert!((a - c).abs() <= 1e-3, "{o}: march {a} fixed {c}");
                    }
                    (a, c) => assert_eq!(a.is_some(), c.is_some(), "{o}: march {a:?} fixed {c:?}"),
                }
            }
        }
    }
    assert!(n > 0, "no rays");
    assert!(
        bad.is_empty(),
        "{} of {n} rays onto A near its rim miss or land beyond 0.01 (first: {:?}); {st:?}",
        bad.len(),
        &bad[..bad.len().min(5)]
    );
    // checked after the rays, so a run without the rule reports the rays it loses before this structural check
    assert_eq!(
        st.both, st.db_cells,
        "every d_b cell must carry the exact s: {st:?}"
    );
    eprintln!("rim exact s: {n} rays, 0 beyond 0.01; {st:?}");
}
