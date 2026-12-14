//! The ASPL bytes of the 1a fold scenes are the same on every target (design item 9 of the plane record sidecar note:
//! the stored offset is the nearest code, computed with IEEE basic operations only, so x86 and arm write the same file).
//!
//! Each scene is built on a level whose corner and cell size are not powers of 2, its record cells are written with
//! `write_aspl`, and the SHA-256 of the file is compared with the value written below. The values were first taken on
//! x86-64 (Linux); the same test on the arm64 (macOS) lane of the CI matrix compares the same constants, so a target that
//! rounds one offset differently fails here with the scene named. `ALICE_SDF_PRINT_GOLDEN=1` prints the measured
//! values instead of failing (to write them the first time or after a change of the stored form, which also changes
//! the file's semantics identifier).
//!
//! The comparison count is asserted: every scene must store at least one record cell and the run compares all of them
//! (a scene that stores nothing would compare an empty file and pass on any target).

use alice_sdf::sheet_field::build::{level_from_fn, sheet};
use alice_sdf::sheet_field::kink::KinkSheet;
use alice_sdf::sheet_field::kink_build::SheetGeom;
use alice_sdf::sheet_field::plane_cell::Built;
use alice_sdf::sheet_field::plane_file::{sheet_cells, write_aspl, AsplSheet};
use glam::{DVec3, Vec3};
use sha2::{Digest, Sha256};

/// The level's cell size: 0.3 is not a power of 2, and neither is any corner coordinate below.
const H: f32 = 0.3;

/// sin and cos through the crate's deterministic f32 functions (the same bits on every platform)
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

/// The ASPL file of one fold scene and its count of stored record cells.
fn scene_file(phi_deg: f64) -> (Vec<u8>, usize) {
    let (v, f, rim) = fold(phi_deg.to_radians());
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
    .expect("level");
    let sh = sheet(vec![lv]).expect("sheet");
    let (cells, _) = sheet_cells(&geom, &sh).expect("cells");
    let stored_cells = cells
        .iter()
        .filter(|c| !matches!(c.built, Built::Empty))
        .count();
    let stored = AsplSheet::from_cells(&sh, &cells).unwrap_or_else(|e| panic!("{}", e.message()));
    let mut bytes = Vec::new();
    write_aspl(&mut bytes, std::slice::from_ref(&stored)).expect("write");
    (bytes, stored_cells)
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// (fold angle in degrees, SHA-256 of the ASPL file, stored record cells), measured on x86_64 (the macOS arm64 CI
/// job runs the same file).
/// Angles: shallow, right, obtuse convex folds and the mirrored fold (negative angle: the second strip below the
/// first), so both signs of every normal component and of the offsets are written. The cover of the records is
/// position_bound(h) per level (`record_cells`): the 60, 120 and -60 degree folds store 99 cells (92 / 85 / 85 with the
/// earlier fixed 0.01 cover; the 20 degree fold is unchanged), the same bytes on x86_64 Linux and arm64 macOS.
const GOLDEN: &[(f64, &str, usize)] = &[
    (
        20.0,
        "9fcada1d33a7911ca9881941ced9b90bbc1fbd76371823eeb7b5ca67b473a874",
        66,
    ),
    (
        60.0,
        "f973cce9455f73a280804a0beb127e92d2053ec5f550fa8456a32931f498fe6e",
        99,
    ),
    (
        120.0,
        "61afbca885c7d05ed88d6577d15b6342a83515d537953802ea74693ab4d8cd41",
        99,
    ),
    (
        -60.0,
        "51f23c68d2381ec7ead9603b4c947ff7ddb2d779f259ff3e2cd71e713a838e3f",
        99,
    ),
];

#[test]
fn aspl_bytes_of_the_fold_scenes_match_the_golden_values() {
    let print = std::env::var("ALICE_SDF_PRINT_GOLDEN").is_ok_and(|v| v == "1");
    let mut compared = 0usize;
    let mut differ = Vec::new();
    for &(phi, want_sha, want_cells) in GOLDEN {
        let (bytes, cells) = scene_file(phi);
        assert!(
            cells > 0,
            "fold {phi} deg stores no record cell: it cannot test the quantiser"
        );
        let sha = hex(&Sha256::digest(&bytes));
        println!(
            "golden: fold {phi} deg: {cells} record cells, {} bytes, sha256 {sha}",
            bytes.len()
        );
        if sha != want_sha || cells != want_cells {
            differ.push(format!(
                "fold {phi} deg: got ({sha}, {cells}), want ({want_sha}, {want_cells})"
            ));
        }
        compared += 1;
    }
    assert_eq!(compared, GOLDEN.len(), "scenes compared");
    assert!(compared > 0, "0 scenes compared");
    if print {
        println!("golden: printed {compared} scenes (ALICE_SDF_PRINT_GOLDEN=1: not compared)");
        return;
    }
    assert!(
        differ.is_empty(),
        "ASPL bytes differ from the golden values:\n{}",
        differ.join("\n")
    );
}
