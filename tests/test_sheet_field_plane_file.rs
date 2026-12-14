//! The ASPL plane record sidecar on a built field (rev 7 (A) of its design): every record cell's box comes from the
//! level index by one production function (`kink_build::cell_box`, `lo = L + g * H`, `hi = lo + H`), the file is
//! written by `write_aspl` under the crate's identifier, read back, placed on the same level index
//! (`AsplSheet::cell_boxes`) and compared with what was built (`plane_file::same_records`). The records are quantised
//! against the centre `0.5 * (lo + hi)`; a reader that placed the cells by `L + (g + 0.5) * H` instead decodes other
//! planes wherever the two differ in their bits. They seldom do: the level's corner and cell size are f32, so in f64
//! `L + g * H`, `lo + H`, `0.5 * (lo + hi)` and `L + (g + 0.5) * H` are exact for any ordinary corner (0 of 72 cells
//! differ with the corner -1.013 and H 0.3, whatever H is). They differ only where an f64 sum rounds, which needs a
//! corner within about 1e-8 * H of 0 on that axis; the scene's x corner is -2.33e-12, where g = 3, 6 and 13 differ
//! (counted by the same arithmetic in plain f64), and the fold sits at x 1..4 inside it. The test asserts the scene
//! can tell the two apart before it relies on it.

use alice_sdf::sheet_field::build::{level_from_fn, sheet};
use alice_sdf::sheet_field::kink::KinkSheet;
use alice_sdf::sheet_field::kink_build::{brick_cell, cell_box, SheetGeom};
use alice_sdf::sheet_field::plane_cell::{cell_centre_size, Built};
use alice_sdf::sheet_field::plane_file::{
    same_records, sheet_cells, write_aspl, AsplFile, AsplSheet,
};
use glam::{DVec3, Vec3};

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

#[test]
fn records_written_and_read_back_on_the_level_index_are_the_built_ones() {
    let (mut v, f, rim) = fold(20f64.to_radians());
    // the fold at x 1..4, inside the level whose x corner is near 0
    for p in &mut v {
        p.x += 1.0;
    }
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
    let lo_l = Vec3::new(-2.33e-12, -1.021, -1.007);
    let lv = level_from_fn(
        lo_l,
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
    let (cells, _) = sheet_cells(&geom, &sh, 0.01).expect("cells");
    assert!(!cells.is_empty(), "the fold has record cells");

    // every box is the level index's: hi = lo + H bit for bit, and the centres differ from L + (g + 0.5) H somewhere
    let lv = &sh.levels[0];
    let h = f64::from(lv.h);
    let mut centres_differ = 0usize;
    for c in &cells {
        let g = brick_cell(lv, c.brick, c.cell).expect("an active brick");
        let (lo, hi) = cell_box(lv, g);
        assert_eq!(
            lo.to_array().map(f64::to_bits),
            c.lo.to_array().map(f64::to_bits)
        );
        assert_eq!(
            hi.to_array().map(f64::to_bits),
            c.hi.to_array().map(f64::to_bits)
        );
        assert_eq!(
            (lo + DVec3::splat(h)).to_array().map(f64::to_bits),
            hi.to_array().map(f64::to_bits)
        );
        let (centre, _) = cell_centre_size(lo, hi);
        let other =
            lv.lo.as_dvec3() + (DVec3::new(g[0] as f64, g[1] as f64, g[2] as f64) + 0.5) * h;
        if centre.to_array().map(f64::to_bits) != other.to_array().map(f64::to_bits) {
            centres_differ += 1;
        }
    }
    assert!(
        centres_differ > 0,
        "no cell's centre differs between 0.5 (lo + hi) and L + (g + 0.5) H: the scene cannot tell them apart"
    );

    let stored = AsplSheet::from_cells(&sh, &cells).unwrap_or_else(|e| panic!("{}", e.message()));
    let mut bytes = Vec::new();
    let n = write_aspl(&mut bytes, std::slice::from_ref(&stored)).expect("write");
    assert_eq!(n, bytes.len() as u64);
    let file = AsplFile::from_bytes(&bytes).unwrap_or_else(|e| panic!("{}", e.message()));
    assert_eq!(file.sheets, vec![stored]);

    let built: Vec<_> = cells
        .iter()
        .filter(|c| !matches!(c.built, Built::Empty))
        .collect();
    let read = file.sheets[0].cell_boxes(&sh).expect("boxes");
    assert_eq!(read.len(), built.len(), "stored cells");
    let mut points = 0usize;
    for ((lo, hi, tree), b) in read.iter().zip(&built) {
        assert_eq!(
            lo.to_array().map(f64::to_bits),
            b.lo.to_array().map(f64::to_bits)
        );
        assert_eq!(
            hi.to_array().map(f64::to_bits),
            b.hi.to_array().map(f64::to_bits)
        );
        points += same_records(&b.built, &tree.to_built(*lo, *hi), *lo, *hi)
            .unwrap_or_else(|e| panic!("{}", e.message()));
    }
    assert!(points > 0, "0 points compared");
    println!(
        "plane_file: {} record cells, {} stored, {centres_differ} centres differ, {points} points bit-equal",
        cells.len(),
        read.len()
    );
}
