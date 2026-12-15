//! The ASPL plane record sidecar on a built field (rev 7 (A) of its design): every record cell's box comes from the
//! level index by one production function (`kink_build::cell_box`, `lo = L + g * H`, `hi = lo + H`), the file is
//! written by `write_aspl` under the crate's identifier, read back, placed on the same level index
//! (`AsplSheet::cell_boxes`) and compared with what was built (`plane_file::same_records`). The scene's level has a lower
//! corner and a cell size that are not powers of 2. Both are f32, so on a level that passes `level_grid_exact` every
//! step of `cell_box` and the centre `0.5 * (lo + hi)` is exact in f64 (checked here against integer mantissas): the
//! centre then equals `L + (g + 0.5) * H` bit for bit, and a level past the bound, where the two round differently,
//! is refused by name (the far-level test).

use alice_sdf::sheet_field::build::{level_from_fn, level_grid_exact, sheet};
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

/// `x = m 2^e` with an integer `m` (an f32; zero is (0, 0)).
fn f32_parts(x: f32) -> (i128, i32) {
    let b = x.to_bits();
    let e = ((b >> 23) & 0xff) as i32;
    let m = i128::from(b & 0x7f_ffff) + if e == 0 { 0 } else { 1 << 23 };
    let s = if b >> 31 == 1 { -1 } else { 1 };
    (s * m, e.max(1) - 127 - 23)
}

/// Whether the f64 `x` equals `n 2^e` exactly.
fn equals_at(x: f64, n: i128, e: i32) -> bool {
    let b = x.to_bits();
    let ex = ((b >> 52) & 0x7ff) as i32;
    let m = i128::from(b & 0xf_ffff_ffff_ffff) + if ex == 0 { 0 } else { 1 << 52 };
    let m = if b >> 63 == 1 { -m } else { m };
    let ex = ex.max(1) - 1023 - 52;
    if ex >= e {
        m << (ex - e) == n
    } else {
        n << (e - ex) == m
    }
}

// A level past the bound (L = 1e5, H = 1e-4, 64 cells along x): its centres 0.5 (lo + hi) and L + (g + 0.5) H round
// differently in 32 of the 64 cells (counted by hand in f64 from the f32 inputs), so a builder and a reader using
// the two would disagree. `level_grid_exact` says no and a sheet refuses the level by name; a level inside the bound
// next to it (L = -1.013, H = 0.3) passes and has no such cell.
#[test]
fn a_level_whose_cell_centres_round_two_ways_is_refused_by_name() {
    let count = |lo: f32, h: f32| {
        let lv = level_from_fn(
            Vec3::splat(lo),
            h,
            [8, 1, 1],
            |_c, _e| true,
            |_p| vec![0.0, 0.0],
        )
        .expect("level");
        let differ = (0..64i64)
            .filter(|&g| {
                let (blo, bhi) = cell_box(&lv, [g, 0, 0]);
                let (c, _) = cell_centre_size(blo, bhi);
                let other = f64::from(lo) + (g as f64 + 0.5) * f64::from(h);
                c.x.to_bits() != other.to_bits()
            })
            .count();
        (lv, differ)
    };
    let (far, differ) = count(1e5, 1e-4);
    assert_eq!(differ, 32, "the far level's two centres");
    assert!(!level_grid_exact(&far));
    let err = sheet(vec![far]).expect_err("a level past the bound is refused");
    assert!(err.to_string().contains("level_grid_exact"), "{err}");
    let (near, differ) = count(-1.013, H);
    assert_eq!(differ, 0, "the near level's two centres");
    assert!(level_grid_exact(&near));
    sheet(vec![near]).expect("a level inside the bound is a sheet");
}

#[test]
fn records_written_and_read_back_on_the_level_index_are_the_built_ones() {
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
    let lo_l = Vec3::new(-1.013, -1.021, -1.007);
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

    // every box is the level index's: hi = lo + H bit for bit, and lo, hi and the centre are the exact values of
    // L + g H, L + (g + 1) H and L + (g + 0.5) H (integer mantissas, no rounding anywhere)
    let lv = &sh.levels[0];
    assert!(level_grid_exact(lv));
    let mut exact_checked = 0usize;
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
            (lo + DVec3::splat(f64::from(lv.h)))
                .to_array()
                .map(f64::to_bits),
            hi.to_array().map(f64::to_bits)
        );
        let (centre, _) = cell_centre_size(lo, hi);
        for a in 0..3 {
            let (ml, el) = f32_parts(lv.lo[a]);
            let (mh, eh) = f32_parts(lv.h);
            // exact values at the exponent e - 1 (one bit below both last bits, for the centre's half)
            let e = el.min(eh) - 1;
            let l = ml << (el - e);
            let hh = mh << (eh - e);
            let g = i128::from(g[a]);
            let want_lo = l + g * hh;
            assert!(equals_at(lo[a], want_lo, e), "lo, axis {a}, cell {g}");
            assert!(equals_at(hi[a], want_lo + hh, e), "hi, axis {a}, cell {g}");
            assert!(
                equals_at(centre[a], want_lo + hh / 2, e),
                "centre, axis {a}, cell {g}"
            );
            exact_checked += 1;
        }
    }
    assert!(exact_checked > 0, "no cell box compared");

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
        "plane_file: {} record cells, {} stored, {exact_checked} box values exact, {points} points bit-equal",
        cells.len(),
        read.len()
    );
}
