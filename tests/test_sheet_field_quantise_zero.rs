//! Where the stored field puts a sheet's zero, against the geometric zero of the function it was built from.
//!
//! `build::quantize` stores each brick's node values on 256 levels from the brick's minimum to its maximum, rounded,
//! so a node is off by at most `sc / 2 = (max - min) / 510`. A zero between two nodes then moves by up to that much
//! over the local slope of `s`. Two fields with the same zero plane z = 0 and the same slope near it:
//! - off grid: `s = z` on a level from z = -0.993 (brick range 2.0, levels at 2/255): the node values are not on the
//!   levels, so the zero may move by up to 2/510 = 3.92e-3 (the documented bound);
//! - on grid: node values chosen as whole levels with z = 0 on a node whose level is 0 exactly: the zero stays at
//!   z = 0 within the f32 rounding of the dequantised value (1e-6).
//!
//! The zero is found by bisecting the sign of `eval`'s `g` along z (f64 in z, eval only, no march).
#![allow(clippy::unwrap_used, clippy::expect_used)]

use alice_sdf::sheet_field::build::{level_from_fn, sheet};
use alice_sdf::sheet_field::{SheetField, ValidRule};
use glam::Vec3;

fn field(lo_z: f32, s: impl Fn(f32) -> f32) -> SheetField {
    let lv = level_from_fn(
        Vec3::new(-2.0 + 0.013, -2.0 + 0.021, lo_z),
        0.25,
        [2, 2, 1],
        |_c, _e| true,
        |p| vec![s(p.z), -10.0],
    )
    .unwrap();
    SheetField::new(vec![sheet(vec![lv]).unwrap()], ValidRule::CellV1)
}

/// The z of the sign change of `g` along the vertical at `(x, y)` in `[a, b]` (g < 0 at one end, g >= 0 at the other).
fn zero_z(f: &SheetField, x: f32, y: f32, a: f64, b: f64) -> f64 {
    let neg = |z: f64| f.eval(Vec3::new(x, y, z as f32)).1 < 0.0;
    let (mut lo, mut hi) = (a, b);
    let na = neg(lo);
    assert_ne!(na, neg(hi), "no sign change of g in [{a}, {b}]");
    for _ in 0..60 {
        let m = lo.midpoint(hi);
        if neg(m) == na {
            lo = m;
        } else {
            hi = m;
        }
    }
    lo.midpoint(hi)
}

const POINTS: [(f32, f32); 4] = [(0.31, 0.17), (-1.2, 0.9), (1.4, -1.1), (0.0, 0.0)];

#[test]
fn off_grid_node_values_move_the_zero_within_the_quantisation_bound() {
    let f = field(-0.993, |z| z);
    let bound = 2.0 / 510.0 + 1e-6;
    let mut worst = 0.0f64;
    for (x, y) in POINTS {
        let z = zero_z(&f, x, y, -0.2, 0.2);
        eprintln!("off grid: zero at ({x}, {y}) z = {z:+.6e}");
        assert!(
            z.abs() <= bound,
            "({x}, {y}): zero at {z:e}, beyond the quantisation bound {bound:e}"
        );
        worst = worst.max(z.abs());
    }
    eprintln!("off grid: largest offset {worst:.6e} (bound {bound:.6e})");
}

#[test]
fn on_grid_node_values_keep_the_zero_on_the_plane() {
    // nodes at z = -1 + 0.25 k, k = 0..8; levels q = 32 k (255 at k = 8); s = (q - 128) / 255, so the brick's range
    // is 255/255 = 1, its levels are 1/255 apart, every node value is a whole level and the node at z = 0 is level 128
    // = 0 exactly
    let s = |z: f32| {
        let k = ((z + 1.0) / 0.25).round();
        let q = (32.0 * k).min(255.0);
        (q - 128.0) / 255.0
    };
    let f = field(-1.0, s);
    let mut worst = 0.0f64;
    for (x, y) in POINTS {
        let z = zero_z(&f, x, y, -0.2, 0.2);
        eprintln!("on grid: zero at ({x}, {y}) z = {z:+.6e}");
        assert!(
            z.abs() <= 1e-6,
            "({x}, {y}): zero at {z:e}, off the plane with node values on the levels"
        );
        worst = worst.max(z.abs());
    }
    eprintln!("on grid: largest offset {worst:.6e}");
}
