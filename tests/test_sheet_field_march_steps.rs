//! The march's step bookkeeping on two synthetic sheets, against hits placed by construction.
//!
//! A. A rejected crossing, then a real one. The sheet's s is `z` above z = -0.0125 and `-(z + 0.025)` below (zeros at
//!    z = 0 and z = -0.025). Its d_b is +0.003 above z = -0.0125 (just past the rim: the crossing at z = 0 is refused)
//!    and -0.5 below (inside: the crossing at z = -0.025 is accepted). A ray straight down from z = 0.02 must hit at
//!    t = 0.045. The march must replace its previous value by the new sample after the refused crossing; a march that
//!    kept the old value would compare against the sign from above z = 0 and lose the crossing at z = -0.025.
//! B. Two roots inside one floor step. A slab `s = |z| - 0.002` (0.004 thick, thinner than MIN_STEP 0.01), d_b -1.
//!    A ray straight down from z = 0.0075 starts within MIN_STEP of the slab, so its first step is a floor step of 0.01
//!    that lands at z = -0.0025, below the slab: both ends have the same sign. The floor-step cell walk must find the top
//!    face, so the hit must be at t = 0.0055.
//! The hit positions are geometry (the zeros of the stated s), not values read from the march.
//! Mutants (measured): skipping the floor-step cell walk turns both tests red. Keeping the previous value after a sign
//! change is not caught here: at this fine h the floor-step walk places roots without it. That mutant is caught by
//! test_sheet_field_rim.rs (rays_outside_the_rim_miss_and_inside_hit, 14 of 90 rays wrong) and test_sheet_field_kink.rs
//! (rays_from_far_into_a_fold_equal_the_fixed_step_reference).
#![allow(clippy::unwrap_used, clippy::expect_used)]

use alice_sdf::sheet_field::build::{level_from_fn, sheet};
use alice_sdf::sheet_field::{MarchResult, SheetField, ValidRule, MIN_STEP};
use glam::Vec3;

const H: f32 = 0.0005;

fn field(f: impl Fn(Vec3) -> Vec<f32>) -> SheetField {
    // bricks of 8 cells: 0.004 per brick; 2 x 2 bricks around the ray, 14 along z from -0.032 (to +0.024)
    let lv = level_from_fn(
        Vec3::new(-0.004, -0.004, -0.032),
        H,
        [2, 2, 14],
        |_c, _e| true,
        f,
    )
    .unwrap();
    SheetField::new(vec![sheet(vec![lv]).unwrap()], ValidRule::CellV1)
}

fn hit_t(m: &MarchResult) -> Option<f32> {
    match m {
        MarchResult::Hit(h) => Some(h.t),
        _ => None,
    }
}

#[test]
fn a_refused_crossing_then_a_real_one_is_found() {
    let fld = field(|p| {
        let (s, db) = if p.z > -0.0125 {
            (p.z, 0.003)
        } else {
            (-(p.z + 0.025), -0.5)
        };
        vec![s, db]
    });
    let m = fld
        .march_decided(
            Vec3::new(0.0001, 0.0001, 0.02),
            Vec3::new(0.0, 0.0, -1.0),
            0.05,
        )
        .unwrap();
    let t = hit_t(&m);
    assert!(
        t.is_some_and(|t| (t - 0.045).abs() <= 1e-4),
        "hit {t:?}, want 0.045 (the crossing at z = 0 is refused)"
    );
}

#[test]
fn two_roots_inside_one_floor_step_are_found_by_the_walk() {
    assert!(
        0.004 < MIN_STEP && 0.0075 - 0.002 < MIN_STEP,
        "the scene needs a floor step over the whole slab"
    );
    let fld = field(|p| vec![p.z.abs() - 0.002, -1.0]);
    let m = fld
        .march_decided(
            Vec3::new(0.0001, 0.0001, 0.0075),
            Vec3::new(0.0, 0.0, -1.0),
            0.05,
        )
        .unwrap();
    let t = hit_t(&m);
    assert!(
        t.is_some_and(|t| (t - 0.0055).abs() <= 1e-4),
        "hit {t:?}, want 0.0055 (the slab's top face)"
    );
}
