//! `Sheet::distance` tells a distance from a lower bound, and `Sheet::answering_cell` names the cell the reader answers from.
//!
//! The scene: a plane sheet z = 0 over an 8 x 8 x 1 brick level (h 0.25) whose bricks with centre x > 0 are inactive, so
//! the sheet box holds points with an active brick (x < 0) and points with none (x > 0), at the same distances from
//! the plane. Oracles (all independent of the code under test's own output):
//! - in an active brick: `Exact(s)` with `s` bit-identical to `Sheet::sample` (the march and every existing caller are
//!   unchanged), and `answering_cell` is `Some`;
//! - in no active brick: `AtLeast(v)` with `v` = `outside_lower_bound(p, lo, hi, hc)` computed here from the sheet's
//!   public box (the closed form of the bound), `Sheet::sample(p).f == v` bit for bit, and `answering_cell` is `None`;
//! - `within(h)` is false for every `AtLeast`, at any `h` (a lower bound never puts a point near the sheet), and for
//!   an `Exact` it is `f <= h`;
//! - a point that is not finite: `AtLeast(+inf)`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::cast_precision_loss)]

use alice_sdf::sheet_field::build::{level_from_fn, sheet};
use alice_sdf::sheet_field::{outside_lower_bound, Distance, Sheet, ValidRule, BRICK};
use glam::Vec3;

fn half_active_plane() -> Sheet {
    let lo = Vec3::new(-8.0 + 0.013, -8.0 + 0.021, -1.0 + 0.007);
    let lv = level_from_fn(lo, 0.25, [8, 8, 1], |c, _e| c.x < 0.0, |p| vec![p.z, -1.0]).unwrap();
    sheet(vec![lv]).unwrap()
}

/// A lattice over the sheet box (and a little past it), off the brick faces.
fn lattice(sh: &Sheet) -> Vec<Vec3> {
    let n = 23;
    let ext = sh.hi - sh.lo;
    let mut v = Vec::new();
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let t = Vec3::new(i as f32, j as f32, k as f32) / (n - 1) as f32;
                v.push(sh.lo - 0.1 * ext + 1.2 * ext * t + Vec3::splat(0.0031));
            }
        }
    }
    v
}

#[test]
fn a_point_with_no_active_brick_is_a_lower_bound_not_a_distance() {
    let sh = half_active_plane();
    let (mut exact, mut atleast) = (0, 0);
    for p in lattice(&sh) {
        let s = sh.sample(p, ValidRule::CellV1);
        match sh.distance(p, ValidRule::CellV1) {
            Distance::Exact(e) => {
                exact += 1;
                assert_eq!(
                    format!("{e:?}"),
                    format!("{s:?}"),
                    "Exact differs from sample at {p}"
                );
                assert!(
                    sh.answering_cell(p).is_some(),
                    "Exact at {p} but no answering cell"
                );
                assert!(
                    sh.distance(p, ValidRule::CellV1).within(e.f),
                    "not within its own f at {p}"
                );
                assert!(
                    !sh.distance(p, ValidRule::CellV1).within(e.f - 1e-3),
                    "within below f at {p}"
                );
            }
            Distance::AtLeast(v) => {
                atleast += 1;
                let want = outside_lower_bound(p, sh.lo, sh.hi, sh.hc);
                assert_eq!(
                    v.to_bits(),
                    want.to_bits(),
                    "AtLeast {v} is not the closed-form bound {want} at {p}"
                );
                assert_eq!(
                    s.f.to_bits(),
                    v.to_bits(),
                    "sample().f {} differs from the bound {v} at {p}",
                    s.f
                );
                assert!(
                    sh.answering_cell(p).is_none(),
                    "AtLeast at {p} but answering_cell answers"
                );
                for h in [0.0, v, 2.0 * v, 1e30, f32::INFINITY] {
                    assert!(
                        !sh.distance(p, ValidRule::CellV1).within(h),
                        "a lower bound counted as within {h} at {p}"
                    );
                }
            }
        }
    }
    // both kinds must be compared (else the test checks nothing); the inactive half lies inside the sheet box too
    assert!(
        exact > 1000 && atleast > 1000,
        "exact {exact}, at least {atleast}"
    );
    let inbox_atleast = lattice(&sh)
        .into_iter()
        .filter(|p| p.cmpge(sh.lo).all() && p.cmple(sh.hi).all())
        .filter(|p| matches!(sh.distance(*p, ValidRule::CellV1), Distance::AtLeast(_)))
        .count();
    assert!(
        inbox_atleast > 1000,
        "misses inside the sheet box: {inbox_atleast}"
    );
}

#[test]
fn answering_cell_names_the_cell_sample_reads() {
    let sh = half_active_plane();
    let lv = &sh.levels[0];
    for p in lattice(&sh) {
        let Some(c) = sh.answering_cell(p) else {
            continue;
        };
        // closed form: the brick and cell of p on this single level's grid
        let u = (p - lv.lo) / lv.h;
        let b = (u / BRICK as f32).floor();
        let w = u - b * BRICK as f32;
        let ci = w.floor();
        let want_brick = lv.index
            [(b.x as usize * lv.nb[1] as usize + b.y as usize) * lv.nb[2] as usize + b.z as usize];
        assert_eq!(c.level, 0);
        assert_eq!(c.brick as i32, want_brick, "brick at {p}");
        assert_eq!(
            c.cell,
            (ci.x as usize * BRICK + ci.y as usize) * BRICK + ci.z as usize,
            "cell at {p}"
        );
    }
}

#[test]
fn a_point_that_is_not_finite_is_at_least_infinitely_far() {
    let sh = half_active_plane();
    for p in [
        Vec3::new(f32::NAN, 0.0, 0.0),
        Vec3::new(f32::INFINITY, 0.0, 0.0),
    ] {
        assert_eq!(
            sh.distance(p, ValidRule::CellV1),
            Distance::AtLeast(f32::INFINITY)
        );
        assert!(sh.answering_cell(p).is_none());
    }
}
