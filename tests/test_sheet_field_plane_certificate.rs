//! The plane record certificate as design §2 states it (rev 4, ruling A 2026-12-12): per-vertex inequalities with margin
//! m = margin(h) = min(EPS_SEAM / 4, 5.5e-3 h) against every other plane (and the sheet outline against the paired rim
//! planes), the accepted zero set contained within m of its facet group (not an area match), and exact side tests.
//! In the 0.25 cell used here m = min(2.5e-3, 1.375e-3) = 1.375e-3.
use alice_sdf::sheet_field::plane_cell::{
    build_cell_counted, margin, side_exact, Built, Face, Plane, RimSeg, EPS_SEAM,
};
use glam::DVec3;

/// The build at the deepest split `d_max`, without the near-ordering counts.
fn build_cell_to(f: &[Face], r: &[RimSeg], lo: DVec3, hi: DVec3, depth: u32, d_max: u32) -> Built {
    build_cell_counted(f, r, lo, hi, depth, d_max).0
}
use std::cmp::Ordering;

fn quad(a: DVec3, b: DVec3, c: DVec3, d: DVec3) -> Vec<Face> {
    vec![Face::new(a, b, c), Face::new(a, c, d)]
}

const LO: DVec3 = DVec3::new(0.0, 0.0, -0.125);
const HI: DVec3 = DVec3::new(0.25, 0.25, 0.125);

const fn is_error(b: &Built) -> bool {
    matches!(b, Built::Error(_))
}

// oracle: a sheet that ends at x = 0.24 with no rim listed leaves the zero set of z = 0 running on to x = 0.25, a strip
// 0.01 wide (4 x EPS_SEAM / 4, 7.3 m) beyond the facets. Its area, 0.01 x 0.25 = 2.5e-3, is under an area band of
// 2 x (EPS_SEAM / 4) x perimeter = 5e-3, so an area match passes it; containment within m refuses it.
#[test]
fn a_thin_sliver_past_the_facets_is_not_certified() {
    let f = quad(
        DVec3::new(-1.0, -1.0, 0.0),
        DVec3::new(0.24, -1.0, 0.0),
        DVec3::new(0.24, 2.0, 0.0),
        DVec3::new(-1.0, 2.0, 0.0),
    );
    let b = build_cell_to(&f, &[], LO, HI, 0, 0);
    assert!(
        is_error(&b),
        "a zero set 0.01 past the facets was certified: {b:?}"
    );
    // the same sheet ending 0.001 short of the box face (under m = 1.375e-3) is within the bound and certifies
    let f = quad(
        DVec3::new(-1.0, -1.0, 0.0),
        DVec3::new(0.249, -1.0, 0.0),
        DVec3::new(0.249, 2.0, 0.0),
        DVec3::new(-1.0, 2.0, 0.0),
    );
    assert!(matches!(
        build_cell_to(&f, &[], LO, HI, 0, 0),
        Built::Record(_)
    ));
}

// oracle: the rim plane built from a rim line at x = 0.1 while the facets end at x = 0.104: the outline vertices have
// d_b = 0.004 > m = 1.375e-3 on their paired rim plane. The accepted area differs by 0.004 x 0.25 = 1e-3 (under the
// band), so only the outline check refuses it.
#[test]
fn a_rim_plane_off_the_outline_by_more_than_the_margin_is_not_certified() {
    let f = quad(
        DVec3::new(-1.0, -1.0, 0.0),
        DVec3::new(0.104, -1.0, 0.0),
        DVec3::new(0.104, 2.0, 0.0),
        DVec3::new(-1.0, 2.0, 0.0),
    );
    let rim = [RimSeg {
        a: DVec3::new(0.1, -1.0, 0.0),
        b: DVec3::new(0.1, 2.0, 0.0),
        n: DVec3::Z,
        inner: DVec3::new(-1.0, 0.0, 0.0),
    }];
    assert!(0.004 > margin(0.25) && 0.004 < 2.0 * EPS_SEAM / 4.0);
    assert!(is_error(&build_cell_to(&f, &rim, LO, HI, 0, 0)));
    // the rim at the facets' own edge certifies
    let rim = [RimSeg {
        a: DVec3::new(0.104, -1.0, 0.0),
        b: DVec3::new(0.104, 2.0, 0.0),
        ..rim[0]
    }];
    assert!(matches!(
        build_cell_to(&f, &rim, LO, HI, 0, 0),
        Built::Record(_)
    ));
}

// oracle (closed form): the side of a point against a plane is the sign of the exact n . x - d over the f64 values.
// Each case is a cancellation where the rounded sum is 0 but the exact value is +-2^-60 or +-1.
#[test]
fn side_tests_are_exact() {
    let tiny = f64::EPSILON / 256.0; // 2^-60 exactly
    let p = Plane {
        n: DVec3::new(0.5, tiny, 0.0),
        d: 0.5,
    };
    // naive: 0.5 * 1 + 2^-60 * 1 - 0.5 rounds to 0
    assert_eq!(p.n.dot(DVec3::new(1.0, 1.0, 0.0)) - p.d, 0.0);
    assert_eq!(side_exact(&p, DVec3::new(1.0, 1.0, 0.0)), Ordering::Greater);
    assert_eq!(side_exact(&p, DVec3::new(1.0, -1.0, 0.0)), Ordering::Less);
    assert_eq!(side_exact(&p, DVec3::new(1.0, 0.0, 0.0)), Ordering::Equal);
    let q = Plane {
        n: DVec3::new(1.0, 1.0, 0.0),
        d: 1e16,
    };
    assert_eq!(q.n.dot(DVec3::new(1e16, 1.0, 0.0)) - q.d, 0.0);
    assert_eq!(
        side_exact(&q, DVec3::new(1e16, 1.0, 0.0)),
        Ordering::Greater
    );
    assert_eq!(side_exact(&q, DVec3::new(1e16, -1.0, 0.0)), Ordering::Less);
    // products that round: 3 * (1 + 2^-52) = 3 + 3 * 2^-52 is not an f64; the exact value is 3 * 2^-52 past d
    let e = f64::EPSILON; // 2^-52
    let r = Plane {
        n: DVec3::new(3.0, 0.0, 0.0),
        d: 3.0,
    };
    assert_eq!(
        side_exact(&r, DVec3::new(1.0 + e, 0.0, 0.0)),
        Ordering::Greater
    );
    assert_eq!(
        side_exact(&r, DVec3::new(1.0 - e / 2.0, 0.0, 0.0)),
        Ordering::Less
    );
}
