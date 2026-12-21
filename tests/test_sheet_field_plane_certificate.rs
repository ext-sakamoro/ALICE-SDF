//! The plane record certificate as design §2 states it (rev 4, ruling A 2026-12-12): per-vertex inequalities with margin
//! EPS_SEAM / 4 against every other plane (and the sheet outline against the paired rim planes), the accepted zero set
//! contained within EPS_SEAM / 4 of its facet group (not an area match), and exact side tests.
use alice_sdf::sheet_field::plane_cell::{
    build_cell_to, Built, Face, Plane, RimSeg, EPS_SEAM, GROUP_TOL,
};
use glam::DVec3;

fn quad(a: DVec3, b: DVec3, c: DVec3, d: DVec3) -> Vec<Face> {
    vec![Face::new(a, b, c), Face::new(a, c, d)]
}

const LO: DVec3 = DVec3::new(0.0, 0.0, -0.125);
const HI: DVec3 = DVec3::new(0.25, 0.25, 0.125);

fn is_error(b: &Built) -> bool {
    matches!(b, Built::Error(_))
}

// oracle: a sheet that ends at x = 0.24 with no rim listed leaves the zero set of z = 0 running on to x = 0.25, a strip
// 0.01 wide (4 x EPS_SEAM / 4) beyond the facets. Its area, 0.01 x 0.25 = 2.5e-3, is under an area band of
// 2 x GROUP_TOL x perimeter = 5e-3, so an area match passes it; containment within EPS_SEAM / 4 refuses it.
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
    // the same sheet ending 0.001 short of the box face (under EPS_SEAM / 4) is within the bound and certifies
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
// d_b = 0.004 > EPS_SEAM / 4 on their paired rim plane. The accepted area differs by 0.004 x 0.25 = 1e-3 (under the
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
    assert!(0.004 > EPS_SEAM / 4.0 && 0.004 < 2.0 * GROUP_TOL);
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

