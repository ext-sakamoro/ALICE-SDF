//! Rim planes in the plane record (design rev 4 §2 / §3, rulings 1, 2, 10): d_b as a combine of rim planes paired with
//! the surface plane they bound, the acceptance (|s| <= tau_s and d_b <= EPS_SEAM), the certificate with the rim (no
//! skip of the extra-zero-set check), the extension plane of a rim-cover cell that no face crosses, and the quantised
//! planes with the position bound.
//!
//! Oracles are closed forms: on a flat sheet the in-plane signed distance to a straight rim line is `x - x_rim`, a
//! convex outline corner is the max of the two line distances and a reflex one the min.

use alice_sdf::sheet_field::plane_cell::{
    build_cell_counted, margin, position_bound, quantise, Built, Combine, Face, Plane, PlaneRecord,
    RimSeg, D_B_INSIDE, D_MAX, EPS_SEAM,
};
use glam::DVec3;

/// The build at the deepest split `d_max`, without the near-ordering counts.
fn build_cell_to(f: &[Face], r: &[RimSeg], lo: DVec3, hi: DVec3, depth: u32, d_max: u32) -> Built {
    build_cell_counted(f, r, lo, hi, depth, d_max).0
}

/// The build at the production deepest split [`D_MAX`].
fn build_cell(f: &[Face], r: &[RimSeg], lo: DVec3, hi: DVec3, depth: u32) -> Built {
    build_cell_to(f, r, lo, hi, depth, D_MAX)
}

fn quad(a: DVec3, b: DVec3, c: DVec3, d: DVec3) -> [Face; 2] {
    [Face::new(a, b, c), Face::new(a, c, d)]
}

fn rec_of(b: &Built) -> &PlaneRecord {
    match b {
        Built::Record(r) => r,
        other => panic!("expected a record at the top, got {other:?}"),
    }
}

/// The flat sheet z = 0 over x in [-1, xr], y in [-1, 2] (normal +z) and its rim along x = xr.
fn half_sheet(xr: f64) -> (Vec<Face>, Vec<RimSeg>) {
    let f = quad(
        DVec3::new(-1.0, -1.0, 0.0),
        DVec3::new(xr, -1.0, 0.0),
        DVec3::new(xr, 2.0, 0.0),
        DVec3::new(-1.0, 2.0, 0.0),
    )
    .to_vec();
    let rim = vec![RimSeg {
        a: DVec3::new(xr, -1.0, 0.0),
        b: DVec3::new(xr, 2.0, 0.0),
        n: DVec3::Z,
        inner: DVec3::new(-1.0, 0.0, 0.0),
    }];
    (f, rim)
}

const LO: DVec3 = DVec3::new(0.0, 0.0, -0.125);
const HI: DVec3 = DVec3::new(0.25, 0.25, 0.125);

// oracle: on the plane z = 0, d_b is the in-plane signed distance to the rim line x = 0.1, positive outside (x > 0.1)
#[test]
fn a_straight_rim_gives_d_b_equal_to_the_distance_past_the_rim() {
    let (f, rim) = half_sheet(0.1);
    let b = build_cell(&f, &rim, LO, HI, 0);
    let r = rec_of(&b);
    assert_eq!(r.planes.len(), 1);
    assert_eq!(r.rims.len(), 1, "{r:?}");
    assert_eq!(r.rims[0].surface, 0);
    let qb = position_bound(0.25);
    for (x, y) in [(0.02, 0.1), (0.09, 0.2), (0.11, 0.05), (0.2, 0.2)] {
        let p = DVec3::new(x, y, 0.0);
        let want = x - 0.1;
        assert!(
            (r.d_b(p) - want).abs() <= 2.0 * qb,
            "d_b({x}, {y}) = {} want {want}",
            r.d_b(p)
        );
    }
    // accepted inside, refused past the rim (beyond EPS_SEAM)
    assert!(r.accepts(DVec3::new(0.05, 0.1, 0.0), 0.02, 0.25));
    assert!(!r.accepts(DVec3::new(0.15, 0.1, 0.0), 0.02, 0.25));
    // the extension of the surface past the rim has s = 0 there: it is d_b, not s, that refuses it
    assert!(r.s(DVec3::new(0.15, 0.1, 0.0)).abs() <= 2.0 * qb);
}

/// The flat sheet z = 0 cut to a quarter (x <= 0.1 and y <= 0.1, convex corner) or an L (x <= 0.1 or y <= 0.1, reflex
/// corner), as faces and rim segments.
fn corner_sheet(convex: bool) -> (Vec<Face>, Vec<RimSeg>) {
    let c = 0.1;
    let p = |x: f64, y: f64| DVec3::new(x, y, 0.0);
    let mut f = Vec::new();
    let mut rim = Vec::new();
    if convex {
        f.extend(quad(p(-1.0, -1.0), p(c, -1.0), p(c, c), p(-1.0, c)));
        rim.push(RimSeg {
            a: p(c, -1.0),
            b: p(c, c),
            n: DVec3::Z,
            inner: p(-1.0, -1.0),
        });
        rim.push(RimSeg {
            a: p(c, c),
            b: p(-1.0, c),
            n: DVec3::Z,
            inner: p(-1.0, -1.0),
        });
    } else {
        // the L = [-1, c] x [-1, 2] and [c, 2] x [-1, c]
        f.extend(quad(p(-1.0, -1.0), p(c, -1.0), p(c, 2.0), p(-1.0, 2.0)));
        f.extend(quad(p(c, -1.0), p(2.0, -1.0), p(2.0, c), p(c, c)));
        rim.push(RimSeg {
            a: p(c, c),
            b: p(c, 2.0),
            n: DVec3::Z,
            inner: p(-1.0, 1.0),
        });
        rim.push(RimSeg {
            a: p(c, c),
            b: p(2.0, c),
            n: DVec3::Z,
            inner: p(1.0, -1.0),
        });
    }
    (f, rim)
}

// oracle: at the convex corner the sheet is the quadrant x <= 0.1, y <= 0.1. Outside it d_b is the distance to its
// nearest point (min(x, 0.1), min(y, 0.1)), inside it max(x - 0.1, y - 0.1). At the reflex corner d_b is
// min(x - 0.1, y - 0.1)
#[test]
fn outline_corners_combine_by_convexity() {
    let qb = position_bound(0.25);
    for (convex, want) in [(true, Combine::Max2), (false, Combine::Min2)] {
        let (f, rim) = corner_sheet(convex);
        let b = build_cell(&f, &rim, LO, HI, 0);
        let r = rec_of(&b);
        assert_eq!(r.rims.len(), 2, "convex {convex}: {r:?}");
        assert_eq!(r.rim_combine_of(0), Some(want), "convex {convex}");
        for (x, y) in [
            (0.05, 0.05),
            (0.15, 0.05),
            (0.05, 0.15),
            (0.15, 0.15),
            (0.2, 0.12),
        ] {
            let p = DVec3::new(x, y, 0.0);
            let (a, c) = (x - 0.1, y - 0.1);
            let nearest = DVec3::new(x.min(0.1), y.min(0.1), 0.0);
            let w = if !convex {
                a.min(c)
            } else if nearest == p {
                a.max(c)
            } else {
                (p - nearest).length()
            };
            assert!(
                (r.d_b(p) - w).abs() <= 2.0 * qb,
                "convex {convex} d_b({x}, {y}) = {} want {w}",
                r.d_b(p)
            );
        }
    }
}

// oracle: a rim across a convex fold (both faces end at x = 0.1): each surface plane carries its own rim plane, and on
// each face d_b = x - 0.1
#[test]
fn a_rim_across_a_ridge_pairs_one_rim_plane_with_each_face() {
    let xr = 0.1;
    let (s60, c60) = alice_det_math::sin_cos64(60f64.to_radians());
    let a = quad(
        DVec3::new(-1.0, 0.0, 0.0),
        DVec3::new(xr, 0.0, 0.0),
        DVec3::new(xr, 1.0, 0.0),
        DVec3::new(-1.0, 1.0, 0.0),
    );
    let bq = quad(
        DVec3::new(-1.0, -c60, -s60),
        DVec3::new(xr, -c60, -s60),
        DVec3::new(xr, 0.0, 0.0),
        DVec3::new(-1.0, 0.0, 0.0),
    );
    let mut f = a.to_vec();
    f.extend(bq);
    let nb = f[2].n;
    let rim = vec![
        RimSeg {
            a: DVec3::new(xr, 0.0, 0.0),
            b: DVec3::new(xr, 1.0, 0.0),
            n: DVec3::Z,
            inner: DVec3::new(-1.0, 0.5, 0.0),
        },
        RimSeg {
            a: DVec3::new(xr, -c60, -s60),
            b: DVec3::new(xr, 0.0, 0.0),
            n: nb,
            inner: DVec3::new(-1.0, -0.5 * c60, -0.5 * s60),
        },
    ];
    let lo = DVec3::new(0.0, -0.125, -0.125);
    let hi = DVec3::new(0.25, 0.125, 0.125);
    let b = build_cell(&f, &rim, lo, hi, 0);
    let r = rec_of(&b);
    assert_eq!(r.planes.len(), 2, "{r:?}");
    assert_eq!(r.rims.len(), 2, "{r:?}");
    assert_ne!(
        r.rims[0].surface, r.rims[1].surface,
        "each face its own rim plane"
    );
    let qb = position_bound(0.25);
    for x in [0.03, 0.08, 0.12, 0.2] {
        for p in [
            DVec3::new(x, 0.05, 0.0),
            DVec3::new(x, -0.05 * c60, -0.05 * s60),
        ] {
            assert!(
                (r.d_b(p) - (x - 0.1)).abs() <= 2.0 * qb,
                "d_b at {p} = {} want {}",
                r.d_b(p),
                x - 0.1
            );
        }
    }
}

// the certificate checks the accepted zero set against the facets also where the rim crosses the cell: a rim line
// that is not where the facets end (here x = 0.15 while the facets end at 0.1) is not certified at the top level
#[test]
fn a_rim_line_away_from_the_facet_edge_is_not_certified() {
    let (f, _) = half_sheet(0.1);
    let wrong = vec![RimSeg {
        a: DVec3::new(0.15, -1.0, 0.0),
        b: DVec3::new(0.15, 2.0, 0.0),
        n: DVec3::Z,
        inner: DVec3::new(-1.0, 0.0, 0.0),
    }];
    let b = build_cell(&f, &wrong, LO, HI, 0);
    assert!(
        !matches!(b, Built::Record(_)),
        "certified a rim 0.05 mm away from the facets' edge: {b:?}"
    );
}

// a rim-cover cell that no face crosses (the cell past the rim) still holds the surface's extension plane, and its d_b
// is past EPS_SEAM everywhere in it (a rim plane, or the certified outside constant when the rim line lies beyond the
// cell's offset range), so every crossing in it is refused
#[test]
fn a_rim_cover_cell_without_faces_holds_the_extension_and_refuses_it() {
    let (f, rim) = half_sheet(0.1);
    let (lo, hi) = (DVec3::new(0.25, 0.0, -0.125), DVec3::new(0.5, 0.25, 0.125));
    let b = build_cell(&f, &rim, lo, hi, 0);
    let r = rec_of(&b);
    assert_eq!(r.planes.len(), 1, "{r:?}");
    for x in [0.26, 0.4, 0.49] {
        let p = DVec3::new(x, 0.1, 0.0);
        assert!(
            r.s(p).abs() <= 2.0 * position_bound(0.25),
            "extension plane s at {p}"
        );
        assert!(r.d_b(p) > EPS_SEAM, "d_b {} at {p}", r.d_b(p));
        assert!(
            !r.accepts(p, 0.02, 0.25),
            "accepted a crossing past the rim at {p}"
        );
    }
    // a faceless cell whose offset range holds the rim line (x = 0.1 is 0.145 from the centre of [0.12, 0.37], within
    // h): it holds the rim plane itself, and d_b = x - 0.1 there
    let (lo, hi) = (DVec3::new(0.12, 0.0, -0.125), DVec3::new(0.37, 0.25, 0.125));
    let b = build_cell(&f, &rim, lo, hi, 0);
    let r = rec_of(&b);
    assert_eq!((r.planes.len(), r.rims.len()), (1, 1), "{r:?}");
    let p = DVec3::new(0.2, 0.1, 0.0);
    assert!(
        (r.d_b(p) - 0.1).abs() <= 2.0 * position_bound(0.25),
        "d_b {} at {p}",
        r.d_b(p)
    );
}

// oracle: quantisation moves a plane by at most sqrt(3) h * 7.7e-4 + h / 2^15 anywhere in the cell (design §2 bound 3),
// and position_bound(0.25) is the 3.4e-4 mm the design states (by hand: 0.433 * 7.7e-4 + 0.25 / 32768)
#[test]
fn quantised_planes_stay_within_the_position_bound() {
    let h = 0.25;
    let b = position_bound(h);
    assert!((b - (3f64.sqrt() * h * 7.7e-4 + h / 32768.0)).abs() < 1e-15);
    // below a quarter of the margin follows (m(0.25) = 1.375e-3); the h at which the bound passes m is pinned below
    assert!(b < 3.5e-4, "{b}");
    let c = DVec3::new(0.3, -0.2, 0.1);
    let mut k = 0u32;
    let mut next = || {
        k = k.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        f64::from(k) / f64::from(u32::MAX) * 2.0 - 1.0
    };
    let mut worst = 0.0f64;
    for _ in 0..2000 {
        let n = DVec3::new(next(), next(), next()).normalize_or(DVec3::Z);
        let through = c + DVec3::new(next(), next(), next()) * (0.5 * h);
        let p = Plane {
            n,
            d: n.dot(through),
        };
        let (code, q) = quantise(&p, c, h).expect("a plane through the cell quantises");
        // the code reproduces the plane exactly (a stored record reads back the same plane)
        assert_eq!(quantise(&q, c, h).expect("again").0, code);
        for _ in 0..8 {
            let x = c + DVec3::new(next(), next(), next()) * (0.5 * h);
            worst = worst.max((q.eval(x) - p.eval(x)).abs());
        }
    }
    assert!(worst <= b, "worst move {worst:e} over the bound {b:e}");
    assert!(
        worst > 0.0,
        "quantisation changed nothing: the test did not measure it"
    );
    // the largest cell the bound allows: there m = min(EPS_SEAM / 4, 5.5e-3 h) is at its cap 2.5e-3, passed between
    // h = 1.8 and 1.9 (by hand: 1.732 * 1.8 * 7.7e-4 + 1.8 / 32768 = 2.456e-3; at 1.9, 2.592e-3)
    assert!(margin(1.8) == EPS_SEAM / 4.0 && margin(1.9) == EPS_SEAM / 4.0);
    assert!(position_bound(1.8) < margin(1.8) && position_bound(1.9) > margin(1.9));
}

// degenerate inputs: each has one stated result, asserted (not only "does not panic")
// - no face and no rim segment: Empty (nothing to hold)
// - a rim segment of zero length beside a face: dropped, so the record has no rim and d_b is the inside constant
// - a cell too large for the position bound at the last depth: an Error naming the bound, never a record
// - a plane whose foot point is farther than h from the centre: quantise refuses it (None)
#[test]
fn degenerate_inputs_give_their_stated_result() {
    let (lo, hi) = (DVec3::new(0.0, 0.0, -0.125), DVec3::new(0.25, 0.25, 0.125));
    assert!(matches!(build_cell(&[], &[], lo, hi, 0), Built::Empty));

    let (f, _) = half_sheet(1.0);
    let p = DVec3::new(0.1, 0.1, 0.0);
    let dot = RimSeg {
        a: p,
        b: p,
        n: DVec3::Z,
        inner: DVec3::new(0.0, 0.1, 0.0),
    };
    let b = build_cell(&f, &[dot], lo, hi, 0);
    let r = rec_of(&b);
    assert!(r.rims.is_empty(), "{r:?}");
    assert_eq!(r.d_b(DVec3::new(0.2, 0.2, 0.0)), D_B_INSIDE);

    let (big_lo, big_hi) = (DVec3::new(-2.0, -2.0, -2.0), DVec3::new(2.0, 2.0, 2.0));
    assert!(position_bound(4.0) > margin(4.0));
    match build_cell_to(&f, &[], big_lo, big_hi, 0, 0) {
        Built::Error(e) => assert!(e.contains("position bound"), "{e}"),
        other => panic!("a cell over the position bound gave {other:?}"),
    }

    let far = Plane {
        n: DVec3::Z,
        d: 0.3,
    };
    assert!(quantise(&far, DVec3::ZERO, 0.25).is_none());
    assert!(quantise(&far, DVec3::ZERO, 0.31).is_some());
}

// oracle: the mirror of the straight rim: the sheet lies on x > 0.15 (its inner point at x = 1), so d_b = 0.15 - x,
// positive on the -x side; a rim plane whose normal is not turned away from the sheet gives the opposite sign
#[test]
fn a_rim_on_the_other_side_turns_d_b_with_it() {
    let f = quad(
        DVec3::new(0.15, -1.0, 0.0),
        DVec3::new(2.0, -1.0, 0.0),
        DVec3::new(2.0, 2.0, 0.0),
        DVec3::new(0.15, 2.0, 0.0),
    )
    .to_vec();
    let rim = [RimSeg {
        a: DVec3::new(0.15, -1.0, 0.0),
        b: DVec3::new(0.15, 2.0, 0.0),
        n: DVec3::Z,
        inner: DVec3::new(1.0, 0.0, 0.0),
    }];
    let b = build_cell(&f, &rim, LO, HI, 0);
    let r = rec_of(&b);
    assert_eq!((r.planes.len(), r.rims.len()), (1, 1), "{r:?}");
    for x in [0.02, 0.1, 0.2, 0.24] {
        let p = DVec3::new(x, 0.1, 0.0);
        assert!(
            (r.d_b(p) - (0.15 - x)).abs() <= 2.0 * position_bound(0.25),
            "d_b {} at {p}",
            r.d_b(p)
        );
    }
    assert!(r.accepts(DVec3::new(0.2, 0.1, 0.0), 0.02, 0.25));
    assert!(!r.accepts(DVec3::new(0.1, 0.1, 0.0), 0.02, 0.25));
}
