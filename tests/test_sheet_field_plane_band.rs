//! The accepted band past a rim (design note item 55): `band(h) = m(h) - pb(h)`, the certificate walking exactly that
//! band, the refusal of a record cell at or above `h*` (where the band stops bridging two quantised rims).
//!
//! Oracles are closed forms from the constants (`m(h) = min(MARGIN_K h, EPS_SEAM / 4)`, `pb(h) = (sqrt3 7.7e-4 +
//! 2^-15) h`) and exact distances on flat sheets.

use alice_sdf::sheet_field::plane_cell::{
    band, build_cell_counted, h_star, margin, position_bound, Built, Face, PlaneRecord, RimSeg,
    D_MAX, EPS_SEAM,
};
use glam::DVec3;

fn build_cell(f: &[Face], r: &[RimSeg], lo: DVec3, hi: DVec3) -> Built {
    build_cell_counted(f, r, lo, hi, 0, D_MAX).0
}

fn quad(a: DVec3, b: DVec3, c: DVec3, d: DVec3) -> [Face; 2] {
    [Face::new(a, b, c), Face::new(a, c, d)]
}

/// The flat sheet z = 0 over x in [-1, xf], y in [-1, 2] (normal +z), its rim taken at x = xr.
fn half_sheet(xf: f64, xr: f64) -> (Vec<Face>, Vec<RimSeg>) {
    let f = quad(
        DVec3::new(-1.0, -1.0, 0.0),
        DVec3::new(xf, -1.0, 0.0),
        DVec3::new(xf, 2.0, 0.0),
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

fn rec_of(b: &Built) -> &PlaneRecord {
    match b {
        Built::Record(r) => r,
        other => panic!("expected a record at the top, got {other:?}"),
    }
}

// oracle (closed form): pb(1) = sqrt3 x 7.7e-4 + 2^-15 = 1.3641967e-3; below the margin's cap MARGIN_K = 5.5e-3 >= 3
// pb(1) = 4.092590e-3, so m = 3 pb only on the cap: h* = 2.5e-3 / 4.092590e-3 = 0.610860. band(0.25) = 1.375e-3 -
// 0.25 pb(1) = 1.033951e-3
#[test]
fn the_band_and_h_star_follow_from_the_constants() {
    let pb1 = 3f64.sqrt() * 7.7e-4 + 1.0 / 32768.0;
    assert!((position_bound(1.0) - pb1).abs() <= 1e-18);
    assert!(
        (h_star() - 2.5e-3 / (3.0 * pb1)).abs() <= 1e-12,
        "h* {}",
        h_star()
    );
    assert!((h_star() - 0.610_860).abs() <= 1e-6, "h* {}", h_star());
    assert!(
        (band(0.25) - (1.375e-3 - 0.25 * pb1)).abs() <= 1e-15,
        "band {}",
        band(0.25)
    );
    // the band bridges two quantised rims (m >= 3 pb) just below h* and not just above it
    let below = h_star() * (1.0 - 1e-9);
    let above = h_star() * (1.0 + 1e-9);
    assert!(margin(below) >= 3.0 * position_bound(below));
    assert!(margin(above) < 3.0 * position_bound(above));
    assert!(band(1.0 / 256.0) > 0.0 && band(1.0 / 256.0) < EPS_SEAM);
}

// oracle: on the flat sheet with its rim at x = 0.1, d_b = x - 0.1 within 2 pb; a crossing at d_b = 0.005 (past the
// band 1.034e-3, inside EPS_SEAM) is refused, one at a quarter of the band is accepted
#[test]
fn a_crossing_past_the_band_is_refused_and_inside_it_accepted() {
    let (f, rim) = half_sheet(0.1, 0.1);
    let b = build_cell(&f, &rim, LO, HI);
    let r = rec_of(&b);
    let h = 0.25;
    assert!(r.accepts(DVec3::new(0.05, 0.1, 0.0), 0.02, h));
    assert!(r.accepts(DVec3::new(0.1 + 0.25 * band(h), 0.1, 0.0), 0.02, h));
    let past = DVec3::new(0.105, 0.1, 0.0);
    assert!(
        r.d_b(past) > band(h) && r.d_b(past) <= EPS_SEAM,
        "d_b {}",
        r.d_b(past)
    );
    assert!(
        !r.accepts(past, 0.02, h),
        "accepted d_b {} past the band {}",
        r.d_b(past),
        band(h)
    );
}

// oracle: the facets end at x = 0.1 and the rim is given d = (pb + m) / 2 = 8.58e-4 further out. A zero the record
// accepts reaches d + band = 1.89e-3 past the facets, over the margin m = 1.375e-3, so the cell is not certified at the
// top; walking only d_b <= 0 reaches d < m and would certify it
#[test]
fn the_certificate_walks_the_accepted_band() {
    let h = 0.25;
    let (m, pb) = (margin(h), position_bound(h));
    let d = f64::midpoint(pb, m);
    assert!(d > pb && d < m && d + band(h) > m);
    let (f, rim) = half_sheet(0.1, 0.1 + d);
    let b = build_cell(&f, &rim, LO, HI);
    assert!(
        !matches!(b, Built::Record(_)),
        "certified a record whose band reaches {:.3e} past its facets (m {m:.3e})",
        d + band(h)
    );
}

// oracle: h* = 0.610860. A record cell of edge 1 (no split allowed, d_max 0) is refused by name; one of edge 0.5 is
// made; a root of edge 1 that may split once is made from its 0.5 children (the rule is on record cells, not roots)
#[test]
fn a_record_cell_at_or_above_h_star_is_refused() {
    let (f, rim) = half_sheet(0.1, 0.1);
    let (lo1, hi1) = (DVec3::splat(-0.5), DVec3::splat(0.5));
    match build_cell_counted(&f, &rim, lo1, hi1, 0, 0).0 {
        Built::Error(why) => assert!(why.contains("at or over h*"), "{why}"),
        other => panic!("a record cell of edge 1 >= h* was made: {other:?}"),
    }
    let half = build_cell_counted(&f, &rim, DVec3::splat(-0.25), DVec3::splat(0.25), 0, 0).0;
    assert!(
        !matches!(&half, Built::Error(w) if w.contains("at or over h*")),
        "a cell of edge 0.5 < h* was refused: {half:?}"
    );
    let split = build_cell_counted(&f, &rim, lo1, hi1, 0, 1).0;
    assert!(
        !matches!(&split, Built::Error(w) if w.contains("at or over h*")),
        "a root of edge 1 that splits to 0.5 was refused: {split:?}"
    );
}

/// The flat sheet z = 0 over x in [-1, x0], cut into strips 0.01 wide along y (y in [-1, 2]), its rim at x = x0.
fn strip_sheet(x0: f64) -> (Vec<Face>, Vec<RimSeg>) {
    let (mut f, mut rim) = (Vec::new(), Vec::new());
    for k in 0..300 {
        let (y0, y1) = (-1.0 + 0.01 * f64::from(k), -1.0 + 0.01 * f64::from(k + 1));
        f.extend(quad(
            DVec3::new(-1.0, y0, 0.0),
            DVec3::new(x0, y0, 0.0),
            DVec3::new(x0, y1, 0.0),
            DVec3::new(-1.0, y1, 0.0),
        ));
        rim.push(RimSeg {
            a: DVec3::new(x0, y0, 0.0),
            b: DVec3::new(x0, y1, 0.0),
            n: DVec3::Z,
            inner: DVec3::new(-1.0, f64::midpoint(y0, y1), 0.0),
        });
    }
    (f, rim)
}

// oracle (exact distance): the rim is the straight line x = 0.1 and every zero the record accepts lies within band(h)
// = 1.034e-3 of it, under m = 1.375e-3 from the outline; the same plane as a_crossing_past_the_band (one face) is
// certified at the top, so cutting the sheet into faces 0.01 wide (no face reaching across the 0.25 strip) must not
// change it
#[test]
fn a_straight_rim_over_many_faces_certifies_as_one_face() {
    let (f, rim) = strip_sheet(0.1);
    let b = build_cell(&f, &rim, LO, HI);
    assert!(
        matches!(b, Built::Record(_)),
        "a flat sheet with a straight rim over faces 0.01 wide was not certified: {b:?}"
    );
}

fn errors(b: &Built, out: &mut Vec<String>) {
    match b {
        Built::Error(w) => out.push(w.clone()),
        Built::Split(c) => c.iter().for_each(|x| errors(x, out)),
        _ => {}
    }
}

/// The arc of radius `r` about `c` in 8 edges of 5 degrees in the plane z = 0: `sign` +1, the fan of faces from `c` over
/// the arc from -20 to 20 degrees (a convex rim); -1, quads from the arc out to radius 2 r over 160 to 200 degrees, the
/// sheet outside the arc (a reflex rim).
fn arc_sheet(c: DVec3, r: f64, sign: f64) -> (Vec<Face>, Vec<RimSeg>) {
    let p = |k: i32, rr: f64| {
        let a = (f64::from(k) * 5.0 - 20.0 + if sign > 0.0 { 0.0 } else { 180.0 }).to_radians();
        c + {
            let (sn, cs) = alice_det_math::sin_cos64(a);
            DVec3::new(cs, sn, 0.0)
        } * rr
    };
    let (mut f, mut rim) = (Vec::new(), Vec::new());
    for k in 0..8 {
        let (a, b) = (p(k, r), p(k + 1, r));
        if sign > 0.0 {
            f.push(Face::new(c, a, b));
            rim.push(RimSeg {
                a,
                b,
                n: DVec3::Z,
                inner: c,
            });
        } else {
            let (a2, b2) = (p(k, 2.0 * r), p(k + 1, 2.0 * r));
            f.extend(quad(a, a2, b2, b));
            rim.push(RimSeg {
                a,
                b,
                n: DVec3::Z,
                inner: 0.5 * (a2 + b2),
            });
        }
    }
    (f, rim)
}

// oracle (exact distance): a convex rim of 8 straight edges turning 5 degrees each (radius 1, centre at x = -0.9 so the
// arc crosses the box at x = 0.1); every zero a record accepts lies within band + pb = m of the polygon outline, so no
// error leaf may stay at D_MAX: the build splits where a chord does not fit, it does not refuse the band
#[test]
fn a_convex_arc_rim_leaves_no_error() {
    let (f, rim) = arc_sheet(DVec3::new(-0.9, 0.125, 0.0), 1.0, 1.0);
    let mut e = Vec::new();
    errors(&build_cell(&f, &rim, LO, HI), &mut e);
    assert!(
        e.is_empty(),
        "{} error leaves: {:?}",
        e.len(),
        &e[..e.len().min(4)]
    );
}

// oracle (exact distance): the same arc seen from outside (radius 1 about x = 1.1, the sheet beyond it), a reflex rim
#[test]
fn a_reflex_arc_rim_leaves_no_error() {
    let (f, rim) = arc_sheet(DVec3::new(1.1, 0.125, 0.0), 1.0, -1.0);
    let mut e = Vec::new();
    errors(&build_cell(&f, &rim, LO, HI), &mut e);
    assert!(
        e.is_empty(),
        "{} error leaves: {:?}",
        e.len(),
        &e[..e.len().min(4)]
    );
}
