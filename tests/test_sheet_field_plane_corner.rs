//! The rim distance `d_b` at outline corners: outside a convex corner it is the Euclidean distance to the corner line
//! (the rounded offset), so the accepted band `d_b <= band(h)` reaches the same distance past a corner as past a
//! straight rim; at a reflex corner (a min of rim planes) the band is the union of the moved planes, which already is
//! the Euclidean offset.
//!
//! Oracles are independent of the crate: the distance from a point to the corner line (the z axis) and to the outline
//! written as two rays, and the distance to a polytope of three tilted planes by enumerating its active sets, computed
//! here from the geometry of the fixture.
//!
//! Readers of `d_b`: `grep -rn '\.d_b(' src/` gives 3 call sites outside its definition (`PlaneRecord::accepts`, and
//! the decoder's checks `plane_file::same_records` and the round-trip census); all call the one method.

use alice_sdf::sheet_field::plane_cell::{
    band, Combine, Plane, PlaneRecord, RimPlane, RimSide, RIM_PAIR_SIN_MIN,
};
use glam::DVec3;

/// `sin` from the crate's deterministic math (platform libm is not bit-exact across targets).
fn sin(t: f64) -> f64 {
    alice_det_math::sin_cos64(t).0
}

/// `cos` from the crate's deterministic math.
fn cos(t: f64) -> f64 {
    alice_det_math::sin_cos64(t).1
}

/// The sheet z = 0 (normal +z) bounded by two rim lines through the origin, along `u0 = +x` and along `u1` at
/// `theta` degrees from it; the sheet is the wedge between them (inside angle `theta`). Below 180 degrees the corner
/// is convex (`max` of the rim planes), above it reflex (`min`).
fn corner(theta_deg: f64) -> (PlaneRecord, DVec3, DVec3) {
    corner_rad(theta_deg.to_radians())
}

/// [`corner`] with the inside angle in radians.
fn corner_rad(t: f64) -> (PlaneRecord, DVec3, DVec3) {
    let theta_deg = t.to_degrees();
    let (u0, u1) = (DVec3::X, DVec3::new(cos(t), sin(t), 0.0));
    // outward normals of the two rim planes (each contains +z)
    let n0 = DVec3::new(0.0, -1.0, 0.0);
    let n1 = DVec3::new(-sin(t), cos(t), 0.0);
    let cb = if theta_deg < 180.0 {
        Combine::Max2
    } else {
        Combine::Min2
    };
    let rec = PlaneRecord {
        planes: vec![Plane {
            n: DVec3::Z,
            d: 0.0,
        }],
        combine: Combine::One,
        rims: vec![
            RimPlane {
                plane: Plane { n: n0, d: 0.0 },
                surface: 0,
            },
            RimPlane {
                plane: Plane { n: n1, d: 0.0 },
                surface: 0,
            },
        ],
        rim_combine: vec![RimSide::Planes(cb)],
    };
    (rec, u0, u1)
}

/// Distance in the plane z = 0 from `p` to the ray from the origin along unit `u`.
fn to_ray(p: DVec3, u: DVec3) -> f64 {
    let q = DVec3::new(p.x, p.y, 0.0);
    let s = q.dot(u).max(0.0);
    (q - u * s).length()
}

/// Whether `p` (projected to z = 0) lies in the wedge of inside angle `theta` from +x (counterclockwise).
fn in_wedge(p: DVec3, theta_deg: f64) -> bool {
    let a = alice_det_math::atan2_64(p.y, p.x).rem_euclid(std::f64::consts::TAU);
    a <= theta_deg.to_radians()
}

/// The in-plane distance from `p` to the sheet (the wedge), from the two boundary rays: 0 inside.
fn to_sheet(p: DVec3, theta_deg: f64, u0: DVec3, u1: DVec3) -> f64 {
    if in_wedge(p, theta_deg) {
        0.0
    } else {
        to_ray(p, u0).min(to_ray(p, u1))
    }
}

/// Points on a polar grid around the corner, at several heights off the sheet.
fn grid(r_max: f64) -> Vec<DVec3> {
    let mut out = Vec::new();
    for i in 1..=40 {
        let r = r_max * f64::from(i) / 40.0;
        for k in 0..360 {
            let a = f64::from(k).to_radians() + 0.0013;
            for z in [0.0, 0.3, -0.7] {
                out.push(DVec3::new(r * cos(a), r * sin(a), z));
            }
        }
    }
    out
}

/// Outside a convex corner d_b is the distance to the corner line (the z axis here), whatever the height off the sheet;
/// past one straight rim it is the distance to that rim plane. Both are the in-plane distance to the sheet.
#[test]
fn d_b_outside_a_convex_corner_is_the_distance_to_the_corner_line() {
    let mut compared = 0;
    let mut at_corner = 0;
    for theta in [15.0, 60.0, 90.0, 135.0, 170.0] {
        let (rec, u0, u1) = corner(theta);
        for p in grid(0.01) {
            if in_wedge(p, theta) {
                continue;
            }
            let want = to_sheet(p, theta, u0, u1);
            let got = rec.d_b(p);
            assert!(
                (got - want).abs() <= 1e-15 + 1e-12 * want,
                "{theta} deg at {p}: d_b {got:e}, distance to the sheet {want:e}"
            );
            compared += 1;
            // the corner zone: the nearest point of the sheet is the corner
            let q = DVec3::new(p.x, p.y, 0.0);
            at_corner += usize::from((want - q.length()).abs() <= 1e-15);
        }
    }
    assert!(compared > 10_000, "{compared} points compared");
    assert!(at_corner > 1_000, "{at_corner} points in a corner zone");
}

/// The accepted band reaches `band(h)` past a convex corner, not `band(h) / sin(theta / 2)`: a crossing just past the
/// band from the corner, but within the band of both rim planes, is refused; one just inside it is accepted.
#[test]
fn the_band_past_a_convex_corner_is_round() {
    let h = 0.25;
    let w = band(h);
    let tau = 1.0;
    for theta in [15.0, 60.0, 90.0, 135.0] {
        let (rec, _, _) = corner(theta);
        // the exterior bisector of the corner
        let b = -DVec3::new(
            cos((theta / 2.0f64).to_radians()),
            sin((theta / 2.0f64).to_radians()),
            0.0,
        );
        let past = b * (w * 1.01);
        let within = b * (w * 0.99);
        let p0 = rec.rims[0].plane.eval(past);
        let p1 = rec.rims[1].plane.eval(past);
        assert!(
            p0.max(p1) < w,
            "{theta} deg: the point is within the band of each rim plane"
        );
        assert!(
            !rec.accepts(past, tau, h),
            "{theta} deg: accepted {:e} past the corner",
            w * 1.01
        );
        assert!(
            rec.accepts(within, tau, h),
            "{theta} deg: refused {:e} past the corner",
            w * 0.99
        );
    }
}

/// No-regression for the reflex side (a `min`, unchanged by the rounding): at a reflex corner (270 degrees inside) every
/// accepted crossing is within `band(h)` of the sheet, measured on the
/// outline as two rays, and the band reaches that distance (it is not narrower than the straight rim's).
#[test]
fn the_band_past_a_reflex_corner_stays_within_the_band() {
    let h = 0.25;
    let w = band(h);
    let tau = 1.0;
    let (rec, u0, u1) = corner(270.0);
    let mut accepted = 0;
    let mut widest = 0.0f64;
    for p in grid(3.0 * w) {
        if !rec.accepts(p, tau, h) {
            continue;
        }
        accepted += 1;
        let d = to_sheet(p, 270.0, u0, u1);
        assert!(
            d <= w * (1.0 + 1e-12),
            "accepted {d:e} from the sheet at {p}, band {w:e}"
        );
        widest = widest.max(d);
    }
    assert!(accepted > 1_000, "{accepted} points accepted");
    assert!(widest >= w * 0.95, "widest accepted {widest:e}, band {w:e}");
}

/// Two rim planes within `1e-8` rad of opposite (a needle tip) or of parallel (an almost straight rim) are below
/// `RIM_PAIR_SIN_MIN`: `d_b` is the sharp `max` of the two, bit for bit. Just above it (`1e-6` rad) the corner is
/// rounded and `d_b` matches the distance to the corner line to `1e-6` relative (the plane values themselves cancel to
/// about `eps / theta` there).
#[test]
fn near_parallel_and_near_opposite_rim_planes() {
    const { assert!(1e-8 < RIM_PAIR_SIN_MIN && 1e-6 > RIM_PAIR_SIN_MIN) };
    let pi = std::f64::consts::PI;
    let mut sharp = 0;
    let mut round = 0;
    for (t, rounded) in [
        (1e-8, false),
        (pi - 1e-8, false),
        (1e-6, true),
        (pi - 1e-6, true),
    ] {
        let (rec, u0, u1) = corner_rad(t);
        // on the exterior bisector, past the corner
        let b = -DVec3::new(cos(t / 2.0), sin(t / 2.0), 0.0);
        for r in [1e-4, 3e-3, 0.2] {
            let p = b * r + DVec3::new(0.0, 0.0, 0.4);
            let got = rec.d_b(p);
            let mx = rec.rims[0].plane.eval(p).max(rec.rims[1].plane.eval(p));
            if rounded {
                let want = to_ray(p, u0).min(to_ray(p, u1));
                assert!(
                    (got - want).abs() <= 1e-6 * want,
                    "{t} rad at {r}: d_b {got:e}, want {want:e}"
                );
                // the tip is far from both planes' values; the almost straight rim differs from them by ~1e-13
                if t < 1.0 {
                    assert!(got > 2.0 * mx, "{t} rad at {r}: not rounded");
                }
                round += 1;
            } else {
                assert_eq!(
                    got.to_bits(),
                    mx.to_bits(),
                    "{t} rad at {r}: d_b {got:e}, max {mx:e}"
                );
                sharp += 1;
            }
        }
    }
    assert_eq!((sharp, round), (6, 6));
}

/// The distance from `x` to `{x : n_k . x <= d_k for all k}`, by its active sets: the projection on each subset of
/// planes (one, two, three), kept when it is in the polytope, the nearest of those.
fn to_polytope(x: DVec3, pl: &[(DVec3, f64)]) -> f64 {
    let ok = |y: DVec3| pl.iter().all(|(n, d)| n.dot(y) - d <= 1e-12);
    if ok(x) {
        return 0.0;
    }
    let mut best = f64::INFINITY;
    let mut try_point = |y: DVec3| {
        if ok(y) {
            best = best.min((y - x).length());
        }
    };
    for (n, d) in pl {
        try_point(x - *n * (n.dot(x) - d));
    }
    for i in 0..pl.len() {
        for j in i + 1..pl.len() {
            let ((a, da), (b, db)) = (pl[i], pl[j]);
            // x - (la a + lb b) on both planes: [[1, c], [c, 1]] (la, lb) = (pa, pb)
            let c = a.dot(b);
            let (pa, pb) = (a.dot(x) - da, b.dot(x) - db);
            let det = 1.0 - c * c;
            if det.abs() < 1e-12 {
                continue;
            }
            let la = (pa - c * pb) / det;
            let lb = (pb - c * pa) / det;
            try_point(x - a * la - b * lb);
        }
    }
    // the vertex of all three
    let ((a, da), (b, db), (c, dc)) = (pl[0], pl[1], pl[2]);
    let det = a.dot(b.cross(c));
    if det.abs() > 1e-12 {
        try_point((b.cross(c) * da + c.cross(a) * db + a.cross(b) * dc) / det);
    }
    best
}

/// Three rim planes tilted off the surface normal (so a third plane can be active at the nearest point): `d_b` of
/// their `max` is never more than the distance to the polytope they bound (a lower bound, sound for the walk), and it
/// equals it where the nearest point has one or two active planes.
#[test]
fn a_tilted_three_plane_corner_gives_a_lower_bound() {
    let nn = |v: DVec3| v.normalize();
    let pl = [
        (nn(DVec3::new(0.0, -1.0, 0.35)), 0.0),
        (nn(DVec3::new(-0.8, 0.6, -0.3)), 0.0),
        (nn(DVec3::new(0.9, 0.5, 0.25)), 0.01),
    ];
    let rec = PlaneRecord {
        planes: vec![Plane {
            n: DVec3::Z,
            d: 0.0,
        }],
        combine: Combine::One,
        rims: pl
            .iter()
            .map(|(n, d)| RimPlane {
                plane: Plane { n: *n, d: *d },
                surface: 0,
            })
            .collect(),
        rim_combine: vec![RimSide::Planes(Combine::Max3)],
    };
    let (mut outside, mut lower, mut equal) = (0, 0, 0);
    for p in grid(0.05) {
        let want = to_polytope(p, &pl);
        if want == 0.0 {
            continue;
        }
        outside += 1;
        let got = rec.d_b(p);
        assert!(
            got <= want * (1.0 + 1e-9) + 1e-15,
            "at {p}: d_b {got:e} over the distance {want:e}"
        );
        if (got - want).abs() <= 1e-9 * want {
            equal += 1;
        } else {
            lower += 1;
        }
    }
    assert!(
        outside > 10_000 && equal > 1_000,
        "{outside} outside, {equal} equal, {lower} lower"
    );
}
