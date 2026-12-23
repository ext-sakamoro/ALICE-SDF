//! Bezier SDF — distance to a quadratic Bezier curve with radius
//!
//! Ported from Baker's `sdBezier(pos, A, B, C, rad)` (IQ's formulation).
//! Uses an analytical cubic solver to find the closest point on the curve.
//!
//! Author: Moroya Sakamoto

use crate::compiled::real::LawMinMax;
use glam::Vec3;

/// Distance from point `pos` to a quadratic Bezier curve `A→B→C`
/// with tube `radius`.
///
/// The Bezier is defined by three control points:
/// - `a`: start point
/// - `b`: control point
/// - `c`: end point
///
/// The result is the distance to the curve minus `radius`,
/// creating a tube of the given radius around the curve.
#[inline]
pub fn sdf_bezier(pos: Vec3, a: Vec3, b: Vec3, c: Vec3, radius: f32) -> f32 {
    let ab = b - a;
    let ba2c = a - 2.0 * b + c;
    let cv = ab * 2.0;
    let dv = a - pos;

    // Degenerate case: collinear control points → capsule fallback
    let ba2c_dot = ba2c.dot(ba2c);
    if ba2c_dot < 1e-10 {
        let ac = c - a;
        let ac_dot = ac.dot(ac);
        if ac_dot < 1e-10 {
            return (pos - a).length() - radius;
        }
        let t = ((pos - a).dot(ac) / ac_dot).clamp(0.0, 1.0);
        return (pos - a - ac * t).length() - radius;
    }

    let kk = 1.0 / ba2c_dot;
    let kx = kk * ab.dot(ba2c);
    let ky = kk * (2.0f32 * ab.dot(ab) + dv.dot(ba2c)) / 3.0;
    let kz = kk * dv.dot(ab);

    let p2 = ky - kx * kx;
    let p3 = p2 * p2 * p2;
    let q2 = kx * ((2.0 * kx) * kx + -(3.0 * ky)) + kz;
    let h = 4.0f32 * p3 + (q2 * q2);

    let res = if h >= 0.0 {
        // One real root
        let h_sqrt = h.sqrt();
        let x0 = (h_sqrt - q2) * 0.5;
        let x1 = (-h_sqrt - q2) * 0.5;
        let uv_x = x0.signum() * alice_det_math::cbrt(x0.abs());
        let uv_y = x1.signum() * alice_det_math::cbrt(x1.abs());
        let t = (uv_x + uv_y - kx).clamp(0.0, 1.0);
        (dv + (cv + ba2c * t) * t).length()
    } else {
        // Three real roots — take closest
        let z = (-p2).sqrt();
        let v = alice_det_math::acos(q2 / (p2 * z * 2.0)) / 3.0;
        let m = alice_det_math::cos(v);
        let n = alice_det_math::sin(v) * 1.732_050_8;

        let t0 = ((m + m) * z + -kx).clamp(0.0, 1.0);
        let t1 = ((-n - m) * z + -kx).clamp(0.0, 1.0);

        let d0 = (dv + (cv + ba2c * t0) * t0).length();
        let d1 = (dv + (cv + ba2c * t1) * t1).length();
        d0.law_min(d1)
    };

    res - radius
}

/// Radius of a tapered Bezier tube at curve parameter `t` (`t` in `[0, 1]`).
///
/// The quadratic in `t` that passes through `(0, ra)`, `(0.5, rb)` and `(1, rc)`
/// (Lagrange form): `r(t) = ra·(1−t)(1−2t) + 4·rb·t(1−t) + rc·t(2t−1)`, so `rb` is
/// the radius at the middle of the curve parameter, not a Bezier control value.
/// A negative result (possible when `rb` is much smaller than the ends) is clamped to 0.
#[inline]
pub fn tapered_bezier_radius(t: f32, ra: f32, rb: f32, rc: f32) -> f32 {
    let s = 1.0 - t;
    let r = ra * s * (s - t) + 4.0 * rb * t * s + rc * t * (t - s);
    r.law_max(0.0)
}

/// An upper bound of [`tapered_bezier_radius`] over `t` in `[0, 1]`.
///
/// The same quadratic in Bernstein form has the control values `ra`,
/// `2·rb − (ra + rc)/2` and `rc`; the curve stays inside their range.
#[inline]
pub fn tapered_bezier_max_radius(ra: f32, rb: f32, rc: f32) -> f32 {
    let mid = 2.0 * rb - f32::midpoint(ra, rc);
    ra.law_max(rc).law_max(mid).law_max(0.0)
}

/// Box that holds a tapered Bezier tube: the box of the three control points (the
/// curve stays in their convex hull) grown by [`tapered_bezier_max_radius`].
#[inline]
pub fn tapered_bezier_aabb(a: Vec3, b: Vec3, c: Vec3, ra: f32, rb: f32, rc: f32) -> (Vec3, Vec3) {
    let r = Vec3::splat(tapered_bezier_max_radius(ra, rb, rc));
    (a.law_min(b).law_min(c) - r, a.law_max(b).law_max(c) + r)
}

/// Lipschitz bound claimed for [`sdf_tapered_bezier`]: 1 when the radius is
/// constant along the curve, otherwise none (infinite).
///
/// Constant means `ra == rb == rc` (the tube of [`sdf_bezier`]). With a varying radius the field is not continuous:
/// where the closest point of the centre line jumps (from one end to the other
/// behind a bent curve, or between the two roots of the solve) the value jumps by
/// the difference of the radii there, so no finite constant bounds its
/// difference quotients (the shared corpus measured 2.9 against an estimate of
/// 1.6 that left this out).
pub fn tapered_bezier_lipschitz(ra: f32, rb: f32, rc: f32) -> f32 {
    if ra == rb && rb == rc {
        1.0
    } else {
        f32::INFINITY
    }
}

/// Distance from `pos` to a quadratic Bezier tube `A→B→C` whose radius varies
/// along the curve.
///
/// The value is `|pos − B(t*)| − r(t*)`, with `t*` the closest-point
/// parameter of the centre line (the same cubic solve as [`sdf_bezier`]) and
/// `r` from [`tapered_bezier_radius`]. When the solve has two candidates, the
/// smaller `|pos − B(tᵢ)| − r(tᵢ)` is taken.
///
/// With `ra == rb == rc` this is the constant-radius tube of [`sdf_bezier`] (up to
/// the rounding of `r(t)`). When the radius changes fast along the curve the value
/// is only approximately a distance (the closest point of the centre line is not
/// the closest point of the tube's surface), so it is a bound only approximately,
/// and where that closest point jumps (behind a bent curve, from one end to the
/// other) the value jumps by the difference of the radii; no Lipschitz bound is
/// claimed ([`tapered_bezier_lipschitz`]). That is fine for strokes rendered by
/// thresholding on a grid; sphere tracing should use a conservative step.
///
/// Degenerate control points: collinear with `B` at the midpoint (a straight
/// segment) uses the projection onto `A→C`; `A == C` there uses `t = 0`.
#[inline]
pub fn sdf_tapered_bezier(pos: Vec3, a: Vec3, b: Vec3, c: Vec3, ra: f32, rb: f32, rc: f32) -> f32 {
    let ab = b - a;
    let ba2c = a - 2.0 * b + c;
    let cv = ab * 2.0;
    let dv = a - pos;

    let ba2c_dot = ba2c.dot(ba2c);
    if ba2c_dot < 1e-10 {
        let ac = c - a;
        let ac_dot = ac.dot(ac);
        if ac_dot < 1e-10 {
            return (pos - a).length() - tapered_bezier_radius(0.0, ra, rb, rc);
        }
        let t = ((pos - a).dot(ac) / ac_dot).clamp(0.0, 1.0);
        return (pos - a - ac * t).length() - tapered_bezier_radius(t, ra, rb, rc);
    }

    let kk = 1.0 / ba2c_dot;
    let kx = kk * ab.dot(ba2c);
    let ky = kk * (2.0f32 * ab.dot(ab) + dv.dot(ba2c)) / 3.0;
    let kz = kk * dv.dot(ab);

    let p2 = ky - kx * kx;
    let p3 = p2 * p2 * p2;
    let q2 = kx * ((2.0 * kx) * kx + -(3.0 * ky)) + kz;
    let h = 4.0f32 * p3 + (q2 * q2);

    if h >= 0.0 {
        let h_sqrt = h.sqrt();
        let x0 = (h_sqrt - q2) * 0.5;
        let x1 = (-h_sqrt - q2) * 0.5;
        let uv_x = x0.signum() * alice_det_math::cbrt(x0.abs());
        let uv_y = x1.signum() * alice_det_math::cbrt(x1.abs());
        let t = (uv_x + uv_y - kx).clamp(0.0, 1.0);
        (dv + (cv + ba2c * t) * t).length() - tapered_bezier_radius(t, ra, rb, rc)
    } else {
        let z = (-p2).sqrt();
        let v = alice_det_math::acos(q2 / (p2 * z * 2.0)) / 3.0;
        let m = alice_det_math::cos(v);
        let n = alice_det_math::sin(v) * 1.732_050_8;

        let t0 = ((m + m) * z + -kx).clamp(0.0, 1.0);
        let t1 = ((-n - m) * z + -kx).clamp(0.0, 1.0);

        let d0 = (dv + (cv + ba2c * t0) * t0).length() - tapered_bezier_radius(t0, ra, rb, rc);
        let d1 = (dv + (cv + ba2c * t1) * t1).length() - tapered_bezier_radius(t1, ra, rb, rc);
        d0.law_min(d1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bezier_on_start() {
        let a = Vec3::new(0.0, 0.0, 0.0);
        let b = Vec3::new(0.5, 1.0, 0.0);
        let c = Vec3::new(1.0, 0.0, 0.0);
        let radius = 0.1;

        // On start point, distance should be ~-radius (inside tube)
        let d = sdf_bezier(a, a, b, c, radius);
        assert!((d + radius).abs() < 0.01, "At start: {}", d);
    }

    #[test]
    fn test_bezier_on_end() {
        let a = Vec3::new(0.0, 0.0, 0.0);
        let b = Vec3::new(0.5, 1.0, 0.0);
        let c = Vec3::new(1.0, 0.0, 0.0);
        let radius = 0.1;

        // On end point, distance should be ~-radius (inside tube)
        let d = sdf_bezier(c, a, b, c, radius);
        assert!((d + radius).abs() < 0.01, "At end: {}", d);
    }

    #[test]
    fn test_bezier_far_away() {
        let a = Vec3::new(0.0, 0.0, 0.0);
        let b = Vec3::new(0.5, 1.0, 0.0);
        let c = Vec3::new(1.0, 0.0, 0.0);
        let radius = 0.1;

        // Far away point
        let d = sdf_bezier(Vec3::new(0.0, 10.0, 0.0), a, b, c, radius);
        assert!(d > 5.0, "Far away: {}", d);
    }

    #[test]
    fn test_bezier_straight_line() {
        // Collinear control points → straight line
        let a = Vec3::new(0.0, 0.0, 0.0);
        let b = Vec3::new(0.5, 0.0, 0.0);
        let c = Vec3::new(1.0, 0.0, 0.0);
        let radius = 0.2;

        // Point perpendicular to midpoint, at distance 0.5
        let d = sdf_bezier(Vec3::new(0.5, 0.5, 0.0), a, b, c, radius);
        assert!((d - 0.3).abs() < 0.05, "Perpendicular: {}", d);
    }

    // ---- tapered ----

    use crate::primitives::sdf_capsule;

    #[test]
    fn tapered_straight_equal_radii_is_a_capsule() {
        let a = Vec3::new(-0.7, 0.1, 0.0);
        let c = Vec3::new(0.9, -0.3, 0.4);
        let b = (a + c) * 0.5;
        let r = 0.15;
        for i in 0..200 {
            let f = i as f32;
            let p = Vec3::new(
                alice_det_math::sin(f * 0.37) * 1.5,
                alice_det_math::cos(f * 0.73) * 1.2,
                alice_det_math::sin(f * 1.31) * 0.9,
            );
            let d = sdf_tapered_bezier(p, a, b, c, r, r, r);
            let cap = sdf_capsule(p, a, c, r);
            assert!((d - cap).abs() < 1e-5, "p={p:?}: {d} vs capsule {cap}");
        }
    }

    #[test]
    fn tapered_equal_radii_matches_bezier() {
        let a = Vec3::new(0.0, 0.0, 0.0);
        let b = Vec3::new(0.5, 1.0, 0.2);
        let c = Vec3::new(1.0, 0.0, -0.1);
        for i in 0..200 {
            let f = i as f32;
            let p = Vec3::new(
                alice_det_math::sin(f * 0.41) * 1.5 + 0.5,
                alice_det_math::cos(f * 0.67),
                alice_det_math::sin(f * 1.13) * 0.7,
            );
            let d = sdf_tapered_bezier(p, a, b, c, 0.1, 0.1, 0.1);
            let e = sdf_bezier(p, a, b, c, 0.1);
            assert!((d - e).abs() < 1e-5, "p={p:?}: {d} vs {e}");
        }
    }

    #[test]
    fn tapered_radius_at_ends_and_middle() {
        assert_eq!(tapered_bezier_radius(0.0, 0.01, 0.2, 0.03), 0.01);
        assert!((tapered_bezier_radius(0.5, 0.01, 0.2, 0.03) - 0.2).abs() < 1e-7);
        assert!((tapered_bezier_radius(1.0, 0.01, 0.2, 0.03) - 0.03).abs() < 1e-7);
        // clamped at 0
        assert_eq!(tapered_bezier_radius(0.5, 1.0, 0.0, 1.0), 0.0);
        // the Bernstein bound covers the curve
        let m = tapered_bezier_max_radius(0.0, 1.0, 0.5);
        for i in 0..=100 {
            assert!(tapered_bezier_radius(i as f32 / 100.0, 0.0, 1.0, 0.5) <= m);
        }

        // A straight stroke along x, thin ends and a thick middle
        let a = Vec3::new(-1.0, 0.0, 0.0);
        let c = Vec3::new(1.0, 0.0, 0.0);
        let b = Vec3::ZERO;
        let (ra, rb, rc) = (0.02, 0.2, 0.05);
        // Surface points: off the axis by the radius at that parameter
        for (x, r) in [(-1.0, ra), (0.0, rb), (1.0, rc)] {
            let d = sdf_tapered_bezier(Vec3::new(x, r, 0.0), a, b, c, ra, rb, rc);
            assert!(d.abs() < 1e-5, "x={x}: {d}");
        }
        // On a curved stroke: the end points and the curve midpoint
        let b2 = Vec3::new(0.0, 1.0, 0.0);
        let mid = a * 0.25 + b2 * 0.5 + c * 0.25;
        for (p, r) in [(a, ra), (mid, rb), (c, rc)] {
            let d = sdf_tapered_bezier(p, a, b2, c, ra, rb, rc);
            assert!((d + r).abs() < 1e-4, "at {p:?}: {d} vs -{r}");
        }
    }

    #[test]
    fn tapered_sign_inside_outside() {
        let a = Vec3::new(-1.0, 0.0, 0.0);
        let b = Vec3::new(0.0, 0.8, 0.0);
        let c = Vec3::new(1.0, 0.0, 0.0);
        let (ra, rb, rc) = (0.01, 0.15, 0.01);
        let mid = a * 0.25 + b * 0.5 + c * 0.25;
        assert!(sdf_tapered_bezier(mid, a, b, c, ra, rb, rc) < 0.0);
        assert!(sdf_tapered_bezier(mid + Vec3::new(0.0, 0.1, 0.0), a, b, c, ra, rb, rc) < 0.0);
        assert!(sdf_tapered_bezier(mid + Vec3::new(0.0, 0.2, 0.0), a, b, c, ra, rb, rc) > 0.0);
        // near the thin end the same offset is outside
        assert!(sdf_tapered_bezier(a + Vec3::new(0.0, 0.05, 0.0), a, b, c, ra, rb, rc) > 0.0);
        let far = sdf_tapered_bezier(Vec3::new(0.0, 10.0, 0.0), a, b, c, ra, rb, rc);
        assert!(far > 5.0, "far: {far}");
    }
}
