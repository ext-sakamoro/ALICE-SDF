//! `SdfNode::RotationByHeight`: a turn about an upright axis, or a nod about a level one, whose
//! amount comes in between two heights: `place' = R(−A S((y − y0)/(y1 − y0))) (place − c) + c`,
//! `S(u) = 3u² − 2u³` held at 0 and 1, `value = child(place')`.
//!
//! oracle (f64, written out here, never the crate's own function):
//! - the value of a ball is its distance at the mapped place
//! - the map is a rotation times `I + h eᵧᵀ`, so its largest stretch is
//!   `√((T + √(T² − 4D²))/2)`, `D = 1 + p`, `T = D² + q² + 1`, `p` the part of `h` along y
//! - `p` and `q` read how far a PLACE lies from the axis. A nod carries the child forward, so a
//!   place reaches further than the child does: the reach is searched here through the map's inverse
//!
//! Author: Moroya Sakamoto
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
#![allow(
    clippy::disallowed_methods,
    reason = "test code: the platform libm serves as the independent reference"
)]
#![allow(
    clippy::approx_constant,
    reason = "the angles are rounded numbers of the scenes, not constants"
)]

use alice_sdf::eval::eval;
use alice_sdf::interval::{eval_interval, eval_lipschitz, Vec3Interval};
use alice_sdf::io::{from_json_string, to_json_string};
use alice_sdf::operations::{BlendMode, SmoothKernel};
use alice_sdf::tight_aabb::{analytic_aabb, AnalyticAabb};
use alice_sdf::types::{HeightAxis, RotationByHeight, RotationByHeightError, SdfNode, SdfTree};
use glam::{DVec3, Vec3};

const FROM: f64 = 0.0;
/// a ball that sits above the stretch and reaches into it
const BALL: (DVec3, f64) = (DVec3::new(0.0, 1.1, 0.1), 0.9);
const CENTRE: DVec3 = DVec3::new(0.0, 0.2, 0.0);

fn nod(angle: f64, to: f64) -> RotationByHeight {
    RotationByHeight {
        axis: HeightAxis::Level,
        centre: CENTRE.as_vec3(),
        angle: angle as f32,
        from: FROM as f32,
        to: to as f32,
    }
}

fn child() -> SdfNode {
    SdfNode::sphere(BALL.1 as f32).translate(BALL.0.x as f32, BALL.0.y as f32, BALL.0.z as f32)
}

fn ease(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// about the level axis x: y towards z
fn level(v: DVec3, a: f64) -> DVec3 {
    DVec3::new(
        v.x,
        v.y * a.cos() - v.z * a.sin(),
        v.y * a.sin() + v.z * a.cos(),
    )
}

/// about the upright axis y: z towards x
fn upright(v: DVec3, a: f64) -> DVec3 {
    DVec3::new(
        v.x * a.cos() + v.z * a.sin(),
        v.y,
        v.z * a.cos() - v.x * a.sin(),
    )
}

fn mapped(p: DVec3, angle: f64, to: f64, turn: fn(DVec3, f64) -> DVec3) -> DVec3 {
    let w = ease((p.y - FROM) / (to - FROM));
    turn(p - CENTRE, -angle * w) + CENTRE
}

/// the places the nod sends to `q`: every height that maps back to itself
fn sources(q: DVec3, angle: f64, to: f64) -> Vec<DVec3> {
    let at = |y: f64| level(q - CENTRE, angle * ease((y - FROM) / (to - FROM))) + CENTRE;
    let (lo, hi, n) = (-3.0, 4.0, 1400);
    let step = (hi - lo) / f64::from(n);
    let mut out = Vec::new();
    for i in 0..n {
        let (mut a, mut b) = (lo + step * f64::from(i), lo + step * f64::from(i + 1));
        let (fa, fb) = (at(a).y - a, at(b).y - b);
        if fa * fb > 0.0 {
            continue;
        }
        for _ in 0..50 {
            let m = f64::midpoint(a, b);
            if (at(m).y - m) * fa > 0.0 {
                a = m;
            } else {
                b = m;
            }
        }
        out.push(at(f64::midpoint(a, b)));
    }
    out
}

/// how far the ball's places lie from the axis in depth, inside the stretch, and the child's own
fn reaches(angle: f64, to: f64) -> (f64, f64) {
    let (mut place, mut own, mut n) = (0.0f64, 0.0f64, 0);
    for i in 0..=24 {
        for j in 0..48 {
            let t = std::f64::consts::PI * f64::from(i) / 24.0;
            let f = std::f64::consts::TAU * f64::from(j) / 48.0;
            let d = DVec3::new(t.sin() * f.cos(), t.cos(), t.sin() * f.sin());
            let q = BALL.0 + d * BALL.1;
            own = own.max((q.z - CENTRE.z).abs());
            for p in sources(q, angle, to) {
                if (FROM..=to).contains(&p.y) {
                    place = place.max((p.z - CENTRE.z).abs());
                    n += 1;
                }
            }
        }
    }
    assert!(n > 100, "{n} places inside the stretch");
    (place, own)
}

fn stretch(p: f64, q: f64) -> f64 {
    let d = 1.0 + p;
    let t = d * d + q * q + 1.0;
    f64::midpoint(t, (t * t - 4.0 * d * d).max(0.0).sqrt()).sqrt()
}

fn rate(angle: f64, to: f64) -> f64 {
    1.5 * angle.abs() / (to - FROM)
}

#[test]
fn the_value_is_the_childs_at_the_mapped_place() {
    let to = 1.05;
    let mut inside = 0;
    for (axis, angle, turn) in [
        (HeightAxis::Level, 0.5, level as fn(DVec3, f64) -> DVec3),
        (HeightAxis::Level, -0.35, level),
        (HeightAxis::Upright, 1.05, upright),
    ] {
        let law = RotationByHeight {
            axis,
            ..nod(angle, to)
        };
        let node = child().rotation_by_height(law).expect("in range");
        for i in 0..20 {
            for j in 0..20 {
                for k in 0..20 {
                    let s = |n: i32, a: f64, b: f64| a + (b - a) * (f64::from(n) + 0.37) / 20.0;
                    let p = DVec3::new(s(i, -1.5, 1.5), s(j, -0.8, 2.6), s(k, -1.5, 1.8));
                    let want = mapped(p, angle, to, turn).distance(BALL.0) - BALL.1;
                    let got = f64::from(eval(&node, p.as_vec3()));
                    assert!((got - want).abs() < 3e-6, "{got} for {want} at {p}");
                    inside += usize::from((FROM..to).contains(&p.y));
                }
            }
        }
    }
    assert!(inside > 5_000, "{inside} places inside the stretch");
}

/// The reach the slope bound reads is the place's, not the child's own
#[test]
fn the_slope_bound_reads_how_far_a_place_reaches() {
    let (angle, to) = (0.5236, 1.05);
    let (place, own) = reaches(angle, to);
    let least = |reach: f64| stretch(rate(angle, to) * reach, 0.0);
    // the plant: read from the child's own radius the bound would be too small
    assert!(
        least(place) > least(own) + 0.05,
        "the two reaches don't differ here: {place} and {own}"
    );
    let node = child()
        .rotation_by_height(nod(angle, to))
        .expect("in range");
    let bound = f64::from(eval_lipschitz(&node));
    assert!(bound >= least(place), "{bound} under {}", least(place));
}

#[test]
fn no_slope_passes_the_bound() {
    for angle in [0.5236, -0.35] {
        let to = 1.05;
        let node = child()
            .rotation_by_height(nod(angle, to))
            .expect("in range");
        let bound = f64::from(eval_lipschitz(&node));
        let value = |p: DVec3| mapped(p, angle, to, level).distance(BALL.0) - BALL.1;
        let (mut n, mut most) = (0, 0.0f64);
        for i in 0..24 {
            for j in 0..48 {
                let t = std::f64::consts::PI * (f64::from(i) + 0.5) / 24.0;
                let f = std::f64::consts::TAU * f64::from(j) / 48.0;
                let d = DVec3::new(t.sin() * f.cos(), t.cos(), t.sin() * f.sin());
                for p in sources(BALL.0 + d * BALL.1, angle, to) {
                    let e = 1e-6;
                    let g = DVec3::new(
                        value(p + DVec3::X * e) - value(p - DVec3::X * e),
                        value(p + DVec3::Y * e) - value(p - DVec3::Y * e),
                        value(p + DVec3::Z * e) - value(p - DVec3::Z * e),
                    ) / (2.0 * e);
                    most = most.max(g.length());
                    n += 1;
                }
            }
        }
        assert!(n >= 1_000, "{n} places");
        assert!(most > 1.05, "the stretch doesn't show: {most}");
        assert!(most <= bound + 1e-6, "slope {most} over the bound {bound}");
    }
}

/// A ball behind the axis and below the height the nod begins at: a nod forward lifts it into the stretch
const BEHIND: (DVec3, f64) = (DVec3::new(0.0, -0.15, -1.2), 0.3);

/// Over the ball's skin: the most places one of its points is met from, and the least determinant of the
/// map there, `1 + A'(y) (z − cz)`
fn met(ball: (DVec3, f64), angle: f64, to: f64) -> (usize, f64) {
    let (mut most, mut least, mut n) = (0, f64::INFINITY, 0);
    for i in 0..=24 {
        for j in 0..48 {
            let t = std::f64::consts::PI * f64::from(i) / 24.0;
            let f = std::f64::consts::TAU * f64::from(j) / 48.0;
            let d = DVec3::new(t.sin() * f.cos(), t.cos(), t.sin() * f.sin());
            let q = ball.0 + d * ball.1;
            let from = sources(q, angle, to);
            for (k, p) in from.iter().enumerate() {
                assert!(mapped(*p, angle, to, level).distance(q) < 1e-9, "{p}");
                assert!(from[..k].iter().all(|o| o.distance(*p) > 1e-7));
                let u = ((p.y - FROM) / (to - FROM)).clamp(0.0, 1.0);
                least =
                    least.min(1.0 + angle * 6.0 * u * (1.0 - u) / (to - FROM) * (p.z - CENTRE.z));
                n += 1;
            }
            most = most.max(from.len());
        }
    }
    assert!(n > 1_000, "{n} places");
    (most, least)
}

fn ball(b: (DVec3, f64)) -> SdfNode {
    SdfNode::sphere(b.1 as f32).translate(b.0.x as f32, b.0.y as f32, b.0.z as f32)
}

/// Two places that land on one point of the child: such a nod is refused, the same nod the other way isn't
#[test]
fn a_nod_that_meets_a_point_twice_is_refused() {
    let (mut folded, mut fine) = (0, 0);
    for i in 0..26 {
        let to = 0.7 + 0.1 * f64::from(i);
        let (most, least) = met(BEHIND, 0.875, to);
        let got = ball(BEHIND).rotation_by_height(nod(0.875, to));
        if most > 1 {
            assert!(least < 0.0, "to {to}: {most} places and {least}");
            assert!(
                matches!(got, Err(RotationByHeightError::Folds { least }) if least <= 0.0),
                "to {to}: accepted, a point is met from {most} places"
            );
            folded += 1;
        } else if to >= 2.0 {
            // the ball's box is larger than the ball, so a short stretch between the two may be refused
            assert!(got.is_ok(), "to {to}: refused with {least}");
            fine += 1;
        }
    }
    assert!(folded >= 5 && fine >= 5, "{folded} folded, {fine} fine");
    let (most, _) = met(BEHIND, -0.875, 0.7);
    assert_eq!(most, 1);
    assert!(ball(BEHIND).rotation_by_height(nod(-0.875, 0.7)).is_ok());
}

/// Nods of a head on a neck: what lies in front opens, so none of these folds, though the largest depth
/// times the largest rate passes 1 in the first
#[test]
fn a_nod_that_opens_is_accepted() {
    let (place, _) = reaches(0.5236, 1.05);
    assert!(
        rate(0.5236, 1.05) * place > 1.0,
        "the plant is gone: {place}"
    );
    let head = || SdfNode::box3d(1.4, 2.2, 1.6).translate(0.0, 1.2, 0.15);
    let turn = RotationByHeight {
        axis: HeightAxis::Upright,
        ..nod(1.0472, 1.05)
    };
    let mut n = 0;
    for (angle, to) in [(0.5236, 1.05), (0.5236, 0.7), (-0.35, 1.05), (1.5, 0.7)] {
        let (most, least) = met(BALL, angle, to);
        assert!(
            most == 1 && least > 0.0,
            "{angle} over {to}: {most} places, {least}"
        );
        let node = child().rotation_by_height(nod(angle, to));
        assert!(node.is_ok(), "{angle} over {to}: {node:?}");
        n += 1;
    }
    for angle in [0.5236, -0.35] {
        let nodded = head().rotation_by_height(nod(angle, 1.05));
        assert!(nodded.is_ok(), "{angle}: {nodded:?}");
        assert!(nodded.expect("a nod").rotation_by_height(turn).is_ok());
        n += 1;
    }
    assert!(head().rotation_by_height(turn).is_ok());
    assert_eq!(n, 6);
}

/// The nod reads the height before the turn; the turn leaves the height as it is
#[test]
fn turn_then_nod_is_one_map() {
    let (to, a, b) = (1.05, 0.9, 0.3);
    let node = child()
        .rotation_by_height(nod(b, to))
        .expect("nod")
        .rotation_by_height(RotationByHeight {
            axis: HeightAxis::Upright,
            ..nod(a, to)
        })
        .expect("turn");
    let (mut n, mut other) = (0, 0);
    for i in 0..2_000 {
        let u = |m: f64| (f64::from(i) * m).fract();
        let p = DVec3::new(
            3.0 * u(0.618_034) - 1.5,
            3.0 * u(0.754_878) - 0.6,
            3.0 * u(0.569_84) - 1.5,
        );
        let w = ease((p.y - FROM) / (to - FROM));
        let turned = upright(p - CENTRE, -a * w);
        let want = (level(turned, -b * w) + CENTRE).distance(BALL.0) - BALL.1;
        let got = f64::from(eval(&node, p.as_vec3()));
        assert!((got - want).abs() < 4e-6, "{got} for {want} at {p}");
        // the other order has to be told apart
        let swapped = upright(level(p - CENTRE, -b * w), -a * w) + CENTRE;
        other += usize::from((swapped.distance(BALL.0) - BALL.1 - want).abs() > 1e-3);
        n += 1;
    }
    assert!(n == 2_000 && other > 500, "{other} places tell the order");
}

#[test]
fn angle_zero_is_the_child_bit_for_bit() {
    let (plain, node) = (
        child(),
        child()
            .rotation_by_height(nod(0.0, 1.05))
            .expect("0 is allowed"),
    );
    for i in 0..500 {
        let p = Vec3::new(0.0, 0.01 * i as f32 - 1.0, 0.3);
        assert_eq!(eval(&plain, p).to_bits(), eval(&node, p).to_bits(), "{p}");
    }
}

#[test]
fn every_refusal_has_its_name() {
    use RotationByHeightError as E;
    let refuse = |law| child().rotation_by_height(law).expect_err("refused");
    assert!(matches!(refuse(nod(0.5, 0.0)), E::Heights { .. }));
    assert!(matches!(refuse(nod(0.5, -1.0)), E::Heights { .. }));
    assert!(matches!(refuse(nod(f64::NAN, 1.0)), E::NotFinite));
    assert!(matches!(refuse(nod(0.5, f64::INFINITY)), E::NotFinite));
    let folds = ball(BEHIND).rotation_by_height(nod(0.875, 0.7));
    assert!(matches!(folds, Err(E::Folds { .. })));
}

fn axes(to: f64) -> [RotationByHeight; 3] {
    [
        nod(0.35, to),
        nod(-0.35, to),
        RotationByHeight {
            axis: HeightAxis::Upright,
            ..nod(1.05, to)
        },
    ]
}

/// Every value read in a small box lies in the range given for it
#[test]
fn the_range_over_a_box_holds_every_value() {
    let (mut n, mut wide) = (0, 0.0f32);
    for law in axes(1.05) {
        let node = child().rotation_by_height(law).expect("in range");
        for i in 0..400 {
            let u = |m: f64| (f64::from(i) * m).fract() as f32;
            let lo = Vec3::new(
                3.0 * u(0.618_034) - 1.5,
                3.0 * u(0.754_878) - 0.8,
                3.0 * u(0.569_84) - 1.5,
            );
            let size = 0.02 + 0.3 * u(0.414_214);
            let hi = lo + Vec3::splat(size);
            let range = eval_interval(&node, Vec3Interval::from_bounds(lo, hi));
            for k in 0..27 {
                let t = Vec3::new((k % 3) as f32, (k / 3 % 3) as f32, (k / 9) as f32) * 0.5;
                let v = eval(&node, lo + (hi - lo) * t);
                assert!(range.lo <= v && v <= range.hi, "{v} at {lo} + {size}");
                n += 1;
            }
            wide = wide.max((range.hi - range.lo) / size);
        }
    }
    assert_eq!(n, 32_400);
    // the upright turn, box of size 1 at 2.5 from the axis: rate 1.5, half the angle .75, so each side
    // √2 + 2 · 2.5 · .75 = 5.2 in the plane, 1 along y: a diagonal of 7.4
    assert!(wide < 8.0, "the range is {wide} times the box");
}

/// The box holds the whole skin, found here through the map's inverse, and isn't much larger
#[test]
fn the_box_holds_the_turned_skin() {
    for angle in [0.35, -0.35] {
        let to = 1.05;
        let node = child()
            .rotation_by_height(nod(angle, to))
            .expect("in range");
        let AnalyticAabb::Bounded(found) = analytic_aabb(&node) else {
            panic!("no box");
        };
        let (lo, hi) = (found.min.as_dvec3(), found.max.as_dvec3());
        let (mut least, mut most, mut n) = (DVec3::INFINITY, DVec3::NEG_INFINITY, 0);
        for i in 0..=24 {
            for j in 0..48 {
                let t = std::f64::consts::PI * f64::from(i) / 24.0;
                let f = std::f64::consts::TAU * f64::from(j) / 48.0;
                let d = DVec3::new(t.sin() * f.cos(), t.cos(), t.sin() * f.sin());
                for p in sources(BALL.0 + d * BALL.1, angle, to) {
                    (least, most) = (least.min(p), most.max(p));
                    n += 1;
                }
            }
        }
        assert!(n >= 1_000, "{n} places");
        assert!(
            lo.cmple(least).all() && hi.cmpge(most).all(),
            "{lo} {hi} for {least} {most}"
        );
        assert!(
            (hi - lo).cmple((most - least) * 1.6).all(),
            "{lo} {hi} for {least} {most}"
        );
    }
}

/// A head put together with a smooth join, turned and then nodded: a box is known at every step
#[test]
fn a_joined_and_turned_child_has_a_box() {
    let head = child().smooth_blend(
        SdfNode::sphere(0.3).translate(0.0, 1.2, 1.0),
        0.2,
        SmoothKernel::Cubic,
        BlendMode::Union,
    );
    let node = head
        .rotation_by_height(nod(0.3, 1.05))
        .expect("nod")
        .rotation_by_height(RotationByHeight {
            axis: HeightAxis::Upright,
            ..nod(0.9, 1.05)
        })
        .expect("turn");
    let AnalyticAabb::Bounded(b) = analytic_aabb(&node) else {
        panic!("no box");
    };
    let mut solid = 0;
    for i in 0..60_000 {
        let u = |m: f64| (f64::from(i) * m).fract() as f32;
        let p = Vec3::new(u(0.618_034), u(0.754_878), u(0.569_84)) * 6.0 - Vec3::splat(2.5);
        if eval(&node, p) <= 0.0 {
            assert!(p.cmpge(b.min).all() && p.cmple(b.max).all(), "{p}");
            solid += 1;
        }
    }
    assert!(solid > 500, "{solid} places inside the solid");
}

#[test]
fn a_child_without_a_box_is_refused_by_name() {
    let endless = SdfNode::plane(Vec3::Y, 0.0);
    assert!(matches!(
        endless.rotation_by_height(nod(0.3, 1.05)),
        Err(RotationByHeightError::NoBox)
    ));
}

/// What was stored comes back with the same values, and a stored fold is refused
#[test]
fn a_stored_node_is_checked_again() {
    let node = ball(BEHIND)
        .rotation_by_height(nod(-0.875, 0.7))
        .expect("nod");
    let text = to_json_string(&SdfTree::new(node.clone())).expect("written");
    let back = from_json_string(&text).expect("read");
    let mut n = 0;
    for i in 0..500 {
        let p = Vec3::new(0.1, 0.01 * i as f32 - 1.0, -1.1);
        assert_eq!(
            eval(&node, p).to_bits(),
            eval(&back.root, p).to_bits(),
            "{p}"
        );
        n += 1;
    }
    assert_eq!(n, 500);
    let angle = "\"angle\": -0.875";
    assert_eq!(text.matches(angle).count(), 1, "{text}");
    let bent = text.replace(angle, "\"angle\": 0.875");
    let why = from_json_string(&bent).expect_err("a fold").to_string();
    assert!(why.contains("folds the child over itself"), "{why}");
}
