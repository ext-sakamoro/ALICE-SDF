//! `SdfNode::TwistStop`: a turn about Y that reaches `angle` over `length` and then stays.
//!
//! oracle (f64, written out here, never the crate's own function):
//! - `θ(y) = angle · F(y − start)/length`, `F(t) = t` inside, 0 before, `length` beyond; over `ease`,
//!   centred on each end, the rate falls as `1 − u²(3 − 2u)` and `F` is its integral
//! - value `child(turn(p, θ))` over a box whose distance is a closed form
//! - the skin's slope across the stop's plane: a corner of `ρ |angle|/length` times the child's
//!   sideways slope when the turn stops dead, none when it comes to rest
//! - largest stretch of a turn by `κ = ρ |angle|/length`: `κ/2 + sqrt(1 + κ²/4)`
//!
//! Author: Moroya Sakamoto
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
#![allow(
    clippy::disallowed_methods,
    reason = "test code: the platform libm serves as the independent reference"
)]

use alice_sdf::eval::eval;
use alice_sdf::interval::{eval_interval, eval_lipschitz, Vec3Interval};
use alice_sdf::types::{SdfNode, TwistStop, TwistStopError};
use glam::{DVec3, Vec3};

const HALF: DVec3 = DVec3::new(0.5, 1.4, 0.3);

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next()
    }
    fn place(&mut self, r: f32) -> Vec3 {
        Vec3::new(self.range(-r, r), self.range(-r, r), self.range(-r, r))
    }
}

fn block() -> SdfNode {
    SdfNode::box3d(
        2.0 * HALF.x as f32,
        2.0 * HALF.y as f32,
        2.0 * HALF.z as f32,
    )
}

fn block_distance(p: DVec3) -> f64 {
    let q = p.abs() - HALF;
    q.max(DVec3::ZERO).length() + q.max_element().min(0.0)
}

/// How far the turn has come at `t` past its start.
fn reached(t: f64, length: f64, ease: f64) -> f64 {
    let e = ease.min(length);
    if e <= 0.0 {
        return t.clamp(0.0, length);
    }
    let side = t.min(length - t);
    let y = if side >= e / 2.0 {
        return t;
    } else if side <= -e / 2.0 {
        0.0
    } else {
        let u = side / e + 0.5;
        e * (u * u * u * (1.0 - u / 2.0))
    };
    if t < length / 2.0 {
        y
    } else {
        length - y
    }
}

fn law(stop: &TwistStop, p: DVec3) -> f64 {
    let (start, length) = (f64::from(stop.start), f64::from(stop.length));
    let turn = f64::from(stop.angle) * reached(p.y - start, length, f64::from(stop.ease)) / length;
    let (s, c) = turn.sin_cos();
    block_distance(DVec3::new(c * p.x - s * p.z, p.y, s * p.x + c * p.z))
}

fn node(stop: TwistStop) -> SdfNode {
    block().twist_stop(stop).expect("a turn in range")
}

const STOP: TwistStop = TwistStop {
    angle: 0.9,
    start: -0.7,
    length: 1.1,
    ease: 0.0,
};

#[test]
fn value_is_the_closed_form_in_every_zone() {
    let mut g = Lcg(7);
    for ease in [0.0_f32, 0.3] {
        for angle in [0.9_f32, -1.7] {
            let stop = TwistStop {
                angle,
                ease,
                ..STOP
            };
            let tree = node(stop);
            let mut seen = [0_usize; 5];
            for _ in 0..12_000 {
                let p = g.place(1.8);
                let t = p.y - stop.start;
                let half = (ease / 2.0).max(0.05);
                let zone = usize::from(t > -half)
                    + usize::from(t > half)
                    + usize::from(t > stop.length - half)
                    + usize::from(t > stop.length + half);
                seen[zone] += 1;
                let (got, want) = (f64::from(eval(&tree, p)), law(&stop, p.as_dvec3()));
                assert!((got - want).abs() < 3e-6, "zone {zone}: {got} vs {want}");
            }
            assert!(seen.iter().all(|&n| n > 250), "places per zone {seen:?}");
        }
    }
}

#[test]
fn past_the_ends_it_is_a_plain_rotation_and_no_angle_is_the_child() {
    let mut g = Lcg(19);
    let tree = node(TwistStop { ease: 0.2, ..STOP });
    let still = node(TwistStop { angle: 0.0, ..STOP });
    let (mut before, mut beyond) = (0, 0);
    for _ in 0..4000 {
        let p = g.place(2.0);
        assert_eq!(eval(&still, p).to_bits(), eval(&block(), p).to_bits());
        if p.y < STOP.start - 0.101 {
            before += 1;
            assert_eq!(eval(&tree, p).to_bits(), eval(&block(), p).to_bits());
        } else if p.y > STOP.start + STOP.length + 0.101 {
            beyond += 1;
            let (s, c) = f64::from(STOP.angle).sin_cos();
            let q = p.as_dvec3();
            let want = block_distance(DVec3::new(c * q.x - s * q.z, q.y, s * q.x + c * q.z));
            assert!((f64::from(eval(&tree, p)) - want).abs() < 2e-6);
        }
    }
    assert!(
        before > 500 && beyond > 500,
        "before {before}, beyond {beyond}"
    );
}

/// Change of the slope along Y across the plane where the turn stops, at a place on a flat side.
fn corner(ease: f32) -> f64 {
    let tree = node(TwistStop { ease, ..STOP });
    let (y, h) = (STOP.start + STOP.length, 0.01_f32);
    // on the turned block's wide side, 0.35 from the axis along it
    let (s, c) = STOP.angle.sin_cos();
    let (x, z) = (c * 0.35 + s * 0.3, -s * 0.35 + c * 0.3);
    let v = |y: f32| f64::from(eval(&tree, Vec3::new(x, y, z)));
    ((v(y + 2.0 * h) - v(y + h)) - (v(y - h) - v(y - 2.0 * h))) / f64::from(h)
}

#[test]
fn a_dead_stop_has_a_corner_and_a_soft_one_has_none() {
    // sideways slope there: the value moves 0.35 per radian
    let derived = 0.35 * f64::from(STOP.angle) / f64::from(STOP.length);
    let dead = corner(0.0).abs();
    assert!(
        (dead - derived).abs() < 0.05 * derived,
        "read {dead}, derived {derived}"
    );
    // the rate moves by at most 1.5 · 0.03/0.4 of itself between the two readings
    let soft = corner(0.4).abs();
    assert!(soft < 0.15 * derived, "read {soft}, dead stop {derived}");
}

#[test]
fn slope_and_boxes_hold() {
    let mut g = Lcg(31);
    // the farthest place of the block from the axis Y
    let reach = HALF.x.hypot(HALF.z);
    let mut steep = 0.0_f64;
    for i in 0..60 {
        let stop = TwistStop {
            angle: g.range(-2.5, 2.5),
            start: g.range(-1.0, 0.0),
            length: g.range(0.4, 1.5),
            ease: if i % 2 == 0 { 0.0 } else { 0.2 },
        };
        let tree = node(stop);
        let shear = reach * f64::from(stop.angle.abs() / stop.length);
        let bound = shear / 2.0 + (1.0 + shear * shear / 4.0).sqrt();
        let said = f64::from(eval_lipschitz(&tree));
        assert!(
            said >= 0.9999 * bound && said < 1.3 * bound,
            "said {said}, derived {bound}"
        );
        for _ in 0..200 {
            let p = g.place(0.999) * HALF.as_vec3();
            let q = p + g.place(0.02);
            let far = f64::from((q - p).length());
            if far > 0.005 && f64::from(q.x.hypot(q.z)) < reach {
                let rise = f64::from((eval(&tree, q) - eval(&tree, p)).abs()) / far;
                steep = steep.max(rise / bound);
                assert!(rise <= bound * (1.0 + 1e-4), "slope {rise}, bound {bound}");
            }
        }
        let (centre, half) = (g.place(1.0), Vec3::splat(g.range(0.02, 0.3)));
        let span = eval_interval(
            &tree,
            Vec3Interval::from_bounds(centre - half, centre + half),
        );
        for _ in 0..200 {
            let v = eval(&tree, centre + half * g.place(1.0));
            assert!(
                span.lo <= v && v <= span.hi,
                "{v} outside [{}, {}]",
                span.lo,
                span.hi
            );
        }
        // twice what the stretch at the box's own farthest place allows
        let far = (centre.x.abs() + half.x).hypot(centre.z.abs() + half.z);
        let shear = far * stop.angle.abs() / stop.length;
        let turned = 4.0 * half.length() * (shear / 2.0 + (1.0 + shear * shear / 4.0).sqrt());
        assert!(
            span.hi - span.lo <= turned + 1e-5,
            "span {}",
            span.hi - span.lo
        );
    }
    assert!(steep > 0.5, "steepest place read {steep} of the bound");
}

#[test]
fn a_jump_is_refused_by_name() {
    let refuse = |stop: TwistStop| block().twist_stop(stop).expect_err("refused");
    for length in [0.0, -1.0] {
        assert_eq!(refuse(TwistStop { length, ..STOP }), TwistStopError::Length);
    }
    assert_eq!(
        refuse(TwistStop { ease: -0.1, ..STOP }),
        TwistStopError::Ease
    );
    for bad in [f32::NAN, f32::INFINITY] {
        assert_eq!(
            refuse(TwistStop { angle: bad, ..STOP }),
            TwistStopError::NotFinite
        );
        assert_eq!(
            refuse(TwistStop { start: bad, ..STOP }),
            TwistStopError::NotFinite
        );
    }
}
