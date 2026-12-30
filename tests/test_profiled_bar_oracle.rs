//! `SdfNode::ProfiledBar`: a bar whose radius passes through four values or runs straight, with a bow and a
//! flattening.
//!
//! oracle (f64, written out here, never the crate's own function):
//! - `t = foot((p − a)·(b − a)/|b − a|²)`, `r(t)` the quintic through `r0..r3` at 0, 1/3, 2/3, 1 that
//!   is flat at both ends, `B(t) = 16 t²(1 − t)²`, value
//!   `y (sqrt(|q − h n|² + (h − w B)²/s²) − r)`, `y = min(s, 1)/sqrt(1 + M²)`,
//!   `M = max (|r'| + |w B'|)/L`
//! - the foot comes to rest over `e` around each end: its rate falls as `1 − u²(3 − 2u)`; `e = 0` stops dead
//! - one bar alone: the second derivative along the bar jumps at the end plane by `1/ρ + r''/L²`
//!   when the foot stops dead, and does not when it comes to rest
//! - straight radius: `r(t) = r0 + (r1 − r0) t`; divided by `sqrt(1 + M²)` alone the slope is at most
//!   `u = 1/min(s, 1)`, and a bar without a bow reaches `sqrt((u² + M²)/(1 + M²))/u` of that
//!
//! Author: Moroya Sakamoto
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
#![allow(
    clippy::disallowed_methods,
    reason = "test code: the platform libm serves as the independent reference"
)]

use alice_sdf::eval::eval;
use alice_sdf::interval::{eval_interval, eval_lipschitz, Vec3Interval};
use alice_sdf::raycast::{raymarch, raymarch_with_config, RaymarchConfig};
use alice_sdf::types::{BarDivisor, BarRadii, ProfiledBar, ProfiledBarError, SdfNode};
use glam::{DVec3, Vec3};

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

/// `r0, d, c, e` of `r(t) = r0 + d t²(3 − 2t) + t²(1 − t)²(c (1 − t) + e t)`
fn profile(r: [f32; 4]) -> [f64; 4] {
    let [r0, r1, r2, r3] = r.map(f64::from);
    let d = r3 - r0;
    let one = (r1 - r0 - d * 7.0 / 27.0) * 81.0 / 4.0;
    let two = (r2 - r0 - d * 20.0 / 27.0) * 81.0 / 4.0;
    [r0, d, 2.0 * one - two, 2.0 * two - one]
}

fn radius(c: [f64; 4], t: f64) -> f64 {
    let v = 1.0 - t;
    c[0] + c[1] * t * t * (3.0 - 2.0 * t) + t * t * v * v * (c[2] * v + c[3] * t)
}

/// `r(t)` of either law
fn radius_of(radii: BarRadii, t: f64) -> f64 {
    match radii {
        BarRadii::Through(r) => radius(profile(r), t),
        BarRadii::Linear([one, two]) => f64::from(one) * (1.0 - t) + f64::from(two) * t,
    }
}

fn hump(t: f64) -> f64 {
    16.0 * t * t * (1.0 - t) * (1.0 - t)
}

fn foot(raw: f64, ease: f64, length: f64) -> f64 {
    let e = ease.min(length / 2.0);
    if e <= 0.0 {
        return raw.clamp(0.0, 1.0);
    }
    let w = e / length;
    let x = raw.min(1.0 - raw);
    if x >= w / 2.0 {
        return raw;
    }
    let y = if x <= -w / 2.0 {
        0.0
    } else {
        let u = x / w + 0.5;
        w * (u * u * u * (1.0 - u / 2.0))
    };
    if raw < 0.5 {
        y
    } else {
        1.0 - y
    }
}

/// The steepest place of the radius and the bow, from 20,000 differences: an independent count.
fn steepest(bar: &ProfiledBar) -> f64 {
    steepest_of(bar, 1.0, 1.0)
}

/// The largest `(of_radius |r'| + of_bow |w B'|) / L`
fn steepest_of(bar: &ProfiledBar, of_radius: f64, of_bow: f64) -> f64 {
    let length = f64::from((bar.b - bar.a).length());
    let w = f64::from(bar.bow) * of_bow;
    let n = 20_000;
    let mut top = 0.0_f64;
    for i in 0..n {
        let (t, u) = (f64::from(i) / f64::from(n), f64::from(i + 1) / f64::from(n));
        let slope = (radius_of(bar.radii, u) - radius_of(bar.radii, t)).abs() * of_radius
            + (w * (hump(u) - hump(t))).abs();
        top = top.max(slope * f64::from(n));
    }
    top / length
}

fn law(bar: &ProfiledBar, steep: f64, p: DVec3) -> f64 {
    let (a, b) = (bar.a.as_dvec3(), bar.b.as_dvec3());
    let axis = b - a;
    let length = axis.length();
    let t = foot(
        (p - a).dot(axis) / axis.length_squared(),
        f64::from(bar.ease),
        length,
    );
    let q = p - a - axis * t;
    let n = bar.across.as_dvec3().normalize();
    let h = q.dot(n);
    let s = f64::from(bar.flatten);
    let side = h - f64::from(bar.bow) * hump(t);
    let root = ((q - n * h).length_squared() + side * side / (s * s)).sqrt();
    let stretch = (1.0 + steep * steep).sqrt();
    let divided = match bar.divisor {
        BarDivisor::Full => s.min(1.0) / stretch,
        BarDivisor::Flattening => s.min(1.0),
        BarDivisor::Profile => 1.0 / stretch,
    };
    (root - radius_of(bar.radii, t)) * divided
}

fn sample(g: &mut Lcg, ease: f32) -> ProfiledBar {
    let a = g.place(1.0);
    let b = a + Vec3::new(g.range(0.4, 1.5), g.range(-1.0, 1.0), g.range(-1.0, 1.0));
    let across = (b - a).cross(g.place(1.0) + Vec3::splat(1.5)).normalize();
    let bar = ProfiledBar {
        a,
        b,
        radii: BarRadii::Through([
            g.range(0.1, 0.4),
            g.range(0.1, 0.5),
            g.range(0.1, 0.5),
            g.range(0.1, 0.4),
        ]),
        bow: g.range(-0.15, 0.15),
        across,
        flatten: g.range(0.5, 1.6),
        ease,
        shortest: 1e-3,
        divisor: BarDivisor::Full,
    };
    // four radii above 0 may still dip below it between them
    let least = (0..=200)
        .map(|i| radius_of(bar.radii, f64::from(i) / 200.0))
        .fold(f64::MAX, f64::min);
    if least < 0.02 {
        sample(g, ease)
    } else {
        bar
    }
}

/// A bar with a straight radius; it needs an easing
fn straight(g: &mut Lcg, ease: f32) -> ProfiledBar {
    ProfiledBar {
        radii: BarRadii::Linear([g.range(0.1, 0.5), g.range(0.1, 0.5)]),
        ..sample(g, ease)
    }
}

fn node(bar: &ProfiledBar) -> SdfNode {
    SdfNode::profiled_bar(bar.clone()).expect("a bar in range")
}

#[test]
fn value_is_the_closed_form_in_every_zone() {
    let mut g = Lcg(11);
    let mut kinds = 0;
    // a straight radius has no foot that stops dead
    for (line, ease) in [(false, 0.0_f32), (false, 0.12), (true, 0.12)] {
        for divisor in [
            BarDivisor::Full,
            BarDivisor::Flattening,
            BarDivisor::Profile,
        ] {
            // before the first end, its easing, the middle, the second end's easing, beyond
            let mut seen = [0_usize; 5];
            for _ in 0..60 {
                let bar = ProfiledBar {
                    divisor,
                    ..if line {
                        straight(&mut g, ease)
                    } else {
                        sample(&mut g, ease)
                    }
                };
                let (tree, steep) = (node(&bar), steepest(&bar));
                let axis = bar.b - bar.a;
                let half = f64::from(ease / 2.0 / axis.length()).max(0.02);
                for _ in 0..400 {
                    let p = (bar.a + bar.b) / 2.0 + g.place(1.6);
                    let raw = f64::from((p - bar.a).dot(axis) / axis.length_squared());
                    let zone = usize::from(raw > -half)
                        + usize::from(raw > half)
                        + usize::from(raw > 1.0 - half)
                        + usize::from(raw > 1.0 + half);
                    seen[zone] += 1;
                    let (got, want) = (f64::from(eval(&tree, p)), law(&bar, steep, p.as_dvec3()));
                    // undivided by the flattening the value and its rounding are up to twice as large
                    assert!(
                        (got - want).abs() < 8e-6,
                        "straight {line} {divisor:?} zone {zone}: {got} vs {want}"
                    );
                }
            }
            assert!(seen.iter().all(|&n| n > 300), "places per zone {seen:?}");
            kinds += 1;
        }
    }
    assert_eq!(kinds, 9);
}

/// The values of three bars through four radii as they were before the bar could also run straight, from the
/// formula written out in single precision outside this crate
#[test]
fn bars_through_four_radii_keep_their_bits() {
    let places = [
        Vec3::new(0.2, 0.3, 0.5),
        Vec3::new(0.7, 0.1, 0.9),
        Vec3::new(1.5, 0.6, 0.4),
        Vec3::new(-0.5, -0.3, 0.1),
        Vec3::new(0.12, -0.1, 0.35),
    ];
    let kept = [
        (
            (0.0, 1.0, 0.0, BarDivisor::Full),
            [
                0x3b91_dd70_u32,
                0x3d8d_6c27,
                0x3e55_8606,
                0x3e9c_6549,
                0xbe4f_6809,
            ],
        ),
        (
            (0.1, 0.6, 0.2, BarDivisor::Full),
            [
                0x3dbf_33bd,
                0x3d19_b7d7,
                0x3df6_da6e,
                0x3e3a_cc23,
                0xbdb9_866b,
            ],
        ),
        (
            (-0.12, 1.5, 0.3, BarDivisor::Flattening),
            [
                0xbdae_d9a8,
                0x3db7_f844,
                0x3e6c_caae,
                0x3eab_9170,
                0xbe80_1898,
            ],
        ),
    ];
    for ((bow, flatten, ease, divisor), bits) in kept {
        let tree = node(&ProfiledBar {
            a: Vec3::new(0.1, -0.2, 0.3),
            b: Vec3::new(1.3, 0.4, 0.7),
            radii: BarRadii::Through([0.3, 0.42, 0.25, 0.18]),
            bow,
            across: Vec3::new(-0.4, 0.9, 0.2),
            flatten,
            ease,
            shortest: 1e-3,
            divisor,
        });
        let now = places.map(|p| eval(&tree, p).to_bits());
        assert_eq!(now, bits, "bow {bow} flatten {flatten} ease {ease}");
    }
}

/// The radius read off the skin: at rest it is the straight line's own, past the easing it is the end's
#[test]
fn a_straight_radius_is_read_back_along_the_bar() {
    let mut read = 0;
    for ends in [[0.2_f32, 0.5], [0.45, 0.1], [0.3, 0.3], [0.3, 0.0]] {
        let ease = 0.1_f32;
        let tree = node(&ProfiledBar {
            a: Vec3::ZERO,
            b: Vec3::new(2.0, 0.0, 0.0),
            radii: BarRadii::Linear(ends),
            bow: 0.0,
            across: Vec3::Y,
            flatten: 1.0,
            ease,
            shortest: 1e-3,
            divisor: BarDivisor::Full,
        });
        let [one, two] = ends;
        // half an easing beyond an end the foot has come to rest on it: there the skin is that end's ball
        let past = ease / 2.0;
        for (x, off, r) in [
            (-past, past, one),
            (0.5, 0.0, 0.75 * one + 0.25 * two),
            (1.0, 0.0, 0.5 * one + 0.5 * two),
            (1.5, 0.0, 0.25 * one + 0.75 * two),
            (2.0 + past, past, two),
        ] {
            if r <= off {
                // a tip of radius 0: the value there is the distance to it, divided
                assert!(eval(&tree, Vec3::new(x, 0.0, 0.0)) > 0.0);
                continue;
            }
            let high = (r * r - off * off).sqrt();
            let v = eval(&tree, Vec3::new(x, 0.0, high));
            assert!(v.abs() < 1e-6, "radii {ends:?} at {x}: {v}");
            read += 1;
        }
    }
    assert_eq!(read, 19);
}

#[test]
fn skin_passes_through_the_four_radii() {
    let radii = [0.30_f32, 0.42, 0.25, 0.18];
    let bar = ProfiledBar {
        a: Vec3::ZERO,
        b: Vec3::new(3.0, 0.0, 0.0),
        radii: BarRadii::Through(radii),
        bow: 0.0,
        across: Vec3::Y,
        flatten: 1.0,
        ease: 0.0,
        shortest: 1e-3,
        divisor: BarDivisor::Full,
    };
    let tree = node(&bar);
    for (x, r) in [0.0_f32, 1.0, 2.0, 3.0].into_iter().zip(radii) {
        assert!(
            eval(&tree, Vec3::new(x, 0.0, r)).abs() < 1e-6,
            "radius at {x}"
        );
    }
    let bowed = node(&ProfiledBar { bow: 0.1, ..bar });
    let middle = radius(profile(radii), 0.5) as f32;
    assert!(eval(&bowed, Vec3::new(1.5, 0.1 + middle, 0.0)).abs() < 1e-6);
    let flat = node(&ProfiledBar {
        flatten: 0.5,
        ..bar
    });
    assert!(eval(&flat, Vec3::new(0.0, 0.15, 0.0)).abs() < 1e-6);
    assert!(eval(&flat, Vec3::new(0.0, 0.0, 0.30)).abs() < 1e-6);
}

/// Second derivative along the bar just before and just past the first end plane.
fn jump(bar: &ProfiledBar, above: f32) -> f64 {
    let tree = node(bar);
    let h = 0.004_f32;
    let bend = |x: f32| {
        let v = |x: f32| f64::from(eval(&tree, Vec3::new(x, 0.0, above)));
        (v(x + h) - 2.0 * v(x) + v(x - h)) / f64::from(h * h)
    };
    bend(-1.5 * h) - bend(1.5 * h)
}

#[test]
fn curving_jumps_at_a_dead_stop_and_not_at_a_soft_one() {
    let radii = [0.40, 0.46, 0.38, 0.30];
    let mut bar = ProfiledBar {
        a: Vec3::ZERO,
        b: Vec3::new(2.0, 0.0, 0.0),
        radii: BarRadii::Through(radii),
        bow: 0.0,
        across: Vec3::Y,
        flatten: 1.0,
        ease: 0.0,
        shortest: 1e-3,
        divisor: BarDivisor::Full,
    };
    let c = profile(radii);
    let y = 1.0 / steepest(&bar).hypot(1.0);
    // past the end the value is the distance to `a` (1/ρ along the bar), before it `−r(t)`
    let derived = y * (1.0 / 0.4 + (6.0 * c[1] + 2.0 * c[2]) / 4.0);
    assert!(derived > 1.0, "the case has a jump to find: {derived}");
    let dead = jump(&bar, 0.4);
    assert!(
        (dead - derived).abs() < 0.08 * derived,
        "read {dead}, derived {derived}"
    );
    bar.ease = 0.4;
    // over three steps of 0.004 the rate moves by at most 1.5 · 0.012/0.4 = 4.5 %, the rest is f32
    let soft = jump(&bar, 0.4);
    assert!(
        soft.abs() < 0.12 * derived,
        "read {soft}, dead stop {derived}"
    );
}

/// How much of `|r1 − r0|/L` the value's rate along the bar turns by within .02 of the first end plane
///
/// Read 8 above the axis, where the distance's own curving adds 2 · .01/8 = .0025 to the rate, a sixtieth of
/// the turn looked for
fn turned(ease: f32) -> f64 {
    let bar = ProfiledBar {
        a: Vec3::ZERO,
        b: Vec3::new(2.0, 0.0, 0.0),
        radii: BarRadii::Linear([0.2, 0.5]),
        bow: 0.0,
        across: Vec3::Y,
        flatten: 1.0,
        ease,
        shortest: 1e-3,
        divisor: BarDivisor::Full,
    };
    let tree = node(&bar);
    let v = |x: f32| f64::from(eval(&tree, Vec3::new(x, 0.0, 8.0)));
    let rate = |from: f32| (v(from + 0.02) - v(from)) / 0.02;
    let whole = 0.15 / 0.15_f64.hypot(1.0);
    (rate(0.0) - rate(-0.02)).abs() / whole
}

/// A straight radius on a foot that stops dead has a corner of `atan(|r1 − r0|/L)` all round each end plane, so
/// it is refused; an easing takes the corner away, a very short one only on paper
#[test]
fn a_straight_radius_that_would_stop_dead_is_refused() {
    let fine = straight(&mut Lcg(7), 0.1);
    assert!(SdfNode::profiled_bar(fine.clone()).is_ok());
    let dead = ProfiledBar { ease: 0.0, ..fine };
    assert_eq!(
        SdfNode::profiled_bar(dead.clone()).expect_err("refused"),
        ProfiledBarError::DeadStraight
    );
    // the four radii are level at both ends and may stop dead
    let level = ProfiledBar {
        radii: BarRadii::Through([0.2, 0.3, 0.3, 0.4]),
        ..dead
    };
    assert!(SdfNode::profiled_bar(level).is_ok());
    // the foot's rate rises by at most 1.5 · .02/ease between the middles of the two stretches: .075 here
    let soft = turned(0.4);
    assert!(soft < 0.075 + 0.03, "turned by {soft} of the corner");
    // all of it but the foot's .09375 · ease on each side of the end, and the .017 of the distance's curving
    let short = turned(0.002);
    assert!(
        (0.95..1.03).contains(&short),
        "turned by {short} of the corner"
    );
    for (radii, name) in [
        ([0.3, -0.1], ProfiledBarError::NegativeRadius),
        ([-0.1, 0.3], ProfiledBarError::NegativeRadius),
        ([f32::NAN, 0.3], ProfiledBarError::NotFinite),
        ([0.3, f32::INFINITY], ProfiledBarError::NotFinite),
    ] {
        let bad = ProfiledBar {
            radii: BarRadii::Linear(radii),
            ..fine.clone()
        };
        assert_eq!(SdfNode::profiled_bar(bad).expect_err("refused"), name);
    }
    // shorter than `shortest` it is the first end's ball
    let ball = node(&ProfiledBar {
        b: fine.a,
        bow: 0.0,
        flatten: 1.0,
        radii: BarRadii::Linear([0.2, 0.4]),
        ..fine
    });
    assert!((eval(&ball, fine.a + Vec3::new(0.0, 2.0, 0.0)) - 1.8).abs() < 1e-6);
}

#[test]
fn easing_leaves_the_tip_and_the_middle_alone() {
    let mut g = Lcg(23);
    let (mut outside, mut moved) = (0, 0);
    for _ in 0..40 {
        let hard = sample(&mut g, 0.0);
        let soft = ProfiledBar {
            ease: 0.2,
            ..hard.clone()
        };
        let (h, s) = (node(&hard), node(&soft));
        let axis = hard.b - hard.a;
        for _ in 0..200 {
            let p = (hard.a + hard.b) / 2.0 + g.place(1.4);
            let along = (p - hard.a).dot(axis) / axis.length();
            let gap = along.abs().min((along - axis.length()).abs());
            if gap > 0.101 {
                outside += 1;
                assert_eq!(
                    eval(&h, p).to_bits(),
                    eval(&s, p).to_bits(),
                    "{gap} from an end"
                );
            } else if eval(&h, p).to_bits() != eval(&s, p).to_bits() {
                moved += 1;
            }
        }
    }
    assert!(
        outside > 1000 && moved > 200,
        "outside {outside}, moved {moved}"
    );
    // never more than half the bar: the two easings must not meet
    let short = sample(&mut g, 0.0);
    let half = (short.b - short.a).length() / 2.0;
    let (over, exact) = (
        node(&ProfiledBar {
            ease: 9.0,
            ..short.clone()
        }),
        node(&ProfiledBar {
            ease: half,
            ..short
        }),
    );
    for _ in 0..500 {
        let p = short.a + g.place(1.5);
        assert!((eval(&over, p) - eval(&exact, p)).abs() < 1e-6);
    }
}

#[test]
fn slope_and_boxes_hold() {
    let mut g = Lcg(5);
    let (mut steep, mut boxed) = (0.0_f64, 0);
    for i in 0..400 {
        let bar = match i % 3 {
            0 => sample(&mut g, 0.0),
            1 => sample(&mut g, 0.3),
            _ => straight(&mut g, 0.3),
        };
        let tree = node(&bar);
        assert!(eval_lipschitz(&tree) <= 1.0 + 1e-6);
        for _ in 0..20 {
            let p = bar.a.lerp(bar.b, g.range(-0.2, 1.2)) + g.place(0.6);
            let q = p + g.place(0.05);
            let far = f64::from((q - p).length());
            if far > 0.01 {
                let rise = f64::from((eval(&tree, q) - eval(&tree, p)).abs()) / far;
                steep = steep.max(rise);
                assert!(rise <= 1.0 + 1e-4, "slope {rise}");
            }
        }
        let (centre, half) = (bar.a + g.place(0.8), Vec3::splat(g.range(0.02, 0.4)));
        let span = eval_interval(
            &tree,
            Vec3Interval::from_bounds(centre - half, centre + half),
        );
        for _ in 0..100 {
            let v = eval(&tree, centre + half * g.place(1.0));
            boxed += 1;
            assert!(
                span.lo <= v && v <= span.hi,
                "{v} outside [{}, {}]",
                span.lo,
                span.hi
            );
        }
        // no wider than the slope allows: a huge span proves nothing
        assert!(span.hi - span.lo <= 2.0 * half.length() * 1.001 + 1e-5);
    }
    assert!(
        steep > 0.9 && boxed == 40_000,
        "steepest {steep}, places {boxed}"
    );
}

#[test]
fn degenerate_bars_have_a_value_or_a_name() {
    let fine = sample(&mut Lcg(3), 0.1);
    let ball = node(&ProfiledBar {
        b: fine.a,
        bow: 0.0,
        flatten: 1.0,
        ..fine
    });
    let p = fine.a + Vec3::new(0.0, 2.0, 0.0);
    assert!((eval(&ball, p) - (2.0 - fine.radii.given()[0])).abs() < 1e-6);
    // an axis just shorter than `shortest` is the ball, a longer one is not
    let near = |length: f32| {
        node(&ProfiledBar {
            b: fine.a + Vec3::new(length, 0.0, 0.0),
            shortest: 0.01,
            bow: 0.0,
            flatten: 1.0,
            radii: BarRadii::Through([0.2, 0.2, 0.2, 0.3]),
            ..fine.clone()
        })
    };
    let side = fine.a + Vec3::new(2.0, 0.0, 0.0);
    assert!((eval(&near(0.0099), side) - 1.8).abs() < 1e-6);
    assert!((eval(&near(0.0101), side) - 1.8).abs() > 0.01);
    assert!(eval(&node(&fine), fine.a).is_finite());
    let refuse = |bar: ProfiledBar| SdfNode::profiled_bar(bar).expect_err("refused");
    // every radius above 0 and the profile below it between them
    let dips = [0.4, 0.01, 0.01, 0.4];
    assert!(radius(profile(dips), 0.5) < -0.02, "the case dips");
    assert_eq!(
        refuse(ProfiledBar {
            radii: BarRadii::Through(dips),
            ..fine.clone()
        }),
        ProfiledBarError::NegativeRadius
    );
    assert_eq!(
        refuse(ProfiledBar {
            shortest: 0.0,
            ..fine.clone()
        }),
        ProfiledBarError::Shortest
    );
    for flatten in [0.0, -1.0] {
        assert_eq!(
            refuse(ProfiledBar {
                flatten,
                ..fine.clone()
            }),
            ProfiledBarError::Flatten
        );
    }
    assert_eq!(
        refuse(ProfiledBar {
            ease: -0.1,
            ..fine.clone()
        }),
        ProfiledBarError::Ease
    );
    assert_eq!(
        refuse(ProfiledBar {
            radii: BarRadii::Through([0.1, -0.4, 0.1, 0.1]),
            ..fine.clone()
        }),
        ProfiledBarError::NegativeRadius
    );
    assert_eq!(
        refuse(ProfiledBar {
            across: Vec3::ZERO,
            ..fine.clone()
        }),
        ProfiledBarError::Across
    );
    for bad in [f32::NAN, f32::INFINITY] {
        assert_eq!(
            refuse(ProfiledBar {
                bow: bad,
                ..fine.clone()
            }),
            ProfiledBarError::NotFinite
        );
    }
}

/// The size of the value's gradient at `p`, by central differences
fn slope_at(tree: &SdfNode, p: Vec3) -> f64 {
    let h = 2e-3;
    let d = |v: Vec3| f64::from(eval(tree, p + v * h) - eval(tree, p - v * h)) / f64::from(2.0 * h);
    DVec3::new(d(Vec3::X), d(Vec3::Y), d(Vec3::Z)).length()
}

/// oracle: `sqrt(1 + (max of (m |r'| + (m/s) |w B'|)/L)²)`, `m = min(s, 1)`. The bow lies in the flattened
/// direction, so its rate comes out over `s`; `m (|r'| + |w B'|)` would be too small
#[test]
fn divided_by_the_flattening_alone_it_is_steeper_and_says_so() {
    let mut g = Lcg(83);
    for bowed in [false, true] {
        let (mut above_one, mut above_shorter, mut most, mut boxed) = (0, 0, 0.0_f64, 0);
        for _ in 0..150 {
            let mut full = sample(&mut g, 0.0);
            full.flatten = g.range(0.3, 0.5);
            full.bow = if bowed { g.range(0.15, 0.3) } else { 0.0 };
            let (m, s) = (f64::from(full.flatten.min(1.0)), f64::from(full.flatten));
            let bound = steepest_of(&full, m, m / s).hypot(1.0);
            let shorter = steepest_of(&full, m, m).hypot(1.0);
            let tree = node(&ProfiledBar {
                divisor: BarDivisor::Flattening,
                ..full.clone()
            });
            let whole = node(&full);
            let said = f64::from(eval_lipschitz(&tree));
            assert!(
                said >= bound * (1.0 - 1e-6) && said <= bound * (1.0 + 1e-5),
                "said {said}, derived {bound}"
            );
            let stretch = steepest(&full).hypot(1.0);
            for _ in 0..300 {
                // beside the axis along the flattened direction, where the bow's rate counts whole
                let p = full.a.lerp(full.b, g.range(0.02, 0.98))
                    + full.across * g.range(-0.5, 0.5)
                    + g.place(0.02);
                // the same shape, its value larger by the divisor left out
                let (v, w) = (f64::from(eval(&tree, p)), f64::from(eval(&whole, p)));
                assert!((v - w * stretch).abs() < 2e-5, "{v} vs {w} x {stretch}");
                let slope = slope_at(&tree, p);
                assert!(slope <= bound + 2e-3, "slope {slope}, bound {bound}");
                above_one += usize::from(slope > 1.0 + 5e-3);
                above_shorter += usize::from(slope > shorter + 5e-3);
                most = most.max(slope / bound);
            }
            let (centre, half) = (full.a + g.place(0.8), Vec3::splat(g.range(0.02, 0.3)));
            let span = eval_interval(
                &tree,
                Vec3Interval::from_bounds(centre - half, centre + half),
            );
            for _ in 0..50 {
                let v = eval(&tree, centre + half * g.place(1.0));
                boxed += 1;
                assert!(span.lo <= v && v <= span.hi, "{v} outside its box");
            }
        }
        // the bound of 1 would be wrong for both, the shorter one with a bow; the bound is reached
        assert!(above_one > 100 && boxed == 7_500, "above 1: {above_one}");
        assert!(most > 0.98, "the bound is not approached: {most}");
        assert_eq!(
            above_shorter > 0,
            bowed,
            "above the shorter: {above_shorter}"
        );
    }
}

/// One bar whose flattened direction leans against its axis: the slope still stays under what is said
#[test]
fn a_leaning_flattened_direction_stays_under_the_bound() {
    let mut g = Lcg(89);
    let mut read = 0;
    for _ in 0..150 {
        let mut bar = sample(&mut g, 0.0);
        let along = (bar.b - bar.a).normalize();
        bar.across = (bar.across * 0.8 + along * 0.6).normalize();
        bar.bow = 0.0;
        bar.divisor = BarDivisor::Flattening;
        let tree = node(&bar);
        let said = f64::from(eval_lipschitz(&tree));
        for _ in 0..300 {
            let p = bar.a.lerp(bar.b, g.range(-0.3, 1.3)) + g.place(0.6);
            let slope = slope_at(&tree, p);
            assert!(slope <= said + 2e-3, "slope {slope}, said {said}");
            read += 1;
        }
    }
    assert_eq!(read, 45_000);
}

/// Divided by the profile alone the slope is up to `u = 1/min(s, 1)`: it is said, held, and reached
///
/// Without a bow the value's rate where the step lies in the flattened direction is `1/s` across the bar and
/// `|r'|/L` along it, so a straight radius reaches `sqrt((u² + M²)/(1 + M²))` on every bar with `s < 1`.
#[test]
fn divided_by_the_profile_alone_it_reports_the_flattening() {
    let mut g = Lcg(101);
    for bowed in [false, true] {
        let (mut above_one, mut boxed, mut thick) = (0, 0, 0);
        for i in 0..150 {
            let mut bar = straight(&mut g, 0.05);
            bar.divisor = BarDivisor::Profile;
            bar.flatten = if i % 5 == 4 {
                g.range(1.0, 1.6)
            } else {
                g.range(0.3, 0.5)
            };
            bar.bow = if bowed { g.range(0.05, 0.2) } else { 0.0 };
            let tree = node(&bar);
            let u = 1.0 / f64::from(bar.flatten.min(1.0));
            let said = f64::from(eval_lipschitz(&tree));
            assert!(
                said >= u * (1.0 - 1e-6) && said <= u * (1.0 + 1e-5),
                "said {said}, derived {u}"
            );
            let m = steepest(&bar);
            let mut most = 0.0_f64;
            for _ in 0..200 {
                // off the axis along the flattened direction, away from it by more than the step of `slope_at`
                let off = g.range(0.1, 0.6) * if g.next() < 0.5 { -1.0 } else { 1.0 };
                let p = bar.a.lerp(bar.b, g.range(0.1, 0.9)) + bar.across * (off + bar.bow);
                let slope = slope_at(&tree, p);
                assert!(slope <= said + 5e-3, "slope {slope}, said {said}");
                above_one += usize::from(slope > 1.0 + 5e-3);
                most = most.max(slope);
            }
            if !bowed && bar.flatten < 1.0 {
                let reached = ((u * u + m * m) / (1.0 + m * m)).sqrt();
                assert!(
                    (most - reached).abs() < 0.01 * reached,
                    "steepest {most}, derived {reached}"
                );
            }
            thick += usize::from(bar.flatten >= 1.0);
            let (centre, half) = (bar.a + g.place(0.8), Vec3::splat(g.range(0.02, 0.3)));
            let span = eval_interval(
                &tree,
                Vec3Interval::from_bounds(centre - half, centre + half),
            );
            for _ in 0..50 {
                let v = eval(&tree, centre + half * g.place(1.0));
                boxed += 1;
                assert!(span.lo <= v && v <= span.hi, "{v} outside its box");
            }
        }
        assert!(above_one > 10_000, "above 1: {above_one}");
        assert_eq!((boxed, thick), (7_500, 30));
    }
}

/// A ray along the flattened direction meets the skin at `s sqrt(r² − g²)` from the axis, `g` beside it
///
/// The value there is `1/s` times the distance: a march that steps by it jumps over the bar, one that divides by
/// the reported slope does not.
#[test]
fn marching_steps_by_the_reported_slope() {
    let mut g = Lcg(211);
    let (mut met, mut jumped) = (0, 0);
    for _ in 0..40 {
        let bar = ProfiledBar {
            a: Vec3::new(-1.0, 0.0, 0.0),
            b: Vec3::new(1.0, 0.0, 0.0),
            radii: BarRadii::Linear([g.range(0.15, 0.3), g.range(0.15, 0.3)]),
            bow: 0.0,
            across: Vec3::Y,
            flatten: g.range(0.25, 0.4),
            ease: 0.05,
            shortest: 1e-3,
            divisor: BarDivisor::Profile,
        };
        let tree = node(&bar);
        for _ in 0..25 {
            let x = g.range(-0.9, 0.9);
            let r = radius_of(bar.radii, f64::from(x + 1.0) / 2.0);
            let beside = f64::from(g.range(-0.6, 0.6)) * r;
            let far = f64::from(g.range(1.0, 4.0));
            let want = far - f64::from(bar.flatten) * (r * r - beside * beside).sqrt();
            let from = Vec3::new(x, far as f32, beside as f32);
            let hit = raymarch(&tree, from, Vec3::NEG_Y, 10.0).expect("the ray meets the bar");
            assert!(
                (f64::from(hit.distance) - want).abs() < 5e-4,
                "met at {}, the skin at {want}",
                hit.distance
            );
            met += 1;
            // the same march with a bound of 1
            let loose = RaymarchConfig::default();
            let there = raymarch_with_config(&tree, from, Vec3::NEG_Y, 10.0, &loose);
            jumped +=
                usize::from(there.is_none_or(|h| (f64::from(h.distance) - want).abs() > 5e-4));
        }
    }
    assert_eq!(met, 1_000);
    assert!(jumped > 500, "only {jumped} rays need the bound");
}
