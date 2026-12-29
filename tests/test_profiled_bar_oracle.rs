//! `SdfNode::ProfiledBar`: a bar whose radius passes through four values, with a bow and a flattening.
//!
//! oracle (f64, written out here, never the crate's own function):
//! - `t = foot((p − a)·(b − a)/|b − a|²)`, `r(t)` the quintic through `r0..r3` at 0, 1/3, 2/3, 1 that
//!   is flat at both ends, `B(t) = 16 t²(1 − t)²`, value
//!   `y (sqrt(|q − h n|² + (h − w B)²/s²) − r)`, `y = min(s, 1)/sqrt(1 + M²)`,
//!   `M = max (|r'| + |w B'|)/L`
//! - the foot comes to rest over `e` around each end: its rate falls as `1 − u²(3 − 2u)`; `e = 0` stops dead
//! - one bar alone: the second derivative along the bar jumps at the end plane by `1/ρ + r''/L²`
//!   when the foot stops dead, and does not when it comes to rest
//!
//! Author: Moroya Sakamoto
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use alice_sdf::eval::eval;
use alice_sdf::interval::{eval_interval, eval_lipschitz, Vec3Interval};
use alice_sdf::types::{BarDivisor, ProfiledBar, ProfiledBarError, SdfNode};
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
    let c = profile(bar.radii);
    let length = f64::from((bar.b - bar.a).length());
    let w = f64::from(bar.bow) * of_bow;
    let n = 20_000;
    let mut top = 0.0_f64;
    for i in 0..n {
        let (t, u) = (f64::from(i) / f64::from(n), f64::from(i + 1) / f64::from(n));
        let slope =
            (radius(c, u) - radius(c, t)).abs() * of_radius + (w * (hump(u) - hump(t))).abs();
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
    (root - radius(profile(bar.radii), t)) * s.min(1.0) / (1.0 + steep * steep).sqrt()
}

fn sample(g: &mut Lcg, ease: f32) -> ProfiledBar {
    let a = g.place(1.0);
    let b = a + Vec3::new(g.range(0.4, 1.5), g.range(-1.0, 1.0), g.range(-1.0, 1.0));
    let across = (b - a).cross(g.place(1.0) + Vec3::splat(1.5)).normalize();
    let bar = ProfiledBar {
        a,
        b,
        radii: [
            g.range(0.1, 0.4),
            g.range(0.1, 0.5),
            g.range(0.1, 0.5),
            g.range(0.1, 0.4),
        ],
        bow: g.range(-0.15, 0.15),
        across,
        flatten: g.range(0.5, 1.6),
        ease,
        shortest: 1e-3,
        divisor: BarDivisor::Full,
    };
    // four radii above 0 may still dip below it between them
    let least = (0..=200)
        .map(|i| radius(profile(bar.radii), f64::from(i) / 200.0))
        .fold(f64::MAX, f64::min);
    if least < 0.02 {
        sample(g, ease)
    } else {
        bar
    }
}

fn node(bar: &ProfiledBar) -> SdfNode {
    SdfNode::profiled_bar(bar.clone()).expect("a bar in range")
}

#[test]
fn value_is_the_closed_form_in_every_zone() {
    let mut g = Lcg(11);
    for ease in [0.0_f32, 0.12] {
        // before the first end, its easing, the middle, the second end's easing, beyond
        let mut seen = [0_usize; 5];
        for _ in 0..60 {
            let bar = sample(&mut g, ease);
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
                assert!(
                    (got - want).abs() < 4e-6,
                    "ease {ease} zone {zone}: {got} vs {want}"
                );
            }
        }
        assert!(seen.iter().all(|&n| n > 300), "places per zone {seen:?}");
    }
}

#[test]
fn skin_passes_through_the_four_radii() {
    let radii = [0.30_f32, 0.42, 0.25, 0.18];
    let bar = ProfiledBar {
        a: Vec3::ZERO,
        b: Vec3::new(3.0, 0.0, 0.0),
        radii,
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
    let bowed = node(&ProfiledBar {
        bow: 0.1,
        ..bar.clone()
    });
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
    let mut bar = ProfiledBar {
        a: Vec3::ZERO,
        b: Vec3::new(2.0, 0.0, 0.0),
        radii: [0.40, 0.46, 0.38, 0.30],
        bow: 0.0,
        across: Vec3::Y,
        flatten: 1.0,
        ease: 0.0,
        shortest: 1e-3,
        divisor: BarDivisor::Full,
    };
    let c = profile(bar.radii);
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
            ..short.clone()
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
        let bar = sample(&mut g, if i % 2 == 0 { 0.0 } else { 0.3 });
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
        ..fine.clone()
    });
    let p = fine.a + Vec3::new(0.0, 2.0, 0.0);
    assert!((eval(&ball, p) - (2.0 - fine.radii[0])).abs() < 1e-6);
    // an axis just shorter than `shortest` is the ball, a longer one is not
    let near = |length: f32| {
        node(&ProfiledBar {
            b: fine.a + Vec3::new(length, 0.0, 0.0),
            shortest: 0.01,
            bow: 0.0,
            flatten: 1.0,
            radii: [0.2, 0.2, 0.2, 0.3],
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
            radii: dips,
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
            radii: [0.1, -0.4, 0.1, 0.1],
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
