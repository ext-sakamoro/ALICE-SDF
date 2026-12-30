//! Cases of three nodes that lie between the ones their own tests read: a bar without a length, a bar without a
//! bow whose foot comes to rest, a least width and a swell in one join, a turn by no angle.
//!
//! oracle (f64, written out here, never the crate's own function):
//! - a bar whose ends are one place: `y (sqrt(|q − h n|² + h²/s²) − r0)`, `q = p − a`, `h = q · n`,
//!   `y = min(s, 1)`, or 1 when the flattening isn't divided out
//! - a bar without a bow: `t = foot((p − a)·(b − a)/|b − a|²)`, `q = p − a − t (b − a)`,
//!   `y (sqrt(|q − h n|² + h²/s²) − r(t))`, `y = min(s, 1)/sqrt(1 + (max |r'|/L)²)`; `r(t)` the quintic through
//!   four radii at 0, 1/3, 2/3, 1, flat at both ends; over `e` around each end the foot's rate falls as
//!   `1 − u²(3 − 2u)`
//! - a join of two balls: `min(a, b) − k h³/6 − H · 16 u²(1 − u)² Π F`, `h = max(1 − |a − b|/k, 0)`,
//!   `u = min(|a − b|/reach, 1)`, `k = max(w F, z) + t max(1 − |w F − z|/t, 0)³/6`
//! - a turn by the angle 0 is its child, bit for bit
//!
//! Every test also reads its places with a fault put into the formula (or the node) and counts where that shows:
//! a case that couldn't tell the two apart would prove nothing.
//!
//! Author: Moroya Sakamoto
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
#![allow(
    clippy::disallowed_methods,
    reason = "test code: the platform libm serves as the independent reference"
)]

use alice_sdf::eval::eval;
use alice_sdf::operations::{Fade, FadeOf, JoinAroundData};
use alice_sdf::types::{BarDivisor, BarRadii, ProfiledBar, SdfNode, TwistStop};
use glam::{DVec3, Vec3};

/// The bounds, for places within 3 of the origin: a bar's value, a join's value
const BAR: f64 = 2e-6;
const JOIN: f64 = 1e-6;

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

/// `t²(3 − 2t)`, held at 0 and 1
fn smooth(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The quintic through the four radii: `r0 + d t²(3 − 2t) + t²(1 − t)²(c (1 − t) + e t)`
fn radius(r: [f32; 4], t: f64) -> f64 {
    let [r0, r1, r2, r3] = r.map(f64::from);
    let d = r3 - r0;
    let one = (r1 - r0 - d * 7.0 / 27.0) * 81.0 / 4.0;
    let two = (r2 - r0 - d * 20.0 / 27.0) * 81.0 / 4.0;
    let v = 1.0 - t;
    let between = (2.0 * one - two) * v + (2.0 * two - one) * t;
    r0 + d * smooth(t) + t * t * v * v * between
}

/// The place's share of the way from the first end to the second, brought to rest over `ease` around each end
fn foot(raw: f64, ease: f64, length: f64) -> f64 {
    let w = ease.min(length / 2.0) / length;
    let near = raw.min(1.0 - raw);
    if w <= 0.0 || near >= w / 2.0 {
        return raw.clamp(0.0, 1.0);
    }
    let u = (near / w + 0.5).max(0.0);
    let come = w * u * u * u * (1.0 - u / 2.0);
    if raw < 0.5 {
        come
    } else {
        1.0 - come
    }
}

/// Largest `|r'|/L` of a bar with a length, from 20,000 differences; 0 for one without
fn steepest(radii: [f32; 4], length: f64) -> f64 {
    if length == 0.0 {
        return 0.0;
    }
    let n = 20_000;
    let at = |i: i32| radius(radii, f64::from(i) / f64::from(n));
    let most = (0..n)
        .map(|i| (at(i + 1) - at(i)).abs())
        .fold(0.0, f64::max);
    most * f64::from(n) / length
}

/// A bar without a bow, with `flatten` and `ease` given apart from it so that a fault can be put in
fn bar_law(
    bar: &ProfiledBar,
    radii: [f32; 4],
    steep: f64,
    flatten: f64,
    ease: f64,
    p: Vec3,
) -> f64 {
    let (a, b) = (bar.a.as_dvec3(), bar.b.as_dvec3());
    let axis = b - a;
    let length = axis.length();
    let from = p.as_dvec3() - a;
    let t = if length > 0.0 {
        foot(from.dot(axis) / axis.length_squared(), ease, length)
    } else {
        0.0
    };
    let q = from - axis * t;
    let n = bar.across.as_dvec3().normalize();
    let h = q.dot(n);
    let far = ((q - n * h).length_squared() + (h / flatten).powi(2)).sqrt();
    let stretch = steep.hypot(1.0);
    let divided = match bar.divisor {
        BarDivisor::Full => flatten.min(1.0) / stretch,
        BarDivisor::Flattening => flatten.min(1.0),
        BarDivisor::Profile => 1.0 / stretch,
    };
    (far - radius(radii, t)) * divided
}

/// Four radii whose profile stays above 0
fn radii(g: &mut Lcg) -> [f32; 4] {
    loop {
        let r = [0; 4].map(|_| g.range(0.12, 0.45));
        if (0..=200).all(|i| radius(r, f64::from(i) / 200.0) > 0.02) {
            return r;
        }
    }
}

fn bar(g: &mut Lcg, radii: [f32; 4], b: Vec3, ease: f32, divisor: BarDivisor) -> ProfiledBar {
    ProfiledBar {
        a: Vec3::ZERO,
        b,
        radii: BarRadii::Through(radii),
        bow: 0.0,
        across: b.cross(g.place(1.0)).try_normalize().unwrap_or(Vec3::Y),
        flatten: 1.0,
        ease,
        shortest: 1e-3,
        divisor,
    }
}

const DIVISORS: [BarDivisor; 3] = [
    BarDivisor::Full,
    BarDivisor::Flattening,
    BarDivisor::Profile,
];

/// A bar whose two ends are one place is a ball of the first radius, stretched `s` times along `across`; the other
/// radii and the easing have nothing to act on. Planted: the same ball a twentieth more stretched.
#[test]
fn a_bar_without_a_length_is_a_stretched_ball() {
    let mut g = Lcg(307);
    let mut read = 0;
    for divisor in DIVISORS {
        for stretched in [false, true] {
            let mut told = 0;
            for i in 0..50 {
                let r = radii(&mut g);
                let ease = if i % 2 == 0 { 0.0 } else { 0.2 };
                let mut ball = bar(&mut g, r, Vec3::ZERO, ease, divisor);
                ball.a = g.place(1.0);
                ball.b = ball.a;
                ball.across = (g.place(1.0) + Vec3::splat(1.5)).normalize();
                if stretched {
                    ball.flatten = g.range(0.5, 1.6);
                }
                let s = f64::from(ball.flatten);
                let tree = SdfNode::profiled_bar(ball.clone()).expect("a bar in range");
                for _ in 0..200 {
                    let p = ball.a + g.place(1.2);
                    let got = f64::from(eval(&tree, p));
                    let want = bar_law(&ball, r, 0.0, s, 0.0, p);
                    assert!(
                        (got - want).abs() < BAR,
                        "{divisor:?} stretched {s} at {p}: {got} vs {want}"
                    );
                    let fault = bar_law(&ball, r, 0.0, s * 1.05, 0.0, p);
                    told += usize::from((got - fault).abs() > 10.0 * BAR);
                    read += 1;
                }
            }
            assert!(told > 8_000, "{divisor:?}: the fault shows at {told}");
        }
    }
    assert_eq!(read, 60_000);
}

/// The bow is 0 and not merely small. Planted: a foot that stops dead at the ends in place of coming to rest, and,
/// where there is no easing, the flattening a twentieth off.
#[test]
fn a_bar_without_a_bow_is_the_closed_form_in_every_zone() {
    let mut g = Lcg(311);
    let mut read = 0;
    for divisor in DIVISORS {
        for (ease, stretched) in [(0.0_f32, false), (0.0, true), (0.3, false), (0.3, true)] {
            // before the first end, its easing, the middle, the second end's easing, beyond
            let (mut seen, mut told) = ([0_usize; 5], 0);
            for _ in 0..40 {
                let r = radii(&mut g);
                let along = Vec3::new(g.range(0.6, 1.4), g.range(-0.8, 0.8), g.range(-0.8, 0.8));
                let mut straight = bar(&mut g, r, along, ease, divisor);
                straight.a = g.place(0.8);
                straight.b = straight.a + along;
                if stretched {
                    straight.flatten = g.range(0.5, 1.6);
                }
                let axis = (straight.b - straight.a).as_dvec3();
                let steep = steepest(r, axis.length());
                let (s, e) = (f64::from(straight.flatten), f64::from(ease));
                let half = (e / 2.0 / axis.length()).max(0.02);
                let tree = SdfNode::profiled_bar(straight.clone()).expect("a bar in range");
                for _ in 0..500 {
                    let p = straight.a.lerp(straight.b, 0.5) + g.place(1.3);
                    let raw =
                        (p.as_dvec3() - straight.a.as_dvec3()).dot(axis) / axis.length_squared();
                    let zone = usize::from(raw > -half)
                        + usize::from(raw > half)
                        + usize::from(raw > 1.0 - half)
                        + usize::from(raw > 1.0 + half);
                    seen[zone] += 1;
                    let got = f64::from(eval(&tree, p));
                    let want = bar_law(&straight, r, steep, s, e, p);
                    assert!(
                        (got - want).abs() < BAR,
                        "{divisor:?} ease {ease} stretched {s} zone {zone}: {got} vs {want}"
                    );
                    let fault = if ease > 0.0 {
                        bar_law(&straight, r, steep, s, 0.0, p)
                    } else {
                        bar_law(&straight, r, steep, s * 1.05, e, p)
                    };
                    told += usize::from((got - fault).abs() > 10.0 * BAR);
                    read += 1;
                }
            }
            assert!(seen.iter().all(|&n| n > 200), "places per zone {seen:?}");
            assert!(told > 1_000, "{divisor:?} ease {ease}: shows at {told}");
        }
    }
    assert_eq!(read, 240_000);
}

const LEFT: DVec3 = DVec3::new(-0.6, 0.0, 0.0);
const RIGHT: DVec3 = DVec3::new(0.6, 0.0, 0.0);
const BALL: f64 = 0.7;

/// The parameters in their stored form
fn held_and_swollen(kernel: &str, height: f32) -> JoinAroundData {
    serde_json::from_value(serde_json::json!({
        "width": 0.5,
        "kernel": kernel,
        "fade": {"of": {"Distance": {"point": [0.0, 0.3, 0.0]}}, "from": 1.1, "to": 0.3},
        "least": {"least": 0.05, "turn": 0.09},
        "swell": {"height": height, "reach": 0.6, "fades": [
            {"of": "Value", "from": 0.5, "to": 0.0},
            {"of": {"Along": {"point": [0.0, 0.0, 0.0], "direction": [0.0, 2.0, 1.0]}},
             "from": -0.7, "to": 0.4},
            {"of": {"Distance": {"point": [0.0, 0.2, 0.0]}}, "from": 1.4, "to": 0.5},
        ]},
    }))
    .expect("a join in its stored form")
}

fn faded(f: &Fade, p: DVec3, value: f64) -> f64 {
    let x = match f.of {
        FadeOf::Along { point, direction } => {
            (p - point.as_dvec3()).dot(direction.as_dvec3().normalize())
        }
        FadeOf::Distance { point } => p.distance(point.as_dvec3()),
        FadeOf::Value => value,
        _ => unreachable!("not used here"),
    };
    let (from, to) = (f64::from(f.from), f64::from(f.to));
    smooth((x - from) / (to - from))
}

/// What a place of the join is made of
struct Parts {
    /// The nearer ball
    near: f64,
    /// The width's fade
    fade: f64,
    /// The blend without the least width, with the plain larger of the two widths, and with the soft one
    bare: f64,
    plain: f64,
    blend: f64,
    swell: f64,
}

fn join_law(j: &JoinAroundData, quartic: bool, p: DVec3) -> Parts {
    let (a, b) = (p.distance(LEFT) - BALL, p.distance(RIGHT) - BALL);
    let (near, apart) = (a.min(b), (a - b).abs());
    let blend = |k: f64| {
        if k <= apart {
            return 0.0;
        }
        let h = 1.0 - apart / k;
        if quartic {
            k * h.powi(3) * (4.0 - h) / 16.0
        } else {
            k * h.powi(3) / 6.0
        }
    };
    let fade = faded(&j.fade, p, near);
    let k = f64::from(j.width) * fade;
    let least = j.least.expect("a least width");
    let (z, t) = (f64::from(least.least), f64::from(least.turn));
    let wide = k.max(z) + t * (1.0 - (k - z).abs() / t).max(0.0).powi(3) / 6.0;
    let s = j.swell.as_ref().expect("a swell");
    let u = (apart / f64::from(s.reach)).min(1.0);
    let all: f64 = s.fades.iter().map(|f| faded(f, p, near)).product();
    let swell = f64::from(s.height) * 16.0 * u * u * (1.0 - u) * (1.0 - u) * all;
    Parts {
        near,
        fade,
        bare: blend(k),
        plain: blend(k.max(z)),
        blend: blend(wide),
        swell,
    }
}

/// The least width holds the join open and the swell is taken off after it. The turn is longer than the least width,
/// so the join stays wider than that even where its fade is 0. Planted: the least width left out, the swell left out,
/// the plain larger of the two widths where the fade is 0.
#[test]
fn a_least_width_and_a_swell_work_in_one_join() {
    let mut g = Lcg(313);
    let ball = |at: DVec3| {
        let at = at.as_vec3();
        SdfNode::sphere(BALL as f32).translate(at.x, at.y, at.z)
    };
    let mut read = 0;
    for kernel in ["Cubic", "Quartic"] {
        for height in [0.0_f32, 0.08] {
            let join = held_and_swollen(kernel, height);
            let tree = ball(LEFT)
                .join_around(ball(RIGHT), join.clone())
                .expect("a join in range");
            let (mut no_least, mut no_swell, mut both, mut at_rest) = (0, 0, 0, 0);
            for i in 0..40_000 {
                let p = g.place(1.0);
                // half of them close to the crease, where a narrow join is
                let p = if i % 2 == 0 {
                    Vec3::new(p.x * 0.1, p.y, p.z)
                } else {
                    p
                };
                let law = join_law(&join, kernel == "Quartic", p.as_dvec3());
                let got = f64::from(eval(&tree, p));
                let want = law.near - law.blend - law.swell;
                assert!(
                    (got - want).abs() < JOIN,
                    "{kernel} height {height} at {p}: {got} vs {want}"
                );
                let least = (got - (law.near - law.bare - law.swell)).abs() > 10.0 * JOIN;
                let swollen = (got - (law.near - law.blend)).abs() > 10.0 * JOIN;
                let plain = (got - (law.near - law.plain - law.swell)).abs() > 10.0 * JOIN;
                no_least += usize::from(least);
                no_swell += usize::from(swollen);
                both += usize::from(least && swollen);
                at_rest += usize::from(law.fade == 0.0 && plain);
                read += 1;
            }
            assert!(no_least > 2_000, "{kernel}: the least width at {no_least}");
            assert!(at_rest > 200, "{kernel}: wider than the least at {at_rest}");
            if height > 0.0 {
                assert!(
                    no_swell > 2_000 && both > 500,
                    "{kernel}: the swell at {no_swell}, both at {both}"
                );
            } else {
                assert_eq!(no_swell, 0, "{kernel}: no height, no swell");
            }
        }
    }
    assert_eq!(read, 160_000);
}

/// No angle, of either sign, with an easing: the child's own bits everywhere. Planted: a turn by a thousandth.
#[test]
fn a_turn_by_no_angle_that_comes_to_rest_is_its_child() {
    let mut g = Lcg(317);
    let block = || SdfNode::box3d(1.0, 2.8, 0.6);
    let mut read = 0;
    for (length, ease) in [(1.1_f32, 1.0_f32), (1.6, 1.0), (1.1, 0.3)] {
        let turned = |angle: f32| {
            let stop = TwistStop {
                angle,
                start: -0.6,
                length,
                ease,
            };
            block().twist_stop(stop).expect("a turn in range")
        };
        let (child, still, fault) = (block(), [0.0, -0.0].map(&turned), turned(1e-3));
        let (mut resting, mut told) = (0, 0);
        for _ in 0..8_000 {
            let p = g.place(1.8);
            let want = eval(&child, p);
            for (turn, sign) in still.iter().zip(["0", "-0"]) {
                assert_eq!(eval(turn, p).to_bits(), want.to_bits(), "{sign} at {p}");
                read += 1;
            }
            let t = p.y + 0.6;
            resting += usize::from(t.abs() < ease / 2.0 || (t - length).abs() < ease / 2.0);
            told += usize::from((eval(&fault, p) - want).abs() > 1e-5);
        }
        assert!(resting > 1_000, "places in the easing {resting}");
        assert!(told > 1_000, "the fault shows at {told}");
    }
    assert_eq!(read, 48_000);
}
