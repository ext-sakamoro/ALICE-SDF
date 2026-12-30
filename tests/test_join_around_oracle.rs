//! `SdfNode::JoinAround`: a smooth union whose width fades with the place, with a swell beside the crease.
//!
//! oracle (f64, written out here, never the crate's own function), over two balls:
//! - `k = width · F(|p − c|)`, deficit `k h³/6` (cubic) or `k h³(4 − h)/16` (quartic), `h = 1 − |a − b|/k`
//! - with a least width `z`: `k' = max(k, z) + t h³/6`, `h = max(1 − |k − z|/t, 0)`, in place of `k`
//! - swell `H · 16 u²(1 − u)² · Π F`, `u = |a − b|/reach`
//! - slope: `max(La, Lb) + c · width · 1.5/|to − from| + H (3.0793 (La + Lb)/reach + Σ 1.5/|to − from|)`
//!
//! Author: Moroya Sakamoto
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
#![allow(
    clippy::disallowed_methods,
    reason = "test code: the platform libm serves as the independent reference"
)]

use alice_sdf::eval::eval;
use alice_sdf::interval::{eval_interval, eval_lipschitz, Vec3Interval};
use alice_sdf::operations::{
    Fade, FadeError, FadeOf, JoinAroundData, JoinAroundError, LeastWidth, SmoothKernel, Swell,
};
use alice_sdf::types::SdfNode;
use glam::{DVec3, Vec3};

const LEFT: DVec3 = DVec3::new(-0.6, 0.0, 0.0);
const RIGHT: DVec3 = DVec3::new(0.6, 0.0, 0.0);
const RADIUS: f64 = 0.7;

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

fn ball(at: DVec3) -> SdfNode {
    let at = at.as_vec3();
    SdfNode::sphere(RADIUS as f32).translate(at.x, at.y, at.z)
}

const fn plain(kernel: SmoothKernel) -> JoinAroundData {
    JoinAroundData {
        width: 0.5,
        kernel,
        fade: Fade {
            of: FadeOf::Distance {
                point: Vec3::new(0.0, 0.3, 0.0),
            },
            from: 1.1,
            to: 0.3,
        },
        least: None,
        swell: None,
    }
}

/// A swell on one side, close to the skin, near a point: every kind of fade
fn swollen(kernel: SmoothKernel) -> JoinAroundData {
    JoinAroundData {
        swell: Some(Swell {
            height: 0.08,
            reach: 0.6,
            fades: vec![
                Fade {
                    of: FadeOf::Value,
                    from: 0.5,
                    to: 0.0,
                },
                Fade {
                    of: FadeOf::Along {
                        point: Vec3::ZERO,
                        direction: Vec3::new(0.0, 2.0, 1.0),
                    },
                    from: -0.2,
                    to: 0.5,
                },
                Fade {
                    of: FadeOf::Aside {
                        point: Vec3::ZERO,
                        direction: Vec3::Z,
                    },
                    from: 0.9,
                    to: 0.4,
                },
            ],
        }),
        ..plain(kernel)
    }
}

/// The width falls from .5 to .1 and no further
fn held(kernel: SmoothKernel) -> JoinAroundData {
    JoinAroundData {
        least: Some(LeastWidth {
            least: 0.1,
            turn: 0.08,
        }),
        ..plain(kernel)
    }
}

/// The soft larger of `k` and the least width
fn widened(k: f64, l: LeastWidth) -> f64 {
    let (z, t) = (f64::from(l.least), f64::from(l.turn));
    let h = if t > 0.0 {
        (1.0 - (k - z).abs() / t).max(0.0)
    } else {
        0.0
    };
    k.max(z) + t * h.powi(3) / 6.0
}

fn node(join: &JoinAroundData) -> SdfNode {
    ball(LEFT)
        .join_around(ball(RIGHT), join.clone())
        .expect("a join in range")
}

/// A fade read in f64: `t²(3 − 2t)` of how far `x` has come from `from` to `to`
fn fade(f: &Fade, p: DVec3, value: f64) -> f64 {
    let along =
        |point: Vec3, direction: Vec3| (p - point.as_dvec3()).dot(direction.as_dvec3().normalize());
    let x = match f.of {
        FadeOf::Along { point, direction } => along(point, direction),
        FadeOf::Aside { point, direction } => along(point, direction).abs(),
        FadeOf::Distance { point } => p.distance(point.as_dvec3()),
        FadeOf::Value => value,
        FadeOf::LineDepth { .. } | FadeOf::LineHeight { .. } => unreachable!("not used here"),
    };
    let (from, to) = (f64::from(f.from), f64::from(f.to));
    let t = ((x - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `(value, blend, swell)`
fn law(j: &JoinAroundData, p: DVec3) -> (f64, f64, f64) {
    let (a, b) = (p.distance(LEFT) - RADIUS, p.distance(RIGHT) - RADIUS);
    let (near, x) = (a.min(b), (a - b).abs());
    let k = f64::from(j.width) * fade(&j.fade, p, near);
    let k = j.least.map_or(k, |l| widened(k, l));
    let h = if k > 0.0 { (1.0 - x / k).max(0.0) } else { 0.0 };
    let blend = match j.kernel {
        SmoothKernel::Cubic => k * h.powi(3) / 6.0,
        SmoothKernel::Quartic => k * h.powi(3) * (4.0 - h) / 16.0,
        other => panic!("no law for {other:?}"),
    };
    let swell = j.swell.as_ref().map_or(0.0, |s| {
        let u = (x / f64::from(s.reach)).min(1.0);
        let all: f64 = s.fades.iter().map(|f| fade(f, p, near)).product();
        f64::from(s.height) * 16.0 * u * u * (1.0 - u) * (1.0 - u) * all
    });
    (near - blend - swell, blend, swell)
}

#[test]
fn value_is_the_closed_form() {
    let mut g = Lcg(41);
    for kernel in [SmoothKernel::Cubic, SmoothKernel::Quartic] {
        for join in [plain(kernel), swollen(kernel)] {
            let tree = node(&join);
            // nothing, the blend alone, the swell alone, both
            let mut seen = [0_usize; 4];
            for _ in 0..20_000 {
                let p = g.place(1.0);
                let (want, blend, swell) = law(&join, p.as_dvec3());
                seen[usize::from(blend > 1e-4) + 2 * usize::from(swell > 1e-4)] += 1;
                let got = f64::from(eval(&tree, p));
                assert!(
                    (got - want).abs() < 1e-6,
                    "{kernel:?} at {p}: {got} vs {want}"
                );
            }
            let need = if join.swell.is_some() { 4 } else { 2 };
            assert!(seen[..need].iter().all(|&n| n > 200), "places {seen:?}");
        }
    }
}

#[test]
fn no_width_and_no_height_are_the_plain_union() {
    let mut g = Lcg(43);
    let mut none = swollen(SmoothKernel::Cubic);
    none.width = 0.0;
    none.swell.as_mut().expect("a swell").height = 0.0;
    let (tree, union) = (node(&none), ball(LEFT).union(ball(RIGHT)));
    // beyond the fade's end the full join is the plain union too
    let (full, mut beyond) = (node(&plain(SmoothKernel::Cubic)), 0);
    for _ in 0..4000 {
        let p = g.place(1.5);
        assert_eq!(eval(&tree, p).to_bits(), eval(&union, p).to_bits());
        if p.distance(Vec3::new(0.0, 0.3, 0.0)) > 1.101 {
            beyond += 1;
            assert_eq!(eval(&full, p).to_bits(), eval(&union, p).to_bits());
        }
    }
    assert!(beyond > 500, "places beyond the fade {beyond}");
}

#[test]
fn a_least_width_holds_the_join_open() {
    let mut g = Lcg(59);
    for kernel in [SmoothKernel::Cubic, SmoothKernel::Quartic] {
        // the fading width above the least one, at once in place of softly, and never above it
        let mut hard = held(kernel);
        hard.least.as_mut().expect("a least width").turn = 0.0;
        let mut under = held(kernel);
        under.width = 0.05;
        // a turn above the least width: with the fade at 0 the join is still a little wider than it
        let mut wide = held(kernel);
        wide.least = Some(LeastWidth {
            least: 0.05,
            turn: 0.1,
        });
        for (name, join, need) in [
            ("soft", held(kernel), [true; 3]),
            ("hard", hard, [true, false, true]),
            ("under", under, [false, true, true]),
            ("wide", wide, [true, true, false]),
        ] {
            let l = join.least.expect("a least width");
            let tree = node(&join);
            // joined places where the fading width is far above the least one, near it, far below it
            let (mut seen, mut closed) = ([0_usize; 3], 0);
            for _ in 0..60_000 {
                let p = g.place(1.0);
                // half of them close to the crease, where a narrow join is
                let p = if g.next() < 0.5 {
                    Vec3::new(p.x * 0.08, p.y, p.z)
                } else {
                    p
                };
                let (want, blend, _) = law(&join, p.as_dvec3());
                let k = f64::from(join.width) * fade(&join.fade, p.as_dvec3(), 0.0);
                let above = k - f64::from(l.least);
                let zone = if above >= f64::from(l.turn) {
                    0
                } else if above > -f64::from(l.turn) {
                    1
                } else {
                    2
                };
                seen[zone] += usize::from(blend > 1e-4);
                closed += usize::from(blend > 1e-4 && k == 0.0);
                let got = f64::from(eval(&tree, p));
                assert!(
                    (got - want).abs() < 1e-6,
                    "{kernel:?} {name} at {p}: {got} vs {want}"
                );
            }
            for (zone, (&n, &due)) in seen.iter().zip(&need).enumerate() {
                assert!(!due || n > 1000, "{name}: zone {zone}, places {seen:?}");
            }
            assert!(
                closed > 1000,
                "{name}: joined where the fade is 0: {closed}"
            );
        }
    }
}

/// Two half spaces in one place, the width falling along their common normal: the steepest a join can be
#[test]
fn the_slope_comes_near_its_bound_and_not_above() {
    for (kernel, c) in [
        (SmoothKernel::Cubic, 1.0 / 6.0),
        (SmoothKernel::Quartic, 3.0 / 16.0),
    ] {
        // the least width far below the middle of the fade, and just at it, where the weight changes
        for (least, share) in [(0.1, 0.9), (0.24, 0.5)] {
            let join = JoinAroundData {
                fade: Fade {
                    of: FadeOf::Along {
                        point: Vec3::ZERO,
                        direction: Vec3::Y,
                    },
                    from: 0.2,
                    to: -0.2,
                },
                least: Some(LeastWidth { least, turn: 0.08 }),
                ..plain(kernel)
            };
            let half = || SdfNode::plane(Vec3::Y, 0.0);
            let tree = half().join_around(half(), join).expect("a join in range");
            // c · width · 1.5 / stretch
            let term = c * 0.5 * 1.5 / 0.4;
            let said = f64::from(eval_lipschitz(&tree));
            assert!((said - 1.0 - term).abs() < 1e-5, "said {said}, term {term}");
            let (mut steepest, step) = (0.0_f64, 0.002_f32);
            for i in -200..=200 {
                let y = i as f32 * 0.001;
                let at = |y| f64::from(eval(&tree, Vec3::new(0.3, y, 0.1)));
                steepest = steepest.max((at(y + step) - at(y - step)) / f64::from(2.0 * step));
            }
            let reached = (steepest - 1.0) / term;
            println!("{kernel:?}, least width {least}: {reached} of the width's term");
            assert!(
                reached > share && reached < 1.0 + 1e-3,
                "{kernel:?}, least width {least}: {reached}"
            );
        }
    }
}

/// Two balls in one place with the least width above the width: the value is `r − R − least/6` everywhere
#[test]
fn a_box_reads_the_depth_of_the_least_width() {
    let mut join = held(SmoothKernel::Cubic);
    join.width = 0.05;
    join.least.as_mut().expect("a least width").least = 0.5;
    let tree = ball(LEFT)
        .join_around(ball(LEFT), join)
        .expect("a join in range");
    let mut g = Lcg(61);
    for _ in 0..500 {
        let (centre, half) = (g.place(0.9), Vec3::splat(0.002));
        let span = eval_interval(
            &tree,
            Vec3Interval::from_bounds(centre - half, centre + half),
        );
        let want = centre.as_dvec3().distance(LEFT) - RADIUS - 0.5 / 6.0;
        let v = eval(&tree, centre);
        assert!((f64::from(v) - want).abs() < 1e-6, "{v} vs {want}");
        assert!(
            span.lo <= v && v <= span.hi,
            "{v} outside [{}, {}]",
            span.lo,
            span.hi
        );
    }
}

#[test]
fn slope_and_boxes_hold() {
    let mut g = Lcg(47);
    for (kernel, c) in [
        (SmoothKernel::Cubic, 1.0 / 6.0),
        (SmoothKernel::Quartic, 3.0 / 16.0),
    ] {
        // a least width adds nothing to the slope
        for join in [plain(kernel), swollen(kernel), held(kernel)] {
            let tree = node(&join);
            let mut bound = 1.0 + c * 0.5 * 1.5 / 0.8;
            if join.swell.is_some() {
                bound += 0.08 * (3.0793 * 2.0 / 0.6 + 1.5 / 0.5 + 1.5 / 0.7 + 1.5 / 0.5);
            }
            let said = f64::from(eval_lipschitz(&tree));
            assert!(
                said >= bound * (1.0 - 1e-6) && said <= bound * (1.0 + 1e-5),
                "said {said}, derived {bound}"
            );
            let (mut steepest, mut widest) = (0.0_f64, 0.0_f32);
            for _ in 0..20_000 {
                let p = g.place(1.0);
                let q = p + g.place(0.01);
                let far = f64::from((q - p).length());
                if far > 0.003 {
                    let rise = f64::from((eval(&tree, q) - eval(&tree, p)).abs()) / far;
                    steepest = steepest.max(rise);
                    assert!(rise <= bound + 1e-3, "slope {rise}, bound {bound}");
                }
            }
            assert!(
                steepest > 1.0,
                "the join is steeper than its balls: {steepest}"
            );
            for _ in 0..300 {
                let (centre, half) = (g.place(0.9), Vec3::splat(g.range(0.002, 0.3)));
                let span = eval_interval(
                    &tree,
                    Vec3Interval::from_bounds(centre - half, centre + half),
                );
                for _ in 0..100 {
                    let v = eval(&tree, centre + half * g.place(1.0));
                    assert!(
                        span.lo <= v && v <= span.hi,
                        "{v} outside [{}, {}]",
                        span.lo,
                        span.hi
                    );
                }
                widest = widest.max(span.hi - span.lo);
            }
            // two balls over a box of half-size 0.3 span under 1.1, the join adds at most 0.2
            assert!(widest.is_finite() && widest < 1.3, "widest {widest}");
        }
    }
}

#[test]
fn what_has_no_bound_is_refused_by_name() {
    let refuse = |join: JoinAroundData| {
        ball(LEFT)
            .join_around(ball(RIGHT), join)
            .expect_err("refused")
    };
    let with = |f: &dyn Fn(&mut JoinAroundData)| {
        let mut j = swollen(SmoothKernel::Cubic);
        f(&mut j);
        refuse(j)
    };
    for width in [-0.1, f32::NAN, f32::INFINITY] {
        assert_eq!(with(&|j| j.width = width), JoinAroundError::Width);
    }
    for (least, turn) in [
        (0.0, 0.1),
        (-0.1, 0.1),
        (f32::NAN, 0.1),
        (f32::INFINITY, 0.1),
        (0.1, -0.1),
        (0.1, f32::NAN),
        (0.1, f32::INFINITY),
        (0.1, 1e-40),
    ] {
        assert_eq!(
            with(&|j| j.least = Some(LeastWidth { least, turn })),
            JoinAroundError::LeastWidth
        );
    }
    // each number is finite, the width they give is not
    let huge = LeastWidth {
        least: 3e38,
        turn: 3e38,
    };
    assert_eq!(
        with(&|j| (j.width, j.least) = (3e38, Some(huge))),
        JoinAroundError::LeastWidth
    );
    for kernel in [
        SmoothKernel::Circular,
        SmoothKernel::Sigmoid,
        SmoothKernel::QuadraticSoftFifth,
    ] {
        assert_eq!(with(&|j| j.kernel = kernel), JoinAroundError::Kernel);
    }
    for reach in [0.0, -0.5, f32::NAN] {
        assert_eq!(
            with(&|j| j.swell.as_mut().expect("a swell").reach = reach),
            JoinAroundError::Swell
        );
    }
    assert_eq!(
        with(&|j| j.fade.of = FadeOf::Value),
        JoinAroundError::WidthReadsValue
    );
    assert_eq!(
        with(&|j| j.fade.to = j.fade.from),
        JoinAroundError::Fade(FadeError::Stretch)
    );
    assert_eq!(
        with(&|j| {
            let f = j.fade;
            j.swell.as_mut().expect("a swell").fades = vec![f; 9];
        }),
        JoinAroundError::Fade(FadeError::TooMany)
    );
}

#[test]
fn a_stored_join_is_read_back_and_checked_again() {
    use alice_sdf::io::{from_json_string, to_json_string};
    use alice_sdf::types::SdfTree;
    let mut join = swollen(SmoothKernel::Cubic);
    join.least = held(SmoothKernel::Cubic).least;
    let tree = SdfTree::new(node(&join));
    let text = to_json_string(&tree).expect("written");
    let back = from_json_string(&text).expect("read");
    let mut g = Lcg(53);
    for _ in 0..500 {
        let p = g.place(1.0);
        assert_eq!(eval(&tree.root, p).to_bits(), eval(&back.root, p).to_bits());
    }
    // The stored text with one number of it turned negative. The number is written the way the file writes an
    // `f32`, so 0.08 is looked for as 0.07999999821186066
    let negated = |name: &str, value: f32| {
        let stored = serde_json::Value::from(f64::from(value));
        let broken = text.replace(
            &format!("\"{name}\": {stored}"),
            &format!("\"{name}\": -{stored}"),
        );
        assert_ne!(broken, text, "the {name} is in the text");
        broken
    };
    let broken = negated("width", join.width);
    let said = from_json_string(&broken).expect_err("refused").to_string();
    assert!(said.contains("width"), "{said}");
    let broken = negated("turn", join.least.expect("a least width").turn);
    let said = from_json_string(&broken).expect_err("refused").to_string();
    assert!(said.contains("least width"), "{said}");
}
