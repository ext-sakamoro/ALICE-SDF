//! `SdfNode::JoinAround`: a smooth union whose width fades with the place, with a swell beside the crease.
//!
//! oracle (f64, written out here, never the crate's own function), over two balls:
//! - `k = width · F(|p − c|)`, deficit `k h³/6` (cubic) or `k h³(4 − h)/16` (quartic), `h = 1 − |a − b|/k`
//! - swell `H · 16 u²(1 − u)² · Π F`, `u = |a − b|/reach`
//! - slope: `max(La, Lb) + c · width · 1.5/|to − from| + H (3.0793 (La + Lb)/reach + Σ 1.5/|to − from|)`
//!
//! Author: Moroya Sakamoto
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use alice_sdf::eval::eval;
use alice_sdf::interval::{eval_interval, eval_lipschitz, Vec3Interval};
use alice_sdf::operations::{
    Fade, FadeError, FadeOf, JoinAroundData, JoinAroundError, SmoothKernel, Swell,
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

fn plain(kernel: SmoothKernel) -> JoinAroundData {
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
fn slope_and_boxes_hold() {
    let mut g = Lcg(47);
    for (kernel, c) in [
        (SmoothKernel::Cubic, 1.0 / 6.0),
        (SmoothKernel::Quartic, 3.0 / 16.0),
    ] {
        for join in [plain(kernel), swollen(kernel)] {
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
    for kernel in [SmoothKernel::Circular, SmoothKernel::Sigmoid] {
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
    let tree = SdfTree::new(node(&swollen(SmoothKernel::Cubic)));
    let text = to_json_string(&tree).expect("written");
    let back = from_json_string(&text).expect("read");
    let mut g = Lcg(53);
    for _ in 0..500 {
        let p = g.place(1.0);
        assert_eq!(eval(&tree.root, p).to_bits(), eval(&back.root, p).to_bits());
    }
    let broken = text.replace("\"width\": 0.5", "\"width\": -0.5");
    assert_ne!(broken, text, "the width is in the text");
    let said = from_json_string(&broken).expect_err("refused").to_string();
    assert!(said.contains("width"), "{said}");
}
