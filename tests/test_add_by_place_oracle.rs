//! `SdfNode::AddByPlace`: a value added to a shape where a product of fades says so.
//!
//! oracle (f64, written out here, never the crate's own function), over a ball:
//! - `d + amount · Π F`, `F = t²(3 − 2t)` of what each fade reads
//! - slope: `1 + |amount| Σ 1.5/|to − from|`
//!
//! Author: Moroya Sakamoto
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use alice_sdf::eval::eval;
use alice_sdf::interval::{eval_interval, eval_lipschitz, Vec3Interval};
use alice_sdf::operations::{AddByPlaceData, Fade, FadeError, FadeOf};
use alice_sdf::types::SdfNode;
use glam::{DVec3, Vec3};

const RADIUS: f64 = 0.8;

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

/// Taken away behind a plane and near a point, and only close to the skin
fn thin(amount: f32) -> AddByPlaceData {
    AddByPlaceData {
        amount,
        fades: vec![
            Fade {
                of: FadeOf::Along {
                    point: Vec3::new(0.0, 0.1, 0.0),
                    direction: Vec3::new(0.0, 0.0, -3.0),
                },
                from: -0.3,
                to: 0.4,
            },
            Fade {
                of: FadeOf::Distance {
                    point: Vec3::new(0.0, 0.1, 0.0),
                },
                from: 1.3,
                to: 0.5,
            },
            Fade {
                of: FadeOf::Aside {
                    point: Vec3::ZERO,
                    direction: Vec3::X,
                },
                from: 1.2,
                to: 0.3,
            },
            Fade {
                of: FadeOf::Value,
                from: 0.6,
                to: 0.1,
            },
        ],
        other: None,
    }
}

const fn ball() -> SdfNode {
    SdfNode::sphere(RADIUS as f32)
}

fn node(add: AddByPlaceData) -> SdfNode {
    ball().add_by_place(add).expect("in range")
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

#[test]
fn value_is_the_closed_form() {
    let mut g = Lcg(61);
    for amount in [0.12_f32, -0.2] {
        let add = thin(amount);
        let tree = node(add.clone());
        let mut moved = [0_usize; 2];
        for _ in 0..20_000 {
            let p = g.place(1.2);
            let d = p.as_dvec3().length() - RADIUS;
            let all: f64 = add.fades.iter().map(|f| fade(f, p.as_dvec3(), d)).product();
            moved[usize::from(all > 1e-3)] += 1;
            let (got, want) = (f64::from(eval(&tree, p)), d + f64::from(amount) * all);
            assert!((got - want).abs() < 1e-6, "{p}: {got} vs {want}");
        }
        assert!(moved.iter().all(|&n| n > 2000), "places {moved:?}");
    }
}

#[test]
fn nothing_added_is_the_child() {
    let mut g = Lcg(67);
    let empty = AddByPlaceData {
        amount: 0.3,
        fades: Vec::new(),
        other: None,
    };
    // no fade: nowhere is named, nothing is added
    for tree in [node(thin(0.0)), node(empty)] {
        for _ in 0..2000 {
            let p = g.place(1.5);
            assert_eq!(eval(&tree, p).to_bits(), eval(&ball(), p).to_bits());
        }
        assert!((eval_lipschitz(&tree) - 1.0).abs() < 1e-6);
    }
}

#[test]
fn slope_and_boxes_hold() {
    let mut g = Lcg(71);
    let tree = node(thin(-0.2));
    let bound = 1.0 + 0.2 * (1.5 / 0.7 + 1.5 / 0.8 + 1.5 / 0.9 + 1.5 / 0.5);
    let said = f64::from(eval_lipschitz(&tree));
    assert!(
        said >= bound * (1.0 - 1e-6) && said <= bound * (1.0 + 1e-5),
        "said {said}, derived {bound}"
    );
    let mut steepest = 0.0_f64;
    for _ in 0..20_000 {
        let p = g.place(1.2);
        let q = p + g.place(0.01);
        let far = f64::from((q - p).length());
        if far > 0.003 {
            let rise = f64::from((eval(&tree, q) - eval(&tree, p)).abs()) / far;
            steepest = steepest.max(rise);
            assert!(rise <= bound + 1e-3, "slope {rise}, bound {bound}");
        }
    }
    assert!(steepest > 1.2, "steeper than the ball: {steepest}");
    let mut widest = 0.0_f32;
    for _ in 0..300 {
        let (centre, half) = (g.place(1.0), Vec3::splat(g.range(0.002, 0.3)));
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
    // a ball over a box of half-size 0.3 spans under 1.1, the added value at most 0.2
    assert!(widest.is_finite() && widest < 1.3, "widest {widest}");
}

#[test]
fn what_cannot_be_read_is_refused_by_name() {
    let refuse = |add: AddByPlaceData| ball().add_by_place(add).expect_err("refused");
    let with = |f: &dyn Fn(&mut AddByPlaceData)| {
        let mut a = thin(0.1);
        f(&mut a);
        refuse(a)
    };
    for bad in [f32::NAN, f32::INFINITY] {
        assert_eq!(with(&|a| a.amount = bad), FadeError::NotFinite);
        assert_eq!(with(&|a| a.fades[1].to = bad), FadeError::NotFinite);
    }
    assert_eq!(
        with(&|a| a.fades[2].to = a.fades[2].from),
        FadeError::Stretch
    );
    assert_eq!(
        with(&|a| {
            a.fades[0].of = FadeOf::Along {
                point: Vec3::ZERO,
                direction: Vec3::ZERO,
            };
        }),
        FadeError::Direction
    );
    assert_eq!(with(&|a| a.fades = vec![a.fades[0]; 9]), FadeError::TooMany);
}
