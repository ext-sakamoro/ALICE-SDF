//! `eval_interval` on `SdfNode::ProjectiveTransform`: the box has to be moved by the matrix.
//!
//! The node's value at `p` is `child(q) · min(|1/w|, bound)` with `(q, 1)·w = M⁻¹ (p, 1)`. An
//! enclosure over a box therefore needs the box's image under `M⁻¹`, not the box itself.
//!
//! oracle:
//! - the law written out here in f64, over a sphere and a box whose distances are closed forms
//!   (never the crate's evaluator), sampled inside each box: the interval contains every value
//! - the crate's own `eval` at the same places: the interval contains it to the bit
//! - a pure shift of space: the interval of the matrix node is that of a sphere moved by hand,
//!   `[dist(c, box) − r, far(c, box) − r]`, so an enclosure that is merely huge fails
//! - `w = 0` inside the box: the value has no bound, the interval is the whole line
//!
//! Author: Moroya Sakamoto
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use alice_sdf::eval::eval;
use alice_sdf::interval::{eval_interval, Vec3Interval};
use alice_sdf::types::SdfNode;
use glam::Vec3;

const R: f64 = 0.6;
const HALF: [f64; 3] = [0.5, 0.35, 0.7];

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
}

/// Column-major inverse matrices: shift, stretch (up to 1.4), mirror and shear with a shift, and two
/// with a true perspective row.
const CASES: [(&str, [f32; 16], f32); 5] = [
    (
        "shift",
        [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.5, -0.75, 0.5, 1.0,
        ],
        1.0,
    ),
    (
        "stretch",
        [
            1.4, 0.0, 0.0, 0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        1.4,
    ),
    (
        "mirror, shear and shift",
        [
            -0.8, 0.3, 0.0, 0.0, 0.4, 0.9, -0.2, 0.0, 0.1, 0.0, 1.2, 0.0, -0.6, 0.4, 0.9, 1.0,
        ],
        1.3,
    ),
    (
        "perspective",
        [
            0.9, 0.1, -0.2, 0.07, 0.15, 1.1, 0.05, -0.04, -0.1, 0.2, 0.8, 0.06, 0.3, -0.1, 0.2, 1.3,
        ],
        0.77,
    ),
    (
        "perspective, w negative",
        [
            0.9, 0.0, 0.1, -0.05, 0.0, 1.0, 0.0, 0.06, 0.2, 0.0, 0.8, 0.03, 0.4, 0.2, -0.3, -1.7,
        ],
        5.0,
    ),
];

fn square(x: f64) -> f64 {
    x * x
}

/// A child's closed form in f64.
type Law = fn([f64; 3]) -> f64;

fn sphere_law(q: [f64; 3]) -> f64 {
    (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt() - R
}

fn box_law(q: [f64; 3]) -> f64 {
    let d: Vec<f64> = (0..3).map(|i| q[i].abs() - HALF[i]).collect();
    let out = d.iter().map(|v| square(v.max(0.0))).sum::<f64>().sqrt();
    out + d[0].max(d[1]).max(d[2]).min(0.0)
}

/// The node's law in f64.
fn law(m: &[f32; 16], bound: f32, child: Law, p: Vec3) -> f64 {
    let p = [f64::from(p.x), f64::from(p.y), f64::from(p.z), 1.0];
    let row = |r: usize| (0..4).map(|c| f64::from(m[4 * c + r]) * p[c]).sum::<f64>();
    let w = row(3);
    child([row(0) / w, row(1) / w, row(2) / w]) * (1.0 / w).abs().min(f64::from(bound))
}

fn children() -> [(&'static str, SdfNode, Law); 2] {
    [
        ("sphere", SdfNode::sphere(0.6), sphere_law),
        ("box", SdfNode::box3d(1.0, 0.7, 1.4), box_law),
    ]
}

/// The closed forms against values of the crate (`box3d` takes full sizes), so that a wrong closed
/// form is not read as a wrong interval.
#[test]
fn closed_forms_describe_the_children() {
    for (name, node, f) in children() {
        for p in [
            Vec3::new(1.3, 0.2, -0.4),
            Vec3::new(0.1, 0.05, 0.2),
            Vec3::new(-0.9, 1.1, 1.4),
        ] {
            let want = f([f64::from(p.x), f64::from(p.y), f64::from(p.z)]);
            assert!(
                (f64::from(eval(&node, p)) - want).abs() < 1e-6,
                "{name} {p:?}"
            );
        }
    }
}

#[test]
fn interval_contains_every_value_in_the_box() {
    let mut g = Lcg(20_261_229);
    let (mut compared, mut finite) = (0usize, 0usize);
    let mut outside: Vec<String> = Vec::new();
    for (mname, m, bound) in CASES {
        for (cname, child, f) in children() {
            let node = child.projective_transform(m, bound);
            for _ in 0..200 {
                let c = Vec3::new(g.range(-2.5, 2.5), g.range(-2.5, 2.5), g.range(-2.5, 2.5));
                let h = Vec3::splat(g.range(0.01, 0.5));
                let iv = eval_interval(&node, Vec3Interval::from_bounds(c - h, c + h));
                finite += usize::from(iv.lo.is_finite() && iv.hi.is_finite());
                for k in 0..40 {
                    // the eight corners first, then places inside
                    let t = if k < 8 {
                        Vec3::new((k & 1) as f32, ((k >> 1) & 1) as f32, ((k >> 2) & 1) as f32)
                    } else {
                        Vec3::new(g.next(), g.next(), g.next())
                    };
                    let (lo, hi) = (c - h, c + h);
                    let p = (lo + (hi - lo) * t).clamp(lo, hi);
                    let v = law(&m, bound, f, p);
                    let e = eval(&node, p);
                    // the f64 law may lie a rounding of the f32 evaluation outside
                    let slack = 2e-6 * (1.0 + v.abs());
                    if v < f64::from(iv.lo) - slack
                        || v > f64::from(iv.hi) + slack
                        || !iv.contains(e)
                    {
                        outside.push(format!(
                            "{mname} / {cname}: {v} (eval {e}) not in [{}, {}] at {p:?}",
                            iv.lo, iv.hi
                        ));
                    }
                    compared += 1;
                }
            }
        }
    }
    assert_eq!(compared, 5 * 2 * 200 * 40);
    assert_eq!(
        finite,
        5 * 2 * 200,
        "an interval without a bound proves nothing"
    );
    assert!(
        outside.is_empty(),
        "{} of {compared} values outside, first: {}",
        outside.len(),
        outside[0]
    );
}

#[test]
fn a_shift_gives_the_interval_of_the_shifted_sphere() {
    let (_, m, bound) = CASES[0];
    let node = SdfNode::sphere(0.6).projective_transform(m, bound);
    // q = p + s, so the sphere sits at −s
    let centre = [-1.5f64, 0.75, -0.5];
    let mut g = Lcg(7);
    let mut compared = 0;
    for _ in 0..400 {
        let c = Vec3::new(g.range(-3.0, 3.0), g.range(-3.0, 3.0), g.range(-3.0, 3.0));
        let h = g.range(0.01, 0.6);
        let iv = eval_interval(
            &node,
            Vec3Interval::from_bounds(c - Vec3::splat(h), c + Vec3::splat(h)),
        );
        let (mut near, mut far) = (0.0f64, 0.0f64);
        for (i, ci) in c.to_array().into_iter().enumerate() {
            let (lo, hi) = (f64::from(ci - h) - centre[i], f64::from(ci + h) - centre[i]);
            far += square(lo.abs().max(hi.abs()));
            if lo > 0.0 || hi < 0.0 {
                near += square(lo.abs().min(hi.abs()));
            }
        }
        let (lo, hi) = (near.sqrt() - R, far.sqrt() - R);
        assert!(
            (f64::from(iv.lo) - lo).abs() < 1e-4 && (f64::from(iv.hi) - hi).abs() < 1e-4,
            "[{}, {}] against [{lo}, {hi}]",
            iv.lo,
            iv.hi
        );
        compared += 1;
    }
    assert_eq!(compared, 400);
}

/// `w = x`: a box across `x = 0` has no bound, a box beside it has one.
#[test]
fn a_box_across_the_vanishing_plane_has_no_bound() {
    let m = [
        1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let node = SdfNode::sphere(0.6).projective_transform(m, 3.0);
    let across = eval_interval(
        &node,
        Vec3Interval::from_bounds(Vec3::new(-0.1, 0.2, 0.2), Vec3::new(0.2, 0.4, 0.4)),
    );
    assert!(across.lo == f32::NEG_INFINITY && across.hi == f32::INFINITY);
    let beside = eval_interval(
        &node,
        Vec3Interval::from_bounds(Vec3::new(0.5, 0.2, 0.2), Vec3::new(0.8, 0.4, 0.4)),
    );
    assert!(beside.lo.is_finite() && beside.hi.is_finite());
}

/// Degenerate input: a matrix or a bound that is not a number, and a box without an end, give an
/// interval that is ordered and contains everything; no panic.
#[test]
fn degenerate_input_gives_the_whole_line() {
    let bx = Vec3Interval::from_bounds(Vec3::splat(-0.5), Vec3::splat(0.5));
    let mut checked = 0;
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for i in 0..16 {
            let mut m = CASES[3].1;
            m[i] = bad;
            let iv = eval_interval(&SdfNode::sphere(0.6).projective_transform(m, 0.77), bx);
            assert!(
                iv.lo == f32::NEG_INFINITY && iv.hi == f32::INFINITY,
                "{bad} at {i}: [{}, {}]",
                iv.lo,
                iv.hi
            );
            checked += 1;
        }
    }
    let nan_bound = eval_interval(
        &SdfNode::sphere(0.6).projective_transform(CASES[3].1, f32::NAN),
        bx,
    );
    assert!(nan_bound.lo == f32::NEG_INFINITY && nan_bound.hi == f32::INFINITY);
    let endless =
        Vec3Interval::from_bounds(Vec3::splat(f32::NEG_INFINITY), Vec3::splat(f32::INFINITY));
    for (name, m, bound) in CASES {
        let iv = eval_interval(
            &SdfNode::sphere(0.6).projective_transform(m, bound),
            endless,
        );
        assert!(
            iv.lo <= -0.6 * bound.min(0.5) && iv.hi == f32::INFINITY,
            "{name}"
        );
        checked += 1;
    }
    assert_eq!(checked, 53);
}
