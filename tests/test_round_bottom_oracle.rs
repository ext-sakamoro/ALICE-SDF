//! The round bottom of `SdfNode::JoinAround`: a join whose width closes while its two sides still cross keeps a bottom
//! of a stated radius in place of a corner.
//!
//! oracle (f64, written out here, never the crate's own function), `D = a - b`, `Q = |D|/2`, `W` the join's width
//! after fade, added length and least width, `R` the radius and `A` the half angle stated:
//! - `w0 = 4 R cos²A / sinA`, `u = W/w0` cut to 1, `f = 1 - u³ (10 - 15 u + 6 u²)`
//! - value `min(a, b) - ((1 - f) W (1 - 2Q/W)³/6 + f (g(Q) - Q))`, the swell taken off after that
//! - `g = R - sinA √(R² - Q²/cos²A) + o` up to `Q1 = .9 R cos²A`; from there the curvature falls in a straight line
//!   to 0 over `L`, and `g = Q` beyond
//! - bottom's radius between two planes that meet at `A`: `R / (1 + u² (1 - u)(10 - 15 u + 6 u²))`; at another half
//!   angle `B` with the width 0: `R (cos²A / sinA)(sinB / cos²B)`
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
    Fade, FadeOf, JoinAroundData, JoinAroundError, LeastWidth, RoundBottom, SmoothKernel, Swell,
};
use alice_sdf::types::SdfNode;
use glam::{DVec3, Vec3};

const R: f64 = 0.3;
const A: f64 = 20.0 * std::f64::consts::PI / 180.0;

struct Lcg(u64);
impl Lcg {
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        lo + (hi - lo) * (self.0 >> 40) as f64 / (1u64 << 24) as f64
    }
}

/// The width at which the join's own bottom has the radius `R`
fn turnover(r: f64, a: f64) -> f64 {
    4.0 * r * a.cos().powi(2) / a.sin()
}

/// The numbers of the arc: where it ends, how long the run to the straight side is, and what is added to all of it
struct Arc {
    r: f64,
    a: f64,
    q1: f64,
    run: f64,
    add: f64,
    slope: f64,
    bend: f64,
}

fn arc(r: f64, a: f64) -> Arc {
    let (s, c2) = (a.sin(), a.cos().powi(2));
    let q1 = 0.9 * r * c2;
    let root = (r * r - q1 * q1 / c2).sqrt();
    let slope = s * q1 / (c2 * root);
    let bend = s * r * r / (c2 * root.powi(3));
    let run = 2.0 * (1.0 - slope) / bend;
    let add = q1 + run - (r - s * root + slope * run + bend * run * run / 3.0);
    Arc {
        r,
        a,
        q1,
        run,
        add,
        slope,
        bend,
    }
}

impl Arc {
    /// `g(Q) - Q`
    fn depth(&self, q: f64) -> f64 {
        let (s, c2) = (self.a.sin(), self.a.cos().powi(2));
        let on = |q: f64| self.r - s * (self.r * self.r - q * q / c2).sqrt();
        if q <= self.q1 {
            on(q) + self.add - q
        } else if q < self.q1 + self.run {
            let x = q - self.q1;
            on(self.q1) + self.add + self.slope * x + self.bend * x * x / 2.0
                - self.bend * x.powi(3) / (6.0 * self.run)
                - q
        } else {
            0.0
        }
    }
}

/// How far the value lies under the smaller of the two, `x = |a - b|`
fn depth(w: f64, x: f64, r: f64, a: f64) -> f64 {
    let q = x / 2.0;
    let u = (w / turnover(r, a)).min(1.0);
    let f = 1.0 - u.powi(3) * (10.0 - 15.0 * u + 6.0 * u * u);
    let cubic = if w > 0.0 {
        w * (1.0 - x / w).max(0.0).powi(3) / 6.0
    } else {
        0.0
    };
    (1.0 - f) * cubic + f * arc(r, a).depth(q)
}

/// The same width everywhere: the fade is 1 within 50 of the middle
const fn even(width: f32) -> JoinAroundData {
    JoinAroundData {
        width,
        extra: 0.0,
        kernel: SmoothKernel::Cubic,
        fade: Fade {
            of: FadeOf::Distance { point: Vec3::ZERO },
            from: 100.0,
            to: 50.0,
        },
        least: None,
        round: None,
        swell: None,
    }
}

fn with(join: JoinAroundData, r: f64, a: f64) -> JoinAroundData {
    JoinAroundData {
        round: Some(RoundBottom {
            radius: r as f32,
            half_angle: a as f32,
        }),
        ..join
    }
}

/// Two half spaces with a gap between them that opens upwards, either side at the half angle `b` from its middle
fn gap(b: f64, join: JoinAroundData) -> SdfNode {
    let side = |s: f64| SdfNode::plane(Vec3::new((s * b.cos()) as f32, b.sin() as f32, 0.0), 0.0);
    side(1.0)
        .join_around(side(-1.0), join)
        .expect("a join in range")
}

/// The bottom's radius in a gap of the half angle `b`, from the value at the middle and a stride to either side:
/// there `value = y sinb - G(x cosb)`, and the skin `y = G / sinb` has the radius `sinb / (G'' cos²b)`
fn bottom(tree: &SdfNode, b: f64, stride: f64) -> f64 {
    let at = |x: f64| f64::from(eval(tree, Vec3::new(x as f32, 0.05, 0.0)));
    let second = (2.0 * at(0.0) - at(stride) - at(-stride)) / (stride * stride);
    b.sin() / second
}

/// At the stated half angle the radius is the formula's at every width, `R` where the join is closed and where it is
/// as wide as the turnover, .67 `R` between. Without the part a closed join leaves the corner
#[test]
fn the_bottom_has_the_radius_of_the_formula_at_every_width() {
    for u in [0.0, 0.25, 0.48, 0.75, 1.0] {
        let tree = gap(A, with(even((u * turnover(R, A)) as f32), R, A));
        let want = R / (1.0 + u * u * (1.0 - u) * (10.0 - 15.0 * u + 6.0 * u * u));
        let got = bottom(&tree, A, 0.01);
        assert!((got / want - 1.0).abs() < 0.015, "{u}: {got} for {want}");
    }
    // a corner looks tighter the closer it is read, a round bottom doesn't
    let sharp = gap(A, even(0.0));
    let (wide, near) = (bottom(&sharp, A, 0.04), bottom(&sharp, A, 0.01));
    assert!(near < 0.3 * wide && near < 0.1 * R, "{wide}, {near}");
}

/// The stated radius belongs to the stated half angle: a narrower gap has a tighter bottom, a wider one a rounder
#[test]
fn another_gap_has_another_radius() {
    for b in [8.0f64, 35.0].map(f64::to_radians) {
        let tree = gap(b, with(even(0.0), R, A));
        let want = R * (A.cos().powi(2) / A.sin()) * (b.sin() / b.cos().powi(2));
        let got = bottom(&tree, b, 0.01);
        assert!((got / want - 1.0).abs() < 0.015, "{b}: {got} for {want}");
        assert!((want / R - 1.0).abs() > 0.3);
    }
}

/// The value against the law written out above, on both sides of the arc's two ends and with every width
#[test]
fn the_value_is_the_closed_form() {
    let mut g = Lcg(241);
    for (r, a) in [(R, A), (0.1, 0.1), (0.5, 1.2)] {
        let c = arc(r, a);
        for u in [0.0, 0.1, 0.5, 0.9] {
            let w = f64::from((u * turnover(r, a)) as f32);
            let tree = gap(a, with(even(w as f32), r, a));
            // on the arc, on its run to the side, beyond both
            let mut seen = [0usize; 3];
            for _ in 0..3_000 {
                let q = g.range(0.0, 1.6 * (c.q1 + c.run));
                let p = DVec3::new(q / a.cos(), g.range(-0.3, 0.3), g.range(-1.0, 1.0)).as_vec3();
                let p64 = p.as_dvec3();
                let (m, q) = (p64.y * a.sin(), p64.x * a.cos());
                let want = m - q - depth(w, 2.0 * q, r, a);
                let got = f64::from(eval(&tree, p));
                assert!(
                    (got - want).abs() < 1e-6,
                    "{r}, {a}, {u} at {p}: {got} for {want}"
                );
                seen[usize::from(q > c.q1) + usize::from(q > c.q1 + c.run)] += 1;
            }
            assert!(seen.iter().all(|n| *n > 50), "{seen:?}");
        }
    }
}

/// Value, slope and curvature go over at both of the arc's ends, by the closed form itself: the test's own law
/// would otherwise hide a jump
#[test]
fn the_arc_has_no_step_at_its_ends() {
    for (r, a) in [(R, A), (0.1, 0.1), (0.5, 1.2)] {
        let c = arc(r, a);
        for end in [c.q1, c.q1 + c.run] {
            let e = 1e-3 * c.run;
            let d = |q: f64| c.depth(q);
            let second = |q: f64| (d(q + e / 4.0) - 2.0 * d(q) + d(q - e / 4.0)) / (e * e / 16.0);
            assert!((d(end + 1e-9) - d(end - 1e-9)).abs() < 1e-8 * (1.0 + r));
            let apart = (second(end + e) - second(end - e)).abs();
            assert!(apart < 0.02 * c.bend, "{r}, {a}: {apart} of {}", c.bend);
        }
        assert!(c.slope <= 0.9 + 1e-12, "{}", c.slope);
        assert!(c.q1 + c.run <= 0.55 * turnover(r, a) / 2.0);
    }
}

/// Left out: today's bits. Put in: still today's bits where the join is as wide as the turnover, and beyond the arc
/// and the join both; and somewhere else not
#[test]
fn what_the_arc_does_not_reach_keeps_its_bits() {
    let mut g = Lcg(242);
    let end = 2.0 * (arc(R, A).q1 + arc(R, A).run);
    let (mut wide, mut beyond, mut told) = (0, 0, 0);
    for w in [0.0, 0.3, 0.9, 1.000_001, 1.4].map(|u| (u * turnover(R, A)) as f32) {
        let (bare, round) = (gap(A, even(w)), gap(A, with(even(w), R, A)));
        for _ in 0..2_000 {
            let p =
                DVec3::new(g.range(-1.5, 1.5), g.range(-0.5, 0.5), g.range(-1.0, 1.0)).as_vec3();
            let same = eval(&bare, p).to_bits() == eval(&round, p).to_bits();
            let x = 2.0 * f64::from(p.x.abs()) * A.cos();
            if f64::from(w) >= turnover(R, A) * (1.0 + 2e-7) {
                assert!(same, "{w} at {p}");
                wide += 1;
            } else if x >= end.max(f64::from(w)) * (1.0 + 1e-6) {
                assert!(same, "{w} at {p}");
                beyond += 1;
            } else {
                told += usize::from(!same);
            }
        }
    }
    assert!(
        wide > 3_000 && beyond > 500 && told > 500,
        "{wide} {beyond} {told}"
    );
}

/// The two children may change places
#[test]
fn the_order_of_the_two_changes_no_bit() {
    let mut g = Lcg(243);
    let side = |s: f64| SdfNode::plane(Vec3::new((s * A.cos()) as f32, A.sin() as f32, 0.0), 0.0);
    let join = with(even(0.8), R, A);
    let [one, two] = [1.0, -1.0].map(|s| {
        side(s)
            .join_around(side(-s), join.clone())
            .expect("a join in range")
    });
    for _ in 0..2_000 {
        let p = DVec3::new(g.range(-1.0, 1.0), g.range(-0.5, 0.5), 0.0).as_vec3();
        assert_eq!(eval(&one, p).to_bits(), eval(&two, p).to_bits(), "{p}");
    }
}

/// Where the width changes fastest inside the handover the slope passes the plain join's bound, and stays under the
/// one with the handover's own term: `max(La, Lb) + (1/6 + .3125) |∇W|`
#[test]
fn the_slope_needs_the_handover_s_term_and_stays_under_it() {
    let a = 0.1;
    let w0 = turnover(R, a);
    // the width falls from 1.3 w0 to 0 along the gap, steepest in the middle, at .65 w0
    let (width, stretch) = (1.3 * w0, 1.2);
    let join = JoinAroundData {
        fade: Fade {
            of: FadeOf::Along {
                point: Vec3::ZERO,
                direction: Vec3::Z,
            },
            from: (stretch / 2.0) as f32,
            to: (-stretch / 2.0) as f32,
        },
        ..even(width as f32)
    };
    let rate = width * 1.5 / stretch;
    let tree = gap(a, with(join.clone(), R, a));
    let said = f64::from(eval_lipschitz(&tree));
    assert!(
        (said - 1.0 - (1.0 / 6.0 + 0.3125) * rate).abs() < 1e-4 * rate,
        "{said}"
    );
    let plain = f64::from(eval_lipschitz(&gap(a, join)));
    assert!((plain - 1.0 - rate / 6.0).abs() < 1e-4 * rate, "{plain}");
    let (mut g, e) = (Lcg(244), 2e-3);
    let (mut along, mut whole) = (0.0f64, 0.0f64);
    for i in 0..20_000 {
        // half of them on the middle of the gap, where both lie deepest
        let x = if i % 2 == 0 { 0.0 } else { g.range(-0.3, 0.3) };
        let p = DVec3::new(x, g.range(-0.3, 0.3), g.range(-0.6, 0.6));
        let d = |v: DVec3| {
            let (hi, lo) = ((p + v * e).as_vec3(), (p - v * e).as_vec3());
            f64::from(eval(&tree, hi) - eval(&tree, lo)) / (2.0 * e)
        };
        along = along.max(d(DVec3::Z).abs());
        whole = whole.max(DVec3::new(d(DVec3::X), d(DVec3::Y), d(DVec3::Z)).length());
    }
    assert!(
        along > 1.2 * rate / 6.0,
        "no place tells the two bounds apart: {along} of {}",
        rate / 6.0
    );
    assert!(along < (1.0 / 6.0 + 0.3125) * rate * 1.001, "{along}");
    assert!(
        whole > 1.05 * plain,
        "no place passes the plain join's bound: {whole} of {plain}"
    );
    assert!(whole < said * 1.001, "{whole} over {said}");
}

/// The arc lies deeper than a closed or narrow join, and far from the fade's point it works at full weight wherever
/// the two are equally far: boxes hold every value there, and reach the deepest to within a hundredth
#[test]
fn boxes_hold_the_arc_also_far_outside_the_fade() {
    let mut near = even(0.6);
    near.fade = Fade {
        of: FadeOf::Distance {
            point: Vec3::new(0.0, 0.0, 40.0),
        },
        from: 2.0,
        to: 1.0,
    };
    let deepest = arc(R, A).depth(0.0);
    assert!((deepest - (R * (1.0 - A.sin()) + arc(R, A).add)).abs() < 1e-12);
    let mut g = Lcg(245);
    for (name, join) in [("closed", even(0.0)), ("narrow", even(0.3)), ("far", near)] {
        let w = if name == "narrow" { 0.3 } else { 0.0 };
        let tree = gap(A, with(join, R, A));
        let most = depth(w, 0.0, R, A);
        assert!(most > 0.3 / 6.0, "{name}: {most}");
        let mut low = f64::INFINITY;
        for _ in 0..4_000 {
            let c =
                DVec3::new(g.range(-0.5, 0.5), g.range(-0.3, 0.3), g.range(-1.0, 1.0)).as_vec3();
            let h = Vec3::splat(g.range(1e-4, 0.1) as f32);
            let over = eval_interval(&tree, Vec3Interval::from_bounds(c - h, c + h));
            for _ in 0..4 {
                let t = Vec3::new(
                    g.range(-1.0, 1.0) as f32,
                    g.range(-1.0, 1.0) as f32,
                    g.range(-1.0, 1.0) as f32,
                );
                let p = (c + h * t).clamp(c - h, c + h);
                let v = eval(&tree, p);
                assert!(over.lo <= v && v <= over.hi, "{name}: {v} outside {over:?}");
            }
        }
        for i in -50..=50 {
            let p = Vec3::new(i as f32 * 1e-4, 0.0, 0.0);
            low = low.min(f64::from(eval(&tree, p)));
        }
        assert!(
            (low + most).abs() < 0.01 * most,
            "{name}: {low} for -{most}"
        );
    }
}

/// The box of the whole shape holds what the arc fills in
#[test]
fn the_box_of_the_whole_holds_what_the_arc_adds() {
    use alice_sdf::tight_aabb::compute_tight_aabb;
    // two balls that overlap: the arc fills the ring between them, out past the balls' own radius (to 0.88 in place
    // of 0.7), so the box of the two alone does not hold it
    let ball = |x: f32| SdfNode::sphere(0.7).translate(x, 0.0, 0.0);
    let tree = ball(-0.2)
        .join_around(ball(0.2), with(even(0.0), R, A))
        .expect("a join in range");
    let bare = ball(-0.2).union(ball(0.2));
    let o = compute_tight_aabb(&tree);
    let mut g = Lcg(246);
    let (mut filled, mut past) = (0, 0);
    for _ in 0..40_000 {
        let p = DVec3::new(g.range(-1.1, 1.1), g.range(-1.1, 1.1), g.range(-1.1, 1.1)).as_vec3();
        if eval(&tree, p) <= 0.0 {
            assert!(
                p.cmpge(o.min).all() && p.cmple(o.max).all(),
                "{p} outside {o:?}"
            );
            filled += usize::from(eval(&bare, p) > 0.0);
            past += usize::from(p.y.abs() > 0.7);
        }
    }
    assert!(
        filled > 100 && past > 100,
        "the arc fills {filled} places, {past} past the balls"
    );
}

/// A least width beside it is part of the width: a floor far under the turnover leaves the bottom its radius, one at
/// the turnover or over it leaves today's bits
#[test]
fn a_least_width_goes_in_before_the_arc() {
    let held = |least: f64| JoinAroundData {
        least: Some(LeastWidth {
            least: least as f32,
            turn: 0.0,
        }),
        ..even(0.0)
    };
    let w0 = turnover(R, A);
    let got = bottom(&gap(A, with(held(w0 / 100.0), R, A)), A, 0.01);
    assert!((got / R - 1.0).abs() < 0.015, "{got}");
    // half way, where the order shows: the formula at .5, not at 0
    let got = bottom(&gap(A, with(held(w0 / 2.0), R, A)), A, 0.01);
    let want = R / (1.0 + 0.25 * 0.5 * (10.0 - 7.5 + 1.5));
    assert!((got / want - 1.0).abs() < 0.015, "{got} for {want}");
    let over = held(1.01 * w0);
    let (bare, round) = (gap(A, over.clone()), gap(A, with(over, R, A)));
    let mut g = Lcg(247);
    for _ in 0..1_000 {
        let p = DVec3::new(g.range(-1.0, 1.0), g.range(-0.5, 0.5), 0.0).as_vec3();
        assert_eq!(eval(&bare, p).to_bits(), eval(&round, p).to_bits(), "{p}");
    }
}

/// The swell is taken off after the arc: with both, the value is the one without the swell less the swell's own term
#[test]
fn the_swell_is_taken_off_after_the_arc() {
    let (height, reach) = (0.08, 0.9);
    let both = JoinAroundData {
        swell: Some(Swell {
            height: height as f32,
            reach: reach as f32,
            fades: Vec::new(),
        }),
        ..with(even(0.5), R, A)
    };
    let tree = gap(A, both);
    let c = arc(R, A);
    let mut g = Lcg(248);
    let mut seen = [0usize; 2];
    for _ in 0..3_000 {
        let p = DVec3::new(g.range(-0.6, 0.6), g.range(-0.3, 0.3), 0.0).as_vec3();
        let x = 2.0 * f64::from(p.x.abs()) * A.cos();
        let u = (x / reach).min(1.0);
        let swell = height * 16.0 * u * u * (1.0 - u) * (1.0 - u);
        let want = f64::from(p.y) * A.sin() - x / 2.0 - depth(0.5, x, R, A) - swell;
        let got = f64::from(eval(&tree, p));
        assert!((got - want).abs() < 1e-6, "{p}: {got} for {want}");
        seen[usize::from(x / 2.0 > c.q1 + c.run)] += usize::from(swell > 1e-3);
    }
    assert!(seen.iter().all(|n| *n > 100), "{seen:?}");
}

/// Every route that gives a value for the node hands the arc on
#[test]
fn every_route_knows_the_arc() {
    let deep = |mut n: SdfNode| {
        for i in 0..600 {
            n = n.translate(if i % 2 == 0 { 0.25 } else { -0.25 }, 0.0, 0.0);
        }
        n
    };
    let tree = gap(A, with(even(0.2), R, A));
    let (long, large) = (deep(tree.clone()), tree.clone().scale(2.0));
    let mut g = Lcg(249);
    let mut told = 0;
    for _ in 0..4_000 {
        let p = DVec3::new(g.range(-0.4, 0.4), g.range(-0.3, 0.3), 0.0).as_vec3();
        let p = (p * 4096.0).round() / 4096.0;
        let x = 2.0 * f64::from(p.x.abs()) * A.cos();
        let down = depth(0.2, x, R, A);
        let want = f64::from(p.y) * A.sin() - x / 2.0 - down;
        // past the plain join's way out, where a route that stops at the width gives the smaller value
        told += usize::from(x > 0.2 && down > 1e-3);
        let one = eval_interval(&tree, Vec3Interval::from_bounds(p, p));
        assert!(
            f64::from(one.lo) < want + 5e-5 && want - 5e-5 < f64::from(one.hi),
            "{p}: {one:?} for {want}"
        );
        for got in [eval(&tree, p), eval(&long, p), 0.5 * eval(&large, 2.0 * p)] {
            assert!(
                (f64::from(got) - want).abs() < 5e-5,
                "{p}: {got} for {want}"
            );
        }
    }
    assert!(told > 500, "{told} places past the plain way out");
}

/// Each number out of range is refused by one name; so is a kernel the arc isn't made for
#[test]
fn what_makes_no_arc_is_refused_by_name() {
    use JoinAroundError as E;
    let said = |join: JoinAroundData| {
        SdfNode::sphere(1.0)
            .join_around(SdfNode::sphere(1.0), join)
            .err()
    };
    for radius in [0.0, -0.3, 1e-40, f32::NAN, f32::INFINITY, f32::MAX] {
        let round = Some(RoundBottom {
            radius,
            half_angle: A as f32,
        });
        assert_eq!(
            said(JoinAroundData { round, ..even(0.1) }),
            Some(E::Round),
            "{radius}"
        );
    }
    let quarter = std::f32::consts::FRAC_PI_2;
    for half_angle in [0.0, -0.1, quarter, 2.0, 7.0, f32::NAN, f32::INFINITY] {
        let round = Some(RoundBottom {
            radius: R as f32,
            half_angle,
        });
        assert_eq!(
            said(JoinAroundData { round, ..even(0.1) }),
            Some(E::Round),
            "{half_angle}"
        );
    }
    let quartic = JoinAroundData {
        kernel: SmoothKernel::Quartic,
        ..with(even(0.1), R, A)
    };
    assert_eq!(said(quartic), Some(E::Round));
    assert_eq!(said(with(even(0.1), R, A)), None);
}

/// A text without the part is a join without it, bit for bit; one with it keeps both numbers
#[test]
fn a_text_without_the_arc_has_none() {
    use alice_sdf::io::{from_json_string, to_json_string};
    use alice_sdf::types::SdfTree;
    let (none, some) = (gap(A, even(0.2)), gap(A, with(even(0.2), R, A)));
    let text = to_json_string(&SdfTree::new(none.clone())).expect("written");
    assert_eq!(text.matches("\"round\": null").count(), 1, "{text}");
    let bare: String = text.lines().filter(|l| !l.contains("\"round\"")).collect();
    let bare = from_json_string(&bare).expect("read").root;
    let again = to_json_string(&SdfTree::new(some.clone())).expect("written");
    let again = from_json_string(&again).expect("read").root;
    let mut g = Lcg(250);
    let mut told = 0;
    for _ in 0..1_000 {
        let p = DVec3::new(g.range(-0.5, 0.5), g.range(-0.3, 0.3), 0.0).as_vec3();
        let (a, b) = (eval(&none, p), eval(&some, p));
        assert_eq!(a.to_bits(), eval(&bare, p).to_bits(), "{p}");
        assert_eq!(b.to_bits(), eval(&again, p).to_bits(), "{p}");
        told += usize::from(a.to_bits() != b.to_bits());
    }
    assert!(told > 200, "{told}");
}

/// The stored form is that of the join's numbers alone, with the arc and without: how the node keeps the arc it works
/// out changes no byte
#[test]
fn the_stored_bytes_are_those_of_the_numbers() {
    use alice_sdf::operations::JoinAround;
    let mut read = 0;
    for data in [even(0.2), with(even(0.2), R, A)] {
        let node = JoinAround::new(data.clone()).expect("a join in range");
        let text = |bytes: serde_json::Result<Vec<u8>>| bytes.expect("written");
        let (got, want) = (
            text(serde_json::to_vec(&node)),
            text(serde_json::to_vec(&data)),
        );
        assert!(got == want, "{}", String::from_utf8_lossy(&got));
        read += got.len();
    }
    assert!(read > 250, "{read} bytes");
}
