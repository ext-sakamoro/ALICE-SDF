//! `SdfNode::BranchJoin`: a trunk and two branches joined in one operation.
//!
//! oracle (f64, written out here, never the crate's own function), with `S(t) = t²(3 − 2t)` cut to
//! `[0, 1]` and `C(a, b; w) = min(a, b) − w h³/6`, `h = max(1 − |a − b|/w, 0)`:
//! - each side: `L = C(T, B; k)`, `k = width (1 − S(far)) (1 − cut S(front))`
//! - its swell `u = H 16 x²(1 − x)² (1 − S(min(T, B)/skin)) S(turned) (1 − S(far'))`, `x = |T − B|/reach`
//! - the cleft: `x_s = max(T − L_s, 0)`, `h = x₁x₂/(x₁ + x₂ + soften)`,
//!   `kc = K C(1, h/full; turn) (1 − S(C(ρ₁, ρ₂; meet) far''))`
//! - a side's or the cleft's `extra` `Z`: `k + Z` for `k`, `kc + Z` for `kc`
//! - value `C(L₁, L₂; kc) − C(u₁ + u₂, cap; 3 cap/4)`, `cap` the larger of the two amounts
//!
//! Author: Moroya Sakamoto
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
#![allow(
    clippy::disallowed_methods,
    reason = "the judge is the platform's own sin, cos, tan, atan and atan2 in f64, not the crate's kernels"
)]

use alice_sdf::eval::eval;
use alice_sdf::interval::{eval_interval, eval_lipschitz, Vec3Interval};
use alice_sdf::operations::{BlendMode, SmoothKernel};
use alice_sdf::types::{
    BranchCleft, BranchFade, BranchJoin, BranchJoinError, BranchSide, BranchSwell, SdfNode,
};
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

/// The three bodies, as capsules: trunk upwards, one branch down on each side.
const TRUNK: (Vec3, Vec3, f32) = (Vec3::new(0.0, 0.3, 0.0), Vec3::new(0.0, 1.5, 0.0), 0.8);
const LEFT: (Vec3, Vec3, f32) = (Vec3::new(0.5, 0.0, 0.0), Vec3::new(0.6, -1.6, 0.3), 0.45);
const RIGHT: (Vec3, Vec3, f32) = (Vec3::new(-0.5, 0.0, 0.0), Vec3::new(-0.7, -1.5, 0.9), 0.4);

fn capsule_law((a, b, r): (Vec3, Vec3, f32), p: DVec3) -> f64 {
    let (a, b) = (a.as_dvec3(), b.as_dvec3());
    let axis = b - a;
    let t = ((p - a).dot(axis) / axis.length_squared()).clamp(0.0, 1.0);
    (p - a - axis * t).length() - f64::from(r)
}

const fn capsule((a, b, r): (Vec3, Vec3, f32)) -> SdfNode {
    SdfNode::capsule(a, b, r)
}

fn smooth(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn cubic(a: f64, b: f64, w: f64) -> f64 {
    let m = a.min(b);
    if w <= 0.0 {
        return m;
    }
    let h = (1.0 - (a - b).abs() / w).max(0.0);
    m - w * h * h * h / 6.0
}

/// 0 where the fade starts, 1 where it ends
fn along(f: BranchFade, x: f64) -> f64 {
    smooth((x - f64::from(f.from)) / (f64::from(f.to) - f64::from(f.from)))
}

/// What the test needs beside the value: which parts were at work at the place.
#[derive(Default, Clone, Copy)]
struct Parts {
    join: [f64; 2],
    swell: [f64; 2],
    cleft: f64,
    /// `kc`, before anything is added to it
    width: f64,
    /// `h / full`
    share: f64,
    /// `|L₁ − L₂|`
    apart: f64,
}

fn law(j: &BranchJoin, p: DVec3) -> (f64, Parts) {
    law_with(j, [0.0; 3], p)
}

/// The law with a length added to the width of side 0, of side 1 and of the cleft.
fn law_with(j: &BranchJoin, extra: [f64; 3], p: DVec3) -> (f64, Parts) {
    let trunk = capsule_law(TRUNK, p);
    let branch = [capsule_law(LEFT, p), capsule_law(RIGHT, p)];
    let mut parts = Parts::default();
    let (mut joined, mut gone, mut rho) = ([0.0; 2], [0.0; 2], [0.0; 2]);
    for s in 0..2 {
        let side = &j.sides[s];
        let q = p - side.point.as_dvec3();
        rho[s] = q.length();
        let front = along(side.front, q.dot(side.forward.as_dvec3().normalize()));
        let k = f64::from(side.width)
            * (1.0 - along(side.fade, rho[s]))
            * (1.0 - f64::from(side.cut) * front);
        joined[s] = cubic(trunk, branch[s], k + extra[s]);
        parts.join[s] = trunk.min(branch[s]) - joined[s];
        gone[s] = (trunk - joined[s]).max(0.0);
        let w = &side.swell;
        let x = ((trunk - branch[s]).abs() / f64::from(w.reach)).min(1.0);
        parts.swell[s] = f64::from(w.amount)
            * 16.0
            * x
            * x
            * (1.0 - x)
            * (1.0 - x)
            * (1.0 - smooth(trunk.min(branch[s]) / f64::from(w.skin)))
            * along(w.turned, q.dot(w.towards.as_dvec3().normalize()))
            * (1.0 - along(w.fade, rho[s]));
    }
    let c = &j.cleft;
    let h = gone[0] * gone[1] / (gone[0] + gone[1] + f64::from(c.soften));
    parts.share = h / f64::from(c.full);
    let near = cubic(rho[0], rho[1], f64::from(c.meet));
    let kc = f64::from(c.width)
        * cubic(1.0, parts.share, f64::from(c.turn))
        * (1.0 - along(c.fade, near));
    parts.width = kc;
    parts.apart = (joined[0] - joined[1]).abs();
    let v = cubic(joined[0], joined[1], kc + extra[2]);
    parts.cleft = joined[0].min(joined[1]) - v;
    let cap = f64::from(j.sides[0].swell.amount.max(j.sides[1].swell.amount));
    let out = if cap > 0.0 {
        cubic(parts.swell[0] + parts.swell[1], cap, 0.75 * cap)
    } else {
        0.0
    };
    (v - out, parts)
}

fn sample(g: &mut Lcg) -> BranchJoin {
    let mut side = |x: f32| BranchSide {
        point: Vec3::new(x, 0.1, 0.0),
        width: g.range(0.3, 0.8),
        extra: 0.0,
        fade: BranchFade {
            from: g.range(0.6, 1.0),
            to: g.range(1.4, 2.2),
        },
        forward: Vec3::new(0.0, g.range(-0.5, 0.5), 1.0),
        front: BranchFade {
            from: g.range(-0.3, 0.0),
            to: g.range(0.3, 0.8),
        },
        cut: g.range(0.0, 0.8),
        swell: BranchSwell {
            amount: g.range(0.01, 0.05),
            reach: g.range(0.3, 0.6),
            skin: g.range(0.3, 0.6),
            towards: Vec3::new(0.3 * x, 0.6, 0.7),
            turned: BranchFade {
                from: g.range(-0.3, -0.1),
                to: g.range(0.3, 0.6),
            },
            fade: BranchFade {
                from: g.range(0.8, 1.1),
                to: g.range(1.3, 1.8),
            },
        },
    };
    let sides = [side(0.5), side(-0.5)];
    BranchJoin {
        sides,
        cleft: BranchCleft {
            width: g.range(0.1, 0.4),
            extra: 0.0,
            full: g.range(0.02, 0.1),
            soften: 0.001,
            turn: g.range(0.05, 0.6),
            meet: g.range(0.0, 0.1),
            fade: BranchFade {
                from: g.range(0.6, 0.9),
                to: g.range(1.1, 1.6),
            },
        },
    }
}

fn node(j: &BranchJoin) -> SdfNode {
    SdfNode::branch_join(capsule(TRUNK), capsule(LEFT), capsule(RIGHT), j.clone())
        .expect("a join in range")
}

/// Half of the places round the two joints, half between the branches.
fn somewhere(g: &mut Lcg, i: usize) -> Vec3 {
    if i.is_multiple_of(2) {
        g.place(1.7)
    } else {
        let p = g.place(0.8);
        Vec3::new(p.x * 0.4, p.y - 0.2, p.z)
    }
}

#[test]
fn value_is_the_closed_form_with_every_part_at_work() {
    let mut g = Lcg(5);
    // left join, right join, left swell, right swell, cleft, its switch at work, cleft with a full share
    let mut seen = [0_usize; 7];
    for _ in 0..60 {
        let j = sample(&mut g);
        let (tree, turn) = (node(&j), f64::from(j.cleft.turn));
        for i in 0..1_000 {
            let p = somewhere(&mut g, i);
            let (want, m) = law(&j, p.as_dvec3());
            let at_work = m.cleft > 1e-6;
            for (n, hit) in seen.iter_mut().zip([
                m.join[0] > 1e-4,
                m.join[1] > 1e-4,
                m.swell[0] > 1e-4,
                m.swell[1] > 1e-4,
                at_work,
                at_work && (m.share - 1.0).abs() < turn,
                at_work && m.share >= 1.0 + turn,
            ]) {
                *n += usize::from(hit);
            }
            let got = f64::from(eval(&tree, p));
            assert!((got - want).abs() < 4e-6, "{p:?}: {got} vs {want}");
        }
    }
    assert!(seen.iter().all(|&n| n > 200), "places per part {seen:?}");
}

#[test]
fn slope_stays_under_the_reported_bound() {
    let mut g = Lcg(17);
    let (mut most, mut compared) = (0.0_f64, 0);
    for _ in 0..80 {
        let j = sample(&mut g);
        let bound = f64::from(eval_lipschitz(&node(&j)));
        assert!(bound.is_finite() && bound >= 1.0, "bound {bound}");
        for i in 0..800 {
            let p = somewhere(&mut g, i).as_dvec3();
            let step = g.place(1.0).as_dvec3().normalize() * 1e-5;
            // the law in f64: single precision would drown a quotient this short
            let slope = (law(&j, p + step).0 - law(&j, p - step).0).abs() / 2e-5;
            assert!(
                slope <= bound * (1.0 + 1e-6),
                "slope {slope}, bound {bound} at {p:?}"
            );
            most = most.max(slope / bound);
            compared += 1;
        }
    }
    assert!(
        compared == 64_000 && most > 0.3,
        "{compared} places, most {most}"
    );
}

#[test]
fn box_estimate_holds_the_values() {
    let mut g = Lcg(23);
    let mut compared = 0;
    for _ in 0..40 {
        let j = sample(&mut g);
        let tree = node(&j);
        for i in 0..40 {
            let c = somewhere(&mut g, i);
            let half = Vec3::splat(g.range(0.01, 0.5));
            let est = eval_interval(&tree, Vec3Interval::from_bounds(c - half, c + half));
            for _ in 0..40 {
                let p = c + g.place(1.0) * half;
                let (v, _) = law(&j, p.as_dvec3());
                assert!(
                    f64::from(est.lo) <= v + 4e-6 && v - 4e-6 <= f64::from(est.hi),
                    "{v} outside [{}, {}]",
                    est.lo,
                    est.hi
                );
                compared += 1;
            }
        }
    }
    assert_eq!(compared, 64_000);
}

/// With no cleft, no swell and no cut it is the smaller of two plain joins.
#[test]
fn without_its_extras_it_is_two_plain_joins() {
    let mut g = Lcg(31);
    let mut j = sample(&mut g);
    j.cleft.width = 0.0;
    for s in &mut j.sides {
        s.swell.amount = 0.0;
        s.cut = 0.0;
        s.fade = BranchFade { from: 1e6, to: 2e6 };
    }
    let tree = node(&j);
    let mut joined = 0;
    for i in 0..4_000 {
        let p = somewhere(&mut g, i);
        let t = capsule_law(TRUNK, p.as_dvec3());
        let one = |b, w: f32| cubic(t, capsule_law(b, p.as_dvec3()), f64::from(w));
        let want = one(LEFT, j.sides[0].width).min(one(RIGHT, j.sides[1].width));
        assert!((f64::from(eval(&tree, p)) - want).abs() < 2e-6, "{p:?}");
        joined += usize::from(want < t.min(capsule_law(LEFT, p.as_dvec3())) - 1e-3);
    }
    assert!(joined > 200, "{joined} places inside a join");
}

/// The two sides are alike to the operation: the same join with its sides exchanged has the same bits.
#[test]
fn exchanging_the_sides_changes_no_bit() {
    let mut g = Lcg(37);
    let mut compared = 0;
    for _ in 0..20 {
        let j = sample(&mut g);
        let turned = BranchJoin {
            sides: [j.sides[1].clone(), j.sides[0].clone()],
            ..j.clone()
        };
        let one = node(&j);
        let two = SdfNode::branch_join(capsule(TRUNK), capsule(RIGHT), capsule(LEFT), turned)
            .expect("a join in range");
        for i in 0..500 {
            let p = somewhere(&mut g, i);
            assert_eq!(eval(&one, p).to_bits(), eval(&two, p).to_bits(), "{p:?}");
            compared += 1;
        }
    }
    assert_eq!(compared, 10_000);
}

/// The slope along a line does not jump where the cleft's share becomes full. The hard switch
/// `min(1, h/full)` jumps there; the same reader finds that jump in the law written with it.
#[test]
fn the_share_becomes_full_without_a_corner() {
    let mut g = Lcg(41);
    let mut j = sample(&mut g);
    j.cleft = BranchCleft {
        width: 0.4,
        extra: 0.0,
        full: 0.02,
        soften: 0.001,
        turn: 0.5,
        meet: 0.1,
        fade: BranchFade { from: 5.0, to: 6.0 },
    };
    let mut hard = j.clone();
    hard.cleft.turn = 1e-9;
    let corner = |j: &BranchJoin, p: DVec3, d: DVec3, h: f64| {
        let v = |t: f64| law(j, p + d * t).0;
        ((v(h) - v(0.0)) - (v(0.0) - v(-h))).abs() / h
    };
    let (mut planted, mut found) = (0, 0);
    for _ in 0..400 {
        // the place on a random line where the share is 1, by halving
        let (a, b) = (
            somewhere(&mut g, 1).as_dvec3(),
            somewhere(&mut g, 1).as_dvec3(),
        );
        let over = |t: f64| law(&j, a + (b - a) * t).1.share - 1.0;
        if over(0.0) * over(1.0) >= 0.0 {
            continue;
        }
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..60 {
            let mid = f64::midpoint(lo, hi);
            if over(mid) * over(lo) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let (p, d) = (a + (b - a) * lo, (b - a).normalize());
        let (far, near) = (1e-4, 1e-5);
        // a corner keeps its size when the reader comes nearer, a round place loses nine tenths of it
        if corner(&hard, p, d, near) > 1e-3 {
            planted += 1;
            let tree = corner(&j, p, d, near);
            let round = corner(&j, p, d, far);
            found += usize::from(tree > 1e-4 && tree > 0.5 * round);
        }
        assert!((f64::from(eval(&node(&j), p.as_vec3())) - law(&j, p).0).abs() < 4e-6);
    }
    assert!(planted > 20, "corners in the hard form: {planted}");
    assert_eq!(found, 0, "corners in the soft form");
}

#[test]
fn a_join_out_of_range_is_refused_by_name() {
    let mut g = Lcg(43);
    let good = sample(&mut g);
    let refused = |change: &dyn Fn(&mut BranchJoin)| {
        let mut j = good.clone();
        change(&mut j);
        SdfNode::branch_join(capsule(TRUNK), capsule(LEFT), capsule(RIGHT), j).err()
    };
    assert_eq!(refused(&|_| ()), None);
    for s in 0..2 {
        assert_eq!(
            refused(&|j| j.sides[s].swell.amount = -0.01),
            Some(BranchJoinError::SwellBelowZero)
        );
        assert_eq!(
            refused(&|j| j.sides[s].width = -0.1),
            Some(BranchJoinError::Width)
        );
        assert_eq!(
            refused(&|j| j.sides[s].cut = 1.5),
            Some(BranchJoinError::Cut)
        );
        assert_eq!(
            refused(&|j| j.sides[s].forward = Vec3::ZERO),
            Some(BranchJoinError::Direction)
        );
        assert_eq!(
            refused(&|j| j.sides[s].fade.to = j.sides[s].fade.from),
            Some(BranchJoinError::Fade)
        );
        assert_eq!(
            refused(&|j| j.sides[s].swell.reach = 0.0),
            Some(BranchJoinError::Reach)
        );
        assert_eq!(
            refused(&|j| j.sides[s].swell.skin = 0.0),
            Some(BranchJoinError::Reach)
        );
    }
    for zero in [0.0, -0.01] {
        assert_eq!(
            refused(&|j| j.cleft.full = zero),
            Some(BranchJoinError::CleftLength)
        );
        assert_eq!(
            refused(&|j| j.cleft.soften = zero),
            Some(BranchJoinError::CleftLength)
        );
        assert_eq!(
            refused(&|j| j.cleft.turn = zero),
            Some(BranchJoinError::Turn)
        );
    }
    assert_eq!(
        refused(&|j| j.cleft.turn = 0.61),
        Some(BranchJoinError::Turn)
    );
    assert_eq!(refused(&|j| j.cleft.turn = 0.6), None);
    assert_eq!(
        refused(&|j| j.cleft.meet = -0.1),
        Some(BranchJoinError::Meet)
    );
    assert_eq!(
        refused(&|j| j.cleft.width = -0.1),
        Some(BranchJoinError::Width)
    );
    for bad in [f32::NAN, f32::INFINITY] {
        assert_eq!(
            refused(&|j| j.cleft.width = bad),
            Some(BranchJoinError::NotFinite)
        );
        assert_eq!(
            refused(&|j| j.sides[1].point.y = bad),
            Some(BranchJoinError::NotFinite)
        );
        assert_eq!(
            refused(&|j| j.sides[0].swell.amount = bad),
            Some(BranchJoinError::NotFinite)
        );
    }
}

/// A place on a joint's own point, on the plane between the sides and far away gives a finite value.
#[test]
fn degenerate_places_give_the_law() {
    let mut g = Lcg(47);
    let j = sample(&mut g);
    let tree = node(&j);
    for p in [
        j.sides[0].point,
        j.sides[1].point,
        Vec3::ZERO,
        Vec3::new(0.0, -0.4, 0.2),
        Vec3::splat(1e4),
    ] {
        let (got, want) = (f64::from(eval(&tree, p)), law(&j, p.as_dvec3()).0);
        assert!(
            (got - want).abs() <= 4e-6 * (1.0 + want.abs()),
            "{p:?}: {got} vs {want}"
        );
    }
    // endlessly far from the trunk and every branch
    assert_eq!(
        eval(&tree, Vec3::new(f32::INFINITY, 0.0, 0.0)),
        f32::INFINITY
    );
}

/// A join's two sides without cut and swell, whose widths no place of the test fades.
fn open_sides(j: &mut BranchJoin, widths: [f32; 2]) {
    for (s, width) in j.sides.iter_mut().zip(widths) {
        s.width = width;
        s.swell.amount = 0.0;
        s.cut = 0.0;
        s.fade = BranchFade { from: 1e6, to: 2e6 };
    }
}

/// `min(C(T, B1; k1), C(T, B2; k2))`, built from the crate's plain joins and a plain union; a side of
/// width 0 is a plain union with the trunk.
fn plain(widths: [f32; 2]) -> SdfNode {
    let one = |b, k: f32| {
        if k > 0.0 {
            capsule(TRUNK).smooth_blend(capsule(b), k, SmoothKernel::Cubic, BlendMode::Union)
        } else {
            capsule(TRUNK).union(capsule(b))
        }
    };
    one(LEFT, widths[0]).union(one(RIGHT, widths[1]))
}

/// Where a width is 0 the plain smaller value is given bit for bit: the cleft's width set to 0, closed by
/// its fade, or 0 because one branch has not joined there; a side's width set to 0; all of them 0.
///
/// A floor under the width of .001 (or a trace added to it) would lower the value by up to .000167 where
/// the two values are closer than that, so the places are taken there and counted.
#[test]
fn a_width_of_zero_is_the_plain_smaller_value() {
    let mut g = Lcg(53);
    let base = sample(&mut g);
    let shut = BranchFade {
        from: -2.0,
        to: -1.0,
    };
    let cases: [(&str, [f32; 2], f32, Option<BranchFade>); 5] = [
        ("cleft set to 0", [0.5, 0.4], 0.0, None),
        ("cleft closed by its fade", [0.5, 0.4], 0.4, Some(shut)),
        ("one side set to 0", [0.0, 0.4], 0.0, None),
        ("the other side set to 0", [0.5, 0.0], 0.4, Some(shut)),
        ("everything 0", [0.0, 0.0], 0.0, None),
    ];
    for (name, widths, cleft, fade) in cases {
        let mut j = base.clone();
        open_sides(&mut j, widths);
        j.cleft.width = cleft;
        if let Some(f) = fade {
            j.cleft.fade = f;
        }
        let (tree, want) = (node(&j), plain(widths));
        let side =
            |b, k: f32, p: DVec3| cubic(capsule_law(TRUNK, p), capsule_law(b, p), f64::from(k));
        let (mut compared, mut near) = (0, 0);
        while near < 200 {
            assert!(
                compared < 20_000,
                "{name}: {near} places where the two sides meet"
            );
            // the place between the branches where the two sides give the same value, by halving
            let p = somewhere(&mut g, 1).as_dvec3();
            let apart = |x: f64| {
                let q = DVec3::new(x, p.y, p.z);
                side(LEFT, widths[0], q) - side(RIGHT, widths[1], q)
            };
            let (mut lo, mut hi) = (-0.6, 0.6);
            let met = apart(lo) > 0.0 && apart(hi) < 0.0;
            if met {
                for _ in 0..40 {
                    let mid = f64::midpoint(lo, hi);
                    if apart(mid) > 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
            }
            let q = DVec3::new(if met { lo } else { p.x }, p.y, p.z).as_vec3();
            assert_eq!(
                eval(&tree, q).to_bits(),
                eval(&want, q).to_bits(),
                "{name} at {q:?}"
            );
            compared += 1;
            near += usize::from(met && apart(f64::from(q.x)).abs() < 1e-6);
        }
    }
}

/// The cleft's share is 0 where one branch has not joined the trunk, however wide the open cleft is.
#[test]
fn a_branch_that_has_not_joined_opens_no_cleft() {
    let mut g = Lcg(59);
    let mut j = sample(&mut g);
    let widths = [0.5, 0.05];
    open_sides(&mut j, widths);
    j.cleft.width = 0.4;
    j.cleft.fade = BranchFade { from: 1e6, to: 2e6 };
    let (tree, want) = (node(&j), plain(widths));
    let (mut shut, mut open) = (0, 0);
    for i in 0..20_000 {
        let p = somewhere(&mut g, i);
        let q = p.as_dvec3();
        let (t, right) = (capsule_law(TRUNK, q), capsule_law(RIGHT, q));
        let (l, r) = (cubic(t, capsule_law(LEFT, q), 0.5), cubic(t, right, 0.05));
        // the trunk lies more than the width below the right branch: that side is the trunk alone
        if right - t > 0.06 && (l - r).abs() < 0.3 {
            assert_eq!(eval(&tree, p).to_bits(), eval(&want, p).to_bits(), "{p:?}");
            shut += 1;
        } else if law(&j, q).1.cleft > 1e-3 {
            open += 1;
        }
    }
    assert!(shut > 500 && open > 100, "{shut} places shut, {open} open");
}

#[test]
fn a_stored_join_is_read_back_and_checked_again() {
    use alice_sdf::io::{from_json_string, to_json_string};
    use alice_sdf::types::SdfTree;
    let mut g = Lcg(61);
    let mut j = sample(&mut g);
    j.cleft.soften = 0.125;
    let tree = SdfTree::new(node(&j));
    let text = to_json_string(&tree).expect("written");
    let back = from_json_string(&text).expect("read");
    for i in 0..500 {
        let p = somewhere(&mut g, i);
        assert_eq!(eval(&tree.root, p).to_bits(), eval(&back.root, p).to_bits());
    }
    let broken = text.replace("\"soften\": 0.125", "\"soften\": -0.125");
    assert_ne!(broken, text, "the length is in the text");
    let said = from_json_string(&broken).expect_err("refused").to_string();
    assert!(said.contains("soften"), "{said}");
}

/// A join below the level where the evaluator and the slope bound leave their native recursion gives what
/// it gives at the root: 600 shifts to and fro lie above it, and it is the trunk of another join.
#[test]
fn a_deep_tree_of_joins_gives_the_same_values() {
    let mut g = Lcg(67);
    let j = sample(&mut g);
    let deep = |mut n: SdfNode| {
        for i in 0..600 {
            let d = if i % 2 == 0 { 0.25 } else { -0.25 };
            n = n.translate(d, 0.0, 0.0);
        }
        n
    };
    let (flat, tree) = (node(&j), deep(node(&j)));
    assert_eq!(
        eval_lipschitz(&flat).to_bits(),
        eval_lipschitz(&tree).to_bits()
    );
    let two = |n: SdfNode| {
        SdfNode::branch_join(n, capsule(LEFT), capsule(RIGHT), j.clone()).expect("a join in range")
    };
    let (flat, tree) = (two(flat), two(tree));
    let mut compared = 0;
    for i in 0..500 {
        // eighths, so that the shifts are exact
        let p = (somewhere(&mut g, i) * 8.0).round() / 8.0;
        assert_eq!(eval(&flat, p).to_bits(), eval(&tree, p).to_bits(), "{p:?}");
        compared += 1;
    }
    assert_eq!(compared, 500);
}

/// The join with a length added to the widths of side 0, of side 1 and of the cleft.
fn longer(j: &BranchJoin, extra: [f32; 3]) -> BranchJoin {
    let mut j = j.clone();
    (j.sides[0].extra, j.sides[1].extra, j.cleft.extra) = (extra[0], extra[1], extra[2]);
    j
}

/// Two flat sides whose normals differ by `turn` degrees, the trunk far off, so that both have gone into
/// it all the way. `open`: the cleft's own width there, its fade not begun; `None`: its fade has ended.
fn shallow(turn: f64, open: Option<f32>, extra: f32) -> SdfNode {
    let half = 0.5 * turn.to_radians();
    let side = |s: f64| {
        SdfNode::plane(
            Vec3::new((-s * half.sin()) as f32, half.cos() as f32, 0.0),
            0.0,
        )
    };
    let mut j = sample(&mut Lcg(67));
    for s in &mut j.sides {
        s.width = 0.0;
        s.swell.amount = 0.0;
        s.point = Vec3::new(0.0, if open.is_some() { 0.0 } else { 100.0 }, 0.0);
    }
    j.cleft.width = open.unwrap_or(0.4);
    j.cleft.fade = BranchFade {
        from: 10.0,
        to: 20.0,
    };
    let trunk = SdfNode::sphere(1.0).translate(0.0, 1000.0, 0.0);
    let j = longer(&j, [0.0, 0.0, extra]);
    SdfNode::branch_join(trunk, side(1.0), side(-1.0), j).expect("a join in range")
}

/// The turn of the skin between `s` to one side of the crease and `s` to the other, in degrees, read from
/// values over `2 h`.
fn turn_read(node: &SdfNode, s: f64, height: f64, h: f64) -> f64 {
    let v = |x: f64, y: f64| f64::from(eval(node, DVec3::new(x, y, 0.0).as_vec3()));
    let lean =
        |x: f64| (v(x + h, height) - v(x - h, height)).atan2(v(x, height + h) - v(x, height - h));
    (lean(-s) - lean(s)).to_degrees()
}

/// oracle: two planes joined over a width `W` have the slope `tan(θ/2) (1 − (1 − 2 s sin(θ/2)/W)²)` at `s`
/// beside the crease, `tan(θ/2)` from `W/(2 sin(θ/2))` on. With the cleft closed, `W` is the added length `Z`;
/// where the fade leaves `2 Z`, it is `3 Z`, not the larger of the two.
#[test]
fn a_closed_cleft_leaves_no_corner_where_a_length_is_added() {
    const TURN: f64 = 0.8;
    let half = 0.5 * TURN.to_radians();
    let h = 1.0 / 64.0;
    let (mut inside, mut past) = (0, 0);
    for z in [1.0_f32 / 128.0, 1.0 / 64.0, 1.0 / 32.0] {
        for (open, s) in [None, Some(2.0 * z)]
            .into_iter()
            .flat_map(|open| [0.125, 0.5, 4.0].map(|s| (open, s)))
        {
            let node = shallow(TURN, open, z);
            let width = f64::from(z) + open.map_or(0.0, f64::from);
            let end = width / (2.0 * half.sin());
            let left = (1.0 - s / end).max(0.0);
            let want = 2.0 * (half.tan() * (1.0 - left * left)).atan().to_degrees();
            // A value is off by less than 8 units of 2^-24 of the place's size; four of them over 2 h, for
            // both sides. The slope over 2 h is the one in the middle, as it is linear or constant there.
            let off = (2.0 * 4.0 * 8.0 * 2.0_f64.powi(-24) * (1.0 + s) / (2.0 * h)).to_degrees();
            assert!(
                off < 0.1 * TURN,
                "the tolerance must not hide the corner: {off}"
            );
            let got = turn_read(&node, s, 0.0, h);
            assert!(
                (got - want).abs() <= off,
                "open {open:?} z {z} s {s}: {got} for {want}, off {off}"
            );
            if s < end {
                inside += 1;
            } else {
                past += 1;
            }
            // Closed and nothing added: the whole turn at once.
            let bare = turn_read(&shallow(TURN, None, 0.0), s, 0.0, h);
            assert!((bare - TURN).abs() <= off, "s {s}: {bare}");
        }
    }
    assert!(inside >= 3 && past >= 3, "{inside} {past}");
}

/// A place near the crease between the two sides, `|L₁ − L₂|` small: halved along x between two places of
/// opposite sign, then moved by up to `off`. `None` where the sides don't change over.
fn near_the_crease(g: &mut Lcg, j: &BranchJoin, extra: [f64; 3], off: f32) -> Option<Vec3> {
    let at = Vec3::new(0.0, g.range(-1.7, 1.0), g.range(-1.2, 1.2));
    let lead = |x: f64| {
        let p = DVec3::new(x, f64::from(at.y), f64::from(at.z));
        let trunk = capsule_law(TRUNK, p);
        let side = |s: usize, limb| {
            let side = &j.sides[s];
            let q = p - side.point.as_dvec3();
            let front = along(side.front, q.dot(side.forward.as_dvec3().normalize()));
            let k = f64::from(side.width)
                * (1.0 - along(side.fade, q.length()))
                * (1.0 - f64::from(side.cut) * front);
            cubic(trunk, capsule_law(limb, p), k + extra[s])
        };
        side(0, LEFT) - side(1, RIGHT)
    };
    let (mut lo, mut hi) = (-1.0, 1.0);
    if lead(lo) <= 0.0 || lead(hi) >= 0.0 {
        return None;
    }
    for _ in 0..40 {
        let mid = lo.midpoint(hi);
        if lead(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(at + Vec3::X * lo as f32 + g.place(off))
}

/// The value with all three lengths added, in three zones of the cleft's own width: closed, narrower than
/// what is added, wider. A closed cleft shows what is added only where the two sides differ by less.
#[test]
fn a_length_is_added_to_every_width() {
    let mut g = Lcg(71);
    let (mut zones, mut moved) = ([0_u32; 3], [0_u32; 3]);
    for _ in 0..40 {
        let j = sample(&mut g);
        let extra = [g.range(0.01, 0.1), g.range(0.01, 0.1), g.range(0.01, 0.1)];
        let node = node(&longer(&j, extra));
        let extra = extra.map(f64::from);
        for i in 0..1500 {
            let crease = if i % 3 == 2 {
                near_the_crease(&mut g, &j, extra, 0.02)
            } else {
                None
            };
            let p = crease.unwrap_or_else(|| somewhere(&mut g, i));
            let (want, parts) = law_with(&j, extra, p.as_dvec3());
            let got = f64::from(eval(&node, p));
            assert!((got - want).abs() < 4e-6, "{p}: {got} for {want}");
            let zone = if parts.width <= 0.0 {
                if parts.apart >= extra[2] {
                    continue;
                }
                0
            } else if parts.width < extra[2] {
                1
            } else {
                2
            };
            zones[zone] += 1;
            for (k, n) in moved.iter_mut().enumerate() {
                let mut without = extra;
                without[k] = 0.0;
                *n += u32::from((law_with(&j, without, p.as_dvec3()).0 - want).abs() > 1e-4);
            }
        }
    }
    assert!(zones.iter().all(|&n| n >= 1000), "{zones:?}");
    assert!(moved.iter().all(|&n| n >= 100), "{moved:?}");
}

/// A text without the number is a join with nothing added, bit for bit; one with it keeps it.
#[test]
fn a_text_without_an_added_length_adds_nothing() {
    use alice_sdf::io::{from_json_string, to_json_string};
    use alice_sdf::types::SdfTree;
    let mut g = Lcg(73);
    let mut read = [0; 2];
    for _ in 0..20 {
        let j = sample(&mut g);
        let old = to_json_string(&SdfTree::new(node(&j))).expect("written");
        let bare: String = old.lines().filter(|l| !l.contains("\"extra\"")).collect();
        assert_eq!(old.matches("\"extra\"").count(), 3, "one for each width");
        assert!(!bare.contains("extra"));
        let kept = SdfTree::new(node(&longer(&j, [0.03, 0.05, 0.07])));
        let again = from_json_string(&to_json_string(&kept).expect("written")).expect("read");
        let bare = from_json_string(&bare).expect("read");
        for i in 0..500 {
            let p = somewhere(&mut g, i);
            let (a, b) = (eval(&node(&j), p), eval(&kept.root, p));
            assert_eq!(a.to_bits(), eval(&bare.root, p).to_bits(), "{p}");
            assert_eq!(b.to_bits(), eval(&again.root, p).to_bits(), "{p}");
            read[0] += 1;
            read[1] += usize::from(a.to_bits() != b.to_bits());
        }
    }
    assert!(read[0] == 10_000 && read[1] >= 1000, "{read:?}");
}

/// A length that is not finite, below 0 or too small to be a normal number is refused by name, whichever
/// width it is for, and so is one whose sum with the width is not finite.
#[test]
fn an_added_length_out_of_range_is_refused() {
    let good = sample(&mut Lcg(79));
    let refused = |j: BranchJoin| {
        SdfNode::branch_join(capsule(TRUNK), capsule(LEFT), capsule(RIGHT), j).err()
    };
    let bads = [
        -0.01,
        -1e-40,
        1e-40,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    for k in 0..3 {
        for bad in bads {
            let mut extra = [0.0; 3];
            extra[k] = bad;
            let said = refused(longer(&good, extra));
            assert_eq!(said, Some(BranchJoinError::Added), "{k} {bad}");
        }
        let mut most = [0.0; 3];
        most[k] = f32::MAX;
        let mut wide = longer(&good, most);
        (wide.sides[0].width, wide.sides[1].width, wide.cleft.width) =
            (f32::MAX, f32::MAX, f32::MAX);
        assert_eq!(refused(wide), Some(BranchJoinError::Added), "{k}");
    }
    assert_eq!(refused(longer(&good, [-0.0, f32::MIN_POSITIVE, 0.0])), None);
}

/// Boxes and the slope bound with lengths added: no value outside its box, no difference quotient above the
/// bound, and the boxes read the added length where the cleft is closed.
#[test]
fn boxes_and_slope_hold_with_added_lengths() {
    use alice_sdf::interval::{eval_interval, eval_lipschitz, Vec3Interval};
    let mut g = Lcg(83);
    let (mut read, mut below) = (0, 0);
    for _ in 0..40 {
        let j = sample(&mut g);
        let extra = [g.range(0.05, 0.3), g.range(0.05, 0.3), g.range(0.05, 0.3)];
        let (long, short) = (node(&longer(&j, extra)), node(&j));
        let bound = eval_lipschitz(&long);
        assert_eq!(bound.to_bits(), eval_lipschitz(&short).to_bits());
        for i in 0..200 {
            let (p, r) = (somewhere(&mut g, i), g.range(0.001, 0.1));
            let around = Vec3Interval::from_bounds(p - Vec3::splat(r), p + Vec3::splat(r));
            let (with, without) = (eval_interval(&long, around), eval_interval(&short, around));
            for _ in 0..8 {
                let (a, b) = (p + g.place(1.0) * r, p + g.place(1.0) * r);
                let (va, vb) = (eval(&long, a), eval(&long, b));
                assert!(with.lo <= va && va <= with.hi, "{a}: {va} outside {with:?}");
                // two values, each off by a few units in the last place of what they are made of
                let most = bound * a.distance(b) + 8e-7;
                assert!((va - vb).abs() <= most, "{a} {b}: {va} {vb}, bound {bound}");
                read += 1;
                below += usize::from(va < without.lo);
            }
        }
    }
    assert!(read == 64_000 && below >= 100, "{read} {below}");
}

/// oracle: along +x both sides rise by 1 and the cleft's width falls by the fade. With the sides equal the
/// value is `x − (kc + Z)/6`, so it rises by `1 + K S'/6`; in the middle of the fade `S' = 1.5/(to − from)`.
/// The bound has to hold there and at least nine tenths of its share for the cleft have to be reached.
#[test]
fn the_slope_bound_is_nearly_reached_with_an_added_length() {
    let (wide, from, to) = (0.2_f32, 0.5_f32, 0.6_f32);
    let mut j = sample(&mut Lcg(89));
    for s in &mut j.sides {
        s.width = 0.0;
        s.swell.amount = 0.0;
        s.point = Vec3::ZERO;
    }
    // the share stays full: both sides have gone some 500 into the trunk
    (j.cleft.width, j.cleft.full, j.cleft.turn, j.cleft.meet) = (wide, 100.0, 0.05, 0.0);
    j.cleft.fade = BranchFade { from, to };
    let j = longer(&j, [0.0, 0.0, 0.5 * wide]);
    let side = SdfNode::plane(Vec3::X, 0.0);
    let trunk = SdfNode::sphere(1.0).translate(-1000.0, 0.0, 0.0);
    let node = SdfNode::branch_join(trunk, side.clone(), side, j).expect("a join in range");
    let bound = f64::from(eval_lipschitz(&node));
    let (h, mut most, mut read) = (1.0_f32 / 256.0, 0.0_f64, 0);
    for i in 0..=64 {
        let x = 0.45 + 0.2 * i as f32 / 64.0;
        let (a, b) = (Vec3::X * (x - h), Vec3::X * (x + h));
        let steep = f64::from(eval(&node, b) - eval(&node, a)) / f64::from(b.x - a.x);
        // two values, each off by less than 8 units of 2^-24
        assert!(
            steep <= bound + 16.0 * 2.0_f64.powi(-24) / f64::from(2.0 * h),
            "{x}: {steep} over {bound}"
        );
        most = most.max(steep);
        read += 1;
    }
    let want = 1.0 + f64::from(wide) * 1.5 / f64::from(to - from) / 6.0;
    assert!(
        (most - want).abs() < 0.01,
        "steepest {most}, closed form {want}"
    );
    assert!(
        read == 65 && most - 1.0 >= 0.9 * (bound - 1.0),
        "{most} of {bound}"
    );
}

/// Every route that gives a value for this node, with the lengths added, against the f64 law at places where
/// the cleft is closed and what is added shows.
#[test]
fn every_route_adds_the_length_in_a_closed_cleft() {
    // quarters to and fro: exact at the places used, and deep enough to leave the native recursion
    let deep = |mut n: SdfNode| {
        for i in 0..600 {
            let d = if i % 2 == 0 { 0.25 } else { -0.25 };
            n = n.translate(d, 0.0, 0.0);
        }
        n
    };
    let point = |n: &SdfNode, p: Vec3| {
        let v = eval_interval(n, Vec3Interval::from_bounds(p, p));
        assert!(v.hi - v.lo < 1e-4, "{p}: {v:?}");
        v.lo.midpoint(v.hi)
    };
    let mut g = Lcg(97);
    let mut seen = [0_u32; 4];
    for _ in 0..40 {
        let j = sample(&mut g);
        let extra = [g.range(0.01, 0.1), g.range(0.01, 0.1), g.range(0.01, 0.1)];
        let flat = node(&longer(&j, extra));
        let (under, twice) = (deep(flat.clone()), flat.clone().scale(2.0));
        let extra = extra.map(f64::from);
        let mut without = extra;
        without[2] = 0.0;
        for _ in 0..100 {
            let Some(p) = near_the_crease(&mut g, &j, extra, 0.02) else {
                continue;
            };
            let p = (p * 4096.0).round() / 4096.0;
            let (want, parts) = law_with(&j, extra, p.as_dvec3());
            let gain = law_with(&j, without, p.as_dvec3()).0 - want;
            if parts.width > 0.0 || gain < 1e-3 {
                continue;
            }
            for (n, got) in seen.iter_mut().zip([
                eval(&flat, p),
                eval(&under, p),
                0.5 * eval(&twice, 2.0 * p),
                point(&flat, p),
            ]) {
                assert!(
                    (f64::from(got) - want).abs() < 5e-5,
                    "{p}: {got} for {want}"
                );
                *n += 1;
            }
        }
    }
    assert!(seen.iter().all(|&n| n >= 1000), "places per route {seen:?}");
}
