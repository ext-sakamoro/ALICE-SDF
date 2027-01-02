//! `SdfNode::BentSectionStack`: flat sections along a middle line that is straight, bends once and
//! is straight again, closed by a plane at both ends.
//!
//! oracle (f64, written out here, never the crate's own function):
//! - round sections of one radius make a tube round a line of two straights and an arc, so the
//!   distance to the skin is `| distance to the line − r |`: a closed form, straight and bent
//! - each end is `−C(−d, −p; k)`, `C(a, b; k) = min(a, b) − k max(1 − |a − b|/k, 0)³/6`, `p` the
//!   distance to the end plane of the straight part
//! - unlike sections: the skin `S(h, f)` sampled as a net and narrowed round the best places. The net
//!   is checked against the closed form of the bent tube before it judges anything
//!
//! Author: Moroya Sakamoto
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
#![allow(
    clippy::disallowed_methods,
    reason = "the judge is the platform's own sin, cos, powf and hypot in f64, not the crate's kernels"
)]

use alice_sdf::eval::eval;
use alice_sdf::interval::{eval_interval, eval_lipschitz, Vec3Interval};
use alice_sdf::primitives::{BentSectionStackData, SoftFar};
use alice_sdf::types::{BentLine, BentSectionStack, BentSectionStackError, SdfNode, SectionRow};
use glam::{DVec3, Vec3};
use std::f64::consts::PI;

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
    /// a place in the box that holds every body below, bent or not
    fn place(&mut self) -> Vec3 {
        Vec3::new(
            self.range(-3.0, 3.0),
            self.range(-1.5, 7.0),
            self.range(-3.0, 6.0),
        )
    }
}

/// What the constructor takes, kept beside the node so the oracle reads the same numbers
#[derive(Clone)]
struct Body {
    rows: Vec<[f32; 4]>,
    first: f32,
    spacing: f32,
    exponent: f32,
    line: BentLine,
    lowest: f32,
    highest: f32,
    end_join: f32,
    reach: [f32; 2],
    inward: f32,
    rest: [f32; 2],
}

impl Body {
    fn build(&self) -> Result<BentSectionStack, BentSectionStackError> {
        BentSectionStack::from_data(BentSectionStackData {
            rows: self
                .rows
                .iter()
                .map(|r| SectionRow {
                    half_width: r[0],
                    front: r[1],
                    back: r[2],
                    middle: r[3],
                })
                .collect(),
            first: self.first,
            spacing: self.spacing,
            exponent: self.exponent,
            line: self.line,
            lowest: self.lowest,
            highest: self.highest,
            end_join: self.end_join,
            reach: self.reach,
            inward: self.inward,
            rest: self.rest,
            soft: None,
        })
    }
    fn node(&self) -> SdfNode {
        SdfNode::BentSectionStack(Box::new(self.build().expect("a valid stack")))
    }
}

/// A round tube of radius 1 from height 0 to 5; the bend starts at 3.5 and is 1.5 long
fn tube(angle: f32) -> Body {
    Body {
        rows: vec![[1.0, 1.0, -1.0, 0.0]; 13],
        first: -0.5,
        spacing: 0.5,
        exponent: 2.0,
        line: BentLine {
            start: 3.5,
            length: 1.5,
            angle,
            ease: 0.0,
            depth: 0.0,
        },
        lowest: 0.0,
        highest: 5.0,
        end_join: 0.6,
        reach: [0.7; 2],
        inward: 0.0,
        rest: [0.0, 0.0],
    }
}

/// Unlike sections with a waist, front and back of their own, exponent 2.25, soft ends of the bend
fn waisted(angle: f32) -> Body {
    let row = |i: usize| {
        let y = f64::from(-0.5 + 0.5 * i as f32);
        let w = 1.1 - 0.35 * (-(y - 2.4).powi(2)).exp();
        let m = 0.1 * (0.8 * y).sin();
        [
            w as f32,
            (m + 0.75 * w + 0.05) as f32,
            (m - 0.65 * w) as f32,
            m as f32,
        ]
    };
    Body {
        rows: (0..13).map(row).collect(),
        exponent: 2.25,
        line: BentLine {
            start: 3.5,
            length: 1.5,
            angle,
            ease: 0.1,
            depth: 0.0,
        },
        rest: [0.1, 0.1],
        ..tube(0.0)
    }
}

fn cubic(a: f64, b: f64, k: f64) -> f64 {
    let h = (1.0 - (a - b).abs() / k).max(0.0);
    a.min(b) - k * h * h * h / 6.0
}

/// Distance to the end plane that closes the straight part, the larger of the two
fn planes(b: &Body, p: DVec3) -> f64 {
    let (start, len, a) = line(b);
    let up = p.y - f64::from(b.highest);
    if a == 0.0 {
        return up.max(f64::from(b.lowest) - p.y);
    }
    // the soft line's own end, from where it is straight again
    let after = len + f64::from(b.line.ease) / 2.0;
    let (y, z, _) = line_at(b, after);
    let along = DVec3::new(0.0, -a.cos(), a.sin());
    up.max((p - DVec3::new(0.0, y, z)).dot(along) - (start - after - f64::from(b.lowest)))
}

fn line(b: &Body) -> (f64, f64, f64) {
    (
        f64::from(b.line.start),
        f64::from(b.line.length),
        f64::from(b.line.angle),
    )
}

/// Nearest place of the bent line (dead ends of the bend) between its two rims: the distance across
/// the line and how far past the rim
fn from_line(b: &Body, p: DVec3) -> f64 {
    let (start, len, a) = line(b);
    let (top, low) = (
        f64::from(b.highest + b.reach[1]),
        f64::from(b.lowest - b.reach[0]),
    );
    // how far from a round tube's piece: across it, and past its open rim if there is one
    let piece = |across: f64, past: f64| {
        let d = across - 1.0;
        if past > 0.0 {
            d.hypot(past)
        } else {
            d.abs()
        }
    };
    if a == 0.0 {
        return piece(p.x.hypot(p.z), (p.y - top).max(low - p.y));
    }
    let r = len / a;
    // each piece counts only for places that stand square to it; the rims count always
    let mut best = f64::INFINITY;
    if p.y >= start {
        best = best.min(piece(p.x.hypot(p.z), p.y - top));
    }
    let (vy, vz) = (start - p.y, r - p.z);
    let turn = vy.atan2(vz);
    if (0.0..=a).contains(&turn) {
        best = best.min(piece(p.x.hypot(r - vy.hypot(vz)), 0.0));
    }
    let end = DVec3::new(0.0, start - r * a.sin(), r * (1.0 - a.cos()));
    let along = DVec3::new(0.0, -a.cos(), a.sin());
    let s = (p - end).dot(along);
    if s >= 0.0 {
        let q = p - end - along * s;
        best = best.min(piece(q.length(), s - (start - len - low)));
    }
    best
}

/// inside the round tube: nearer to the line than the radius
fn inside_tube(b: &Body, p: DVec3) -> bool {
    let (start, len, a) = line(b);
    let r = if a == 0.0 { f64::INFINITY } else { len / a };
    let straight = p.y >= start || a == 0.0;
    if straight {
        return p.x.hypot(p.z) < 1.0;
    }
    let (vy, vz) = (start - p.y, r - p.z);
    if (0.0..=a).contains(&vy.atan2(vz)) {
        return p.x.hypot(r - vy.hypot(vz)) < 1.0;
    }
    let end = DVec3::new(0.0, start - r * a.sin(), r * (1.0 - a.cos()));
    let along = DVec3::new(0.0, -a.cos(), a.sin());
    let s = (p - end).dot(along);
    s >= 0.0 && (p - end - along * s).length() < 1.0
}

fn tube_value(b: &Body, p: DVec3) -> f64 {
    let d = from_line(b, p) * if inside_tube(b, p) { -1.0 } else { 1.0 };
    -cubic(-d, -planes(b, p), f64::from(b.end_join))
}

#[test]
fn a_round_tube_straight_and_bent_is_the_closed_form() {
    let ends = [[0.7f32, 0.7], [0.7, 1.7], [1.9, 0.6]];
    for (angle, reach) in [0.0f32, 0.4, 0.9]
        .into_iter()
        .flat_map(|a| ends.map(|r| (a, r)))
    {
        let b = Body {
            reach,
            ..tube(angle)
        };
        let node = b.node();
        let mut g = Lcg(11);
        let mut zones = [0usize; 5];
        let mut worst = (0.0f64, Vec3::ZERO);
        for _ in 0..20_000 {
            let p = g.place();
            let q = p.as_dvec3();
            let want = tube_value(&b, q);
            let e = (f64::from(eval(&node, p)) - want).abs();
            if e > worst.0 {
                worst = (e, p);
            }
            let (d, pl) = (from_line(&b, q), planes(&b, q));
            zones[usize::from(!inside_tube(&b, q))] += 1;
            zones[2] += usize::from(pl > 0.0);
            zones[3] += usize::from((d - pl).abs() < f64::from(b.end_join));
            zones[4] += usize::from(d < 0.1);
        }
        println!(
            "angle {angle}: inside, outside, past an end, in the join, near the skin {zones:?}"
        );
        for (i, n) in zones.iter().enumerate() {
            assert!(*n >= 200, "angle {angle}: zone {i} holds {n} places");
        }
        assert!(
            worst.0 < 2e-5,
            "angle {angle}: {} at {:?}",
            worst.0,
            worst.1
        );
    }
}

// ---- a net of the skin, for sections that have no closed form ----

fn weights(t: f64) -> [f64; 3] {
    [
        0.5 * (0.5 - t) * (0.5 - t),
        0.75 - t * t,
        (0.5 + t) * (0.5 + t) / 2.0,
    ]
}

/// the rate at an eased end runs from 0 to 1 as `u²(3 − 2u)`; this is its integral
fn eased(x: f64, e: f64) -> f64 {
    if e <= 0.0 || x >= e / 2.0 {
        return x.max(0.0);
    }
    if x <= -e / 2.0 {
        return 0.0;
    }
    let u = x / e + 0.5;
    e * (u * u * u - 0.5 * u.powi(4))
}

fn row_at(b: &Body, y: f64) -> [f64; 4] {
    let n = b.rows.len();
    let (first, step) = (f64::from(b.first), f64::from(b.spacing));
    let (lo, hi) = (first + 0.5 * step, first + (n as f64 - 1.5) * step);
    let rest = b.rest.map(f64::from);
    let y = if y < f64::midpoint(lo, hi) {
        lo + eased(y - lo, rest[0])
    } else {
        hi - eased(hi - y, rest[1])
    };
    let u = (y - first) / step;
    let i = (u.round() as usize).clamp(1, n - 2);
    let w = weights(u - i as f64);
    let mut out = [0.0; 4];
    for (k, o) in out.iter_mut().enumerate() {
        *o = (0..3).map(|j| w[j] * f64::from(b.rows[i + j - 1][k])).sum();
    }
    out
}

/// the middle line at the way `s` below the bend's start: height, depth, angle (Simpson's rule)
fn line_at(b: &Body, s: f64) -> (f64, f64, f64) {
    let (start, len, a) = line(b);
    let e = f64::from(b.line.ease);
    let angle = |t: f64| {
        a / len
            * if t < len / 2.0 {
                eased(t, e)
            } else {
                len - eased(len - t, e)
            }
    };
    let from = -e / 2.0;
    if s <= from {
        return (start - s, 0.0, 0.0);
    }
    let n = 400;
    let h = (s - from) / f64::from(n);
    let (mut c, mut z) = (0.0, 0.0);
    for i in 0..=n {
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        let t = angle(from + h * f64::from(i));
        c += w * t.cos();
        z += w * t.sin();
    }
    (start - from - c * h / 3.0, z * h / 3.0, angle(s))
}

/// the skin at the height `y` along the line and the angle `f` round the section, with its height
fn sheet(b: &Body, rows: usize, turns: usize) -> Vec<Vec<DVec3>> {
    let (top, low) = (
        f64::from(b.highest + b.reach[1]),
        f64::from(b.lowest - b.reach[0]),
    );
    (0..=rows)
        .map(|i| {
            let y = low + (top - low) * i as f64 / rows as f64;
            level(
                b,
                y,
                &(0..=turns)
                    .map(|j| PI * j as f64 / turns as f64)
                    .collect::<Vec<_>>(),
            )
        })
        .collect()
}

fn level(b: &Body, y: f64, turns: &[f64]) -> Vec<DVec3> {
    let r = row_at(b, y);
    let (ly, lz, a) = line_at(b, f64::from(b.line.start) - y);
    let e = f64::from(b.exponent);
    turns
        .iter()
        .map(|f| {
            let (s, c) = (f.sin().abs(), f.cos());
            let g = (s.powf(e) + c.abs().powf(e)).powf(-1.0 / e);
            let n = r[3] + g * c * if c >= 0.0 { r[1] - r[3] } else { r[3] - r[2] };
            DVec3::new(r[0] * g * s, ly + n * a.sin(), lz + n * a.cos())
        })
        .collect()
}

/// distance to the skin: the net, then every local best narrowed on finer nets of its own
fn net_distance(b: &Body, net: &[Vec<DVec3>], p: DVec3) -> f64 {
    let p = DVec3::new(p.x.abs(), p.y, p.z);
    let (rows, turns) = (net.len() - 1, net[0].len() - 1);
    let (top, low) = (
        f64::from(b.highest + b.reach[1]),
        f64::from(b.lowest - b.reach[0]),
    );
    let d2 = |i: usize, j: usize| net[i][j].distance_squared(p);
    let mut best = f64::INFINITY;
    for i in 0..=rows {
        for j in 0..=turns {
            let d = d2(i, j);
            let lowest = (i.saturating_sub(1)..=(i + 1).min(rows))
                .all(|k| (j.saturating_sub(1)..=(j + 1).min(turns)).all(|l| d <= d2(k, l)));
            if !lowest || d.sqrt() > best + 0.1 {
                continue;
            }
            let (mut y, mut f) = (
                low + (top - low) * i as f64 / rows as f64,
                PI * j as f64 / turns as f64,
            );
            let (mut hy, mut hf) = ((top - low) / rows as f64, PI / turns as f64);
            let mut here = d;
            for _ in 0..16 {
                let around: Vec<f64> = (-4..=4)
                    .map(|l| (f + hf * f64::from(l) / 4.0).clamp(0.0, PI))
                    .collect();
                let (mut ny, mut nf) = (y, f);
                for k in -4..=4 {
                    let at = (y + hy * f64::from(k) / 4.0).clamp(low, top);
                    for (q, t) in level(b, at, &around).iter().zip(&around) {
                        let v = q.distance_squared(p);
                        if v < here {
                            (here, ny, nf) = (v, at, *t);
                        }
                    }
                }
                (y, f) = (ny, nf);
                hy *= 0.5;
                hf *= 0.5;
            }
            best = best.min(here.sqrt());
        }
    }
    best
}

#[test]
fn unlike_sections_are_the_distance_to_their_own_skin() {
    // the judge first: the net against the closed form
    let b = tube(0.9);
    let net = sheet(&b, 120, 48);
    let mut g = Lcg(3);
    for _ in 0..150 {
        let p = g.place().as_dvec3();
        let e = (net_distance(&b, &net, p) - from_line(&b, p)).abs();
        assert!(e < 1e-5, "the net itself is off by {e} at {p}");
    }
    let mut plant = 0;
    for (angle, reach) in [
        (0.0f32, [0.7f32, 1.4]),
        (0.4, [1.4, 0.7]),
        (0.9, [0.7, 0.7]),
    ] {
        let b = Body {
            reach,
            ..waisted(angle)
        };
        let node = b.node();
        let net = sheet(&b, 120, 48);
        let k = f64::from(b.end_join);
        for _ in 0..400 {
            let p = g.place();
            let q = p.as_dvec3();
            let (d, e) = (net_distance(&b, &net, q), planes(&b, q));
            let got = f64::from(eval(&node, p));
            let want = [-cubic(-d, -e, k), -cubic(d, -e, k)];
            let off = want.map(|w| (got - w).abs());
            assert!(
                off[0].min(off[1]) < 5e-5,
                "angle {angle} at {p}: {got}, {want:?}"
            );
            // a net alone, not narrowed, must be told from the right answer
            let rough = net
                .iter()
                .flatten()
                .map(|s| s.distance(DVec3::new(q.x.abs(), q.y, q.z)));
            plant += usize::from(rough.fold(f64::INFINITY, f64::min) - d > 5e-5);
        }
    }
    assert!(
        plant > 400,
        "the net without narrowing is told apart at {plant} places only"
    );
}

/// Places whose nearest skin lies in the straight run-on past an end plane. The search once had no end here,
/// and the place it held on to was 4e-5 to 0.0027 too far: the value has to be the net's. The net is good to
/// 1e-5 and the search may miss 6.4e-6
#[test]
fn the_nearest_skin_on_a_straight_run_on_is_found() {
    let places: [(f32, [u32; 3]); 12] = [
        (0.4, [0xbe0a_cf00, 0x3f9c_abae, 0x408d_3aef]),
        (0.4, [0x403a_46b9, 0x3f99_e4db, 0x408d_7fec]),
        (0.4, [0x400c_6b26, 0x3f86_98c2, 0x4080_7de8]),
        (0.4, [0x3fe8_f35c, 0x3fc3_8908, 0x40a6_80aa]),
        (0.9, [0x3f73_4071, 0x407d_f84d, 0x40a3_e573]),
        (0.9, [0x3dcc_2260, 0x3f80_1eac, 0x4030_391c]),
        (0.9, [0x3f97_33b8, 0x4033_7fe4, 0x4082_784a]),
        (0.9, [0xbeb3_f478, 0x4087_e536, 0x40a9_e06a]),
        (0.9, [0x4029_6418, 0x4031_0d5e, 0x4082_0d88]),
        (0.9, [0xbeb8_7c50, 0x406e_e0b2, 0x409b_ce68]),
        (0.9, [0x3f6e_ad0c, 0x4082_7bba, 0x40a6_bdd6]),
        (0.9, [0x4002_a262, 0x406d_8742, 0x409c_301e]),
    ];
    let mut by_the_skin = 0;
    for (angle, bits) in places {
        let b = waisted(angle);
        let (node, net, k) = (b.node(), sheet(&b, 120, 48), f64::from(b.end_join));
        let p = Vec3::from_array(bits.map(f32::from_bits));
        let q = p.as_dvec3();
        let (d, e) = (net_distance(&b, &net, q), planes(&b, q));
        let got = f64::from(eval(&node, p));
        let want = [-cubic(-d, -e, k), -cubic(d, -e, k)];
        let off = want.map(|w| (got - w).abs());
        assert!(
            off[0].min(off[1]) < 2e-5,
            "angle {angle} at {p}: {got}, {want:?}"
        );
        // where the end plane alone gives the value, the skin's distance isn't seen
        by_the_skin += usize::from(d > e && off[0] < off[1]);
    }
    assert_eq!(by_the_skin, 11, "places judged by the skin's distance");
}

#[test]
fn the_sign_is_minus_inside_and_plus_outside() {
    let b = waisted(0.9);
    let node = b.node();
    let (mut n, mut m) = (0, 0);
    for i in 1..40 {
        let y = f64::from(b.lowest) + 5.0 * f64::from(i) / 40.0;
        let turns: Vec<f64> = (0..=24).map(|j| PI * f64::from(j) / 24.0).collect();
        let (ly, lz, a) = line_at(&b, f64::from(b.line.start) - y);
        let mid = row_at(&b, y)[3];
        let c = DVec3::new(0.0, ly + mid * a.sin(), lz + mid * a.cos());
        for s in level(&b, y, &turns) {
            if planes(&b, s) > -0.7 {
                continue;
            }
            for (t, inside) in [(0.9, true), (1.1, false)] {
                let v = eval(&node, (c + (s - c) * t).as_vec3());
                assert_eq!(v < 0.0, inside, "{v} at height {y}");
                n += usize::from(inside);
                m += usize::from(!inside);
            }
        }
    }
    assert!(n > 400 && m > 400, "{n} and {m} places");
}

#[test]
fn two_heights_equally_near_give_one_value_without_a_step() {
    // the hollow of the waist, straight body: well outside it two heights compete
    let b = waisted(0.0);
    let node = b.node();
    let net = sheet(&b, 240, 48);
    let mut turned = 0;
    for x in [1.6f32, 2.2, 2.8] {
        let mut last: Option<(f64, f64)> = None;
        for i in 0..400 {
            let y = 1.8 + 1.2 * i as f32 / 400.0;
            let p = Vec3::new(x, y, 0.1);
            let v = f64::from(eval(&node, p));
            assert!(
                (v - net_distance(&b, &net, p.as_dvec3())).abs() < 5e-5,
                "at {p}"
            );
            let near = net
                .iter()
                .flatten()
                .min_by(|s, t| {
                    s.distance(p.as_dvec3())
                        .total_cmp(&t.distance(p.as_dvec3()))
                })
                .expect("a net");
            if let Some((w, h)) = last {
                assert!(
                    (v - w).abs() <= 1.2 / 400.0 + 1e-5,
                    "a step of {} at {p}",
                    v - w
                );
                turned += usize::from((near.y - h).abs() > 0.4);
            }
            last = Some((v, near.y));
        }
    }
    assert!(
        turned >= 1,
        "no place where the nearest height changes over"
    );
}

#[test]
fn slope_is_one_and_reported_as_one() {
    let mut g = Lcg(5);
    let mut largest = 0.0f64;
    for angle in [0.0f32, 0.4, 0.9] {
        let node = waisted(angle).node();
        assert_eq!(eval_lipschitz(&node).to_bits(), 1.0f32.to_bits());
        for _ in 0..20_000 {
            let p = g.place();
            let q = p + Vec3::new(
                g.range(-0.05, 0.05),
                g.range(-0.05, 0.05),
                g.range(-0.05, 0.05),
            );
            let r = f64::from(p.distance(q));
            if r < 0.01 {
                continue;
            }
            largest = largest.max(f64::from((eval(&node, p) - eval(&node, q)).abs()) / r);
        }
    }
    assert!(
        largest > 0.99 && largest < 1.0005,
        "largest slope {largest}"
    );
}

#[test]
fn boxes_hold_every_value() {
    let mut g = Lcg(9);
    let node = waisted(0.9).node();
    let mut n = 0;
    for size in [0.02f32, 0.2, 1.5] {
        for _ in 0..200 {
            let c = g.place();
            let h = Vec3::splat(size / 2.0);
            let v = eval_interval(&node, Vec3Interval::from_bounds(c - h, c + h));
            assert!(
                v.hi - v.lo <= size * 3.0f32.sqrt() + 1e-4,
                "wider than the slope allows"
            );
            for _ in 0..20 {
                let p =
                    c + Vec3::new(g.range(-1.0, 1.0), g.range(-1.0, 1.0), g.range(-1.0, 1.0)) * h;
                let e = eval(&node, p);
                assert!(v.lo <= e && e <= v.hi, "{e} outside {} to {}", v.lo, v.hi);
                n += 1;
            }
        }
    }
    assert_eq!(n, 12_000);
}

#[test]
fn both_sides_are_alike_and_angle_zero_is_the_straight_stack() {
    let mut g = Lcg(21);
    let bent = waisted(0.9).node();
    let straight = waisted(0.0).node();
    let mut hard = waisted(0.0);
    hard.line.ease = 0.0;
    hard.line.length = 0.7;
    let other = hard.node();
    for _ in 0..4_000 {
        let p = g.place();
        let m = Vec3::new(-p.x, p.y, p.z);
        assert_eq!(eval(&bent, p).to_bits(), eval(&bent, m).to_bits(), "{p}");
        // with no angle the bend's other numbers don't exist
        assert_eq!(
            eval(&straight, p).to_bits(),
            eval(&other, p).to_bits(),
            "{p}"
        );
    }
}

/// how fast the skin's direction turns at the lower end of the rows, just above and just below
fn jump_at_the_last_row(rest: f32) -> f64 {
    let mut b = waisted(0.0);
    // rows that still change where they end, well above the end plane's join
    b.lowest = -0.2;
    b.first = 0.9;
    // the first rows hardly change: from the fourth on they run into the waist
    b.rows = b.rows[3..12].to_vec();
    b.highest = 4.9;
    b.rest = [rest, 0.1];
    let node = b.node();
    let end = b.first + 0.5 * b.spacing;
    // the skin's half width by halving, then its slope on both sides of the end
    let width = |y: f32| {
        let (mut lo, mut hi) = (0.2f32, 2.0f32);
        let z = row_at(&b, f64::from(y))[3] as f32;
        for _ in 0..40 {
            let m = f32::midpoint(lo, hi);
            if eval(&node, Vec3::new(m, y, z)) < 0.0 {
                lo = m;
            } else {
                hi = m;
            }
        }
        f64::from(f32::midpoint(lo, hi))
    };
    let slope = |a: f32, c: f32| (width(c) - width(a)) / f64::from(c - a);
    (slope(end, end + 0.01) - slope(end - 0.01, end)).abs()
}

#[test]
fn the_rows_come_to_rest_without_a_corner() {
    let (dead, soft) = (jump_at_the_last_row(0.0), jump_at_the_last_row(0.1));
    assert!(dead > 0.02, "the plant doesn't show: {dead}");
    assert!(soft < dead / 2.5, "rest {soft} against dead stop {dead}");
}

#[test]
fn every_refusal_has_its_name() {
    use BentSectionStackError as E;
    let mut seen = 0;
    let mut refuse = |change: &dyn Fn(&mut Body), want: fn(&E) -> bool, name: &str| {
        let mut b = waisted(0.9);
        change(&mut b);
        match b.build() {
            Ok(_) => panic!("{name}: accepted"),
            Err(e) => assert!(want(&e), "{name}: {e:?}"),
        }
        seen += 1;
    };
    refuse(
        &|b| b.rows.truncate(3),
        |e| matches!(e, E::TooFewRows { .. }),
        "rows",
    );
    refuse(
        &|b| b.spacing = 0.0,
        |e| matches!(e, E::Spacing { .. }),
        "spacing",
    );
    refuse(
        &|b| b.line.length = 0.0,
        |e| matches!(e, E::BendLength { .. }),
        "length",
    );
    refuse(
        &|b| b.end_join = 0.0,
        |e| matches!(e, E::EndJoin { .. }),
        "join",
    );
    refuse(
        &|b| b.exponent = 1.9,
        |e| matches!(e, E::Exponent { .. }),
        "exponent below 2",
    );
    refuse(
        &|b| b.exponent = 4.1,
        |e| matches!(e, E::Exponent { .. }),
        "exponent over 4",
    );
    refuse(
        &|b| b.rows[4][0] = 0.0,
        |e| matches!(e, E::Row { index: 4 }),
        "width",
    );
    refuse(
        &|b| b.rows[4][3] = b.rows[4][1],
        |e| matches!(e, E::Row { index: 4 }),
        "middle in front",
    );
    refuse(
        &|b| b.rows[4][3] = b.rows[4][2],
        |e| matches!(e, E::Row { index: 4 }),
        "middle behind",
    );
    refuse(
        &|b| b.line.ease = 1.6,
        |e| matches!(e, E::BendEase { .. }),
        "ease over the length",
    );
    refuse(
        &|b| b.rest[0] = 1.1,
        |e| matches!(e, E::Rest { .. }),
        "rest past the next knot",
    );
    refuse(
        &|b| b.line.angle = 2.6,
        |e| matches!(e, E::BendTooTight { .. }),
        "radius under the depth",
    );
    refuse(
        &|b| b.highest = b.lowest,
        |e| matches!(e, E::Ends { .. }),
        "ends exchanged",
    );
    refuse(
        &|b| b.reach[0] = 0.59,
        |e| matches!(e, E::Reach { end: 0, .. }),
        "sections end within the join below",
    );
    refuse(
        &|b| b.reach[1] = 0.59,
        |e| matches!(e, E::Reach { end: 1, .. }),
        "sections end within the join above",
    );
    refuse(
        &|b| b.inward = -0.1,
        |e| matches!(e, E::Inward { .. }),
        "inward below 0",
    );
    refuse(
        &|b| b.inward = 5.0,
        |e| matches!(e, E::LeastHeight { .. }),
        "no height left inward",
    );
    refuse(
        &|b| b.rows[2][1] = f32::NAN,
        |e| matches!(e, E::NotFinite),
        "a number that isn't one",
    );
    refuse(
        &|b| b.line.angle = f32::INFINITY,
        |e| matches!(e, E::NotFinite),
        "no finite angle",
    );
    refuse(
        &|b| b.line.angle = -0.1,
        |e| matches!(e, E::BendAngle { .. }),
        "bent the other way",
    );
    refuse(
        &|b| b.lowest = 2.0,
        |e| matches!(e, E::Ends { .. }),
        "the lower end inside the bend",
    );
    refuse(
        &|b| b.highest = 3.52,
        |e| matches!(e, E::Ends { .. }),
        "the upper end inside the bend's ease",
    );
    assert_eq!(seen, 22);
}

/// Four equal round sections of half width `w` on a straight line, one high
fn wide(w: f32) -> Body {
    Body {
        rows: vec![[w, w, -w, 0.0]; 4],
        first: -1.5,
        spacing: 1.0,
        line: BentLine {
            start: 0.0,
            length: 1.0,
            angle: 0.0,
            ease: 0.0,
            depth: 0.0,
        },
        lowest: -0.5,
        highest: 0.5,
        end_join: 0.1,
        reach: [0.1; 2],
        ..tube(0.0)
    }
}

/// The same height; the sections go from one width to twice that within three rows a `spacing` apart. The rows
/// stand still from `spacing` above and below the middle on and the sections end 0.6 from it, so a body that is to
/// be taken needs a spacing of 0.6 or less
fn steep(spacing: f32) -> Body {
    Body {
        rows: [1.0f32, 1.0, 2.0, 2.0].map(|w| [w, w, -w, 0.0]).to_vec(),
        first: -1.5 * spacing,
        spacing,
        ..wide(1.0)
    }
}

/// What 64-bit numbers can't halve finely enough is refused when the stack is made, not found out by a search
/// that doesn't come back. Nothing is evaluated here, so the test can't hang.
///
/// The limits by hand: the width may be `2^24` times the height 1. The slope of `steep` is at most
/// `1 + 1/spacing` and its farthest height 0.6. The product may be `2^24 = 1.678e7`: a spacing of `3.6e-8` gives
/// `1.667e7`, 0.993 of it, and `3.5e-8` gives `1.714e7`, 1.022 of it. `steep(0.5)` gives 1.8, a body as they come
#[test]
fn what_the_numbers_cannot_resolve_is_refused_by_name() {
    let limit = 16_777_216.0_f32;
    for taken in [wide(1.0), wide(limit), steep(0.5), steep(3.6e-8)] {
        if let Err(e) = taken.build() {
            panic!("refused: {e}");
        }
    }
    let refused = [
        (wide(limit.next_up()), "too wide"),
        (wide(1.0e24), "too wide"),
        // the depth of the line and a section behind it count as well
        (
            Body {
                line: BentLine {
                    depth: 1.0e24,
                    ..wide(1.0).line
                },
                ..wide(1.0)
            },
            "too wide",
        ),
        // the depth alone: the sections lie round the line and are 16 across, but far out their places are coarse
        (
            Body {
                rows: vec![[1.0, 3.0e7 + 8.0, 3.0e7 - 8.0, 3.0e7]; 4],
                line: BentLine {
                    depth: 3.0e7,
                    ..wide(1.0).line
                },
                ..wide(1.0)
            },
            "too wide",
        ),
        (steep(3.5e-8), "too steep"),
        // far from the origin the same slope is too much: the heights lie farther apart there
        (
            Body {
                first: 1_048_576.0,
                spacing: 1.0 / 1_073_741_824.0,
                lowest: 1_048_575.5,
                highest: 1_048_576.5,
                ..steep(1.0)
            },
            "too steep",
        ),
        // wholly behind the line of a bend: any radius passes, and the skin is stretched by the depth
        (
            Body {
                rows: vec![[1.0, -3.0e7, -3.0e7 - 8.0, -3.0e7 - 4.0]; 13],
                ..tube(1.5)
            },
            "too steep",
        ),
    ];
    for (i, (body, why)) in refused.iter().enumerate() {
        match body.build() {
            Ok(_) => panic!("{i}: accepted"),
            Err(e) => assert!(e.to_string().contains(why), "{i}: {e}"),
        }
    }
}

/// The same limit where a stored body is read
#[test]
fn a_stored_stack_too_wide_to_resolve_is_refused() {
    use alice_sdf::io::{from_json_string, to_json_string};
    use alice_sdf::types::SdfTree;
    let text = to_json_string(&SdfTree::new(wide(16_777_216.0).node())).expect("written");
    from_json_string(&text).expect("the limit itself is read");
    let wider = text.replace("\"half_width\": 16777216.0", "\"half_width\": 16777218.0");
    assert_ne!(wider, text, "the width is in the text");
    let said = from_json_string(&wider).expect_err("refused").to_string();
    assert!(said.contains("too wide"), "{said}");
}

/// Both ends of the sections are sums; past the largest number they are none, and the refusal says that
#[test]
fn ends_past_the_largest_number_are_refused_as_no_numbers() {
    let far = Body {
        lowest: -3.0e38,
        reach: [3.0e38, 0.1],
        ..wide(1.0)
    };
    let e = far.build().expect_err("refused");
    assert!(matches!(e, BentSectionStackError::NotFinite), "{e:?}");
}

#[test]
fn degenerate_places_give_a_number() {
    let b = waisted(0.9);
    let node = b.node();
    let r = f64::from(b.line.length / b.line.angle);
    let start = f64::from(b.line.start);
    let mut n = 0;
    for p in [
        DVec3::new(0.0, start, 0.0),
        DVec3::new(0.0, start, r), // the bend's own centre
        DVec3::new(0.0, f64::from(b.lowest), 0.0),
        DVec3::new(0.0, f64::from(b.highest), 0.0),
        DVec3::new(1.0e4, 0.0, 0.0),
        DVec3::new(0.0, -1.0e4, 1.0e4),
    ] {
        let v = f64::from(eval(&node, p.as_vec3()));
        let net = sheet(&b, 120, 48);
        let (d, e) = (net_distance(&b, &net, p), planes(&b, p));
        let k = f64::from(b.end_join);
        let limit = 5e-5 + 4.0e-7 * p.length();
        let off = [-cubic(-d, -e, k), -cubic(d, -e, k)].map(|w| (v - w).abs());
        assert!(off[0].min(off[1]) < limit, "{v} at {p}, off by {off:?}");
        n += 1;
    }
    assert_eq!(n, 6);
}

/// How far the body's lower part (from the bend's first place to the lower end) stays under the
/// upper plane: walked along the soft line in small steps, every section all round, rows as they are
fn least_height(b: &Body) -> f64 {
    let turns: Vec<f64> = (0..=180).map(|j| PI * f64::from(j) / 180.0).collect();
    let first = f64::from(b.line.start) + f64::from(b.line.ease) / 2.0;
    let mut least = f64::INFINITY;
    for i in 0..=4_000 {
        let y = first + (f64::from(b.lowest) - first) * f64::from(i) / 4_000.0;
        for s in level(b, y, &turns) {
            least = least.min(f64::from(b.highest) - s.y);
        }
    }
    least
}

#[test]
fn the_least_height_is_read_from_the_soft_line() {
    // all rows alike, so the largest depth over all rows is the depth at every height
    let mut n = 0;
    for (angle, ease) in [(0.9f32, 0.0f32), (0.9, 0.6), (1.3, 0.0), (1.3, 0.6)] {
        let mut b = tube(angle);
        b.line.ease = ease;
        let least = least_height(&b);
        assert!(least > 0.8, "the scene leaves {least}");
        // a named inward length just under and just over what is left
        b.inward = (least - f64::from(b.end_join) - 0.002) as f32;
        assert!(
            b.build().is_ok(),
            "angle {angle}, ease {ease}: refused with {least} left"
        );
        b.inward += 0.004;
        assert!(
            matches!(b.build(), Err(BentSectionStackError::LeastHeight { .. })),
            "angle {angle}, ease {ease}: accepted with too little left of {least}"
        );
        n += 1;
    }
    assert_eq!(n, 4);
    // the scene must tell the soft line from the dead one
    let (mut dead, mut soft) = (tube(1.3), tube(1.3));
    dead.line.ease = 0.0;
    soft.line.ease = 0.6;
    let apart = (least_height(&dead) - least_height(&soft)).abs();
    assert!(apart > 0.01, "soft and dead ends differ by {apart} only");
}

#[test]
fn a_length_inward_is_named_and_changes_no_value() {
    let mut g = Lcg(31);
    let plain = waisted(0.9).node();
    let mut b = waisted(0.9);
    b.inward = 0.2;
    let named = b.node();
    for _ in 0..2_000 {
        let p = g.place();
        assert_eq!(eval(&plain, p).to_bits(), eval(&named, p).to_bits(), "{p}");
    }
}

#[test]
fn the_sections_run_on_by_their_reach() {
    // over the rim the sign changes; with the reach over the join's width no step is left
    let b = tube(0.9);
    let node = b.node();
    let mut largest = 0.0f64;
    let mut n = 0;
    for i in 0..60 {
        let x = 0.9 + 0.2 * i as f32 / 60.0;
        let mut last = None;
        for j in 0..600 {
            let y = 5.0 + 1.5 * j as f32 / 600.0;
            let v = eval(&node, Vec3::new(x, y, 0.0));
            if let Some(w) = last {
                let step: f32 = v - w;
                largest = largest.max(f64::from(step.abs()) / (1.5 / 600.0));
                n += 1;
            }
            last = Some(v);
        }
    }
    assert_eq!(n, 60 * 599);
    assert!(largest < 1.002, "slope {largest} over the rim");
}

/// Each end keeps the length that was named for it: exchanged, or with one of the two for both, there are places
/// whose value is another
#[test]
fn each_end_has_its_own_reach() {
    for angle in [0.0f32, 0.9] {
        let with = |reach| {
            Body {
                reach,
                ..tube(angle)
            }
            .node()
        };
        let named = with([0.7, 1.7]);
        for (other, name) in [
            ([1.7f32, 0.7f32], "exchanged"),
            ([0.7, 0.7], "the lower for both"),
            ([1.7, 1.7], "the upper for both"),
        ] {
            let other = with(other);
            let mut g = Lcg(83);
            let differ = (0..20_000)
                .filter(|_| {
                    let p = g.place();
                    (eval(&named, p) - eval(&other, p)).abs() > 1e-3
                })
                .count();
            assert!(
                differ > 200,
                "angle {angle}, {name}: {differ} places differ"
            );
        }
    }
}

/// The tube with everything that is a length times `scale`; the end join is 0.825 before it
fn scaled(scale: f32, end: usize, reach: f32) -> Body {
    let b = tube(0.0);
    let mut both = [scale; 2];
    both[end] = reach * scale;
    Body {
        rows: b.rows.iter().map(|r| r.map(|v| v * scale)).collect(),
        first: b.first * scale,
        spacing: b.spacing * scale,
        line: BentLine {
            start: b.line.start * scale,
            length: b.line.length * scale,
            ..b.line
        },
        lowest: b.lowest * scale,
        highest: b.highest * scale,
        end_join: 0.825 * scale,
        reach: both,
        ..b
    }
}

/// How short an end may be: the step `k (1 - r/k)^3 / 6` left past the rim is at most `r 2^-24`. With 0.82 on 0.825
/// it is 3.71e-8 of `k` against 5.92e-8, with 0.81 it is 1.00e-6: worked out by hand, at any scale alike
#[test]
fn an_end_may_be_shorter_than_the_join_by_one_last_place_of_the_value() {
    use BentSectionStackError as E;
    for scale in [1.0f32, 1.3, 100.0] {
        for end in [0, 1] {
            let E::Reach { end: named, least } = scaled(scale, end, 0.81)
                .build()
                .expect_err("a step is left")
            else {
                panic!("scale {scale}, end {end}: refused for another reason");
            };
            assert_eq!(named, end, "scale {scale}");
            assert!(
                least > 0.8191 * scale && least < 0.8192 * scale,
                "scale {scale}: {least}"
            );
            // the length the refusal names is taken, one a ten-thousandth shorter isn't
            let mut at_least = scaled(scale, end, 1.0);
            at_least.reach[end] = least;
            assert!(at_least.build().is_ok(), "scale {scale}, end {end}");
            at_least.reach[end] = least * 0.9999;
            assert!(at_least.build().is_err(), "scale {scale}, end {end}");

            let b = scaled(scale, end, 0.82);
            let node = b.node();
            let (inside, outside) = (0.999_999 * scale, 1.000_001 * scale);
            let mut read = 0;
            for i in 0..200 {
                // from the rim on, up to where the join ends
                let up = (0.820_01 + 0.004_9 * i as f32 / 200.0) * scale;
                let y = if end == 0 { -up } else { b.highest + up };
                let [v, w] = [inside, outside].map(|x| eval(&node, Vec3::new(x, y, 0.0)));
                let apart = v.to_bits().abs_diff(w.to_bits());
                assert!(apart <= 1, "scale {scale}, end {end}, {up}: {v} and {w}");
                read += 1;
            }
            assert_eq!(read, 200);
        }
    }
}

/// Over a box the step past the rim is added on both sides: `r` close under 1, where it is most of a last place
#[test]
fn the_estimate_over_a_box_holds_the_step_past_the_rim() {
    let (k, r) = (0.987f32, 0.9801f32);
    let node = Body {
        end_join: k,
        reach: [1.2, r],
        ..tube(0.0)
    }
    .node();
    let step = f64::from(k) * (1.0 - f64::from(r) / f64::from(k)).powi(3) / 6.0;
    assert!(step > 5e-8, "{step}");
    let mut g = Lcg(89);
    let mut n = 0;
    for _ in 0..2_000 {
        let c = Vec3::new(g.range(0.99, 1.01), 5.0 + g.range(0.981, 0.986), 0.0);
        let h = Vec3::splat(g.range(1e-6, 1e-5));
        let over = Vec3Interval::from_bounds(c - h, c + h);
        let v = eval_interval(&node, over);
        let m = Vec3::new(over.x.midpoint(), over.y.midpoint(), over.z.midpoint());
        let half = DVec3::new(
            f64::from(over.x.width()),
            f64::from(over.y.width()),
            f64::from(over.z.width()),
        )
        .length()
            / 2.0;
        let at = f64::from(eval(&node, m));
        // the half diagonal is a 32-bit number: a ten-millionth of it is its rounding
        let need = half * (1.0 - 2e-7) + step;
        assert!(
            f64::from(v.hi) - at >= need && at - f64::from(v.lo) >= need,
            "{c}: {} to {} round {at}, {need} is needed",
            v.lo,
            v.hi
        );
        n += 1;
    }
    assert_eq!(n, 2_000);
}

/// A straight body whose half width still grows by 2 for each unit of height past one end plane, from 1 at the
/// plane up to 5; the rows end 2.25 past it
fn flaring(end: usize) -> Body {
    let row = |i: usize| {
        let y = -2.5 + 0.5 * i as f32;
        let past = if end == 0 { -y } else { y - 5.0 };
        [1.0 + 2.0 * past.clamp(0.0, 2.0), 1.0, -1.0, 0.0]
    };
    Body {
        rows: (0..21).map(row).collect(),
        first: -2.5,
        reach: [3.0; 2],
        ..tube(0.0)
    }
}

#[test]
fn rows_that_go_on_past_the_rim_are_refused() {
    use BentSectionStackError as E;
    for end in [0, 1] {
        let b = flaring(end);
        assert!(b.build().is_ok(), "end {end}: at rest at the rim");
        for reach in [0.7f32, 1.0, 1.9] {
            let mut short = b.clone();
            short.reach[end] = reach;
            assert_eq!(short.build().expect_err("it leans"), E::Rim { end });
            // the other end's sections are at rest: its own reach may be as short
            let mut other = b.clone();
            other.reach[1 - end] = reach;
            assert!(other.build().is_ok(), "end {end}, reach {reach}");
        }
        // at rest at the rim: no step where the sign changes past it
        let node = b.node();
        let (mut largest, mut both) = (0.0f64, [0, 0]);
        for i in 0..60 {
            let y = if end == 0 {
                -3.0 - 0.02 * i as f32
            } else {
                8.0 + 0.02 * i as f32
            };
            let mut last: Option<f32> = None;
            for j in 0..600 {
                let x = 4.9 + 0.2 * j as f32 / 600.0;
                let v = eval(&node, Vec3::new(x, y, 0.0));
                if let Some(w) = last {
                    largest = largest.max(f64::from((v - w).abs()) / (0.2 / 600.0));
                }
                both[usize::from(x > 5.0)] += 1;
                last = Some(v);
            }
        }
        assert!(
            both[0] > 1_000 && both[1] > 1_000,
            "{both:?} places on the two sides"
        );
        assert!(largest < 1.02, "slope {largest} across the rim's line");
    }
}

#[test]
fn the_box_of_a_thickened_stack_follows_rows_that_still_change_past_the_plane() {
    use alice_sdf::tight_aabb::compute_tight_aabb;
    let mut g = Lcg(79);
    for end in [0, 1] {
        let node = flaring(end).node().round(0.9);
        let o = compute_tight_aabb(&node);
        let (mut inside, mut wide) = (0, 0);
        for _ in 0..60_000 {
            let up = g.range(-0.5, 1.2);
            let y = if end == 0 { -up } else { 5.0 + up };
            let p = Vec3::new(g.range(0.0, 6.0), y, g.range(-2.5, 2.5));
            if eval(&node, p) <= 0.0 {
                let held = p.cmpge(o.min).all() && p.cmple(o.max).all();
                assert!(held, "{p} outside {o:?}");
                inside += 1;
                // over the half width at the plane and three times the thickening
                wide += usize::from(p.x > 3.7);
            }
        }
        assert!(
            inside > 2_000 && wide > 20,
            "{inside} inside, {wide} of them far out"
        );
    }
}

#[test]
fn the_box_of_the_whole_holds_the_skin_and_is_not_loose() {
    use alice_sdf::tight_aabb::compute_tight_aabb;
    for angle in [0.0f32, 0.4, 0.9, 1.3] {
        let b = waisted(angle);
        let o = compute_tight_aabb(&b.node());
        let turns: Vec<f64> = (0..=90).map(|j| PI * f64::from(j) / 90.0).collect();
        let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
        for i in 0..=1_000 {
            let y = f64::from(b.lowest) + 5.0 * f64::from(i) / 1_000.0;
            for s in level(&b, y, &turns) {
                for q in [s, DVec3::new(-s.x, s.y, s.z)] {
                    if planes(&b, q) <= 0.0 {
                        lo = lo.min(q);
                        hi = hi.max(q);
                    }
                }
            }
        }
        let (a, c) = (o.min.as_dvec3(), o.max.as_dvec3());
        // the join takes away at the ends, so the sections' own reach is the outer limit
        assert!(
            (a - lo).max_element() < 1e-3 && (hi - c).max_element() < 1e-3,
            "angle {angle}"
        );
        assert!(
            (c - a).max_element() < 1.35 * (hi - lo).max_element(),
            "angle {angle}: loose"
        );
    }
}

/// Only the numbers are stored: read back they give the same bits, and a text that was changed is checked
/// again
#[test]
fn a_stored_stack_is_read_back_and_checked_again() {
    use alice_sdf::io::{from_json_string, to_json_string};
    use alice_sdf::types::SdfTree;
    let mut g = Lcg(71);
    let b = Body {
        reach: [1.6; 2],
        inward: 0.0625,
        ..waisted(0.9)
    };
    let tree = SdfTree::new(b.node());
    let text = to_json_string(&tree).expect("written");
    let back = from_json_string(&text).expect("read");
    for _ in 0..1_000 {
        let p = g.place();
        assert_eq!(
            eval(&tree.root, p).to_bits(),
            eval(&back.root, p).to_bits(),
            "{p}"
        );
    }
    assert_eq!(eval_lipschitz(&back.root).to_bits(), 1.0f32.to_bits());
    let broken = text.replace("\"inward\": 0.0625", "\"inward\": 9.5");
    assert_ne!(broken, text, "the length is in the text");
    let said = from_json_string(&broken).expect_err("refused").to_string();
    assert!(said.contains("9.5") || said.contains("end plane"), "{said}");
}

/// A stored stack that names something this form doesn't know, is refused by
/// that name: read as if it weren't there, it would be another shape. Empty it is refused too
#[test]
fn a_stored_stack_with_an_unknown_name_is_refused() {
    use alice_sdf::io::{from_json_string, to_json_string};
    use alice_sdf::types::SdfTree;
    let b = Body {
        inward: 0.0625,
        ..waisted(0.9)
    };
    let text = to_json_string(&SdfTree::new(b.node())).expect("written");
    assert!(
        !text.contains("\"softer\""),
        "nothing of the kind is written"
    );
    assert!(from_json_string(&text).is_ok(), "the text itself is read");
    let named = r#"{ "width": 0.02, "from": 0.08, "full": 0.24, "spacing": 0.08 }"#;
    for soft in [named, "null"] {
        let other = text.replace(
            "\"inward\": 0.0625",
            &format!("\"softer\": {soft}, \"inward\": 0.0625"),
        );
        assert_ne!(other, text, "the name is in the text");
        let said = from_json_string(&other).expect_err("refused").to_string();
        assert!(said.contains("unknown field `softer`"), "{said}");
    }
}

/// The two lengths stand in the text as a pair, the lower one first; the older form, one number for both, is refused
#[test]
fn a_stored_stack_keeps_both_lengths_and_one_for_both_is_refused() {
    use alice_sdf::io::{from_json_string, to_json_string};
    use alice_sdf::types::SdfTree;
    let b = Body {
        reach: [0.75, 1.625],
        ..waisted(0.9)
    };
    let text = to_json_string(&SdfTree::new(b.node())).expect("written");
    let read = from_json_string(&text).expect("read");
    let SdfNode::BentSectionStack(back) = &read.root else {
        panic!("another node");
    };
    assert_eq!(back.data().reach, [0.75, 1.625]);
    let at = text.find("\"reach\":").expect("the name is in the text");
    let end = at + text[at..].find(']').expect("a pair") + 1;
    let older = format!("{}\"reach\": 1.625{}", &text[..at], &text[end..]);
    let said = from_json_string(&older).expect_err("refused").to_string();
    assert!(
        said.contains("reach") || said.contains("invalid type"),
        "{said}"
    );
}

/// The box of a thickened stack holds every place the thickening adds
#[test]
fn the_box_of_a_thickened_stack_holds_what_it_adds() {
    use alice_sdf::tight_aabb::compute_tight_aabb;
    let b = Body {
        reach: [1.6; 2],
        ..waisted(0.9)
    };
    let mut g = Lcg(73);
    let node = b.node().round(0.5);
    let o = compute_tight_aabb(&node);
    let (mut inside, mut out) = (0, 0);
    for _ in 0..40_000 {
        let p = g.place();
        if eval(&node, p) <= 0.0 {
            let held = p.cmpge(o.min).all() && p.cmple(o.max).all();
            assert!(held, "{p} outside {o:?}");
            inside += 1;
        } else {
            out += 1;
        }
    }
    assert!(inside > 2_000 && out > 2_000, "{inside} and {out} places");
}

/// A place that isn't one gives no number, and no search that doesn't end
#[test]
fn places_that_are_no_places_end() {
    let node = waisted(0.9).node();
    assert!(eval(&node, Vec3::new(f32::NAN, 0.0, 0.0)).is_nan());
    assert_eq!(
        eval(&node, Vec3::new(f32::INFINITY, 0.0, 0.0)),
        f32::INFINITY
    );
    let far = eval(&node, Vec3::new(1.0e30, 0.0, 0.0));
    assert!((far / 1.0e30 - 1.0).abs() < 1e-6, "{far}");
}

// ---- the soft form far from the skin ----

// The waisted body's tightest curving is 0.3764, inside its narrow sections, so the soft form has to be full before
// that; and its start asks for a radius of 0.370 at the least. Both worked out apart from the crate
const SOFT: SoftFar = SoftFar {
    width: 0.02,
    from: 0.08,
    full: 0.24,
    spacing: 0.08,
    radius: 0.373,
};

/// the reach the soft form asks for: the end join and 18 widths
fn long(b: Body) -> Body {
    Body {
        reach: [1.6; 2],
        ..b
    }
}

fn soft_node(b: &Body) -> BentSectionStack {
    b.build()
        .expect("a valid stack")
        .soften_far(SOFT)
        .expect("a valid soft form")
}

/// `S` by a net of `rows` by `turns` cells, each with its true area; `d` only keeps the numbers small
fn soft_sum(b: &Body, rows: usize, turns: usize, p: DVec3, d: f64) -> f64 {
    let k = f64::from(SOFT.width);
    let (top, low) = (
        f64::from(b.highest + b.reach[1]),
        f64::from(b.lowest - b.reach[0]),
    );
    let (dy, df) = ((top - low) / rows as f64, PI / turns as f64);
    let e = 1e-5;
    let angles: Vec<f64> = (0..turns).map(|j| df * (j as f64 + 0.5)).collect();
    let moved = |x: f64| angles.iter().map(|f| f + x).collect::<Vec<_>>();
    let mut sum = 0.0;
    for i in 0..rows {
        let y = low + dy * (i as f64 + 0.5);
        let at = level(b, y, &angles);
        let (up, down) = (level(b, y + e, &angles), level(b, y - e, &angles));
        let (on, back) = (level(b, y, &moved(e)), level(b, y, &moved(-e)));
        for j in 0..turns {
            let area = (up[j] - down[j]).cross(on[j] - back[j]).length() / (4.0 * e * e);
            for x in [1.0, -1.0] {
                let q = DVec3::new(x * at[j].x, at[j].y, at[j].z);
                sum += area * ((d - q.distance(p)) / k).exp();
            }
        }
    }
    d - k * (sum * dy * df / (2.0 * PI * k * k)).ln()
}

/// the ball's curve and its inverse by halving
fn through_a_ball(s: f64, radius: f64) -> f64 {
    let k = f64::from(SOFT.width);
    let h = |d: f64| d - k * (1.0 + d / k).ln() + k * (1.0 + d / radius).ln();
    if s <= 0.0 {
        return 0.0;
    }
    let (mut lo, mut hi) = (0.0, 50.0);
    for _ in 0..80 {
        let m = f64::midpoint(lo, hi);
        if h(m) < s {
            lo = m;
        } else {
            hi = m;
        }
    }
    f64::midpoint(lo, hi)
}

fn softened(d: f64, v: f64) -> f64 {
    let (from, full) = (f64::from(SOFT.from), f64::from(SOFT.full));
    let t = ((v - from) / (full - from)).clamp(0.0, 1.0);
    d + t * t * (3.0 - 2.0 * t) * (v - d)
}

#[test]
fn the_soft_form_is_the_sum_over_all_places() {
    let mut g = Lcg(21);
    for angle in [0.0f32, 0.9] {
        let b = long(waisted(angle));
        let law = soft_node(&b);
        let radius = f64::from(SOFT.radius);
        let node = SdfNode::BentSectionStack(Box::new(law));
        let net = sheet(&b, 160, 48);
        let k = f64::from(b.end_join);
        let (mut near, mut between, mut far, mut told) = (0, 0, 0, 0);
        while near + between + far < 260 {
            let p = g.place();
            let q = p.as_dvec3();
            let (d, e) = (net_distance(&b, &net, q), planes(&b, q));
            if d > 0.6 {
                continue;
            }
            let v = through_a_ball(soft_sum(&b, 328, 192, q, d), radius);
            let far_value = softened(d, v);
            let want = [-1.0, 1.0].map(|s| -cubic(s * far_value, -e, k));
            let got = f64::from(eval(&node, p));
            let off = want.map(|w| (got - w).abs());
            assert!(off[0].min(off[1]) < 2e-4, "{got}, {want:?} at {p}");
            near += usize::from(v <= f64::from(SOFT.from));
            between += usize::from(v > f64::from(SOFT.from) && v < f64::from(SOFT.full));
            far += usize::from(v >= f64::from(SOFT.full));
            // the plant: the hard distance must be told from it
            told += usize::from((far_value - d).abs() > 1e-3);
        }
        assert!(
            near > 15 && between > 15 && far > 15,
            "{near} {between} {far}"
        );
        assert!(told > 30, "the hard distance is told apart at {told} only");
    }
}

#[test]
fn near_the_skin_the_soft_form_is_the_hard_one_bit_for_bit() {
    let b = long(waisted(0.9));
    let hard = b.node();
    let soft = SdfNode::BentSectionStack(Box::new(soft_node(&b)));
    let mut g = Lcg(22);
    // made from the skin: a place on it, moved by less than `from`, is never further away than that
    let most = f64::from(SOFT.from) - 1e-3;
    let mut n = 0;
    // past both ends too, where the skin runs on by `reach`, and on both sides
    let mut parts = [0usize; 4];
    while n < 2_000 {
        let y = f64::from(g.range(b.lowest - b.reach[0], b.highest + b.reach[1]));
        let mut s = level(&b, y, &[PI * f64::from(g.next())])[0];
        if g.next() < 0.5 {
            s.x = -s.x;
        }
        let way = DVec3::new(
            f64::from(g.range(-1.0, 1.0)),
            f64::from(g.range(-1.0, 1.0)),
            f64::from(g.range(-1.0, 1.0)),
        );
        if way.length() <= 1.0 {
            let p = (s + way * most).as_vec3();
            assert_eq!(eval(&hard, p).to_bits(), eval(&soft, p).to_bits(), "{p}");
            n += 1;
            parts[0] += usize::from(y < f64::from(b.lowest));
            parts[1] += usize::from(y > f64::from(b.highest));
            parts[2] += usize::from(p.x < -0.1);
            parts[3] += usize::from(p.x > 0.1);
        }
    }
    println!("under the ends, over them, left, right {parts:?}");
    assert!(parts.iter().all(|n| *n >= 200), "{parts:?}");
    // three times as far off the two are told apart, or the comparison above says nothing
    for t in [0.7, 1.3] {
        let told = (0..=48)
            .filter(|j| {
                let s = level(&b, 2.4, &[PI * f64::from(*j) / 48.0])[0];
                let c = level(&b, 2.4, &[0.0, PI]);
                let middle = (c[0] + c[1]) * 0.5;
                let p = (middle + (s - middle) * t).as_vec3();
                eval(&hard, p).to_bits() != eval(&soft, p).to_bits()
            })
            .count();
        assert!(
            told > 20,
            "share {t}: told apart at {told} of 49 places only"
        );
    }
}

/// The largest turn of the value's direction between two neighbours on a line
fn largest_turn(node: &SdfNode, from: DVec3, to: DVec3, steps: u32) -> (f64, f64) {
    let e = 4e-3f32;
    let at = |t: f64| {
        let p = (from + (to - from) * t).as_vec3();
        let d = |v: Vec3| f64::from(eval(node, p + v * e) - eval(node, p - v * e));
        DVec3::new(d(Vec3::X), d(Vec3::Y), d(Vec3::Z)).normalize()
    };
    let mut out = (0.0, 0.0);
    let mut last = at(0.0);
    for i in 1..=steps {
        let t = f64::from(i) / f64::from(steps);
        let now = at(t);
        let turn = last.angle_between(now);
        if turn > out.0 {
            out = (turn, t);
        }
        last = now;
    }
    out
}

/// A corner keeps its angle when the step is quartered, a curve turns a quarter as far
#[test]
fn two_nearest_places_leave_no_corner() {
    let b = long(waisted(0.0));
    let hard = b.node();
    let soft = SdfNode::BentSectionStack(Box::new(soft_node(&b)));
    // out from the hollow, where two heights of the waist are equally near
    let (from, to) = (DVec3::new(2.6, 1.6, 0.1), DVec3::new(2.6, 3.2, 0.1));
    let ratio = |node: &SdfNode| {
        let (wide, t) = largest_turn(node, from, to, 40);
        let side = (to - from) / 40.0;
        let c = from + (to - from) * t;
        (
            wide,
            largest_turn(node, c - side * 1.5, c + side * 0.5, 8).0,
        )
    };
    let ((h, h4), (s, s4)) = (ratio(&hard), ratio(&soft));
    assert!(
        h > 0.02 && h4 > 0.7 * h,
        "the plant has no corner: {h}, {h4}"
    );
    assert!(s4 < 0.4 * s, "a corner is left: {s}, then {s4}");
}

#[test]
fn the_soft_form_keeps_its_named_slope() {
    let mut g = Lcg(23);
    let mut largest = 0.0f64;
    let named = named_slope(&SOFT);
    for angle in [0.0f32, 0.9] {
        let node = SdfNode::BentSectionStack(Box::new(soft_node(&long(waisted(angle)))));
        let said = f64::from(eval_lipschitz(&node));
        assert!(
            said >= named - 1e-7 && said < named + 2e-5,
            "{said} for {named}"
        );
        for _ in 0..6_000 {
            let p = g.place();
            let q = p + Vec3::new(
                g.range(-0.05, 0.05),
                g.range(-0.05, 0.05),
                g.range(-0.05, 0.05),
            );
            let r = f64::from(p.distance(q));
            if r >= 0.02 {
                largest = largest.max(f64::from((eval(&node, p) - eval(&node, q)).abs()) / r);
            }
        }
    }
    assert!(largest > 0.95 && largest < named, "largest slope {largest}");
}

/// Past an end plane the skin runs on by `reach`, and the sum needs it: a net that stopped at the planes would lack
/// skin there, and the slope would pass its bound. Places a little past either plane, near enough for the soft
/// value to count, are drawn from the skin itself and counted for each end
#[test]
fn the_named_slope_holds_past_both_ends() {
    let mut g = Lcg(24);
    let mut largest = 0.0f64;
    for angle in [0.0f32, 0.9] {
        let b = long(waisted(angle));
        let hard = b.node();
        let node = SdfNode::BentSectionStack(Box::new(soft_node(&b)));
        let mut past = [0usize; 2];
        for i in 0..8_000 {
            let end = i % 2;
            let y = if end == 0 {
                b.lowest - g.range(0.0, 0.3)
            } else {
                b.highest + g.range(0.0, 0.3)
            };
            let mut s = level(&b, f64::from(y), &[PI * f64::from(g.next())])[0];
            if g.next() < 0.5 {
                s.x = -s.x;
            }
            let way = |g: &mut Lcg, r: f32| {
                DVec3::new(
                    f64::from(g.range(-r, r)),
                    f64::from(g.range(-r, r)),
                    f64::from(g.range(-r, r)),
                )
            };
            let p = s + way(&mut g, 0.3);
            let q = (p + way(&mut g, 0.05)).as_vec3();
            let beyond = planes(&b, p);
            let p = p.as_vec3();
            let r = f64::from(p.distance(q));
            // the soft value has to count at the place, or the hard slope is what is read
            let counts = (eval(&node, p) - eval(&hard, p)).abs() > 1e-5;
            if r < 0.02 || !(0.0..0.3).contains(&beyond) || !counts {
                continue;
            }
            past[end] += 1;
            largest = largest.max(f64::from((eval(&node, p) - eval(&node, q)).abs()) / r);
        }
        println!("angle {angle}: places past the lower end, past the upper one {past:?}");
        assert!(past.iter().all(|n| *n >= 200), "angle {angle}: {past:?}");
    }
    assert!(
        largest > 0.5 && largest < named_slope(&SOFT),
        "largest slope {largest}"
    );
}

/// An oval column of the exponent 2 with a bump, half as wide as `1 − 5/2 y²` round the height 1: at its tip the skin
/// curves with the radius 0.2 both ways, the largest curving of the body
fn bumped() -> Body {
    let deep = 0.2f32.sqrt();
    let row = |i: i32| {
        let y = 0.1 * (i - 11).abs() as f32;
        let w = if y <= 0.2 {
            1.0 - 2.5 * y * y
        } else if y <= 0.4 {
            0.8 + 2.5 * (0.4 - y) * (0.4 - y)
        } else {
            0.8
        };
        [w, deep, -deep, 0.0]
    };
    Body {
        rows: (0..23).map(row).collect(),
        first: -0.1,
        spacing: 0.1,
        lowest: 0.0,
        highest: 2.0,
        end_join: 0.1,
        reach: [0.5; 2],
        line: BentLine {
            start: 1.5,
            length: 0.5,
            ..tube(0.0).line
        },
        ..tube(0.0)
    }
}

/// Close to the skin the distance itself is given back, further off the law. Where the one takes over from the
/// other the value must not step, on neither side of a sharp tip: the largest step at a stride has to fall with
/// the stride. A radius taken too large would show as a step: that is planted beside the law itself, in `soft.rs`.
/// The change-over this was first read with is so short that the node refuses it now
#[test]
fn no_step_where_the_law_takes_over_at_a_sharp_tip() {
    let b = bumped();
    let law = b
        .build()
        .expect("a valid stack")
        .soften_far(SoftFar {
            width: 0.01,
            from: 0.05,
            full: 0.13,
            spacing: 0.04,
            radius: 0.199,
        })
        .expect("a valid soft form");
    let short = SoftFar {
        width: 0.02,
        from: 0.1,
        full: 0.11,
        spacing: 0.04,
        radius: 0.199,
    };
    assert!(matches!(
        b.build().expect("a valid stack").soften_far(short),
        Err(BentSectionStackError::SoftStart { .. })
    ));
    let radius = law.tightest_radius();
    assert!((radius - 0.2).abs() < 1e-3, "{radius}");
    let node = SdfNode::BentSectionStack(Box::new(law));
    // the tip by the test's own spline; straight off it the distance is the way itself, inside up to the radius
    let tip = row_at(&b, 1.0)[0];
    for side in [1.0, -1.0] {
        let past = |d: f64| {
            let x = (tip + side * d) as f32;
            let d = side * (f64::from(x) - tip);
            side * f64::from(eval(&node, Vec3::new(x, 1.0, 0.0))) - d
        };
        assert!(past(0.03).abs() < 1e-6, "the way isn't the distance");
        assert!(past(0.15).abs() > 1e-4, "the law isn't seen at all");
        // the value starts to count later inside, where the skin closes round the place
        let (start, over) = if side > 0.0 {
            (0.04, 0.03)
        } else {
            (0.04, 0.06)
        };
        let largest = |stride: f64| {
            let steps = (over / stride) as u32;
            (0..steps)
                .map(|i| {
                    let d = start + stride * f64::from(i);
                    (past(d + stride) - past(d)).abs()
                })
                .fold(0.0, f64::max)
        };
        let steps = [4e-4, 1e-4, 2.5e-5].map(largest);
        println!("side {side}: largest step at three strides {steps:?}");
        assert!(steps[2] < 2e-5, "side {side}: a step of {}", steps[2]);
        assert!(steps[2] < 0.4 * steps[1] + 1e-7, "side {side}: {steps:?}");
    }
}

/// A round tube has one curving, 1 across and 0 along; bent, the hollow side has more
#[test]
fn the_tightest_radius_counts_both_sides() {
    let straight = soft_node(&long(tube(0.0))).tightest_radius();
    assert!((straight - 1.0).abs() < 1e-3, "{straight}");
    // on the inside of the bend the skin runs along a groove of radius length/angle − 1
    let mut b = long(tube(1.2));
    b.line.length = 1.8;
    let groove = 1.8 / 1.2 - 1.0;
    let got = soft_node(&b).tightest_radius();
    assert!((got - groove).abs() < 5e-3, "{got} for {groove}");
}

#[test]
fn the_soft_form_refuses_by_name() {
    use BentSectionStackError as E;
    let refuse = |b: &Body, s: SoftFar| {
        b.build()
            .expect("a valid stack")
            .soften_far(s)
            .expect_err("refused")
    };
    let b = long(waisted(0.9));
    let bad = |e: E| matches!(e, E::SoftFar { .. });
    assert!(bad(refuse(&b, SoftFar { width: 0.0, ..SOFT })));
    assert!(bad(refuse(&b, SoftFar { from: 0.0, ..SOFT })));
    assert!(bad(refuse(&b, SoftFar { full: 0.08, ..SOFT })));
    // over 4 widths apart the sum's own ripple shows
    assert!(bad(refuse(
        &b,
        SoftFar {
            spacing: 0.081,
            ..SOFT
        }
    )));
    assert!(matches!(
        refuse(
            &b,
            SoftFar {
                width: f32::NAN,
                ..SOFT
            }
        ),
        E::NotFinite
    ));
    // up to two widths nothing shows that the distance may stand in for the value. Behind a flat skin the bound
    // of the sum there is 2 − ln 2 = 1.31 widths, behind a round one more, while a start at 2.5 widths is worth
    // 2.5 − ln 3.5 = 1.25 of them
    assert!(matches!(
        refuse(
            &b,
            SoftFar {
                width: 0.032,
                ..SOFT
            }
        ),
        E::SoftStart { from } if from.to_bits() == SOFT.from.to_bits()
    ));
    assert!(
        b.build()
            .expect("a valid stack")
            .soften_far(SoftFar {
                width: 0.015,
                from: 0.065,
                full: 0.2,
                spacing: 0.06,
                ..SOFT
            })
            .is_ok(),
        "a start at 4.3 widths is far enough"
    );
    // the nearest start there is: `h` has to reach `(k/2)(1 + ln 4 pi) + k ln(sinh a/a)`, `a = spacing/(2k)`. By
    // hand 0.056767 for these numbers, and under 0.0567 once the net is half as wide
    let start = |from: f32, spacing: f32| {
        let s = SoftFar {
            width: 0.015,
            from,
            full: 0.2,
            spacing,
            ..SOFT
        };
        soften(&b, s).map(|_| "accepted")
    };
    assert_eq!(start(0.0569, 0.06), Ok("accepted"));
    let said = start(0.0567, 0.06);
    assert!(
        matches!(said, Err(E::SoftStart { from }) if from.to_bits() == 0.0567f32.to_bits()),
        "{said:?}"
    );
    assert_eq!(start(0.0567, 0.03), Ok("accepted"));
    // as far, in widths, but so short a change-over that it turns the sum's share round
    assert!(matches!(
        refuse(
            &b,
            SoftFar {
                width: 0.03,
                from: 0.13,
                full: 0.2,
                ..SOFT
            }
        ),
        E::SoftStart { .. }
    ));
    // the upper end has to come to rest, or two heights are equally near too close to the skin
    let dead = Body {
        rest: [0.1, 0.0],
        ..b.clone()
    };
    assert!(matches!(refuse(&dead, SOFT), E::Rest { .. }));
    // under the end join and what the soft form adds past the rim, the step there is over the last place; up to
    // 18 widths more aren't needed where the rows stand still
    let run_on = |upper: f32| Body {
        reach: [1.6, upper],
        ..b.clone()
    };
    assert!(matches!(
        refuse(&run_on(0.61), SOFT),
        E::Reach { end: 1, .. }
    ));
    assert!(run_on(0.9)
        .build()
        .expect("a valid stack")
        .soften_far(SOFT)
        .is_ok());
}

/// Full only behind a place where two parts of the skin are equally near, the hard distance's corner
/// would come through. Found once, when the node is built, on the whole skin and on both sides
#[test]
fn a_soft_form_that_is_full_behind_a_sheet_is_refused() {
    use BentSectionStackError as E;
    let soften = |b: &Body, full: f32| {
        b.build()
            .expect("a stack")
            .soften_far(SoftFar { full, ..SOFT })
    };
    // a round straight tube: its middle line, 1.0 inside, is the only such place
    let round = long(tube(0.0));
    assert!(soften(&round, 0.8).is_ok());
    assert!(matches!(soften(&round, 1.0), Err(E::Sheet { .. })));
    // bent, the arc's centre is one too: outside, at length/angle - 1 = 0.5 from the skin
    let mut bent = long(tube(1.2));
    bent.line.length = 1.8;
    assert!(soften(&bent, 0.35).is_ok());
    match soften(&bent, 0.5) {
        Err(E::Sheet { distance, .. }) => {
            assert!((f64::from(distance) - 0.5).abs() < 0.02, "{distance}");
        }
        other => panic!("{:?}", other.map(|_| "accepted")),
    }
    // narrow sections, inside
    let narrow = long(waisted(0.0));
    assert!(soften(&narrow, SOFT.full).is_ok());
    assert!(matches!(soften(&narrow, 0.6), Err(E::Sheet { .. })));
}

/// The narrowest place moved in small steps between two of the search's heights, a quarter of a piece apart: the
/// middle line is as far from the skin there as the section is wide, so a `full` just over it is refused at
/// every step, by the right distance. The width is read from the rows by the test's own spline
///
/// The section is round, so the middle line is also the centre of its curving: the centres and the search for two near
/// parts both find the place, each alone is enough. What the search alone finds is asked in
/// `every_near_pair_between_two_legs_is_narrowed`
#[test]
fn a_neck_between_the_search_s_heights_is_refused_too() {
    use BentSectionStackError as E;
    let mut between = 0;
    for i in 0..=8 {
        let middle = 2.5 + 0.5 * f64::from(i) / 16.0;
        let row = |j: usize| {
            let y = -0.5 + 0.5 * j as f64;
            let w = (1.0 - 0.4 * (-((y - middle) / 0.8).powi(2)).exp()) as f32;
            [w, w, -w, 0.0]
        };
        let neck = long(Body {
            rows: (0..13).map(row).collect(),
            rest: [0.1, 0.1],
            ..tube(0.0)
        });
        let least = (0..=4000)
            .map(|j| {
                let y = middle - 0.4 + 0.8 * f64::from(j) / 4000.0;
                (row_at(&neck, y)[0], y)
            })
            .fold((f64::INFINITY, 0.0), |m, w| if w.0 < m.0 { w } else { m });
        // how far the narrowest height is from the next of the search's
        let quarters = (least.1 + 0.5) / 0.125;
        between += usize::from((quarters - quarters.round()).abs() > 0.2);
        let soften = |full: f64| {
            neck.build().expect("a stack").soften_far(SoftFar {
                full: full as f32,
                ..SOFT
            })
        };
        assert!(soften(0.5 * least.0).is_ok(), "{middle}: refused far below");
        match soften(least.0 + 1e-3) {
            Err(E::Sheet { distance, .. }) => assert!(
                (f64::from(distance) - least.0).abs() < 1e-3,
                "{middle}: {distance} for {}",
                least.0
            ),
            other => panic!("{middle}: {:?}", other.map(|_| "accepted")),
        }
    }
    assert!(between >= 3, "only {between} necks between two heights");
}

/// The soft form is stored with its radius, read back it gives the same bits, and both answer alike: a text changed
/// so that the radius no longer fits is refused by the curving's name
#[test]
fn a_stored_soft_form_is_read_back_and_checked_again() {
    use alice_sdf::io::{from_json_string, to_json_string};
    use alice_sdf::types::SdfTree;
    let mut g = Lcg(72);
    let b = long(waisted(0.9));
    let hard = b.node();
    let tree = SdfTree::new(SdfNode::BentSectionStack(Box::new(soft_node(&b))));
    let text = to_json_string(&tree).expect("written");
    let back = from_json_string(&text).expect("read");
    let mut told = 0;
    for _ in 0..1_000 {
        let p = g.place();
        let v = eval(&tree.root, p);
        assert_eq!(v.to_bits(), eval(&back.root, p).to_bits(), "{p}");
        told += usize::from(v.to_bits() != eval(&hard, p).to_bits());
    }
    assert!(told > 50, "{told} places tell the soft form");
    assert_eq!(
        eval_lipschitz(&back.root).to_bits(),
        eval_lipschitz(&tree.root).to_bits()
    );
    // the number as the text holds it: the stored 32-bit one written out
    let held = format!("\"radius\": {}", f64::from(SOFT.radius));
    assert_eq!(
        text.matches(&held).count(),
        1,
        "one place holds {held}: {text}"
    );
    let broken = text.replace(&held, "\"radius\": 1.0");
    let said = from_json_string(&broken).expect_err("refused").to_string();
    assert!(said.contains("curving allows up to"), "{said}");
}

/// The box of a thickened stack holds every place the thickening adds, the soft form's too
#[test]
fn the_box_of_a_thickened_soft_stack_holds_what_it_adds() {
    use alice_sdf::tight_aabb::compute_tight_aabb;
    let mut g = Lcg(74);
    let node = SdfNode::BentSectionStack(Box::new(soft_node(&long(waisted(0.9))))).round(0.5);
    let o = compute_tight_aabb(&node);
    let (mut inside, mut out) = (0, 0);
    for _ in 0..40_000 {
        let p = g.place();
        if eval(&node, p) <= 0.0 {
            let held = p.cmpge(o.min).all() && p.cmple(o.max).all();
            assert!(held, "{p} outside {o:?}");
            inside += 1;
        } else {
            out += 1;
        }
    }
    assert!(inside > 2_000 && out > 2_000, "{inside} and {out} places");
    // The law gives the distance itself where a ball of the stated radius fits the skin. A flatter skin has more places
    // as near, so the soft value is under the distance: beside a round tube of radius `a` by
    // `k ln(1 + d/R) - k/2 ln(1 + d/a)` over the law's rate, which is .013 at .5. So the level .5 lies .513 from the
    // skin, and a box grown by the level alone ends before it
    let node = SdfNode::BentSectionStack(Box::new(soft_node(&long(tube(0.0))))).round(0.5);
    let o = compute_tight_aabb(&node);
    let mut past = 0;
    for (i, j) in (0..8_u8).flat_map(|i| (0..9_u8).map(move |j| (i, j))) {
        let (s, c) = (f32::from(i) * std::f32::consts::FRAC_PI_4).sin_cos();
        for d in [0.504, 0.508, 0.511] {
            let p = Vec3::new(s * (1.0 + d), 1.5 + 0.25 * f32::from(j), c * (1.0 + d));
            let told = eval(&node, p);
            assert!(told <= 0.0, "{told} at {p}");
            let held = p.cmpge(o.min).all() && p.cmple(o.max).all();
            assert!(held, "{p} outside {o:?}");
            past += usize::from(p.x.abs() > 1.5 || p.z.abs() > 1.5);
        }
    }
    assert_eq!(past, 4 * 9 * 3, "places past the level alone");
}

// ---- the stated radius ----

/// A named share taken off what the check finds: the refusals' numbers lie under the closed forms by no more
const SHARE: f64 = 1e-3;
/// What is left at the least: the share taken off and two last places of an `f32`, in which the refusal says it
const LEAST: f64 = 1.0 - SHARE - 2.0 / 8_388_608.0;

/// Lengths of a body some hundred units tall
const TALL: SoftFar = SoftFar {
    width: 0.5,
    from: 3.0,
    full: 8.0,
    spacing: 2.0,
    radius: 11.0,
};

const fn stated(radius: f64) -> SoftFar {
    SoftFar {
        radius: radius as f32,
        ..TALL
    }
}

fn soften(b: &Body, s: SoftFar) -> Result<BentSectionStack, BentSectionStackError> {
    b.build().expect("a stack").soften_far(s)
}

/// A straight round column, half width, front and back by rows 16 apart. Round the row `c` between `a` and `d` the
/// width is `(a + 6c + d)/8 + t (d - a)/32 + t² (a - 2c + d)/512`
fn column(widths: [f32; 9]) -> Body {
    Body {
        rows: widths.iter().map(|w| [*w, *w, -*w, 0.0]).collect(),
        first: 0.0,
        spacing: 16.0,
        line: BentLine {
            start: 72.0,
            length: 16.0,
            ..tube(0.0).line
        },
        lowest: 24.0,
        highest: 104.0,
        end_join: 8.0,
        // far enough for the soft form to see the whole skin wherever the join reads it
        reach: [33.0; 2],
        ..tube(0.0)
    }
}

/// Its tightest place is a groove of radius 16, 2 past the row of 40: an eighth of a piece, between the places the
/// search starts from, where it reads 16.377 at the best. All else curves with 25.6 or more
fn groove() -> Body {
    column([60.0, 60.0, 60.0, 50.0, 40.0, 46.0, 52.0, 52.0, 52.0])
}

/// The same outward
fn ridge() -> Body {
    column([40.0, 40.0, 40.0, 50.0, 60.0, 54.0, 48.0, 48.0, 48.0])
}

/// A bend of radius 40 with a swelling on the hollow side of either leg, one the other's mirror image: between them
/// the plane through the bend's centre has skin equally near on both sides, 11.906 away at the nearest:
/// `40 cos b + 5.5 sin b - cos² b / (2 (12/256) sin b)` with `b` = 1.4. The curving allows 40 - 24 = 16. How long the
/// legs are changes none of these: they are as long as the ends' planes ask, see [`two_legs_height`]
fn two_legs() -> Body {
    let front = |j: i32| match j.abs() {
        6 => 36.0,
        5 | 7 => 30.0,
        _ => 24.0,
    };
    Body {
        rows: (-13..=13).map(|j| [24.0, front(j), -24.0, 0.0]).collect(),
        first: -208.0,
        spacing: 16.0,
        line: BentLine {
            start: 56.0,
            length: 112.0,
            angle: 2.8,
            ..tube(0.0).line
        },
        lowest: -184.0,
        highest: 184.0,
        end_join: 8.0,
        reach: [18.0; 2],
        ..tube(0.0)
    }
}

/// The height left under the plane that closes the other leg, at the end of a leg `leg` long: the line comes out of the
/// bend `80 sin b cos b` under its start and rises by `-cos 2b` a unit, and the largest front, 36, leans by `sin 2b`.
/// It grows with the leg by .0578 a unit: 5.962 for 80, and the 8 of the end join from 115.3 on
fn two_legs_height(leg: f64) -> f64 {
    let (s, c) = 1.4f64.sin_cos();
    let (s2, c2) = 2.8f64.sin_cos();
    80.0 * s * c + leg * (1.0 + c2) - 36.0 * s2
}

fn two_legs_apart() -> f64 {
    let (s, c) = 1.4f64.sin_cos();
    40.0 * c + 5.5 * s - c * c / (2.0 * (12.0 / 256.0) * s)
}

/// `allows` is under the closed form by the named share, no more and not by nothing, on the hollow side and on the
/// outward one. A
/// search that stays on its net reads 16.377 and takes 1 % too much; one that leaves out a side takes 17
#[test]
fn a_radius_over_the_tightest_curving_is_refused_with_what_it_allows() {
    use BentSectionStackError as E;
    for (name, b) in [("groove", groove()), ("ridge", ridge())] {
        for radius in [16.0 * 1.01, 17.0, 200.0] {
            let said = soften(&b, stated(radius)).map(|_| "accepted");
            let Err(E::Curving { stated: s, allows }) = said else {
                panic!("{name}, {radius}: {said:?}");
            };
            assert_eq!(s.to_bits(), (radius as f32).to_bits(), "{name}");
            let allows = f64::from(allows);
            assert!(
                (16.0 * LEAST..=16.0 * (1.0 - 0.5 * SHARE)).contains(&allows),
                "{name}, {radius}: {allows}"
            );
        }
    }
}

/// What a refusal by the curving names passes that check, and where no other skin is nearer it is accepted
#[test]
fn the_radius_a_refusal_names_passes_when_it_is_stated() {
    use BentSectionStackError as E;
    for (name, b) in [("groove", groove()), ("ridge", ridge())] {
        let Err(E::Curving { allows, .. }) = soften(&b, stated(20.0)) else {
            panic!("{name}: no refusal by the curving");
        };
        let again = soften(
            &b,
            SoftFar {
                radius: allows,
                ..TALL
            },
        );
        assert!(again.is_ok(), "{name}, {allows}: {:?}", again.err());
    }
}

/// Two parts of the skin nearer than any curving: first the curving's refusal, then, with what that allows, the
/// other one by its own name. A second search that goes only as far as `full` finds nothing here
#[test]
fn two_legs_nearer_than_the_curving_are_refused_by_their_own_name() {
    use BentSectionStackError as E;
    let b = two_legs();
    let apart = two_legs_apart();
    assert!((apart - 11.906).abs() < 1e-3, "{apart}");
    assert!(f64::from(TALL.full) < apart);
    // the older rule of the ends, before the soft form's: the scene has to be a stack at all
    let (height, need) = (
        two_legs_height(f64::from(b.highest - b.line.start)),
        f64::from(b.end_join),
    );
    assert!((height - 8.7355).abs() < 1e-3, "{height}");
    assert!(height > need, "{height} under the plane, {need} needed");
    assert!(b.build().is_ok(), "{:?}", b.build().err());
    let said = soften(&b, stated(17.0)).map(|_| "accepted");
    let Err(E::Curving { allows, .. }) = said else {
        panic!("17: {said:?}");
    };
    let allows = f64::from(allows);
    assert!((16.0 * LEAST..=16.0).contains(&allows), "{allows}");
    for radius in [allows, 12.0] {
        let said = soften(&b, stated(radius)).map(|_| "accepted");
        let Err(E::Apart { stated: s, nearest }) = said else {
            panic!("{radius}: {said:?}");
        };
        assert_eq!(s.to_bits(), (radius as f32).to_bits());
        let nearest = f64::from(nearest);
        assert!(
            // and a little more, for how far the search looks
            nearest <= apart && nearest >= apart * (LEAST - 5e-5),
            "{radius}: {nearest} for {apart}"
        );
        let again = soften(&b, stated(nearest));
        assert!(again.is_ok(), "{nearest}: {:?}", again.err());
    }
}

/// A bend with two swellings on the hollow side of either leg, one leg the other's mirror image, rows 16 apart. Each
/// pair of swellings faces itself across the plane through the bend's centre. Every front stays under the bend's
/// radius, `112 / 2.97 = 37.71`, and the ends are as far from the other leg as the joining of the end asks. No
/// hollow and no top curves more tightly than 13.9, so the pairs decide and no centre of a curving
fn facing_pairs() -> Body {
    let mut fronts = [20.0; 19];
    fronts[5..12].copy_from_slice(&[22.0, 30.8125, 24.75, 20.0, 19.0, 35.4375, 35.0]);
    Body {
        rows: (-18i32..=18)
            .map(|j| [24.0, fronts[j.unsigned_abs() as usize], -24.0, 0.0])
            .collect(),
        first: -288.0,
        spacing: 16.0,
        line: BentLine {
            start: 56.0,
            length: 112.0,
            angle: 2.97,
            ..tube(0.0).line
        },
        lowest: -272.0,
        highest: 272.0,
        end_join: 3.0,
        reach: [18.0; 2],
        ..tube(0.0)
    }
}

/// Where a front edge is nearest to the plane through the bend's centre between two heights of the upper leg: the
/// distance and the foot on the plane. That leg is straight, the centre `r` before its line at the height `start`, and
/// the plane leans by half the bend, `a`: `(y - start) cos a + (r - front) sin a`
fn facing(b: &Body, heights: [f64; 2]) -> (f64, DVec3) {
    let (start, angle) = (f64::from(b.line.start), f64::from(b.line.angle));
    let r = f64::from(b.line.length) / angle;
    let (s, c) = (angle / 2.0).sin_cos();
    let n = 20_000;
    (0..=n)
        .map(|i| heights[0] + (heights[1] - heights[0]) * f64::from(i) / f64::from(n))
        .map(|y| {
            let front = row_at(b, y)[1];
            let way = (y - start) * c + (r - front) * s;
            (way, DVec3::new(0.0, y - way * c, front + way * s))
        })
        .fold(
            (f64::INFINITY, DVec3::ZERO),
            |m, w| if w.0 < m.0 { w } else { m },
        )
}

/// Between two legs the nearest places with skin equally near on both sides aren't centres of any curving. The
/// search narrows at each of them, not only at the one the net reads as the nearest: here that's the first pair, whose
/// tops lie on a height of the net. The tops of the tighter pair lie between two heights in the last quarter of a
/// piece, and the net reads them farther than they are. The distances and the soft value are the test's own, from the
/// rows.
///
/// The margins: the first pair lies 1.2 % over the tighter one's soft value and 1.4 % over its distance, and what the
/// net reads of the tighter one without narrowing lies over both. So .6 % and .5 % to either side decide. The test's
/// own sum is settled to .01 %, and the check takes .1 % off what it finds
#[test]
fn every_near_pair_between_two_legs_is_narrowed() {
    use BentSectionStackError as E;
    let b = facing_pairs();
    assert!(b.build().is_ok(), "{:?}", b.build().err());
    let (first, (apart, place)) = (facing(&b, [80.0, 120.0]), facing(&b, [145.0, 190.0]));
    assert!((first.0 - 12.1528).abs() < 1e-3, "{}", first.0);
    assert!((apart - 11.9829).abs() < 1e-3, "{apart}");
    let (k, radius) = (f64::from(TALL.width), f64::from(TALL.radius));
    let value =
        |cells, at: (f64, DVec3)| back_through(sum_over_all(&b, k, cells, at.1, at.0), k, radius);
    let (v, finer) = (
        value([2400, 600], (apart, place)),
        value([3200, 800], (apart, place)),
    );
    assert!((v - finer).abs() < 1e-3, "{v}, {finer}");
    assert!((v - 11.5365).abs() < 3e-3, "{v}");
    // the first pair's value wouldn't do for the refusal below
    let other = value([2400, 600], first);
    assert!(other > v * 1.011, "{other} beside {v}");
    let with = |full: f64| {
        soften(
            &b,
            SoftFar {
                full: full as f32,
                ..TALL
            },
        )
    };
    let under = with(v * 0.994);
    assert!(under.is_ok(), "{v}: {:?}", under.err());
    let over = with(v * 1.006).map(|_| "accepted");
    let Err(E::Sheet { distance, value }) = over else {
        panic!("{v}: {over:?}");
    };
    assert!((f64::from(distance) - apart).abs() < 0.01, "{distance}");
    assert!((f64::from(value) - v).abs() < 0.003 * v, "{value} for {v}");
    // and the radius: the same distance decides
    let said = soften(&b, stated(apart * 1.005)).map(|_| "accepted");
    let Err(E::Apart { nearest, .. }) = said else {
        panic!("{apart}: {said:?}");
    };
    let nearest = f64::from(nearest);
    assert!(
        nearest <= apart && nearest >= apart * (LEAST - 5e-5),
        "{nearest} for {apart}"
    );
    let again = soften(&b, stated(nearest));
    assert!(again.is_ok(), "{nearest}: {:?}", again.err());
}

/// No radius in the stored form: refused, and the refusal names the field
#[test]
fn a_stored_soft_form_without_its_radius_is_refused() {
    use alice_sdf::io::{from_json_string, to_json_string};
    use alice_sdf::types::SdfTree;
    let law = soften(&groove(), stated(15.5)).expect("a soft form");
    let text =
        to_json_string(&SdfTree::new(SdfNode::BentSectionStack(Box::new(law)))).expect("written");
    assert!(from_json_string(&text).is_ok(), "the whole text is read");
    let at = text.find("\"radius\"").expect("the radius is in the text");
    assert_eq!(text.matches("\"radius\"").count(), 1);
    let comma = text[..at].rfind(',').expect("a field before it");
    let end = at + text[at..].find(['}', ',']).expect("an end");
    let cut = format!("{}{}", &text[..comma], &text[end..]);
    let said = from_json_string(&cut).expect_err("refused").to_string();
    assert!(said.contains("radius"), "{said}");
}

/// A radius that is no length, or under two widths
#[test]
fn a_stated_radius_that_is_no_length_is_refused_by_name() {
    use BentSectionStackError as E;
    let b = groove();
    for radius in [0.0, -11.0, 0.999] {
        let said = soften(&b, stated(radius)).map(|_| "accepted");
        assert!(
            matches!(said, Err(E::SoftFar { value }) if value.to_bits() == (radius as f32).to_bits()),
            "{radius}: {said:?}"
        );
    }
    for radius in [f32::NAN, f32::INFINITY] {
        let said = soften(&b, SoftFar { radius, ..TALL }).map(|_| "accepted");
        assert!(matches!(said, Err(E::NotFinite)), "{radius}: {said:?}");
    }
}

/// `S` by a net of the test's own, for any width
fn sum_over_all(b: &Body, k: f64, cells: [usize; 2], p: DVec3, d: f64) -> f64 {
    let (top, low) = (
        f64::from(b.highest + b.reach[1]),
        f64::from(b.lowest - b.reach[0]),
    );
    let (dy, df) = ((top - low) / cells[0] as f64, PI / cells[1] as f64);
    let angles =
        |x: f64| -> Vec<f64> { (0..cells[1]).map(|j| df * (j as f64 + 0.5) + x).collect() };
    let (ey, ef) = (1e-4 * dy, 1e-4 * df);
    let mut sum = 0.0;
    for i in 0..cells[0] {
        let y = low + dy * (i as f64 + 0.5);
        let at = level(b, y, &angles(0.0));
        let (up, down) = (
            level(b, y + ey, &angles(0.0)),
            level(b, y - ey, &angles(0.0)),
        );
        let (on, back) = (level(b, y, &angles(ef)), level(b, y, &angles(-ef)));
        for j in 0..cells[1] {
            let area = (up[j] - down[j]).cross(on[j] - back[j]).length() / (4.0 * ey * ef);
            for x in [1.0, -1.0] {
                let q = DVec3::new(x * at[j].x, at[j].y, at[j].z);
                sum += area * ((d - q.distance(p)) / k).exp();
            }
        }
    }
    d - k * (sum * dy * df / (2.0 * PI * k * k)).ln()
}

/// `V` from `S`: `h(V) = S`, by halving
fn back_through(s: f64, k: f64, radius: f64) -> f64 {
    let h = |d: f64| d - k * (1.0 + d / k).ln() + k * (1.0 + d / radius).ln();
    let (mut lo, mut hi) = (0.0, 200.0);
    for _ in 0..80 {
        let m = f64::midpoint(lo, hi);
        if h(m) < s {
            lo = m;
        } else {
            hi = m;
        }
    }
    f64::midpoint(lo, hi)
}

/// The stated radius is the law's, not the one the check finds: with two stated radii on one body each value is that
/// of the test's own sum with the radius it states, and the two differ by what the formula says
#[test]
fn the_law_takes_the_stated_radius() {
    let b = long(waisted(0.0));
    let most = f64::from(b.build().expect("a stack").tightest_radius());
    let narrow = SoftFar {
        width: 0.01,
        spacing: 0.04,
        ..SOFT
    };
    let (k, from, full) = (
        f64::from(narrow.width),
        f64::from(narrow.from),
        f64::from(narrow.full),
    );
    // with twice the width the smaller one is refused: its start is too near for it
    let small = SoftFar {
        radius: (0.6 * most) as f32,
        ..SOFT
    };
    assert!(matches!(
        soften(&b, small),
        Err(BentSectionStackError::SoftStart { .. })
    ));
    let radii = [0.99 * most, 0.6 * most].map(|r| f64::from(r as f32));
    let nodes = radii.map(|r| {
        let law = soften(
            &b,
            SoftFar {
                radius: r as f32,
                ..narrow
            },
        )
        .expect("a soft form");
        // what the curving allows doesn't hang on what is stated
        let found = f64::from(law.tightest_radius());
        assert!((found / most - 1.0).abs() < 1e-6, "{found} for {most}");
        SdfNode::BentSectionStack(Box::new(law))
    });
    let net = sheet(&b, 160, 48);
    let mut g = Lcg(211);
    let (mut read, mut told) = (0, 0);
    while read < 120 {
        let p = g.place();
        let q = p.as_dvec3();
        let (d, e) = (net_distance(&b, &net, q), planes(&b, q));
        if !(0.15..0.6).contains(&d) {
            continue;
        }
        let s = sum_over_all(&b, k, [328, 192], q, d);
        let want = radii.map(|r| {
            let v = back_through(s, k, r);
            let t = ((v - from) / (full - from)).clamp(0.0, 1.0);
            let far = d + t * t * (3.0 - 2.0 * t) * (v - d);
            [-1.0, 1.0].map(|side| -cubic(side * far, -e, f64::from(b.end_join)))
        });
        let got = [0, 1].map(|i| f64::from(eval(&nodes[i], p)));
        let side = usize::from((got[0] - want[0][1]).abs() < (got[0] - want[0][0]).abs());
        for i in 0..2 {
            let off = (got[i] - want[i][side]).abs();
            assert!(off < 2e-4, "radius {}: off by {off} at {p}", radii[i]);
        }
        told += usize::from((want[0][side] - want[1][side]).abs() > 1e-3);
        read += 1;
    }
    assert!(
        told > 40,
        "the two radii are told apart at {told} places only"
    );
}

/// The stated radius moves no skin: near the skin both are the hard distance, bit for bit
#[test]
fn two_stated_radii_have_one_skin() {
    let b = groove();
    let [ten, eleven] = [10.0, 11.0]
        .map(|r| SdfNode::BentSectionStack(Box::new(soften(&b, stated(r)).expect("a soft form"))));
    let hard = b.node();
    let mut g = Lcg(212);
    let most = f64::from(TALL.from) - 0.2;
    let (mut near, mut told) = (0, 0);
    for _ in 0..2_000 {
        let y = f64::from(g.range(b.lowest, b.highest));
        let s = level(&b, y, &[PI * f64::from(g.next())])[0];
        let way = DVec3::new(
            f64::from(g.range(-1.0, 1.0)),
            f64::from(g.range(-1.0, 1.0)),
            f64::from(g.range(-1.0, 1.0)),
        );
        if way.length() > 1.0 {
            continue;
        }
        let p = (s + way * most).as_vec3();
        let v = [&hard, &ten, &eleven].map(|n| eval(n, p).to_bits());
        assert!(v[0] == v[1] && v[1] == v[2], "{p}");
        near += 1;
        let out = (s + way.normalize() * 12.0).as_vec3();
        told += usize::from(eval(&ten, out).to_bits() != eval(&eleven, out).to_bits());
    }
    assert!(near > 800, "{near} places only");
    assert!(told > 400, "far off they are told apart at {told} only");
}

/// The groove's own centre: 2 past the row of height 64, where the column is 41.875 wide, 16 out
fn groove_centre() -> DVec3 {
    DVec3::new(41.875 + 16.0, 66.0, 0.0)
}

/// The end of a sheet of places with two nearest ones is the centre of the curving, and there is no second part of
/// the skin there: a search for two parts only passes it. The soft value there by the test's own sum
#[test]
fn the_soft_form_has_to_be_full_before_the_centre_of_a_groove() {
    use BentSectionStackError as E;
    let b = groove();
    let (k, radius) = (f64::from(TALL.width), 15.5);
    let value = |cells| back_through(sum_over_all(&b, k, cells, groove_centre(), 16.0), k, radius);
    let (v, finer) = (value([400, 400]), value([600, 600]));
    assert!(
        (v - finer).abs() < 1e-3,
        "the sum isn't settled: {v}, {finer}"
    );
    assert!(v > 10.0 && v < 16.0, "{v}");
    let with = |full: f64| {
        soften(
            &b,
            SoftFar {
                full: full as f32,
                ..stated(radius)
            },
        )
    };
    let under = with(v * 0.99);
    assert!(under.is_ok(), "{v}: {:?}", under.err());
    let over = with(v * 1.01).map(|_| "accepted");
    let Err(E::Sheet { distance, value }) = over else {
        panic!("{v}: {over:?}");
    };
    assert!((f64::from(distance) - 16.0).abs() < 0.1, "{distance}");
    assert!((f64::from(value) - v).abs() < 0.01 * v, "{value} for {v}");
}

/// Its tightest place is the lower edge of the piece from 56 to 72, where the slope is 1/2 and the width 56.5: radius
/// `(1 + 1/4)^(3/2) · 16 / (2 - 1/2)` = 14.907. Above it the curving falls off at once, under it the next piece curves
/// less. All else curves with 19 or more
fn edged_groove() -> Body {
    column([60.0, 60.0, 57.5, 52.5, 60.5, 92.5, 103.0, 103.0, 103.0])
}

/// The search for two near parts of the skin takes a place for free until another part is nearer by more than its
/// slack, so it ends behind a centre of curving and never at it. How far depends on how the curving falls off beside
/// its summit: .04 in the groove of radius 16, .52 here, where the soft value is 3.4 % over the centre's. So a form
/// that is full in between is refused by what is read at the centres alone. Both values by the test's own sum
#[test]
fn the_centre_of_a_groove_counts_where_the_search_ends_behind_it() {
    use BentSectionStackError as E;
    let b = edged_groove();
    let (k, radius) = (f64::from(TALL.width), 14.5);
    let tight = 1.25f64.powf(1.5) * 16.0 / 1.5;
    let [wide, ..] = row_at(&b, 56.0);
    assert!((wide - 56.5).abs() < 1e-9, "{wide}");
    // out along the normal of the place
    let out = DVec3::new(1.0, -0.5, 0.0).normalize();
    let value = |cells, d: f64| {
        let at = DVec3::new(wide, 56.0, 0.0) + out * d;
        back_through(sum_over_all(&b, k, cells, at, d), k, radius)
    };
    let (v, finer) = (value([800, 400], tight), value([1200, 600], tight));
    assert!(
        (v - finer).abs() < 1e-3,
        "the sum isn't settled: {v}, {finer}"
    );
    assert!((v - 14.2848).abs() < 2e-3, "{v}");
    // where the search ends
    let behind = value([800, 400], tight + 0.5186);
    assert!(behind > 1.03 * v, "{behind} beside {v}");
    let with = |full: f64| {
        soften(
            &b,
            SoftFar {
                full: full as f32,
                ..stated(radius)
            },
        )
    };
    let under = with(v * 0.99);
    assert!(under.is_ok(), "{v}: {:?}", under.err());
    let over = with(v * 1.01).map(|_| "accepted");
    let Err(E::Sheet { distance, value }) = over else {
        panic!("{v}: {over:?}");
    };
    assert!((f64::from(distance) - tight).abs() < 0.1, "{distance}");
    assert!((f64::from(value) - v).abs() < 0.01 * v, "{value} for {v}");
}

/// Past the centre the hard distance has a corner between two heights, the soft form a curve: the turn of the
/// direction at a quarter of the step is the same, or about a quarter as large.
///
/// 20 out from the groove's bottom the nearest places lie on its two straight walls, `x = 3/8 y - 9/8` above and
/// `x = -5/8 y - 25/8` below it. So the corner turns by `atan 3/8 + atan 5/8` = .91737, at every step alike, and it
/// stands where both walls are equally near, .193 over the bottom. The heights read lie half a step to either side of
/// it, so that no stencil of .05 reaches across. What is left is the rounding of the places and of the values, over
/// a stencil .1 wide: 8e-5 a direction
#[test]
fn past_the_centre_of_a_groove_no_corner_is_left() {
    let b = groove();
    let soft = SdfNode::BentSectionStack(Box::new(soften(&b, stated(15.5)).expect("a soft form")));
    let hard = b.node();
    let (up, down) = (1.0f64.hypot(0.375), 1.0f64.hypot(0.625));
    let corner = (21.125 / up - 23.125 / down) / (0.375 / up + 0.625 / down);
    assert!((corner - 0.193).abs() < 1e-3, "{corner}");
    let c = groove_centre() + DVec3::new(4.0, corner, 0.0);
    let turn = |node: &SdfNode, step: f64| {
        let at = |y: f64| {
            let p = c + DVec3::new(0.0, y, 0.0);
            let d = |v: DVec3| {
                let e = 0.05;
                f64::from(eval(node, (p + v * e).as_vec3()) - eval(node, (p - v * e).as_vec3()))
            };
            DVec3::new(d(DVec3::X), d(DVec3::Y), d(DVec3::Z)).normalize()
        };
        let n = (6.0 / step) as i32;
        (-n..n)
            .map(|i| {
                let low = (f64::from(i) - 0.5) * step;
                at(low).angle_between(at(low + step))
            })
            .fold(0.0, f64::max)
    };
    let (h, h4) = (turn(&hard, 0.8), turn(&hard, 0.2));
    let whole = 0.375f64.atan() + 0.625f64.atan();
    for turned in [h, h4] {
        assert!(
            (turned - whole).abs() < 2e-4,
            "the plant's corner turns by {whole}, read {h}, {h4}"
        );
    }
    let (s, s4) = (turn(&soft, 0.8), turn(&soft, 0.2));
    assert!(s4 < 0.4 * s, "a corner is left: {s}, then {s4}");
}

/// A round column of half width 150 up to the height 700, with the end join, the run-on and the soft form of a
/// large body. Of two rules for the run-on the larger one decides: the stack's own asks for .99292 of the end join,
/// 89.363, whatever the height. The soft form's falls as the body grows, and at 1500 it asks for less than that
fn tall(reach: f32) -> Body {
    Body {
        rows: vec![[150.0, 150.0, -150.0, 0.0]; 15],
        first: 0.0,
        spacing: 50.0,
        line: BentLine {
            start: 400.0,
            length: 50.0,
            ..tube(0.0).line
        },
        lowest: 100.0,
        highest: 700.0,
        end_join: 90.0,
        reach: [100.0, reach],
        ..tube(0.0)
    }
}

const LARGE: SoftFar = SoftFar {
    width: 0.5,
    from: 3.5,
    full: 12.0,
    spacing: 1.5,
    radius: 13.0,
};

/// The step past the rim, straight over the wall at the distance `up` from its edge: `J (1 - (r - e)/J)³ / 6`, `e`
/// what the soft form adds there. From the sum's bound over a flat half wall, `S <= D - (k/2) ln(D/(2 pi k))`, and
/// what the rows add to it by being added up at their middles
fn rim_step(reach: f64, up: f64) -> f64 {
    let (k, from, full, radius) = (0.5, 3.5, 12.0, 13.0);
    // the rows are 1.5 apart, added up at their middles: of a fall by e^(-s/k) that leaves a/sinh(a)
    let a = 1.5f64 / (2.0 * k);
    let s = up - 0.5 * k * (up / (2.0 * PI * k)).ln() + k * (a.sinh() / a).ln();
    let v = back_through(s, k, radius);
    let t = ((v - from) / (full - from)).clamp(0.0, 1.0);
    let e = t * t * (3.0 - 2.0 * t) * (v - up);
    90.0 * (1.0 - (reach - e) / 90.0).max(0.0).powi(3) / 6.0
}

/// A run-on shorter than the end join and 18 widths is taken as long as the step it leaves is under the last place of
/// the body's largest number, and the step is no larger than named. Without the soft form's own part the bound
/// would be .0000013, and without the rows' share .0000528: the values pass the first
#[test]
fn a_short_run_on_leaves_no_more_than_the_named_step() {
    use BentSectionStackError as E;
    let most = |r: f64| {
        (30..200)
            .map(|i| rim_step(r, 0.1 * f64::from(i)))
            .fold(0.0, f64::max)
    };
    let last = 700.0 * 2f64.powi(-23);
    assert!((most(89.6) - 7.63e-5).abs() < 1e-6, "{}", most(89.6));
    // the shortest one taken, by the closed form
    let (mut short, mut enough) = (88.0, 89.6);
    for _ in 0..40 {
        let r = f64::midpoint(short, enough);
        if most(r) > last {
            short = r;
        } else {
            enough = r;
        }
    }
    // the stack's own rule: `J (1 - q)³ / 6` no more than half a last place of the run-on `q J`
    let (mut own, mut over) = (0.9, 1.0);
    for _ in 0..40 {
        let q = f64::midpoint(own, over);
        if (1.0f64 - q).powi(3) / 6.0 > q * 2f64.powi(-24) {
            own = q;
        } else {
            over = q;
        }
    }
    let own = 90.0 * over;
    assert!((own - 89.363).abs() < 1e-3, "{own}");
    assert!(
        short - 0.02 > own + 0.02,
        "the soft form's rule has to be the larger: {short} and {own}"
    );
    let with = |r: f64| soften(&tall(r as f32), LARGE);
    assert!(with(enough + 0.02).is_ok(), "{enough}");
    // long enough for the stack alone, so the refusal is the soft form's, and it names the soft form's number
    assert!(tall((short - 0.02) as f32).build().is_ok());
    let said = with(short - 0.02).map(|_| "accepted");
    let Err(E::Reach { end: 1, least }) = said else {
        panic!("{short}: {said:?}");
    };
    let least = f64::from(least);
    assert!(
        (least - enough).abs() < 0.02 && least > own,
        "{least} named, {enough} by the closed form, {own} by the stack alone"
    );

    let b = tall(89.6);
    let node = SdfNode::BentSectionStack(Box::new(with(89.6).expect("taken")));
    let rim = f64::from(b.highest + b.reach[1]);
    // the value there is under 128: two of its last places
    let ulp = 2.0 * 128.0 * 2f64.powi(-24);
    let (mut read, mut seen) = (0, 0.0f64);
    for i in 30..200 {
        let up = 0.1 * f64::from(i);
        let y = (rim + up) as f32;
        let up = f64::from(y) - rim;
        let [v, w] = [149.9999f32, 150.0001].map(|x| eval(&node, Vec3::new(x, y, 0.0)));
        let step = f64::from((v - w).abs());
        assert!(
            step <= rim_step(89.6, up) + ulp,
            "{up}: {step} for {}",
            rim_step(89.6, up)
        );
        seen = seen.max(step);
        read += 1;
        // the estimate over a box that holds both sides
        let c = Vec3::new(150.0, y, 0.0);
        let h = Vec3::splat(1e-4);
        let over = eval_interval(&node, Vec3Interval::from_bounds(c - h, c + h));
        assert!(
            over.lo <= v.min(w) && over.hi >= v.max(w),
            "{up}: {v} and {w} outside {over:?}"
        );
    }
    assert_eq!(read, 170);
    assert!(seen > most(89.6) / 3.0, "the largest step seen is {seen}");
}

/// By hand: with `h' = 1 - k (R - k)/((V + k)(V + R))` and the change-over `B`, the largest
/// `1 + B (1/h' - 1) + B' p/h'` over `V`, `p` the most by which `V` can pass the distance behind a ball of the radius
fn named_slope(s: &SoftFar) -> f64 {
    let [k, from, full, radius] = [s.width, s.from, s.full, s.radius].map(f64::from);
    (0..=20_000)
        .map(|i| {
            let v = from + (full - from) * f64::from(i) / 10_000.0;
            let t = ((v - from) / (full - from)).min(1.0);
            let steep = rise(k, radius, v);
            let pace = 6.0 * t * (1.0 - t) / (full - from);
            1.0 + t * t * (3.0 - 2.0 * t) * (steep - 1.0) + pace * passes(k, radius, v) * steep
        })
        .fold(1.0, f64::max)
}

/// `1/h'` by hand
fn rise(k: f64, radius: f64, v: f64) -> f64 {
    1.0 / (1.0 - k * (radius - k) / ((v + k) * (v + radius)))
}

/// What the flow from the ball's surface to the skin can lose beyond `t`, over the ball's own sum
fn passes(k: f64, radius: f64, d: f64) -> f64 {
    let t = (d * (d + 2.0 * radius)).sqrt();
    let beyond = (2.0 / k + 4.0 / radius) * (t * t + 2.0 * k * t + 2.0 * k * k) / k;
    let lost = beyond * ((d - t) / k).exp() * (1.0 + d / radius) / (1.0 + d / k);
    -k * (1.0 - lost).ln() * rise(k, radius, d)
}

/// The slope of a form whose sections run on by `reach` only, by hand: the join reads the soft form with a share near
/// the rim, where the sum lacks skin. `TALL`'s numbers, rows 2 apart
fn named_near_a_rim(s: &SoftFar, join: f64, reach: f64) -> f64 {
    let [k, from, full, radius, spacing] =
        [s.width, s.from, s.full, s.radius, s.spacing].map(f64::from);
    let over = |v: f64| {
        let t = ((v - from) / (full - from)).clamp(0.0, 1.0);
        (t * t * (3.0 - 2.0 * t), 6.0 * t * (1.0 - t) / (full - from))
    };
    // what the form adds past the rim
    let a = spacing / (2.0 * k);
    let net = k * (a.sinh() / a).ln();
    let adds = (20..=2_000)
        .map(|i| {
            let d = radius.max(full) * f64::from(i) / 2_000.0;
            let v = back_through(d - 0.5 * k * (d / (2.0 * PI * k)).ln() + net, k, radius);
            over(v).0 * (v - d)
        })
        .fold(0.0, f64::max);
    // the change-over turned round: the largest distance at which the value can still be `v`, by the area of a skin
    // that fits the radius
    let far = |d: f64| {
        let fits = radius.min(d);
        let a = d + 0.5 * fits;
        let area = a.powi(3) + 3.0 * a * a * k + 6.0 * a * k * k + 6.0 * k.powi(3);
        d - k * (2.0 / 3.0 * area / (11.0 / 12.0 * fits * k * k)).ln()
    };
    let farthest = |v: f64| {
        let sum = v - k * (1.0 + v / k).ln() + k * (1.0 + v / radius).ln();
        let (mut lo, mut hi) = (v, v + 60.0 * k);
        for _ in 0..60 {
            let d = f64::midpoint(lo, hi);
            if far(d) < sum {
                lo = d;
            } else {
                hi = d;
            }
        }
        lo
    };
    let turned = (0..=2_000)
        .map(|i| {
            let v = from + (full - from) * f64::from(i) / 2_000.0;
            let (b, pace) = over(v);
            1.0 - b + (pace * (farthest(v) - v) - b).max(0.0) * rise(k, radius, v)
        })
        .fold(1.0, f64::max);
    // the join's share at a place that far from the skin which still sees the rim
    let share = |d: f64| {
        let sees = (18.0 * k * (2.0 * d + 18.0 * k)).sqrt();
        let apart = reach - adds - sees - d;
        let h = (1.0 - apart.abs() / join).max(0.0);
        if apart < 0.0 {
            1.0 - 0.5 * h * h
        } else {
            0.5 * h * h
        }
    };
    let past = 1.5 * adds / (full - from) * rise(k, radius, from);
    // a value over the distance lies no farther than `full`, one under it as far as the value can still be `full`
    let over = share(full) * (named_slope(s) - 1.0 + past);
    let under = share(farthest(full)) * (turned - 1.0);
    1.0 + over.max(under)
}

/// Where the sections run on by less than the soft form sees, the named slope is the larger one of the rim, by hand
/// 1.1114, 1.2421 and 1.4061 for these three, the first by the turned part, and the values keep it. With a run-on that is long enough it is the
/// plain one
#[test]
fn the_named_slope_of_a_short_run_on_is_the_one_near_its_rim() {
    let mut g = Lcg(29);
    let plain = named_slope(&TALL);
    for (reach, by_hand) in [(28.0f32, 1.1114), (24.0, 1.2421), (20.0, 1.4061)] {
        let b = Body {
            reach: [33.0, reach],
            ..groove()
        };
        let node = SdfNode::BentSectionStack(Box::new(soften(&b, TALL).expect("a soft form")));
        let said = f64::from(eval_lipschitz(&node));
        let want = named_near_a_rim(&TALL, 8.0, f64::from(reach));
        assert!((want - by_hand).abs() < 2e-3, "{reach}: {want}");
        assert!(want > plain + 0.05, "{reach}: {want} tells nothing apart");
        // the pieces of the crate's own way of looking put a little on top
        assert!(
            said >= want - 1e-4 && said < want + 1e-2,
            "{reach}: {said} for {want}"
        );
        let rim = b.highest + reach;
        let (mut read, mut largest) = (0, 0.0f64);
        for _ in 0..3_000 {
            let p = Vec3::new(
                g.range(40.0, 64.0),
                rim + g.range(-12.0, 4.0),
                g.range(-2.0, 2.0),
            );
            let q = p + Vec3::new(g.range(-0.5, 0.5), g.range(-0.5, 0.5), g.range(-0.5, 0.5));
            let r = f64::from(p.distance(q));
            // not across the named step past the rim
            if r < 0.1 || (p.y > rim || q.y > rim) && (p.x < 52.0) != (q.x < 52.0) {
                continue;
            }
            largest = largest.max(f64::from((eval(&node, p) - eval(&node, q)).abs()) / r);
            read += 1;
        }
        assert!(read > 1_000 && largest > 0.5, "{reach}: {read}, {largest}");
        assert!(largest < said, "{reach}: {largest} over {said}");
    }
}

/// Rows that still change before a rim: the bound of the sum there needs a straight wall over 18 widths. The last
/// rows come to rest at the height 124, 20 over the end, so the sections have to run on by 29
#[test]
fn rows_that_change_near_the_rim_are_refused_with_the_run_on_that_fits() {
    use BentSectionStackError as E;
    let with = |upper: f32| {
        let b = Body {
            rest: [0.0, 8.0],
            reach: [33.0, upper],
            ..column([60.0, 60.0, 60.0, 50.0, 40.0, 46.0, 52.0, 52.0, 56.0])
        };
        soften(&b, TALL).map(|_| "accepted")
    };
    let said = with(24.0);
    let Err(E::Reach { end: 1, least }) = said else {
        panic!("24: {said:?}");
    };
    assert!((least - 29.0).abs() < 1e-4, "{least}");
    assert_eq!(with(least), Ok("accepted"));
}

/// The named slope is worked out from the form's own numbers, and a larger stated radius gives more
#[test]
fn the_named_slope_follows_the_stated_radius() {
    let b = groove();
    let mut last = 1.0;
    for radius in [10.0f64, 12.5, 15.5] {
        let law = soften(&b, stated(radius)).expect("a soft form");
        let said = f64::from(eval_lipschitz(&SdfNode::BentSectionStack(Box::new(law))));
        let want = named_slope(&stated(radius));
        // never under it, and over it by no more than one of its 4,096 pieces: the change-over rises there by up to
        // 1.5 / 4,096, times what the sum's slope is over 1, here under 0.055
        assert!(
            said >= want - 1e-7 && said < want + 2e-5,
            "{radius}: {said} for {want}"
        );
        assert!(said > last + 1e-3, "{radius}: {said} after {last}");
        last = said;
    }
}

/// A radius too near `from`: just over `from` the sum can pull against the nearest place, and no bound is left.
/// Worked out on paper: with the width 0.5 and 3 to 8 a radius of 9.5 isn't enough and 10 is
#[test]
fn a_radius_too_near_the_start_is_refused_by_name() {
    let b = groove();
    for radius in [4.0, 8.0, 9.5] {
        let said = soften(&b, stated(radius)).map(|_| "accepted");
        assert!(
            matches!(said, Err(BentSectionStackError::SoftStart { .. })),
            "{radius}: {said:?}"
        );
    }
    assert!(soften(&b, stated(10.0)).is_ok());
}
