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
use alice_sdf::primitives::BentSectionStackData;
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

/// A stored stack that names something this form doesn't know, here another value far from the skin, is refused by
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
    assert!(!text.contains("\"soft\""), "nothing of the kind is written");
    assert!(from_json_string(&text).is_ok(), "the text itself is read");
    let named = r#"{ "width": 0.02, "from": 0.08, "full": 0.24, "spacing": 0.08 }"#;
    for soft in [named, "null"] {
        let other = text.replace(
            "\"inward\": 0.0625",
            &format!("\"soft\": {soft}, \"inward\": 0.0625"),
        );
        assert_ne!(other, text, "the name is in the text");
        let said = from_json_string(&other).expect_err("refused").to_string();
        assert!(said.contains("unknown field `soft`"), "{said}");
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
