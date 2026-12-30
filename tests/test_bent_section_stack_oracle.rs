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
//! - far from the skin (`SoftFar`) the hard change-over between two nearest places is replaced by the
//!   sum over all places, `S = −k ln(Σ A e^(−r/k) / 2πk²)`, read through the inverse of a ball's own
//!   curve. The sum is made here on a net of its own, four times finer than the node's spacing
//!
//! Author: Moroya Sakamoto
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
#![allow(
    clippy::disallowed_methods,
    reason = "the judge is the platform's own sin, cos, powf and hypot in f64, not the crate's kernels"
)]

use alice_sdf::eval::eval;
use alice_sdf::interval::{eval_interval, eval_lipschitz, Vec3Interval};
use alice_sdf::types::{
    BentLine, BentSectionStack, BentSectionStackError, SdfNode, SectionRow, SoftFar,
};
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
    reach: f32,
    inward: f32,
    rest: [f32; 2],
}

impl Body {
    fn build(&self) -> Result<BentSectionStack, BentSectionStackError> {
        BentSectionStack::new(
            self.rows
                .iter()
                .map(|r| SectionRow {
                    half_width: r[0],
                    front: r[1],
                    back: r[2],
                    middle: r[3],
                })
                .collect(),
            self.first,
            self.spacing,
            self.exponent,
            self.line,
            [self.lowest, self.highest],
            self.end_join,
            self.reach,
            self.inward,
            self.rest,
        )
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
        reach: 0.7,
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
        f64::from(b.highest + b.reach),
        f64::from(b.lowest - b.reach),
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
    for angle in [0.0f32, 0.4, 0.9] {
        let b = tube(angle);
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
        0.5 * (0.5 + t) * (0.5 + t),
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
    let y = if y < (lo + hi) / 2.0 {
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
        f64::from(b.highest + b.reach),
        f64::from(b.lowest - b.reach),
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
        f64::from(b.highest + b.reach),
        f64::from(b.lowest - b.reach),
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
    for angle in [0.0f32, 0.4, 0.9] {
        let b = waisted(angle);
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
            let m = 0.5 * (lo + hi);
            if eval(&node, Vec3::new(m, y, z)) < 0.0 {
                lo = m
            } else {
                hi = m
            }
        }
        f64::from(0.5 * (lo + hi))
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
        &|b| b.reach = 0.59,
        |e| matches!(e, E::Reach { .. }),
        "sections end within the join",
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
        "an end inside the bend",
    );
    assert_eq!(seen, 20);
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
    // over the rim the sign changes; with the reach at least the join's width no step is left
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
        reach: 3.0,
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
            let e = Body { reach, ..b.clone() }.build().expect_err("it leans");
            assert_eq!(e, E::Rim { end }, "reach {reach}");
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

// ---- the soft form far from the skin ----

// The waisted body's narrow sections have two nearest places from about 0.3 inside the skin on
// (depth² / half width), so the soft form has to be full before that
const SOFT: SoftFar = SoftFar {
    width: 0.02,
    from: 0.08,
    full: 0.24,
    spacing: 0.08,
};

/// the reach the soft form asks for: the end join and 18 widths
fn long(b: Body) -> Body {
    Body { reach: 1.6, ..b }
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
        f64::from(b.highest + b.reach),
        f64::from(b.lowest - b.reach),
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
        let m = 0.5 * (lo + hi);
        if h(m) < s {
            lo = m
        } else {
            hi = m
        }
    }
    0.5 * (lo + hi)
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
        let radius = f64::from(law.tightest_radius());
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
        let y = f64::from(g.range(b.lowest - b.reach, b.highest + b.reach));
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
    for angle in [0.0f32, 0.9] {
        let node = SdfNode::BentSectionStack(Box::new(soft_node(&long(waisted(angle)))));
        assert_eq!(eval_lipschitz(&node).to_bits(), 1.002f32.to_bits());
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
    assert!(largest > 0.95 && largest < 1.002, "largest slope {largest}");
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
    assert!(largest > 0.5 && largest < 1.002, "largest slope {largest}");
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
        reach: 0.5,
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
/// the stride. A radius found too large would show in the radius here, and as a step
#[test]
fn no_step_where_the_law_takes_over_at_a_sharp_tip() {
    let b = bumped();
    let law = b
        .build()
        .expect("a valid stack")
        .soften_far(SoftFar {
            width: 0.02,
            from: 0.1,
            full: 0.11,
            spacing: 0.04,
        })
        .expect("a valid soft form");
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
        assert!(past(0.05).abs() < 1e-6, "the way isn't the distance");
        assert!(past(0.15).abs() > 1e-4, "the law isn't seen at all");
        // the value starts to count later inside, where the skin closes round the place
        let (start, over) = if side > 0.0 {
            (0.08, 0.025)
        } else {
            (0.11, 0.05)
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
        assert!(steps[2] < 2e-4, "side {side}: a step of {}", steps[2]);
        assert!(steps[2] < 0.4 * steps[1] + 1e-6, "side {side}: {steps:?}");
    }
}

/// One step of the node's net goes at most `spacing` along the skin, also where a step of height
/// alone would go further, and the tightest radius is not larger than any found on the skin
#[test]
fn the_net_is_even_along_the_skin() {
    let b = long(waisted(0.9));
    let law = soft_node(&b);
    let net = law.places();
    assert!(net.len() > 10 && net[0].len() > 10, "an empty net");
    let mut longest = 0.0f64;
    for i in 0..net.len() {
        for j in 0..net[0].len() {
            let next = net[i][(j + 1) % net[i].len()];
            longest = longest.max(net[i][j].distance(next));
            if i + 1 < net.len() {
                longest = longest.max(net[i][j].distance(net[i + 1][j]));
            }
        }
    }
    assert!(
        longest <= f64::from(SOFT.spacing) * (1.0 + 1e-6),
        "a step of {longest}"
    );
    assert!(longest > 0.3 * f64::from(SOFT.spacing), "far too dense");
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
                width: 0.03,
                from: 0.13,
                full: 0.2,
                ..SOFT
            })
            .is_ok(),
        "a start at 4.3 widths is far enough"
    );
    // the upper end has to come to rest, or two heights are equally near too close to the skin
    let dead = Body {
        rest: [0.1, 0.0],
        ..b.clone()
    };
    assert!(matches!(refuse(&dead, SOFT), E::Rest { .. }));
    // the sections run on by the end join and 18 widths
    let short = Body { reach: 0.9, ..b };
    assert!(matches!(refuse(&short, SOFT), E::Reach { .. }));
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
        Err(E::Sheet { distance }) => {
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
            Err(E::Sheet { distance }) => assert!(
                (f64::from(distance) - least.0).abs() < 1e-3,
                "{middle}: {distance} for {}",
                least.0
            ),
            other => panic!("{middle}: {:?}", other.map(|_| "accepted")),
        }
    }
    assert!(between >= 3, "only {between} necks between two heights");
}

/// Only the numbers are stored: read back they give the same bits, and a text that was changed is checked
/// again, the soft form too
#[test]
fn a_stored_stack_is_read_back_and_checked_again() {
    use alice_sdf::io::{from_json_string, to_json_string};
    use alice_sdf::types::SdfTree;
    let mut g = Lcg(71);
    let mut b = long(waisted(0.9));
    b.inward = 0.0625;
    let hard = b.node();
    for (node, soft) in [
        (b.node(), false),
        (SdfNode::BentSectionStack(Box::new(soft_node(&b))), true),
    ] {
        let tree = SdfTree::new(node);
        let text = to_json_string(&tree).expect("written");
        let back = from_json_string(&text).expect("read");
        let mut told = 0;
        for _ in 0..1_000 {
            let p = g.place();
            let v = eval(&tree.root, p);
            assert_eq!(v.to_bits(), eval(&back.root, p).to_bits(), "{p}");
            told += usize::from(v.to_bits() != eval(&hard, p).to_bits());
        }
        assert_eq!(told > 50, soft, "{told} places tell the soft form");
        let slope = if soft { 1.002f32 } else { 1.0 };
        assert_eq!(eval_lipschitz(&back.root).to_bits(), slope.to_bits());
        let broken = text.replace("\"inward\": 0.0625", "\"inward\": 9.5");
        assert_ne!(broken, text, "the length is in the text");
        let said = from_json_string(&broken).expect_err("refused").to_string();
        assert!(said.contains("9.5") || said.contains("end plane"), "{said}");
    }
}

/// The box of a thickened stack holds every place the thickening adds, the soft form's too
#[test]
fn the_box_of_a_thickened_stack_holds_what_it_adds() {
    use alice_sdf::tight_aabb::compute_tight_aabb;
    let b = long(waisted(0.9));
    let mut g = Lcg(73);
    for node in [b.node(), SdfNode::BentSectionStack(Box::new(soft_node(&b)))] {
        let node = node.round(0.5);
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
}

/// A place that isn't one gives no number, and no search that doesn't end
#[test]
fn places_that_are_no_places_end() {
    let node = waisted(0.9).node();
    assert!(eval(&node, Vec3::new(f32::NAN, 0.0, 0.0)).is_nan());
    assert!(eval(&node, Vec3::new(f32::INFINITY, 0.0, 0.0)) == f32::INFINITY);
    let far = eval(&node, Vec3::new(1.0e30, 0.0, 0.0));
    assert!((far / 1.0e30 - 1.0).abs() < 1e-6, "{far}");
}
