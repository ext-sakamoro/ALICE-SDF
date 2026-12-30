//! The nearest place of the skin, found with proof.
//!
//! A patch is a rectangle of height and angle. With `m` any direction of length 1, `r` the way from the
//! patch's middle to the place, `U, V` its half sizes and `M` the bounds on the second rates,
//!
//! ```text
//! |place − S| ≥ m·r − U |m·S_h| − V |m·S_g| − (U² M_hh + 2 U V M_hg + V² M_gg)/2
//! ```
//!
//! holds over the whole patch. `m` is taken towards the place from the nearest point of the patch's flat
//! picture, which leaves only the last term where the foot lies inside. A patch whose bound isn't below the
//! best place by more than `δ` is left out, any other is halved on the side that loses more. `δ` is `1e-6` of
//! the body's height, and it is the only error: a place nearer by less than `δ` may be missed, never one
//! nearer by more.
//!
//! # Why it ends
//!
//! No count of steps ends the search; this does. Let `L` be the sum of the two sides' losses, each with its
//! share of the last term, and `s` the distance to that nearest point of the flat picture.
//!
//! - `m·r ≥ s − L`, so the bound is at least `s − 2L`
//! - the skin at that same height and angle, both inside the patch, is at most `s + L` away. It is tried
//!   whenever the patch can't be left out, whether or not the patch's middle was nearer than the best place.
//!   From then on the best place is at most `s + L` away
//! - together the bound is at least `best − 3L`, and the patch is left out at the latest when `3L ≤ δ`
//!
//! A side's loss is at most its half size times the skin's rate plus its share of the last term, so it goes to
//! 0 as that side is halved. The side halved is the one with the larger loss, so the other's is no larger, and
//! `L` goes to 0. Trying the middles alone isn't enough: where the skin runs straight in height, that side
//! loses nothing and is never halved, and a nearest place at another height than the middle is never reached.
//!
//! Author: Moroya Sakamoto

use alice_det_math::sqrt64;
use std::f64::consts::FRAC_PI_2;

use super::skin::{along, dot, length, sub, unit, Level, Skin, Spot, CELL, CELLS, V3};
use crate::compiled::real::LawMinMax;
use crate::work_stack::WorkStack;

/// Patches round a quarter turn
const FAN: u32 = 12;
/// `δ` over the body's height
const MISS: f64 = 1e-6;
/// Far away the rounding of a distance is what counts, not `δ`
const ROUNDING: f64 = 1e-12;

/// A box that holds a patch, or two such boxes
#[derive(Debug, Clone, Copy)]
struct Node {
    low: V3,
    high: V3,
    what: What,
}

#[derive(Debug, Clone, Copy)]
enum What {
    Two(u32, u32),
    /// piece, half, which of the fan
    Patch(u32, u32, u32),
}

/// The nearest place found
#[derive(Debug, Clone, Copy)]
pub(super) struct Nearest {
    pub(super) distance: f64,
    /// Which side of the skin: the distance's sign
    pub(super) outside: bool,
}

/// The tree of patches of one skin
#[derive(Debug)]
pub(super) struct Tree {
    nodes: Vec<Node>,
    root: u32,
    miss: f64,
}

/// A patch in work
#[derive(Clone, Copy)]
struct Patch {
    piece: usize,
    half: usize,
    /// middle and half size in height
    h: f64,
    u: f64,
    /// middle and half size round, in cells
    j: f64,
    v: f64,
}

/// A place on the skin during the descent
#[derive(Clone, Copy)]
struct Foot {
    piece: usize,
    half: usize,
    h: f64,
    g: f64,
    square: f64,
    spot: Spot,
}

impl Tree {
    pub(super) fn new(skin: &Skin, height: f64) -> Self {
        let mut nodes = Vec::new();
        for (i, p) in skin.pieces.iter().enumerate() {
            for half in 0..2 {
                for f in 0..FAN {
                    let (low, high) = patch_box(skin, i, half, f, p.from, p.to);
                    nodes.push(Node {
                        low,
                        high,
                        what: What::Patch(i as u32, half as u32, f),
                    });
                }
            }
        }
        let mut order: Vec<u32> = (0..nodes.len() as u32).collect();
        let root = gather(&mut nodes, &mut order);
        Self {
            nodes,
            root,
            miss: MISS * height,
        }
    }

    /// The nearest place of the skin and its side, for a place with `x ≥ 0`
    pub(super) fn nearest(&self, skin: &Skin, p: V3) -> Nearest {
        let mut best: Option<Foot> = None;
        let mut stack: WorkStack<(f64, u32), 48> = WorkStack::new();
        stack.push((0.0, self.root));
        while let Some((gap, i)) = stack.pop() {
            if best.is_some_and(|b| gap >= b.square) {
                continue;
            }
            match self.nodes[i as usize].what {
                What::Two(a, b) => {
                    let near = |i: u32| (gap_to(&self.nodes[i as usize], p), i);
                    let (a, b) = (near(a), near(b));
                    // the nearer one is looked at first
                    let (first, then) = if b.0 < a.0 { (b, a) } else { (a, b) };
                    stack.push(then);
                    stack.push(first);
                }
                What::Patch(piece, half, fan) => {
                    let from = &skin.pieces[piece as usize];
                    let width = f64::from(CELLS / FAN);
                    self.search(
                        skin,
                        p,
                        Patch {
                            piece: piece as usize,
                            half: half as usize,
                            h: f64::midpoint(from.from, from.to),
                            u: 0.5 * (from.to - from.from),
                            j: (f64::from(fan) + 0.5) * width,
                            v: 0.5 * width,
                        },
                        &mut best,
                    );
                }
            }
        }
        best.map_or(
            Nearest {
                distance: f64::INFINITY,
                outside: true,
            },
            |b| Nearest {
                distance: sqrt64(b.square),
                outside: dot(sub(p, b.spot.at), Skin::outward(&b.spot, b.half)) >= 0.0,
            },
        )
    }

    /// Everything in one patch that could be nearer than `best`
    fn search(&self, skin: &Skin, p: V3, whole: Patch, best: &mut Option<Foot>) {
        let mut stack: WorkStack<Patch, 32> = WorkStack::new();
        stack.push(whole);
        while let Some(q) = stack.pop() {
            #[cfg(test)]
            tests::spend();
            let piece = &skin.pieces[q.piece];
            let level = skin.level(piece, q.h);
            let spot = skin.spot(&level, q.half, skin.round_at(q.j));
            let r = sub(p, spot.at);
            let square = dot(r, r);
            if best.is_none_or(|b| square < b.square) {
                *best = Some(settle(
                    skin,
                    p,
                    Foot {
                        piece: q.piece,
                        half: q.half,
                        h: q.h,
                        g: q.j * CELL,
                        square,
                        spot,
                    },
                ));
            }
            let m = piece.rates[q.half];
            let v = q.v * CELL;
            // towards the place from the nearest point of the flat picture
            let foot = |a: V3, half: f64| {
                let s = dot(a, a);
                if s > 0.0 {
                    (dot(r, a) / s).law_max(-half).law_min(half)
                } else {
                    0.0
                }
            };
            let (up, round) = (foot(spot.h, q.u), foot(spot.g, v));
            let flat = along(along(r, spot.h, -up), spot.g, -round);
            let size = length(flat);
            let turned = 0.5 * q.u * v * m.hg;
            let curved = [0.5 * q.u * q.u * m.hh + turned, 0.5 * v * v * m.gg + turned];
            let (mut bound, mut loss) = (0.0, curved);
            if size > 0.0 {
                let d = flat.map(|x| x / size);
                loss[0] += q.u * dot(d, spot.h).abs();
                loss[1] += v * dot(d, spot.g).abs();
                bound = dot(d, r) - loss[0] - loss[1];
            }
            let left_out = |best: &Option<Foot>| {
                let far = best.map_or(f64::INFINITY, |b| sqrt64(b.square));
                bound >= far - self.miss - ROUNDING * far
            };
            if left_out(best) {
                continue;
            }
            // the skin where the flat picture is nearest: without it the search need not end
            let start = Foot {
                piece: q.piece,
                half: q.half,
                h: q.h,
                g: q.j * CELL,
                square,
                spot,
            };
            let there = placed(
                skin,
                p,
                start,
                (q.h + up).law_max(piece.from).law_min(piece.to),
                (start.g + round).law_max(0.0).law_min(FRAC_PI_2),
            );
            if best.is_none_or(|b| there.square < b.square) {
                *best = Some(settle(skin, p, there));
                if left_out(best) {
                    continue;
                }
            }
            // halve the side that loses more
            let parts = if loss[0] >= loss[1] {
                let u = 0.5 * q.u;
                [Patch { h: q.h - u, u, ..q }, Patch { h: q.h + u, u, ..q }]
            } else {
                let v = 0.5 * q.v;
                [Patch { j: q.j - v, v, ..q }, Patch { j: q.j + v, v, ..q }]
            };
            stack.push(parts[1]);
            stack.push(parts[0]);
        }
    }

    /// A box that holds the skin between two heights
    pub(super) fn around(skin: &Skin, low: f64, high: f64) -> (V3, V3) {
        let mut out = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for (i, p) in skin.pieces.iter().enumerate() {
            let (from, to) = (p.from.law_max(low), p.to.law_min(high));
            if from >= to {
                continue;
            }
            for half in 0..2 {
                for f in 0..FAN {
                    let (a, b) = patch_box(skin, i, half, f, from, to);
                    out = joined(out, (a, b));
                }
            }
        }
        out
    }
}

/// The box of a patch: its middle, the reach of the two first rates and the bound on what is left
fn patch_box(skin: &Skin, i: usize, half: usize, fan: u32, from: f64, to: f64) -> (V3, V3) {
    let piece = &skin.pieces[i];
    let (h, u) = (f64::midpoint(from, to), 0.5 * (to - from));
    let cells = f64::from(CELLS / FAN);
    let v = 0.5 * cells * CELL;
    let level = skin.level(piece, h);
    let s = skin.spot(&level, half, skin.round_at((f64::from(fan) + 0.5) * cells));
    let m = piece.rates[half];
    let rest = 0.5 * u * u * m.hh + u * v * m.hg + 0.5 * v * v * m.gg;
    let reach = [0, 1, 2].map(|k| u * s.h[k].abs() + v * s.g[k].abs() + rest);
    (sub(s.at, reach), along(s.at, reach, 1.0))
}

fn joined(a: (V3, V3), b: (V3, V3)) -> (V3, V3) {
    (
        [0, 1, 2].map(|k| a.0[k].law_min(b.0[k])),
        [0, 1, 2].map(|k| a.1[k].law_max(b.1[k])),
    )
}

/// Squared distance from a place to a box, 0 inside
fn gap_to(n: &Node, p: V3) -> f64 {
    let d = [0, 1, 2].map(|k| (n.low[k] - p[k]).law_max(p[k] - n.high[k]).law_max(0.0));
    dot(d, d)
}

/// Pair the boxes of `order` into one tree: always in halves, along the longest side of their middles
fn gather(nodes: &mut Vec<Node>, order: &mut [u32]) -> u32 {
    if order.len() == 1 {
        return order[0];
    }
    let twice = |n: &Node, k: usize| n.low[k] + n.high[k];
    let spread = [0, 1, 2].map(|k| {
        let (low, high) = order
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |m, i| {
                let c = twice(&nodes[*i as usize], k);
                (m.0.law_min(c), m.1.law_max(c))
            });
        high - low
    });
    let mut axis = 0;
    for k in 1..3 {
        if spread[k] > spread[axis] {
            axis = k;
        }
    }
    // equal middles keep their order by number, so the tree is the same everywhere
    order.sort_by(|a, b| {
        twice(&nodes[*a as usize], axis)
            .total_cmp(&twice(&nodes[*b as usize], axis))
            .then(a.cmp(b))
    });
    let (left, right) = order.split_at_mut(order.len() / 2);
    let (a, b) = (gather(nodes, left), gather(nodes, right));
    let (l, r) = (nodes[a as usize], nodes[b as usize]);
    let (low, high) = joined((l.low, l.high), (r.low, r.high));
    nodes.push(Node {
        low,
        high,
        what: What::Two(a, b),
    });
    nodes.len() as u32 - 1
}

/// From a place on the skin down to the nearest one it leads to, across the pieces.
///
/// Only the distance's exactness hangs on it, not the proof: whatever this misses, the bounds find.
fn settle(skin: &Skin, p: V3, start: Foot) -> Foot {
    let mut foot = start;
    loop {
        let before = foot.square;
        let (next, push) = settle_in(skin, p, foot);
        foot = next;
        let over = match push {
            Push::None => return foot,
            Push::Down if foot.piece > 0 => Foot {
                piece: foot.piece - 1,
                ..foot
            },
            Push::Up if foot.piece + 1 < skin.pieces.len() => Foot {
                piece: foot.piece + 1,
                ..foot
            },
            Push::Round => Foot {
                half: 1 - foot.half,
                ..foot
            },
            _ => return foot,
        };
        // the same place seen from the neighbour, and only on if that leads further down
        let over = placed(skin, p, over, over.h, over.g);
        let (next, _) = settle_in(skin, p, over);
        if next.square >= foot.square || next.square >= before {
            return foot;
        }
        foot = next;
    }
}

/// The side a descent was held at
enum Push {
    None,
    Down,
    Up,
    Round,
}

fn placed(skin: &Skin, p: V3, foot: Foot, h: f64, g: f64) -> Foot {
    let level = skin.level(&skin.pieces[foot.piece], h);
    let u = unit(skin.exponent, g);
    let spot = skin.spot(&level, foot.half, [u.x, u.z, u.x1, u.z1]);
    let r = sub(p, spot.at);
    Foot {
        h,
        g,
        square: dot(r, r),
        spot,
        ..foot
    }
}

/// Newton's steps on the squared distance, held inside one piece and half; a step that doesn't lead down is
/// halved, and where the second rates don't bend upwards the first rates alone give the step
fn settle_in(skin: &Skin, p: V3, start: Foot) -> (Foot, Push) {
    let piece = &skin.pieces[start.piece];
    let mut foot = start;
    let (tall, round) = (piece.to - piece.from, FRAC_PI_2);
    let held = |foot: &Foot, dh: f64, dg: f64| {
        (
            (foot.h <= piece.from && dh < 0.0) || (foot.h >= piece.to && dh > 0.0),
            (foot.g <= 0.0 && dg < 0.0) || (foot.g >= round && dg > 0.0),
        )
    };
    for _ in 0..64 {
        let level: Level = skin.level(piece, foot.h);
        let u = unit(skin.exponent, foot.g);
        let s = foot.spot;
        let two = skin.second(&level, foot.half, &u);
        let r = sub(p, s.at);
        // downhill
        let (dh, dg) = (dot(r, s.h), dot(r, s.g));
        let (aa, bb, ab) = (dot(s.h, s.h), dot(s.g, s.g), dot(s.h, s.g));
        let (hh, gg, hg) = (
            aa - dot(r, two.hh),
            bb - dot(r, two.gg),
            ab - dot(r, two.hg),
        );
        let (stop_h, stop_g) = held(&foot, dh, dg);
        let single = |d: f64, full: f64, plain: f64| {
            let by = if full > 1e-3 * plain { full } else { plain };
            if by > 0.0 {
                d / by
            } else {
                0.0
            }
        };
        // the determinant of a symmetric matrix: hg stands twice
        #[allow(clippy::suspicious_operation_groupings)]
        let det = hh * gg - hg * hg;
        let (mut sh, mut sg) = match (stop_h, stop_g) {
            (true, true) => (0.0, 0.0),
            (true, false) => (0.0, single(dg, gg, bb)),
            (false, true) => (single(dh, hh, aa), 0.0),
            (false, false) if hh > 0.0 && gg > 0.0 && det > 1e-6 * hh * gg => {
                ((dh * gg - dg * hg) / det, (dg * hh - dh * hg) / det)
            }
            (false, false) => (single(dh, hh, aa), single(dg, gg, bb)),
        };
        let mut moved = false;
        for _ in 0..48 {
            let h = (foot.h + sh).law_max(piece.from).law_min(piece.to);
            let g = (foot.g + sg).law_max(0.0).law_min(round);
            if h == foot.h && g == foot.g {
                break;
            }
            let next = placed(skin, p, foot, h, g);
            if next.square < foot.square {
                let far = (h - foot.h).abs() > 1e-13 * tall || (g - foot.g).abs() > 1e-13;
                foot = next;
                moved = far;
                break;
            }
            sh *= 0.5;
            sg *= 0.5;
        }
        if !moved {
            break;
        }
    }
    let r = sub(p, foot.spot.at);
    let (dh, dg) = (dot(r, foot.spot.h), dot(r, foot.spot.g));
    let push = if foot.h <= piece.from && dh < 0.0 {
        Push::Down
    } else if foot.h >= piece.to && dh > 0.0 {
        Push::Up
    } else if foot.g >= round && dg > 0.0 {
        Push::Round
    } else {
        Push::None
    };
    (foot, push)
}

#[cfg(test)]
mod tests {
    use super::super::{BentLine, BentSectionStack, BentSectionStackData, SectionRow};
    use glam::Vec3;
    use std::cell::Cell;

    thread_local! {
        /// Patches looked at, and how many may be
        static SPENT: Cell<(u64, u64)> = const { Cell::new((0, u64::MAX)) };
    }

    /// One patch more. Over the limit the search itself is stopped, so a search without an end turns red
    /// by its count and in no time
    pub(super) fn spend() {
        SPENT.with(|s| {
            let (n, most) = s.get();
            assert!(n < most, "more than {most} patches for one place");
            s.set((n + 1, most));
        });
    }

    /// Unlike sections, straight run-ons at both ends, bent by `angle`
    #[allow(
        clippy::disallowed_methods,
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "numbers of a test body, not of the law"
    )]
    fn waisted(angle: f32, reach: f32) -> BentSectionStack {
        let row = |i: usize| {
            let y = f64::from(-0.5 + 0.5 * i as f32);
            let w = 1.1 - 0.35 * (-(y - 2.4).powi(2)).exp();
            let m = 0.1 * (0.8 * y).sin();
            SectionRow {
                half_width: w as f32,
                front: (m + 0.75 * w + 0.05) as f32,
                back: (m - 0.65 * w) as f32,
                middle: m as f32,
            }
        };
        let line = BentLine {
            start: 3.5,
            length: 1.5,
            angle,
            ease: 0.1,
            depth: 0.0,
        };
        BentSectionStack::from_data(BentSectionStackData {
            rows: (0..13).map(row).collect(),
            first: -0.5,
            spacing: 0.5,
            exponent: 2.25,
            line,
            lowest: 0.0,
            highest: 5.0,
            end_join: 0.6,
            reach: [reach; 2],
            inward: 0.0,
            rest: [0.1, 0.1],
        })
        .expect("a stack")
    }

    /// Places whose nearest skin lies in the straight run-on, at another height than the middle of any patch
    /// halved in angle alone: angle, reach, and the place by its bits. With the middles alone the search had
    /// no end here
    const STRAIGHT: [(f32, f32, [u32; 3]); 13] = [
        (0.4, 0.7, [0xbe0a_cf00, 0x3f9c_abae, 0x408d_3aef]),
        (0.4, 0.7, [0x403a_46b9, 0x3f99_e4db, 0x408d_7fec]),
        (0.4, 0.7, [0x400c_6b26, 0x3f86_98c2, 0x4080_7de8]),
        (0.4, 0.7, [0x3fe8_f35c, 0x3fc3_8908, 0x40a6_80aa]),
        (0.9, 0.7, [0x3f73_4071, 0x407d_f84d, 0x40a3_e573]),
        (0.9, 0.7, [0x3dcc_2260, 0x3f80_1eac, 0x4030_391c]),
        (0.9, 0.7, [0x3f97_33b8, 0x4033_7fe4, 0x4082_784a]),
        (0.9, 0.7, [0xbeb3_f478, 0x4087_e536, 0x40a9_e06a]),
        (0.9, 0.7, [0x4029_6418, 0x4031_0d5e, 0x4082_0d88]),
        (0.9, 0.7, [0xbeb8_7c50, 0x406e_e0b2, 0x409b_ce68]),
        (0.9, 0.7, [0x3f6e_ad0c, 0x4082_7bba, 0x40a6_bdd6]),
        (0.9, 0.7, [0x4002_a262, 0x406d_8742, 0x409c_301e]),
        (0.9, 1.6, [0x3d87_1020, 0x4018_5d30, 0x406d_e122]),
    ];

    /// Most patches one place may take. At 200,000 places drawn at random in a box round these bodies the
    /// most was 1,276, at the places above 273: sixteen times the first leaves room for another rounding,
    /// and a search without an end passes any number
    const MOST: u64 = 20_000;

    #[test]
    fn the_search_ends_where_the_skin_runs_straight() {
        for (angle, reach, bits) in STRAIGHT {
            let node = waisted(angle, reach);
            let p = Vec3::from_array(bits.map(f32::from_bits));
            SPENT.with(|s| s.set((0, MOST)));
            let v = node.eval(p);
            let (n, _) = SPENT.with(|s| s.replace((0, u64::MAX)));
            assert!(v.is_finite(), "{v} at {p}");
            assert!(n > 0, "nothing was counted at {p}");
        }
    }
}
