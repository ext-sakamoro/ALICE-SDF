//! `FadeOf::LineDepth` and `FadeOf::LineHeight`: a value added along a line that is bent once, with two amounts.
//!
//! oracle (f64, written out here, never the crate's own function):
//! - the line laid out in 20,000 steps by Simpson's rule from its angle; the nearest place by going through all of
//!   them, then one step of Newton's
//! - `d + (A0 + (A1 − A0) F0) · F1 · …`, `F = t²(3 − 2t)` of what each fade reads
//! - slope: `1 + a Σ 1.5 l/|to − from| + |A1 − A0| 1.5 l0/|to0 − from0|`, `l` 1 for the depth and
//!   `1/(1 − n1/R)` for the height, `n1` where the product closes and `R = length/angle`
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
    AddByPlaceData, Fade, FadeError, FadeOf, JoinAroundData, JoinAroundError, OtherAmount,
    SmoothKernel,
};
use alice_sdf::primitives::BentLine;
use alice_sdf::types::SdfNode;
use glam::Vec3;
use std::f32::consts::PI;

const RADIUS: f32 = 0.8;
const STEPS: usize = 20_000;
/// How far the laid out line goes on past each end of the bend
const ON: f64 = 1.6;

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

const fn line(angle: f32, ease: f32) -> BentLine {
    BentLine {
        start: 0.3,
        length: 0.6,
        angle,
        ease,
        depth: 0.1,
    }
}

/// Straight, barely bent, bent, turned round; with a dead start, with an ease, with nothing but ease
fn lines() -> Vec<BentLine> {
    let mut all = Vec::new();
    for angle in [0.0, 0.02, 1.0, PI] {
        for ease in [0.0, 0.25, 0.6] {
            all.push(line(angle, ease));
        }
    }
    all
}

/// The bend's smallest radius, at most 1: a line that hardly bends has its centre outside the room
fn radius(l: &BentLine) -> f32 {
    (l.length / l.angle).min(1.0)
}

/// One place of the laid out line
#[derive(Clone, Copy)]
struct Step {
    way: f64,
    y: f64,
    z: f64,
    angle: f64,
    curving: f64,
}

struct Laid {
    line: BentLine,
    steps: Vec<Step>,
}

/// What the oracle reads at a place
#[derive(Clone, Copy)]
struct Read {
    depth: f64,
    height: f64,
    way: f64,
    /// how often the place changes from before to behind, or back, inside each of the two eases
    turns: [usize; 2],
    /// how much farther the second nearest place is
    clear: f64,
}

impl Laid {
    fn new(line: BentLine) -> Self {
        let (l, e) = (f64::from(line.length), f64::from(line.ease));
        let k = f64::from(line.angle) / l;
        let angle = |w: f64| {
            // the turn made on one ease, u from 0 to 1 along it
            let part = |u: f64| k * e * (u.powi(3) - 0.5 * u.powi(4));
            let (a, b) = (-0.5 * e, 0.5 * e);
            if w <= a {
                0.0
            } else if w < b {
                part((w - a) / e)
            } else if w <= l + a {
                k * w
            } else if w < l + b {
                k * l - part((l + b - w) / e)
            } else {
                k * l
            }
        };
        let curving = |w: f64| {
            let near = (w + 0.5 * e).min(l + 0.5 * e - w);
            if near <= 0.0 {
                0.0
            } else if near >= e {
                k
            } else {
                let u = near / e;
                k * u * u * (3.0 - 2.0 * u)
            }
        };
        let h = (l + 2.0 * ON) / STEPS as f64;
        let (mut y, mut z) = (f64::from(line.start) + ON, f64::from(line.depth));
        let mut steps = Vec::with_capacity(STEPS + 1);
        for i in 0..=STEPS {
            let way = -ON + h * i as f64;
            steps.push(Step {
                way,
                y,
                z,
                angle: angle(way),
                curving: curving(way),
            });
            let (a, m, b) = (angle(way), angle(way + 0.5 * h), angle(way + h));
            y -= h / 6.0 * (a.cos() + 4.0 * m.cos() + b.cos());
            z += h / 6.0 * (a.sin() + 4.0 * m.sin() + b.sin());
        }
        Self { line, steps }
    }

    /// How far a place lies along a step's direction, and to the side the line bends to
    fn seen(s: &Step, p: Vec3) -> (f64, f64) {
        let (dy, dz) = (f64::from(p.y) - s.y, f64::from(p.z) - s.z);
        let (sin, cos) = s.angle.sin_cos();
        (dz * sin - dy * cos, dy * sin + dz * cos)
    }

    fn read(&self, p: Vec3) -> Read {
        let (l, e) = (f64::from(self.line.length), f64::from(self.line.ease));
        let mut turns = [0; 2];
        let mut found: Vec<(f64, f64)> = Vec::new();
        let mut before = Self::seen(&self.steps[0], p).0;
        for pair in self.steps.windows(2) {
            let (along, off) = Self::seen(&pair[1], p);
            if (before > 0.0) != (along > 0.0) {
                for (turn, middle) in turns.iter_mut().zip([0.0, l]) {
                    *turn += usize::from((pair[1].way - middle).abs() < 0.5 * e);
                }
            }
            if before > 0.0 && along <= 0.0 {
                let more = along / (1.0 - pair[1].curving * off);
                let off = off.signum() * (off * off + along * (along - more)).sqrt();
                found.push((off, pair[1].way + more));
            }
            before = along;
        }
        found.sort_by(|a, b| a.0.abs().total_cmp(&b.0.abs()));
        let (off, way) = found[0];
        Read {
            depth: off + f64::from(self.line.depth),
            height: f64::from(self.line.start) - way,
            way,
            turns,
            clear: found.get(1).map_or(f64::MAX, |b| b.0.abs() - off.abs()),
        }
    }

    /// The place `off` to the side of a way along the line
    fn beside(&self, way: f32, off: f32) -> (f32, f32) {
        let h = (f64::from(self.line.length) + 2.0 * ON) / STEPS as f64;
        let s = &self.steps[((f64::from(way) + ON) / h) as usize];
        let (sin, cos) = s.angle.sin_cos();
        let off = f64::from(off);
        ((s.y + off * sin) as f32, (s.z + off * cos) as f32)
    }

    /// A place of the room round the bend: from .4 outside the line to 1.6 radii inside it
    fn place(&self, g: &mut Lcg) -> Vec3 {
        let way = g.range(-0.4, 1.0);
        let off = g.range(-0.4, 1.6 * radius(&self.line));
        let (y, z) = self.beside(way, off);
        Vec3::new(g.range(-0.5, 0.5), y, z)
    }
}

const fn ball() -> SdfNode {
    SdfNode::sphere(RADIUS)
}

/// Rounded as the crate's own: the distance in single precision
fn ball_at(p: Vec3) -> f64 {
    p.as_dvec3().length() - f64::from(RADIUS)
}

fn smooth(f: &Fade, x: f64) -> f64 {
    let (from, to) = (f64::from(f.from), f64::from(f.to));
    let t = ((x - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn fade(f: &Fade, p: Vec3, read: &Read) -> f64 {
    match f.of {
        FadeOf::LineDepth { .. } => smooth(f, read.depth),
        FadeOf::LineHeight { .. } => smooth(f, read.height),
        FadeOf::Along { point, direction } => smooth(
            f,
            (p - point).as_dvec3().dot(direction.as_dvec3().normalize()),
        ),
        FadeOf::Aside { .. } | FadeOf::Distance { .. } | FadeOf::Value => {
            unreachable!("not used here")
        }
    }
}

/// Falls to 0 at `share` of the radius on the inner side of the line
fn closing(l: BentLine, share: f32) -> Fade {
    let r = radius(&l);
    Fade {
        of: FadeOf::LineDepth { line: l },
        from: l.depth + share * r,
        to: l.depth + 0.4 * r,
    }
}

const fn height(l: BentLine) -> Fade {
    Fade {
        of: FadeOf::LineHeight { line: l },
        from: 0.6,
        to: -0.6,
    }
}

/// Two amounts along a line, closed at .85 of the radius; the second one stands on one side
fn hollow(l: BentLine) -> AddByPlaceData {
    AddByPlaceData {
        amount: 0.1,
        fades: vec![closing(l, 0.85), height(l)],
        other: Some(OtherAmount {
            amount: -0.05,
            fade: Fade {
                of: FadeOf::Along {
                    point: Vec3::ZERO,
                    direction: Vec3::X,
                },
                from: -0.3,
                to: 0.4,
            },
        }),
    }
}

/// The same with the choice made by the height
fn by_height(l: BentLine) -> AddByPlaceData {
    AddByPlaceData {
        amount: 0.1,
        fades: vec![closing(l, 0.85)],
        other: Some(OtherAmount {
            amount: -0.05,
            fade: height(l),
        }),
    }
}

fn wanted(add: &AddByPlaceData, p: Vec3, read: &Read) -> f64 {
    let all: f64 = add.fades.iter().map(|f| fade(f, p, read)).product();
    let (a0, more) = add.other.as_ref().map_or((add.amount, 0.0), |o| {
        (
            add.amount,
            (f64::from(o.amount) - f64::from(add.amount)) * fade(&o.fade, p, read),
        )
    });
    ball_at(p) + all * (f64::from(a0) + more)
}

/// The signed distance from the line, read on both sides of it and past the bend's centre
#[test]
fn depth_is_the_distance_from_the_line() {
    let mut g = Lcg(101);
    // above, first ease, arc, last ease, below; and places before and behind which one ease passes by twice
    let (mut pieces, mut twice) = ([0_usize; 5], [0_usize; 2]);
    for l in lines() {
        let laid = Laid::new(l);
        let add = AddByPlaceData {
            amount: 1.0,
            fades: vec![Fade {
                of: FadeOf::LineDepth { line: l },
                from: l.depth - 0.8,
                to: l.depth + 0.8,
            }],
            other: None,
        };
        let tree = ball().add_by_place(add.clone()).expect("needs no closing");
        for _ in 0..500 {
            let p = laid.place(&mut g);
            let read = laid.read(p);
            let (got, want) = (f64::from(eval(&tree, p)), wanted(&add, p, &read));
            assert!((got - want).abs() < 2e-6, "{l:?} at {p}: {got} vs {want}");
            let (e, w) = (0.5 * f64::from(l.ease), read.way);
            let ends = [-e, e, f64::from(l.length) - e, f64::from(l.length) + e];
            if l.angle > 0.0 {
                pieces[ends.iter().filter(|&&end| w > end).count()] += 1;
                for (n, turns) in twice.iter_mut().zip(read.turns) {
                    *n += usize::from(turns > 1);
                }
            }
        }
    }
    assert!(pieces.iter().all(|&n| n > 300), "places {pieces:?}");
    assert!(twice.iter().all(|&n| n > 30), "passed twice {twice:?}");
}

/// Where a bend without an ease ends, no place may fall between its last piece and the straight part below it
///
/// oracle: such a bend is a piece of a circle about `(start, depth + R)`, and on the plane through that centre and
/// the bend's end the signed distance is `R − r`, `r` the distance from the centre. The places are put onto that
/// plane near `z = 0`, where single precision is finest: within a few units in the last place of `y`.
#[test]
fn no_place_falls_between_a_dead_end_and_the_straight_part() {
    let mut g = Lcg(149);
    // lines whose curving times length isn't their angle to the last bit, and places read on them
    let (mut apart, mut read) = (0_usize, 0_usize);
    for _ in 0..20_000 {
        let l = BentLine {
            start: g.range(-0.5, 0.5),
            length: g.range(1.0, 2.0),
            angle: g.range(0.4, 1.1),
            ease: 0.0,
            depth: g.range(0.2, 0.6),
        };
        let (angle, length) = (f64::from(l.angle), f64::from(l.length));
        if ((angle / length) * length).to_bits() == angle.to_bits() {
            continue;
        }
        apart += 1;
        let (big, (sin, cos)) = (length / angle, angle.sin_cos());
        let centre = (f64::from(l.start), f64::from(l.depth) + big);
        let f = Fade {
            of: FadeOf::LineDepth { line: l },
            from: -4.0,
            to: 4.0,
        };
        let add = AddByPlaceData {
            amount: 1.0,
            fades: vec![f],
            other: None,
        };
        let tree = ball().add_by_place(add).expect("needs no closing");
        let near = (centre.0 - centre.1 * sin / cos) as f32;
        let unit = f32::EPSILON * near.abs();
        for i in -2_i8..=2 {
            let y = near + f32::from(i) * unit;
            let z = (centre.1 - (centre.0 - f64::from(y)) * cos / sin) as f32;
            let p = Vec3::new(0.0, y, z);
            let r = (f64::from(y) - centre.0).hypot(f64::from(z) - centre.1);
            let want = ball_at(p) + smooth(&f, f64::from(l.depth) + big - r);
            let got = f64::from(eval(&tree, p));
            assert!((got - want).abs() < 2e-6, "{l:?} at {p}: {got} vs {want}");
            read += 1;
        }
    }
    assert!(
        apart > 1_000 && read == 5 * apart,
        "{apart} lines, {read} places"
    );
}

/// Height, closing and the choice between two amounts together
#[test]
fn value_is_the_closed_form() {
    let mut g = Lcg(103);
    // closed, one amount, between the two, the other amount
    let mut zones = [0_usize; 4];
    for l in lines() {
        let laid = Laid::new(l);
        for add in [hollow(l), by_height(l)] {
            let tree = ball().add_by_place(add.clone()).expect("closed in time");
            for _ in 0..250 {
                let p = laid.place(&mut g);
                let read = laid.read(p);
                let (got, want) = (f64::from(eval(&tree, p)), wanted(&add, p, &read));
                assert!((got - want).abs() < 2e-6, "{l:?} at {p}: {got} vs {want}");
                let choice = add.other.as_ref().map_or(0.0, |o| fade(&o.fade, p, &read));
                zones[if fade(&add.fades[0], p, &read) == 0.0 {
                    0
                } else if choice < 0.02 {
                    1
                } else if choice < 0.98 {
                    2
                } else {
                    3
                }] += 1;
            }
        }
    }
    assert!(zones.iter().all(|&n| n > 300), "places {zones:?}");
}

/// Fades of one line look from it once; a fade of another line looks from its own
#[test]
fn two_lines_in_one_product_are_read_each_by_itself() {
    let mut g = Lcg(151);
    let one = line(1.0, 0.25);
    let two = BentLine {
        angle: 2.5,
        depth: -0.2,
        ..one
    };
    let (laid, other) = (Laid::new(one), Laid::new(two));
    let depth = |line: BentLine| Fade {
        of: FadeOf::LineDepth { line },
        from: -0.8,
        to: 0.8,
    };
    let (f, h) = (depth(one), depth(two));
    let add = AddByPlaceData {
        amount: 0.5,
        fades: vec![f, h],
        other: None,
    };
    let tree = ball().add_by_place(add).expect("needs no closing");
    let mut apart = 0;
    for _ in 0..1500 {
        let p = laid.place(&mut g);
        let (a, b) = (laid.read(p), other.read(p));
        let want = ball_at(p) + 0.5 * fade(&f, p, &a) * fade(&h, p, &b);
        let got = f64::from(eval(&tree, p));
        assert!((got - want).abs() < 2e-6, "{p}: {got} vs {want}");
        // where the first line's foot would give the second fade another value
        apart += usize::from((fade(&h, p, &a) - fade(&h, p, &b)).abs() > 0.05);
    }
    assert!(apart > 1000, "places that tell the two apart: {apart}");
}

/// Without a bend the two are plain lengths along the axes
#[test]
fn a_straight_line_reads_the_axes() {
    let mut g = Lcg(107);
    let l = line(0.0, 0.25);
    let bent = hollow(l);
    let mut plain = bent.clone();
    plain.fades[0].of = FadeOf::Along {
        point: Vec3::ZERO,
        direction: Vec3::Z,
    };
    plain.fades[1].of = FadeOf::Along {
        point: Vec3::ZERO,
        direction: Vec3::Y,
    };
    let (bent, plain) = (
        ball().add_by_place(bent).expect("in range"),
        ball().add_by_place(plain).expect("in range"),
    );
    let mut moved = 0;
    for _ in 0..5000 {
        let p = g.place(1.0);
        let (a, b) = (eval(&bent, p), eval(&plain, p));
        assert!((a - b).abs() < 1e-6, "{p}: {a} vs {b}");
        moved += usize::from((f64::from(a) - ball_at(p)).abs() > 1e-3);
    }
    assert!(moved > 1000, "moved {moved}");
}

/// A second amount equal to the first is the node without it
#[test]
fn an_equal_amount_changes_no_bit() {
    let mut g = Lcg(109);
    let mut one = hollow(line(1.0, 0.25));
    one.other = one.other.map(|o| OtherAmount {
        amount: one.amount,
        ..o
    });
    let mut none = one.clone();
    none.other = None;
    let (one, none) = (
        ball().add_by_place(one).expect("in range"),
        ball().add_by_place(none).expect("in range"),
    );
    for _ in 0..5000 {
        let p = g.place(1.0);
        assert_eq!(eval(&one, p).to_bits(), eval(&none, p).to_bits());
    }
    assert_eq!(
        eval_lipschitz(&one).to_bits(),
        eval_lipschitz(&none).to_bits()
    );
}

#[test]
fn slope_is_the_derived_one_and_holds() {
    let mut g = Lcg(113);
    let mut steepest = 0.0_f64;
    for l in lines() {
        // n1 at the last place it may stand
        for share in [0.6_f32, 0.899] {
            for add in [hollow(l), by_height(l)] {
                let mut add = add;
                add.fades[0] = closing(l, share);
                let tree = ball().add_by_place(add.clone()).expect("closed in time");
                let bent = f64::from(l.angle) / f64::from(l.length);
                let n1 = f64::from(add.fades[0].from) - f64::from(l.depth);
                let of = |f: &Fade| {
                    let rate = match f.of {
                        FadeOf::LineHeight { .. } => 1.0 / (1.0 - n1 * bent),
                        _ => 1.0,
                    };
                    1.5 * rate / (f64::from(f.to) - f64::from(f.from)).abs()
                };
                let more = add.other.as_ref().map_or(0.0, |o| 0.15 * of(&o.fade));
                let bound = 1.0 + 0.1 * add.fades.iter().map(of).sum::<f64>() + more;
                let said = f64::from(eval_lipschitz(&tree));
                assert!(
                    said >= bound * (1.0 - 1e-6) && said <= bound * (1.0 + 1e-5),
                    "{l:?}: said {said}, derived {bound}"
                );
                let laid = Laid::new(l);
                for _ in 0..1000 {
                    let p = laid.place(&mut g);
                    let q = p + g.place(0.01);
                    let far = f64::from((q - p).length());
                    if far > 0.003 {
                        let rise = f64::from((eval(&tree, q) - eval(&tree, p)).abs()) / far;
                        steepest = steepest.max(rise);
                        assert!(rise <= bound + 1e-3, "slope {rise}, bound {bound}");
                    }
                }
            }
        }
    }
    assert!(steepest > 1.2, "steeper than the ball: {steepest}");
}

#[test]
fn boxes_hold_every_value() {
    let mut g = Lcg(127);
    // boxes wholly before the closing, and boxes that reach past it
    let mut boxes = [0_usize; 2];
    for l in lines() {
        let laid = Laid::new(l);
        for add in [hollow(l), by_height(l)] {
            let end = f64::from(add.fades[0].from);
            let tree = ball().add_by_place(add).expect("closed in time");
            let said = eval_lipschitz(&tree);
            for i in 0..60 {
                let centre = laid.place(&mut g);
                let most = if i % 2 == 0 { 0.01 } else { 0.25 };
                let half = Vec3::new(
                    g.range(0.001, most),
                    g.range(0.001, most),
                    g.range(0.001, most),
                );
                let bounds = Vec3Interval::from_bounds(centre - half, centre + half);
                let span = eval_interval(&tree, bounds);
                for _ in 0..60 {
                    let v = eval(&tree, centre + half * g.place(1.0));
                    assert!(
                        span.lo <= v && v <= span.hi,
                        "{v} outside [{}, {}]",
                        span.lo,
                        span.hi
                    );
                }
                let before = laid.read(centre).depth + f64::from(half.length()) < end;
                boxes[usize::from(!before)] += 1;
                if before {
                    // each part by its slope, and the parts of a product once more for the way they are joined
                    let wide = 4.0 * said * half.length() + 1e-5;
                    assert!(span.hi - span.lo <= wide, "{l:?}: {span:?} over {half}");
                }
            }
        }
    }
    assert!(boxes.iter().all(|&n| n > 100), "boxes {boxes:?}");
}

/// The height alone in small boxes before the centre, where it is steepest, and in large ones round the centre
///
/// Before the centre its range is its slope there times the box's reach, and the span stays short of the whole
/// amount. Beyond the centre the foot lies on the far side of the bend, so a box that reaches past the closing has
/// to take every height.
#[test]
fn boxes_near_the_centre_hold_the_height() {
    let mut g = Lcg(157);
    let l = line(PI, 0.0);
    let laid = Laid::new(l);
    let bend = l.length / l.angle;
    for (share, off, wide) in [
        (0.89_f32, [0.5, 0.75], [0.02, 0.08]),
        (0.6, [1.1, 1.4], [0.5, 0.7]),
    ] {
        let shut = Fade {
            of: FadeOf::LineDepth { line: l },
            from: l.depth + share * bend,
            to: l.depth + (share - 0.05) * bend,
        };
        let fall = Fade {
            from: 0.4,
            to: -0.4,
            ..height(l)
        };
        let add = AddByPlaceData {
            amount: 5.0,
            fades: vec![shut, fall],
            other: None,
        };
        let tree = ball().add_by_place(add).expect("closed in time");
        let mut added = 0;
        for _ in 0..300 {
            let way = g.range(0.15, 0.45);
            let (y, z) = laid.beside(way, g.range(off[0], off[1]) * bend);
            let centre = Vec3::new(0.0, y, z);
            let half = Vec3::splat(g.range(wide[0], wide[1]) * bend);
            let bounds = Vec3Interval::from_bounds(centre - half, centre + half);
            let span = eval_interval(&tree, bounds);
            for _ in 0..60 {
                let p = centre + half * g.place(1.0);
                let v = eval(&tree, p);
                assert!(
                    span.lo <= v && v <= span.hi,
                    "{v} outside [{}, {}]",
                    span.lo,
                    span.hi
                );
                added += usize::from((f64::from(v) - ball_at(p)).abs() > 1e-3);
            }
            if share > 0.8 {
                assert!(span.hi - span.lo < 4.9, "{span:?} over {half}");
            }
        }
        assert!(added > 3_000, "places with an amount: {added}");
    }
}

#[test]
fn what_cannot_be_read_is_refused_by_name() {
    let l = line(1.0, 0.25);
    let refuse = |add: AddByPlaceData| ball().add_by_place(add).expect_err("refused");
    let with = |f: &dyn Fn(&mut AddByPlaceData)| {
        let mut a = hollow(l);
        f(&mut a);
        refuse(a)
    };
    for bad in [f32::NAN, f32::INFINITY] {
        for set in [
            (|l, v| l.start = v) as fn(&mut BentLine, f32),
            |l, v| l.length = v,
            |l, v| l.angle = v,
            |l, v| l.ease = v,
            |l, v| l.depth = v,
        ] {
            let mut line = l;
            set(&mut line, bad);
            assert_eq!(
                with(&|a| a.fades[1].of = FadeOf::LineDepth { line }),
                FadeError::NotFinite
            );
        }
        assert_eq!(
            with(&|a| a.other = a.other.map(|o| OtherAmount { amount: bad, ..o })),
            FadeError::NotFinite
        );
    }
    for bad in [
        BentLine { length: 0.0, ..l },
        BentLine { length: -0.6, ..l },
        BentLine { angle: -0.1, ..l },
        BentLine { angle: 3.2, ..l },
        BentLine { ease: -0.1, ..l },
        BentLine { ease: 0.7, ..l },
    ] {
        assert_eq!(
            with(&|a| a.fades[1].of = FadeOf::LineDepth { line: bad }),
            FadeError::Line,
            "{bad:?}"
        );
    }
    assert_eq!(with(&|a| a.fades = vec![a.fades[0]; 9]), FadeError::TooMany);
}

/// The height along a bent line has no bound at the bend's centre, so the product has to be 0 before it
#[test]
fn an_open_centre_is_refused_by_name() {
    let l = line(1.0, 0.25);
    let made = |fades: Vec<Fade>, chosen: Option<Fade>| {
        ball().add_by_place(AddByPlaceData {
            amount: 0.1,
            fades,
            other: chosen.map(|fade| OtherAmount {
                amount: -0.05,
                fade,
            }),
        })
    };
    let open = |fades: Vec<Fade>, chosen: Option<Fade>| {
        assert_eq!(
            made(fades, chosen).expect_err("open at the centre"),
            FadeError::LineCentre
        );
    };
    let shut = closing(l, 0.85);
    let turned = Fade {
        from: shut.to,
        to: shut.from,
        ..shut
    };
    let elsewhere = closing(line(1.0, 0.2), 0.85);
    // the height in the product: nothing closes it, or too late, or it opens, or it closes another line
    open(vec![height(l)], None);
    open(vec![closing(l, 0.92), height(l)], None);
    open(vec![turned, height(l)], None);
    open(vec![elsewhere, height(l)], None);
    // the choosing fade leaves the first amount where it is 0, so it closes nothing
    open(vec![height(l)], Some(shut));
    // the height in the choosing fade: the same rule, and that fade is no part of the product
    open(Vec::new(), Some(height(l)));
    open(vec![closing(l, 0.92)], Some(height(l)));
    // closed in time, in either order; without a bend there is no centre
    for (fades, chosen) in [
        (vec![shut, height(l)], None),
        (vec![height(l), shut], None),
        (vec![shut], Some(height(l))),
        (vec![closing(l, 0.92), shut, height(l)], None),
        (vec![height(line(0.0, 0.25))], None),
    ] {
        assert!(made(fades, chosen).is_ok());
    }
    // the width of a join has one fade and no partner for it
    let join = |fade: Fade| {
        ball().join_around(
            SdfNode::sphere(0.3),
            JoinAroundData {
                width: 0.1,
                extra: 0.0,
                kernel: SmoothKernel::Cubic,
                fade,
                least: None,
                round: None,
                swell: None,
            },
        )
    };
    assert_eq!(
        join(height(l)).expect_err("nothing closes it"),
        JoinAroundError::Fade(FadeError::LineCentre)
    );
    assert!(join(shut).is_ok());
}

/// Two places equally near make a jump in the height; the closed product doesn't show it
#[test]
fn past_the_centre_nothing_is_added() {
    let mut g = Lcg(131);
    let mut near = 0;
    for angle in [1.0, PI] {
        let l = line(angle, 0.25);
        let laid = Laid::new(l);
        let tree = ball().add_by_place(hollow(l)).expect("closed in time");
        for _ in 0..1500 {
            let p = laid.place(&mut g);
            let read = laid.read(p);
            if read.depth - f64::from(l.depth) >= 0.86 * f64::from(radius(&l)) {
                assert_eq!(eval(&tree, p).to_bits(), eval(&ball(), p).to_bits());
                near += usize::from(read.clear < 0.05);
            }
        }
    }
    assert!(near > 100, "places near a second foot {near}");
}

#[test]
fn a_stored_value_is_read_back_and_checked_again() {
    use alice_sdf::io::{from_json_string, to_json_string};
    use alice_sdf::types::SdfTree;
    let mut g = Lcg(137);
    let node = ball()
        .add_by_place(hollow(line(1.0, 0.25)))
        .expect("closed in time");
    let text = to_json_string(&SdfTree::new(node.clone())).expect("written");
    let back = from_json_string(&text).expect("read");
    for _ in 0..500 {
        let p = g.place(1.0);
        assert_eq!(eval(&back.root, p).to_bits(), eval(&node, p).to_bits());
    }
    // the choosing fade taken for the closing one: the first fade no longer falls
    let broken = text.replacen("\"LineDepth\"", "\"LineHeight\"", 1);
    assert_ne!(broken, text);
    let said = from_json_string(&broken).expect_err("refused").to_string();
    assert!(said.contains("LineHeight needs"), "{said}");
}
