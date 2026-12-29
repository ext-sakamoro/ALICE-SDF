//! The skin `S(h, g)` of a bent stack: its place, its rates, and closed bounds on them for one piece.
//!
//! `h` is the height along the middle line, `g` in `[0, π/2]` the angle round the section, counted from the
//! front for the front half and from the back for the back half, so both halves are one formula with the
//! edge's own depth. The half with `x < 0` is the mirror of this one and is never stored.
//!
//! The skin is cut into pieces of height at every knot of the rows and at the ends of every ease, so that
//! inside a piece and a half each rate is continuous.
//!
//! Author: Moroya Sakamoto

use alice_det_math::{powf64, sin_cos64, sqrt64};
use std::f64::consts::FRAC_PI_2;

use super::BentSectionStackData;
use crate::compiled::real::LawMinMax;

/// Cells of the unit section's table over a quarter turn
pub(super) const CELLS: u32 = 768;
/// The angle of one cell
pub(super) const CELL: f64 = FRAC_PI_2 / CELLS as f64;

/// A place or a rate as three plain numbers
pub(super) type V3 = [f64; 3];

pub(super) fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(super) fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(super) fn along(a: V3, b: V3, t: f64) -> V3 {
    [a[0] + b[0] * t, a[1] + b[1] * t, a[2] + b[2] * t]
}

pub(super) fn length(a: V3) -> f64 {
    sqrt64(dot(a, a))
}

/// The unit section `|x|^P + |z|^P = 1` at an angle from the pole: `x, z` and their first and second rates
#[derive(Debug, Clone, Copy)]
pub(super) struct Unit {
    pub(super) x: f64,
    pub(super) z: f64,
    pub(super) x1: f64,
    pub(super) z1: f64,
    pub(super) x2: f64,
    pub(super) z2: f64,
}

/// `(s, c) Q^(−1/P)` with `Q = s^P + c^P`, differentiated twice
pub(super) fn unit(exponent: f64, g: f64) -> Unit {
    let p = exponent;
    let (s, c) = sin_cos64(g);
    let (s, c) = (s.law_max(0.0), c.law_max(0.0));
    let (ps, pc) = (power(s, p - 2.0), power(c, p - 2.0));
    let q = ps * s * s + pc * c * c;
    let q1 = p * s * c * (ps - pc);
    let q2 = p * ((p - 1.0) * (ps * c * c + pc * s * s) - ps * s * s - pc * c * c);
    let r = powf64(q, -1.0 / p);
    let share = -q1 / (p * q);
    let r1 = r * share;
    let r2 = r * (share * share - (q2 * q - q1 * q1) / (p * q * q));
    Unit {
        x: s * r,
        z: c * r,
        x1: c * r + s * r1,
        z1: c * r1 - s * r,
        x2: 2.0 * c * r1 + s * (r2 - r),
        z2: c * (r2 - r) - 2.0 * s * r1,
    }
}

/// `x^e` for `x` and `e` from 0 up; 1 for `e = 0`, also at `x = 0`
fn power(x: f64, e: f64) -> f64 {
    if e == 0.0 {
        1.0
    } else if x == 0.0 {
        0.0
    } else {
        powf64(x, e)
    }
}

/// Upper bounds on the length of the unit section's first and second rate
///
/// `Q` lies in `[2^(1 − P/2), 1]`, `|Q'| ≤ P/2` and `|Q''| ≤ P(P − 1)` for `P ≥ 2`. The section is the unit
/// circle times `Q^(−1/P)`, so its rates are at most `r + |r'|` and `r + 2|r'| + |r''|`.
fn unit_bounds(exponent: f64) -> (f64, f64) {
    let p = exponent;
    let q = powf64(2.0, 1.0 - p / 2.0);
    let r = powf64(q, -1.0 / p);
    (
        r * (1.0 + 0.5 / q),
        r * (1.0 + 1.0 / q + (p + 1.0) / (4.0 * q * q) + (p - 1.0) / q),
    )
}

/// How the place on the rows runs over the height inside a piece
#[derive(Debug, Clone, Copy)]
enum Pace {
    /// The height itself
    Plain,
    /// It stands still and then sets off: `(end, rest)`
    SetsOff(f64, f64),
    /// It comes to rest: `(end, rest)`
    ComesToRest(f64, f64),
}

/// Which part of the middle line a piece lies on
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    Above,
    EaseIn,
    Arc,
    EaseOut,
    Below,
}

/// One value of the rows over a piece: `a + b t + c t²`, `t` the way from the piece's middle row
type Poly = [f64; 3];

/// Upper bounds on the skin's second rates over one half of a piece
#[derive(Debug, Clone, Copy)]
pub(super) struct Rates {
    pub(super) hh: f64,
    pub(super) hg: f64,
    pub(super) gg: f64,
    /// Upper bound on `|S_h|`
    pub(super) h: f64,
}

/// A piece of height in which every rate is continuous
#[derive(Debug, Clone, Copy)]
pub(super) struct Piece {
    pub(super) from: f64,
    pub(super) to: f64,
    pace: Pace,
    part: Part,
    /// The height of the row the polynomials are written about
    row: f64,
    /// half width, front, back, middle
    values: [Poly; 4],
    /// for the front half and the back half
    pub(super) rates: [Rates; 2],
}

/// The section and the line at one height, everything that doesn't depend on the angle
#[derive(Debug, Clone, Copy)]
pub(super) struct Level {
    /// half width, front, back, middle, each with its first and second rate over the height
    values: [[f64; 3]; 4],
    y: f64,
    z: f64,
    sin: f64,
    cos: f64,
    /// the line's curving and its rate over the height
    bend: f64,
    bend1: f64,
}

/// A place of the skin with its first rates, in the space of the node
#[derive(Debug, Clone, Copy)]
pub(super) struct Spot {
    pub(super) at: V3,
    pub(super) h: V3,
    pub(super) g: V3,
}

/// The skin's second rates at a place
#[derive(Debug, Clone, Copy)]
pub(super) struct Second {
    pub(super) hh: V3,
    pub(super) hg: V3,
    pub(super) gg: V3,
}

/// The skin of a checked stack
#[derive(Debug, Clone)]
pub(super) struct Skin {
    pub(super) exponent: f64,
    pub(super) depth: f64,
    start: f64,
    length: f64,
    ease: f64,
    angle: f64,
    turned: (f64, f64),
    /// the arc's first place, and where the line is straight again: way below `start`, height, depth
    arc: [f64; 3],
    pub(super) after: [f64; 3],
    pub(super) pieces: Vec<Piece>,
    /// the unit section over a quarter turn, one more place than cells
    table: Vec<[f64; 4]>,
    /// upper bound on `|S_g|` over the whole skin
    pub(super) round: f64,
}

/// The nodes and weights of Gauss's rule with eight places on `[−1, 1]`, one half
const GAUSS: [(f64, f64); 4] = [
    (0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (0.796_666_477_413_626_7, 0.222_381_034_453_374_48),
    (0.960_289_856_497_536_3, 0.101_228_536_290_376_26),
];

/// The integral of an eased rate `u²(3 − 2u)` from 0 to `u`
fn eased(u: f64) -> f64 {
    u * u * u * (1.0 - 0.5 * u)
}

/// `(∫ cos a, ∫ sin a)` over `u` from 0 to `to`, `a(u) = first + rate · eased(u)`
fn swept(first: f64, rate: f64, to: f64) -> (f64, f64) {
    let half = 0.5 * to;
    let (mut c, mut s) = (0.0, 0.0);
    for (x, w) in GAUSS {
        for x in [-x, x] {
            let (sin, cos) = sin_cos64(first + rate * eased(half * (1.0 + x)));
            c += w * cos;
            s += w * sin;
        }
    }
    (c * half, s * half)
}

/// `sin(x)/x`
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-4 {
        1.0 - x * x / 6.0
    } else {
        sin_cos64(x).0 / x
    }
}

impl Skin {
    /// The skin of data that has passed every check of the node
    pub(super) fn new(data: &BentSectionStackData) -> Self {
        let line = data.line;
        let of = f64::from;
        let exponent = of(data.exponent);
        let (start, length, ease, angle) = (
            of(line.start),
            of(line.length),
            of(line.ease),
            of(line.angle),
        );
        let mut skin = Self {
            exponent,
            depth: of(line.depth),
            start,
            length,
            ease,
            angle,
            turned: sin_cos64(angle),
            arc: [0.0; 3],
            after: [0.0; 3],
            pieces: Vec::new(),
            table: (0..=CELLS)
                .map(|i| {
                    let u = unit(exponent, f64::from(i) * CELL);
                    [u.x, u.z, u.x1, u.z1]
                })
                .collect(),
            round: 0.0,
        };
        skin.lay_line();
        skin.cut(data);
        skin
    }

    /// The end, 0 below and 1 above, at which the rows still change where the sections end
    pub(super) fn leaning_rim(&self) -> Option<usize> {
        let last = self.pieces.len() - 1;
        let changes = |piece: &Piece, h: f64| {
            let level = self.level(piece, h);
            level.values.iter().any(|v| v[1] != 0.0)
        };
        if changes(&self.pieces[0], self.pieces[0].from) {
            Some(0)
        } else {
            changes(&self.pieces[last], self.pieces[last].to).then_some(1)
        }
    }

    pub(super) fn is_bent(&self) -> bool {
        self.angle > 0.0
    }

    /// Curving of the line between its two eases
    fn curving(&self) -> f64 {
        self.angle / self.length
    }

    fn lay_line(&mut self) {
        if !self.is_bent() {
            return;
        }
        let e = self.ease;
        let k = self.curving();
        // the first ease, from its first place on
        let (c, s) = swept(0.0, k * e, 1.0);
        self.arc = [0.5 * e, self.start + 0.5 * e - e * c, self.depth + e * s];
        let way = self.length - 0.5 * e;
        let (y, z, _) = self.on_arc(way);
        // the last ease, the way run backwards from its last place, where the line is straight again
        let (c, s) = swept(self.angle, -k * e, 1.0);
        self.after = [self.length + 0.5 * e, y - e * c, z + e * s];
    }

    /// Height, depth and angle on the arc, `way` below the bend's start
    fn on_arc(&self, way: f64) -> (f64, f64, f64) {
        let k = self.curving();
        let [w0, y0, z0] = self.arc;
        let (run, a) = (way - w0, k * way);
        let mean = 0.5 * k * (way + w0);
        let chord = run * sinc(0.5 * k * run);
        let (s, c) = sin_cos64(mean);
        (y0 - chord * c, z0 + chord * s, a)
    }

    /// The row's piece of the spline that holds the heights from `g0` to `g1`
    fn spline(data: &BentSectionStackData, middle: f64) -> (f64, [Poly; 4], [[f64; 3]; 4]) {
        let (first, step) = (f64::from(data.first), f64::from(data.spacing));
        let last = data.rows.len() - 2;
        let mut i = 1;
        while i < last && middle > first + (i as f64 + 0.5) * step {
            i += 1;
        }
        let rows = [i - 1, i, i + 1].map(|j| {
            let r = data.rows[j];
            [r.half_width, r.front, r.back, r.middle].map(f64::from)
        });
        let near = [0, 1, 2, 3].map(|k| [rows[0][k], rows[1][k], rows[2][k]]);
        let values = near.map(|[a, b, c]| {
            [
                (a + 6.0 * b + c) / 8.0,
                0.5 * (c - a) / step,
                0.5 * (a - 2.0 * b + c) / (step * step),
            ]
        });
        (first + i as f64 * step, values, near)
    }

    /// Cut the heights at every knot and at every end of an ease
    fn cut(&mut self, data: &BentSectionStackData) {
        let of = f64::from;
        let (first, step) = (of(data.first), of(data.spacing));
        let rows = data.rows.len();
        let ends = [first + 0.5 * step, first + (rows as f64 - 1.5) * step];
        let rest = data.rest.map(of);
        let (low, high) = (of(data.lowest - data.reach), of(data.highest + data.reach));
        let mut cuts: Vec<f64> = (0..rows - 1)
            .map(|i| first + (i as f64 + 0.5) * step)
            .chain([
                low,
                high,
                ends[0] - 0.5 * rest[0],
                ends[0] + 0.5 * rest[0],
                ends[1] - 0.5 * rest[1],
                ends[1] + 0.5 * rest[1],
            ])
            .collect();
        if self.is_bent() {
            let (e, foot) = (0.5 * self.ease, self.start - self.length);
            cuts.extend([self.start + e, self.start - e, foot + e, foot - e]);
        }
        cuts.retain(|h| *h >= low && *h <= high);
        cuts.sort_by(f64::total_cmp);
        cuts.dedup();
        let (first_rate, second_rate) = unit_bounds(self.exponent);
        for pair in cuts.windows(2) {
            let (from, to) = (pair[0], pair[1]);
            let middle = 0.5 * (from + to);
            let pace = if middle < ends[0] - 0.5 * rest[0] || middle > ends[1] + 0.5 * rest[1] {
                None
            } else if middle < ends[0] + 0.5 * rest[0] {
                Some(Pace::SetsOff(ends[0], rest[0]))
            } else if middle > ends[1] - 0.5 * rest[1] {
                Some(Pace::ComesToRest(ends[1], rest[1]))
            } else {
                Some(Pace::Plain)
            };
            // beyond the rest the rows stand still at the end's value
            let (pace, still) = pace.map_or((Pace::Plain, true), |p| (p, false));
            let held = middle.law_max(ends[0]).law_min(ends[1]);
            let (row, mut values, mut near) =
                Self::spline(data, if still { held } else { paced(pace, middle).0 });
            if still {
                let t = held - row;
                values = values.map(|[a, b, c]| [a + t * (b + t * c), 0.0, 0.0]);
                near = values.map(|v| [v[0]; 3]);
            }
            let part = self.part(middle);
            let mut piece = Piece {
                from,
                to,
                pace,
                part,
                row,
                values,
                rates: [Rates {
                    hh: 0.0,
                    hg: 0.0,
                    gg: 0.0,
                    h: 0.0,
                }; 2],
            };
            for half in 0..2 {
                let (rates, round) = self.bounds(&piece, half, &near, first_rate, second_rate);
                piece.rates[half] = rates;
                self.round = self.round.law_max(round);
            }
            self.pieces.push(piece);
        }
        self.round = self.fastest(data, second_rate).law_min(self.round);
    }

    fn part(&self, h: f64) -> Part {
        if !self.is_bent() {
            return Part::Above;
        }
        let (way, e) = (self.start - h, 0.5 * self.ease);
        if way <= -e {
            Part::Above
        } else if way < e {
            Part::EaseIn
        } else if way <= self.length - e {
            Part::Arc
        } else if way < self.length + e {
            Part::EaseOut
        } else {
            Part::Below
        }
    }

    /// Bounds on the second rates over one half of a piece, and on `|S_g|`
    ///
    /// In the frame of the line (`E` along it, `N` towards the front), `n` the depth from the line and `κ` its
    /// curving: `S_h = (w' X, 1 − nκ, n_h)`, `S_hh = (w'' X, −2 n_h κ − n κ', n_hh + κ(1 − nκ))`,
    /// `S_hg = (w' X', −n_g κ, n_hg)`, `S_gg = (w X'', 0, n_gg)`.
    fn bounds(
        &self,
        piece: &Piece,
        half: usize,
        near: &[[f64; 3]; 4],
        first_rate: f64,
        second_rate: f64,
    ) -> (Rates, f64) {
        let edge = 1 + half;
        // a value of the spline is a mean of its three rows
        let most = |f: &dyn Fn(usize) -> f64| (0..3).fold(0.0_f64, |m, i| m.law_max(f(i).abs()));
        let wide = most(&|i| near[0][i]);
        let deep = most(&|i| near[edge][i] - near[3][i]);
        let reach =
            most(&|i| near[edge][i] - self.depth).law_max(most(&|i| near[3][i] - self.depth));
        // the rate over the rows is linear in a piece, so its largest value stands at an end
        let (g0, g1) = (
            paced(piece.pace, piece.from).0,
            paced(piece.pace, piece.to).0,
        );
        let faster = match piece.pace {
            Pace::Plain => 0.0,
            Pace::SetsOff(_, rest) | Pace::ComesToRest(_, rest) => 1.5 / rest,
        };
        let rate = |v: &Poly| {
            let at = |g: f64| (v[1] + 2.0 * v[2] * (g - piece.row)).abs();
            let d = at(g0).law_max(at(g1));
            (d, 2.0 * v[2].abs() + d * faster)
        };
        let (w1, w2) = rate(&piece.values[0]);
        let (e1, e2) = rate(&piece.values[edge]);
        let (m1, m2) = rate(&piece.values[3]);
        let (n1, n2) = (e1.law_max(m1), e2.law_max(m2));
        let (bend, bend1) = match piece.part {
            Part::Above | Part::Below => (0.0, 0.0),
            Part::Arc => (self.curving(), 0.0),
            Part::EaseIn | Part::EaseOut => (self.curving(), 1.5 * self.curving() / self.ease),
        };
        let stretch = 1.0 + reach * bend;
        let rates = Rates {
            hh: length([w2, 2.0 * n1 * bend + reach * bend1, n2 + bend * stretch]),
            hg: first_rate * length([w1.law_max(e1 + m1), deep * bend, 0.0]),
            gg: second_rate * wide.law_max(deep),
            h: length([w1, stretch, n1]),
        };
        (rates, first_rate * wide.law_max(deep))
    }

    /// Upper bound on `|S_g|`: a norm of `(w, H)` at each angle, so no height passes the largest of the rows.
    /// Between two places of the table it grows by at most half a cell of the second rate
    fn fastest(&self, data: &BentSectionStackData, second_rate: f64) -> f64 {
        let mut most = 0.0_f64;
        let mut size = 0.0_f64;
        for r in &data.rows {
            let w = f64::from(r.half_width);
            for edge in [r.front, r.back] {
                let deep = f64::from(edge) - f64::from(r.middle);
                size = size.law_max(w).law_max(deep.abs());
                for u in &self.table {
                    most = most.law_max(length([w * u[2], deep * u[3], 0.0]));
                }
            }
        }
        most + 0.5 * CELL * second_rate * size
    }

    /// The piece that holds a height
    pub(super) fn piece_at(&self, h: f64) -> usize {
        self.pieces
            .partition_point(|p| p.to < h)
            .min(self.pieces.len() - 1)
    }

    /// The section and the line at the height `h` of a piece
    pub(super) fn level(&self, piece: &Piece, h: f64) -> Level {
        let (g, q, q1) = paced(piece.pace, h);
        let t = g - piece.row;
        let values = piece.values.map(|[a, b, c]| {
            let d = b + 2.0 * c * t;
            [a + t * (b + t * c), d * q, 2.0 * c * q * q + d * q1]
        });
        let straight = |y: f64, z: f64, (sin, cos): (f64, f64)| Level {
            values,
            y,
            z,
            sin,
            cos,
            bend: 0.0,
            bend1: 0.0,
        };
        let (way, k, e) = (self.start - h, self.curving(), self.ease);
        let bent = |y: f64, z: f64, a: f64, bend: f64, bend1: f64| {
            let (sin, cos) = sin_cos64(a);
            Level {
                values,
                y,
                z,
                sin,
                cos,
                bend,
                bend1,
            }
        };
        match piece.part {
            Part::Above => straight(h, self.depth, (0.0, 1.0)),
            Part::Below => {
                let [w, y, z] = self.after;
                let run = way - w;
                let (sin, cos) = self.turned;
                straight(y - run * cos, z + run * sin, self.turned)
            }
            Part::Arc => {
                let (y, z, a) = self.on_arc(way);
                bent(y, z, a, k, 0.0)
            }
            Part::EaseIn => {
                let u = way / e + 0.5;
                let (c, s) = swept(0.0, k * e, u);
                bent(
                    self.start + 0.5 * e - e * c,
                    self.depth + e * s,
                    k * e * eased(u),
                    k * u * u * (3.0 - 2.0 * u),
                    -6.0 * k * u * (1.0 - u) / e,
                )
            }
            Part::EaseOut => {
                let u = (self.length - way) / e + 0.5;
                let (c, s) = swept(self.angle, -k * e, u);
                bent(
                    self.after[1] + e * c,
                    self.after[2] - e * s,
                    self.angle - k * e * eased(u),
                    k * u * u * (3.0 - 2.0 * u),
                    6.0 * k * u * (1.0 - u) / e,
                )
            }
        }
    }

    /// The unit section at `j` cells from the pole, from the table where `j` is a whole number
    pub(super) fn round_at(&self, j: f64) -> [f64; 4] {
        let i = j as usize;
        if i as f64 == j {
            return self.table[i.min(CELLS as usize)];
        }
        let u = unit(self.exponent, j * CELL);
        [u.x, u.z, u.x1, u.z1]
    }

    /// How far a place lies along the line from the plane of the section
    pub(super) fn off_plane(&self, l: &Level, p: V3) -> f64 {
        (p[1] - l.y) * l.cos - (p[2] - l.z) * l.sin
    }

    /// The place and its first rates, `half` 0 the front and 1 the back
    pub(super) fn spot(&self, l: &Level, half: usize, u: [f64; 4]) -> Spot {
        let [w, w1, _] = l.values[0];
        let [e, e1, _] = l.values[1 + half];
        let [m, m1, _] = l.values[3];
        let n = m + (e - m) * u[1] - self.depth;
        let n1 = m1 + (e1 - m1) * u[1];
        let space = |x: f64, up: f64, front: f64| {
            [x, up * l.cos + front * l.sin, front * l.cos - up * l.sin]
        };
        let at = space(w * u[0], 0.0, n);
        Spot {
            at: [at[0], l.y + at[1], l.z + at[2]],
            h: space(w1 * u[0], 1.0 - n * l.bend, n1),
            g: space(w * u[2], 0.0, (e - m) * u[3]),
        }
    }

    /// The second rates at a place
    pub(super) fn second(&self, l: &Level, half: usize, u: &Unit) -> Second {
        let [w, w1, w2] = l.values[0];
        let [e, e1, e2] = l.values[1 + half];
        let [m, m1, m2] = l.values[3];
        let deep = e - m;
        let n = m + deep * u.z - self.depth;
        let n1 = m1 + (e1 - m1) * u.z;
        let n2 = m2 + (e2 - m2) * u.z;
        let k = l.bend;
        let space = |x: f64, up: f64, front: f64| {
            [x, up * l.cos + front * l.sin, front * l.cos - up * l.sin]
        };
        Second {
            hh: space(
                w2 * u.x,
                -2.0 * n1 * k - n * l.bend1,
                n2 + k * (1.0 - n * k),
            ),
            hg: space(w1 * u.x1, -deep * u.z1 * k, (e1 - m1) * u.z1),
            gg: space(w * u.x2, 0.0, deep * u.z2),
        }
    }

    /// The skin's outward side at a place, not of length 1
    pub(super) fn outward(spot: &Spot, half: usize) -> V3 {
        let (a, b) = (spot.g, spot.h);
        let n = [
            a[2] * b[1] - a[1] * b[2],
            a[0] * b[2] - a[2] * b[0],
            a[1] * b[0] - a[0] * b[1],
        ];
        // the back half runs the other way round
        if half == 0 {
            n.map(|v| -v)
        } else {
            n
        }
    }
}

/// The place on the rows at the height `h`, with its first and second rate
fn paced(pace: Pace, h: f64) -> (f64, f64, f64) {
    let ease = |x: f64, rest: f64| {
        let u = (x / rest + 0.5).law_max(0.0).law_min(1.0);
        (
            rest * eased(u),
            u * u * (3.0 - 2.0 * u),
            6.0 * u * (1.0 - u) / rest,
        )
    };
    match pace {
        Pace::Plain => (h, 1.0, 0.0),
        Pace::SetsOff(end, rest) => {
            let (g, q, q1) = ease(h - end, rest);
            (end + g, q, q1)
        }
        Pace::ComesToRest(end, rest) => {
            let (g, q, q1) = ease(end - h, rest);
            (end - g, q, -q1)
        }
    }
}
