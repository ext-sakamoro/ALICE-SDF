//! The middle line of a bent stack by itself: straight, an ease, an arc, an ease, straight.
//!
//! `way` is the length along the line below the height at which the bend starts. The curving runs as
//! `u²(3 − 2u)` from 0 to `κ = angle/length` over each ease, so the line has no corner and no jump in its curving.
//!
//! In the frame of a place on the line, `T` along it downwards and `N` to the side it bends to:
//! `T' = κ N`, `N' = −κ T`. The nearest place of the line to `p` is where `t = (p − b)·T` goes from above 0 to
//! below; `t' = κ n − 1` with `n = (p − b)·N`, so within the bend's smallest radius `1/κ` there is one such place.
//!
//! Author: Moroya Sakamoto

use alice_det_math::{atan2_64, sin_cos64, sqrt64};

use super::BentLine;

/// The nodes and weights of Gauss's rule with eight places on `[−1, 1]`, one half
const GAUSS: [(f64, f64); 4] = [
    (0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (0.796_666_477_413_626_7, 0.222_381_034_453_374_48),
    (0.960_289_856_497_536_3, 0.101_228_536_290_376_26),
];

/// Steps after which the search on an ease stops; halving alone would need 53
const STEPS: usize = 60;

/// The step along an ease below which its search stops, as a share of the bend's length
const NEAR: f64 = 1e-14;

/// The integral of an eased rate `u²(3 − 2u)` from 0 to `u`
pub(super) fn eased(u: f64) -> f64 {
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

/// A place of the line: height, depth, the angle it has turned by, its curving and the curving's rate over height
#[derive(Debug, Clone, Copy)]
pub(super) struct Bend {
    pub(super) y: f64,
    pub(super) z: f64,
    pub(super) angle: f64,
    pub(super) curving: f64,
    pub(super) rate: f64,
}

/// What a place reads of the line
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Foot {
    /// Signed distance from the line within its plane, above 0 on the side it bends to
    pub(crate) off: f64,
    /// Height at which the nearest place of the line stood before the bend
    pub(crate) height: f64,
}

/// A place seen from one of the line's: how far along it and how far to the side it bends to
#[derive(Debug, Clone, Copy)]
struct Seen {
    along: f64,
    off: f64,
}

fn seen(p: (f64, f64), b: (f64, f64), (sin, cos): (f64, f64)) -> Seen {
    let (dy, dz) = (p.0 - b.0, p.1 - b.1);
    Seen {
        along: dz * sin - dy * cos,
        off: dy * sin + dz * cos,
    }
}

/// Which of the two eases
#[derive(Debug, Clone, Copy)]
enum Ease {
    In,
    Out,
}

/// The line of checked numbers
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Line {
    pub(super) depth: f64,
    pub(super) start: f64,
    pub(super) length: f64,
    pub(super) ease: f64,
    pub(super) angle: f64,
    pub(super) turned: (f64, f64),
    /// the arc's first place, and where the line is straight again: way below `start`, height, depth
    arc: [f64; 3],
    pub(super) after: [f64; 3],
    /// sine and cosine of the angle at the arc's first place, and the arc's last place with its own
    set_out: (f64, f64),
    last: ((f64, f64), (f64, f64)),
}

impl Line {
    /// Whether the numbers name a line: finite, `length` above 0, `angle` in `[0, π]`, `ease` in `[0, length]`
    pub(crate) fn held(line: &BentLine) -> bool {
        [line.start, line.length, line.angle, line.ease, line.depth]
            .into_iter()
            .all(f32::is_finite)
            && line.length > 0.0
            && (0.0..=std::f32::consts::PI).contains(&line.angle)
            && (0.0..=line.length).contains(&line.ease)
    }

    pub(crate) fn new(line: &BentLine) -> Self {
        let of = f64::from;
        let angle = of(line.angle);
        let mut l = Self {
            depth: of(line.depth),
            start: of(line.start),
            length: of(line.length),
            ease: of(line.ease),
            angle,
            turned: sin_cos64(angle),
            arc: [0.0; 3],
            after: [0.0; 3],
            set_out: (0.0, 1.0),
            last: ((0.0, 0.0), (0.0, 1.0)),
        };
        l.lay();
        l
    }

    pub(crate) fn is_bent(&self) -> bool {
        self.angle > 0.0
    }

    /// Curving of the line between its two eases
    pub(crate) fn curving(&self) -> f64 {
        self.angle / self.length
    }

    /// The depth it runs at before the bend
    pub(crate) const fn depth(&self) -> f64 {
        self.depth
    }

    /// The largest of its own sizes, for the rounding of its places
    pub(crate) fn size(&self) -> f64 {
        self.start.abs() + self.length + self.depth.abs()
    }

    fn lay(&mut self) {
        if !self.is_bent() {
            return;
        }
        let e = self.ease;
        let k = self.curving();
        // the first ease, from its first place on
        let (c, s) = swept(0.0, k * e, 1.0);
        self.arc = [0.5 * e, self.start + 0.5 * e - e * c, self.depth + e * s];
        let way = self.length - 0.5 * e;
        let Bend { y, z, angle, .. } = self.on_arc(way);
        self.set_out = sin_cos64(k * self.arc[0]);
        // without an ease the arc's last place IS where the line is straight again: the same direction to the last
        // bit, which `k · length` is not always, or a place between the two would be behind one and before the other
        let end = if e > 0.0 {
            sin_cos64(angle)
        } else {
            self.turned
        };
        self.last = ((y, z), end);
        // the last ease, the way run backwards from its last place, where the line is straight again
        let (c, s) = swept(self.angle, -k * e, 1.0);
        self.after = [self.length + 0.5 * e, y - e * c, z + e * s];
    }

    /// The place on the arc, `way` below the bend's start
    pub(super) fn on_arc(&self, way: f64) -> Bend {
        let k = self.curving();
        let [w0, y0, z0] = self.arc;
        let (run, angle) = (way - w0, k * way);
        let mean = 0.5 * k * (way + w0);
        let chord = run * sinc(0.5 * k * run);
        let (s, c) = sin_cos64(mean);
        Bend {
            y: y0 - chord * c,
            z: z0 + chord * s,
            angle,
            curving: k,
            rate: 0.0,
        }
    }

    pub(super) fn on_ease_in(&self, way: f64) -> Bend {
        let (k, e) = (self.curving(), self.ease);
        let u = way / e + 0.5;
        let (c, s) = swept(0.0, k * e, u);
        Bend {
            y: self.start + 0.5 * e - e * c,
            z: self.depth + e * s,
            angle: k * e * eased(u),
            curving: k * u * u * (3.0 - 2.0 * u),
            rate: -6.0 * k * u * (1.0 - u) / e,
        }
    }

    pub(super) fn on_ease_out(&self, way: f64) -> Bend {
        let (k, e) = (self.curving(), self.ease);
        let u = (self.length - way) / e + 0.5;
        let (c, s) = swept(self.angle, -k * e, u);
        Bend {
            y: self.after[1] + e * c,
            z: self.after[2] - e * s,
            angle: self.angle - k * e * eased(u),
            curving: k * u * u * (3.0 - 2.0 * u),
            rate: 6.0 * k * u * (1.0 - u) / e,
        }
    }

    /// The place of the line nearest to height `y`, depth `z`
    ///
    /// `along` is read at the four places where the pieces meet. It is above 0 before a nearest place and not
    /// above 0 after it, so of the five pieces one always holds a candidate; an ease of no length has the same
    /// numbers at both its ends, so nothing lies between them. Of two equally near, the upper.
    pub(crate) fn foot(&self, y: f64, z: f64) -> Foot {
        let p = (y, z);
        let straight = Foot {
            off: z - self.depth,
            height: y,
        };
        if !self.is_bent() {
            return straight;
        }
        let half = 0.5 * self.ease;
        let (first, arc, out, below) = (
            seen(p, (self.start + half, self.depth), (0.0, 1.0)),
            seen(p, (self.arc[1], self.arc[2]), self.set_out),
            seen(p, self.last.0, self.last.1),
            seen(p, (self.after[1], self.after[2]), self.turned),
        );
        let mut best: Option<Foot> = None;
        let mut take = |foot: Foot| {
            if best.is_none_or(|b| foot.off.abs() < b.off.abs()) {
                best = Some(foot);
            }
        };
        if first.along <= 0.0 {
            take(straight);
        }
        if self.ease > 0.0 {
            if let Some(foot) = self.on_ease(Ease::In, p, first, arc) {
                take(foot);
            }
        }
        if arc.along > 0.0 && out.along <= 0.0 {
            take(self.foot_on_arc(arc));
        }
        if self.ease > 0.0 {
            if let Some(foot) = self.on_ease(Ease::Out, p, out, below) {
                take(foot);
            }
        }
        if below.along > 0.0 {
            take(Foot {
                off: below.off,
                height: self.start - self.after[0] - below.along,
            });
        }
        // no candidate only where a number isn't one
        best.unwrap_or(straight)
    }

    /// In closed form, `at` being the place seen from the arc's first; without the centre, which a small angle
    /// puts far away
    fn foot_on_arc(&self, at: Seen) -> Foot {
        let k = self.curving();
        let (side, rise) = (k * at.along, 1.0 - k * at.off);
        let r = sqrt64(side * side + rise * rise);
        Foot {
            off: (2.0 * at.off - k * (at.off * at.off + at.along * at.along)) / (1.0 + r),
            height: self.start - self.arc[0] - atan2_64(side, rise) / k,
        }
    }

    /// The nearest place on an ease, if it holds one; `from` and `to` are the place seen from its two ends
    ///
    /// Beyond the curving's centre `along` can also fall to below 0 and rise again inside one ease. Such a place is
    /// never the nearest of the whole line, so it isn't looked for. The line is its own mirror image about the
    /// middle of the bend, and the nearest place lies on `p`'s own side of that axis. Take the first ease and
    /// `along > 0` at its end. If `along` is still above 0 at the middle, `p` lies on the other side. If not, it has
    /// fallen on the arc, where it can rise first only while the way left to the foot turns by more than a right
    /// angle; half the bend turns by at most that.
    fn on_ease(&self, ease: Ease, p: (f64, f64), from: Seen, to: Seen) -> Option<Foot> {
        if from.along <= 0.0 || to.along > 0.0 {
            return None;
        }
        let half = 0.5 * self.ease;
        let (mut lo, mut hi) = match ease {
            Ease::In => (-half, half),
            Ease::Out => (self.length - half, self.length + half),
        };
        let look = |way: f64| {
            let b = match ease {
                Ease::In => self.on_ease_in(way),
                Ease::Out => self.on_ease_out(way),
            };
            let at = seen(p, (b.y, b.z), sin_cos64(b.angle));
            (at, b.curving * at.off - 1.0)
        };
        // Newton's step, halving wherever it would leave the stretch that holds the change of sign
        let near = NEAR * self.length;
        let mut way = 0.5 * (lo + hi);
        let mut at = look(way);
        for _ in 0..STEPS {
            let step = at.0.along / at.1;
            if step.abs() <= near || hi - lo <= near {
                break;
            }
            if at.0.along > 0.0 {
                lo = way;
            } else {
                hi = way;
            }
            let newton = way - step;
            way = if newton > lo && newton < hi {
                newton
            } else {
                0.5 * (lo + hi)
            };
            at = look(way);
        }
        Some(Foot {
            off: at.0.off,
            height: self.start - way,
        })
    }
}
