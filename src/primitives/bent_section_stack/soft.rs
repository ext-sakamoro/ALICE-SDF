//! The soft form far from the skin: the hard change-over between two nearest places replaced by a sum over all
//!
//! With `d` the signed distance, `D = |d|`, `k` the width and `R` the skin's tightest radius on either side:
//!
//! ```text
//! S = −k ln( (1/(2πk²)) Σ A e^(−r/k) ),   h(D) = D − k ln(1 + D/k) + k ln(1 + D/R),   V = h⁻¹(S)
//! B = s²(3 − 2s),  s = (V − from)/(full − from) cut to [0, 1],   value = sign(d) (D + B (V − D))
//! ```
//!
//! `A` is the skin each place of the net stands for, `r` the way to it. The places are worked out at each call
//! from the sections' formula; kept is only the unit section over the angle, which holds no size of the body.
//! `h` is what a ball of radius `R` does to the sum, so `V ≤ D` where such a ball fits behind the skin. `S ≤ 0`
//! gives `V = 0`.
//!
//! # Where the distance stands in for the value
//!
//! The law starts by `V`, not by `D`: where the skin turns more sharply than `R` says, `V` lies past `D`, and a
//! cut at `D = from` would leave a step. So the sum is left out only up to `cut`, the largest `D` at which `V`
//! surely is not over `from`. With a ball of radius `R` behind the skin at the nearest place, every ray that
//! meets the ball meets the skin first; skin seen under `dw` at `r` has at least the area `r² dw`, and
//! `r² e^(−r/k)` falls from `r = 2k` on. So the sum is at least that of the ball's rays, `c = R + D`,
//! `t² = D² + 2DR`:
//!
//! ```text
//! S ≤ S₁(D) = D − k ln( (1/(2πk²)) (π/c) ∫_D^t (t² − r²) e^(−r/k) dr )
//!           = D − k ln( (D(R − k) − k² + k(t + k) e^((D − t)/k)) / (k c) )
//! ```
//!
//! `S₁` rises for `D ≥ 2k`, `R ≥ k`: with `k = 1`, `(R + D)(1 − e^(D − t)) < D R` is enough, `t − D ≤ R`, and
//! `R − 2 + (R + 2) e^(−R)` is over 0 from `R = 1` on. `h` rises too, so `cut` is where `S₁(D) = h(from)`, kept
//! on the lower side. Under `2k` the bound says nothing: a `from` that puts `cut` there is refused.
//!
//! One step of the net, of height or of angle, goes at most `spacing` along the skin.
//!
//! # What is searched and not proven
//!
//! `R` is the least radius found on a net over the whole skin, narrowed round the best place. The refusal of a
//! `full` behind a place with two parts of the skin equally near looks along the skin's normals, on both sides.
//! Both searches start from one net: every piece's two ends and three heights between them, so a quarter of a
//! piece apart, and 25 angles in each quarter turn, 3.75° apart. Each then narrows round its one best place, so
//! a place that shows only between the net's can be missed, and an accepted shape isn't a proven one.
//!
//! Author: Moroya Sakamoto

use alice_det_math::{exp64, ln64, sqrt64};
use glam::DVec3;
use std::f64::consts::{FRAC_PI_2, PI};

use super::search::Tree;
use super::skin::{along, dot, length, sub, unit, Skin, CELL, CELLS, V3};
use super::{BentSectionStackError as Error, SoftFar};
use crate::compiled::real::LawMinMax;

/// A place whose share is under `e^−REACH` of the nearest one's is left out
const REACH: f64 = 18.0;
/// Angles looked at together
const BLOCK: usize = 16;
/// Steps of height in a piece and of angle in a quarter turn, for the net the two searches start from
const LOOK: (u32, u32) = (4, 24);

/// The checked soft form of one skin
#[derive(Debug, Clone)]
pub(super) struct Soft {
    width: f64,
    from: f64,
    full: f64,
    pub(super) radius: f64,
    /// up to here the distance is the value; worked out from the numbers above, never stored
    cut: f64,
    /// step of height, and its number
    step: f64,
    steps: usize,
    /// step of angle, and the unit section in the middle of each, half a turn: half, `x z x' z'`
    turn: f64,
    ring: Vec<(usize, [f64; 4])>,
}

impl Soft {
    pub(super) fn new(
        data: SoftFar,
        skin: &Skin,
        tree: &Tree,
        planes: &dyn Fn(V3) -> f64,
        end_join: f64,
    ) -> Result<Self, Error> {
        let (width, from, full) = (
            f64::from(data.width),
            f64::from(data.from),
            f64::from(data.full),
        );
        let spacing = f64::from(data.spacing);
        let radius = tightest(skin);
        if radius <= width {
            return Err(Error::SoftFar { value: data.width });
        }
        let cut = cut(width, from, radius).ok_or(Error::SoftStart { from: data.from })?;
        let (low, high) = ends(skin);
        let steepest = skin
            .pieces
            .iter()
            .flat_map(|p| p.rates)
            .fold(0.0_f64, |m, r| m.law_max(r.h));
        let steps = ((high - low) * steepest / spacing).ceil().law_max(1.0) as usize;
        // a whole number of steps in a quarter turn, so the two halves meet between two places
        let quarter = (FRAC_PI_2 * skin.round / spacing).ceil().law_max(1.0) as usize;
        let turn = FRAC_PI_2 / quarter as f64;
        let ring = (0..2 * quarter)
            .map(|i| {
                let half = usize::from(i >= quarter);
                // from the front pole on to the back pole
                let n = if half == 0 { i } else { 2 * quarter - 1 - i };
                let u = unit(skin.exponent, (n as f64 + 0.5) * turn);
                (half, [u.x, u.z, u.x1, u.z1])
            })
            .collect();
        let soft = Self {
            width,
            from,
            full,
            radius,
            cut,
            step: (high - low) / steps as f64,
            steps,
            turn,
            ring,
        };
        match soft.nearest_sheet(skin, tree, planes, end_join) {
            Some(distance) => Err(Error::Sheet {
                distance: distance as f32,
            }),
            None => Ok(soft),
        }
    }

    /// The value for the signed distance `d` at a place with `x ≥ 0`
    pub(super) fn value(&self, skin: &Skin, p: V3, d: f64) -> f64 {
        let far = d.abs();
        if far <= self.cut || !far.is_finite() {
            return d;
        }
        let v = self.over_all(skin, p, far);
        let s = ((v - self.from) / (self.full - self.from))
            .law_max(0.0)
            .law_min(1.0);
        let out = far + s * s * (3.0 - 2.0 * s) * (v - far);
        if d < 0.0 {
            -out
        } else {
            out
        }
    }

    /// `V` at a place, `near` its distance to the skin
    fn over_all(&self, skin: &Skin, p: V3, near: f64) -> f64 {
        let k = self.width;
        let reach = near + REACH * k;
        let square = reach * reach;
        let low = ends(skin).0;
        // the largest way from a block's middle to one of its places
        let across = skin.round * self.turn * 0.5 * BLOCK as f64;
        let mut sum = 0.0;
        for i in 0..self.steps {
            let h = low + (i as f64 + 0.5) * self.step;
            let level = skin.level(&skin.pieces[skin.piece_at(h)], h);
            // the section lies in one plane
            let off = skin.off_plane(&level, p);
            if off.abs() > reach {
                continue;
            }
            for block in self.ring.chunks(BLOCK) {
                let (half, u) = block[block.len() / 2];
                let middle = skin.spot(&level, half, u);
                for side in [1.0, -1.0] {
                    let q = [side * p[0], p[1], p[2]];
                    let r = sub(q, middle.at);
                    // in the plane and square to it
                    let flat = sqrt64((dot(r, r) - off * off).law_max(0.0)) - across;
                    if flat > 0.0 && flat * flat + off * off > square {
                        continue;
                    }
                    for (half, u) in block {
                        let s = skin.spot(&level, *half, *u);
                        let r = sub(q, s.at);
                        let r = dot(r, r);
                        if r <= square {
                            sum += length(Skin::outward(&s, *half)) * exp64((near - sqrt64(r)) / k);
                        }
                    }
                }
            }
        }
        if sum <= 0.0 {
            return 0.0;
        }
        self.through_a_ball(near - k * ln64(sum * self.step * self.turn / (2.0 * PI * k * k)))
    }

    /// `h` at a distance
    fn ball(&self, d: f64) -> f64 {
        ball(self.width, self.radius, d)
    }

    /// `h⁻¹`: Newton's steps, kept between two sides that always hold the answer
    fn through_a_ball(&self, s: f64) -> f64 {
        if s <= 0.0 {
            return 0.0;
        }
        let k = self.width;
        // h(D) ≤ D, as the radius is over the width
        let (mut low, mut high) = (s, 2.0 * s + k);
        while self.ball(high) < s {
            low = high;
            high *= 2.0;
        }
        let mut d = low;
        loop {
            let e = self.ball(d) - s;
            if e < 0.0 {
                low = d;
            } else {
                high = d;
            }
            let next = d - e / (d / (d + k) + k / (self.radius + d));
            let next = if next > low && next < high {
                next
            } else {
                0.5 * (low + high)
            };
            if (next - d).abs() <= 1e-14 * high || next <= low || next >= high {
                return next;
            }
            d = next;
        }
    }

    /// The nearest place with two parts of the skin equally near, if the soft form isn't full before one
    fn nearest_sheet(
        &self,
        skin: &Skin,
        tree: &Tree,
        planes: &dyn Fn(V3) -> f64,
        end_join: f64,
    ) -> Option<f64> {
        // beyond this distance even a whole ball round the place leaves V over `full`
        let k = self.width;
        let need = self.ball(self.full);
        let mut look = self.full;
        loop {
            let left = look - k * ln64(1.0 + 2.0 * look * look / (k * k));
            if left >= need {
                break;
            }
            look += (need - left).law_max(1e-3 * k);
        }
        // the way along a normal to where another part of the skin is nearer, and the place there
        let sheet = |foot: &Look, side: f64, look: f64| -> Option<(f64, V3)> {
            let s = foot.spot(skin);
            let n = Skin::outward(&s, foot.half);
            let n = n.map(|v| side * v / length(n));
            let near = |t: f64| {
                let q = along(s.at, n, t);
                let q = [q[0].abs(), q[1], q[2]];
                (tree.nearest(skin, q).distance, q)
            };
            let slack = 1e-5 * look;
            if near(look).0 >= look - slack {
                return None;
            }
            let (mut free, mut behind) = (0.0, look);
            for _ in 0..24 {
                let t = 0.5 * (free + behind);
                if near(t).0 >= t - slack {
                    free = t;
                } else {
                    behind = t;
                }
            }
            let q = near(free).1;
            // where the end plane alone gives the value, the skin's distance isn't read
            if planes(q) >= free + end_join {
                return None;
            }
            Some((free, q))
        };
        let mut nearest: Option<(f64, Look, f64)> = None;
        let mut early = false;
        for foot in looks(skin) {
            for side in [1.0, -1.0] {
                let Some((t, q)) = sheet(&foot, side, look) else {
                    continue;
                };
                early = early || self.over_all(skin, q, t) <= self.full;
                if nearest.is_none_or(|n| t < n.0) {
                    nearest = Some((t, foot, side));
                }
            }
        }
        let (mut t, mut foot, side) = nearest?;
        // narrow the nearest one
        let mut size = 1.0;
        for _ in 0..12 {
            for (a, b) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
                let next = foot.moved(skin, a * size, b * size);
                if let Some((w, q)) = sheet(&next, side, look) {
                    early = early || self.over_all(skin, q, w) <= self.full;
                    if w < t {
                        (t, foot) = (w, next);
                    }
                }
            }
            size *= 0.5;
        }
        early.then_some(t)
    }

    /// The net's places, one row for each height, once round
    pub(super) fn places(&self, skin: &Skin) -> Vec<Vec<DVec3>> {
        let low = ends(skin).0;
        (0..self.steps)
            .map(|i| {
                let h = low + (i as f64 + 0.5) * self.step;
                let level = skin.level(&skin.pieces[skin.piece_at(h)], h);
                let at = |(half, u): &(usize, [f64; 4]), side: f64| {
                    let s = skin.spot(&level, *half, *u).at;
                    DVec3::new(side * s[0], s[1], s[2])
                };
                self.ring
                    .iter()
                    .map(|r| at(r, 1.0))
                    .chain(self.ring.iter().rev().map(|r| at(r, -1.0)))
                    .collect()
            })
            .collect()
    }
}

/// `h` for a width and a radius
fn ball(k: f64, radius: f64, d: f64) -> f64 {
    d - k * ln64(1.0 + d / k) + k * ln64(1.0 + d / radius)
}

/// `S₁`, the largest `S` at the distance `d` when a ball of `radius` fits behind the skin
fn largest(k: f64, radius: f64, d: f64) -> f64 {
    let t = sqrt64(d * (d + 2.0 * radius));
    let rays = d * (radius - k) - k * k + k * (t + k) * exp64((d - t) / k);
    d - k * ln64(rays / (k * (radius + d)))
}

/// The largest distance at which `V` surely is not over `from`; none under two widths
fn cut(k: f64, from: f64, radius: f64) -> Option<f64> {
    let most = ball(k, radius, from);
    let (mut low, mut high) = (2.0 * k, from);
    if low >= high || largest(k, radius, low) > most {
        return None;
    }
    if largest(k, radius, high) <= most {
        return Some(high);
    }
    loop {
        let d = 0.5 * (low + high);
        if d <= low || d >= high {
            break;
        }
        if largest(k, radius, d) <= most {
            low = d;
        } else {
            high = d;
        }
    }
    // under the answer by more than the rounding of the two curves
    Some(low - 1e-12 * from)
}

fn ends(skin: &Skin) -> (f64, f64) {
    (skin.pieces[0].from, skin.pieces[skin.pieces.len() - 1].to)
}

/// A place the searches start from
#[derive(Clone, Copy)]
struct Look {
    piece: usize,
    half: usize,
    h: f64,
    g: f64,
}

impl Look {
    fn spot(&self, skin: &Skin) -> super::skin::Spot {
        let level = skin.level(&skin.pieces[self.piece], self.h);
        skin.spot(&level, self.half, skin.round_at(self.g / CELL))
    }

    /// Moved by shares of the net's steps, held in its piece and half
    fn moved(&self, skin: &Skin, up: f64, round: f64) -> Self {
        let p = &skin.pieces[self.piece];
        let (dh, dg) = (
            (p.to - p.from) / f64::from(LOOK.0),
            FRAC_PI_2 / f64::from(LOOK.1),
        );
        Self {
            h: (self.h + up * dh).law_max(p.from).law_min(p.to),
            g: (self.g + round * dg).law_max(0.0).law_min(FRAC_PI_2),
            ..*self
        }
    }
}

/// The net both searches start from: every piece with its ends, both halves with their poles
fn looks(skin: &Skin) -> impl Iterator<Item = Look> + '_ {
    skin.pieces.iter().enumerate().flat_map(|(piece, p)| {
        (0..=LOOK.0).flat_map(move |i| {
            let h = p.from + (p.to - p.from) * f64::from(i) / f64::from(LOOK.0);
            (0..2).flat_map(move |half| {
                (0..=LOOK.1).map(move |j| Look {
                    piece,
                    half,
                    h,
                    g: f64::from(j * (CELLS / LOOK.1)) * CELL,
                })
            })
        })
    })
}

/// The least radius of the skin's curving, either way
pub(super) fn tightest(skin: &Skin) -> f64 {
    let curving = |l: &Look| {
        let level = skin.level(&skin.pieces[l.piece], l.h);
        let s = l.spot(skin);
        let two = skin.second(&level, l.half, &unit(skin.exponent, l.g));
        let n = Skin::outward(&s, l.half);
        let size = length(n);
        let n = n.map(|v| v / size);
        // the two forms of the surface, and the larger root of their quotient
        let (e, f, g) = (dot(s.h, s.h), dot(s.h, s.g), dot(s.g, s.g));
        let (a, b, c) = (dot(two.hh, n), dot(two.hg, n), dot(two.gg, n));
        let w = e * g - f * f;
        let mean = 0.5 * (a * g - 2.0 * b * f + c * e) / w;
        let whole = (a * c - b * b) / w;
        mean.abs() + sqrt64((mean * mean - whole).law_max(0.0))
    };
    let mut best: Option<(f64, Look)> = None;
    for l in looks(skin) {
        let c = curving(&l);
        if best.is_none_or(|b| c > b.0) {
            best = Some((c, l));
        }
    }
    let Some((mut most, mut at)) = best else {
        return f64::INFINITY;
    };
    let mut size = 0.5;
    for _ in 0..24 {
        for (a, b) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
            let next = at.moved(skin, a * size, b * size);
            let c = curving(&next);
            if c > most {
                (most, at) = (c, next);
            }
        }
        size *= 0.5;
    }
    1.0 / most
}

#[cfg(test)]
mod tests {
    use super::super::{BentLine, BentSectionStack, SectionRow, SoftFar};
    use super::{cut, Soft};
    use std::f64::consts::PI;

    /// The ball's rays added up by the angle from the nearest place, 20,000 middles: the sum the closed form
    /// stands for
    #[allow(
        clippy::disallowed_methods,
        reason = "the judge is the platform's own functions, not the law's"
    )]
    fn by_rays(k: f64, radius: f64, d: f64) -> f64 {
        let c = radius + d;
        let widest = (radius / c).asin();
        let n = 20_000;
        let step = widest / f64::from(n);
        let sum: f64 = (0..n)
            .map(|i| {
                let a = (f64::from(i) + 0.5) * step;
                let r = c * a.cos() - (radius * radius - (c * a.sin()).powi(2)).max(0.0).sqrt();
                2.0 * PI * a.sin() * r * r * ((d - r) / k).exp() * step
            })
            .sum();
        d - k * (sum / (2.0 * PI * k * k)).ln()
    }

    #[allow(
        clippy::disallowed_methods,
        reason = "the judge is the platform's own functions, not the law's"
    )]
    fn balls(k: f64, radius: f64, d: f64) -> f64 {
        d - k * (1.0 + d / k).ln() + k * (1.0 + d / radius).ln()
    }

    /// `(width, from, radius)`
    const LENGTHS: [(f64, f64, f64); 5] = [
        (0.45, 3.0, 11.0),
        (0.45, 3.0, 5.0),
        (0.45, 3.0, 2.1),
        (0.02, 0.08, 0.3),
        (0.02, 0.1, 0.2),
    ];

    #[test]
    fn the_cut_is_where_the_rays_of_a_ball_reach_the_start() {
        for (k, from, radius) in LENGTHS {
            let at = cut(k, from, radius).expect("a cut");
            assert!(at >= 2.0 * k && at < from, "{at}");
            let most = balls(k, radius, from);
            let under = by_rays(k, radius, at * (1.0 - 1e-5));
            let over = by_rays(k, radius, at * (1.0 + 1e-5));
            assert!(
                under <= most && over > most,
                "{at} at {k}, {from}, {radius}: {under}, {over} round {most}"
            );
        }
        // worked out by another program from the same integral
        let at = cut(0.45, 3.0, 11.0).expect("a cut");
        assert!((at - 2.904).abs() < 1e-3, "{at}");
    }

    #[test]
    fn no_cut_under_two_widths() {
        // behind a flat skin the bound at 2 widths is 2 − ln 2 of them, which `h` reaches at 2.58 widths; a
        // rounder skin needs more
        assert_eq!(cut(0.45, 0.9, 11.0), None);
        assert_eq!(cut(0.45, 2.55 * 0.45, 1e6), None);
        assert!(cut(0.45, 2.62 * 0.45, 1e6).is_some());
        assert_eq!(cut(0.45, 2.62 * 0.45, 5.0), None);
        assert!(cut(0.45, 1.8, 11.0).is_some());
    }

    /// An oval column with a bump: at its tip the skin curves with the radius 0.2 both ways
    #[allow(clippy::cast_possible_truncation, reason = "numbers of a test body")]
    fn bumped() -> BentSectionStack {
        let deep = 0.2f64.sqrt() as f32;
        let row = |i: i32| {
            let y = 0.1 * f64::from((i - 11).abs());
            let w = if y <= 0.2 {
                1.0 - 2.5 * y * y
            } else if y <= 0.4 {
                0.8 + 2.5 * (0.4 - y) * (0.4 - y)
            } else {
                0.8
            };
            SectionRow {
                half_width: w as f32,
                front: deep,
                back: -deep,
                middle: 0.0,
            }
        };
        let line = BentLine {
            start: 1.5,
            length: 0.5,
            angle: 0.0,
            ease: 0.0,
            depth: 0.0,
        };
        let ends = [0.0, 2.0];
        BentSectionStack::new(
            (0..23).map(row).collect(),
            -0.1,
            0.1,
            2.0,
            line,
            ends,
            0.1,
            0.5,
            0.0,
            [0.0; 2],
        )
        .expect("a stack")
        .soften_far(SoftFar {
            width: 0.02,
            from: 0.1,
            full: 0.11,
            spacing: 0.04,
        })
        .expect("a soft form")
    }

    /// Half the width at the tip: a spline of a parabola's values lies `spacing² · curving / 8` off it
    const TIP: f64 = 1.0 - 0.01 * 5.0 / 8.0;

    /// The largest step of `value − distance` straight out from the tip, at a stride
    fn largest_step(stack: &BentSectionStack, soft: &Soft, stride: f64) -> f64 {
        let past = |d: f64| soft.value(&stack.built.skin, [TIP + d, 1.0, 0.0], d) - d;
        let (mut last, mut most) = (past(0.08), 0.0f64);
        let mut d = 0.08;
        while d < 0.105 {
            d += stride;
            let now = past(d);
            most = most.max((now - last).abs());
            last = now;
        }
        most
    }

    /// The limit of a step, in the unit where the tip's radius is 0.2
    const STEP: f64 = 2e-4;

    /// A radius taken too large lets `V` pass the distance at the tip. The value has to follow the law from
    /// `cut` on all the same, not from `from`; and with such a radius a step is there to be seen
    #[test]
    fn at_a_sharp_tip_the_law_counts_from_the_cut_on() {
        let stack = bumped();
        let right = stack.built.soft.as_ref().expect("a soft form");
        assert!((right.radius - 0.2).abs() < 1e-3, "{}", right.radius);
        let step = largest_step(&stack, right, 2.5e-5);
        assert!(step < STEP, "a step of {step}");
        let mut wrong = right.clone();
        wrong.radius = 1.1;
        wrong.cut = cut(wrong.width, wrong.from, wrong.radius).expect("a cut");
        assert!(wrong.cut < 0.098, "{}", wrong.cut);
        let step = largest_step(&stack, &wrong, 2.5e-5);
        assert!(step > STEP, "a radius too large leaves {step} only");
        // between the cut and `from` the distance alone isn't the value
        let d = 0.0995;
        let past = wrong.value(&stack.built.skin, [TIP + d, 1.0, 0.0], d) - d;
        assert!(past > 1e-3, "the law is left out before the start: {past}");
    }
}
