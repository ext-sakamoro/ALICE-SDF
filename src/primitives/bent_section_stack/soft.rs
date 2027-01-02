//! The soft form far from the skin: the hard change-over between two nearest places replaced by a sum over all
//!
//! With `d` the signed distance, `D = |d|`, `k` the width and `R` the stated radius, which the skin has to fit:
//!
//! ```text
//! S = −k ln( (1/(2πk²)) Σ A e^(−r/k) ),   h(D) = D − k ln(1 + D/k) + k ln(1 + D/R),   V = h⁻¹(S)
//! B = s²(3 − 2s),  s = (V − from)/(full − from) cut to [0, 1],   value = sign(d) (D + B (V − D))
//! ```
//!
//! `A` is the skin each place of the net stands for, `r` the way to it. The places are worked out at each call
//! from the sections' formula; kept is only the unit section over the angle, which holds no size of the body.
//! `h` is what a ball of radius `R` does to the sum, and `V ≤ D` but for a small rest where such a ball fits behind
//! the skin. Between that ball and the skin run the spheres that touch both at the nearest place, with curvings `c`
//! from `1/R` down and normals `N`. The flow `e^(−r/k) N` has the source `e^(−r/k) (2c − u·N/k)`, `u` the direction
//! away from the place looked at. For `D ≥ 2k`, `R ≥ 2k` it is at least 0 up to `t = √(D² + 2DR)` from there, and
//! nowhere under `−(1/k + 2/R) e^(−r/k)`. So the skin's sum is at least the ball's times `1 − q`:
//!
//! ```text
//! q = 2 (1/k + 2/R) (t² + 2tk + 2k²)/k · e^((D − t)/k) (1 + D/R)/(1 + D/k),    V ≤ D − k ln(1 − q) G
//! ```
//!
//! `S ≤ 0` gives `V = 0`.
//!
//! `R` is the stated number, in the law, in `cut` and in the slope. The search for the skin's own tightest radius
//! only decides whether the stated one is taken, so no value hangs on how finely it looks.
//!
//! # Where the distance stands in for the value
//!
//! The law starts by `V`, not by `D`: where the skin turns more sharply than `R` says, `V` lies past `D`, and a cut
//! at `D = from` would leave a step. So the sum is left out only up to `cut`, the largest `D` at which `V` surely is
//! not over `from`, and that is the smaller of two: away from a rim and past one. With a ball of radius `R` behind
//! the skin at the nearest place, every ray that meets the ball meets the skin first; skin seen under `dw` at `r` has
//! at least the area `r² dw`, and `r² e^(−r/k)` falls from `r = 2k` on. So the sum is at least that of the ball's
//! rays, `c = R + D`, `t² = D² + 2DR`:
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
//! Past a rim some of that ball has no skin before it. A half wall is left at the least, looked at along itself from
//! `D` past its edge, and its sum gives `S ≤ D − (k/2) ln(D/(2πk)) + ν`, which rises from `k/2` on. The rows are
//! added up at their middles, `w` apart at most. A row's sum falls by `e^(−s/k)` at the most over its distance, and
//! its logarithm is concave over the height (the sum is `2T K₁(T)`), so over every cell it lies under the exponential
//! through the cell's middle. Of such a one the middles give at least `a/sinh a`, `a = w/(2k)`: `ν = k ln(sinh a/a)`.
//! Where that reaches `h(from)` the second cut lies; the sum over a half wall falls with the distance from its edge,
//! so under the cut `V` isn't over `from` either. So the nearest `from` that is taken, by both cuts, is the one with
//!
//! ```text
//! h(from) = max( S₁(2k), (k/2)(1 + ln 4π) + ν )
//! ```
//!
//! The second part decides from `R = 7.4k` on, and through `ν` the net's spacing does.
//!
//! The angles are added up at their middles too, and that share isn't in `ν`: on the coarsest net it can leave a jump
//! of some thousandths of a width past a rim.
//!
//! One step of the net, of height or of angle, goes at most `spacing` along the skin.
//!
//! # The slope
//!
//! With `n` the direction to the nearest place and `g` the gradient of `V`, the value's gradient is `(1 − B) n + c g`,
//! `c = B − B' (D − V)`, `B'` the rate of `B` over `V`. The gradient of `S` is a mean of unit vectors, so
//! `|g| ≤ G(V) = 1/h'(V)`, whatever the skin.
//!
//! - Where `c ≥ 0`: at most `1 + B (G − 1) + B' ρ G`, `ρ` the rest of `V ≤ D + ρ`. Its largest over `V` is the slope
//!   that is reported. `B` rises and `G` falls, so over a piece of `V` the one's upper end and the other's lower end
//!   give a bound
//! - Where `c < 0` the change-over turns the sum's share round. Then `1 − B + |c| G` is a bound, and with at most the
//!   share `η` of the sum pulling against `n`, `√((1 − B)² + 2 (1 − B)|c| G η + (c G)²)` too. Both need how far `V`
//!   can lag behind `D`:
//!   - a skin that fits `R` fits every smaller `r0`, and its layer of half thickness `r0/2` doesn't cross itself, so
//!     within `r` of a place lies at most the area `(4π/3)(r + r0/2)³ / (11 r0/12)`. With `r0 = min(R, r)` the sum of
//!     all that is farther than `r` has a closed upper bound, hence `S` a lower one
//!   - skin that pulls against `n` is at least `√(D (2R − D))` away for `D < R`: the ball of `R` on the place's own
//!     side is empty. For a larger `D` it may be all of the sum
//!
//!   The form is refused where this could pass the slope of the first case: its start is too near for its radius
//!
//! # Past the rim
//!
//! Straight above the wall, `D` past the skin's edge, the distance changes its sign. On the far side the join reads
//! the end plane and the value, `r − e` apart, `r` the run-on and `e` what the soft form adds where it lacks skin. So
//! the step is `J (1 − (r − e)/J)³ / 6`. Rolled out flat the skin is a half wall at the least, and its sum gives `S ≤
//! D − (k/2) ln(D/(2πk)) + ν`; the largest `e = B (V − D)` from that lies at `D` up to the larger of `R` and `full`.
//! A step over the last place of the body's largest height is refused, one under it goes into the boxes. That sum
//! needs a straight wall, so the rows have to stand still over the last 18 widths before either rim: a run-on that
//! leaves less is refused with the one that doesn't. The rows' own share `ν` is in the number, the far smaller one of
//! the angles isn't.
//!
//! Before the rim a place at `D` sees missing skin while the rim is within `D + 18k`, which is `√(18k (2D + 18k))`
//! along that wall. There `V` can pass `D` by `e`, and the share that pulls against the nearest place has less of the
//! sum against it, so of the turned part only the bound `1 − B + |c| G` is used. The join reads the soft form with a
//! share there, and the slope counts with that share. A place has either `V ≥ D`, and lies no farther than `full`, or
//! `V < D`, the turned part, and lies no farther than `V = full` can: each part counts with the share at its own
//! distance, and the larger one is taken.
//!
//! # What is searched and not proven
//!
//! Whether the skin fits `R`. The curving is read on a net over the whole skin: every piece's two ends and three
//! heights between them, so a quarter of a piece apart, and 25 angles in each quarter turn, 3.75° apart. From each of
//! the net's own summits the search narrows to the summit beside it. The nearest places with two parts of the skin
//! equally near are looked for along the skin's normals from the same net, narrowed round every one that is nearer than
//! the four beside it; the ends of such sheets are centres of curving, where there is no second part, so those are
//! looked at by themselves. Two such places less than a step of the net apart, with no farther one of the net between
//! them, are narrowed as one and the nearer may be missed, and so can be a place that shows only between the net's. The
//! search narrows by the distance, while `full` is compared with the soft value: where that is least beside the nearest
//! place, it is read only at the net's places and on the way of the narrowing. An accepted shape isn't a proven one. A
//! search on places finds a radius too large, never too small, so what it finds counts less a thousandth ([`SHARE`]).
//!
//! Author: Moroya Sakamoto

use alice_det_math::{exp64, ln64, sqrt64};
use std::f64::consts::{FRAC_PI_2, PI};

use super::search::Tree;
use super::skin::{along, dot, length, sub, unit, Skin, CELL, CELLS, V3};
use super::{BentSectionStackData, BentSectionStackError as Error, SoftFar, MOST_PATCHES};
use crate::compiled::real::LawMinMax;
use crate::interval::{next_down, next_up};

/// A place whose share is under `e^−REACH` of the nearest one's is left out
pub(super) const REACH: f64 = 18.0;
/// Angles looked at together
const BLOCK: usize = 16;
/// Steps of height in a piece and of angle in a quarter turn, for the net the two searches start from
const LOOK: (u32, u32) = (4, 24);
/// Taken off every radius and distance the searches find before a stated one is compared with it. The summit of a
/// curving is met to within the last step's square. The nearest double place is passed by at most `slack` over one
/// less the cosine between its two ways. That is this share of the longest look from 8.2 degrees between them on, and
/// this share of the distance found itself where the two ways are further apart the nearer the place is: 16 degrees
/// at a quarter of the look
pub(super) const SHARE: f64 = 1e-3;
/// How much nearer another part of the skin has to be, as a share of the longest look
const SLACK: f64 = 1e-5;
/// Pieces of `V` for the slope, for the turned part, and of `D` for the step past the rim
const FINE: u32 = 4096;
const TURNED: u32 = 512;
const ALONG: u32 = 2048;

/// The checked soft form of one skin
#[derive(Debug, Clone)]
pub(super) struct Soft {
    width: f64,
    from: f64,
    full: f64,
    radius: f64,
    /// the least radius the search found on the skin; only for the one who asks
    pub(super) found: f64,
    /// the bound on the value's slope
    pub(super) slope: f32,
    /// the step past the lower and the upper rim at most
    pub(super) steps_past: [f64; 2],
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
        form: SoftFar,
        data: &BentSectionStackData,
        skin: &Skin,
        tree: &Tree,
        planes: &dyn Fn(V3) -> f64,
    ) -> Result<Self, Error> {
        #[cfg(test)]
        tests::count(&tests::CHECKS);
        let (width, from, full) = (
            f64::from(form.width),
            f64::from(form.from),
            f64::from(form.full),
        );
        let (spacing, radius) = (f64::from(form.spacing), f64::from(form.radius));
        let join = f64::from(data.end_join);
        let law = Law {
            k: width,
            from,
            full,
            radius,
            net: net(width, spacing),
        };
        let start = Error::SoftStart { from: form.from };
        // past the rims first: no search is needed for it
        let edge = past_rim(width, from, radius, law.net).ok_or(start)?;
        let extra = law.past_an_edge(edge);
        let last = f64::from(data.lowest.abs().law_max(data.highest.abs())) * LAST_OF_LARGEST;
        let mut steps_past = [0.0; 2];
        for (end, step) in steps_past.iter_mut().enumerate() {
            let reach = f64::from(data.reach[end]);
            // the run-on that leaves the rows still over the last 18 widths
            let still = skin.moves_up_to(end).map_or(0.0, |h| {
                let past = if end == 0 {
                    f64::from(data.lowest) - h
                } else {
                    h - f64::from(data.highest)
                };
                past + REACH * width
            });
            let apart = reach - extra;
            let h = (1.0 - apart / join).law_max(0.0);
            *step = join * h * h * h / 6.0;
            if reach < still || *step > last {
                let h = exp64(ln64(6.0 * last / join) / 3.0);
                let least = still.law_max(extra + join * (1.0 - h));
                return Err(Error::Reach {
                    end,
                    least: next_up(next_up(least as f32)),
                });
            }
        }
        let bends = bends(skin);
        let found = tightest(&bends);
        let allows = found * (1.0 - SHARE);
        if radius > allows {
            return Err(Error::Curving {
                stated: form.radius,
                allows: next_down(allows as f32),
            });
        }
        let cut = cut(width, from, radius).ok_or(start)?;
        let (slope, turned) = law.slope(cut).ok_or(start)?;
        let cut = cut.law_min(edge);
        let slope = data.reach.iter().fold(slope, |m, r| {
            m.law_max(law.near_a_rim(slope, turned, f64::from(*r), join, extra))
        });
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
            found,
            slope: next_up(slope as f32),
            steps_past,
            cut,
            step: (high - low) / steps as f64,
            steps,
            turn,
            ring,
        };
        let look = law.lag(full).law_max(found);
        let sheets = soft.sheets(skin, tree, planes, join, &bends, look);
        // how far is looked hangs on the stated radius, and by that the distance found in its last places: what the
        // halving allows goes off as well, so the radius named here passes
        if let Some(nearest) = sheets
            .double
            .map(|t| t * (1.0 - SHARE) - 2.0 * SLACK * look)
        {
            if radius > nearest {
                return Err(Error::Apart {
                    stated: form.radius,
                    nearest: next_down(nearest as f32),
                });
            }
        }
        match sheets.first {
            Some((distance, value)) if value <= full => Err(Error::Sheet {
                distance: distance as f32,
                value: value as f32,
            }),
            _ => Ok(soft),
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
            let off = Skin::off_plane(&level, p);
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
        back(
            k,
            self.radius,
            near - k * ln64(sum * self.step * self.turn / (2.0 * PI * k * k)),
        )
    }

    /// The nearest place with two parts of the skin equally near, and of those and the centres of curving the nearest
    /// with the least soft value found at any of them: the search narrows by the distance, not by the value
    fn sheets(
        &self,
        skin: &Skin,
        tree: &Tree,
        planes: &dyn Fn(V3) -> f64,
        end_join: f64,
        bends: &[(f64, Look)],
        look: f64,
    ) -> Sheets {
        #[cfg(test)]
        tests::count(&tests::SEARCHES);
        // `look`: beyond the largest distance at which V can still be `full` no sheet matters, and as far as the
        // least radius found, never as far as the stated one says: a double place nearer than any curving has to show
        // whatever was stated
        let slack = SLACK * look;
        let mirrored = |q: V3| [q[0].abs(), q[1], q[2]];
        let near = |q: V3| {
            let n = tree.nearest(skin, q, MOST_PATCHES);
            // not proven to be the nearest: as if skin stood there
            if n.stopped {
                0.0
            } else {
                n.distance
            }
        };
        // where the end plane alone gives the value, the skin's distance isn't read
        let read = |q: V3, t: f64| planes(q) < t + end_join;
        let mut first: Option<(f64, f64)> = None;
        let mut add = |q: V3, t: f64| {
            let v = self.over_all(skin, q, t);
            first = Some(first.map_or((t, v), |f| (f.0.law_min(t), f.1.law_min(v))));
        };
        // the place at `t` along the normal of a foot
        let along_normal = |foot: &Look, side: f64| {
            let s = foot.spot(skin);
            let n = Skin::outward(&s, foot.half);
            let n = n.map(|v| side * v / length(n));
            move |t: f64| mirrored(along(s.at, n, t))
        };
        // the way along a normal to where another part of the skin is nearer, and the place there
        let sheet = |foot: &Look, side: f64| -> Option<(f64, V3)> {
            let at = along_normal(foot, side);
            if near(at(look)) >= look - slack {
                return None;
            }
            let (mut free, mut behind) = (0.0, look);
            for _ in 0..24 {
                let t = f64::midpoint(free, behind);
                if near(at(t)) >= t - slack {
                    free = t;
                } else {
                    behind = t;
                }
            }
            let q = at(free);
            read(q, free).then_some((free, q))
        };
        let net: Vec<Look> = looks(skin).collect();
        let (up, round) = (LOOK.0 as usize + 1, LOOK.1 as usize + 1);
        let mut nearest: Option<f64> = None;
        for side in [1.0, -1.0] {
            let mut ways = Vec::with_capacity(net.len());
            for foot in &net {
                ways.push(sheet(foot, side).map_or(f64::INFINITY, |(t, q)| {
                    add(q, t);
                    t
                }));
            }
            for (i, start) in net.iter().enumerate() {
                // nearer than the four beside it, of equal ones the last; the net's order is the one in `bends`. At an
                // edge a side is missing and asks nothing, so what is least there is always taken: the ends of a piece
                // and the poles are in the net once for each piece and half that meets there, and the front and the
                // back pole have their own mirror image beyond
                let least = ways[i];
                let (j, h) = (i % round, (i / (2 * round)) % up);
                let before = |ok: bool, k: usize| !ok || least <= ways[i - k];
                let after = |ok: bool, k: usize| !ok || least < ways[i + k];
                let lowest = least < f64::INFINITY
                    && before(j > 0, 1)
                    && after(j + 1 < round, 1)
                    && before(h > 0, 2 * round)
                    && after(h + 1 < up, 2 * round);
                if !lowest {
                    continue;
                }
                let (mut t, mut foot, mut size) = (least, *start, 1.0);
                for _ in 0..12 {
                    for (a, b) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
                        let next = foot.moved(skin, a * size, b * size);
                        // one look settles whether its place is nearer: then other skin is, already at `t`
                        if near(along_normal(&next, side)(t)) >= t - slack {
                            continue;
                        }
                        if let Some((w, q)) = sheet(&next, side) {
                            add(q, w);
                            if w < t {
                                (t, foot) = (w, next);
                            }
                        }
                    }
                    size *= 0.5;
                }
                nearest = Some(nearest.map_or(t, |n| n.law_min(t)));
            }
        }
        // the sheets' ends: the centre of a summit of the curving, where no other skin is nearer
        for (curving, foot) in bends {
            let t = 1.0 / curving.abs();
            if t > look {
                continue;
            }
            let s = foot.spot(skin);
            let n = Skin::outward(&s, foot.half);
            let n = n.map(|v| v / length(n));
            let q = mirrored(along(s.at, n, 1.0 / curving));
            if near(q) >= t - slack && read(q, t) {
                add(q, t);
            }
        }
        Sheets {
            double: nearest,
            first,
        }
    }
}

/// What the longer search found
struct Sheets {
    /// The nearest place with two parts of the skin equally near
    double: Option<f64>,
    /// The nearest of those places and of the centres of curving, and the least soft value found at any of them
    first: Option<(f64, f64)>,
}

/// A last place of the largest height, as a share of it
const LAST_OF_LARGEST: f64 = 1.0 / 8_388_608.0;

/// The law's numbers, for what follows from them alone
struct Law {
    k: f64,
    from: f64,
    full: f64,
    radius: f64,
    /// what the rows' distance adds to `S` past a rim
    net: f64,
}

impl Law {
    fn back(&self, s: f64) -> f64 {
        back(self.k, self.radius, s)
    }

    /// The change-over at `V`
    fn over(&self, v: f64) -> f64 {
        let s = ((v - self.from) / (self.full - self.from))
            .law_max(0.0)
            .law_min(1.0);
        s * s * (3.0 - 2.0 * s)
    }

    /// The largest rate of the change-over between `v` and `w`
    fn rate(&self, v: f64, w: f64) -> f64 {
        let f = self.full - self.from;
        let at = |v: f64| {
            let s = ((v - self.from) / f).law_max(0.0).law_min(1.0);
            6.0 * s * (1.0 - s) / f
        };
        let middle = f64::midpoint(self.from, self.full);
        if v <= middle && w >= middle {
            1.5 / f
        } else {
            at(v).law_max(at(w))
        }
    }

    /// `G`, the largest slope of `V`; it falls as `V` grows
    fn steep(&self, v: f64) -> f64 {
        1.0 / (v / (v + self.k) + self.k / (v + self.radius))
    }

    /// The largest `V − D` at the distance `d` behind a ball of the radius; none where the ball's sum says too little.
    fn rest(&self, d: f64) -> Option<f64> {
        let lost = self.lost(d);
        (lost < 1.0 / 3.0).then(|| -self.k * ln64(1.0 - lost) * self.steep(d))
    }

    /// The largest share of the ball's sum that another skin with the same radius can lack at the distance `d`, and
    /// that the ball itself has too little by being finite (its `2/R`)
    fn lost(&self, d: f64) -> f64 {
        let (k, radius) = (self.k, self.radius);
        let t = sqrt64(d * (d + 2.0 * radius));
        2.0 * (1.0 / k + 2.0 / radius) * (t * t + 2.0 * t * k + 2.0 * k * k) / k
            * exp64((d - t) / k)
            * (1.0 + d / radius)
            / (1.0 + d / k)
    }

    /// The largest sum of all skin farther than `r`, over `2πk² e^(−r/k)`
    fn farther(&self, r: f64) -> f64 {
        let k = self.k;
        let fits = self.radius.law_min(r);
        let a = r + 0.5 * fits;
        let area = (a * a * a + 3.0 * a * a * k + 6.0 * a * k * k + 6.0 * k * k * k)
            / (11.0 / 12.0 * fits);
        2.0 / 3.0 * area / (k * k)
    }

    /// The largest distance at which the value of the sum can still be `v`
    fn lag(&self, v: f64) -> f64 {
        let s = ball(self.k, self.radius, v);
        let under = |d: f64| d - self.k * ln64(self.farther(d)) < s;
        let (mut low, mut step) = (v, self.k);
        while under(low + step) {
            low += step;
            step *= 2.0;
        }
        let mut high = low + step;
        for _ in 0..48 {
            let d = f64::midpoint(low, high);
            if under(d) {
                low = d;
            } else {
                high = d;
            }
        }
        high
    }

    /// The largest share of the sum that can pull against the nearest place at the distance `d`
    fn against(&self, d: f64) -> f64 {
        let (k, radius) = (self.k, self.radius);
        if d >= radius {
            return 1.0;
        }
        // the least sum, in units of e^(−d/k); at least 1 from two widths on, for the distance and the radius
        let lost = self.lost(d);
        if lost >= 1.0 / 3.0 {
            return 1.0;
        }
        let least = (1.0 + d / k) / (1.0 + d / radius) * (1.0 - lost);
        let t = sqrt64(d * (2.0 * radius - d));
        (self.farther(t) * exp64((d - t) / k) / least).law_min(1.0)
    }

    /// The bound on the value's slope, and the one of the turned part alone that doesn't ask what pulls against the
    /// nearest place; none where the change-over could turn the sum's share past the first. `cut`: where `V` can
    /// reach `from` at the nearest
    fn slope(&self, cut: f64) -> Option<(f64, f64)> {
        let piece =
            |i: u32, n: u32| self.from + (self.full - self.from) * f64::from(i) / f64::from(n);
        // `V` passes `D` by the rest at a `D` between `V` less `passes` and `V`. The rest falls with the
        // distance and may rise again far out: the larger of both ends
        let passes = self.rest(cut)?.law_max(self.rest(self.full)?);
        let mut most = 1.0_f64;
        for i in 0..FINE {
            let (v, w) = (piece(i, FINE), piece(i + 1, FINE));
            let rest = self.rest((v - passes).law_max(cut))?.law_max(self.rest(w)?);
            let steep = self.steep(v);
            most =
                most.law_max(1.0 + self.over(w) * (steep - 1.0) + self.rate(v, w) * rest * steep);
        }
        let mut alone = 1.0_f64;
        let mut lag = [self.from; 2];
        for i in 0..TURNED {
            let (v, w) = (piece(i, TURNED), piece(i + 1, TURNED));
            lag = [lag[1].law_max(v), self.lag(w)];
            let kept = 1.0 - self.over(v);
            let turned =
                (self.rate(v, w) * (lag[1] - v) - self.over(v)).law_max(0.0) * self.steep(v);
            let plain = kept + turned;
            alone = alone.law_max(plain);
            // the way to skin on the far side grows against the distance and falls again: both ends are asked
            let against = self.against(v).law_max(self.against(lag[1]));
            let both = sqrt64(kept * kept + 2.0 * kept * turned * against + turned * turned);
            if turned > 0.0 && plain.law_min(both) > most {
                return None;
            }
        }
        Some((most, alone))
    }

    /// The most the soft form adds to the distance where skin is missing past an edge: `B (V − D)`, over pieces of `D`
    /// from `edge` on, under which the distance is the value
    fn past_an_edge(&self, edge: f64) -> f64 {
        let k = self.k;
        let far = self.radius.law_max(self.full);
        let at = |i: u32| edge + (far - edge) * f64::from(i) / f64::from(ALONG);
        (0..ALONG).fold(0.0_f64, |m, i| {
            let (d, e) = (at(i), at(i + 1));
            let v = self.back(half_wall(k, e) + self.net);
            m.law_max(self.over(v) * (v - d).law_max(0.0))
        })
    }

    /// The slope near a rim with the run-on `reach`, where the sum lacks skin and `V` can pass the distance by `extra`.
    /// A place at `D` sees missing skin while the rim is within `D + 18k`; the join reads the soft form with the share
    /// `w` there, and the end plane, whose slope is 1, with the rest: under a half as long as the soft form is the
    /// smaller of the two, over it where the run-on is so short that it can be the larger. Both are taken at worst
    fn near_a_rim(&self, slope: f64, turned: f64, reach: f64, join: f64, extra: f64) -> f64 {
        let k = self.k;
        // the join's share at a place `d` from the skin that still sees the rim
        let share = |d: f64| {
            let along = sqrt64(REACH * k * (2.0 * d + REACH * k));
            let apart = reach - extra - along - d;
            let h = (1.0 - apart.abs() / join).law_max(0.0);
            if apart < 0.0 {
                1.0 - 0.5 * h * h
            } else {
                0.5 * h * h
            }
        };
        let past = 1.5 * extra / (self.full - self.from) * self.steep(self.from);
        let over = share(self.full) * (slope - 1.0 + past);
        let under = share(self.lag(self.full)) * (turned - 1.0);
        1.0 + over.law_max(under)
    }
}

/// `h` for a width and a radius
fn ball(k: f64, radius: f64, d: f64) -> f64 {
    d - k * ln64(1.0 + d / k) + k * ln64(1.0 + d / radius)
}

/// `h⁻¹`: Newton's steps, kept between two sides that always hold the answer
fn back(k: f64, radius: f64, s: f64) -> f64 {
    if s <= 0.0 {
        return 0.0;
    }
    // h(D) ≤ D, as the radius is over the width
    let (mut low, mut high) = (s, 2.0 * s + k);
    loop {
        let short = ball(k, radius, high) < s;
        if !short {
            break;
        }
        low = high;
        high *= 2.0;
    }
    let mut d = low;
    loop {
        let e = ball(k, radius, d) - s;
        if e < 0.0 {
            low = d;
        } else {
            high = d;
        }
        let next = d - e / (d / (d + k) + k / (radius + d));
        let next = if next > low && next < high {
            next
        } else {
            f64::midpoint(low, high)
        };
        if (next - d).abs() <= 1e-14 * high || next <= low || next >= high {
            return next;
        }
        d = next;
    }
}

/// `S₁`, the largest `S` at the distance `d` when a ball of `radius` fits behind the skin
fn largest(k: f64, radius: f64, d: f64) -> f64 {
    let t = sqrt64(d * (d + 2.0 * radius));
    let rays = d * (radius - k) - k * k + k * (t + k) * exp64((d - t) / k);
    d - k * ln64(rays / (k * (radius + d)))
}

/// `k ln(sinh a/a)`, `a = spacing/(2k)`: how much higher `S` comes out past a rim from rows `spacing` apart
fn net(k: f64, spacing: f64) -> f64 {
    let a = 0.5 * spacing / k;
    k * ln64((exp64(a) - exp64(-a)) / (2.0 * a))
}

/// The largest `S` at `d` past the edge of a half wall, in the wall's own plane
fn half_wall(k: f64, d: f64) -> f64 {
    d - 0.5 * k * ln64(d / (2.0 * PI * k))
}

/// The largest distance past a rim at which `V` surely is not over `from`; none where the half wall's bound is over
/// it everywhere
fn past_rim(k: f64, from: f64, radius: f64, net: f64) -> Option<f64> {
    let most = ball(k, radius, from) - net;
    let (mut low, mut high) = (0.5 * k, from);
    if half_wall(k, low) > most {
        return None;
    }
    for _ in 0..60 {
        let d = f64::midpoint(low, high);
        if half_wall(k, d) <= most {
            low = d;
        } else {
            high = d;
        }
    }
    // under the answer by more than the rounding of the two curves
    Some(low - 1e-12 * from)
}

/// The largest distance at which `V` surely is not over `from` away from a rim; none under two widths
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
        let d = f64::midpoint(low, high);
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

/// The skin's two curvings at a place, with a sign: over 0 where its centre lies outside
fn curvings(skin: &Skin, l: &Look) -> [f64; 2] {
    let level = skin.level(&skin.pieces[l.piece], l.h);
    let s = l.spot(skin);
    let two = skin.second(&level, l.half, &unit(skin.exponent, l.g));
    let n = Skin::outward(&s, l.half);
    let size = length(n);
    let n = n.map(|v| v / size);
    // the two forms of the surface, and the roots of their quotient
    let (e, f, g) = (dot(s.h, s.h), dot(s.h, s.g), dot(s.g, s.g));
    let (a, b, c) = (dot(two.hh, n), dot(two.hg, n), dot(two.gg, n));
    // the determinants of two symmetric forms: the square of the mixed term comes off
    #[allow(clippy::suspicious_operation_groupings)]
    let (w, form) = (e * g - f * f, a * c - b * b);
    let mean = f64::midpoint(a * g - 2.0 * b * f, c * e) / w;
    let whole = form / w;
    let root = sqrt64((mean * mean - whole).law_max(0.0));
    [mean + root, mean - root]
}

/// The summits of the skin's curving, outward and inward: each of the net's own, narrowed to the one beside it
fn bends(skin: &Skin) -> Vec<(f64, Look)> {
    let net: Vec<Look> = looks(skin).collect();
    let (up, round) = (LOOK.0 as usize + 1, LOOK.1 as usize + 1);
    let of = |l: &Look, way: usize| {
        let c = curvings(skin, l)[way];
        // no number: as if the skin had an edge there, so the radius is refused and not let through
        if c.is_nan() {
            f64::INFINITY
        } else if way == 0 {
            c
        } else {
            -c
        }
    };
    let mut out = Vec::new();
    for way in 0..2 {
        let read: Vec<f64> = net.iter().map(|l| of(l, way)).collect();
        for (i, start) in net.iter().enumerate() {
            let most = read[i];
            // the net runs over the angle, then the half, then the height, piece by piece
            let (j, h) = (i % round, (i / (2 * round)) % up);
            let before = |ok: bool, k: usize| !ok || most >= read[i - k];
            let after = |ok: bool, k: usize| !ok || most > read[i + k];
            let summit = before(j > 0, 1)
                && after(j + 1 < round, 1)
                && before(h > 0, 2 * round)
                && after(h + 1 < up, 2 * round);
            if most <= 0.0 || !summit {
                continue;
            }
            let (mut most, mut at, mut size) = (most, *start, 0.5);
            for _ in 0..24 {
                for (a, b) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
                    let next = at.moved(skin, a * size, b * size);
                    let c = of(&next, way);
                    if c > most {
                        (most, at) = (c, next);
                    }
                }
                size *= 0.5;
            }
            out.push((if way == 0 { most } else { -most }, at));
        }
    }
    out
}

/// The least radius of the skin's curving, either way
pub(super) fn least_radius(skin: &Skin) -> f64 {
    tightest(&bends(skin))
}

fn tightest(bends: &[(f64, Look)]) -> f64 {
    1.0 / bends.iter().fold(0.0_f64, |m, b| m.law_max(b.0.abs()))
}

#[cfg(test)]
mod tests {
    use super::super::{
        BentLine, BentSectionStack, BentSectionStackData, BentSectionStackError, SectionRow,
        SoftFar,
    };
    use super::{cut, ends, Soft};
    use crate::io::{from_json_string, load_asdf, save_asdf, to_json_string};
    use crate::types::{SdfNode, SdfTree};
    use std::cell::Cell;
    use std::f64::consts::PI;
    use std::thread::LocalKey;

    thread_local! {
        /// Checks of a soft form, and searches for double places, on this thread
        pub(super) static CHECKS: Cell<u32> = const { Cell::new(0) };
        pub(super) static SEARCHES: Cell<u32> = const { Cell::new(0) };
    }

    pub(super) fn count(which: &'static LocalKey<Cell<u32>>) {
        which.with(|n| n.set(n.get() + 1));
    }

    fn since(which: &'static LocalKey<Cell<u32>>, act: impl FnOnce()) -> u32 {
        let before = which.with(Cell::get);
        act();
        which.with(Cell::get) - before
    }

    /// A round column of half width 1 that runs on far enough, and a soft form that fits it
    fn column(soft: Option<SoftFar>) -> BentSectionStackData {
        let row = SectionRow {
            half_width: 1.0,
            front: 1.0,
            back: -1.0,
            middle: 0.0,
        };
        BentSectionStackData {
            rows: vec![row; 5],
            first: -0.5,
            spacing: 0.5,
            exponent: 2.0,
            line: BentLine {
                start: 0.5,
                length: 0.25,
                angle: 0.0,
                ease: 0.0,
                depth: 0.0,
            },
            lowest: 0.0,
            highest: 1.0,
            end_join: 0.125,
            reach: [0.75; 2],
            inward: 0.0,
            rest: [0.125; 2],
            soft,
        }
    }

    const FITS: SoftFar = SoftFar {
        width: 0.02,
        from: 0.08,
        full: 0.24,
        spacing: 0.08,
        radius: 0.5,
    };

    /// One stack in three places of a stored tree is checked once, and nothing is kept for the next document. One
    /// number of one of the three changed by one last place: two checks, for a row, the rest and the radius each
    #[test]
    fn equal_stacks_are_checked_once() {
        let node = |data: BentSectionStackData| SdfNode::bent_section_stack(data).expect("a stack");
        let store = |last: BentSectionStackData| {
            let one = || node(column(Some(FITS)));
            to_json_string(&SdfTree::new(one().union(one()).union(node(last)))).expect("text")
        };
        let checks = |text: &str| {
            since(&CHECKS, || {
                from_json_string(text).expect("a tree");
            })
        };
        let same = store(column(Some(FITS)));
        assert_eq!(checks(&same), 1);
        assert_eq!(
            checks(&same),
            1,
            "a check was kept from the document before"
        );

        let mut row = column(Some(FITS));
        row.rows[2].front = 1.0f32.next_up();
        let mut rest = column(Some(FITS));
        rest.rest[1] = 0.125f32.next_up();
        let radius = column(Some(SoftFar {
            radius: 0.5f32.next_up(),
            ..FITS
        }));
        let mut read = 0;
        for (name, other) in [("row", row), ("rest", rest), ("radius", radius)] {
            assert_eq!(checks(&store(other)), 2, "{name}");
            read += 1;
        }
        assert_eq!(read, 3);

        // in a program: copies of one stack
        let stack = BentSectionStack::from_data(column(Some(FITS))).expect("a stack");
        let copies = since(&CHECKS, || {
            for _ in 0..18 {
                drop(std::hint::black_box(stack.clone()));
            }
        });
        assert_eq!(copies, 0);
    }

    /// The same through the binary form: one check for three equal stacks, two where one number differs
    #[test]
    fn equal_stacks_in_the_binary_form_are_checked_once() {
        let path = std::env::temp_dir().join(format!(
            "equal_stacks_are_checked_once_{}.asdf",
            std::process::id()
        ));
        let mut read = 0;
        for (radius, want) in [(0.5f32, 1), (0.5f32.next_up(), 2)] {
            let node = |radius: f32| {
                SdfNode::bent_section_stack(column(Some(SoftFar { radius, ..FITS })))
                    .expect("a stack")
            };
            let tree = SdfTree::new(node(0.5).union(node(0.5)).union(node(radius)));
            save_asdf(&tree, &path).expect("written");
            let checks = since(&CHECKS, || {
                load_asdf(&path).expect("a tree");
            });
            assert_eq!(checks, want, "{radius}");
            read += 1;
        }
        std::fs::remove_file(&path).expect("removed");
        assert_eq!(read, 2);
    }

    /// Straight past a rim, over the wall, the sum lacks half the skin and lies over `from` sooner than behind a
    /// ball: with the cut of a ball alone the value would step there
    #[test]
    fn no_step_past_a_rim_where_the_sum_takes_over() {
        let stack = BentSectionStack::from_data(column(Some(FITS))).expect("a stack");
        let soft = stack.soft.as_ref().expect("a soft form");
        let step = |soft: &Soft| {
            let past = |d: f64| soft.value(&stack.built.skin, [1.0, 1.75 + d, 0.0], d) - d;
            let (mut last, mut most, mut largest) = (past(0.01), 0.0f64, 0.0f64);
            for i in 1..1_100 {
                let now = past(0.01 + 1e-4 * f64::from(i));
                most = most.max((now - last).abs());
                largest = largest.max(now);
                last = now;
            }
            (most, largest)
        };
        let (most, largest) = step(soft);
        assert!(largest > 0.02, "the sum adds {largest} only");
        assert!(most < 5e-4, "a step of {most}");
        let mut wrong = Soft::clone(soft);
        wrong.cut = cut(0.02, 0.08, 0.5).expect("a cut");
        assert!(wrong.cut > 3.0 * soft.cut, "{} and {}", wrong.cut, soft.cut);
        let (most, _) = step(&wrong);
        assert!(most > 2e-3, "the cut of a ball leaves {most} only");
    }

    /// A radius the curving doesn't allow is refused before the search for double places begins
    #[test]
    fn the_curving_refuses_before_the_long_search() {
        let with = |radius: f32| {
            let mut said = None;
            let n = since(&SEARCHES, || {
                said = Some(
                    BentSectionStack::from_data(column(Some(SoftFar { radius, ..FITS })))
                        .map(|_| "accepted"),
                );
            });
            (n, said.expect("an answer"))
        };
        let (n, said) = with(1.01);
        assert!(
            matches!(said, Err(BentSectionStackError::Curving { .. })),
            "{said:?}"
        );
        assert_eq!(n, 0);
        let (n, said) = with(0.5);
        assert_eq!(said, Ok("accepted"));
        assert_eq!(n, 1);
    }

    /// Unlike sections with a waist, front and back of their own, exponent 2.25, bent by 0.9 with soft ends
    #[allow(
        clippy::disallowed_methods,
        clippy::cast_possible_truncation,
        reason = "numbers of a test body"
    )]
    fn waisted() -> BentSectionStack {
        let row = |i: u8| {
            let y = -0.5 + 0.5 * f64::from(i);
            let w = 1.1 - 0.35 * (-(y - 2.4).powi(2)).exp();
            let m = 0.1 * (0.8 * y).sin();
            SectionRow {
                half_width: w as f32,
                front: (m + 0.75 * w + 0.05) as f32,
                back: (m - 0.65 * w) as f32,
                middle: m as f32,
            }
        };
        BentSectionStack::from_data(BentSectionStackData {
            rows: (0..13).map(row).collect(),
            first: -0.5,
            spacing: 0.5,
            exponent: 2.25,
            line: BentLine {
                start: 3.5,
                length: 1.5,
                angle: 0.9,
                ease: 0.1,
                depth: 0.0,
            },
            lowest: 0.0,
            highest: 5.0,
            end_join: 0.6,
            reach: [1.6; 2],
            inward: 0.0,
            rest: [0.1; 2],
            soft: Some(SoftFar {
                radius: 0.373,
                ..FITS
            }),
        })
        .expect("a stack")
    }

    /// One step of the net goes at most `spacing` along the skin, also where a step of height alone would go further
    #[test]
    fn the_net_is_even_along_the_skin() {
        let stack = waisted();
        let (soft, skin) = (stack.soft.as_ref().expect("a soft form"), &stack.built.skin);
        let low = ends(skin).0;
        // the places the sum is taken over, one row for each height, once round
        let net: Vec<Vec<[f64; 3]>> = (0..soft.steps)
            .map(|i| {
                let h = low + (i as f64 + 0.5) * soft.step;
                let level = skin.level(&skin.pieces[skin.piece_at(h)], h);
                let at = |(half, u): &(usize, [f64; 4]), side: f64| {
                    let s = skin.spot(&level, *half, *u).at;
                    [side * s[0], s[1], s[2]]
                };
                let right = soft.ring.iter().map(|r| at(r, 1.0));
                right
                    .chain(soft.ring.iter().rev().map(|r| at(r, -1.0)))
                    .collect()
            })
            .collect();
        assert!(net.len() > 10 && net[0].len() > 10, "an empty net");
        let apart = |a: [f64; 3], b: [f64; 3]| {
            let [x, y, z] = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
            (x * x + y * y + z * z).sqrt()
        };
        let mut longest = 0.0f64;
        for i in 0..net.len() {
            for j in 0..net[i].len() {
                longest = longest.max(apart(net[i][j], net[i][(j + 1) % net[i].len()]));
                if i + 1 < net.len() {
                    longest = longest.max(apart(net[i][j], net[i + 1][j]));
                }
            }
        }
        let spacing = f64::from(FITS.spacing);
        assert!(longest <= spacing * (1.0 + 1e-6), "a step of {longest}");
        assert!(longest > 0.3 * spacing, "far too dense: {longest}");
    }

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
        BentSectionStack::from_data(BentSectionStackData {
            rows: (0..23).map(row).collect(),
            first: -0.1,
            spacing: 0.1,
            exponent: 2.0,
            line,
            lowest: 0.0,
            highest: 2.0,
            end_join: 0.1,
            reach: [0.5; 2],
            inward: 0.0,
            rest: [0.0; 2],
            soft: None,
        })
        .expect("a stack")
    }

    /// A form this tip allows, and one whose change-over is so short that a step at the cut can be seen. The node
    /// refuses the second; the law alone is read with its numbers
    const TIP_FITS: SoftFar = SoftFar {
        width: 0.01,
        from: 0.05,
        full: 0.13,
        spacing: 0.04,
        radius: 0.199,
    };
    const TIP_TIGHT: SoftFar = SoftFar {
        width: 0.02,
        from: 0.1,
        full: 0.11,
        ..TIP_FITS
    };

    /// Half the width at the tip: a spline of a parabola's values lies `spacing² · curving / 8` off it
    const TIP: f64 = 1.0 - 0.01 * 5.0 / 8.0;

    /// The largest step of `value − distance` straight out from the tip, over `steps` equal strides
    fn largest_step(stack: &BentSectionStack, soft: &Soft, steps: u32) -> f64 {
        let past = |d: f64| soft.value(&stack.built.skin, [TIP + d, 1.0, 0.0], d) - d;
        let (mut last, mut most) = (past(0.08), 0.0f64);
        for i in 1..=steps {
            let now = past(0.08 + 0.025 * f64::from(i) / f64::from(steps));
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
        let refused = bumped().soften_far(TIP_TIGHT).map(|_| "accepted");
        assert_eq!(refused, Err(BentSectionStackError::SoftStart { from: 0.1 }));
        let stack = bumped().soften_far(TIP_FITS).expect("a soft form");
        let mut right = Soft::clone(stack.soft.as_ref().expect("a soft form"));
        assert!((right.found - 0.2).abs() < 1e-3, "{}", right.found);
        (right.width, right.from, right.full) = (0.02, 0.1, 0.11);
        right.cut = cut(right.width, right.from, right.radius).expect("a cut");
        let step = largest_step(&stack, &right, 1000);
        assert!(step < STEP, "a step of {step}");
        let mut wrong = right;
        wrong.radius = 1.1;
        wrong.cut = cut(wrong.width, wrong.from, wrong.radius).expect("a cut");
        assert!(wrong.cut < 0.098, "{}", wrong.cut);
        let step = largest_step(&stack, &wrong, 1000);
        assert!(step > STEP, "a radius too large leaves {step} only");
        // between the cut and `from` the distance alone isn't the value
        let d = 0.0995;
        let past = wrong.value(&stack.built.skin, [TIP + d, 1.0, 0.0], d) - d;
        assert!(past > 1e-3, "the law is left out before the start: {past}");
    }
}
