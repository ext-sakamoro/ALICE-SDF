//! Smooth union whose width fades with the place, with an optional swell beside the crease.
//!
//! ```text
//! k = width · F(p) + extra
//! v = min(a, b) − D(|a − b|, k) − height · 16 u²(1 − u)² · F1 · F2 · …,   u = min(|a − b| / reach, 1)
//! ```
//!
//! `D` is the deficit of the quartic or the cubic [`SmoothKernel`], `F` a [`Fade`]. The swell is 0 on
//! the crease (`a = b`) and beyond `reach`, largest halfway; a fade of the value reads `min(a, b)`.
//! A width below `2⁻¹²⁶` is no blend.
//!
//! # A least width
//!
//! With a [`LeastWidth`] the width is the cubic soft larger of the fading one and `least`:
//!
//! ```text
//! k' = max(k, least) + turn · max(1 − |k − least| / turn, 0)³ / 6
//! ```
//!
//! The join then has no end. Far from the place it goes on with the width `least`, or
//! `least + turn (1 − least/turn)³ / 6` where `turn` is above `least`. Two children nearer to each other than
//! the width swell towards each other there; they grow together only under a third of it (cubic) or three
//! eighths (quartic). With `turn = 0` the width takes
//! over in one jump of its rate, which leaves a corner in the skin.
//!
//! # An added length
//!
//! `extra` is added to the fading width, so that the join never closes: two flat sides whose normals differ
//! by `θ` then meet in a crease of radius `extra cos(θ/2) / (2 sin(θ/2))²` (cubic) where the fade is at its end. A
//! least width acts on the sum, `k'` of `width · F(p) + extra`, and keeps the last word.
//!
//! # A round bottom
//!
//! Where the width closes while the two sides still cross, the skin keeps a corner. A [`RoundBottom`] puts a circle
//! in its place, the one of `radius` that touches both sides of a gap of the half angle `half_angle`. With `R`, `A`,
//! `Q = |a − b| / 2` and the join's width `W` after fade, added length and least width:
//!
//! ```text
//! w0 = 4 R cos²A / sinA,   u = min(W / w0, 1),   f = 1 − u³ (10 − 15 u + 6 u²)
//! v  = min(a, b) − (1 − f) D(2Q, W) − f (g(Q) − Q)       the swell, where there is one, comes off after that
//! g  = R − sinA √(R² − Q²/cos²A) + o    up to Q1 = 0.9 R cos²A; from there its curvature falls in a straight line to 0
//! ```
//!
//! - At the stated half angle the bottom's radius is `R / (1 + u² (1 − u)(10 − 15 u + 6 u²))`: `R` where the width is
//!   0, tighter in between, 0.67 `R` at the least
//! - **The radius belongs to the stated half angle.** Sides that meet at another one, `B`, have
//!   `R (cos²A / sinA)(sinB / cos²B)` at the width 0: tighter in a narrower gap. In a wider one the circle's end can
//!   be the tighter place. Nowhere is there a corner
//! - Where the width changes across the crease, by `|∇W|` there, the bottom is tighter by up to about
//!   `0.24 (|∇W| / cosA)²` of its radius
//! - **It isn't bound to the fade's place.** Far from it the width is 0, and there the circle works wherever the two
//!   children are equally far
//! - A width of `w0` or more leaves the join as it is without this part
//!
//! # Slope
//!
//! For children of slope `La` and `Lb`, with `c = 3/16` (quartic) or `1/6` (cubic):
//! `max(La, Lb) + c · width · f + |height| (3.0793 (La + Lb) / reach + f1 + f2 + …)`, `f` being the slope of
//! each fade. [`crate::interval::eval_lipschitz`] reports it. The value is not divided by it.
//! A least width adds nothing: `k'` changes by 0 to 1 times what `k` does. An added length has no slope.
//! With a round bottom `c = 1/6 + 5/16`: its weight changes by at most `15/8` in `w0`, between two depths that
//! differ by at most `w0/6`.
//!
//! Author: Moroya Sakamoto

use alice_det_math::{sin_cos64, sqrt64};
use glam::Vec3;
use serde::{Deserialize, Serialize};

use super::fade::{product, product_over, product_slope, Fade, FadeError, FadeLaw};
use super::smooth_blend::SmoothKernel;
use crate::compiled::real::LawMinMax;
use crate::interval::{next_up, Interval, Vec3Interval};

/// The largest slope of `16 u²(1 − u)²`: `32/(6√3) = 3.07920…`, rounded up
const HUMP_SLOPE: f64 = 3.0793;

/// The flesh pushed out beside the crease of a [`JoinAround`]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Swell {
    /// How far the skin is pushed out at most (0: no swell)
    pub height: f32,
    /// The difference of the two values at which the swell ends, > 0
    pub reach: f32,
    /// Where it acts; they are multiplied
    pub fades: Vec<Fade>,
}

/// The width a fading join does not fall under
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LeastWidth {
    /// The least width, > 0
    pub least: f32,
    /// The difference of the two widths within which one takes over from the other, >= 0 (0: at once)
    pub turn: f32,
}

impl LeastWidth {
    fn held(self) -> bool {
        let finite = self.least.is_finite() && self.turn.is_finite();
        finite && self.least > 0.0 && (self.turn == 0.0 || self.turn >= f32::MIN_POSITIVE)
    }

    /// The soft larger of `k` and the least width; it never falls when `k` grows
    #[inline]
    fn over(self, k: f32) -> f32 {
        let most = k.law_max(self.least);
        let apart = (k - self.least).abs();
        if apart < self.turn {
            let h = 1.0 - apart / self.turn;
            most + self.turn * (h * h * h) * (1.0 / 6.0)
        } else {
            most
        }
    }
}

/// A round bottom where the width of a [`JoinAround`] closes and the two sides still cross
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoundBottom {
    /// The bottom's radius between two sides at `half_angle` where the width is 0, > 0
    pub radius: f32,
    /// Half the angle of the gap the radius is stated for, in radians, between 0 and a quarter turn
    pub half_angle: f32,
}

/// A [`RoundBottom`] with its numbers worked out, all in `Q = |a − b| / 2`
#[derive(Debug, Clone, Copy, PartialEq)]
struct Arc {
    radius: f32,
    sin: f32,
    /// `1 / (R cosA)`
    inv: f32,
    /// The circle counts up to here
    circle: f32,
    /// From here on the smaller of the two values counts alone
    end: f32,
    /// What is added to the circle so that the run meets `Q`
    add: f32,
    /// A sixth of the circle's curvature at its end over the run's length
    run: f32,
    /// The width from which the join goes without the circle
    full: f32,
    /// `1 / full`
    inv_full: f32,
}

impl Arc {
    fn new(r: RoundBottom) -> Option<Self> {
        let (radius, half) = (f64::from(r.radius), f64::from(r.half_angle));
        if !(r.radius.is_normal()
            && radius > 0.0
            && half > 0.0
            && half < std::f64::consts::FRAC_PI_2)
        {
            return None;
        }
        let (sin, cos) = sin_cos64(half);
        let square = cos * cos;
        let circle = 0.9 * radius * square;
        // the circle's root at its end, over R: 1 − 0.81 cos²A
        let root = sqrt64(1.0 - 0.81 * square);
        let slope = 0.9 * sin / root;
        let bend = sin / (square * radius * root * root * root);
        let length = 2.0 * (1.0 - slope) / bend;
        let end = circle + length;
        let add = end - radius * (1.0 - sin * root) - length * (slope + bend * length / 3.0);
        let full = 4.0 * radius * square / sin;
        let law = Self {
            radius: r.radius,
            sin: sin as f32,
            inv: (1.0 / (radius * cos)) as f32,
            circle: circle as f32,
            end: end as f32,
            add: add as f32,
            run: (bend / (6.0 * length)) as f32,
            full: full as f32,
            inv_full: (1.0 / full) as f32,
        };
        let held = [
            law.sin,
            law.inv,
            law.circle,
            law.end,
            law.add,
            law.run,
            law.full,
            law.inv_full,
        ];
        held.iter()
            .all(|v| v.is_normal() && *v > 0.0)
            .then_some(law)
    }

    /// `g(Q) − Q`, never below 0 and never rising, for `x = |a − b|`
    #[inline]
    fn depth(&self, x: f32) -> f32 {
        let q = 0.5 * x;
        if q <= self.circle {
            let t = q * self.inv;
            self.radius * (1.0 - self.sin * (1.0 - t * t).sqrt()) + self.add - q
        } else if q < self.end {
            let left = self.end - q;
            self.run * left * left * left
        } else {
            0.0
        }
    }

    /// The circle's share `f` at the width `k`, from 1 at the width 0 to 0 at `full`
    #[inline]
    fn share(&self, k: f32) -> f32 {
        let u = k * self.inv_full;
        let h = (1.0 - u).law_max(0.0);
        h * h * h * (1.0 + u * (3.0 + 6.0 * u))
    }

    /// From which `|a − b|` on neither the circle nor a join of the width `k` acts
    #[inline]
    fn reach(&self, k: f32) -> f32 {
        k.law_max(2.0 * self.end)
    }
}

/// The parameters of a [`JoinAround`], and its stored form: checked again on load
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JoinAroundData {
    /// The width where the fade is 1, >= 0
    pub width: f32,
    /// A length added to the width after its fade, >= 0 (0: the join closes where the fade ends)
    #[serde(default)]
    pub extra: f32,
    /// The kernel: quartic or cubic
    pub kernel: SmoothKernel,
    /// How the width fades with the place
    pub fade: Fade,
    /// The width it does not fall under; none: it falls to 0 with the fade
    pub least: Option<LeastWidth>,
    /// The round bottom where the width closes; none: two sides that cross there keep their corner. Cubic kernel only
    #[serde(default)]
    pub round: Option<RoundBottom>,
    /// The swell beside the crease
    pub swell: Option<Swell>,
}

/// Why a join was refused
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinAroundError {
    /// The width is negative or not finite
    Width,
    /// The length added to the width is not finite, below 0 or too small to be a normal number, or the sum of
    /// the two is not finite
    Added,
    /// The least width is not above 0, its turn is below 0, or the widest join they give is not finite
    LeastWidth,
    /// The kernel is neither quartic nor cubic: no slope bound is derived for it
    Kernel,
    /// The round bottom's radius is no normal number above 0, its half angle is not between 0 and a quarter turn, a
    /// number worked out from the two is out of range, or the kernel is not the cubic
    Round,
    /// The swell's height is not finite, or its reach is not above 0
    Swell,
    /// The width's fade reads the value, which is not known before the join
    WidthReadsValue,
    /// A fade was refused
    Fade(FadeError),
}

impl std::fmt::Display for JoinAroundError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Width => f.write_str("join around: the width must be finite and at least 0"),
            Self::Added => f.write_str("join around: the length added to the width must be 0 or a normal number above it, and the sum finite"),
            Self::LeastWidth => {
                f.write_str("join around: the least width must be above 0, its turn at least 0 and their sum finite")
            }
            Self::Kernel => f.write_str("join around: the kernel must be quartic or cubic"),
            Self::Round => f.write_str("join around: the round bottom needs a radius above 0, a half angle between 0 and a quarter turn, and the cubic kernel"),
            Self::Swell => {
                f.write_str("join around: the swell needs a finite height and a reach above 0")
            }
            Self::WidthReadsValue => {
                f.write_str("join around: the width's fade must read the place, not the value")
            }
            Self::Fade(e) => write!(f, "join around: {e}"),
        }
    }
}

impl std::error::Error for JoinAroundError {}

impl From<FadeError> for JoinAroundError {
    fn from(e: FadeError) -> Self {
        Self::Fade(e)
    }
}

/// A smooth union around a place: the law of `SdfNode::JoinAround`
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(into = "JoinAroundData")]
pub struct JoinAround {
    data: JoinAroundData,
    fade: FadeLaw,
    /// Kept apart, so that the node without one stays small
    round: Option<Box<Arc>>,
    /// `1 / reach` and the swell's fades
    swell: Option<(f32, Vec<FadeLaw>)>,
}

/// The reader of a stored join: it reads [`JoinAroundData`] and checks it again
///
/// # Errors
///
/// The data does not parse, or [`JoinAround::new`] refuses it
#[allow(
    clippy::disallowed_methods,
    reason = "stored form other-type: the join is read as a field of an SdfNode, whose stored tree goes through the tree loader's identifier check; this reads JoinAroundData and checks it again"
)]
// ALLOW-UNWIRED: called by the derived Deserialize of SdfNode through #[serde(deserialize_with)] on the JoinAround variant's join field (src/types/mod.rs), a string the guard does not read
pub fn deserialize_join<'de, D: serde::Deserializer<'de>>(de: D) -> Result<JoinAround, D::Error> {
    JoinAround::new(JoinAroundData::deserialize(de)?).map_err(serde::de::Error::custom)
}

impl From<JoinAround> for JoinAroundData {
    fn from(j: JoinAround) -> Self {
        j.data
    }
}

/// `16 u²(1 − u)²`
#[inline(always)]
fn hump(u: f32) -> f32 {
    let w = 1.0 - u;
    16.0 * u * u * w * w
}

impl JoinAround {
    /// Checks the parameters
    ///
    /// # Errors
    ///
    /// [`JoinAroundError`], naming what is out of range
    pub fn new(data: JoinAroundData) -> Result<Self, JoinAroundError> {
        use JoinAroundError as E;
        if !data.width.is_finite() || data.width < 0.0 {
            return Err(E::Width);
        }
        let normal = data.extra == 0.0 || data.extra >= f32::MIN_POSITIVE;
        if !(normal && (data.width + data.extra).is_finite()) {
            return Err(E::Added);
        }
        if !matches!(data.kernel, SmoothKernel::Quartic | SmoothKernel::Cubic) {
            return Err(E::Kernel);
        }
        if data.least.is_some_and(|l| !l.held()) {
            return Err(E::LeastWidth);
        }
        let round = match data.round {
            None => None,
            Some(r) if data.kernel == SmoothKernel::Cubic => {
                Some(Box::new(Arc::new(r).ok_or(E::Round)?))
            }
            Some(_) => return Err(E::Round),
        };
        let fade = FadeLaw::new(data.fade)?;
        if fade.reads_value() {
            return Err(E::WidthReadsValue);
        }
        let swell = match &data.swell {
            None => None,
            Some(s) => {
                let inv = 1.0 / s.reach;
                let held = s.height.is_finite() && s.reach > 0.0 && inv.is_finite() && inv > 0.0;
                if !held {
                    return Err(E::Swell);
                }
                let fades = FadeLaw::list(&s.fades)?;
                (s.height != 0.0).then_some((inv, fades))
            }
        };
        let law = Self {
            data,
            fade,
            round,
            swell,
        };
        if !law.width(law.data.width + law.data.extra).is_finite() {
            return Err(E::LeastWidth);
        }
        Ok(law)
    }

    /// The parameters it was made from
    #[must_use]
    pub const fn data(&self) -> &JoinAroundData {
        &self.data
    }

    fn height(&self) -> f32 {
        self.data.swell.as_ref().map_or(0.0, |s| s.height)
    }

    /// The width of the join where the fading one, with the added length, is `k`: the least width comes last
    #[inline]
    fn width(&self, k: f32) -> f32 {
        self.data.least.map_or(k, |l| l.over(k))
    }

    /// How far below the smaller of the two values the join can lie, rounded up
    pub(crate) fn deepest(&self) -> f32 {
        let widest = self.width(self.data.width + self.data.extra) * 1.000_001;
        let blend = widest * self.data.kernel.max_deficit_per_width();
        // where the width is under the circle's own, 0 included, the circle can lie deeper
        let blend = blend.law_max(
            self.round
                .as_ref()
                .map_or(0.0, |r| r.depth(0.0) * 1.000_001),
        );
        next_up(blend + self.height().law_max(0.0) * 1.000_001)
    }

    /// The join of the children's values `a` and `b` at `p`
    #[inline]
    #[must_use]
    pub fn blend(&self, a: f32, b: f32, p: Vec3) -> f32 {
        let near = a.law_min(b);
        let x = (a - b).abs();
        let k = self.width(self.data.width * self.fade.at(p, near) + self.data.extra);
        let joined = match &self.round {
            Some(r) if k < r.full => {
                if x < r.reach(k) {
                    let cubic = if k >= f32::MIN_POSITIVE && x < k {
                        self.data.kernel.deficit_r(x, k)
                    } else {
                        0.0
                    };
                    let share = r.share(k);
                    near - ((1.0 - share) * cubic + share * r.depth(x))
                } else {
                    near
                }
            }
            _ => {
                if k >= f32::MIN_POSITIVE && x < k {
                    near - self.data.kernel.deficit_r(x, k)
                } else {
                    near
                }
            }
        };
        match &self.swell {
            None => joined,
            Some((inv, fades)) => {
                let u = (x * *inv).law_min(1.0);
                joined - hump(u) * product(fades, p, near) * self.height()
            }
        }
    }

    /// The range of [`Self::blend`] over a box, from the children's ranges there
    pub(crate) fn over(&self, a: Interval, b: Interval, bounds: Vec3Interval) -> Interval {
        let near = a.min(b);
        let mut k = self.fade.over(bounds, near) * self.data.width;
        if self.data.extra > 0.0 {
            k = k + Interval::point(self.data.extra);
        }
        // the width never falls when the fading one grows; its few operations round
        let widest = match self.data.least {
            None => k.hi,
            Some(l) => l.over(k.hi) * 1.000_001,
        };
        let deepest = Interval::point(widest) * self.data.kernel.max_deficit_per_width();
        // the value lies between the cubic's and the circle's, each by itself: it doesn't fall steadily with the width.
        // The circle's depth never rises with the difference; its few operations round by parts of the radius and of
        // where it ends, which grows as the gap narrows
        let round = self.round.as_ref().map_or(0.0, |r| {
            r.depth((a - b).abs().lo) + 1e-6 * (r.radius + r.end)
        });
        let deepest = deepest.hi.law_max(round);
        let joined = Interval::new(next_down_by(near.lo, deepest), near.hi);
        match &self.swell {
            None => joined,
            Some((inv, fades)) => {
                let u = ((a - b).abs() * *inv).clamp(0.0, 1.0);
                let top = if u.lo <= 0.5 && u.hi >= 0.5 {
                    1.0
                } else {
                    hump(u.lo).law_max(hump(u.hi))
                };
                let least = hump(u.lo).law_min(hump(u.hi));
                // the hump rises and falls, each of its four products rounds once
                let rise = Interval::new(least * 0.999_999, top * 1.000_001);
                joined - rise * product_over(fades, bounds, near) * self.height()
            }
        }
    }

    /// `(sum, most, add)`: the slope is at most `sum · (La + Lb) + most · max(La, Lb) + add`
    pub(crate) fn slope_law(&self) -> (f32, f32, f32) {
        let per_width = if self.round.is_some() {
            1.0 / 6.0 + 5.0 / 16.0
        } else if matches!(self.data.kernel, SmoothKernel::Cubic) {
            1.0 / 6.0
        } else {
            3.0 / 16.0
        };
        let of_width = per_width * f64::from(self.data.width) * self.fade.slope();
        let up = |v: f64| if v > 0.0 { next_up(v as f32) } else { 0.0 };
        match &self.swell {
            None => (0.0, 1.0, up(of_width)),
            Some((inv, fades)) => {
                let height = f64::from(self.height()).abs();
                let (place, value) = product_slope(fades);
                (
                    up(height * HUMP_SLOPE * f64::from(*inv)),
                    up(1.0 + height * value),
                    up(of_width + height * place),
                )
            }
        }
    }
}

/// `v − by`, rounded down
fn next_down_by(v: f32, by: f32) -> f32 {
    crate::interval::next_down(v - by)
}
