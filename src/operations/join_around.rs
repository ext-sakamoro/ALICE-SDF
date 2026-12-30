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
//! # Slope
//!
//! For children of slope `La` and `Lb`, with `c = 3/16` (quartic) or `1/6` (cubic):
//! `max(La, Lb) + c · width · f + |height| (3.0793 (La + Lb) / reach + f1 + f2 + …)`, `f` being the slope of
//! each fade. [`crate::interval::eval_lipschitz`] reports it. The value is not divided by it.
//! A least width adds nothing: `k'` changes by 0 to 1 times what `k` does. An added length has no slope.
//!
//! Author: Moroya Sakamoto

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
        let law = Self { data, fade, swell };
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
        next_up(blend + self.height().law_max(0.0) * 1.000_001)
    }

    /// The join of the children's values `a` and `b` at `p`
    #[inline]
    #[must_use]
    pub fn blend(&self, a: f32, b: f32, p: Vec3) -> f32 {
        let near = a.law_min(b);
        let x = (a - b).abs();
        let k = self.width(self.data.width * self.fade.at(p, near) + self.data.extra);
        let joined = if k >= f32::MIN_POSITIVE && x < k {
            near - self.data.kernel.deficit_r(x, k)
        } else {
            near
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
        let joined = Interval::new(next_down_by(near.lo, deepest.hi), near.hi);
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
        let per_width = if matches!(self.data.kernel, SmoothKernel::Cubic) {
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
