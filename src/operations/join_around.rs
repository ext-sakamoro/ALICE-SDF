//! Smooth union whose width fades with the place, with an optional swell beside the crease.
//!
//! ```text
//! k = width · F(p)
//! v = min(a, b) − D(|a − b|, k) − height · 16 u²(1 − u)² · F1 · F2 · …,   u = min(|a − b| / reach, 1)
//! ```
//!
//! `D` is the deficit of the quartic or the cubic [`SmoothKernel`], `F` a [`Fade`]. The swell is 0 on
//! the crease (`a = b`) and beyond `reach`, largest halfway; a fade of the value reads `min(a, b)`.
//! A width below `2⁻¹²⁶` is no blend.
//!
//! # Slope
//!
//! For children of slope `La` and `Lb`, with `c = 3/16` (quartic) or `1/6` (cubic):
//! `max(La, Lb) + c · width · f + |height| (3.0793 (La + Lb) / reach + f1 + f2 + …)`, `f` being the slope of
//! each fade. [`crate::interval::eval_lipschitz`] reports it. The value is not divided by it.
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

/// The parameters of a [`JoinAround`], and its stored form: checked again on load
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JoinAroundData {
    /// The width where the fade is 1, >= 0
    pub width: f32,
    /// The kernel: quartic or cubic
    pub kernel: SmoothKernel,
    /// How the width fades with the place
    pub fade: Fade,
    /// The swell beside the crease
    pub swell: Option<Swell>,
}

/// Why a join was refused
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinAroundError {
    /// The width is negative or not finite
    Width,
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
pub(crate) fn deserialize_join<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> Result<JoinAround, D::Error> {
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
        if !matches!(data.kernel, SmoothKernel::Quartic | SmoothKernel::Cubic) {
            return Err(E::Kernel);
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
        Ok(Self { data, fade, swell })
    }

    /// The parameters it was made from
    #[must_use]
    pub const fn data(&self) -> &JoinAroundData {
        &self.data
    }

    fn height(&self) -> f32 {
        self.data.swell.as_ref().map_or(0.0, |s| s.height)
    }

    /// How far below the smaller of the two values the join can lie, rounded up
    pub(crate) fn deepest(&self) -> f32 {
        let blend = self.data.width * self.data.kernel.max_deficit_per_width();
        next_up(blend + self.height().law_max(0.0) * 1.000_001)
    }

    /// The join of the children's values `a` and `b` at `p`
    #[inline]
    #[must_use]
    pub fn blend(&self, a: f32, b: f32, p: Vec3) -> f32 {
        let near = a.law_min(b);
        let x = (a - b).abs();
        let k = self.data.width * self.fade.at(p, near);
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
        let k = self.fade.over(bounds, near) * self.data.width;
        let deepest = k * self.data.kernel.max_deficit_per_width();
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
