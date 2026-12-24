//! Smooth union whose width runs along a direction.
//!
//! A ramp is a linear form `r(p) = g·p + e`, 0 where it starts and 1 where it ends, and
//! `S(t) = t²(3 − 2t)` with `t` cut to `[0, 1]`. With three ramps and `Δ = k1 − k0`:
//!
//! ```text
//! m = S(r_place(p))       where the added width acts
//! n = S(r_back(p))        where it is cut back again
//! f = S(1 − r_fade(p))    how much of the sink is left, 1 at the fade's start
//! k = k0 + Δ (1 − cut·n) m
//! s = share (k − k0) f
//! v = min(a, b + s) − D(|a − b − s|, k)
//! D(x, k) = k q³ (4 − q) / 16,  q = 1 − x/k     where k ≥ 2⁻¹²⁶ and x < k, else 0
//! ```
//!
//! `D` is the quartic kernel of [`crate::operations::SmoothKernel`]. `b + s` moves the second child
//! inward by `s`. Where `s` is 0 the second child is used as it is, not added to 0, which would turn
//! `−0` into `+0`: outside the place ramp the value has the bits of `SmoothBlend` with `k0`, except
//! at `|a − b| = k0`, where `SmoothBlend` may subtract a trace: its `x (1/k)` can be one rounding
//! below 1, so `q ≤ 2⁻²⁴` and the trace is at most `k0 · 2⁻⁷⁴`. This law gives `min` there.
//!
//! Below `2⁻¹²⁶` the reciprocal `1/k` can be infinite, so a width under it is no blend.
//!
//! # Slope
//!
//! For children of slope `La` and `Lb`, with `K = 1.5 Δ (|g_place| + cut·|g_back|)` the largest slope
//! of `k`, the slope of the value is at most
//! `max(La + (3/16) K, Lb + max(share, 3/16) K + 1.5 share Δ |g_fade|)`.
//! [`crate::interval::eval_lipschitz`] reports it. The value is not divided by it.
//!
//! # Range
//!
//! Widths go up to [`MOST_WIDTH`], a ramp's `|g|` (1 / its length) from [`LEAST_RAMP`] to
//! [`MOST_RAMP`] and its `|e|` up to [`MOST_RAMP`]; [`SmoothUnionRamp::new`], through which a stored
//! node is read too, refuses anything else by name.
//!
//! Author: Moroya Sakamoto

use alice_det_math::sqrt64;
use glam::Vec3;
use serde::{Deserialize, Serialize};

use super::smooth_blend::SmoothKernel;
use crate::compiled::real::LawMinMax;
use crate::interval::{next_up, Interval, Vec3Interval};

/// The largest width [`SmoothUnionRamp::new`] accepts
pub const MOST_WIDTH: f32 = 1e30;

/// The largest `|g|` and `|e|` of a ramp [`SmoothUnionRamp::new`] accepts
pub const MOST_RAMP: f32 = 1e15;

/// The smallest `|g|` of a ramp [`SmoothUnionRamp::new`] accepts
pub const LEAST_RAMP: f32 = 1e-30;

/// The slope of `S` at its middle, its largest
const STEP_SLOPE: f64 = 1.5;

/// `D(0, k) / k`, also the largest `∂D/∂k`
const DEEPEST: f64 = 3.0 / 16.0;

/// A ramp along a direction: 0 up to `from`, 1 beyond `to`, smooth between them
///
/// `from` and `to` are lengths from `point` along `direction` after it is made a unit vector
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RampSpan {
    /// The point the lengths are measured from
    pub point: Vec3,
    /// The direction the ramp rises in; need not be a unit vector
    pub direction: Vec3,
    /// Where the ramp starts
    pub from: f32,
    /// Where the ramp ends, beyond `from`
    pub to: f32,
}

/// The parameters of a [`SmoothUnionRamp`], and its stored form: checked again on load
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SmoothUnionRampData {
    /// Blend width before the place ramp, >= 0
    pub k0: f32,
    /// Blend width beyond the place ramp, >= `k0` and at most [`MOST_WIDTH`]
    pub k1: f32,
    /// The part of the added width the second child is moved inward by, 0 to 1
    pub share: f32,
    /// The part of the added width taken away beyond the back ramp, 0 to 1
    pub cut: f32,
    /// Where the added width acts
    pub place: RampSpan,
    /// Where the added width is cut back
    pub back: RampSpan,
    /// Where the inward move fades out
    pub fade: RampSpan,
}

/// Why a smooth union ramp was refused
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmoothUnionRampError {
    /// A width is negative or not finite, or `k1` is below `k0`
    Width,
    /// The share is outside 0 to 1
    Share,
    /// The cut is outside 0 to 1
    Cut,
    /// A ramp's direction is zero or not finite, or it does not end beyond its start
    Ramp,
    /// A width is above [`MOST_WIDTH`], or a ramp is too short, too long or too far away
    Range,
}

impl std::fmt::Display for SmoothUnionRampError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Width => "smooth union ramp: the widths must be finite with 0 <= k0 <= k1",
            Self::Share => "smooth union ramp: the share must be from 0 to 1",
            Self::Cut => "smooth union ramp: the cut must be from 0 to 1",
            Self::Ramp => {
                "smooth union ramp: a direction must be finite and not zero, and from < to"
            }
            Self::Range => {
                "smooth union ramp: a width must be at most 1e30, a ramp from 1e-15 to 1e30 long and its start within 1e15 lengths of 0"
            }
        })
    }
}

impl std::error::Error for SmoothUnionRampError {}

/// `r(p) = g·p + e`, computed in f64 from a [`RampSpan`] and rounded once
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Ramp {
    pub(crate) g: Vec3,
    pub(crate) e: f32,
}

impl Ramp {
    fn new(span: &RampSpan) -> Result<Self, SmoothUnionRampError> {
        let d = span.direction.as_dvec3();
        let size = sqrt64(d.dot(d));
        // written so that a value that is not a number fails
        let rises = size.is_finite() && size > 0.0 && span.from < span.to;
        if !rises {
            return Err(SmoothUnionRampError::Ramp);
        }
        let length = f64::from(span.to) - f64::from(span.from);
        let unit = d / size;
        let slope = 1.0 / length;
        let e = -(unit.dot(span.point.as_dvec3()) + f64::from(span.from)) / length;
        let most = f64::from(MOST_RAMP);
        let held = (f64::from(LEAST_RAMP)..=most).contains(&slope) && e.abs() <= most;
        if !held {
            return Err(SmoothUnionRampError::Range);
        }
        Ok(Self {
            g: (unit * slope).as_vec3(),
            e: e as f32,
        })
    }

    #[inline(always)]
    fn at(&self, p: Vec3) -> f32 {
        self.g.x * p.x + self.g.y * p.y + self.g.z * p.z + self.e
    }

    /// `|g|`
    fn slope(&self) -> f64 {
        let g = self.g.as_dvec3();
        sqrt64(g.dot(g))
    }

    fn over(&self, bounds: Vec3Interval) -> Interval {
        bounds.x * self.g.x + bounds.y * self.g.y + bounds.z * self.g.z + Interval::point(self.e)
    }
}

/// `S(t) = t²(3 − 2t)`, `t` cut to `[0, 1]`
#[inline(always)]
fn step(t: f32) -> f32 {
    let t = t.law_max(0.0).law_min(1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `S'(t) = 6t(1 − t)`, 0 outside `[0, 1]`
#[inline(always)]
fn step_slope(t: f32) -> f32 {
    let t = t.law_max(0.0).law_min(1.0);
    6.0 * t * (1.0 - t)
}

/// [`step`] over an interval: `S` never falls, so its ends give the range
fn step_over(t: Interval) -> Interval {
    let t = t.clamp(0.0, 1.0);
    let at = |t: f32| {
        let t = Interval::point(t);
        t * t * (Interval::point(3.0) - t * 2.0)
    };
    at(t.lo).hull(at(t.hi)).clamp(0.0, 1.0)
}

/// The width and the inward move at a point, with what the gradient needs of them
struct Place {
    /// `r_place`, `r_back`
    r: [f32; 2],
    /// `1 − r_fade`
    left: f32,
    k: f32,
    s: f32,
}

/// A smooth union's width along a direction: the law of `SdfNode::SmoothUnionRamp`
///
/// Only the caller's parameters are stored; the ramps' linear forms are computed again on load
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(into = "SmoothUnionRampData")]
pub struct SmoothUnionRamp {
    data: SmoothUnionRampData,
    place: Ramp,
    back: Ramp,
    fade: Ramp,
}

/// The reader of a stored smooth union ramp: `SdfNode::SmoothUnionRamp`'s `ramp` field reads through
/// it (`#[serde(deserialize_with)]`) rather than a `Deserialize` impl of [`SmoothUnionRamp`], so the
/// type has no reader that code naming the type would reach. It reads [`SmoothUnionRampData`] and
/// checks it again with [`SmoothUnionRamp::new`]
///
/// # Errors
///
/// The data does not parse, or [`SmoothUnionRamp::new`] refuses it
#[allow(
    clippy::disallowed_methods,
    reason = "stored form other-type: the ramp is read as a field of an SdfNode, whose stored tree goes through the tree loader's identifier check; this reads SmoothUnionRampData and checks it again"
)]
// ALLOW-UNWIRED: called by the derived Deserialize of SdfNode through #[serde(deserialize_with = "crate::operations::smooth_union_ramp::deserialize_ramp")] on the SmoothUnionRamp variant's ramp field (src/types/mod.rs), a string the guard does not read
pub(crate) fn deserialize_ramp<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> Result<SmoothUnionRamp, D::Error> {
    SmoothUnionRamp::new(SmoothUnionRampData::deserialize(de)?).map_err(serde::de::Error::custom)
}

impl From<SmoothUnionRamp> for SmoothUnionRampData {
    fn from(r: SmoothUnionRamp) -> Self {
        r.data
    }
}

impl SmoothUnionRamp {
    /// Checks the parameters and computes the ramps
    ///
    /// # Errors
    ///
    /// [`SmoothUnionRampError`], naming the kind of parameter that is out of range
    pub fn new(data: SmoothUnionRampData) -> Result<Self, SmoothUnionRampError> {
        use SmoothUnionRampError as E;
        // written so that a value that is not a number fails
        let ordered = data.k0 >= 0.0 && data.k1 >= data.k0 && data.k1.is_finite();
        if !ordered {
            return Err(E::Width);
        }
        if data.k1 > MOST_WIDTH {
            return Err(E::Range);
        }
        if !(0.0..=1.0).contains(&data.share) {
            return Err(E::Share);
        }
        if !(0.0..=1.0).contains(&data.cut) {
            return Err(E::Cut);
        }
        Ok(Self {
            place: Ramp::new(&data.place)?,
            back: Ramp::new(&data.back)?,
            fade: Ramp::new(&data.fade)?,
            data,
        })
    }

    /// The parameters it was made from
    #[must_use]
    pub const fn data(&self) -> &SmoothUnionRampData {
        &self.data
    }

    /// The place, back and fade ramps
    #[cfg(any(feature = "glsl", feature = "hlsl", feature = "gpu"))]
    pub(crate) const fn ramps(&self) -> [&Ramp; 3] {
        [&self.place, &self.back, &self.fade]
    }

    #[inline(always)]
    fn at(&self, p: Vec3) -> Place {
        let SmoothUnionRampData {
            k0, k1, share, cut, ..
        } = self.data;
        let r = [self.place.at(p), self.back.at(p)];
        let left = 1.0 - self.fade.at(p);
        let k = k0 + (k1 - k0) * (1.0 - cut * step(r[1])) * step(r[0]);
        let s = share * (k - k0) * step(left);
        Place { r, left, k, s }
    }

    /// The union of the children's values `a` and `b` at `p`
    #[inline(always)]
    #[must_use]
    pub fn blend(&self, a: f32, b: f32, p: Vec3) -> f32 {
        let Place { k, s, .. } = self.at(p);
        let near = a.law_min(sunk(b, s));
        let x = (a - b - s).abs();
        if blends(x, k) {
            near - SmoothKernel::Quartic.deficit_r(x, k)
        } else {
            near
        }
    }

    /// Whether the first child is the nearer one at `p`, the second taken where it is moved to
    #[must_use]
    pub(crate) fn takes_first(&self, a: f32, b: f32, p: Vec3) -> bool {
        a <= sunk(b, self.at(p).s)
    }

    /// The gradient of [`Self::blend`] from the children's values and gradients
    #[must_use]
    pub(crate) fn gradient(&self, a: f32, b: f32, ga: Vec3, gb: Vec3, p: Vec3) -> Vec3 {
        let SmoothUnionRampData {
            k0, k1, share, cut, ..
        } = self.data;
        let Place { r, left, k, s } = self.at(p);
        let widening = k1 - k0;
        let of_place = widening * (1.0 - cut * step(r[1])) * step_slope(r[0]);
        let of_back = widening * cut * step(r[0]) * step_slope(r[1]);
        let grad_k = self.place.g * of_place - self.back.g * of_back;
        // the fade falls along its ramp: its slope there is -S'(1 - r)
        let grad_s =
            grad_k * (share * step(left)) - self.fade.g * (share * (k - k0) * step_slope(left));
        let moved = gb + grad_s;
        let first = a <= sunk(b, s);
        let x = (a - b - s).abs();
        if !blends(x, k) {
            return if first { ga } else { moved };
        }
        let t = x * (1.0 / k);
        let q = (1.0 - t).law_max(0.0);
        // the farther child's part, -∂D/∂x, at most 1/2
        let far = q * q * (3.0 - q) * 0.25;
        let (of_a, of_b) = if first {
            (1.0 - far, far)
        } else {
            (far, 1.0 - far)
        };
        // ∂D/∂k = (3/16)(1 - t²)²
        let inner = q * (1.0 + t);
        ga * of_a + moved * of_b - grad_k * (inner * inner * (3.0 / 16.0))
    }

    /// The range of [`Self::blend`] over a box, from the children's ranges there
    pub(crate) fn over(&self, a: Interval, b: Interval, bounds: Vec3Interval) -> Interval {
        let SmoothUnionRampData {
            k0, k1, share, cut, ..
        } = self.data;
        let one = Interval::point(1.0);
        let place = step_over(self.place.over(bounds));
        let kept = (one - step_over(self.back.over(bounds)) * cut).clamp(0.0, 1.0);
        let left = step_over(one - self.fade.over(bounds));
        let added = (place * kept * (k1 - k0)).clamp(0.0, f32::INFINITY);
        let s = (added * left * share).clamp(0.0, f32::INFINITY);
        let widest = (added + Interval::point(k0)).hi;
        let sharp = a.min(b + s);
        let deepest = widest * SmoothKernel::Quartic.max_deficit_per_width();
        Interval::new(sharp.lo - deepest, sharp.hi)
    }

    /// What the ramps add to the slopes of the first and of the second child, rounded up
    pub(crate) fn added_slopes(&self) -> (f32, f32) {
        let [k0, k1, share, cut] =
            [self.data.k0, self.data.k1, self.data.share, self.data.cut].map(f64::from);
        let widening = k1 - k0;
        let of_width = STEP_SLOPE * widening * (self.place.slope() + cut * self.back.slope());
        let of_fade = STEP_SLOPE * share * widening * self.fade.slope();
        let up = |v: f64| if v > 0.0 { next_up(v as f32) } else { 0.0 };
        (
            up(DEEPEST * of_width),
            up(share.law_max(DEEPEST) * of_width + of_fade),
        )
    }
}

/// `b` moved inward by `s`; `b` itself where `s` is 0, whose sum with −0 would be +0
#[inline(always)]
fn sunk(b: f32, s: f32) -> f32 {
    if s == 0.0 {
        b
    } else {
        b + s
    }
}

/// Whether the kernel acts: false for an `x` that is not a number, and where `1/k` may be infinite
#[inline(always)]
fn blends(x: f32, k: f32) -> bool {
    k >= f32::MIN_POSITIVE && x < k
}
