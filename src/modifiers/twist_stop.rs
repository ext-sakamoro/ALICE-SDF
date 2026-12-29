//! A turn about Y that reaches an angle over a length and then stays.
//!
//! `θ(y) = angle · R((y − start) / length)`: `R` is 0 before the stretch, 1 beyond it and the place inside
//! it. With `ease = 0` the turn starts and stops dead, which leaves a corner in the skin at both planes.
//! With `ease > 0` the rate rises and falls as `S(u) = u²(3 − 2u)` over that length, centred on each plane,
//! so the angle outside the two easings is that of the dead stop ([`settle`]).
//!
//! The child is read at `(c x − s z, y, s x + c z)`, `(s, c)` the sine and cosine of `θ`.
//!
//! # Slope
//!
//! The rate never exceeds `|angle| / length`; the map is a rotation times a shear, whose largest stretch at
//! the distance `ρ` from the axis is `κ/2 + sqrt(1 + κ²/4)`, `κ = ρ |angle| / length`.
//!
//! Author: Moroya Sakamoto

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::compiled::real::LawMinMax;
use crate::interval::{Interval, Vec3Interval};

/// The parameters of a [`TwistStopLaw`], and its stored form: checked again on load
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TwistStop {
    /// The angle reached, in radians
    pub angle: f32,
    /// The height the turn starts at
    pub start: f32,
    /// The length it is reached over, > 0
    pub length: f32,
    /// The length each end eases over, 0 (dead) to `length`
    pub ease: f32,
}

/// Why a stopped twist was refused
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TwistStopError {
    /// A number is not finite
    NotFinite,
    /// The length is not above 0: the turn would be a jump
    Length,
    /// The easing is below 0 or longer than the turn
    Ease,
}

impl std::fmt::Display for TwistStopError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NotFinite => "twist stop: every number must be finite",
            Self::Length => "twist stop: the length must be above 0",
            Self::Ease => "twist stop: the easing must be from 0 to the length",
        })
    }
}

impl std::error::Error for TwistStopError {}

/// A checked [`TwistStop`]: the law of `SdfNode::TwistStop`
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(into = "TwistStop")]
pub struct TwistStopLaw {
    data: TwistStop,
    /// `1 / length`
    inv: f32,
    /// `ease / length`
    share: f32,
}

/// The reader of a stored stopped twist: it reads [`TwistStop`] and checks it again
///
/// # Errors
///
/// The data does not parse, or [`TwistStopLaw::new`] refuses it
#[allow(
    clippy::disallowed_methods,
    reason = "stored form other-type: read as a field of an SdfNode, whose stored tree goes through the tree loader's identifier check; this reads TwistStop and checks it again"
)]
// ALLOW-UNWIRED: called by the derived Deserialize of SdfNode through #[serde(deserialize_with)] on the TwistStop variant's stop field (src/types/mod.rs), a string the guard does not read
pub(crate) fn deserialize_stop<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> Result<TwistStopLaw, D::Error> {
    TwistStopLaw::new(TwistStop::deserialize(de)?).map_err(serde::de::Error::custom)
}

impl From<TwistStopLaw> for TwistStop {
    fn from(t: TwistStopLaw) -> Self {
        t.data
    }
}

/// A place `t` on a stretch from 0 to 1 that stops at both ends: dead where `share` is 0, else coming to
/// rest over the part `share` (at most 1) of the stretch, centred on each end
///
/// Its rate runs from 0 to 1 as `S(u)`, so past the easing it is `t` itself and beyond the ends 0 and 1
#[inline(always)]
pub(crate) fn settle(t: f32, share: f32) -> f32 {
    if share <= 0.0 {
        return t.law_max(0.0).law_min(1.0);
    }
    let side = t.law_min(1.0 - t);
    let half = share * 0.5;
    if side >= half {
        return t;
    }
    let y = if side <= -half {
        0.0
    } else {
        let u = side / share + 0.5;
        share * (u * u * u * (1.0 - 0.5 * u))
    };
    if t < 0.5 {
        y
    } else {
        1.0 - y
    }
}

impl TwistStopLaw {
    /// Checks the parameters
    ///
    /// # Errors
    ///
    /// [`TwistStopError`], naming what is out of range
    pub fn new(data: TwistStop) -> Result<Self, TwistStopError> {
        use TwistStopError as E;
        let all = [data.angle, data.start, data.length, data.ease];
        if !all.iter().all(|v| v.is_finite()) {
            return Err(E::NotFinite);
        }
        let inv = 1.0 / data.length;
        if data.length <= 0.0 || !inv.is_finite() {
            return Err(E::Length);
        }
        if !(0.0..=data.length).contains(&data.ease) {
            return Err(E::Ease);
        }
        Ok(Self {
            data,
            inv,
            share: data.ease / data.length,
        })
    }

    /// The parameters it was made from
    #[must_use]
    pub const fn data(&self) -> &TwistStop {
        &self.data
    }

    #[inline(always)]
    fn turn(&self, y: f32) -> f32 {
        self.data.angle * settle((y - self.data.start) * self.inv, self.share)
    }

    /// Where the child is read for the place `p`
    #[inline]
    #[must_use]
    pub fn back(&self, p: Vec3) -> Vec3 {
        let turn = self.turn(p.y);
        if turn == 0.0 {
            return p;
        }
        let (s, c) = alice_det_math::sin_cos(turn);
        Vec3::new(c * p.x - s * p.z, p.y, s * p.x + c * p.z)
    }

    /// `|angle| / length`, the largest rate
    pub(crate) fn rate(&self) -> f32 {
        self.data.angle.abs() * self.inv
    }

    /// A box that holds [`Self::back`] of every place of `bounds`
    pub(crate) fn over(&self, bounds: Vec3Interval) -> Vec3Interval {
        // the angle only grows, or only falls, with y
        let (from, to) = (self.turn(bounds.y.lo), self.turn(bounds.y.hi));
        let (middle, half) = (from.midpoint(to), (to - from).abs() * 0.5);
        let far = bounds.length_xz().hi;
        let (s, c) = alice_det_math::sin_cos(middle);
        let turned = bounds.affine(&[c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c], Vec3::ZERO);
        // no place is moved further than along its circle; the last term covers the rounding of the turn
        let more = far * half + far * 2e-6;
        let within =
            |v: Interval| Interval::new((v.lo - more).law_max(-far), (v.hi + more).law_min(far));
        Vec3Interval {
            x: within(turned.x),
            y: bounds.y,
            z: within(turned.z),
        }
    }
}
