//! A fade: a number that runs smoothly from 0 to 1 over a stretch of something read at a place.
//!
//! `F = S((x - from) / (to - from))`, `S(t) = t²(3 − 2t)` with `t` cut to `[0, 1]`. `from` above `to`
//! is a falling fade: 1 below `to`, 0 above `from`. What is read (`x`) is one of a closed list
//! ([`FadeOf`]).
//!
//! # Slope
//!
//! `|S'| ≤ 1.5`, so a fade changes by at most `1.5 l / |to − from|` per length, `l` being 1 for a place
//! and the slope of the value for [`FadeOf::Value`].
//!
//! Author: Moroya Sakamoto

use alice_det_math::sqrt64;
use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::compiled::real::LawMinMax;
use crate::interval::{Interval, Vec3Interval};

/// The most fades one node multiplies
pub const MOST_FADES: usize = 8;

/// The slope of `S` at its middle, its largest
const STEP_SLOPE: f64 = 1.5;

/// What a fade reads
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum FadeOf {
    /// The length along `direction` (made a unit vector) from `point`
    Along {
        /// Where the length is 0
        point: Vec3,
        /// The direction it grows in
        direction: Vec3,
    },
    /// The same without its sign: how far to either side
    Aside {
        /// Where the length is 0
        point: Vec3,
        /// The direction it is measured along
        direction: Vec3,
    },
    /// The distance from `point`
    Distance {
        /// The point
        point: Vec3,
    },
    /// The value of the shape the node changes (of a join: the smaller of its two)
    Value,
}

/// A fade: 0 at `from`, 1 at `to`
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Fade {
    /// What it reads
    pub of: FadeOf,
    /// Where it is 0
    pub from: f32,
    /// Where it is 1; below `from` the fade falls
    pub to: f32,
}

/// Why a fade was refused
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FadeError {
    /// A number is not finite
    NotFinite,
    /// `from` and `to` are the same, or so close that the slope has no finite value
    Stretch,
    /// A direction has no length
    Direction,
    /// More than [`MOST_FADES`] fades
    TooMany,
}

impl std::fmt::Display for FadeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NotFinite => "fade: every number must be finite",
            Self::Stretch => "fade: from and to must differ",
            Self::Direction => "fade: a direction must not be zero",
            Self::TooMany => "fade: at most 8 fades in one node",
        })
    }
}

impl std::error::Error for FadeError {}

/// A checked [`Fade`] with what its value needs computed once
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FadeLaw {
    pub(crate) data: Fade,
    unit: Vec3,
    inv: f32,
}

/// `direction` made a unit vector in f64 and rounded once
pub(crate) fn unit(direction: Vec3) -> Option<Vec3> {
    let d = direction.as_dvec3();
    let size = sqrt64(d.dot(d));
    (size.is_finite() && size > 0.0).then(|| (d / size).as_vec3())
}

/// `S(t)`, `t` cut to `[0, 1]`
#[inline(always)]
fn step(t: f32) -> f32 {
    let t = t.law_max(0.0).law_min(1.0);
    t * t * (3.0 - 2.0 * t)
}

/// [`step`] over an interval: `S` never falls, so its ends give the range
fn step_over(t: Interval) -> Interval {
    let t = t.clamp(0.0, 1.0);
    let at = |t: f32| {
        let t = Interval::point(t);
        t * t * (Interval::point(3.0) - t * 2.0)
    };
    at(t.lo).hull(at(t.hi))
}

impl FadeLaw {
    pub(crate) fn new(data: Fade) -> Result<Self, FadeError> {
        let (point, direction) = match data.of {
            FadeOf::Along { point, direction } | FadeOf::Aside { point, direction } => {
                (point, direction)
            }
            FadeOf::Distance { point } => (point, Vec3::X),
            FadeOf::Value => (Vec3::ZERO, Vec3::X),
        };
        if !(point.is_finite() && direction.is_finite())
            || !(data.from.is_finite() && data.to.is_finite())
        {
            return Err(FadeError::NotFinite);
        }
        let unit = unit(direction).ok_or(FadeError::Direction)?;
        let inv = (1.0 / (f64::from(data.to) - f64::from(data.from))) as f32;
        if !inv.is_finite() || inv == 0.0 {
            return Err(FadeError::Stretch);
        }
        Ok(Self { data, unit, inv })
    }

    pub(crate) fn list(fades: &[Fade]) -> Result<Vec<Self>, FadeError> {
        if fades.len() > MOST_FADES {
            return Err(FadeError::TooMany);
        }
        fades.iter().copied().map(Self::new).collect()
    }

    /// The fade at `p`, `value` being the shape's value there
    #[inline(always)]
    pub(crate) fn at(&self, p: Vec3, value: f32) -> f32 {
        let x = match self.data.of {
            FadeOf::Along { point, .. } => self.along(p - point),
            FadeOf::Aside { point, .. } => self.along(p - point).abs(),
            FadeOf::Distance { point } => {
                let q = p - point;
                (q.x * q.x + q.y * q.y + q.z * q.z).sqrt()
            }
            FadeOf::Value => value,
        };
        step((x - self.data.from) * self.inv)
    }

    #[inline(always)]
    fn along(&self, q: Vec3) -> f32 {
        q.x * self.unit.x + q.y * self.unit.y + q.z * self.unit.z
    }

    /// The range of [`Self::at`] over a box, `value` being the shape's range there
    pub(crate) fn over(&self, bounds: Vec3Interval, value: Interval) -> Interval {
        let along = |point: Vec3| {
            let q = bounds.translate(point);
            q.x * self.unit.x + q.y * self.unit.y + q.z * self.unit.z
        };
        let x = match self.data.of {
            FadeOf::Along { point, .. } => along(point),
            FadeOf::Aside { point, .. } => along(point).abs(),
            FadeOf::Distance { point } => bounds.translate(point).length(),
            FadeOf::Value => value,
        };
        step_over((x - Interval::point(self.data.from)) * self.inv)
    }

    /// Whether it reads the value rather than the place
    pub(crate) const fn reads_value(&self) -> bool {
        matches!(self.data.of, FadeOf::Value)
    }

    /// Its largest change per length of what it reads
    pub(crate) fn slope(&self) -> f64 {
        STEP_SLOPE * f64::from(self.inv).abs()
    }
}

/// The product of `fades` at `p`
#[inline(always)]
pub(crate) fn product(fades: &[FadeLaw], p: Vec3, value: f32) -> f32 {
    fades.iter().fold(1.0, |all, f| all * f.at(p, value))
}

/// The range of [`product`] over a box
pub(crate) fn product_over(fades: &[FadeLaw], bounds: Vec3Interval, value: Interval) -> Interval {
    fades
        .iter()
        .fold(Interval::point(1.0), |all, f| all * f.over(bounds, value))
}

/// The largest change per length of [`product`]: `(from the place, per slope of the value)`
pub(crate) fn product_slope(fades: &[FadeLaw]) -> (f64, f64) {
    fades.iter().fold((0.0, 0.0), |(place, value), f| {
        if f.reads_value() {
            (place, value + f.slope())
        } else {
            (place + f.slope(), value)
        }
    })
}
