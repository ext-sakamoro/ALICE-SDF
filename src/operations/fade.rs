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
//! # Along a bent line
//!
//! [`FadeOf::LineDepth`] and [`FadeOf::LineHeight`] read the place of a [`BentLine`] nearest to `p`. The signed
//! distance from the line has slope 1 everywhere. The height has slope `1/(1 − n κ)`, `n` the distance to the side
//! the line bends to and `κ` its curving there: at most 1 on the other side, without bound towards the smallest
//! radius `R = length/angle`, from which on two places can be equally near.
//!
//! So a product that reads `LineHeight` of a bent line must be closed before the centre: one of its fades has to be
//! a `LineDepth` of the same line that falls to 0 at some `n1 ≤ 0.9 R`. Wherever the product isn't 0 the height's
//! slope is then at most `1/(1 − n1/R)`. Without that it is refused ([`FadeError::LineCentre`]). A product takes no
//! part of its place from the line once an earlier fade is 0, so the closing one stands best in front.
//!
//! Author: Moroya Sakamoto

use alice_det_math::sqrt64;
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::compiled::real::LawMinMax;
use crate::interval::{Interval, Vec3Interval};
use crate::primitives::bent_section_stack::line::{Foot, Line};
use crate::primitives::BentLine;

/// The most fades one node multiplies
pub const MOST_FADES: usize = 8;

/// The slope of `S` at its middle, its largest
const STEP_SLOPE: f64 = 1.5;

/// How far towards the bend's centre a product that reads the height may stay open, as a share of the radius
const CLOSED_BY: f64 = 0.9;

/// What a box's reach along a line is widened by, as a share of the sizes in it: the rounding of the line's places
const ROUNDING: f64 = 1e-12;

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
    /// The depth a place would have before the line was bent: its signed distance from the line within the line's
    /// plane, above 0 on the side it bends to, plus the line's own depth
    LineDepth {
        /// The line
        line: BentLine,
    },
    /// The height at which the nearest place of the line stood before it was bent
    LineHeight {
        /// The line
        line: BentLine,
    },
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
    /// A bent line's length isn't above 0, its angle not in 0 to π, or its ease not in 0 to the length
    Line,
    /// The height along a bent line is read where no fade closes it before the bend's centre
    LineCentre,
}

impl std::fmt::Display for FadeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NotFinite => "fade: every number must be finite",
            Self::Stretch => "fade: from and to must differ",
            Self::Direction => "fade: a direction must not be zero",
            Self::TooMany => "fade: at most 8 fades in one node",
            Self::Line => {
                "fade: a line needs length > 0, angle in 0..=pi and ease in 0..=length"
            }
            Self::LineCentre => {
                "fade: LineHeight needs, among the fades it is multiplied with, a LineDepth of the same line that falls to 0 within 0.9 length/angle"
            }
        })
    }
}

impl std::error::Error for FadeError {}

/// A checked [`Fade`] with what its value needs computed once
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FadeLaw {
    pub(crate) data: Fade,
    unit: Vec3,
    inv: f32,
    on: Option<Arc<OnLine>>,
}

/// A fade's line
#[derive(Debug, Clone, PartialEq)]
struct OnLine {
    /// one for all fades of a product that name the same line
    line: Arc<Line>,
    /// largest slope of what the fade reads where the product isn't 0, and the distance from the line it holds up to
    rate: f64,
    closed: f64,
}

/// A place and where it was last seen from a line, so that several fades of one line look once
pub(crate) struct Feet<'a> {
    p: Vec3,
    last: Option<(&'a Arc<Line>, Foot)>,
}

impl<'a> Feet<'a> {
    #[inline(always)]
    pub(crate) const fn new(p: Vec3) -> Self {
        Self { p, last: None }
    }

    fn of(&mut self, line: &'a Arc<Line>) -> Foot {
        match self.last {
            Some((seen, foot)) if Arc::ptr_eq(seen, line) => foot,
            _ => {
                let foot = line.foot(f64::from(self.p.y), f64::from(self.p.z));
                self.last = Some((line, foot));
                foot
            }
        }
    }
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
    /// A fade that stands alone, so nothing can close a height along a line for it
    pub(crate) fn new(data: Fade) -> Result<Self, FadeError> {
        let law = Self::checked(data)?;
        if law.reads_height() {
            return Err(FadeError::LineCentre);
        }
        Ok(law)
    }

    /// Everything but the rule for a height along a line
    fn checked(data: Fade) -> Result<Self, FadeError> {
        let mut bent = None;
        let (point, direction) = match data.of {
            FadeOf::Along { point, direction } | FadeOf::Aside { point, direction } => {
                (point, direction)
            }
            FadeOf::Distance { point } => (point, Vec3::X),
            FadeOf::Value => (Vec3::ZERO, Vec3::X),
            FadeOf::LineDepth { line } | FadeOf::LineHeight { line } => {
                bent = Some(line);
                (Vec3::new(line.start, line.length, line.depth), Vec3::X)
            }
        };
        if !(point.is_finite() && direction.is_finite())
            || !(data.from.is_finite() && data.to.is_finite())
            || bent.is_some_and(|l| !(l.angle.is_finite() && l.ease.is_finite()))
        {
            return Err(FadeError::NotFinite);
        }
        if bent.is_some_and(|l| !Line::held(&l)) {
            return Err(FadeError::Line);
        }
        let unit = unit(direction).ok_or(FadeError::Direction)?;
        let inv = (1.0 / (f64::from(data.to) - f64::from(data.from))) as f32;
        if !inv.is_finite() || inv == 0.0 {
            return Err(FadeError::Stretch);
        }
        Ok(Self {
            data,
            unit,
            inv,
            on: bent.map(|l| {
                Arc::new(OnLine {
                    line: Arc::new(Line::new(&l)),
                    rate: 1.0,
                    closed: f64::INFINITY,
                })
            }),
        })
    }

    /// The fades of one product
    pub(crate) fn list(fades: &[Fade]) -> Result<Vec<Self>, FadeError> {
        if fades.len() > MOST_FADES {
            return Err(FadeError::TooMany);
        }
        let laws = fades
            .iter()
            .copied()
            .map(Self::checked)
            .collect::<Result<Vec<_>, _>>()?;
        laws.iter().map(|f| f.clone().beside(&laws)).collect()
    }

    /// A fade that chooses between two amounts of a product; the product's own fades may close it, itself never
    pub(crate) fn choosing(data: Fade, product: &[Self]) -> Result<Self, FadeError> {
        Self::checked(data)?.beside(product)
    }

    /// Takes the line from the product it stands in, and for a height the place where that product closes
    fn beside(mut self, product: &[Self]) -> Result<Self, FadeError> {
        let Some(on) = &self.on else {
            return Ok(self);
        };
        let same = |f: &&Self| f.on.as_ref().is_some_and(|o| o.line == on.line);
        let line = product.iter().find(same).and_then(|f| f.on.as_ref());
        let line = Arc::clone(&line.unwrap_or(on).line);
        let (mut rate, mut closed) = (1.0, f64::INFINITY);
        if self.reads_height() && line.is_bent() {
            closed = product
                .iter()
                .filter(same)
                .filter(|f| {
                    matches!(f.data.of, FadeOf::LineDepth { .. }) && f.data.from > f.data.to
                })
                .map(|f| f64::from(f.data.from) - line.depth())
                .fold(f64::INFINITY, LawMinMax::law_min);
            let share = closed * line.curving();
            if share > CLOSED_BY {
                return Err(FadeError::LineCentre);
            }
            rate = 1.0 / (1.0 - share.law_max(0.0));
        }
        self.on = Some(Arc::new(OnLine { line, rate, closed }));
        Ok(self)
    }

    /// The fade at `p`, `value` being the shape's value there
    #[inline(always)]
    pub(crate) fn at(&self, p: Vec3, value: f32) -> f32 {
        self.seen(&mut Feet::new(p), value)
    }

    #[inline(always)]
    pub(crate) fn seen<'a>(&'a self, feet: &mut Feet<'a>, value: f32) -> f32 {
        let p = feet.p;
        let x = match self.data.of {
            FadeOf::Along { point, .. } => self.along(p - point),
            FadeOf::Aside { point, .. } => self.along(p - point).abs(),
            FadeOf::Distance { point } => {
                let q = p - point;
                (q.x * q.x + q.y * q.y + q.z * q.z).sqrt()
            }
            FadeOf::Value => value,
            FadeOf::LineDepth { .. } | FadeOf::LineHeight { .. } => self.on_line(feet),
        };
        step((x - self.data.from) * self.inv)
    }

    /// What it reads of its line, worked out in f64 and rounded once
    #[inline(never)]
    fn on_line<'a>(&'a self, feet: &mut Feet<'a>) -> f32 {
        let Some(on) = &self.on else {
            return 0.0;
        };
        let foot = feet.of(&on.line);
        if self.reads_height() {
            foot.height as f32
        } else {
            (foot.off + on.line.depth()) as f32
        }
    }

    /// The range of what it reads of its line over a box; `None` where the height has no bound
    ///
    /// Neither value depends on `x`, so half the box's diagonal within the plane is as far as a place gets from
    /// the centre, and each value changes by at most its slope times that.
    fn line_over(&self, bounds: Vec3Interval) -> Option<Interval> {
        let OnLine { line, rate, closed } = &**self.on.as_ref()?;
        let middle = |i: Interval| {
            let (lo, hi) = (f64::from(i.lo), f64::from(i.hi));
            (0.5 * (lo + hi), 0.5 * (hi - lo))
        };
        let ((y, half_y), (z, half_z)) = (middle(bounds.y), middle(bounds.z));
        let foot = line.foot(y, z);
        let far = sqrt64(half_y * half_y + half_z * half_z);
        let far = far + ROUNDING * (1.0 + far + y.abs() + z.abs() + line.size());
        let (at, reach) = if self.reads_height() {
            if foot.off + far > *closed {
                return None;
            }
            (foot.height, far * rate)
        } else {
            (foot.off + line.depth(), far)
        };
        let (lo, hi) = ((at - reach) as f32, (at + reach) as f32);
        (lo.is_finite() && hi.is_finite()).then(|| Interval::new(lo, hi))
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
            FadeOf::LineDepth { .. } | FadeOf::LineHeight { .. } => match self.line_over(bounds) {
                Some(x) => x,
                None => return Interval::new(0.0, 1.0),
            },
        };
        step_over((x - Interval::point(self.data.from)) * self.inv)
    }

    /// Whether it reads the value rather than the place
    pub(crate) const fn reads_value(&self) -> bool {
        matches!(self.data.of, FadeOf::Value)
    }

    const fn reads_height(&self) -> bool {
        matches!(self.data.of, FadeOf::LineHeight { .. })
    }

    /// Its largest change per length, or per change of the value for one that reads it
    pub(crate) fn slope(&self) -> f64 {
        let rate = self.on.as_ref().map_or(1.0, |o| o.rate);
        STEP_SLOPE * f64::from(self.inv).abs() * rate
    }
}

/// The product of `fades` at `p`
#[inline(always)]
pub(crate) fn product(fades: &[FadeLaw], p: Vec3, value: f32) -> f32 {
    product_seen(fades, &mut Feet::new(p), value)
}

/// [`product`] at a place that later fades look from too
#[inline(always)]
pub(crate) fn product_seen<'a>(fades: &'a [FadeLaw], feet: &mut Feet<'a>, value: f32) -> f32 {
    fades.iter().fold(1.0, |all, f| {
        // closed already: near the centre the height would mean nothing
        if all == 0.0 && f.reads_height() {
            all
        } else {
            all * f.seen(feet, value)
        }
    })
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
