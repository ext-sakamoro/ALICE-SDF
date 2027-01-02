//! A bar whose radius passes through four values or runs in a straight line, with a bow and a flattening.
//!
//! ```text
//! t = R((p − a)·(b − a) / L²),   S(t) = t²(3 − 2t),   B(t) = 16 t²(1 − t)²,   L = |b − a|
//! r(t) = r0 + l t + d S(t) + t²(1 − t)² (c (1 − t) + e t)
//!        through four radii, level at both ends: l = 0      straight between two: l = r1 − r0, d = c = e = 0
//! q = p − a − t (b − a),   h = q·n
//! v = y ( sqrt(|q − h n|² + (h − bow B)² / s²) − r(t) )
//! y = min(s, 1) / sqrt(1 + M²),   M = max over t of (|r'| + |bow B'|) / L
//! ```
//!
//! `R` is the place on the axis, stopping dead at the ends (`ease = 0`) or coming to rest over the length
//! `ease`, at most half the bar, centred on each end ([`crate::modifiers`]'s `settle`). A foot that stops
//! dead makes the skin's curving jump at each end plane by `1/r + r''/L²`.
//!
//! A straight radius is not level at its ends: on a foot that stops dead the skin itself has a corner of
//! `atan(|r1 − r0| / L)` all round each end plane, so that pair is refused ([`ProfiledBarError::DeadStraight`]).
//! An easing spreads the same turn over its length; a very short one leaves next to a corner.
//!
//! # Slope
//!
//! At most 1: the divisor `y` is part of the value. With [`BarDivisor::Flattening`] `y` is `min(s, 1)` and the
//! slope is at most `sqrt(1 + (max over t of (m |r'| + (m/s) |bow B'|) / L)²)`, `m = min(s, 1)`, which
//! [`crate::interval::eval_lipschitz`] reports. With [`BarDivisor::Profile`] `y` is `1 / sqrt(1 + M²)` and the
//! slope is at most `1 / min(s, 1)`, reported in the same way: the rate of the bow comes out over `s`, and `1/s`
//! is at most that. Of this bound a bar without a bow reaches `sqrt((u² + M²) / (1 + M²)) / u`,
//! `u = 1 / min(s, 1)`.
//!
//! # Range
//!
//! `r(t)` must not fall below 0 anywhere on the bar: [`ProfiledBarLaw::new`] writes it by its six Bernstein
//! coefficients, whose least is a lower bound, and halves the stretch until every piece is decided.
//! An axis shorter than `shortest` is a ball of the first radius; the value jumps there by at most
//! `shortest + max |ri − r0| + |bow|`.
//!
//! Author: Moroya Sakamoto

use alice_det_math::sqrt64;
use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::compiled::real::LawMinMax;
use crate::modifiers::twist_stop::settle;

/// How the radius runs along a bar
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum BarRadii {
    /// Through the radii at 0, 1/3, 2/3 and 1 of the axis, level at both ends
    Through([f32; 4]),
    /// In a straight line from the first end's radius to the second's; the bar needs an easing above 0
    Linear([f32; 2]),
}

impl BarRadii {
    /// The radii as they were given
    #[must_use]
    pub const fn given(&self) -> &[f32] {
        match self {
            Self::Through(r) => r,
            Self::Linear(r) => r,
        }
    }
}

/// What the value of a bar is divided by
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BarDivisor {
    /// The flattening and the steepest place of radius and bow: slope at most 1
    #[default]
    Full,
    /// The flattening alone: the slope is above 1 where the radius or the bow changes, and reported
    Flattening,
    /// The steepest place of radius and bow alone: a flattened bar's slope is above 1, and reported
    Profile,
}

/// The parameters of a [`ProfiledBarLaw`], and its stored form: checked again on load
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfiledBar {
    /// The first end of the axis
    pub a: Vec3,
    /// The second end of the axis
    pub b: Vec3,
    /// The radii along the axis
    pub radii: BarRadii,
    /// How far the middle of the bar is moved along `across`
    pub bow: f32,
    /// The direction of the bow and of the flattening (made a unit vector)
    pub across: Vec3,
    /// The size along `across` over the size across it, 1 = round
    pub flatten: f32,
    /// The length the place on the axis comes to rest over at each end, 0 = dead
    pub ease: f32,
    /// The shortest axis that is a bar; below it the shape is a ball
    pub shortest: f32,
    /// What the value is divided by
    pub divisor: BarDivisor,
}

/// Why a bar was refused
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfiledBarError {
    /// A number is not finite
    NotFinite,
    /// The radius is below 0 somewhere on the bar, or it could not be shown that it is not
    NegativeRadius,
    /// The direction `across` has no length
    Across,
    /// The flattening is not above 0
    Flatten,
    /// The easing is below 0
    Ease,
    /// A straight radius on a foot that stops dead: the skin would have a corner at each end plane
    DeadStraight,
    /// The shortest length is not above 0
    Shortest,
}

impl std::fmt::Display for ProfiledBarError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NotFinite => "profiled bar: every number must be finite",
            Self::NegativeRadius => "profiled bar: the radius must not fall below 0 on the bar",
            Self::Across => "profiled bar: the direction across must not be zero",
            Self::Flatten => "profiled bar: the flattening must be above 0",
            Self::Ease => "profiled bar: the easing must be at least 0",
            Self::DeadStraight => {
                "profiled bar: a straight radius needs an easing above 0, without one the skin has a corner at each end"
            }
            Self::Shortest => "profiled bar: the shortest length must be above 0",
        })
    }
}

impl std::error::Error for ProfiledBarError {}

/// `r0, l, d, c, e` of `r(t)`
type Profile = [f64; 5];

/// A checked [`ProfiledBar`]: the law of `SdfNode::ProfiledBar`
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(into = "ProfiledBar")]
pub struct ProfiledBarLaw {
    data: ProfiledBar,
    profile: [f32; 5],
    /// At least the largest radius on the bar
    widest: f32,
    across: Vec3,
    /// `(b − a)`, and `(b − a) / L²`; both 0 for a ball
    axis: Vec3,
    foot: Vec3,
    /// `ease / L`, at most 1/2
    share: f32,
    /// `1 / s²`
    side: f32,
    /// `y`
    factor: f32,
    /// The bound on the value's slope
    slope: f32,
}

/// The reader of a stored bar: it reads [`ProfiledBar`] and checks it again
///
/// # Errors
///
/// The data does not parse, or [`ProfiledBarLaw::new`] refuses it
#[allow(
    clippy::disallowed_methods,
    reason = "stored form other-type: read as a field of an SdfNode, whose stored tree goes through the tree loader's identifier check; this reads ProfiledBar and checks it again (the divisor is computed again, none is read)"
)]
// ALLOW-UNWIRED: called by the derived Deserialize of SdfNode through #[serde(deserialize_with)] on the ProfiledBar variant (src/types/mod.rs), a string the guard does not read
pub fn deserialize_bar<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> Result<ProfiledBarLaw, D::Error> {
    ProfiledBarLaw::new(ProfiledBar::deserialize(de)?).map_err(serde::de::Error::custom)
}

impl From<ProfiledBarLaw> for ProfiledBar {
    fn from(b: ProfiledBarLaw) -> Self {
        b.data
    }
}

/// The profile through the four radii, or straight between the two
fn profile(radii: BarRadii) -> Profile {
    let [r0, r1, r2, r3] = match radii {
        BarRadii::Through(r) => r.map(f64::from),
        BarRadii::Linear(r) => {
            let [r0, r1] = r.map(f64::from);
            return [r0, r1 - r0, 0.0, 0.0, 0.0];
        }
    };
    let d = r3 - r0;
    // S(1/3) = 7/27, S(2/3) = 20/27, t²(1 − t)² = 4/81 at both, times (2c + e)/3 and (c + 2e)/3
    let one = (r1 - r0 - d * 7.0 / 27.0) * 81.0 / 4.0;
    let two = (r2 - r0 - d * 20.0 / 27.0) * 81.0 / 4.0;
    [r0, 0.0, d, 2.0 * one - two, 2.0 * two - one]
}

/// The six Bernstein coefficients of `r(t)`: on the bar it lies between the least and the largest of them
fn coefficients(p: Profile) -> [f64; 6] {
    let [r0, l, d, c, e] = p;
    // `t` itself has the coefficients i/5
    [
        r0,
        r0 + l / 5.0,
        r0 + 2.0 * l / 5.0 + 0.3 * d + c / 10.0,
        r0 + 3.0 * l / 5.0 + 0.7 * d + e / 10.0,
        r0 + 4.0 * l / 5.0 + d,
        r0 + l + d,
    ]
}

/// The coefficients of the two halves (de Casteljau at the middle); the value there is the last of the first half
fn halves(k: [f64; 6]) -> ([f64; 6], [f64; 6]) {
    let (mut row, mut left, mut right) = (k, [0.0; 6], [0.0; 6]);
    for i in 0..6 {
        left[i] = row[0];
        right[5 - i] = row[5 - i];
        for j in 0..5 - i {
            row[j] = f64::midpoint(row[j], row[j + 1]);
        }
    }
    (left, right)
}

/// A bound on the largest `r(t)` of the whole bar, at most `1e-6 · size` above it
///
/// The coefficients of the whole bar can lie far above the curve (0.77 for a largest radius of 0.494 with
/// 0.2, 0.45, 0.4, 0.15), those of its pieces close in on it: a piece is halved while one of its coefficients is
/// above the largest value met so far.
fn widest(p: Profile, size: f64) -> f64 {
    let k = coefficients(p);
    let mut met = k[0].law_max(k[5]);
    let mut bound = met;
    let mut pieces = vec![(k, 0)];
    while let Some((k, depth)) = pieces.pop() {
        let top = k.iter().fold(k[0], |m, &v| m.law_max(v));
        if top <= met + 1e-6 * size || depth == 24 {
            bound = bound.law_max(top);
            continue;
        }
        let (left, right) = halves(k);
        met = met.law_max(left[5]);
        pieces.push((left, depth + 1));
        pieces.push((right, depth + 1));
    }
    bound
}

/// Whether `r(t)` is at least 0 on the whole bar
fn stays_above(p: Profile, size: f64) -> bool {
    // rounding of the coefficients themselves: a radius of exactly 0 is allowed
    let least = -1e-12 * size;
    let mut pieces = vec![(coefficients(p), 0)];
    while let Some((k, depth)) = pieces.pop() {
        if k.iter().all(|&v| v >= least) {
            continue;
        }
        if k[0] < least || k[5] < least || depth == 24 {
            return false;
        }
        let (left, right) = halves(k);
        pieces.push((left, depth + 1));
        pieces.push((right, depth + 1));
    }
    true
}

/// The largest `|r'(t)| + |bow · B'(t)|` for `t` in `[0, 1]`
///
/// The larger of `|r' + w B'|` and `|r' − w B'|`: two polynomials of degree 4, searched on 512 cells and
/// refined in each cell beside a largest grid value, then raised by 1e-9 of itself. A second summit inside one
/// cell, between two places of the grid, could stay unseen. It would be higher than the grid's values by at most
/// `(1/512)²/8` of the largest second derivative by `t`, about 5e-7 of it
fn steepest(p: Profile, bow: f64) -> f64 {
    const CELLS: u32 = 512;
    let [_, l, d, c, e] = p;
    let at = |t: f64| {
        let v = 1.0 - t;
        let bell = 2.0 * t * v * (1.0 - 2.0 * t);
        let r = l + 6.0 * d * t * v + bell * (c * v + e * t) + t * t * v * v * (e - c);
        r.abs() + (16.0 * bow * bell).abs()
    };
    let grid = |i: u32| at(f64::from(i) / f64::from(CELLS));
    let mut most = 0.0_f64;
    for i in 0..=CELLS {
        let here = grid(i);
        most = most.law_max(here);
        let peak = (i == 0 || here >= grid(i - 1)) && (i == CELLS || here >= grid(i + 1));
        if !peak {
            continue;
        }
        let (mut lo, mut hi) = (
            f64::from(i.saturating_sub(1)) / f64::from(CELLS),
            f64::from((i + 1).min(CELLS)) / f64::from(CELLS),
        );
        for _ in 0..60 {
            let third = (hi - lo) / 3.0;
            let (x, y) = (lo + third, hi - third);
            let (fx, fy) = (at(x), at(y));
            most = most.law_max(fx).law_max(fy);
            if fx < fy {
                lo = x;
            } else {
                hi = y;
            }
        }
    }
    most * (1.0 + 1e-9)
}

impl ProfiledBarLaw {
    /// Checks the parameters and computes the profile and the divisor
    ///
    /// # Errors
    ///
    /// [`ProfiledBarError`], naming what is out of range
    pub fn new(data: ProfiledBar) -> Result<Self, ProfiledBarError> {
        use ProfiledBarError as E;
        let numbers = [data.bow, data.flatten, data.ease, data.shortest];
        let finite = data.a.is_finite()
            && data.b.is_finite()
            && data.across.is_finite()
            && data
                .radii
                .given()
                .iter()
                .chain(&numbers)
                .all(|v| v.is_finite());
        if !finite {
            return Err(E::NotFinite);
        }
        if data.flatten <= 0.0 {
            return Err(E::Flatten);
        }
        if data.ease < 0.0 {
            return Err(E::Ease);
        }
        if data.ease == 0.0 && matches!(data.radii, BarRadii::Linear(_)) {
            return Err(E::DeadStraight);
        }
        if data.shortest <= 0.0 {
            return Err(E::Shortest);
        }
        let across = crate::operations::fade::unit(data.across).ok_or(E::Across)?;
        let given = data.radii.given();
        let size = given
            .iter()
            .fold(0.0_f64, |m, &r| m.law_max(f64::from(r).abs()));
        let full = profile(data.radii);
        if given.iter().any(|&r| r < 0.0) || !stays_above(full, size) {
            return Err(E::NegativeRadius);
        }
        let axis = data.b.as_dvec3() - data.a.as_dvec3();
        let square = axis.dot(axis);
        let length = sqrt64(square);
        let flatten = f64::from(data.flatten);
        let bar = length >= f64::from(data.shortest);
        let steep = if bar {
            steepest(full, f64::from(data.bow)) / length
        } else {
            0.0
        };
        let (axis, foot, share) = if bar {
            let most = (f64::from(data.ease) / length).law_min(0.5);
            (axis.as_vec3(), (axis / square).as_vec3(), most as f32)
        } else {
            (Vec3::ZERO, Vec3::ZERO, 0.0)
        };
        let least = flatten.law_min(1.0);
        let (factor, slope) = match data.divisor {
            BarDivisor::Full => (least / sqrt64(1.0 + steep * steep), 1.0),
            BarDivisor::Flattening => {
                // the bow lies in the flattened direction: its rate comes out over s, the radius' does not
                let rate = if bar {
                    let bow = f64::from(data.bow) * least / flatten;
                    steepest(full.map(|v| v * least), bow) / length
                } else {
                    0.0
                };
                let said = sqrt64(1.0 + rate * rate) as f32;
                (least, crate::interval::next_up(said))
            }
            BarDivisor::Profile => {
                let said = if flatten < 1.0 {
                    crate::interval::next_up((1.0 / flatten) as f32)
                } else {
                    1.0
                };
                (1.0 / sqrt64(1.0 + steep * steep), said)
            }
        };
        Ok(Self {
            profile: full.map(|v| v as f32),
            widest: crate::interval::next_up(widest(full, size) as f32),
            across,
            axis,
            foot,
            share,
            side: (1.0 / (flatten * flatten)) as f32,
            factor: factor as f32,
            slope,
            data,
        })
    }

    /// The parameters it was made from
    #[must_use]
    pub const fn data(&self) -> &ProfiledBar {
        &self.data
    }

    /// The bound on the value's slope: 1, or the larger one of [`BarDivisor::Flattening`] and [`BarDivisor::Profile`]
    #[must_use]
    pub const fn slope(&self) -> f32 {
        self.slope
    }

    /// `(centre, seg, ball, reach)`: every place whose value is at most `level` lies within `ball` of the stretch
    /// `centre ± seg`, and within `seg.abs() + reach` of `centre` along each axis
    ///
    /// `value ≤ level` is `sqrt(flat² + (bent/s)²) ≤ r(t) + level/factor =: ρ`, and `r` is at most `widest`: the
    /// place lies off the bowed axis by a step inside the ball of radius `ρ` stretched `s` times along `across`.
    /// That step is at most `max(1, s) ρ` long, and along a unit `u` with `c = u · across` at most
    /// `ρ sqrt(1 + (s² − 1) c²)`. The bowed axis is off the straight one by between 0 and `bow` along `across`:
    /// by at most half of it from the middle, where `centre` is put.
    pub(crate) fn around(&self, level: f32) -> (Vec3, Vec3, f32, Vec3) {
        let wide = self.widest + level / self.factor;
        let s = self.data.flatten;
        let half = self.axis * 0.5;
        let lean = self.across * (0.5 * self.data.bow);
        let centre = self.data.a + half + lean;
        if wide < 0.0 {
            return (centre, half, wide, Vec3::splat(wide));
        }
        // the sums round to nearest: 1e-5 of the size covers them
        let over = 1.000_01;
        let ball = (wide * s.law_max(1.0) + lean.length()) * over;
        let along = |c: f32| wide * (1.0 + (s * s - 1.0) * (c * c)).law_max(0.0).sqrt();
        let n = self.across;
        let reach = (Vec3::new(along(n.x), along(n.y), along(n.z)) + lean.abs()) * over;
        (centre, half, ball, reach)
    }

    /// The value at `p`
    #[inline]
    #[must_use]
    pub fn eval(&self, p: Vec3) -> f32 {
        let q = p - self.data.a;
        let raw = q.x * self.foot.x + q.y * self.foot.y + q.z * self.foot.z;
        let t = settle(raw, self.share);
        let v = 1.0 - t;
        let [r0, l, d, c, e] = self.profile;
        let bell = t * t * v * v;
        // `l` is 0 on a bar through four radii: `r0 + 0` leaves its value as it is, bit for bit
        let radius = r0 + l * t + d * (t * t * (3.0 - 2.0 * t)) + bell * (c * v + e * t);
        let q = q - self.axis * t;
        let n = self.across;
        let h = q.x * n.x + q.y * n.y + q.z * n.z;
        let flat = q - n * h;
        let bent = h - self.data.bow * (16.0 * bell);
        let square = flat.x * flat.x + flat.y * flat.y + flat.z * flat.z + bent * bent * self.side;
        (square.sqrt() - radius) * self.factor
    }
}
