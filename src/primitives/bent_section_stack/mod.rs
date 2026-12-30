//! Flat sections along a middle line that is straight, bends once and is straight again, closed by a plane at
//! both ends.
//!
//! ```text
//! v = −C(−d, −p; k),   C(a, b; k) = min(a, b) − k max(1 − |a − b|/k, 0)³/6
//! ```
//!
//! `d` is the signed distance from the place to the skin of the sections, both in the node's own space: nothing
//! is measured in an unbent space, so the bend's stretch doesn't enter. `p` is the larger of the signed
//! distances to the two end planes, each square to the straight part it closes. The skin runs on straight past
//! each plane by `reach`; the rows may still change there, but not where it ends.
//!
//! One section is `|x/w|^P + |(z − c)/H|^P = 1`, `H` the way from the middle `c` to the front or the back. Between
//! the rows the four numbers follow a uniform quadratic B-spline. The line lies in the plane `x = 0`, runs
//! along Y at `z = depth` and bends towards `+Z` below the height `start`.
//!
//! # Slope
//!
//! A distance to a set has slope 1 whatever the set is, `p` is the larger of two slopes of 1, and the weights of
//! `C` are not negative and add to 1: the slope is 1, and nothing is divided. With [`SoftFar`] it is reported as
//! 1.002, derived for balls, hollows of the same curving, flat walls and two nearest places.
//!
//! # How far operations after the node may go
//!
//! `inward` names how far later operations may take the skin inward. The two end planes keep that much room. A
//! tree that goes further than it says isn't covered: the node can't see its parents.
//!
//! # Precision
//!
//! Everything is worked out in `f64`; the value is rounded once at the end. How the nearest place is proven is
//! in the module `search`.
//!
//! Author: Moroya Sakamoto
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

pub(crate) mod line;
mod search;
mod skin;
mod soft;

use alice_det_math::sin_cos64;
use glam::{DVec3, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::compiled::real::LawMinMax;
use crate::interval::{next_down, next_up};
use search::Tree;
use skin::{Skin, V3};
use soft::Soft;

/// The slope reported with the soft form
const SOFT_SLOPE: f32 = 1.002;
/// Widths of the soft form the skin has to run on past the end join
const SOFT_REACH: f64 = 18.0;

/// One section: half width, and the depths of its front, its back and its middle
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SectionRow {
    /// Half the width, above 0
    pub half_width: f32,
    /// Depth of the front, over the middle
    pub front: f32,
    /// Depth of the back, under the middle
    pub back: f32,
    /// Depth at which the section is widest
    pub middle: f32,
}

/// The middle line: straight, bent once, straight
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BentLine {
    /// Height where the bend starts
    pub start: f32,
    /// Its length along the line
    pub length: f32,
    /// Its angle, from 0 to π
    pub angle: f32,
    /// Length over which the curving comes in and goes out, centred on the bend's two ends; 0 for none
    pub ease: f32,
    /// The depth the line runs at
    pub depth: f32,
}

/// The soft form far from the skin (see [`BentSectionStack::soften_far`])
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SoftFar {
    /// Width of the soft change-over between places equally near
    pub width: f32,
    /// Distance at which it starts to come in
    pub from: f32,
    /// Distance at which it counts alone
    pub full: f32,
    /// The longest step of the sum's net along the skin, at most four widths
    pub spacing: f32,
}

/// The parameters of a [`BentSectionStack`], and its stored form: checked again on load
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BentSectionStackData {
    /// At least four, from the lowest up
    pub rows: Vec<SectionRow>,
    /// Height of the first row
    pub first: f32,
    /// Height from one row to the next
    pub spacing: f32,
    /// The sections' exponent, 2 to 4
    pub exponent: f32,
    /// The middle line
    pub line: BentLine,
    /// Height of the lower end plane along the line
    pub lowest: f32,
    /// Height of the upper end plane
    pub highest: f32,
    /// Width of the cubic join between the sections and an end plane
    pub end_join: f32,
    /// How far the sections run on past each plane, at least `end_join`
    pub reach: f32,
    /// How far later operations may take the skin inward
    pub inward: f32,
    /// Lengths over which the rows stop changing, at the lower and the upper end; 0 for a dead stop
    pub rest: [f32; 2],
    /// The soft form far from the skin, if any
    pub soft: Option<SoftFar>,
}

/// Why the numbers of a [`BentSectionStack`] are refused
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BentSectionStackError {
    /// A number isn't finite
    NotFinite,
    /// Fewer than four rows
    TooFewRows {
        /// How many there are
        rows: usize,
    },
    /// The rows' spacing isn't above 0
    Spacing {
        /// The spacing
        value: f32,
    },
    /// The exponent isn't in 2 to 4: below 2 the section's curving has no bound
    Exponent {
        /// The exponent
        value: f32,
    },
    /// A row's half width isn't above 0, or its middle isn't between its back and its front
    Row {
        /// The first such row
        index: usize,
    },
    /// The end join's width isn't above 0
    EndJoin {
        /// The width
        value: f32,
    },
    /// The lower end isn't below the upper one, or one of them lies in the bend
    Ends {
        /// The lower end
        lowest: f32,
        /// The upper end
        highest: f32,
    },
    /// The sections end within the end join, or within what the soft form adds up
    Reach {
        /// The least reach these numbers need
        least: f32,
    },
    /// The length later operations may go inward is below 0
    Inward {
        /// The length
        value: f32,
    },
    /// The rest is below 0 or reaches the next knot, or the soft form meets rows that stop dead
    Rest {
        /// 0 the lower end, 1 the upper one
        end: usize,
    },
    /// The rows still change where the sections end, past an end plane: across the open rim the sign of a
    /// leaning skin jumps
    Rim {
        /// 0 the lower end, 1 the upper one
        end: usize,
    },
    /// The bend's length isn't above 0
    BendLength {
        /// The length
        value: f32,
    },
    /// The bend's angle isn't in 0 to π
    BendAngle {
        /// The angle
        value: f32,
    },
    /// The bend's ease is below 0 or over its length
    BendEase {
        /// The ease
        value: f32,
    },
    /// The bend's radius isn't over the sections' reach towards its centre: the skin would fold
    BendTooTight {
        /// The radius
        radius: f32,
        /// The largest front, measured from the line
        front: f32,
    },
    /// The bent body comes too near an end plane that closes its other end
    LeastHeight {
        /// The least height left under it
        height: f32,
        /// The height the join and `inward` need
        need: f32,
    },
    /// The soft form's lengths aren't above 0 and in order, its net is too coarse, or its width isn't under the
    /// skin's tightest radius
    SoftFar {
        /// The first number that fails
        value: f32,
    },
    /// The soft form starts too near for its width: the distance can't be shown to stand in for the value even
    /// two widths from the skin, with the skin's own tightest radius
    SoftStart {
        /// The distance at which it starts
        from: f32,
    },
    /// The soft form isn't full yet at a place with two parts of the skin equally near. Such places are
    /// searched from a net of a quarter of a piece by 3.75° of angle, so an accepted stack isn't proven free
    /// of them
    Sheet {
        /// The distance from the skin to the nearest such place
        distance: f32,
    },
}

impl std::fmt::Display for BentSectionStackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "bent section stack: ")?;
        match self {
            Self::NotFinite => write!(f, "every number must be finite"),
            Self::TooFewRows { rows } => write!(f, "{rows} rows, at least 4 are needed"),
            Self::Spacing { value } => write!(f, "the spacing {value} must be above 0"),
            Self::Exponent { value } => write!(f, "the exponent {value} must be in 2 to 4"),
            Self::Row { index } => write!(
                f,
                "row {index}: the half width must be above 0 and the middle between back and front"
            ),
            Self::EndJoin { value } => write!(f, "the end join {value} must be above 0"),
            Self::Ends { lowest, highest } => write!(
                f,
                "the ends {lowest} and {highest} must stand in order on the straight parts"
            ),
            Self::Reach { least } => write!(f, "the sections must run on by at least {least}"),
            Self::Inward { value } => write!(f, "the length inward {value} must not be below 0"),
            Self::Rest { end } => write!(
                f,
                "end {end}: the rest must not be below 0 nor reach the next knot, and the soft form needs one \
                 where the rows still change"
            ),
            Self::Rim { end } => write!(
                f,
                "end {end}: the rows must be at rest where the sections end, a reach past the plane"
            ),
            Self::BendLength { value } => write!(f, "the bend's length {value} must be above 0"),
            Self::BendAngle { value } => write!(f, "the bend's angle {value} must be in 0 to pi"),
            Self::BendEase { value } => {
                write!(f, "the bend's ease {value} must be in 0 to its length")
            }
            Self::BendTooTight { radius, front } => write!(
                f,
                "the bend's radius {radius} must be over the largest front {front}"
            ),
            Self::LeastHeight { height, need } => write!(
                f,
                "the bent body leaves {height} under an end plane, {need} is needed"
            ),
            Self::SoftFar { value } => write!(f, "the soft form refuses the length {value}"),
            Self::SoftStart { from } => write!(
                f,
                "the soft form starts at {from}, too near for its width and the skin's tightest radius"
            ),
            Self::Sheet { distance } => write!(
                f,
                "two parts of the skin are equally near at {distance}, before the soft form is full"
            ),
        }
    }
}

impl std::error::Error for BentSectionStackError {}

/// What is worked out once from the data
#[derive(Debug)]
struct Built {
    skin: Skin,
    tree: Tree,
    soft: Option<Soft>,
}

/// A checked bent stack of sections: the law of `SdfNode::BentSectionStack`
#[derive(Clone, Serialize)]
#[serde(into = "BentSectionStackData")]
pub struct BentSectionStack {
    data: BentSectionStackData,
    built: Arc<Built>,
}

impl std::fmt::Debug for BentSectionStack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.data.fmt(f)
    }
}

impl PartialEq for BentSectionStack {
    fn eq(&self, other: &Self) -> bool {
        self.data == other.data
    }
}

impl From<BentSectionStack> for BentSectionStackData {
    fn from(stack: BentSectionStack) -> Self {
        stack.data
    }
}

/// The reader of a stored stack: it reads [`BentSectionStackData`] and checks it again
///
/// # Errors
///
/// The data does not parse, or [`BentSectionStack::from_data`] refuses it
#[allow(
    clippy::disallowed_methods,
    reason = "stored form other-type: read as a field of an SdfNode, whose stored tree goes through the tree loader's identifier check; this reads BentSectionStackData and checks it again (nothing worked out is stored)"
)]
// ALLOW-UNWIRED: called by the derived Deserialize of SdfNode through #[serde(deserialize_with)] on the BentSectionStack variant (src/types/mod.rs), a string the guard does not read
pub(crate) fn deserialize_stack<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> Result<Box<BentSectionStack>, D::Error> {
    BentSectionStack::from_data(BentSectionStackData::deserialize(de)?)
        .map(Box::new)
        .map_err(serde::de::Error::custom)
}

impl BentSectionStack {
    /// Check the numbers and work out what every value needs
    ///
    /// `ends` are the heights of the lower and the upper end plane, `rest` the lengths over which the rows stop
    /// changing there.
    ///
    /// # Errors
    ///
    /// [`BentSectionStackError`] names the first condition that fails
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        rows: Vec<SectionRow>,
        first: f32,
        spacing: f32,
        exponent: f32,
        line: BentLine,
        ends: [f32; 2],
        end_join: f32,
        reach: f32,
        inward: f32,
        rest: [f32; 2],
    ) -> Result<Self, BentSectionStackError> {
        Self::from_data(BentSectionStackData {
            rows,
            first,
            spacing,
            exponent,
            line,
            lowest: ends[0],
            highest: ends[1],
            end_join,
            reach,
            inward,
            rest,
            soft: None,
        })
    }

    /// The same from the stored form, with its soft form if it names one
    ///
    /// # Errors
    ///
    /// [`BentSectionStackError`] names the first condition that fails
    pub fn from_data(mut data: BentSectionStackData) -> Result<Self, BentSectionStackError> {
        let soft = data.soft.take();
        check(&data)?;
        let skin = Skin::new(&data);
        if let Some(end) = skin.leaning_rim() {
            return Err(BentSectionStackError::Rim { end });
        }
        room(&data, &skin)?;
        let height = f64::from(data.highest) - f64::from(data.lowest);
        let tree = Tree::new(&skin, height);
        let stack = Self {
            data,
            built: Arc::new(Built {
                skin,
                tree,
                soft: None,
            }),
        };
        match soft {
            Some(soft) => stack.soften_far(soft),
            None => Ok(stack),
        }
    }

    /// Replace the hard change-over between two nearest places by a sum over all places, away from the skin
    ///
    /// Near the skin every value stays the same bit for bit, so the skin doesn't move: the law leaves the distance
    /// alone while its own value isn't over `from`. The sum is left out up to a distance a little under `from`,
    /// worked out from the width and the skin's tightest radius. From `full` on only the soft value counts.
    ///
    /// # Errors
    ///
    /// [`BentSectionStackError::SoftFar`] for lengths out of order or a net too coarse,
    /// [`BentSectionStackError::Rest`] where the rows stop dead while they still change,
    /// [`BentSectionStackError::Reach`] where the sections end within the sum,
    /// [`BentSectionStackError::SoftStart`] where it starts too near for its width, and
    /// [`BentSectionStackError::Sheet`] where the soft form comes in too late
    pub fn soften_far(self, soft: SoftFar) -> Result<Self, BentSectionStackError> {
        use BentSectionStackError as E;
        let SoftFar {
            width,
            from,
            full,
            spacing,
        } = soft;
        if ![width, from, full, spacing].iter().all(|v| v.is_finite()) {
            return Err(E::NotFinite);
        }
        for value in [width, from, spacing] {
            if value <= 0.0 {
                return Err(E::SoftFar { value });
            }
        }
        if full <= from {
            return Err(E::SoftFar { value: full });
        }
        if f64::from(spacing) > 4.0 * f64::from(width) {
            return Err(E::SoftFar { value: spacing });
        }
        let Self { mut data, built } = self;
        let n = data.rows.len();
        for (end, pair) in [(0, [0, 1]), (1, [n - 1, n - 2])] {
            if data.rest[end] == 0.0 && data.rows[pair[0]] != data.rows[pair[1]] {
                return Err(E::Rest { end });
            }
        }
        let join = f64::from(data.end_join);
        let least = join + SOFT_REACH * f64::from(width);
        if f64::from(data.reach) < least {
            return Err(E::Reach {
                least: least as f32,
            });
        }
        let made = Soft::new(
            soft,
            &built.skin,
            &built.tree,
            &|p| planes(&data, &built.skin, p),
            join,
        )?;
        data.soft = Some(soft);
        Ok(Self {
            data,
            built: Arc::new(Built {
                skin: built.skin.clone(),
                tree: built.tree.clone(),
                soft: Some(made),
            }),
        })
    }

    /// The checked parameters
    #[must_use]
    pub const fn data(&self) -> &BentSectionStackData {
        &self.data
    }

    /// The value at a place
    #[must_use]
    pub fn eval(&self, point: Vec3) -> f32 {
        if !point.is_finite() {
            // no place: the length says so (infinite, or not a number)
            return point.length();
        }
        // the two sides are one formula
        let p = [
            f64::from(point.x.abs()),
            f64::from(point.y),
            f64::from(point.z),
        ];
        let Built { skin, tree, soft } = &*self.built;
        let near = tree.nearest(skin, p);
        let d = if near.outside {
            near.distance
        } else {
            -near.distance
        };
        let d = soft.as_ref().map_or(d, |s| s.value(skin, p, d));
        let e = planes(&self.data, skin, p);
        let k = f64::from(self.data.end_join);
        let h = (1.0 - (d - e).abs() / k).law_max(0.0);
        (d.law_max(e) + k * h * h * h / 6.0) as f32
    }

    /// The bound on the value's slope
    #[must_use]
    pub fn slope(&self) -> f32 {
        if self.built.soft.is_some() {
            SOFT_SLOPE
        } else {
            1.0
        }
    }

    /// The tightest radius of the skin's curving on either side, found by a search on the whole skin
    #[must_use]
    pub fn tightest_radius(&self) -> f32 {
        self.built
            .soft
            .as_ref()
            .map_or_else(|| soft::tightest(&self.built.skin), |s| s.radius) as f32
    }

    /// The net the soft form adds up over, one row of places for each height; empty without a soft form
    #[must_use]
    pub fn places(&self) -> Vec<Vec<DVec3>> {
        self.built
            .soft
            .as_ref()
            .map_or_else(Vec::new, |s| s.places(&self.built.skin))
    }

    /// Lower and upper corner of a box that holds every place with a value up to `delta`
    pub(crate) fn around(&self, delta: f32) -> (Vec3, Vec3) {
        let data = &self.data;
        // The join only adds to the larger of its two values, so a place with a value up to `delta` lies at most
        // `delta` past an end plane and has skin within `held`. That skin lies at most `delta + held` past the
        // plane, and the rows may still change there: the box is that of the skin up to those heights, grown by
        // `held`. The soft value stands under the distance by at most `width ln(skin/(2π width²))`, under
        // 36 widths for any skin smaller than `2π e^36` squared widths
        let held = if delta > 0.0 {
            let soft = data.soft.map_or(0.0, |s| {
                f64::from(s.width) * 2.0 * SOFT_REACH + f64::from(s.full)
            });
            f64::from(delta) + soft
        } else {
            0.0
        };
        let past = held + f64::from(delta).law_max(0.0);
        let (low, high) = Tree::around(
            &self.built.skin,
            f64::from(data.lowest) - past,
            f64::from(data.highest) + past,
        );
        let wide = high[0];
        let corner = |x: f64, a: V3, side: f64, round: fn(f32) -> f32| {
            Vec3::new(
                round((x + side * held) as f32),
                round((a[1] + side * held) as f32),
                round((a[2] + side * held) as f32),
            )
        };
        (
            corner(-wide, low, -1.0, next_down),
            corner(wide, high, 1.0, next_up),
        )
    }
}

/// The larger of the signed distances to the two end planes
fn planes(data: &BentSectionStackData, skin: &Skin, p: V3) -> f64 {
    let above = p[1] - f64::from(data.highest);
    let below = if skin.line.is_bent() {
        let [way, y, z] = skin.line.after;
        let (s, c) = sin_cos64(f64::from(data.line.angle));
        let left = f64::from(data.line.start) - way - f64::from(data.lowest);
        (p[2] - z) * s - (p[1] - y) * c - left
    } else {
        f64::from(data.lowest) - p[1]
    };
    above.law_max(below)
}

/// Every condition that needs the numbers alone
fn check(data: &BentSectionStackData) -> Result<(), BentSectionStackError> {
    use BentSectionStackError as E;
    let l = data.line;
    let loose = [
        data.first,
        data.spacing,
        data.exponent,
        l.start,
        l.length,
        l.angle,
        l.ease,
        l.depth,
        data.lowest,
        data.highest,
        data.end_join,
        data.reach,
        data.inward,
        data.rest[0],
        data.rest[1],
    ];
    let of_rows = data
        .rows
        .iter()
        .flat_map(|r| [r.half_width, r.front, r.back, r.middle]);
    if !loose.into_iter().chain(of_rows).all(f32::is_finite) {
        return Err(E::NotFinite);
    }
    if data.rows.len() < 4 {
        return Err(E::TooFewRows {
            rows: data.rows.len(),
        });
    }
    if data.spacing <= 0.0 {
        return Err(E::Spacing {
            value: data.spacing,
        });
    }
    if !(2.0..=4.0).contains(&data.exponent) {
        return Err(E::Exponent {
            value: data.exponent,
        });
    }
    // held in every row, held at every height: the spline is a mean of three rows
    let bad = |r: &SectionRow| r.half_width <= 0.0 || r.middle <= r.back || r.middle >= r.front;
    if let Some(index) = data.rows.iter().position(bad) {
        return Err(E::Row { index });
    }
    if data.end_join <= 0.0 {
        return Err(E::EndJoin {
            value: data.end_join,
        });
    }
    let ends = E::Ends {
        lowest: data.lowest,
        highest: data.highest,
    };
    if data.lowest >= data.highest {
        return Err(ends);
    }
    if data.reach < data.end_join {
        return Err(E::Reach {
            least: data.end_join,
        });
    }
    if data.inward < 0.0 {
        return Err(E::Inward { value: data.inward });
    }
    for (end, rest) in data.rest.into_iter().enumerate() {
        if rest < 0.0 || 0.5 * f64::from(rest) >= f64::from(data.spacing) {
            return Err(E::Rest { end });
        }
    }
    if l.length <= 0.0 {
        return Err(E::BendLength { value: l.length });
    }
    if !(0.0..=std::f32::consts::PI).contains(&l.angle) {
        return Err(E::BendAngle { value: l.angle });
    }
    if l.ease < 0.0 || l.ease > l.length {
        return Err(E::BendEase { value: l.ease });
    }
    if l.angle > 0.0 {
        let radius = f64::from(l.length) / f64::from(l.angle);
        let front = largest_front(data);
        if radius <= front {
            return Err(E::BendTooTight {
                radius: radius as f32,
                front: front as f32,
            });
        }
        let ease = 0.5 * f64::from(l.ease);
        let foot = f64::from(l.start) - f64::from(l.length) - ease;
        if f64::from(data.highest) < f64::from(l.start) + ease || f64::from(data.lowest) > foot {
            return Err(ends);
        }
    }
    Ok(())
}

/// The largest front of all rows, measured from the line
fn largest_front(data: &BentSectionStackData) -> f64 {
    data.rows.iter().fold(f64::NEG_INFINITY, |m, r| {
        m.law_max(f64::from(r.front) - f64::from(data.line.depth))
    })
}

/// The bent body stays far enough under the end plane that closes its other end, for both planes
///
/// Along the soft line the height under a plane grows while the line has turned by less than a right angle from
/// it and falls after that, so the least one stands at the bend's first or last place or at the far end.
fn room(data: &BentSectionStackData, skin: &Skin) -> Result<(), BentSectionStackError> {
    if !skin.line.is_bent() {
        return Ok(());
    }
    let of = f64::from;
    let (start, ease) = (of(data.line.start), 0.5 * of(data.line.ease));
    let front = largest_front(data);
    let (s, c) = sin_cos64(of(data.line.angle));
    let [way, y, z] = skin.line.after;
    // from where the line is straight again down to the lower plane, and from the upper plane to the bend
    let left = start - way - of(data.lowest);
    let first = of(data.highest) - (start + ease);
    let under_upper = |down: f64| of(data.highest) - (y - down * c) - front * s;
    let over_lower = |up: f64| {
        let (dy, dz) = (start + ease + up - y, of(data.line.depth) - z);
        left + dy * c - dz * s - front * s
    };
    let height = first
        .law_min(under_upper(0.0))
        .law_min(under_upper(left))
        .law_min(left)
        .law_min(over_lower(0.0))
        .law_min(over_lower(first));
    let need = of(data.end_join) + of(data.inward);
    if height < need {
        return Err(BentSectionStackError::LeastHeight {
            height: height as f32,
            need: need as f32,
        });
    }
    Ok(())
}
