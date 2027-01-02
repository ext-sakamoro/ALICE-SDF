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
//! each plane by its own `reach`; the rows may still change there, but not where it ends.
//!
//! # Past the rim
//!
//! Straight past the rim the sign of `d` changes while `d` is near 0 and `p` is at least the reach `r`. From
//! `r = k` on the join takes `p` alone there and `v` has no step. A shorter reach leaves a step of
//! `k (1 − r/k)³/6`. It is allowed up to `r 2⁻²⁴`, which is between half and one last place of the value there
//! at any scale: `r` from about `0.99292 k` on. A shorter one is refused.
//!
//! With [`SoftFar`] what that form adds counts against the reach, and the step is allowed up to one last place of
//! the body's largest height `M`, at most `M 2⁻²³`. Near the rim that can be many last places of the value.
//!
//! The estimate over a box adds the step. The value stays below the distance to the body: just past the rim
//! the rounded edge lies more than `0.1 k` farther away than `p`, and the step is under `10⁻⁷ k`. Farther out that
//! margin shrinks as `k²/2p`; it stays over the step up to a `p` of some million `k`, where one last place of the
//! value is itself about `k`. With [`SoftFar`] the step is at most `M 2⁻²³`, and the margin stays over it up to a `p`
//! of `k² 2²²/M`.
//!
//! One section is `|x/w|^P + |(z − c)/H|^P = 1`, `H` the way from the middle `c` to the front or the back. Between
//! the rows the four numbers follow a uniform quadratic B-spline. The line lies in the plane `x = 0`, runs
//! along Y at `z = depth` and bends towards `+Z` below the height `start`.
//!
//! # Slope
//!
//! A distance to a set has slope 1 whatever the set is, `p` is the larger of two slopes of 1, and the weights of
//! `C` are not negative and add to 1: the slope is 1, and nothing is divided. With [`SoftFar`] it is a little more,
//! worked out from that form's own numbers and given by [`BentSectionStack::slope`].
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
//! Two kinds of body are refused because these numbers can't resolve them: sections too wide for the body's
//! height ([`BentSectionStackError::Resolution`]) and a skin too steep for it
//! ([`BentSectionStackError::Steep`]). On both, one last place of an angle or a height moves the skin farther than
//! the error the search allows itself: it wouldn't come back in any useful time, and the distance would be wrong
//! as well.
//!
//! # When a place takes too much work
//!
//! The search ends for every body that is taken, but where very much skin is equally near it can be long. After
//! `2²⁴` patches for one place it stops. The value there is a bound, not the distance: it is never larger in size
//! than the true value and never has the wrong sign, and it is 0 where the sign isn't known. [`BentSectionStack::eval_counted`]
//! says when that happened. A 0 reads as skin, so a ray or a collision stops there; an offset or a shell put on
//! such a value can make skin where there is none. The interval of a box says everything where its middle stopped,
//! but not through `SdfNode::GridWarp` and `SdfNode::BellPull`, which work out theirs from one value of the whole
//! tree below them: there it can be too narrow. The number stands at least three times over the largest count
//! over the recorded bodies.
//!
//! Author: Moroya Sakamoto
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

pub mod line;
mod search;
mod skin;
mod soft;

use alice_det_math::sin_cos64;
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::compiled::real::LawMinMax;
use crate::interval::{next_down, next_up};
use search::Tree;
use skin::{Skin, V3};
use soft::Soft;
use std::cell::RefCell;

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
#[serde(deny_unknown_fields)]
pub struct SoftFar {
    /// Width of the soft change-over between places equally near
    pub width: f32,
    /// Distance at which it starts to come in
    pub from: f32,
    /// Distance at which it counts alone
    pub full: f32,
    /// The longest step of the sum's net along the skin, at most four widths
    pub spacing: f32,
    /// The radius the law takes for the skin's tightest curving, on either side, and for the distance at which two
    /// parts of the skin may be equally near: at least two widths. It is stated, never found: making the stack only
    /// checks that it fits, so the value doesn't hang on how finely the check looks
    pub radius: f32,
}

/// The parameters of a [`BentSectionStack`], and its stored form: checked again on load
///
/// A stored form with a name this one doesn't know is refused: left out in silence, the shape would be another.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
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
    /// How far the sections run on past the lower and the upper plane. Each is at least `end_join`, or so little
    /// under it (about 0.7 percent) that the step left in the value past the rim is at most one last place of it.
    /// With `soft` what that form adds counts against the reach, and the step can be up to one last place of the
    /// body's largest height
    pub reach: [f32; 2],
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
    /// The sections end so far within the end join that past the rim a step over one last place of the value
    /// would be left. With the soft form: a step over the last place of the body's largest height, or rows that still
    /// change within 18 of its widths before the rim
    Reach {
        /// 0 the lower end, 1 the upper one
        end: usize,
        /// The least reach these numbers need
        least: f32,
    },
    /// The length later operations may go inward is below 0
    Inward {
        /// The length
        value: f32,
    },
    /// The rest is below 0 or reaches the next knot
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
    /// The sections are so wide for the body's height that one last place of an angle moves the skin farther than
    /// the search's error, a share of the height
    Resolution {
        /// The largest size across the line, or the line's depth
        size: f32,
        /// The body's height
        height: f32,
    },
    /// The skin moves so fast over the height that one last place of a height moves it farther than the search's
    /// error. The distance would be wrong as well, not only slow to find
    Steep {
        /// The bound on how far the skin moves for each unit of height
        rate: f32,
        /// The largest rate these heights allow
        most: f32,
    },
    /// The soft form's lengths aren't above 0 and in order, its net is too coarse, or its radius is under two widths
    SoftFar {
        /// The first number that fails
        value: f32,
    },
    /// The soft form starts too near for its width `k`, its stated radius `R` and the spacing of its net: the distance
    /// can't be shown to stand in for the value up to two widths from the skin or past a rim; or the change-over could
    /// make the value steeper than named. With `h(v) = v − k ln(1 + v/k) + k ln(1 + v/R)` the start past a rim needs
    /// `h(from) ≥ (k/2)(1 + ln 4π) + k ln(sinh a/a)`, `a = spacing/(2k)`: behind a flat skin 3.20 widths on a fine
    /// net, 3.97 on the coarsest
    SoftStart {
        /// The distance at which it starts
        from: f32,
    },
    /// The skin curves more tightly than the soft form's stated radius. The check looks at places, so `allows` is
    /// what it found less a fixed share; it says what the curving allows, not that this radius will be accepted
    Curving {
        /// The stated radius
        stated: f32,
        /// The largest radius the curving allows
        allows: f32,
    },
    /// Two parts of the skin are equally near at less than the stated radius. Found by the longer of the two
    /// searches, after the curving has passed
    Apart {
        /// The stated radius
        stated: f32,
        /// A radius that passes this check, a fixed share under the distance found
        nearest: f32,
    },
    /// The soft form isn't full yet at a place with two parts of the skin equally near, or at a centre of the skin's
    /// curving. A radius that fits doesn't help here: `full` has to be smaller. Such places are searched from a net
    /// of a quarter of a piece by 3.75° of angle, so an accepted stack isn't proven free of them
    Sheet {
        /// The distance from the skin to the nearest such place
        distance: f32,
        /// The least soft value at such a place; `full` has to lie under it
        value: f32,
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
            Self::Reach { end, least } => {
                write!(
                    f,
                    "end {end}: the sections must run on by at least {least}, a shorter end leaves the value a \
                     step over its last place"
                )
            }
            Self::Inward { value } => write!(f, "the length inward {value} must not be below 0"),
            Self::Rest { end } => write!(
                f,
                "end {end}: the rest must not be below 0 nor reach the next knot"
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
            Self::Resolution { size, height } => write!(
                f,
                "too wide for its height: a size of {size} across over a height of {height}"
            ),
            Self::Steep { rate, most } => write!(
                f,
                "too steep: the skin moves by up to {rate} for each unit of height, at most {most} can be resolved"
            ),
            Self::SoftFar { value } => write!(f, "the soft form refuses the length {value}"),
            Self::SoftStart { from } => write!(
                f,
                "the soft form starts at {from}, too near for its width and radius"
            ),
            Self::Curving { stated, allows } => write!(
                f,
                "the soft form's radius {stated} is refused: the curving allows up to {allows}"
            ),
            Self::Apart { stated, nearest } => write!(
                f,
                "the soft form's radius {stated} is refused: two parts of the skin lie nearer, {nearest} fits"
            ),
            Self::Sheet { distance, value } => write!(
                f,
                "two parts of the skin are equally near at {distance}: the soft form has to be full before {value}"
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
}

/// The most patches the search looks at for one place
const MOST_PATCHES: u64 = 1 << 24;

/// The value at a place and what it took
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CountedValue {
    /// The value
    pub value: f32,
    /// How many patches of the skin were looked at
    pub patches: u64,
    /// The search stopped at its limit: `value` is a bound, not the distance. It is never larger in size than the
    /// true value, never has the wrong sign, and is 0 where the sign isn't known
    pub stopped: bool,
}

/// A checked bent stack of sections: the law of `SdfNode::BentSectionStack`
#[derive(Clone, Serialize)]
#[serde(into = "BentSectionStackData")]
pub struct BentSectionStack {
    data: BentSectionStackData,
    built: Arc<Built>,
    soft: Option<Arc<Soft>>,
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
pub fn deserialize_stack<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> Result<Box<BentSectionStack>, D::Error> {
    shared(BentSectionStackData::deserialize(de)?)
        .map(Box::new)
        .map_err(serde::de::Error::custom)
}

thread_local! {
    /// The stacks of the document being opened, none outside of one
    static OPENED: RefCell<Option<Vec<BentSectionStack>>> = const { RefCell::new(None) };
}

/// Opens one document: equal stacks in it are checked once and shared. Nothing is kept afterwards, whichever way
/// `read` ends; a document opened within another belongs to the outer one
pub fn opening<T>(read: impl FnOnce() -> T) -> T {
    struct Close(bool);
    impl Drop for Close {
        fn drop(&mut self) {
            if self.0 {
                OPENED.with(|o| *o.borrow_mut() = None);
            }
        }
    }
    let outermost = OPENED.with(|o| {
        let mut o = o.borrow_mut();
        let none = o.is_none();
        if none {
            *o = Some(Vec::new());
        }
        none
    });
    let _close = Close(outermost);
    read()
}

/// The stack of these numbers, taken from the document being opened where it already holds one with the same bits
fn shared(data: BentSectionStackData) -> Result<BentSectionStack, BentSectionStackError> {
    let known = OPENED.with(|o| {
        let o = o.borrow();
        o.as_ref()
            .and_then(|all| all.iter().find(|s| same_bits(&s.data, &data)).cloned())
    });
    if let Some(stack) = known {
        return Ok(stack);
    }
    let stack = BentSectionStack::from_data(data)?;
    OPENED.with(|o| {
        if let Some(all) = o.borrow_mut().as_mut() {
            all.push(stack.clone());
        }
    });
    Ok(stack)
}

/// Every stored number of the one has the bits of the other's. No field is left out: each is named here
fn same_bits(a: &BentSectionStackData, b: &BentSectionStackData) -> bool {
    fn bits(data: &BentSectionStackData) -> impl Iterator<Item = u32> + '_ {
        let BentSectionStackData {
            rows,
            first,
            spacing,
            exponent,
            line,
            lowest,
            highest,
            end_join,
            reach,
            inward,
            rest,
            soft,
        } = data;
        let BentLine {
            start,
            length,
            angle,
            ease,
            depth,
        } = *line;
        let loose = [
            *first, *spacing, *exponent, start, length, angle, ease, depth, *lowest, *highest,
            *end_join, reach[0], reach[1], *inward, rest[0], rest[1],
        ];
        let soft = soft.map(|s| {
            let SoftFar {
                width,
                from,
                full,
                spacing,
                radius,
            } = s;
            [width, from, full, spacing, radius]
        });
        let rows = rows.iter().flat_map(|r| {
            let SectionRow {
                half_width,
                front,
                back,
                middle,
            } = *r;
            [half_width, front, back, middle]
        });
        loose
            .into_iter()
            .chain(soft.into_iter().flatten())
            .chain(rows)
            .map(f32::to_bits)
    }
    a.rows.len() == b.rows.len() && a.soft.is_some() == b.soft.is_some() && bits(a).eq(bits(b))
}

impl BentSectionStack {
    /// Checks the parameters and works out what the value needs
    ///
    /// With `soft` the check is that of [`Self::soften_far`]: it can take seconds, a refusal most of all. Make the
    /// stack once and copy it; this isn't for calling in every frame.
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
            built: Arc::new(Built { skin, tree }),
            soft: None,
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
    /// worked out from the width and the stated radius. From `full` on only the soft value counts.
    ///
    /// The radius is stated and only checked: the skin nowhere curves more tightly, on either side, and no two parts
    /// of it are equally near closer than that. The check looks at a net of places and narrows round the best ones,
    /// so an accepted stack isn't proven free of a tighter place between them. [`Self::tightest_radius`] tells
    /// beforehand what the curving allows.
    ///
    /// Checking takes time, a refusal most of all: it can take seconds. Make the stack once and copy it; this isn't
    /// for calling in every frame. A copy isn't checked again, and equal stacks in one stored tree are checked once.
    ///
    /// # Errors
    ///
    /// In the order they are looked at: [`BentSectionStackError::NotFinite`];
    /// [`BentSectionStackError::SoftFar`] for lengths out of order, a net too coarse or a radius under two widths;
    /// [`BentSectionStackError::Rest`] where the rows stop dead while they still change;
    /// [`BentSectionStackError::SoftStart`] where it starts too near past a rim;
    /// [`BentSectionStackError::Reach`] where the sections end too soon for the sum;
    /// [`BentSectionStackError::Curving`] where the skin curves more tightly than the radius;
    /// [`BentSectionStackError::SoftStart`] again where it starts too near for its width and radius elsewhere;
    /// [`BentSectionStackError::Apart`] where two parts of the skin lie nearer than the radius;
    /// [`BentSectionStackError::Sheet`] where the soft form comes in too late
    pub fn soften_far(self, soft: SoftFar) -> Result<Self, BentSectionStackError> {
        use BentSectionStackError as E;
        let SoftFar {
            width,
            from,
            full,
            spacing,
            radius,
        } = soft;
        if ![width, from, full, spacing, radius]
            .iter()
            .all(|v| v.is_finite())
        {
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
        if f64::from(radius) < 2.0 * f64::from(width) {
            return Err(E::SoftFar { value: radius });
        }
        let Self {
            mut data, built, ..
        } = self;
        let n = data.rows.len();
        for (end, pair) in [(0, [0, 1]), (1, [n - 1, n - 2])] {
            if data.rest[end] == 0.0 && data.rows[pair[0]] != data.rows[pair[1]] {
                return Err(E::Rest { end });
            }
        }
        let made = Soft::new(soft, &data, &built.skin, &built.tree, &|p| {
            planes(&data, &built.skin, p)
        })?;
        data.soft = Some(soft);
        Ok(Self {
            data,
            built,
            soft: Some(Arc::new(made)),
        })
    }

    /// The checked parameters
    #[must_use]
    pub const fn data(&self) -> &BentSectionStackData {
        &self.data
    }

    /// The value at a place
    ///
    /// Where the search stops at its limit this is a bound, see [`Self::eval_counted`]
    #[must_use]
    pub fn eval(&self, point: Vec3) -> f32 {
        self.eval_counted(point).value
    }

    /// The value at a place, how many patches it took, and whether the search stopped at its limit
    #[must_use]
    pub fn eval_counted(&self, point: Vec3) -> CountedValue {
        self.within(point, MOST_PATCHES)
    }

    /// The value with at most `most` patches, 1 or more
    fn within(&self, point: Vec3, most: u64) -> CountedValue {
        if !point.is_finite() {
            // no place: the length says so (infinite, or not a number)
            return CountedValue {
                value: point.length(),
                patches: 0,
                stopped: false,
            };
        }
        // the two sides are one formula
        let p = [
            f64::from(point.x.abs()),
            f64::from(point.y),
            f64::from(point.z),
        ];
        let Built { skin, tree } = &*self.built;
        let near = tree.nearest(skin, p, most);
        let e = planes(&self.data, skin, p);
        let k = f64::from(self.data.end_join);
        let value = if near.stopped {
            match &self.soft {
                None => bound(near.distance, e, k),
                // the soft value can pass the distance near a rim. The join is never under either of its two values
                Some(_) => e.law_max(0.0),
            }
        } else {
            let d = if near.outside {
                near.distance
            } else {
                -near.distance
            };
            let d = self.soft.as_ref().map_or(d, |s| s.value(skin, p, d));
            closed(d, e, k)
        };
        CountedValue {
            value: value as f32,
            patches: near.patches,
            stopped: near.stopped,
        }
    }

    /// The bound on the value's slope, apart from the steps past the rims
    ///
    /// A step is at most one last place of the value there, with a soft form up to one of the body's largest
    /// height. See [`BentSectionStackData::reach`]
    #[must_use]
    pub fn slope(&self) -> f32 {
        self.soft.as_ref().map_or(1.0, |s| s.slope)
    }

    /// The tightest radius of the skin's curving on either side, found by a search on the whole skin. It is never the
    /// stated one of a soft form
    #[must_use]
    pub fn tightest_radius(&self) -> f32 {
        self.soft
            .as_ref()
            .map_or_else(|| soft::least_radius(&self.built.skin), |s| s.found) as f32
    }

    /// The value's steps past both rims, added; 0 where the sections run on by the join's width.
    ///
    /// A section is convex, so a straight way enters and leaves the tube past one rim at most once each, and the
    /// two steps have opposite signs: what is left between two places is at most one step for each end
    pub(crate) fn steps(&self) -> f32 {
        let [low, high] = self.data.reach;
        let sum = self.soft.as_ref().map_or_else(
            || step_past_rim(low, self.data.end_join) + step_past_rim(high, self.data.end_join),
            |s| s.steps_past[0] + s.steps_past[1],
        );
        if sum > 0.0 {
            next_up(sum as f32)
        } else {
            0.0
        }
    }

    /// Lower and upper corner of a box that holds every place with a value up to `delta`
    pub(crate) fn around(&self, delta: f32) -> (Vec3, Vec3) {
        let data = &self.data;
        // The join only adds to the larger of its two values, so a place with a value up to `delta` lies at most
        // `delta` past an end plane and has skin within `held`. That skin lies at most `delta + held` past the
        // plane, and the rows may still change there: the box is that of the skin up to those heights, grown by
        // `held`. The soft value stands under the distance by at most `width ln(skin/(2π width²))`, under
        // 36 widths for any skin smaller than `2π e^36` squared widths
        let most = if delta > 0.0 { f64::from(delta) } else { 0.0 };
        let held = match data.soft {
            Some(s) if delta > 0.0 => {
                most + 2.0 * soft::REACH * f64::from(s.width) + f64::from(s.full)
            }
            _ => most,
        };
        let past = held + most;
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

/// Between half and one last place of a 32-bit number, as a share of it
const LAST_PLACE: f64 = 1.0 / 16_777_216.0;

/// The least reach as a share of the join's width: the root of `(1 - q)^3 / 6 = q 2^-24`, rounded up. Only the
/// refusal names it; the condition itself is what decides
const LEAST_REACH: f64 = 0.992_918_667_123_3;

/// The skin's signed distance `d` closed by the end planes' `e`: their larger one, joined over the width `k`
///
/// It never falls as `d` grows: its rate is between 0 and 1
fn closed(d: f64, e: f64, k: f64) -> f64 {
    let h = (1.0 - (d - e).abs() / k).law_max(0.0);
    d.law_max(e) + k * h * h * h / 6.0
}

/// The value when the search has stopped with skin at `best`.
///
/// The nearest skin is at most that far, but the place found isn't proven to be the nearest, so neither is its
/// side: the signed distance is anywhere in `[-best, best]`. `closed` never falls, so the true value is at least
/// that of `-best`. If that is above 0 it is the bound. Otherwise 0 is among the possible values, or the
/// sign isn't known, and 0 is what is left. A lower bound on the distance would change nothing while the side is
/// open: the values of `-best` and `best` are the ends either way.
fn bound(best: f64, e: f64, k: f64) -> f64 {
    closed(-best, e, k).law_max(0.0)
}

/// The step the join leaves in the value past the rim, where the skin's distance changes its sign
fn step_past_rim(reach: f32, join: f32) -> f64 {
    let k = f64::from(join);
    let h = (1.0 - f64::from(reach) / k).law_max(0.0);
    k * h * h * h / 6.0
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
        data.reach[0],
        data.reach[1],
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
    // where the sections end: sums in the numbers' own width, as the skin takes them
    let ends = [data.lowest - data.reach[0], data.highest + data.reach[1]];
    if !ends.into_iter().all(f32::is_finite) {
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
    let short = |r: &f32| step_past_rim(*r, data.end_join) > f64::from(*r) * LAST_PLACE;
    if let Some(end) = data.reach.iter().position(short) {
        return Err(E::Reach {
            end,
            least: next_up((f64::from(data.end_join) * LEAST_REACH) as f32),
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
    resolved(data)
}

/// The largest width over height, and the largest rate times height over height, that 64-bit numbers resolve
const FINEST: f64 = 16_777_216.0;

/// The search may halve a patch as finely as it needs to
///
/// It leaves a patch out at the latest when three times its loss is within `δ = 10⁻⁶ H`, `H` the body's height, and
/// halves the side with the larger loss. So a side is only halved while its own loss is over `δ/6`.
///
/// - Round: with `W` the largest size across, the skin's rate over the angle is at most `4.8 W`, and with the
///   shares of the second rates the loss is at most `15 W v` for a half size `v`. So `v ≥ δ/90W`, and
///   `W ≤ 2²⁴ H` keeps that over `6.6·10⁻¹⁶`. The angles near `π/2` lie `1.2·10⁻¹⁶` from half to half
/// - Up: with `A` the rate below the loss is at most `5.1 A u`. So `u ≥ δ/31A`, and `A Y ≤ 2²⁴ H` keeps that over
///   `1.9·10⁻¹⁵ Y`, with `Y` the largest height. The heights there lie `1.1·10⁻¹⁶ Y` from half to half
///
/// A child is half as large and still over both, so no patch is its own child. Without this the count doubles
/// with every halving that no longer moves the middle.
fn resolved(data: &BentSectionStackData) -> Result<(), BentSectionStackError> {
    let of = f64::from;
    let l = data.line;
    let depth = of(l.depth);
    let height = of(data.highest) - of(data.lowest);
    let across = data.rows.iter().fold(depth.abs(), |m, r| {
        m.law_max(of(r.half_width))
            .law_max((of(r.front) - depth).abs())
            .law_max((of(r.back) - depth).abs())
    });
    if across > FINEST * height {
        return Err(BentSectionStackError::Resolution {
            size: across as f32,
            height: height as f32,
        });
    }
    let change = data.rows.windows(2).fold(0.0_f64, |m, pair| {
        let by = |a: f32, b: f32| (of(b) - of(a)).abs();
        m.law_max(by(pair[0].half_width, pair[1].half_width))
            .law_max(by(pair[0].front, pair[1].front))
            .law_max(by(pair[0].back, pair[1].back))
            .law_max(by(pair[0].middle, pair[1].middle))
    });
    let bend = if l.angle > 0.0 {
        across * of(l.angle) / of(l.length)
    } else {
        0.0
    };
    let rate = 1.0 + change / of(data.spacing) + bend;
    // a bend starts and ends between the two
    let farthest = (of(data.lowest) - of(data.reach[0]))
        .abs()
        .law_max((of(data.highest) + of(data.reach[1])).abs());
    if rate * farthest > FINEST * height {
        return Err(BentSectionStackError::Steep {
            rate: rate as f32,
            most: (FINEST * height / farthest) as f32,
        });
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
