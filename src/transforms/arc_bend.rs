//! Arc bend: the child unchanged behind a start point, bent along an arc of set length, and
//! straight again beyond it.
//!
//! In the frame of the arc (`x` along the child at the start, `y` towards the centre, `z` across)
//! with length `L`, angle `θ`, curvature `κ = θ / L` and radius `R = 1 / κ`, a point is mapped back
//! to a position `s` along the child and a height `n` towards the centre:
//!
//! - behind the start (`x ≤ 0`): the point itself
//! - in the arc: `s` is the angle round the centre divided by `κ`, `n = R − r` with `r` the distance
//!   to the centre line
//! - beyond the end: the frame turned by `θ` at the arc's end, `s = L + a`, `a` the depth beyond it
//!
//! A point behind the start and beyond the end at once takes the smaller height.
//!
//! The arc stretches the child by `1 / q`, `q = κ r`, on its inner side, so the child's value alone
//! would be too large there. With `f` the child's value after the cut at the centre (`max(f, n − R)`)
//! and `m` the depth within which nothing is stretched (`r − R`, or the depth inside a straight part),
//! the value is `m + (q − κm)·w / (1 + κw)` for `w = |f| − m > 0`, `f` itself when `|f| ≤ m`, and never
//! more than `r`. It is at most the distance to the bent shape and its slope is at most 1, for a child
//! whose value is and whose slope is.
//!
//! The value is 0 on the centre line, where `f` is not: [`crate::eval::eval_scaled`] tells the line
//! from a surface beside it, and on the line itself no finite scale can.
//!
//! Range: the start's coordinates and the length go up to [`MOST_SIZE`] (1e30) and the radius from
//! [`LEAST_RADIUS`] (1e-6) to 1e30; [`ArcBend::new`], through which a stored bend is read too, refuses
//! anything else by name. Within that range, at a point whose coordinates are within 1e30, no step of
//! the arithmetic overflows: the largest is `κx`, `κy` ≤ 1e6 · 6e30. The value is then a number
//! wherever the child's is.
//!
//! Author: Moroya Sakamoto

use alice_det_math::{cos64, sin64, sqrt64};
use glam::{DVec3, Vec3};
use serde::{Deserialize, Serialize};

/// The largest angle [`ArcBend::new`] accepts, in radians (just under a half turn)
pub const MOST_ANGLE: f32 = 3.1;

/// The largest coordinate of the start, length and radius [`ArcBend::new`] accepts
pub const MOST_SIZE: f32 = 1e30;

/// The smallest radius [`ArcBend::new`] accepts
pub const LEAST_RADIUS: f32 = 1e-6;

/// The most boxes [`ArcBend::clears_centre`] looks at before it gives up
const MOST_BOXES: usize = 1 << 16;

/// Half the spacing of f32 at 1
const HALF_ULP: f32 = f32::EPSILON / 2.0;

/// An arc: where it starts, which way the child runs there, the side it bends towards, the length of
/// the arc and the angle it turns by
///
/// Only these five are stored; what the map derives from them is computed again on load
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(into = "ArcBendData")]
pub struct ArcBend {
    start: Vec3,
    along: Vec3,
    toward: Vec3,
    length: f32,
    angle: f32,
    /// angle / length, 0 for angle 0
    curvature: f32,
    /// length / angle, not used for angle 0
    radius: f32,
    /// Where the line through the start ends its arc, in the frame
    end: [f32; 2],
    /// Sine and cosine of the angle
    turn: [f32; 2],
}

/// The stored form of an [`ArcBend`]: checked again on load
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ArcBendData {
    /// Where the arc starts
    pub start: Vec3,
    /// The direction the child runs in at the start
    pub along: Vec3,
    /// The side the child bends towards
    pub toward: Vec3,
    /// Length of the arc, measured on the line through `start`, > 0 and at most [`MOST_SIZE`]
    pub length: f32,
    /// Angle the arc turns by, in radians, from 0 to [`MOST_ANGLE`]
    pub angle: f32,
}

/// Why an arc bend was refused
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArcBendError {
    /// A coordinate of the start point is not finite or beyond [`MOST_SIZE`]
    Start,
    /// A direction is not finite or zero, or the two are parallel
    Frame,
    /// The length is not a number, not positive or beyond [`MOST_SIZE`]
    Length,
    /// The angle is outside 0 to [`MOST_ANGLE`]
    Angle,
    /// The radius, length / angle, is outside [`LEAST_RADIUS`] to [`MOST_SIZE`]
    Curvature,
    /// The child is not proven empty beyond the centre of the arc, where it would be cut
    CutsChild,
}

impl std::fmt::Display for ArcBendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Start => "arc bend: the start point must be within 1e30 of 0 on each axis",
            Self::Frame => "arc bend: the directions must be finite, not zero and not parallel",
            Self::Length => "arc bend: the length must be > 0 and at most 1e30",
            Self::Angle => "arc bend: the angle must be from 0 to 3.1 rad",
            Self::Curvature => "arc bend: the radius, length / angle, must be from 1e-6 to 1e30",
            Self::CutsChild => {
                "arc bend: the child is not proven empty beyond the centre of the arc"
            }
        })
    }
}

impl std::error::Error for ArcBendError {}

/// The reader of a stored arc bend: `SdfNode::ArcBend`'s `bend` field reads through it
/// (`#[serde(deserialize_with)]`) rather than a `Deserialize` impl of [`ArcBend`], so the type has no
/// reader that code naming the type would reach. It reads [`ArcBendData`] and checks it again with
/// [`ArcBend::new`]
///
/// # Errors
///
/// The data does not parse, or [`ArcBend::new`] refuses it
#[allow(
    clippy::disallowed_methods,
    reason = "stored form other-type: the bend is read as a field of an SdfNode, whose stored tree goes through the tree loader's identifier check; this reads ArcBendData and checks it again"
)]
// ALLOW-UNWIRED: called by the derived Deserialize of SdfNode through #[serde(deserialize_with = "crate::transforms::arc_bend::deserialize_bend")] on the ArcBend variant's bend field (src/types/mod.rs), a string the guard does not read
pub(crate) fn deserialize_bend<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> Result<ArcBend, D::Error> {
    ArcBend::try_from(ArcBendData::deserialize(de)?).map_err(serde::de::Error::custom)
}

impl TryFrom<ArcBendData> for ArcBend {
    type Error = ArcBendError;
    fn try_from(d: ArcBendData) -> Result<Self, ArcBendError> {
        Self::new(d.start, d.along, d.toward, d.length, d.angle)
    }
}

impl From<ArcBend> for ArcBendData {
    fn from(b: ArcBend) -> Self {
        Self {
            start: b.start,
            along: b.along,
            toward: b.toward,
            length: b.length,
            angle: b.angle,
        }
    }
}

/// A point's place in the bend. The map, the value and the scale all read it from
/// [`ArcBend::place`], so they cannot choose different pieces
struct Place {
    piece: Piece,
    /// Along the child's direction at the start
    x: f32,
    /// Towards the centre
    y: f32,
    /// Distance to the centre line over the radius
    q: f32,
    /// Height towards the centre in the child
    n: f32,
    /// The distance within which nothing is stretched, >= 0
    clear: f32,
    /// The height above the centre in the straight part that was not taken; infinite where a point
    /// has only one place
    other: f32,
}

/// The part of the bend a point falls in, with what its position along the child is made from
enum Piece {
    Behind,
    /// `κx` and `1 − κy`
    Arc(f32, f32),
    /// The depth beyond the end
    Beyond(f32),
}

/// `v` as it is when its length is 1 to f32 rounding, else divided by its length; `None` when it is
/// zero or not finite. Keeping a unit vector as it is makes a loaded bend equal to the stored one
fn unit(v: Vec3) -> Option<DVec3> {
    let v = v.as_dvec3();
    let length = sqrt64(v.dot(v));
    if !length.is_finite() || length <= 0.0 {
        return None;
    }
    let kept = (length - 1.0).abs() <= f64::from(HALF_ULP);
    Some(if kept { v } else { v / length })
}

/// The part of `toward` square to the unit vector `along`, as a unit vector; `None` when there is
/// none. A pair that is square and unit to f32 rounding is kept, as in [`unit`]
fn square_to(along: DVec3, toward: Vec3) -> Option<DVec3> {
    let e = unit(toward)?;
    let lean = e.dot(along);
    if lean.abs() <= 2.0 * f64::from(HALF_ULP) {
        return Some(e);
    }
    let e = e - along * (lean / along.dot(along));
    let length = sqrt64(e.dot(e));
    // f32 directions that were meant to be parallel are apart by their rounding, about 1e-7
    (length > 1e-6).then(|| e / length)
}

impl ArcBend {
    /// An arc from `start`, where the child runs along `along`, towards `toward`
    ///
    /// The directions need not be unit or square: `along` is normalised and `toward` made square to
    /// it. Angle 0 leaves the child as it is.
    ///
    /// # Errors
    ///
    /// [`ArcBendError`], naming the parameter that is out of range
    pub fn new(
        start: Vec3,
        along: Vec3,
        toward: Vec3,
        length: f32,
        angle: f32,
    ) -> Result<Self, ArcBendError> {
        // false for a coordinate that is not a number
        if !start.abs().cmple(Vec3::splat(MOST_SIZE)).all() {
            return Err(ArcBendError::Start);
        }
        let along = unit(along).ok_or(ArcBendError::Frame)?;
        let toward = square_to(along, toward).ok_or(ArcBendError::Frame)?;
        if length.is_nan() || length <= 0.0 || length > MOST_SIZE {
            return Err(ArcBendError::Length);
        }
        if !(0.0..=MOST_ANGLE).contains(&angle) {
            return Err(ArcBendError::Angle);
        }
        let mut bend = Self {
            start,
            along: along.as_vec3(),
            toward: toward.as_vec3(),
            length,
            // -0 is 0
            angle: angle.abs(),
            curvature: 0.0,
            radius: 0.0,
            end: [length, 0.0],
            turn: [0.0, 1.0],
        };
        if !bend.is_straight() {
            let theta = f64::from(angle);
            let radius = f64::from(length) / theta;
            if !(f64::from(LEAST_RADIUS)..=f64::from(MOST_SIZE)).contains(&radius) {
                return Err(ArcBendError::Curvature);
            }
            bend.curvature = (theta / f64::from(length)) as f32;
            bend.radius = radius as f32;
            let (sin, cos) = (sin64(theta), cos64(theta));
            // 1 - cos as 2 sin²(θ/2), which keeps its digits at a small angle
            let half = sin64(theta / 2.0);
            bend.end = [(sin * radius) as f32, (2.0 * half * half * radius) as f32];
            bend.turn = [sin as f32, cos as f32];
        }
        Ok(bend)
    }

    /// Whether the angle is 0, exactly: the child is then used as it is, bit for bit
    pub(crate) const fn is_straight(&self) -> bool {
        self.angle == 0.0
    }

    fn place(&self, p: Vec3) -> Place {
        use crate::compiled::real::LawMinMax;
        let k = self.curvature;
        let d = p - self.start;
        let (x, y) = (d.dot(self.along), d.dot(self.toward));
        // q = hypot(κx, 1 - κy) over its larger component: squares of far points overflow
        let (kx, c) = (k * x, 1.0 - k * y);
        let (hi, lo) = if kx.abs() >= c.abs() {
            (kx.abs(), c.abs())
        } else {
            (c.abs(), kx.abs())
        };
        let q = if hi > 0.0 {
            let t = lo / hi;
            hi * (1.0 + t * t).sqrt()
        } else {
            hi
        };
        // R - r, without the difference of two large numbers
        let inward = y * ((2.0 - k * y) / (1.0 + q)) - x * (kx / (1.0 + q));
        let [sin, cos] = self.turn;
        let (dx, dy) = (x - self.end[0], y - self.end[1]);
        let past = dx * cos + dy * sin;
        let height = dy * cos - dx * sin;
        let (behind, beyond) = (x <= 0.0, past >= 0.0);
        let (piece, n, depth) = if behind && !(beyond && height < y) {
            (Piece::Behind, y, -x)
        } else if beyond {
            (Piece::Beyond(past), height, past)
        } else {
            (Piece::Arc(kx, c), inward, 0.0)
        };
        Place {
            piece,
            x,
            y,
            q,
            n,
            clear: depth.law_max(-inward).law_max(0.0),
            other: if behind && beyond {
                y.law_max(height) - self.radius
            } else {
                f32::INFINITY
            },
        }
    }

    /// The point the child is evaluated at
    #[must_use]
    pub fn back(&self, p: Vec3) -> Vec3 {
        if self.is_straight() {
            return p;
        }
        let at = self.place(p);
        let s = match at.piece {
            Piece::Behind => return p,
            Piece::Arc(kx, c) => alice_det_math::atan2(kx, c) / self.curvature,
            Piece::Beyond(past) => self.length + past,
        };
        p + self.along * (s - at.x) + self.toward * (at.n - at.y)
    }

    /// The value at `p`, from the child's value at the point [`Self::back`] gives
    #[must_use]
    pub fn finish(&self, child: f32, p: Vec3) -> f32 {
        self.finish_scaled(child, p).0
    }

    /// The value at `p` and its scale: what the child's distance is of it, 1 where either is 0
    #[must_use]
    pub fn finish_scaled(&self, child: f32, p: Vec3) -> (f32, f32) {
        use crate::compiled::real::LawMinMax;
        if self.is_straight() {
            return (child, 1.0);
        }
        let at = self.place(p);
        // beyond the centre the child has no place: it is cut there
        let above = at.n - self.radius;
        // a comparison, not a maximum: a child that is not a number stays one
        let f = if child < above { above } else { child };
        let far = at.q / self.curvature;
        let over = f.abs() - at.clear;
        let mut v = f;
        if above >= 0.0 {
            if far < f {
                v = far;
            }
        } else if over > 0.0 {
            let left = (at.q - self.curvature * at.clear).law_max(0.0);
            // over / (1 + κ over), finite for a child that overflowed
            let d = at.clear + left / (1.0 / over + self.curvature);
            v = if f < 0.0 { -d } else { d };
        }
        if at.other < v {
            v = at.other;
        }
        let scale = if v == 0.0 || f == 0.0 {
            1.0
        } else {
            (f.abs() / v.abs()).law_min(f32::MAX)
        };
        (v, scale)
    }

    /// What rounding can add to the difference of two values within `r` of `c`
    pub(crate) fn rounding(&self, c: Vec3, r: f32) -> f32 {
        let extent = c.length() + self.start.length() + r;
        8.0 * HALF_ULP * extent * (1.0 + self.curvature * extent)
    }

    /// Whether `child` is proven empty beyond the centre of the arc inside `bounds`
    ///
    /// The box is halved, up to 65,536 boxes, until the child's interval over every box that reaches
    /// the centre plane is above 0. `false` means not proven
    pub(crate) fn clears_centre(
        &self,
        child: &crate::types::SdfNode,
        bounds: crate::types::Aabb,
    ) -> bool {
        use crate::interval::{eval_interval, Vec3Interval};
        if self.is_straight() {
            return true;
        }
        let (min, max) = (bounds.min, bounds.max);
        if !min.is_finite() || !max.is_finite() || !min.cmple(max).all() {
            return false;
        }
        let mut open = vec![(min, max)];
        for _ in 0..MOST_BOXES {
            let Some((lo, hi)) = open.pop() else {
                return true;
            };
            let (middle, half) = (lo * 0.5 + hi * 0.5, hi * 0.5 - lo * 0.5);
            let height = (middle - self.start).dot(self.toward);
            if height + half.dot(self.toward.abs()) < self.radius
                || eval_interval(child, Vec3Interval::from_bounds(lo, hi)).lo > 0.0
            {
                continue;
            }
            if height > self.radius && crate::eval::eval(child, middle) <= 0.0 {
                return false;
            }
            let axis = if half.x >= half.y && half.x >= half.z {
                0
            } else if half.y >= half.z {
                1
            } else {
                2
            };
            let cut = middle[axis];
            if !(lo[axis] < cut && cut < hi[axis]) {
                return false;
            }
            let (mut first, mut second) = (hi, lo);
            first[axis] = cut;
            second[axis] = cut;
            open.push((lo, first));
            open.push((second, hi));
        }
        false
    }

    /// The values a shader is written with
    #[cfg(any(feature = "glsl", feature = "hlsl", feature = "gpu"))]
    pub(crate) const fn derived(&self) -> Derived {
        Derived {
            curvature: self.curvature,
            radius: self.radius,
            end: self.end,
            turn: self.turn,
        }
    }

    /// Where the arc starts
    #[must_use]
    pub const fn start(&self) -> Vec3 {
        self.start
    }

    /// The direction the child runs in at the start
    #[must_use]
    pub const fn along(&self) -> Vec3 {
        self.along
    }

    /// The side the child bends towards
    #[must_use]
    pub const fn toward(&self) -> Vec3 {
        self.toward
    }

    /// Length of the arc
    #[must_use]
    pub const fn length(&self) -> f32 {
        self.length
    }

    /// Angle the arc turns by, in radians
    #[must_use]
    pub const fn angle(&self) -> f32 {
        self.angle
    }
}

/// What [`ArcBend`] computes from its parameters
#[cfg(any(feature = "glsl", feature = "hlsl", feature = "gpu"))]
pub(crate) struct Derived {
    pub(crate) curvature: f32,
    pub(crate) radius: f32,
    pub(crate) end: [f32; 2],
    pub(crate) turn: [f32; 2],
}
