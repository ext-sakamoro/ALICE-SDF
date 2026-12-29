//! A turn about an upright axis, or a nod about a level one, whose amount comes in between two heights.
//!
//! ```text
//! W = S((y − from) / (to − from)),   S(u) = u²(3 − 2u), held at 0 and 1
//! place' = R(−angle W) (place − centre) + centre,   value = child(place')
//! ```
//!
//! Below `from` the child stands as it is, above `to` it is turned by the whole angle. The rate of `S` starts
//! and ends at 0, so the skin has no corner at either height. Both axes read the height of the place itself:
//! a nod with a turn put on it (`child.nod.turn`) turns first and nods second, at one height.
//!
//! # Slope
//!
//! The map is a rotation times `I + h eᵧᵀ`. With `r = 1.5 |angle| / (to − from)`, the largest rate:
//!
//! - level axis: the part of `h` along y is at most `p = r · (largest |z − cz|)`, across it `q = r · (largest |y − cy|)`
//! - upright axis: `p = 0`, `q = r · (largest distance from the axis)`
//!
//! and the largest stretch is `√((T + √(T² − 4D²)) / 2)`, `D = 1 + p`, `T = D² + q² + 1`.
//!
//! The distances are those of a PLACE whose height lies in the stretch, not the child's own: a nod carries
//! the child forward. [`RotationByHeightLaw::places`] computes them from the child's box.
//!
//! # Folds
//!
//! The determinant of the map is `1 + A'(y) (z − cz)` for a level axis, `A' = angle S'/(to − from)` with its
//! sign, and 1 for an upright one. Of the heights that send a place to one point of the child, two neighbours
//! can't both have it above 0; so where it is above 0 at every place of the child no point is met twice. Where
//! it isn't, the skin may fold over itself. The sign of the depth matters: on the side the child is carried to
//! the heights open, on the other they close.
//!
//! [`RotationByHeightLaw::places`] gives a lower bound of it: in each piece of the stretch the least product of
//! the ranges of `A'` and of the depth there. The node is refused when that isn't above 0, when it is built and
//! when it is read back.
//!
//! Author: Moroya Sakamoto

use std::sync::Arc;

use alice_det_math::{hypot64, sin_cos64, sqrt64};
use glam::{DVec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::compiled::real::LawMinMax;
use crate::interval::{next_down, next_up, Interval, Vec3Interval};
use crate::types::SdfNode;

/// The pieces the stretch is cut into to find how far its places reach
const PIECES: u32 = 64;

/// The axis a [`RotationByHeight`] turns about, through its centre
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HeightAxis {
    /// About X: y goes towards z (a nod)
    Level,
    /// About Y: z goes towards x (a turn)
    Upright,
}

/// The parameters of a [`RotationByHeightLaw`], and its stored form: checked again on load
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RotationByHeight {
    /// What it turns about
    pub axis: HeightAxis,
    /// A point of the axis
    pub centre: Vec3,
    /// The whole angle, in radians
    pub angle: f32,
    /// The height it begins at
    pub from: f32,
    /// The height it is reached at, above `from`
    pub to: f32,
}

/// Why a rotation by height was refused
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RotationByHeightError {
    /// A number is not finite
    NotFinite,
    /// The second height is not above the first
    Heights {
        /// Where it begins
        from: f32,
        /// Where it should be reached
        to: f32,
    },
    /// No box is known that holds the child, so neither its slope nor a fold can be told
    NoBox,
    /// The nod would fold the child over itself
    Folds {
        /// The least rate at which the height of a place maps back; it has to stay above 0
        least: f32,
    },
}

impl std::fmt::Display for RotationByHeightError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFinite => f.write_str("rotation by height: every number must be finite"),
            Self::Heights { from, to } => write!(
                f,
                "rotation by height: the second height {to} must be above the first {from}"
            ),
            Self::NoBox => {
                f.write_str("rotation by height: no box is known that holds the child")
            }
            Self::Folds { least } => write!(
                f,
                "rotation by height: the nod folds the child over itself, the height maps back at a rate down to {least}"
            ),
        }
    }
}

impl std::error::Error for RotationByHeightError {}

/// A checked [`RotationByHeight`]: the law of `SdfNode::RotationByHeight`
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(into = "RotationByHeight")]
pub struct RotationByHeightLaw {
    data: RotationByHeight,
    /// `1 / (to − from)`
    inv: f32,
}

impl From<RotationByHeightLaw> for RotationByHeight {
    fn from(r: RotationByHeightLaw) -> Self {
        r.data
    }
}

/// The reader of a stored node: it reads the child and [`RotationByHeight`] and checks both together
///
/// # Errors
///
/// The data does not parse, or [`RotationByHeightLaw::of`] refuses it
#[allow(
    clippy::disallowed_methods,
    reason = "stored form other-type: read as a variant of an SdfNode, whose stored tree goes through the tree loader's identifier check; this reads the child and RotationByHeight and checks them again"
)]
// ALLOW-UNWIRED: called by the derived Deserialize of SdfNode through #[serde(deserialize_with)] on the RotationByHeight variant (src/types/mod.rs), a string the guard does not read
pub(crate) fn deserialize_node<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> Result<(Arc<SdfNode>, RotationByHeightLaw), D::Error> {
    #[derive(Deserialize)]
    struct Stored {
        child: Arc<SdfNode>,
        law: RotationByHeight,
    }
    let Stored { child, law } = Stored::deserialize(de)?;
    let law = RotationByHeightLaw::of(&child, law).map_err(serde::de::Error::custom)?;
    Ok((child, law))
}

/// What the places of a turned child fill
#[derive(Debug, Clone, Copy)]
pub(crate) struct Places {
    /// A box that holds them all
    pub(crate) lo: Vec3,
    pub(crate) hi: Vec3,
    /// Inside the stretch: the largest distance from the axis along y and across it (for an upright axis
    /// along y 0, across it the distance from the axis)
    along: f64,
    across: f64,
    /// A lower bound of the map's determinant over them
    least: f64,
}

/// The part of the polygon on the side of `least` where `side · x` is not below it
fn cut(polygon: &[DVec2], side: f64, least: f64) -> Vec<DVec2> {
    let mut out = Vec::with_capacity(polygon.len() + 1);
    for (i, &a) in polygon.iter().enumerate() {
        let b = polygon[(i + 1) % polygon.len()];
        let (f, g) = (side * a.x - least, side * b.x - least);
        if f >= 0.0 {
            out.push(a);
        }
        if (f >= 0.0) != (g >= 0.0) {
            out.push(a + (b - a) * (f / (f - g)));
        }
    }
    out
}

/// Lowest and highest of both coordinates
fn span(polygon: &[DVec2]) -> Option<(DVec2, DVec2)> {
    let (&first, rest) = polygon.split_first()?;
    Some(rest.iter().fold((first, first), |(lo, hi), p| {
        (
            DVec2::new(lo.x.law_min(p.x), lo.y.law_min(p.y)),
            DVec2::new(hi.x.law_max(p.x), hi.y.law_max(p.y)),
        )
    }))
}

/// `S(u)`, held at 0 and 1
#[inline(always)]
fn ease(u: f32) -> f32 {
    let u = u.law_max(0.0).law_min(1.0);
    u * u * (3.0 - 2.0 * u)
}

impl RotationByHeightLaw {
    /// Checks the numbers alone, without the child
    fn numbers(data: RotationByHeight) -> Result<Self, RotationByHeightError> {
        use RotationByHeightError as E;
        let all = [data.angle, data.from, data.to];
        if !data.centre.is_finite() || !all.iter().all(|v| v.is_finite()) {
            return Err(E::NotFinite);
        }
        let inv = 1.0 / (data.to - data.from);
        if data.to <= data.from || !inv.is_finite() || inv <= 0.0 {
            return Err(E::Heights {
                from: data.from,
                to: data.to,
            });
        }
        Ok(Self { data, inv })
    }

    /// Checks the parameters together with the child they are for
    ///
    /// # Errors
    ///
    /// [`RotationByHeightError`], naming what is out of range
    pub fn of(child: &SdfNode, data: RotationByHeight) -> Result<Self, RotationByHeightError> {
        use RotationByHeightError as E;
        let law = Self::numbers(data)?;
        if data.angle == 0.0 {
            return Ok(law);
        }
        let (lo, hi) = crate::tight_aabb::known_box(child).ok_or(E::NoBox)?;
        let places = law.places(lo, hi).ok_or(E::NoBox)?;
        if places.least <= 0.0 {
            return Err(E::Folds {
                least: places.least as f32,
            });
        }
        Ok(law)
    }

    /// The parameters it was made from
    #[must_use]
    pub const fn data(&self) -> &RotationByHeight {
        &self.data
    }

    #[inline(always)]
    fn turned(&self, y: f32) -> f32 {
        self.data.angle * ease((y - self.data.from) * self.inv)
    }

    /// Where the child is read for the place `p`
    #[inline]
    #[must_use]
    pub fn back(&self, p: Vec3) -> Vec3 {
        let angle = self.turned(p.y);
        if angle == 0.0 {
            return p;
        }
        let (s, c) = alice_det_math::sin_cos(angle);
        let q = p - self.data.centre;
        let q = match self.data.axis {
            HeightAxis::Level => Vec3::new(q.x, c * q.y + s * q.z, c * q.z - s * q.y),
            HeightAxis::Upright => Vec3::new(c * q.x - s * q.z, q.y, s * q.x + c * q.z),
        };
        q + self.data.centre
    }

    /// The largest change of the angle per height
    fn rate(&self) -> f64 {
        1.5 * f64::from(self.data.angle).abs()
            / (f64::from(self.data.to) - f64::from(self.data.from))
    }

    /// Where the child's box `lo..hi` goes: every place whose [`Self::back`] lies in it
    ///
    /// Nothing is searched. The heights are cut into the part below, 64 pieces of the stretch and the part
    /// above. In one piece the angle differs from its middle by at most `half`, so a place lies within
    /// `far · half` of the box turned by the middle angle, `far` being the farthest corner's distance from the
    /// axis; what of that lies at the piece's heights is cut out of the turned rectangle.
    pub(crate) fn places(&self, lo: Vec3, hi: Vec3) -> Option<Places> {
        if !lo.is_finite() || !hi.is_finite() {
            return None;
        }
        let centre = self.data.centre.as_dvec3();
        let (a, b) = (lo.as_dvec3() - centre, hi.as_dvec3() - centre);
        let (from, to) = (
            f64::from(self.data.from) - centre.y,
            f64::from(self.data.to) - centre.y,
        );
        let angle = f64::from(self.data.angle);
        let level = matches!(self.data.axis, HeightAxis::Level);
        // the plane the angle turns in: (y, z) for a level axis, (z, x) for an upright one
        let (low, high) = if level {
            (DVec2::new(a.y, a.z), DVec2::new(b.y, b.z))
        } else {
            (DVec2::new(a.z, a.x), DVec2::new(b.z, b.x))
        };
        let corners = [
            low,
            DVec2::new(high.x, low.y),
            high,
            DVec2::new(low.x, high.y),
        ];
        let far = corners
            .iter()
            .fold(0.0_f64, |m, p| m.law_max(hypot64(p.x, p.y)));
        // the rounding of the value's own f32 map, which is not this one's
        let round = 4.0 * f64::from(f32::EPSILON) * (far + centre.abs().element_sum());

        // the height, the angle and the change of the angle per height, with its sign
        let ends = |i: u32| {
            let u = f64::from(i) / f64::from(PIECES);
            (
                from + (to - from) * u,
                angle * (u * u * (3.0 - 2.0 * u)),
                angle * (6.0 * u * (1.0 - u)) / (to - from),
            )
        };
        let mut pieces = Vec::with_capacity(PIECES as usize + 2);
        pieces.push((f64::NEG_INFINITY, from, 0.0, 0.0, None));
        for i in 0..PIECES {
            let ((y0, a0, r0), (y1, a1, r1)) = (ends(i), ends(i + 1));
            // the rate is monotone in a piece: its turning point, the middle of the stretch, is an end
            let rates = Some([r0, r1]);
            pieces.push((y0, y1, 0.5 * (a0 + a1), 0.5 * (a1 - a0).abs(), rates));
        }
        pieces.push((to, f64::INFINITY, angle, 0.0, None));

        let mut all: Option<(glam::DVec3, glam::DVec3)> = None;
        let (mut along, mut across, mut least) = (0.0_f64, 0.0_f64, 1.0_f64);
        for (y0, y1, middle, half, rates) in pieces {
            let more = far * half + round;
            let (s, c) = sin_cos64(middle);
            let turned = corners.map(|p| DVec2::new(c * p.x - s * p.y, s * p.x + c * p.y));
            let piece = if level {
                let mut polygon = turned.to_vec();
                if y0.is_finite() {
                    polygon = cut(&polygon, 1.0, y0 - more);
                }
                if y1.is_finite() {
                    polygon = cut(&polygon, -1.0, -y1 - more);
                }
                let Some((l, h)) = span(&polygon) else {
                    continue;
                };
                let y = ((l.x - more).law_max(y0), (h.x + more).law_min(y1));
                let z = (l.y - more, h.y + more);
                if let Some(rates) = rates {
                    for r in rates {
                        least = least.law_min(1.0 + r * z.0).law_min(1.0 + r * z.1);
                    }
                    along = along.law_max(z.0.abs()).law_max(z.1.abs());
                    across = across.law_max(y.0.abs()).law_max(y.1.abs());
                }
                (
                    glam::DVec3::new(a.x - round, y.0, z.0),
                    glam::DVec3::new(b.x + round, y.1, z.1),
                )
            } else {
                let y = (a.y.law_max(y0) - round, b.y.law_min(y1) + round);
                if y.0 > y.1 {
                    continue;
                }
                let (l, h) = span(&turned)?;
                if rates.is_some() {
                    across = across.law_max(far + round);
                }
                (
                    glam::DVec3::new(l.y - more, y.0, l.x - more),
                    glam::DVec3::new(h.y + more, y.1, h.x + more),
                )
            };
            all = Some(all.map_or(piece, |(l, h)| {
                (
                    glam::DVec3::new(
                        l.x.law_min(piece.0.x),
                        l.y.law_min(piece.0.y),
                        l.z.law_min(piece.0.z),
                    ),
                    glam::DVec3::new(
                        h.x.law_max(piece.1.x),
                        h.y.law_max(piece.1.y),
                        h.z.law_max(piece.1.z),
                    ),
                )
            }));
        }
        let (l, h) = all?;
        let (l, h) = ((l + centre).as_vec3(), (h + centre).as_vec3());
        Some(Places {
            lo: Vec3::new(next_down(l.x), next_down(l.y), next_down(l.z)),
            hi: Vec3::new(next_up(h.x), next_up(h.y), next_up(h.z)),
            along,
            across,
            least,
        })
    }

    /// The largest stretch of the map over the places of a child in the box `lo..hi`
    pub(crate) fn stretch(&self, lo: Vec3, hi: Vec3) -> Option<f32> {
        if self.data.angle == 0.0 {
            return Some(1.0);
        }
        let places = self.places(lo, hi)?;
        let d = 1.0 + self.rate() * places.along;
        let q = self.rate() * places.across;
        let t = d * d + q * q + 1.0;
        let root = sqrt64((t * t - 4.0 * d * d).law_max(0.0));
        Some(next_up(sqrt64(0.5 * (t + root)) as f32))
    }

    /// A box that holds [`Self::back`] of every place of `bounds`
    pub(crate) fn over(&self, bounds: Vec3Interval) -> Vec3Interval {
        // the angle only grows, or only falls, with y
        let (from, to) = (self.turned(bounds.y.lo), self.turned(bounds.y.hi));
        if from == 0.0 && to == 0.0 {
            return bounds;
        }
        let (middle, half) = (from.midpoint(to), (to - from).abs() * 0.5);
        let centre = self.data.centre;
        let about = bounds.translate(centre);
        let (s, c) = alice_det_math::sin_cos(middle);
        let (matrix, far) = match self.data.axis {
            HeightAxis::Level => (
                [1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c],
                (about.y.sqr() + about.z.sqr()).sqrt().hi,
            ),
            HeightAxis::Upright => ([c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c], about.length_xz().hi),
        };
        let turned = about.affine(&matrix, Vec3::ZERO);
        // no place is moved further than along its circle; the last term covers the rounding of the turn
        // and of the two moves of the centre
        let round = (far + centre.x.abs() + centre.y.abs() + centre.z.abs()) * 2e-6;
        let more = far * half + round;
        let within = |v: Interval| {
            Interval::new(
                (v.lo - more).law_max(-far - round),
                (v.hi + more).law_min(far + round),
            )
        };
        let turned = match self.data.axis {
            HeightAxis::Level => Vec3Interval {
                x: about.x,
                y: within(turned.y),
                z: within(turned.z),
            },
            HeightAxis::Upright => Vec3Interval {
                x: within(turned.x),
                y: about.y,
                z: within(turned.z),
            },
        };
        turned.translate(-centre)
    }
}
