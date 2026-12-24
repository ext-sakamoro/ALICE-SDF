//! Arc bend: the child unchanged behind a start point, bent along an arc of set length, and
//! straight again beyond it.
//!
//! NOT FINISHED: the map, the value law and every check are missing. A node built here forwards its
//! child unchanged and refuses nothing, so `tests/test_arc_bend_oracle.rs` fails on it. It must not
//! be merged in this state.
//!
//! Author: Moroya Sakamoto

use glam::Vec3;
use serde::{Deserialize, Serialize};

/// The largest angle [`ArcBend::new`] is to accept, in radians (just under a half turn)
pub const MOST_ANGLE: f32 = 3.1;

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
    /// Length of the arc, measured on the line through `start`, > 0
    pub length: f32,
    /// Angle the arc turns by, in radians, from 0 to [`MOST_ANGLE`]
    pub angle: f32,
}

/// Why an arc bend was refused
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArcBendError {
    /// The start point is not finite
    Start,
    /// A direction is not finite or zero, or the two are parallel
    Frame,
    /// The length is not finite or not positive
    Length,
    /// The angle is outside 0 to [`MOST_ANGLE`]
    Angle,
    /// The curvature or the radius is not a normal f32
    Curvature,
    /// The child is not proven empty beyond the centre of the arc, where it would be cut
    CutsChild,
}

impl std::fmt::Display for ArcBendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Start => "arc bend: the start point must be finite",
            Self::Frame => "arc bend: the directions must be finite, not zero and not parallel",
            Self::Length => "arc bend: the length must be finite and > 0",
            Self::Angle => "arc bend: the angle must be from 0 to 3.1 rad",
            Self::Curvature => "arc bend: angle / length is out of the f32 range",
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

impl ArcBend {
    /// NOT FINISHED: refuses nothing yet
    ///
    /// # Errors
    ///
    /// [`ArcBendError`] for a parameter out of range
    pub const fn new(
        start: Vec3,
        along: Vec3,
        toward: Vec3,
        length: f32,
        angle: f32,
    ) -> Result<Self, ArcBendError> {
        Ok(Self {
            start,
            along,
            toward,
            length,
            angle,
        })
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
