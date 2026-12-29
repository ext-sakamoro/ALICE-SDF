//! A value added to a shape where a product of fades says so.
//!
//! `v = child + amount · F1 · F2 · …`, each `F` a [`Fade`]; a positive amount takes flesh away. An amount
//! of 0 or an empty list is the child, bit for bit.
//!
//! # Slope
//!
//! `Lc (1 + |amount| g) + |amount| f`, `f` being the sum of the slopes of the fades that read the place and
//! `g` of those that read the value.
//!
//! Author: Moroya Sakamoto

use glam::Vec3;
use serde::{Deserialize, Serialize};

use super::fade::{product, product_over, product_slope, Fade, FadeError, FadeLaw};
use crate::interval::{next_up, Interval, Vec3Interval};

/// The parameters of an [`AddByPlace`], and its stored form: checked again on load
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AddByPlaceData {
    /// What is added where every fade is 1
    pub amount: f32,
    /// Where it is added; they are multiplied
    pub fades: Vec<Fade>,
}

/// A value added by place: the law of `SdfNode::AddByPlace`
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(into = "AddByPlaceData")]
pub struct AddByPlace {
    data: AddByPlaceData,
    fades: Vec<FadeLaw>,
}

/// The reader of a stored value by place: it reads [`AddByPlaceData`] and checks it again
///
/// # Errors
///
/// The data does not parse, or [`AddByPlace::new`] refuses it
#[allow(
    clippy::disallowed_methods,
    reason = "stored form other-type: read as a field of an SdfNode, whose stored tree goes through the tree loader's identifier check; this reads AddByPlaceData and checks it again"
)]
// ALLOW-UNWIRED: called by the derived Deserialize of SdfNode through #[serde(deserialize_with)] on the AddByPlace variant's add field (src/types/mod.rs), a string the guard does not read
pub(crate) fn deserialize_add<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> Result<AddByPlace, D::Error> {
    AddByPlace::new(AddByPlaceData::deserialize(de)?).map_err(serde::de::Error::custom)
}

impl From<AddByPlace> for AddByPlaceData {
    fn from(a: AddByPlace) -> Self {
        a.data
    }
}

impl AddByPlace {
    /// Checks the parameters
    ///
    /// # Errors
    ///
    /// [`FadeError`]: the amount is not finite, a fade is out of range, or there are too many
    pub fn new(data: AddByPlaceData) -> Result<Self, FadeError> {
        if !data.amount.is_finite() {
            return Err(FadeError::NotFinite);
        }
        let mut fades = FadeLaw::list(&data.fades)?;
        if data.amount == 0.0 {
            fades.clear();
        }
        Ok(Self { data, fades })
    }

    /// The parameters it was made from
    #[must_use]
    pub const fn data(&self) -> &AddByPlaceData {
        &self.data
    }

    /// The value at `p`, `d` being the child's
    #[inline]
    #[must_use]
    pub fn add(&self, d: f32, p: Vec3) -> f32 {
        if self.fades.is_empty() {
            return d;
        }
        d + product(&self.fades, p, d) * self.data.amount
    }

    /// The range of [`Self::add`] over a box, `d` being the child's range there
    pub(crate) fn over(&self, d: Interval, bounds: Vec3Interval) -> Interval {
        if self.fades.is_empty() {
            return d;
        }
        d + product_over(&self.fades, bounds, d) * self.data.amount
    }

    /// `(times, plus)`: the slope is at most `times · Lc + plus`
    pub(crate) fn slope_law(&self) -> (f32, f32) {
        if self.fades.is_empty() {
            return (1.0, 0.0);
        }
        let amount = f64::from(self.data.amount).abs();
        let (place, value) = product_slope(&self.fades);
        let up = |v: f64| if v > 0.0 { next_up(v as f32) } else { 0.0 };
        (up(1.0 + amount * value), up(amount * place))
    }
}
