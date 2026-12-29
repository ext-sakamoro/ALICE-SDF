//! A value added to a shape where a product of fades says so.
//!
//! `v = child + amount · F1 · F2 · …`, each `F` a [`Fade`]; a positive amount takes flesh away. An amount
//! of 0 without a second one is the child, bit for bit, and so is an empty list, with a second amount or without.
//!
//! With a second amount ([`OtherAmount`]) one more fade `F0` chooses between the two:
//! `amount + (other − amount) · F0` stands in place of `amount`. A second amount equal to the first is left out,
//! bit for bit.
//!
//! # Slope
//!
//! `Lc (1 + a g) + a f`, `a` being the larger size of the two amounts, `f` the sum of the slopes of the fades that
//! read the place and `g` of those that read the value. `F0` adds `|other − amount|` times its own slope to the one
//! or the other.
//!
//! Author: Moroya Sakamoto

use glam::Vec3;
use serde::{Deserialize, Serialize};

use super::fade::{
    product, product_over, product_seen, product_slope, Fade, FadeError, FadeLaw, Feet,
};
use crate::compiled::real::LawMinMax;
use crate::interval::{next_up, Interval, Vec3Interval};

/// A second amount, and the fade that leads to it
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OtherAmount {
    /// What is added where `fade` is 1; where it is 0 it is the first amount
    pub amount: f32,
    /// What chooses between the two. It doesn't close the product: see [`FadeError::LineCentre`]
    pub fade: Fade,
}

/// The parameters of an [`AddByPlace`], and its stored form: checked again on load
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AddByPlaceData {
    /// What is added where every fade is 1
    pub amount: f32,
    /// Where it is added; they are multiplied
    pub fades: Vec<Fade>,
    /// A second amount, for a value that isn't the same everywhere it is added
    pub other: Option<OtherAmount>,
}

/// A value added by place: the law of `SdfNode::AddByPlace`
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(into = "AddByPlaceData")]
pub struct AddByPlace {
    data: AddByPlaceData,
    fades: Vec<FadeLaw>,
    /// what the second amount is more than the first, and its fade
    other: Option<(f32, FadeLaw)>,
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
    /// [`FadeError`]: an amount is not finite, a fade is out of range, or there are too many
    pub fn new(data: AddByPlaceData) -> Result<Self, FadeError> {
        if !data.amount.is_finite() {
            return Err(FadeError::NotFinite);
        }
        let mut fades = FadeLaw::list(&data.fades)?;
        let mut other = None;
        if let Some(o) = &data.other {
            let more = o.amount - data.amount;
            if !more.is_finite() {
                return Err(FadeError::NotFinite);
            }
            let fade = FadeLaw::choosing(o.fade, &fades)?;
            other = (more != 0.0).then_some((more, fade));
        }
        if data.amount == 0.0 && other.is_none() {
            fades.clear();
        }
        Ok(Self { data, fades, other })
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
        match &self.other {
            None => d + product(&self.fades, p, d) * self.data.amount,
            Some((more, fade)) => self.add_chosen(d, p, *more, fade),
        }
    }

    /// [`Self::add`] with two amounts; apart, so that the evaluator's frame doesn't hold it
    #[inline(never)]
    fn add_chosen(&self, d: f32, p: Vec3, more: f32, fade: &FadeLaw) -> f32 {
        let mut feet = Feet::new(p);
        let all = product_seen(&self.fades, &mut feet, d);
        if all == 0.0 {
            return d;
        }
        let amount = self.data.amount + fade.seen(&mut feet, d) * more;
        d + all * amount
    }

    /// The range of [`Self::add`] over a box, `d` being the child's range there
    pub(crate) fn over(&self, d: Interval, bounds: Vec3Interval) -> Interval {
        if self.fades.is_empty() {
            return d;
        }
        let all = product_over(&self.fades, bounds, d);
        match &self.other {
            None => d + all * self.data.amount,
            Some((more, fade)) => {
                d + all * (fade.over(bounds, d) * *more + Interval::point(self.data.amount))
            }
        }
    }

    /// How far it can move the skin outward
    pub(crate) fn outward(&self) -> f32 {
        let other = self.data.other.map_or(self.data.amount, |o| o.amount);
        (-self.data.amount).law_max(-other).law_max(0.0)
    }

    /// `(times, plus)`: the slope is at most `times · Lc + plus`
    pub(crate) fn slope_law(&self) -> (f32, f32) {
        if self.fades.is_empty() {
            return (1.0, 0.0);
        }
        let mut amount = f64::from(self.data.amount).abs();
        let (mut place, mut value) = product_slope(&self.fades);
        if let Some((more, fade)) = &self.other {
            let more = f64::from(*more);
            amount = amount.law_max((f64::from(self.data.amount) + more).abs());
            let (p0, v0) = product_slope(std::slice::from_ref(fade));
            // the two are added as shares of the larger amount, which isn't 0 here
            place += more.abs() / amount * p0;
            value += more.abs() / amount * v0;
        }
        let up = |v: f64| if v > 0.0 { next_up(v as f32) } else { 0.0 };
        (up(1.0 + amount * value), up(amount * place))
    }
}
