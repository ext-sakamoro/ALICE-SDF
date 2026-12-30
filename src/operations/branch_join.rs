//! A trunk and two branches joined in one operation.
//!
//! With `S(t) = t²(3 − 2t)` cut to `[0, 1]` and `C(a, b; w) = min(a, b) − w h³/6`,
//! `h = max(1 − |a − b|/w, 0)`, the cubic smooth minimum (the plain one where `w` is 0):
//!
//! ```text
//! each side:  k = width (1 − S(far)) (1 − cut S(front)) + extra,   L = C(T, B; k)
//!             u = amount · 16 x²(1 − x)² (1 − S(min(T, B)/skin)) S(turned) (1 − S(far')),   x = min(|T − B|/reach, 1)
//!             g = max(T − L, 0)
//! the cleft:  h = g1 g2 / (g1 + g2 + soften),   kc = K · C(1, h/full; turn) · (1 − S(C(r1, r2; meet))) + extra
//! value:      C(L1, L2; kc) − C(u1 + u2, cap; 3 cap/4),   cap the larger of the two amounts
//! ```
//!
//! `T` is the trunk, `B` a branch, `r` the distance to the side's point. The cleft's width grows with how
//! far *both* branches have already joined the trunk, which three separate joins cannot read. The two
//! sides are alike to the law: exchanged, it gives the same bits.
//!
//! # A width of 0
//!
//! Where a width is 0 (set so, or because a fade has closed it) the join is the smaller of its two values,
//! by a branch, and the value there is the plain union's, bit for bit. Two sides that cross there leave a
//! corner in the skin.
//!
//! # An added length
//!
//! `extra` is added to a width after everything that fades it, so that the join never closes. Two flat
//! sides whose normals differ by `θ` then meet in a crease of radius `extra cos(θ/2) / (2 sin(θ/2))²` where the fade
//! is at its end: a shallow crossing is rounded, a steep one stays a crease. Wherever the two values are
//! equal the join lies `extra / 6` lower, also where nothing is joined and both sides are the trunk.
//!
//! # Slope
//!
//! The two weights of `C` are not negative and add to 1, and `C` changes by at most `1/6` of its width.
//! With `s(f)` the slope of a fade: `λ = max(LT, LB) + width/6 (s(far) + cut s(front))` for each side,
//! `|∇g| ≤ LT + λ`, `|∇h| ≤` the larger of the two, `|∇kc| ≤ K (|∇h|/full + s(fade))`, and the value's
//! slope is at most `max(λ1, λ2) + |∇kc|/6` plus the slopes of the two swells.
//! An added length has no slope and changes nothing in this.
//! [`crate::interval::eval_lipschitz`] reports it. The value is not divided by it.
//!
//! Author: Moroya Sakamoto

use glam::Vec3;
use serde::{Deserialize, Serialize};

use super::fade::{Fade, FadeError, FadeLaw, FadeOf};
use super::smooth_blend::SmoothKernel;
use crate::compiled::real::LawMinMax;
use crate::interval::{next_up, Interval, Vec3Interval};

/// The largest slope of `16 x²(1 − x)²`: `32/(6√3) = 3.07920…`, rounded up
const HUMP_SLOPE: f64 = 3.0793;

/// The widest turn of the cleft's share into 1: shares up to `1 − MOST_TURN` are unchanged by it
pub const MOST_TURN: f32 = 0.6;

/// More than the rounding of the few products of one value, relative to the largest of them
const ROUNDING: f32 = 1e-6;

/// Two lengths a fade runs between: 0 at `from`, 1 at `to` (below `from`: it falls)
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BranchFade {
    /// Where it is 0
    pub from: f32,
    /// Where it is 1
    pub to: f32,
}

/// The flesh pushed out beside one branch
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BranchSwell {
    /// How far the skin is pushed out at most, >= 0 (0: no swell)
    pub amount: f32,
    /// The difference of the two values at which it ends, > 0
    pub reach: f32,
    /// How far from the skin it ends, > 0
    pub skin: f32,
    /// The direction from the side's point in which it acts
    pub towards: Vec3,
    /// The length along `towards` over which it comes in
    pub turned: BranchFade,
    /// The distance from the side's point over which it goes
    pub fade: BranchFade,
}

/// One branch's join with the trunk
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BranchSide {
    /// The point of the joint
    pub point: Vec3,
    /// The width of the join at it, >= 0
    pub width: f32,
    /// A length added to the width after its fades, >= 0 (0: the join closes where they end)
    #[serde(default)]
    pub extra: f32,
    /// The distance from the point over which the width goes to 0
    pub fade: BranchFade,
    /// The direction that is in front
    pub forward: Vec3,
    /// The length along `forward` over which the cut comes in
    pub front: BranchFade,
    /// The part of the width taken off in front, in `[0, 1]`
    pub cut: f32,
    /// The flesh pushed out beside the join
    pub swell: BranchSwell,
}

/// The join of the two joined sides with each other
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BranchCleft {
    /// Its width where both branches have joined the trunk far enough, >= 0 (0: the smaller of the two)
    pub width: f32,
    /// A length added to the width after its share and its fade, >= 0 (0: the join closes where they end)
    #[serde(default)]
    pub extra: f32,
    /// How far that is, > 0
    pub full: f32,
    /// A length added below the line of the share, > 0
    pub soften: f32,
    /// How softly the share becomes 1, in units of `full`, in `(0, 0.6]`
    pub turn: f32,
    /// The width over which the nearer of the two points becomes the other, >= 0
    pub meet: f32,
    /// The distance from the nearer point over which the width goes to 0
    pub fade: BranchFade,
}

/// The parameters of a join of a trunk with two branches, and its stored form: checked again on load
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BranchJoin {
    /// The two sides, in the order of the branches
    pub sides: [BranchSide; 2],
    /// What joins them with each other
    pub cleft: BranchCleft,
}

/// Why a join was refused
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchJoinError {
    /// A number is not finite
    NotFinite,
    /// A width is below 0
    Width,
    /// The length added to a width is not finite, below 0 or too small to be a normal number, or the sum of
    /// the two is not finite
    Added,
    /// The part taken off in front is not in `[0, 1]`
    Cut,
    /// A direction is zero
    Direction,
    /// `from` and `to` of a fade are the same (or too close for a finite rate)
    Fade,
    /// A swell's reach or skin is not above 0
    Reach,
    /// A swell's amount is below 0
    SwellBelowZero,
    /// The cleft's `full` or `soften` is not above 0
    CleftLength,
    /// The cleft's turn is not in `(0, 0.6]`
    Turn,
    /// The cleft's `meet` is below 0
    Meet,
}

impl std::fmt::Display for BranchJoinError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NotFinite => "branch join: every number must be finite",
            Self::Width => "branch join: a width must be at least 0",
            Self::Added => {
                "branch join: the length added to a width must be 0 or a normal number above it, and the sum finite"
            }
            Self::Cut => "branch join: the cut must lie in [0, 1]",
            Self::Direction => "branch join: a direction must not be zero",
            Self::Fade => "branch join: from and to of a fade must differ",
            Self::Reach => "branch join: a swell's reach and skin must be above 0",
            Self::SwellBelowZero => "branch join: a swell's amount must be at least 0",
            Self::CleftLength => "branch join: the cleft's full and soften must be above 0",
            Self::Turn => "branch join: the cleft's turn must lie in (0, 0.6]",
            Self::Meet => "branch join: the cleft's meet must be at least 0",
        })
    }
}

impl std::error::Error for BranchJoinError {}

impl From<FadeError> for BranchJoinError {
    fn from(e: FadeError) -> Self {
        match e {
            FadeError::NotFinite => Self::NotFinite,
            FadeError::Direction => Self::Direction,
            // the join makes its fades itself, none along a line
            FadeError::Stretch | FadeError::TooMany | FadeError::Line | FadeError::LineCentre => {
                Self::Fade
            }
        }
    }
}

/// One side with what its value needs computed once; the fades by distance read it as their value
#[derive(Debug, Clone, PartialEq)]
struct SideLaw {
    far: FadeLaw,
    front: FadeLaw,
    turned: FadeLaw,
    swell_far: FadeLaw,
    skin: FadeLaw,
    /// `1 / reach`
    inv_reach: f32,
}

/// A checked [`BranchJoin`]: the law of `SdfNode::BranchJoin`
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(into = "BranchJoin")]
pub struct BranchJoinLaw {
    data: BranchJoin,
    sides: [SideLaw; 2],
    cleft_far: FadeLaw,
    /// The larger of the two swells' amounts
    cap: f32,
}

/// The reader of a stored join: it reads [`BranchJoin`] and checks it again
///
/// # Errors
///
/// The data does not parse, or [`BranchJoinLaw::new`] refuses it
#[allow(
    clippy::disallowed_methods,
    reason = "stored form other-type: the join is read as a field of an SdfNode, whose stored tree goes through the tree loader's identifier check; this reads BranchJoin and checks it again"
)]
// ALLOW-UNWIRED: called by the derived Deserialize of SdfNode through #[serde(deserialize_with)] on the BranchJoin variant's join field (src/types/mod.rs), a string the guard does not read
pub fn deserialize_join<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> Result<Box<BranchJoinLaw>, D::Error> {
    BranchJoinLaw::new(BranchJoin::deserialize(de)?)
        .map(Box::new)
        .map_err(serde::de::Error::custom)
}

impl From<BranchJoinLaw> for BranchJoin {
    fn from(j: BranchJoinLaw) -> Self {
        j.data
    }
}

/// `w h³/6`, `h = max(1 − x/w, 0)`; 0 for a width of 0, by a branch
#[inline(always)]
fn deficit(x: f32, w: f32) -> f32 {
    if w >= f32::MIN_POSITIVE && x < w {
        SmoothKernel::Cubic.deficit_r(x, w)
    } else {
        0.0
    }
}

/// `C(a, b; w)`: the plain smaller value where `w` is 0
#[inline(always)]
fn cubic(a: f32, b: f32, w: f32) -> f32 {
    a.law_min(b) - deficit((a - b).abs(), w)
}

/// `max(T − C(T, B; k), 0)` from `over = T − B`: how far the branch has joined the trunk
#[inline(always)]
fn gone(over: f32, k: f32) -> f32 {
    over.law_max(0.0) + deficit(over.abs(), k)
}

/// `16 x²(1 − x)²`
#[inline(always)]
fn hump(x: f32) -> f32 {
    let w = 1.0 - x;
    16.0 * x * x * w * w
}

/// [`cubic`] over intervals: it grows with both values and falls with the width
fn cubic_over(a: Interval, b: Interval, w: Interval) -> Interval {
    let slack = w.hi.law_max(0.0) * ROUNDING;
    Interval::new(
        cubic(a.lo, b.lo, w.hi) - slack,
        cubic(a.hi, b.hi, w.lo) + slack,
    )
}

/// `1 − f`, kept in `[0, 1]`
fn rest(f: Interval) -> Interval {
    (Interval::point(1.0) - f).clamp(0.0, 1.0)
}

/// `lo` and `hi`, both at least 0, with the rounding of a few products
fn widened(lo: f32, hi: f32) -> Interval {
    Interval::new(lo * (1.0 - ROUNDING), hi * (1.0 + ROUNDING))
}

/// What one side gives at a place
struct Joined<V> {
    /// `L`
    value: V,
    /// `g`
    gone: V,
    /// `u`
    swell: V,
    /// The distance to the side's point
    away: V,
}

/// Whether the length added to a width is 0 or a normal number above it, and their sum finite
fn added((width, extra): (f32, f32)) -> bool {
    (extra == 0.0 || extra >= f32::MIN_POSITIVE) && (width + extra).is_finite()
}

/// A range of widths with a length added, rounded outwards; the range itself where nothing is added
fn longer(k: Interval, extra: f32) -> Interval {
    if extra > 0.0 {
        k + Interval::point(extra)
    } else {
        k
    }
}

impl BranchJoinLaw {
    /// Checks the parameters
    ///
    /// # Errors
    ///
    /// [`BranchJoinError`], naming what is out of range
    pub fn new(data: BranchJoin) -> Result<Self, BranchJoinError> {
        use BranchJoinError as E;
        let finite = |v: &[f32]| v.iter().all(|x| x.is_finite());
        let c = &data.cleft;
        let held = data.sides.iter().all(|s| {
            let w = &s.swell;
            s.point.is_finite()
                && s.forward.is_finite()
                && w.towards.is_finite()
                && finite(&[s.width, s.cut, s.fade.from, s.fade.to])
                && finite(&[s.front.from, s.front.to, w.amount, w.reach, w.skin])
                && finite(&[w.turned.from, w.turned.to, w.fade.from, w.fade.to])
        }) && finite(&[c.width, c.full, c.soften, c.turn])
            && finite(&[c.meet, c.fade.from, c.fade.to]);
        if !held {
            return Err(E::NotFinite);
        }
        if c.width < 0.0 || data.sides.iter().any(|s| s.width < 0.0) {
            return Err(E::Width);
        }
        let widths = data.sides.iter().map(|s| (s.width, s.extra));
        if !widths.chain([(c.width, c.extra)]).all(added) {
            return Err(E::Added);
        }
        if !(c.full > 0.0 && c.soften > 0.0 && (1.0 / c.full).is_finite()) {
            return Err(E::CleftLength);
        }
        if !(c.turn > 0.0 && c.turn <= MOST_TURN) {
            return Err(E::Turn);
        }
        if c.meet < 0.0 {
            return Err(E::Meet);
        }
        let by_value = |f: BranchFade| {
            FadeLaw::new(Fade {
                of: FadeOf::Value,
                from: f.from,
                to: f.to,
            })
        };
        let side = |s: &BranchSide| -> Result<SideLaw, E> {
            let along = |direction: Vec3, f: BranchFade| {
                FadeLaw::new(Fade {
                    of: FadeOf::Along {
                        point: s.point,
                        direction,
                    },
                    from: f.from,
                    to: f.to,
                })
            };
            if !(0.0..=1.0).contains(&s.cut) {
                return Err(E::Cut);
            }
            let w = &s.swell;
            if w.amount < 0.0 {
                return Err(E::SwellBelowZero);
            }
            let inv_reach = 1.0 / w.reach;
            if !(w.reach > 0.0 && w.skin > 0.0 && inv_reach.is_finite() && inv_reach > 0.0) {
                return Err(E::Reach);
            }
            let skin = by_value(BranchFade {
                from: 0.0,
                to: w.skin,
            })
            .map_err(|_| E::Reach)?;
            Ok(SideLaw {
                far: by_value(s.fade)?,
                front: along(s.forward, s.front)?,
                turned: along(w.towards, w.turned)?,
                swell_far: by_value(w.fade)?,
                skin,
                inv_reach,
            })
        };
        let sides = [side(&data.sides[0])?, side(&data.sides[1])?];
        let cleft_far = by_value(c.fade)?;
        let cap = data.sides[0]
            .swell
            .amount
            .law_max(data.sides[1].swell.amount);
        Ok(Self {
            data,
            sides,
            cleft_far,
            cap,
        })
    }

    /// The parameters it was made from
    #[must_use]
    pub const fn data(&self) -> &BranchJoin {
        &self.data
    }

    /// How far below the smallest of the three values the join can lie, rounded up
    pub(crate) fn deepest(&self) -> f32 {
        let [a, b] = &self.data.sides;
        let c = &self.data.cleft;
        let widths = (a.width + a.extra).law_max(b.width + b.extra) + (c.width + c.extra);
        next_up((widths / 6.0 + self.cap) * (1.0 + ROUNDING))
    }

    #[inline(always)]
    fn side(&self, s: usize, trunk: f32, branch: f32, p: Vec3) -> Joined<f32> {
        let (data, law) = (&self.data.sides[s], &self.sides[s]);
        let q = p - data.point;
        let away = (q.x * q.x + q.y * q.y + q.z * q.z).sqrt();
        let k = data.width * (1.0 - law.far.at(p, away)) * (1.0 - data.cut * law.front.at(p, 0.0))
            + data.extra;
        let over = trunk - branch;
        let swell = if data.swell.amount > 0.0 {
            data.swell.amount
                * hump((over.abs() * law.inv_reach).law_min(1.0))
                * (1.0 - law.skin.at(p, trunk.law_min(branch)))
                * law.turned.at(p, 0.0)
                * (1.0 - law.swell_far.at(p, away))
        } else {
            0.0
        };
        Joined {
            value: cubic(trunk, branch, k),
            gone: gone(over, k),
            swell,
            away,
        }
    }

    /// The join of the children's values at `p`
    #[inline]
    #[must_use]
    pub fn join(&self, trunk: f32, branches: [f32; 2], p: Vec3) -> f32 {
        let one = self.side(0, trunk, branches[0], p);
        let two = self.side(1, trunk, branches[1], p);
        let c = &self.data.cleft;
        let kc = if c.width > 0.0 {
            let share = one.gone * two.gone / (one.gone + two.gone + c.soften) / c.full;
            c.width
                * cubic(1.0, share, c.turn)
                * (1.0 - self.cleft_far.at(p, cubic(one.away, two.away, c.meet)))
        } else {
            0.0
        };
        let joined = cubic(one.value, two.value, kc + c.extra);
        if self.cap > 0.0 {
            joined - cubic(one.swell + two.swell, self.cap, 0.75 * self.cap)
        } else {
            joined
        }
    }

    fn side_over(
        &self,
        s: usize,
        trunk: Interval,
        branch: Interval,
        bounds: Vec3Interval,
    ) -> Joined<Interval> {
        let (data, law) = (&self.data.sides[s], &self.sides[s]);
        let away = bounds.translate(data.point).length();
        let cut = rest(law.front.over(bounds, Interval::ZERO) * data.cut);
        let k = longer(
            rest(law.far.over(bounds, away)) * cut * data.width,
            data.extra,
        );
        let over = trunk - branch;
        // it grows with `T − B` and with the width
        let gone = widened(gone(over.lo, k.lo), gone(over.hi, k.hi));
        let swell = if data.swell.amount > 0.0 {
            let x = (over.abs() * law.inv_reach).clamp(0.0, 1.0);
            let (lo, hi) = (hump(x.lo), hump(x.hi));
            let top = if x.lo <= 0.5 && x.hi >= 0.5 {
                1.0
            } else {
                lo.law_max(hi)
            };
            widened(lo.law_min(hi), top)
                * rest(law.skin.over(bounds, trunk.min(branch)))
                * law.turned.over(bounds, Interval::ZERO)
                * rest(law.swell_far.over(bounds, away))
                * data.swell.amount
        } else {
            Interval::ZERO
        };
        Joined {
            value: cubic_over(trunk, branch, k),
            gone,
            swell,
            away,
        }
    }

    /// The range of [`Self::join`] over a box, from the children's ranges there
    pub(crate) fn over(
        &self,
        trunk: Interval,
        branches: [Interval; 2],
        bounds: Vec3Interval,
    ) -> Interval {
        let one = self.side_over(0, trunk, branches[0], bounds);
        let two = self.side_over(1, trunk, branches[1], bounds);
        let c = &self.data.cleft;
        let kc = if c.width > 0.0 {
            // it grows with both, neither is below 0
            let share = |a: f32, b: f32| {
                let (a, b) = (a.law_max(0.0), b.law_max(0.0));
                a * b / (a + b + c.soften) / c.full
            };
            let share = widened(
                share(one.gone.lo, two.gone.lo),
                share(one.gone.hi, two.gone.hi),
            );
            let near = cubic_over(one.away, two.away, Interval::point(c.meet));
            cubic_over(Interval::point(1.0), share, Interval::point(c.turn))
                * rest(self.cleft_far.over(bounds, near))
                * c.width
        } else {
            Interval::ZERO
        };
        let joined = cubic_over(one.value, two.value, longer(kc, c.extra));
        if self.cap > 0.0 {
            joined
                - cubic_over(
                    one.swell + two.swell,
                    Interval::point(self.cap),
                    Interval::point(0.75 * self.cap),
                )
        } else {
            joined
        }
    }

    /// The bound of the value's slope from the bounds of the children's
    pub(crate) fn slope(&self, trunk: f32, branches: [f32; 2]) -> f32 {
        // a part that is off adds nothing, however steep a child is
        let part = |amount: f32, slope: f64| {
            if amount > 0.0 {
                f64::from(amount) * slope
            } else {
                0.0
            }
        };
        let trunk = f64::from(trunk);
        let (mut joined, mut swells) = (0.0_f64, 0.0_f64);
        for ((data, law), branch) in self.data.sides.iter().zip(&self.sides).zip(branches) {
            let branch = f64::from(branch);
            let steeper = trunk.law_max(branch);
            let width = law.far.slope() + f64::from(data.cut) * law.front.slope();
            joined = joined.law_max(steeper + part(data.width, width) / 6.0);
            swells += part(
                data.swell.amount,
                HUMP_SLOPE * f64::from(law.inv_reach) * (trunk + branch)
                    + law.skin.slope() * steeper
                    + law.turned.slope()
                    + law.swell_far.slope(),
            );
        }
        let c = &self.data.cleft;
        let width = part(
            c.width,
            (trunk + joined) / f64::from(c.full) + self.cleft_far.slope(),
        );
        next_up((joined + width / 6.0 + swells) as f32)
    }
}
