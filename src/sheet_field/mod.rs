//! Sheet field: a union of open, zero-thickness sheets, each stored as sparse bricks of quantized channels.
//!
//! A sheet is an open surface (no inside). Its distance is carried by two channels sampled on a grid:
//! `s`, the distance along the side normal of the nearest feature (signed by that feature's normal), and
//! `d_b`, the boundary channel (positive beyond the sheet's rim, negative inside it). The unsigned distance is
//! `f = sqrt(s^2 + max(d_b, 0)^2)` and its signed companion is `g = sign(s) * f`. Optional channels carry the
//! surface UV of the nearest point, so a hit can be textured without the source mesh.
//!
//! Storage: each level of a sheet is a grid of bricks of `BRICK^3` cells (`(BRICK+1)^3` nodes). Active bricks
//! store, per channel, one byte per node with a per-brick scale and offset (`value = q * scale + offset`).
//! A channel may drop a brick (`row = -1`, value 0): the builder does this for `d_b` where every node is <= 0.
//!
//! Validity rule `CellV1`: a cell whose 8 corners all have `|s| > sqrt(3)/2 * h + scale` cannot contain the
//! surface (`|s|` never exceeds the true distance, and a surface point in the cell lies within half a cell
//! diagonal of its nearest corner). Such a cell is answered with the lower bound
//! `max(min|s| - scale - sqrt(3)/2 * h, min(0.05, h/2))`, tightened per corner (below), positive, so a sign jump of `s` there (two parts of one open
//! sheet seen from opposite sides) never reads as a crossing. A masked cell never holds a true hit. A sign
//! jump in an unmasked cell can still cross, at most `(sqrt(3) + sqrt(3)/2) * h + scale` from the sheet.
//!
//! The masked cell's bound, per corner: for a corner `c` with stored `s_c`, every surface point `x` has
//! `|x - c| >= |s_c| - scale` (the same fact: `|s|` never exceeds the true distance, up to the storage step), so
//! `|x - p| >= |x - c| - |p - c| >= |s_c| - scale - |p - c|` for the point `p` in the cell. Every corner gives a
//! bound, so the distance from `p` to the sheet is at least `max_c (|s_c| - |p - c|) - scale`. The cell's value
//! is the larger of that and the bound above (which pairs the smallest `|s_c|` with the largest corner distance),
//! floored at 0.05 as before. Measured: on the heaviest ray of a 15-part body view, 259 of 272 steps of at most
//! 0.05 were set by a masked cell while the sheet's own `|s|` there had a median of 0.67.
//!
//! Union: `f = min` over sheets of (`f_k` inside sheet k's box, else `max(distance to the box, 3 h_k)`), a lower
//! bound on the distance to sheet k. A ray hit ([`SheetField::march`]) is a sign change of one sheet's own
//! `g_k` between two steps (the union's `g` jumps where the nearest sheet switches, so it is not used for
//! crossings), bisected, and accepted only where that sheet answers unmasked with `|s| <= 0.02` (a sign jump
//! of `s` is not a crossing) and `d_b <= step/2`: inside its boundary up to the rounding of the stored `d_b`
//! (half a quantization step). A crossing of the sheet's plane outside its rim is no hit, and nothing stops a
//! ray by proximity alone (a distance threshold would widen every rim and every sheet by that threshold). The
//! hit's owner is the sheet whose crossing it is. A ray that runs out of steps before the far distance is
//! reported as undecided, never as a hit.
//!
//! Step floor and budget: each step advances `max(f, MIN_STEP)`. Where `f >= MIN_STEP` the step stays inside the
//! ball free of every sheet (`f` is a lower bound on the distance), so nothing is skipped. Where `f < MIN_STEP` the
//! step is the floor and may overrun the free ball: a single crossing of an open sheet is still caught (the
//! sheet's own `s` has opposite signs at the two ends of the step, whatever its length); what the floor can
//! skip is two crossings of the same sheet within one step, i.e. a fold of one sheet whose two layers lie closer
//! than `MIN_STEP` along the ray (at normal incidence, the fold's thickness), entered and left without a net sign
//! change. A fold thicker than `MIN_STEP` cannot be skipped. [`decided_steps`] gives the budget that covers any
//! `tmax` at the floor step, so [`SheetField::march_decided`] always ends in a hit or a miss.

pub mod build;
pub mod cellroot;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod kink;
pub mod kink_build;
pub mod nearest;
pub mod plane_cell;
pub mod plane_file;
pub mod plane_march;
pub mod stream;

use crate::compiled::real::LawMinMax;
use glam::Vec3;

use crate::mesh::bvh::BvhNode;
use crate::mesh::gpu_bvh::{flatten_nodes, FlatNodes, LEAF};
use crate::types::Aabb;

/// Cells per brick edge.
pub const BRICK: usize = 8;
/// Nodes per brick edge.
pub const NODES: usize = BRICK + 1;
/// Nodes per brick.
pub const BRICK_NODES: usize = NODES * NODES * NODES;
/// Largest stored node code: each brick stores its node values as bytes `0..=Q_MAX` over its own `[lo, hi]`, so a
/// decoded node value is within `(hi - lo) / Q_MAX / 2` of the value it encodes.
pub const Q_MAX: f32 = 255.0;
pub(crate) const HALF_DIAG: f32 = 0.866_025_4;
const SQRT3: f32 = 1.732_050_8;
/// The most sheets in one leaf of the sheet BVH (the GPU walk's leaf loop is bounded by it).
pub const SHEET_BVH_LEAF: u32 = 4;
/// The smallest step of the march (mm): a fold of one sheet thinner than this along the ray can be skipped.
pub const MIN_STEP: f32 = 0.01;
/// The sub-samples [`RootMode::FixedFloor`] reads on a floor step.
///
/// They are evenly spaced, the last one at the step's end: a crossing first seen at the last one is decided by the
/// end sign ([`DecidedBy::EndSign`]), an earlier one by a root inside the step ([`DecidedBy::Root`]).
pub const FLOOR_SUBSAMPLES: u32 = 20;

/// The step budget that covers `tmax` at the floor step.
///
/// Every step advances at least [`MIN_STEP`] less the f32 rounding of `t` (at most `tmax * f32::EPSILON`), so a
/// march with this many steps reaches `tmax` and is never undecided. Non-finite or non-positive `tmax` gives 1
/// (the march then ends at once).
///
/// # Errors
/// [`SheetFieldError::Range`] when `tmax` is so far that the f32 rounding of `t` reaches the floor step (about
/// 83,886 mm: no step count then guarantees reaching `tmax`), or the count does not fit a `u32`.
pub fn decided_steps(tmax: f32) -> Result<u32, SheetFieldError> {
    if !tmax.is_finite() || tmax <= 0.0 {
        return Ok(1);
    }
    let least = MIN_STEP - tmax * f32::EPSILON;
    if least <= 0.0 {
        return Err(SheetFieldError::Range(format!(
            "tmax {tmax}: the f32 rounding of t reaches the step floor {MIN_STEP}, no step budget decides the march"
        )));
    }
    let n = (f64::from(tmax) / f64::from(least)).ceil() + 1.0;
    if n >= f64::from(u32::MAX) {
        return Err(SheetFieldError::Range(format!(
            "tmax {tmax}: a budget of {n} steps does not fit u32"
        )));
    }
    Ok(n as u32)
}
/// A bisected sign change with `|s|` above this is a sign jump of `s`, not a crossing of the sheet.
pub const JUMP_S: f32 = 0.02;

/// How far a hit may lie from the fixed-step reference's ([`RootMode::FixedFloor`]) and still be the same crossing.
///
/// By `t` alone: the reference's sub-step (`MIN_STEP / 20`) plus its bisection (`MIN_STEP / 2^30`). Past it, see
/// [`SheetField::hit_agrees_with_reference`].
pub const REFERENCE_T_TOL: f32 = MIN_STEP / 20.0 + MIN_STEP / 1_073_741_824.0;

/// The largest floor of a masked cell's lower bound (the field's length unit, mm).
///
/// The floor a level uses is [`masked_floor`] of its `h`.
pub const MASKED_FLOOR: f32 = 0.05;

/// The distance from a masked cell to the surface, as a fraction of the cell's side, that masking guarantees.
///
/// Every surface point is more than `h/2` from every point of a masked cell. Masking needs `min |s_c| > HALF_DIAG h + q0`, so
/// every corner is more than `HALF_DIAG h` from the surface. A point `x` within `h/2` of the cell is within
/// `HALF_DIAG h` of a corner: take the corner on `x`'s side of the cell's centre in each axis; along an axis where
/// `x` is inside the cell's span it is at most `h/2` from that corner, and along the `m` axes where it is outside the
/// span by `v_i` it is `|v_i|` from it, so the squared distance is at most `|v|^2 + (3 - m) h^2/4 <= 3 h^2/4`. The
/// bound is tight: a surface point just over `h/2` outside a face's centre is more than `HALF_DIAG h` from all eight
/// corners. The corners' distance alone (`HALF_DIAG h`) is not a bound for the cell's interior.
pub const MASKED_FLOOR_PER_H: f32 = 0.5;

/// The floor of a masked cell's lower bound for cells of size `h`.
///
/// It is `min(MASKED_FLOOR, MASKED_FLOOR_PER_H h)`, which never exceeds the distance from a point of a masked cell to the surface. For `h >= MASKED_FLOOR /
/// MASKED_FLOOR_PER_H` (0.1) it is `MASKED_FLOOR`. The GPU march substitutes both constants and computes the same
/// `min` in f32.
#[must_use]
pub fn masked_floor(h: f32) -> f32 {
    MASKED_FLOOR.law_min(MASKED_FLOOR_PER_H * h)
}

/// The point at `t` along `origin + dir t`.
///
/// The CPU marches compute every sample, bisection midpoint and hit point with it, so a reference can read the field
/// at exactly the march's point: `eval(point_at(o, d, t))` is bit for bit the `g` the march's sign test read there.
#[must_use]
#[inline]
pub fn point_at(origin: Vec3, dir: Vec3, t: f32) -> Vec3 {
    origin + dir * t
}

/// Which rule decided a CPU march ([`SheetField::march_decision`]; diagnostics only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecidedBy {
    /// A hit from a change of `g`'s sign between a step's start and a sample at its end (`g = 0` reads as
    /// non-negative), bisected.
    EndSign,
    /// A hit from a root found inside a floor step without an end-sign change: the CellWalk walk's root, or a
    /// FixedFloor sub-sample's sign change before the step's end.
    Root,
    /// A miss: every step up to and including the sample at `tmax` checked, no crossing.
    NoCrossing,
    /// Undecided (the step budget ran out, or the cell walk was exhausted).
    Undecided,
}

/// The decision data of one CPU march ([`SheetField::march_decision`]; diagnostics only).
///
/// For the oracle of a window that ends on a zero; meaningful on a field with a single sheet.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarchDecision {
    /// The rule that decided.
    pub by: DecidedBy,
    /// The `t` of the march's last sample (the end of the step that decided; `tmax` for a decided miss).
    pub t_last: f32,
    /// The `t` where the step that decided started (its end is `t_last`); NaN when the march is undecided.
    pub t_prev: f32,
    /// Whether the step that decided was a floor step (the step `dd - margin` fell below [`MIN_STEP`]): on a floor
    /// step [`RootMode::FixedFloor`] reads [`FLOOR_SUBSAMPLES`] sub-samples and [`RootMode::CellWalk`] walks the
    /// cells.
    pub floor_step: bool,
    /// The `g` of the first live sheet (by index) at `point_at(origin, dir, t_last)`, as the march read it; NaN when
    /// no sheet was live there or the march is undecided.
    pub g_last: f32,
}

/// One step of a profiled march ([`SheetField::march_profile`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepRecord {
    /// Where the step started.
    pub t: f32,
    /// The step taken (`dd` floored at [`MIN_STEP`]).
    pub step: f32,
    /// The union value the step came from.
    pub dd: f32,
    /// The live sheets sampled at `t`.
    pub n_live: u32,
    /// The sheet whose value set `dd` (`None` outside every box).
    pub dd_sheet: Option<usize>,
    /// Whether that sheet's cell at the point was masked (its value was the cell lower bound, not `|s|`).
    pub dd_masked: bool,
    /// That sheet's interpolated `|s|` at the point (the offset to its layer; NaN outside its levels).
    pub dd_s: f32,
}

/// Which cells' sign is trusted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValidRule {
    /// The provable cell rule (see the module docs).
    CellV1,
    /// No mask (kept for tests: it must let sign-jump crossings through).
    None,
}

impl ValidRule {
    /// The rule a stored form names; unknown names are refused (there is no default rule).
    pub fn from_name(name: &str) -> Result<Self, SheetFieldError> {
        match name {
            "cell-v1" => Ok(Self::CellV1),
            other => Err(SheetFieldError::UnknownRule(other.to_owned())),
        }
    }
}

/// Errors from building or loading a sheet field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SheetFieldError {
    /// The form names a validity rule this crate does not know.
    UnknownRule(String),
    /// A level or channel has inconsistent sizes.
    Shape(String),
    /// A march parameter is outside the range the march can decide (see [`decided_steps`]).
    Range(String),
}

impl std::fmt::Display for SheetFieldError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownRule(r) => write!(f, "unknown validity rule `{r}`"),
            Self::Shape(s) => write!(f, "inconsistent sheet field data: {s}"),
            Self::Range(s) => write!(f, "sheet field march out of range: {s}"),
        }
    }
}

impl std::error::Error for SheetFieldError {}

/// One quantized channel of a level.
#[derive(Debug, Clone)]
pub struct Channel {
    /// Per active brick: its row in `q`, or -1 when the channel dropped the brick (value 0 there).
    pub rows: Vec<i32>,
    /// `rows_kept * nodes^3` bytes, nodes in x-major order (`x * nodes^2 + y * nodes + z`).
    pub q: Vec<u8>,
    /// Nodes per brick axis: [`NODES`] (one node per cell corner), or a coarser grid of an attribute channel
    /// (5, 3 or 2: every `BRICK / (nodes - 1)`-th corner) that is read by trilinear interpolation on its own
    /// grid; or [`BAND`]: only the nodes in the level's band mask ([`Level::band`]), packed row after row. The
    /// channels `s` and `d_b` (0 and 1) are always on [`NODES`].
    pub nodes: u32,
    /// For a [`BAND`] channel: the byte where each kept row starts in `q` (rows hold different node counts);
    /// empty otherwise.
    pub starts: Vec<u32>,
    /// Per kept row.
    pub scale: Vec<f32>,
    /// Per kept row.
    pub offset: Vec<f32>,
}

/// One grid level of a sheet.
#[derive(Debug, Clone)]
pub struct Level {
    /// Cell size.
    pub h: f32,
    /// Grid origin.
    pub lo: Vec3,
    /// Bricks per axis.
    pub nb: [u32; 3],
    /// Dense brick index (`x * nb1 * nb2 + y * nb2 + z`): active brick number, or -1.
    pub index: Vec<i32>,
    /// `s`, `d_b`, then optionally `u`, `v`.
    pub channels: Vec<Channel>,
    /// The band mask of the attribute channels stored as [`BAND`]: [`BAND_WORDS`] words per active brick (in
    /// active-brick order), bit `i` of the node index `i = (x * NODES + y) * NODES + z`; empty when no channel is
    /// a band.
    pub band: Vec<u32>,
}

/// One open sheet.
#[derive(Debug, Clone)]
pub struct Sheet {
    /// Levels in lookup order: the first level with an active brick at a point answers there.
    pub levels: Vec<Level>,
    /// Box of all levels (lower corner).
    pub lo: Vec3,
    /// Box of all levels (upper corner).
    pub hi: Vec3,
    /// The coarsest cell size (the outside lower bound uses `3 * hc`).
    pub hc: f32,
    /// The kink cells, where `d_b` is computed exactly from the sheet's triangles and rim segments ([`kink`]).
    pub kink: Option<std::sync::Arc<kink::KinkSheet>>,
    /// The plane-record cells (ASPL), where `s` and `d_b` are the record's ([`plane_march`]); a sheet holds records or
    /// kink cells, never both.
    pub planes: Option<std::sync::Arc<plane_march::PlaneSheet>>,
}

/// What one sheet says at a point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sample {
    /// Unsigned distance `f` (after the validity rule).
    pub f: f32,
    /// Signed companion `g`.
    pub g: f32,
    /// Whether a level of the sheet answered (false: the outside lower bound).
    pub inside: bool,
    /// Whether the validity rule replaced the value.
    pub masked: bool,
    /// UV of the nearest surface point, when the sheet carries UV channels and a level answered.
    pub uv: Option<[f32; 2]>,
    /// The author normal of the nearest surface point (interpolated, not normalized), when the sheet carries the
    /// author-normal channels 4-6 and a level answered.
    pub attr_normal: Option<[f32; 3]>,
    /// The interpolated side channel `s` (0 when no level answered).
    pub s: f32,
    /// The interpolated boundary channel `d_b` (0 when no level answered, or in a brick that stores no `d_b`:
    /// every node there is `<= 0`, so the point is inside the boundary).
    pub db: f32,
    /// The quantization step of `d_b` in the answering brick (0 when the brick stores no `d_b`).
    pub db_step: f32,
    /// The bound on `|d s / d t|` and `|d d_b / d t|` along any unit direction in the answering cell,
    /// `sqrt(3) (1 + 2 max(scale_s, scale_db) / h)` (a per-cell slope bound); 0 when no level answered.
    pub lip: f32,
    /// Where `s` and `d_b` came from (one source for both: a diagnostic tag).
    pub source: plane_march::EvalSource,
}

impl Sample {
    /// How far the point is from an accepted crossing, as a quantity with slope at most [`Sample::lip`]: a crossing
    /// is accepted only where `s = 0` and `d_b <= d_b step / 2`, so `max(|s|, d_b - d_b step / 2)` (outside every
    /// level, the outside lower bound).
    #[must_use]
    pub fn reach(&self) -> f32 {
        if self.inside {
            self.s.abs().law_max(self.db - 0.5 * self.db_step)
        } else {
            self.f
        }
    }
}

/// The union of sheets.
#[derive(Debug, Clone)]
pub struct SheetField {
    /// The sheets.
    pub sheets: Vec<Sheet>,
    /// Validity rule.
    pub rule: ValidRule,
    /// A BVH over the sheet boxes (leaf entries are sheet indices), flattened ([`crate::mesh::gpu_bvh`]).
    index: FlatNodes,
    /// How a floor step looks for zeros its two ends cannot show (CPU march; see [`RootMode`]).
    root_mode: RootMode,
}

/// How the CPU march finds a zero inside a floor step whose ends have the same sign.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RootMode {
    /// The cell walk ([`cellroot`]): every floor step is walked cell by cell for the first root of each live sheet.
    /// The only mode the GPU program runs.
    #[default]
    CellWalk,
    /// The oracle's reference (not for rendering): every floor step is re-walked in 20 equal sub-steps (0.0005), each
    /// compared by sign and bisected. Elsewhere the march's own steps stand (they stay inside the free ball, so they
    /// cannot skip a zero when the bound is sound); so this is the fixed-step truth wherever the bound is sound.
    FixedFloor,
}

/// A ray hit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    /// Distance along the (unit) ray.
    pub t: f32,
    /// The sheet that owns the hit (smallest `f_k` there).
    pub sheet: usize,
    /// Unit normal from the owning sheet's `g_k` (central differences, step 0.05).
    pub normal: Vec3,
    /// UV at the hit, when the owning sheet carries UV channels.
    pub uv: Option<[f32; 2]>,
    /// The author normal at the hit (normalized), when the owning sheet carries the 3 author-normal channels
    /// (channels 4-6). Its orientation is the author's; a renderer that shades like the source mesh flips it by
    /// the side of [`Hit::normal`] it sees, as it would flip a mesh normal by the triangle's face.
    pub attr_normal: Option<Vec3>,
}

/// The result of marching one ray.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MarchResult {
    /// A hit.
    Hit(Hit),
    /// The ray reached the far distance.
    Miss,
    /// The ray ran out of steps before the far distance (neither a hit nor a miss).
    Undecided,
}

fn box_distance(p: Vec3, lo: Vec3, hi: Vec3) -> f32 {
    (lo - p).law_max(p - hi).law_max(Vec3::ZERO).length()
}

/// The one lower bound on the distance to a sheet for points with no active brick.
///
/// A point that is not finite is in no bound: +inf. Such a point is in no brick (`lookup`) either, so every
/// sheet's value and [`Sheet::sample`] are +inf there and the union is `(+inf, +inf, no sheet)`, on the CPU and the
/// GPU (a NaN would pass `f32::max` as the other operand and read `3 hc`). A march from a non-finite origin or along
/// a non-finite direction is a [`MarchResult::Miss`] on both sides: its first point is not finite, so its first
/// bound is +inf and the step passes `tmax`.
pub fn outside_lower_bound(p: Vec3, lo: Vec3, hi: Vec3, hc: f32) -> f32 {
    if !p.is_finite() {
        return f32::INFINITY;
    }
    box_distance(p, lo, hi).law_max(3.0 * hc)
}

/// The node counts per brick axis an attribute channel may use besides [`NODES`]: 2h, 4h and 8h grids.
pub const COARSE_NODES: [u32; 3] = [5, 3, 2];

/// [`Channel::nodes`] of an attribute channel that keeps only the nodes in its level's band mask.
pub const BAND: u32 = 0;

/// Words of one brick's band mask (one bit per node of the 9^3).
pub const BAND_WORDS: usize = BRICK_NODES.div_ceil(32);

impl Level {
    fn node(ch: &Channel, brick: usize, x: usize, y: usize, z: usize) -> Option<f32> {
        let row = ch.rows[brick];
        if row < 0 {
            return None;
        }
        let r = row as usize;
        let n = ch.nodes as usize;
        let q = ch.q[r * n * n * n + (x * n + y) * n + z];
        Some(f32::from(q) * ch.scale[r] + ch.offset[r])
    }

    /// A band channel's value at node `i` of active brick `brick`: `NaN` when the node is not in the band (the
    /// attribute is not stored there; a reader must not shade from it).
    fn band_node(&self, ch: &Channel, brick: usize, i: usize) -> f32 {
        let row = ch.rows[brick];
        if row < 0 {
            return 0.0;
        }
        let m = &self.band[brick * BAND_WORDS..(brick + 1) * BAND_WORDS];
        let (w, b) = (i / 32, i % 32);
        if m[w] >> b & 1 == 0 {
            return f32::NAN;
        }
        let rank = m[..w].iter().map(|x| x.count_ones()).sum::<u32>()
            + (m[w] & ((1u32 << b) - 1)).count_ones();
        let r = row as usize;
        let q = ch.q[(ch.starts[r] + rank) as usize];
        f32::from(q) * ch.scale[r] + ch.offset[r]
    }

    /// A coarse channel at the brick-local point `w` (cell units, `0..=BRICK`): trilinear on its own grid.
    fn coarse_at(ch: &Channel, brick: usize, w: [f32; 3]) -> f32 {
        let n = ch.nodes as usize;
        let stride = (BRICK / (n - 1)) as f32;
        let mut c = [0usize; 3];
        let mut t = [0.0f32; 3];
        for a in 0..3 {
            let wc = w[a] / stride;
            c[a] = (wc.floor().law_max(0.0) as usize).min(n - 2);
            t[a] = wc - c[a] as f32;
        }
        let mut acc = 0.0f32;
        for dx in 0..2 {
            for dy in 0..2 {
                for dz in 0..2 {
                    let ww = (if dx == 1 { t[0] } else { 1.0 - t[0] })
                        * (if dy == 1 { t[1] } else { 1.0 - t[1] })
                        * (if dz == 1 { t[2] } else { 1.0 - t[2] });
                    acc +=
                        ww * Self::node(ch, brick, c[0] + dx, c[1] + dy, c[2] + dz).unwrap_or(0.0);
                }
            }
        }
        acc
    }
}

struct CellLookup {
    values: [f32; 8],
    nch: usize,
    umin: f32,
    /// `max` over the cell's corners of `|s_c| - |p - c|` (the per-corner part of the masked cell's bound).
    ucorner: f32,
    q0: f32,
    q1: f32,
    h: f32,
    /// Which cell answered: level, active brick, cell `x * 64 + y * 8 + z` (for the kink cells).
    at: (usize, usize, usize),
}

impl Sheet {
    /// Check the layout every reader indexes by ([`build::sheet`] checks it on construction; a sheet assembled from
    /// its public fields is checked here, and the GPU upload checks every sheet).
    ///
    /// # Errors
    /// [`SheetFieldError::Shape`] naming the first level, channel or entry that does not fit (see the layout rules on
    /// [`build::sheet`]).
    pub fn validate(&self) -> Result<(), SheetFieldError> {
        if self.levels.is_empty() {
            return Err(SheetFieldError::Shape("a sheet has no level".into()));
        }
        for (i, lv) in self.levels.iter().enumerate() {
            build::check_level_layout(lv).map_err(|e| match e {
                SheetFieldError::Shape(m) => SheetFieldError::Shape(format!("level {i}: {m}")),
                other => other,
            })?;
        }
        if self.kink.is_some() && self.planes.is_some() {
            return Err(SheetFieldError::Shape(
                "a sheet holds both plane records and kink cells (one source per sheet)".into(),
            ));
        }
        #[cfg(not(feature = "triangle-cells"))]
        if self.kink.is_some() {
            return Err(SheetFieldError::Shape(
                "a sheet holds kink cells, and this build has no triangle-cells evaluation".into(),
            ));
        }
        if let Some(ks) = &self.kink {
            ks.covers_band(&self.levels)
                .map_err(SheetFieldError::Shape)?;
        }
        Ok(())
    }

    /// Whether a bisected sign change of this sheet's `g` at `p` is a crossing of the sheet: a level answers,
    /// unmasked, `|s| <= JUMP_S`, and `d_b <= step/2` (inside the boundary up to the rounding of the stored
    /// `d_b`; a brick that stores no `d_b` has every node `<= 0`, so its points are inside).
    /// The exact `s` and unsigned distance at `p` when `p`'s answering cell is an s cell ([`kink::CELL_S`]).
    /// In a plane-record cell the record's `s` and its step bound ([`plane_march`]); in a kink s cell (with the
    /// `triangle-cells` feature) the triangles' `s` and unsigned distance.
    pub(crate) fn exact_s_here(&self, p: Vec3) -> Option<(f32, f32)> {
        if let Some(ps) = &self.planes {
            let c = self.lookup(p, 0)?;
            let v = ps.value_at(c.at.0, c.at.1, c.at.2, p.as_dvec3())?;
            return Some((v.s as f32, v.reach as f32));
        }
        self.exact_s_kink(p)
    }

    /// The march's acceptance of a sign change of `g` bisected to `[pa, pb]` with midpoint `pm`. In a record cell a
    /// crossing is a zero of the record's `s`, never of the reach-clamped `g` (`sign(s) min(|s|, bd)` goes to zero at
    /// every leaf box face): refused (and counted) when either end lies in an empty box (ruling 12: the empty box's
    /// `+bd` against a leaf's `s` is no crossing), and when both ends lie in record leaves whose `s` keeps its sign
    /// across the bracket (a leaf's face, or a split plane between two leaves of one sign); otherwise
    /// [`Self::crossing_inside`] at the midpoint. The empty-box refusal is ruling 12's literal; in the march no bracket
    /// with an end in an empty box reaches it (in record cells a clear walk skips the `g`-bisection fallback, and the
    /// walk and the cell search refuse the empty box's face themselves; measured: the mutant accepting an empty end
    /// is red only in the direct test), so its own test calls it directly ([`Self::bracket_crossing_inside_hook`]).
    fn bracket_crossing_inside(
        &self,
        pa: Vec3,
        pb: Vec3,
        pm: Vec3,
        rule: ValidRule,
        path: plane_march::BracketPath,
    ) -> bool {
        let (va, vb) = (self.record_value_at(pa), self.record_value_at(pb));
        if va.is_some_and(|v| !v.leaf) || vb.is_some_and(|v| !v.leaf) {
            plane_march::count_empty_face_refusal();
            return false;
        }
        if let (Some(va), Some(vb)) = (va, vb) {
            if (va.s < 0.0) == (vb.s < 0.0) {
                plane_march::count_reach_zero_refusal();
                return false;
            }
        }
        let ok = self.crossing_inside(pm, rule);
        if ok {
            plane_march::count_bracket_accept(path);
        }
        ok
    }

    /// [`Self::bracket_crossing_inside`] on a constructed bracket, for the test of its empty-box refusal (shadowed in
    /// the march by the reach-zero refusal).
    #[doc(hidden)]
    #[must_use]
    #[cfg(feature = "test-hooks")]
    // ALLOW-UNWIRED: test hook compiled only with the test-hooks feature, called by the plane march tests
    pub fn bracket_crossing_inside_hook(
        &self,
        pa: Vec3,
        pb: Vec3,
        pm: Vec3,
        rule: ValidRule,
    ) -> bool {
        self.bracket_crossing_inside(pa, pb, pm, rule, plane_march::BracketPath::Plain)
    }

    /// The record value at `p` when `p` lies in a plane-record cell.
    fn record_value_at(&self, p: Vec3) -> Option<plane_march::RecordValue> {
        let ps = self.planes.as_ref()?;
        let c = self.lookup(p, 0)?;
        ps.value_at(c.at.0, c.at.1, c.at.2, p.as_dvec3())
    }

    /// The level index key of the record cell the f32 point `p` looks up (`None`: no record there).
    pub(crate) fn record_key_at(&self, p: Vec3) -> Option<(usize, usize, usize)> {
        let ps = self.planes.as_ref()?;
        let c = self.lookup(p, 0)?;
        ps.value_at(c.at.0, c.at.1, c.at.2, p.as_dvec3())?;
        Some(c.at)
    }

    /// The record of the cell `key` at `p` (clamped into that cell's box): the cell's own value, whichever cell the
    /// f32 point would look up.
    pub(crate) fn record_value_in(
        &self,
        key: (usize, usize, usize),
        p: Vec3,
    ) -> Option<plane_march::RecordValue> {
        self.planes
            .as_ref()?
            .value_at(key.0, key.1, key.2, p.as_dvec3())
    }

    /// The record cell that owns the point `o + d t`: `walked` (the cell a search started in) while the exact point
    /// (f64) lies in its closed box (up to f64 rounding), the f32 point's own lookup past it. On a face the f32 point may round into the
    /// neighbour, whose record would answer for a point of the walked cell.
    pub(crate) fn record_owner(
        &self,
        walked: Option<(usize, usize, usize)>,
        o: Vec3,
        d: Vec3,
        t: f64,
    ) -> Option<(usize, usize, usize)> {
        let ps = self.planes.as_ref()?;
        if let Some(k) = walked {
            if let Some((lo, hi)) = ps.cell_box(k.0, k.1, k.2) {
                let x = o.as_dvec3() + d.as_dvec3() * t;
                // closed box up to the f64 rounding of the point and of the box: `o + d t` carries a few ulp of its
                // coordinates and of t, and the box's corners are `L + g H` rounded to f64 (measured: walk exits 1-2
                // ulp past `hi`); 16 ulp of the larger magnitude is far below the f32 lookup's half-ulp (2^-24 relative)
                let m = x.abs();
                let tol = 16.0 * f64::EPSILON * (1.0 + m.x.law_max(m.y).law_max(m.z) + t.abs());
                if x.cmpge(lo - tol).all() && x.cmple(hi + tol).all() {
                    return Some(k);
                }
            }
        }
        self.record_key_at(o + d * t as f32)
    }

    /// The acceptance of the record of the cell `key` at `p` ([`Self::crossing_inside`] on that cell's record).
    pub(crate) fn record_accepts_in(&self, key: (usize, usize, usize), p: Vec3) -> bool {
        self.planes.as_ref().is_some_and(|ps| {
            ps.accepts_at(key.0, key.1, key.2, p.as_dvec3(), f64::from(JUMP_S))
                .unwrap_or(false)
        })
    }

    /// Whether `p` lies in an empty box of a record cell (no face crosses it: `s` there is `+bd`, see [`plane_march`]).
    pub(crate) fn record_empty_at(&self, p: Vec3) -> bool {
        self.planes.as_ref().is_some_and(|ps| {
            self.lookup(p, 0)
                .and_then(|c| ps.value_at(c.at.0, c.at.1, c.at.2, p.as_dvec3()))
                .is_some_and(|v| !v.leaf)
        })
    }

    #[cfg(feature = "triangle-cells")]
    fn exact_s_kink(&self, p: Vec3) -> Option<(f32, f32)> {
        let ks = self.kink.as_ref()?;
        let c = self.lookup(p, 0)?;
        let e = ks.exact_at(c.at.0, c.at.1, c.at.2, p)?;
        e.s.map(|s| (s, e.ud))
    }

    #[cfg(not(feature = "triangle-cells"))]
    #[allow(clippy::unused_self)]
    const fn exact_s_kink(&self, _p: Vec3) -> Option<(f32, f32)> {
        None
    }

    /// [`Self::crossing_inside`] for the cell walk (M2).
    pub(crate) fn crossing_accepted(&self, p: Vec3, rule: ValidRule) -> bool {
        self.crossing_inside(p, rule)
    }

    fn crossing_inside(&self, p: Vec3, rule: ValidRule) -> bool {
        // in a record cell the record's own acceptance (|s| <= tau_s, d_b <= EPS_SEAM; tau_s is the march's JUMP_S):
        // the level's d_b step belongs to the trilinear nodes, not to the record
        if let Some(ps) = &self.planes {
            if let Some(ok) = self.lookup(p, 0).and_then(|c| {
                ps.accepts_at(c.at.0, c.at.1, c.at.2, p.as_dvec3(), f64::from(JUMP_S))
            }) {
                return ok;
            }
        }
        let c = self.sample_geom(p, rule);
        c.inside && !c.masked && c.s.abs() <= JUMP_S && c.db <= 0.5 * c.db_step
    }

    /// The cell value at `p` from the first level that answers, interpolating the first `nmax` channels only
    /// (the march needs `s` and `d_b`; attributes are read once, at the hit).
    fn lookup(&self, p: Vec3, nmax: usize) -> Option<CellLookup> {
        // a point that is not finite is in no brick (NaN fails both bounds tests and would index brick 0)
        if !p.is_finite() {
            return None;
        }
        for (li, lv) in self.levels.iter().enumerate() {
            let u = (p - lv.lo) / lv.h;
            let b = BRICK as f32;
            let bi = [(u.x / b).floor(), (u.y / b).floor(), (u.z / b).floor()];
            if bi
                .iter()
                .zip(lv.nb.iter())
                .any(|(&v, &n)| v < 0.0 || v >= n as f32)
            {
                continue;
            }
            let (bx, by, bz) = (bi[0] as usize, bi[1] as usize, bi[2] as usize);
            let k = lv.index[(bx * lv.nb[1] as usize + by) * lv.nb[2] as usize + bz];
            if k < 0 {
                continue;
            }
            let k = k as usize;
            let w = [u.x - bi[0] * b, u.y - bi[1] * b, u.z - bi[2] * b];
            let c = [
                (w[0].floor() as usize).min(BRICK - 1),
                (w[1].floor() as usize).min(BRICK - 1),
                (w[2].floor() as usize).min(BRICK - 1),
            ];
            let t = [w[0] - c[0] as f32, w[1] - c[1] as f32, w[2] - c[2] as f32];
            let mut out = CellLookup {
                values: [0.0; 8],
                nch: lv.channels.len().min(8).min(nmax),
                umin: f32::INFINITY,
                ucorner: f32::NEG_INFINITY,
                q0: 0.0,
                q1: 0.0,
                h: lv.h,
                at: (li, k, (c[0] * BRICK + c[1]) * BRICK + c[2]),
            };
            for (ci, ch) in lv.channels.iter().take(8.min(nmax)).enumerate() {
                let mut acc = 0.0f32;
                let row = ch.rows[k];
                if row >= 0 && ch.nodes == BAND {
                    for dx in 0..2 {
                        for dy in 0..2 {
                            for dz in 0..2 {
                                let ww = (if dx == 1 { t[0] } else { 1.0 - t[0] })
                                    * (if dy == 1 { t[1] } else { 1.0 - t[1] })
                                    * (if dz == 1 { t[2] } else { 1.0 - t[2] });
                                // a corner of weight 0 is not read (outside the band it is NaN, and 0 x NaN is NaN)
                                if ww == 0.0 {
                                    continue;
                                }
                                let i = ((c[0] + dx) * NODES + c[1] + dy) * NODES + c[2] + dz;
                                acc += ww * lv.band_node(ch, k, i);
                            }
                        }
                    }
                } else if row >= 0 && ch.nodes != NODES as u32 {
                    acc = Level::coarse_at(ch, k, w);
                } else if row >= 0 {
                    for dx in 0..2 {
                        for dy in 0..2 {
                            for dz in 0..2 {
                                let ww = (if dx == 1 { t[0] } else { 1.0 - t[0] })
                                    * (if dy == 1 { t[1] } else { 1.0 - t[1] })
                                    * (if dz == 1 { t[2] } else { 1.0 - t[2] });
                                let v = Level::node(ch, k, c[0] + dx, c[1] + dy, c[2] + dz)
                                    .unwrap_or(0.0);
                                acc += ww * v;
                                if ci == 0 {
                                    out.umin = out.umin.law_min(v.abs());
                                    let (ex, ey, ez) =
                                        (t[0] - dx as f32, t[1] - dy as f32, t[2] - dz as f32);
                                    let dist = lv.h * (ex * ex + ey * ey + ez * ez).sqrt();
                                    out.ucorner = out.ucorner.law_max(v.abs() - dist);
                                }
                            }
                        }
                    }
                    if ci == 0 {
                        out.q0 = ch.scale[row as usize];
                    } else if ci == 1 {
                        out.q1 = ch.scale[row as usize];
                    }
                }
                out.values[ci] = acc;
            }
            return Some(out);
        }
        None
    }

    /// The sheet's value at `p` under `rule`, with every stored channel (UV and author normal included).
    pub fn sample(&self, p: Vec3, rule: ValidRule) -> Sample {
        self.sample_n(p, rule, 8)
    }

    /// The geometric part of [`Sheet::sample`] (`f`, `g`, `s`, `d_b`; no attributes): what marching needs.
    pub(crate) fn sample_geom(&self, p: Vec3, rule: ValidRule) -> Sample {
        self.sample_n(p, rule, 2)
    }

    fn sample_n(&self, p: Vec3, rule: ValidRule, nmax: usize) -> Sample {
        let Some(c) = self.lookup(p, nmax) else {
            let v = outside_lower_bound(p, self.lo, self.hi, self.hc);
            return Sample {
                f: v,
                g: v,
                inside: false,
                masked: false,
                uv: None,
                attr_normal: None,
                s: 0.0,
                db: 0.0,
                db_step: 0.0,
                lip: 0.0,
                source: plane_march::EvalSource::Interp,
            };
        };
        // in a flagged cell s and / or d_b are the exact values from the cell's triangles and rim segments, not the
        // interpolation ([`kink`])
        let (mut s, mut db) = (c.values[0], c.values[1]);
        let (mut ex_uv, mut ex_nrm) = (None, None);
        let mut source = plane_march::EvalSource::Interp;
        // in a plane-record cell s and d_b are the record's, and the step bound is the record's reach (the distance
        // to the leaf's own zero set, at most the distance to the leaf box's boundary): no validity mask, no
        // interpolation ([`plane_march`]); attributes stay trilinear until the attribute maps (design step 6)
        let record = self
            .planes
            .as_ref()
            .filter(|_| nmax >= 2)
            .and_then(|ps| ps.value_at(c.at.0, c.at.1, c.at.2, p.as_dvec3()));
        if let Some(v) = record {
            s = v.s as f32;
            db = v.db as f32;
            source = plane_march::EvalSource::Record;
        } else if let Some(e) = self.kink_exact(&c, p, nmax) {
            s = e.s.unwrap_or(s);
            db = e.db.unwrap_or(db);
            // and the attributes of the exact closest point (its face's corners by the barycentric weights), so a hit
            // that the exact s moved reads the UV / author normal of where it is, not a blend across a seam
            (ex_uv, ex_nrm) = (e.uv, e.nrm);
            source = plane_march::EvalSource::Triangle;
        }
        let (f, g, masked) = if let Some(v) = record {
            let f = v.reach as f32;
            // g carries the sign of s also where the reach is 0 (on a leaf box's face): -f would be -0 there, which
            // every sign test of the march, (g < 0), reads as not negative, so a bisection was steered to the face and
            // a root of s in the same step was skipped. Only record cells take this branch, so no other sheet's g moves
            (
                f,
                if s < 0.0 {
                    -f.law_max(f32::MIN_POSITIVE)
                } else {
                    f
                },
                false,
            )
        } else if rule == ValidRule::CellV1 && c.umin > HALF_DIAG * c.h + c.q0 {
            let v = (c.umin - c.q0 - HALF_DIAG * c.h)
                .law_max(c.ucorner - c.q0)
                .law_max(masked_floor(c.h));
            (v, v, true)
        } else {
            let f = (s * s + db.law_max(0.0) * db.law_max(0.0)).sqrt();
            (f, if s < 0.0 { -f } else { f }, false)
        };
        // an attribute read from a corner outside its band is NaN: that attribute is None (as on the GPU), unless the
        // kink face supplied it
        let uv = if c.nch >= 4 {
            Some(ex_uv.unwrap_or([c.values[2], c.values[3]]))
                .filter(|u| u.iter().all(|x| x.is_finite()))
        } else {
            None
        };
        let attr_normal = (c.nch >= 7)
            .then(|| ex_nrm.unwrap_or([c.values[4], c.values[5], c.values[6]]))
            .filter(|n| n.iter().all(|x| x.is_finite()));
        Sample {
            f,
            g,
            inside: true,
            masked,
            uv,
            attr_normal,
            s,
            db,
            db_step: c.q1,
            lip: SQRT3 * (1.0 + 2.0 * c.q0.law_max(c.q1) / c.h),
            source,
        }
    }

    #[cfg(feature = "triangle-cells")]
    fn kink_exact(&self, c: &CellLookup, p: Vec3, nmax: usize) -> Option<kink::Exact> {
        self.kink
            .as_ref()
            .filter(|_| nmax >= 2)
            .and_then(|ks| ks.exact_at(c.at.0, c.at.1, c.at.2, p))
    }

    #[cfg(not(feature = "triangle-cells"))]
    #[allow(clippy::unused_self)]
    const fn kink_exact(&self, _c: &CellLookup, _p: Vec3, _nmax: usize) -> Option<kink::Exact> {
        None
    }
}

impl SheetField {
    /// A field over `sheets` under `rule`; builds the BVH over the sheet boxes.
    pub fn new(sheets: Vec<Sheet>, rule: ValidRule) -> Self {
        let boxes: Vec<Aabb> = sheets.iter().map(|s| Aabb::new(s.lo, s.hi)).collect();
        let tree = BvhNode::build_over_boxes(&boxes, SHEET_BVH_LEAF as usize);
        Self {
            sheets,
            rule,
            index: flatten_nodes(tree.as_ref()),
            root_mode: RootMode::CellWalk,
        }
    }

    /// The step margin: [`kink::KINK_STEP_MARGIN`] when a sheet carries kink cells, else 0 (the march is then as before).
    #[must_use]
    pub fn step_margin(&self) -> f32 {
        if self
            .sheets
            .iter()
            .any(|s| s.kink.is_some() || s.planes.is_some())
        {
            kink::KINK_STEP_MARGIN
        } else {
            0.0
        }
    }

    /// How floor steps are searched (the GPU program is compiled for it).
    #[must_use]
    pub const fn root_mode(&self) -> RootMode {
        self.root_mode
    }

    /// Choose how floor steps are searched (CPU march, and the GPU program compiled from this field).
    pub const fn set_root_mode(&mut self, mode: RootMode) {
        self.root_mode = mode;
    }

    /// The flattened BVH over the sheet boxes.
    pub const fn index(&self) -> &FlatNodes {
        &self.index
    }

    fn node(&self, i: u32) -> (Vec3, Vec3, u32, u32) {
        let n = &self.index.nodes[i as usize * 8..i as usize * 8 + 8];
        let f = |w: u32| f32::from_bits(w);
        (
            Vec3::new(f(n[0]), f(n[1]), f(n[2])),
            Vec3::new(f(n[4]), f(n[5]), f(n[6])),
            n[3],
            n[7],
        )
    }

    /// The sheets whose box holds `p`, ascending (a parent-link walk of the BVH, no stack).
    pub fn sheets_containing(&self, p: Vec3) -> Vec<usize> {
        let mut out = Vec::new();
        if self.index.nodes.is_empty() {
            return out;
        }
        let inside = |lo: Vec3, hi: Vec3| p.cmpge(lo).all() && p.cmple(hi).all();
        let (rlo, rhi, _, _) = self.node(0);
        if !inside(rlo, rhi) {
            return out;
        }
        const NONE: u32 = u32::MAX;
        let (mut at, mut prev) = (0u32, NONE);
        loop {
            let (_, _, a, b) = self.node(at);
            if a & LEAF != 0 {
                let first = (a & !LEAF) as usize;
                for &k in &self.index.leaf_entries[first..first + b as usize] {
                    if self.sheet_in_box(k as usize, p) {
                        out.push(k as usize);
                    }
                }
            } else {
                let (llo, lhi, _, _) = self.node(a);
                let (blo, bhi, _, _) = self.node(b);
                let (in_l, in_r) = (inside(llo, lhi), inside(blo, bhi));
                if prev == NONE || prev == self.index.parents[at as usize] {
                    if in_l {
                        prev = at;
                        at = a;
                        continue;
                    }
                    if in_r {
                        prev = at;
                        at = b;
                        continue;
                    }
                } else if prev == a && in_r {
                    prev = at;
                    at = b;
                    continue;
                }
            }
            if at == 0 {
                break;
            }
            prev = at;
            at = self.index.parents[at as usize];
        }
        out.sort_unstable();
        out
    }

    /// The union value `(f, g, owning sheet)` at `p`: min over sheets of (`f_k` inside sheet k's box, else the
    /// outside lower bound), lowest index on ties. A BVH walk, nearer child first, that skips a node whose box
    /// is farther than the best value so far (every sheet in it is at least that far); equals
    /// [`Self::eval_linear`] bit for bit.
    pub fn eval(&self, p: Vec3) -> (f32, f32, Option<usize>) {
        let (mut fb, mut gb, mut kb) = (f32::INFINITY, f32::INFINITY, None::<usize>);
        if self.index.nodes.is_empty() {
            return (fb, gb, kb);
        }
        const NONE: u32 = u32::MAX;
        let (mut at, mut prev) = (0u32, NONE);
        loop {
            let (_, _, a, b) = self.node(at);
            if a & LEAF != 0 {
                let first = (a & !LEAF) as usize;
                for &k in &self.index.leaf_entries[first..first + b as usize] {
                    let k = k as usize;
                    let sh = &self.sheets[k];
                    let (v, w) = if box_distance(p, sh.lo, sh.hi) == 0.0 {
                        let s = sh.sample_geom(p, self.rule);
                        (s.f, s.g)
                    } else {
                        let v = outside_lower_bound(p, sh.lo, sh.hi, sh.hc);
                        (v, v)
                    };
                    if v < fb || (v == fb && kb.is_some_and(|kk| k < kk)) {
                        fb = v;
                        gb = w;
                        kb = Some(k);
                    }
                }
            } else {
                let (llo, lhi, _, _) = self.node(a);
                let (rlo, rhi, _, _) = self.node(b);
                let (dl, dr) = (box_distance(p, llo, lhi), box_distance(p, rlo, rhi));
                let (first, df, second, ds) = if dr < dl {
                    (b, dr, a, dl)
                } else {
                    (a, dl, b, dr)
                };
                if prev == NONE || prev == self.index.parents[at as usize] {
                    if df <= fb {
                        prev = at;
                        at = first;
                        continue;
                    }
                    if ds <= fb {
                        prev = at;
                        at = second;
                        continue;
                    }
                } else if prev == first && ds <= fb {
                    prev = at;
                    at = second;
                    continue;
                }
            }
            if at == 0 {
                break;
            }
            prev = at;
            at = self.index.parents[at as usize];
        }
        (fb, gb, kb)
    }

    /// March one ray (`dir` unit length) up to `tmax` with at most `steps` steps (BVH-backed; equals
    /// [`Self::march_linear`]).
    pub fn march(&self, origin: Vec3, dir: Vec3, tmax: f32, steps: u32) -> MarchResult {
        self.march_with(origin, dir, tmax, steps, true, None, None)
    }

    /// [`Self::march_decided`] recording each step: the march itself (same code path), plus per step the position
    /// `t`, the step taken and the live sheets sampled. For profiling heavy rays.
    ///
    /// # Errors
    /// As [`decided_steps`].
    pub fn march_profile(
        &self,
        origin: Vec3,
        dir: Vec3,
        tmax: f32,
    ) -> Result<(MarchResult, Vec<StepRecord>), SheetFieldError> {
        let steps = decided_steps(tmax)?;
        let mut rec = Vec::new();
        let m = self.march_with(origin, dir, tmax, steps, true, Some(&mut rec), None);
        Ok((m, rec))
    }

    /// Whether a hit at `t` of sheet `k` along `origin + dir t` is the same crossing as the reference's hit at
    /// `t_ref` ([`RootMode::FixedFloor`]): `|t - t_ref| <= REFERENCE_T_TOL`, or else the sheet's stored `|s|` stays
    /// within [`JUMP_S`] all along between the two, sampled every `REFERENCE_T_TOL / 10` (both are crossings by the
    /// march's own acceptance rule, within the field's quantisation: bricks are quantised apart, so `s` can jump at a
    /// face, and the two can then differ by the jump over the slope of `s` along the ray, which grows without bound
    /// as the ray grazes). A hit on another surface (through the near one) leaves `|s|` far above `JUMP_S` between.
    #[must_use]
    pub fn hit_agrees_with_reference(
        &self,
        k: usize,
        origin: Vec3,
        dir: Vec3,
        t: f32,
        t_ref: f32,
    ) -> bool {
        if (t - t_ref).abs() <= REFERENCE_T_TOL {
            return true;
        }
        let Some(sh) = self.sheets.get(k) else {
            return false;
        };
        let (a, b) = (t.law_min(t_ref), t.law_max(t_ref));
        let n = ((b - a) / (REFERENCE_T_TOL / 10.0)).ceil() as usize;
        (0..=n).all(|i| {
            let p = origin + dir * (a + (b - a) * i as f32 / n as f32);
            sh.sample(p, self.rule).s.abs() <= JUMP_S
        })
    }

    /// [`Self::march`] with the budget from [`decided_steps`]: the result is a hit or a miss, never undecided.
    ///
    /// # Errors
    /// As [`decided_steps`]: a `tmax` no step budget decides is refused, not marched.
    pub fn march_decided(
        &self,
        origin: Vec3,
        dir: Vec3,
        tmax: f32,
    ) -> Result<MarchResult, SheetFieldError> {
        Ok(self.march(origin, dir, tmax, decided_steps(tmax)?))
    }

    /// Whether the field accepts a crossing within `eps` of `q` along the unit normal `n`: the march's first accepted
    /// crossing on the segment `q - eps n .. q + eps n` (its own acceptance rule, [`Self::march_decided`]) exists.
    ///
    /// The truth side of G1 uses it with `q` a truth hit and `n` the truth normal there, so the distance it bounds is
    /// the normal (point-to-plane) distance, not a distance along the camera ray. `eps` is the caller's: G1 passes
    /// `EPS_SEAM` ([`plane_cell::EPS_SEAM`]), which holds the field's zero set to the truth on plane cells by the
    /// certificate's margin ([`plane_cell::margin`], at most `EPS_SEAM / 4`) plus the quantisation bound
    /// ([`plane_cell::position_bound`], at most a quarter of the margin for `h <= 0.458` mm and at most `EPS_SEAM / 4`
    /// for `h <= 1.83` mm), i.e. at most `EPS_SEAM / 2`, with the rest left to the march's acceptance. A second
    /// surface within `eps` of `q` also counts (layers closer than `2 eps` are not told apart).
    ///
    /// # Errors
    /// As [`Self::march_decided`]: a window no step budget decides is refused, not read as "not accepted". Also
    /// [`SheetFieldError::Range`] for `eps` not finite or `<= 0`, and for `n` not finite or not unit length.
    pub fn accepts_within(&self, q: Vec3, n: Vec3, eps: f32) -> Result<bool, SheetFieldError> {
        if !eps.is_finite() || eps <= 0.0 {
            return Err(SheetFieldError::Range(format!("accepts_within: eps {eps}")));
        }
        // n must be unit length: the window is measured along it (|n| = 1 within 1e-4, a few f32 ulps of a normalised vector)
        if !n.is_finite() || (n.length() - 1.0).abs() > 1e-4 {
            return Err(SheetFieldError::Range(format!(
                "accepts_within: |n| {}",
                n.length()
            )));
        }
        let hit = self.march_decided(q - n * eps, n, 2.0 * eps)?;
        Ok(matches!(hit, MarchResult::Hit(h) if h.t <= 2.0 * eps))
    }
}

impl SheetField {
    /// The union value by a linear scan over all sheets (the reference the BVH-backed [`Self::eval`] equals).
    pub fn eval_linear(&self, p: Vec3) -> (f32, f32, Option<usize>) {
        let (mut fb, mut gb, mut kb) = (f32::INFINITY, f32::INFINITY, None);
        for (k, sh) in self.sheets.iter().enumerate() {
            let (v, w) = if box_distance(p, sh.lo, sh.hi) == 0.0 {
                let s = sh.sample_geom(p, self.rule);
                (s.f, s.g)
            } else {
                let v = outside_lower_bound(p, sh.lo, sh.hi, sh.hc);
                (v, v)
            };
            if v < fb {
                fb = v;
                gb = w;
                kb = Some(k);
            }
        }
        (fb, gb, kb)
    }

    fn sheet_in_box(&self, k: usize, p: Vec3) -> bool {
        let sh = &self.sheets[k];
        p.cmpge(sh.lo).all() && p.cmple(sh.hi).all()
    }

    /// The reference march for the oracles (not for rendering): a fixed step `h` from `t = 0`, each step's sheets
    /// compared by the sign of `g` at its two ends and bisected as [`Self::march`]; no bound and no floor. It is the
    /// truth wherever no sheet has two zeros closer than `h` along the ray. Rays that reach `tmax` are a miss.
    #[must_use]
    pub fn march_fixed_step(&self, origin: Vec3, dir: Vec3, tmax: f32, h: f32) -> MarchResult {
        let k_n = self.sheets.len();
        let mut gprev: Vec<Option<f32>> = (0..k_n)
            .map(|k| {
                self.sheet_in_box(k, origin)
                    .then(|| self.sheets[k].sample_geom(origin, self.rule).g)
            })
            .collect();
        let mut i = 1u64;
        let mut tprev = 0.0f64;
        loop {
            let t = (i as f64 * f64::from(h)).law_min(f64::from(tmax));
            let p = origin + dir * t as f32;
            let mut thit = f32::INFINITY;
            let mut khit = 0usize;
            let mut gcur: Vec<Option<f32>> = vec![None; k_n];
            for k in (0..k_n).filter(|&k| self.sheet_in_box(k, p)) {
                let sh = &self.sheets[k];
                let gc = sh.sample_geom(p, self.rule).g;
                gcur[k] = Some(gc);
                let Some(gp) = gprev[k] else { continue };
                if (gc < 0.0) == (gp < 0.0) {
                    continue;
                }
                let (mut a, mut b, mut ga) = (tprev as f32, t as f32, gp);
                for _ in 0..30 {
                    let mid = f32::midpoint(a, b);
                    let gm = sh.sample_geom(origin + dir * mid, self.rule).g;
                    if (gm < 0.0) == (ga < 0.0) {
                        a = mid;
                        ga = gm;
                    } else {
                        b = mid;
                    }
                }
                let tm = f32::midpoint(a, b);
                if tm < thit
                    && sh.bracket_crossing_inside(
                        origin + dir * a,
                        origin + dir * b,
                        origin + dir * tm,
                        self.rule,
                        plane_march::BracketPath::FixedStep,
                    )
                {
                    thit = tm;
                    khit = k;
                }
            }
            if thit.is_finite() {
                return MarchResult::Hit(self.hit_on(origin + dir * thit, thit, khit));
            }
            if t >= f64::from(tmax) {
                return MarchResult::Miss;
            }
            tprev = t;
            gprev = gcur;
            i += 1;
        }
    }

    /// [`Self::march`] with linear scans over all sheets (the reference the BVH-backed march equals).
    pub fn march_linear(&self, origin: Vec3, dir: Vec3, tmax: f32, steps: u32) -> MarchResult {
        self.march_with(origin, dir, tmax, steps, false, None, None)
    }

    /// [`Self::march`] (or [`Self::march_linear`] when `linear`) with its decision data: which rule decided, the
    /// last sample's `t` and the first live sheet's `g` there. Diagnostics only (the oracle of a window that ends on
    /// a zero); same code path as the march.
    pub fn march_decision(
        &self,
        origin: Vec3,
        dir: Vec3,
        tmax: f32,
        steps: u32,
        linear: bool,
    ) -> (MarchResult, MarchDecision) {
        let mut d = MarchDecision {
            by: DecidedBy::Undecided,
            t_last: f32::NAN,
            t_prev: f32::NAN,
            floor_step: false,
            g_last: f32::NAN,
        };
        let m = self.march_with(origin, dir, tmax, steps, !linear, None, Some(&mut d));
        (m, d)
    }

    #[allow(clippy::too_many_arguments)]
    fn march_with(
        &self,
        origin: Vec3,
        dir: Vec3,
        tmax: f32,
        steps: u32,
        bvh: bool,
        mut rec: Option<&mut Vec<StepRecord>>,
        mut dec: Option<&mut MarchDecision>,
    ) -> MarchResult {
        let k_n = self.sheets.len();
        // per live sheet: (g, |s|, the slope bound) at the previous step
        let mut gprev: Vec<Option<(f32, f32, f32)>> = (0..k_n)
            .map(|k| {
                if self.sheet_in_box(k, origin) {
                    let c = self.sheets[k].sample_geom(origin, self.rule);
                    Some((c.g, c.reach(), c.lip))
                } else {
                    None
                }
            })
            .collect();
        let (mut t, mut tprev) = (0.0f32, 0.0f32);
        let margin = self.step_margin();
        // whether the step that ended at `t` was a floor step (its start's bound was below MIN_STEP)
        let mut floor_step = false;
        for _ in 0..steps {
            let p = point_at(origin, dir, t);
            let (dd, _, dd_k) = if bvh {
                self.eval(p)
            } else {
                self.eval_linear(p)
            };
            let mut thit = f32::INFINITY;
            let mut khit = 0usize;
            let mut by_hit = DecidedBy::EndSign;
            let mut gcur: Vec<Option<(f32, f32, f32)>> = vec![None; k_n];
            let live: Vec<usize> = if bvh {
                self.sheets_containing(p)
            } else {
                (0..k_n).filter(|&k| self.sheet_in_box(k, p)).collect()
            };
            let n_live = live.len();
            let first_live = live.first().copied();
            for k in live {
                let sh = &self.sheets[k];
                let cs = sh.sample_geom(p, self.rule);
                let gc = cs.g;
                gcur[k] = Some((gc, cs.reach(), cs.lip));
                if t <= 0.0 {
                    continue;
                }
                let Some((gp, sp, lp)) = gprev[k] else {
                    continue;
                };
                if self.root_mode == RootMode::FixedFloor && floor_step {
                    let n = FLOOR_SUBSAMPLES;
                    let mut gq = gp;
                    let mut tq = tprev;
                    for j in 1..=n {
                        let tj = if j == n {
                            t
                        } else {
                            tprev + (t - tprev) * j as f32 / n as f32
                        };
                        let gj = sh.sample_geom(point_at(origin, dir, tj), self.rule).g;
                        if (gj < 0.0) != (gq < 0.0) {
                            let (mut a, mut b, mut ga) = (tq, tj, gq);
                            for _ in 0..30 {
                                let mid = f32::midpoint(a, b);
                                let gm = sh.sample_geom(point_at(origin, dir, mid), self.rule).g;
                                if (gm < 0.0) == (ga < 0.0) {
                                    a = mid;
                                    ga = gm;
                                } else {
                                    b = mid;
                                }
                            }
                            let tm = f32::midpoint(a, b);
                            if sh.bracket_crossing_inside(
                                point_at(origin, dir, a),
                                point_at(origin, dir, b),
                                point_at(origin, dir, tm),
                                self.rule,
                                plane_march::BracketPath::FloorSub,
                            ) {
                                if tm < thit {
                                    thit = tm;
                                    khit = k;
                                    by_hit = if j == n {
                                        DecidedBy::EndSign
                                    } else {
                                        DecidedBy::Root
                                    };
                                }
                                break;
                            }
                        }
                        gq = gj;
                        tq = tj;
                    }
                    continue;
                }
                if self.root_mode == RootMode::CellWalk && floor_step {
                    // M2: a floor step may hold zeros its ends cannot show; walk it cell by cell
                    match sh.walk_first_root(origin, dir, tprev, t, self.rule) {
                        cellroot::Walk::Root(tr) => {
                            if tr < thit {
                                thit = tr;
                                khit = k;
                                by_hit = DecidedBy::Root;
                            }
                        }
                        cellroot::Walk::Clear(_) => {
                            // a crossing exists when the step's ends have opposite signs, whatever the walk
                            // located: the walk only places roots, and a root it rounds past the step's end (the
                            // f32 walk on the GPU when the end lands an ulp after the surface) must not turn the
                            // sign change into a clear step (the GPU f32 reason is waived for record cells while
                            // they march on the CPU only: the GPU march of records is a later step and brings its
                            // own rule). Not in a record cell: there a clear walk means the
                            // record s has no accepted root in the step (the walk reads the same s, and g carries
                            // its sign), so the sign change is a refused one (an empty box's face) and is skipped
                            if (gc < 0.0) != (gp < 0.0) {
                                let (mut a, mut b, mut ga) = (tprev, t, gp);
                                for _ in 0..30 {
                                    let mid = f32::midpoint(a, b);
                                    let gm =
                                        sh.sample_geom(point_at(origin, dir, mid), self.rule).g;
                                    if (gm < 0.0) == (ga < 0.0) {
                                        a = mid;
                                        ga = gm;
                                    } else {
                                        b = mid;
                                    }
                                }
                                let tm = f32::midpoint(a, b);
                                // a bracket across a record / non-record face: its crossing point's f32 rounding
                                // picks the side (skipped on the record side); counted so a test can pin that the
                                // bracket accepts none of these
                                let face = sh.record_value_at(point_at(origin, dir, a)).is_some()
                                    != sh.record_value_at(point_at(origin, dir, b)).is_some();
                                if sh.record_value_at(point_at(origin, dir, tm)).is_some() {
                                    plane_march::count_fallback_record_skip();
                                    if face {
                                        plane_march::count_fallback_face(false);
                                    }
                                } else {
                                    let accepted = tm < thit
                                        && sh.bracket_crossing_inside(
                                            point_at(origin, dir, a),
                                            point_at(origin, dir, b),
                                            point_at(origin, dir, tm),
                                            self.rule,
                                            plane_march::BracketPath::WalkFallback,
                                        );
                                    if face {
                                        plane_march::count_fallback_face(accepted);
                                    }
                                    if accepted {
                                        thit = tm;
                                        khit = k;
                                        by_hit = DecidedBy::EndSign;
                                    }
                                }
                            }
                        }
                        cellroot::Walk::Exhausted => return MarchResult::Undecided,
                    }
                    continue;
                }
                let _ = (sp, lp);
                if (gc < 0.0) == (gp < 0.0) {
                    // not a floor step: the step stayed inside the free ball, so ends of one sign hold no zero
                    continue;
                }
                let (mut a, mut b, mut ga) = (tprev, t, gp);
                for _ in 0..30 {
                    let mid = f32::midpoint(a, b);
                    let gm = sh.sample_geom(point_at(origin, dir, mid), self.rule).g;
                    if (gm < 0.0) == (ga < 0.0) {
                        a = mid;
                        ga = gm;
                    } else {
                        b = mid;
                    }
                }
                let tm = f32::midpoint(a, b);
                if tm < thit
                    && sh.bracket_crossing_inside(
                        point_at(origin, dir, a),
                        point_at(origin, dir, b),
                        point_at(origin, dir, tm),
                        self.rule,
                        plane_march::BracketPath::Plain,
                    )
                {
                    thit = tm;
                    khit = k;
                    by_hit = DecidedBy::EndSign;
                }
            }
            let g_last = first_live.and_then(|k| gcur[k]).map_or(f32::NAN, |c| c.0);
            let (t_from, from_floor) = (tprev, floor_step);
            if thit.is_finite() {
                if let Some(d) = dec.as_deref_mut() {
                    *d = MarchDecision {
                        by: by_hit,
                        t_last: t,
                        t_prev: t_from,
                        floor_step: from_floor,
                        g_last,
                    };
                }
                return MarchResult::Hit(self.hit_on(point_at(origin, dir, thit), thit, khit));
            }
            tprev = t;
            gprev = gcur;
            if let Some(r) = rec.as_deref_mut() {
                let (dd_masked, dd_s) = dd_k.map_or((false, f32::NAN), |k| {
                    let c = self.sheets[k].sample_geom(p, self.rule);
                    (c.masked, if c.inside { c.s.abs() } else { f32::NAN })
                });
                r.push(StepRecord {
                    t,
                    step: (dd - margin).law_max(MIN_STEP),
                    dd,
                    n_live: n_live as u32,
                    dd_sheet: dd_k,
                    dd_masked,
                    dd_s,
                });
            }
            // the step just checked ended at tmax: the whole window [0, tmax] has been sampled
            if t >= tmax {
                if let Some(d) = dec.as_deref_mut() {
                    *d = MarchDecision {
                        by: DecidedBy::NoCrossing,
                        t_last: t,
                        t_prev: t_from,
                        floor_step: from_floor,
                        g_last,
                    };
                }
                return MarchResult::Miss;
            }
            let dd_step = dd - margin;
            floor_step = dd_step < MIN_STEP;
            // the last step is cut at tmax and its end sampled like any other, so a crossing in (t_last, tmax] is
            // found (a step that stopped short of tmax without sampling there would lose it)
            t = (t + dd_step.law_max(MIN_STEP)).law_min(tmax);
        }
        MarchResult::Undecided
    }

    /// The hit at `p` on sheet `k` (the sheet whose crossing it is): normal = the gradient of the sheet's own
    /// side channel `s` (central differences, 0.05 mm); the distance `g` would bend it toward the rim where
    /// `d_b > 0` reaches the stencil. UV from its channels.
    fn hit_on(&self, p: Vec3, t: f32, k: usize) -> Hit {
        let e = 0.05f32;
        let sh = &self.sheets[k];
        let s = |q: Vec3| sh.sample_geom(q, self.rule).s;
        let n = Vec3::new(
            s(p + Vec3::X * e) - s(p - Vec3::X * e),
            s(p + Vec3::Y * e) - s(p - Vec3::Y * e),
            s(p + Vec3::Z * e) - s(p - Vec3::Z * e),
        );
        let at = sh.sample(p, self.rule);
        let normal = if n.length() > 1e-12 {
            n.normalize()
        } else {
            Vec3::Z
        };
        Hit {
            t,
            sheet: k,
            normal,
            uv: at.uv,
            attr_normal: at
                .attr_normal
                .map(Vec3::from_array)
                .filter(|n| n.length() > 1e-12)
                .map(Vec3::normalize),
        }
    }
}
