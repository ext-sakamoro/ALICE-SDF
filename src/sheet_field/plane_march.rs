//! The march's reader of the plane records (ASPL): in a record cell, `s` and `d_b` are the record's, not the trilinear
//! interpolation and not the triangles of the ASKC sidecar.
//!
//! Rules (fixed in the design note before the code, items 11-14 of the record march addendum):
//! - Leaf pick: the f64 point is first clamped into the record cell's box, then the tree is descended; at a split node
//!   the child is chosen per axis by `x >= m` (`m` the box's midpoint as [`child_box`] computes it), so a point on a
//!   split plane goes to the upper child.
//! - A record leaf gives `s = record.s(x)` and `d_b = record.d_b(x)` in f64, rounded to f32 once by the caller.
//! - An empty box (no face crosses it) gives `s = +bd` and `d_b` = [`D_B_OUTSIDE`]: it never accepts a crossing. The sign
//!   of `s` there is fixed positive: it is not read from anything (no surface is in the box, so no sign is defined; a
//!   sign change at its face against a record leaf is bisected to the face and the crossing test reads the side the
//!   midpoint falls on, so a real facet meeting the face is accepted from the leaf side and a jump is refused).
//! - The step bound in a record cell: `f = min(|s|, bd)` for a record leaf and `bd` for an empty box, `bd` the distance
//!   from the clamped point to the leaf's (or empty box's) boundary. A leaf's planes stand for the surface only inside
//!   its box, and `|s|` (a min / max of planes, 1-Lipschitz) bounds the distance to the leaf's own zero set; any
//!   surface outside the box is at least `bd` away.
//! - One source per sample: a record cell's `s` and `d_b` come from the same record (the evaluation tag
//!   [`EvalSource::Record`]).
//!
//! Attach: [`attach_planes`] refuses a file with fewer sheets than asked, a sheet that already holds kink cells (one
//! sheet takes records or triangles, never both), and records built on another level index (digest, level count or a
//! brick that is not active).

use std::sync::Arc;

use glam::DVec3;

use super::plane_cell::{cell_centre_size, child_box, Built, D_B_OUTSIDE};
use super::plane_file::AsplFile;
use super::Sheet;
use crate::compiled::real::LawMinMax;

/// Where a sample's `s` and `d_b` came from.
///
/// Diagnostic only (ruling 14(ii) of the record march): the march never branches on it and nothing counts a mismatch
/// between the tag and the source that was read; tests read it to see which path answered a sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EvalSource {
    /// The trilinear interpolation of the stored nodes.
    Interp,
    /// A plane record of the ASPL sidecar.
    Record,
    /// The triangles and rim segments of the ASKC sidecar.
    Triangle,
}

/// What a record cell says at a point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RecordValue {
    /// `s` (the combine of the leaf's surface planes), or `+bd` in an empty box.
    pub s: f64,
    /// `d_b` (the combine of the selected plane's rim planes), or [`D_B_OUTSIDE`] in an empty box.
    pub db: f64,
    /// The step bound: `min(|s|, bd)` in a record leaf, `bd` in an empty box.
    pub reach: f64,
    /// Whether the point fell in a record leaf (false: an empty box).
    pub leaf: bool,
}

/// One stored record cell: its place in the level index, its box and its decoded tree.
#[derive(Debug, Clone)]
struct Cell {
    key: (usize, usize, usize),
    lo: DVec3,
    hi: DVec3,
    tree: Built,
}

/// A sheet's record cells, decoded once at attach, looked up by (level, active brick, cell).
#[derive(Debug, Clone)]
pub struct PlaneSheet {
    cells: Vec<Cell>,
}

thread_local! {
    /// Bisected sign changes refused where one side lay in an empty box of a record cell (ruling 12: the cost report).
    static EMPTY_FACE_REFUSALS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Count one refused sign change at an empty box's face (the march calls this; never read by the march itself).
pub(crate) fn count_empty_face_refusal() {
    EMPTY_FACE_REFUSALS.with(|c| c.set(c.get() + 1));
}

/// The sign changes this thread's marches bisected and refused where one side lay in an empty box of a record cell,
/// since the last call, and reset the count.
///
/// An empty box reads `s = +bd` whatever side of the solid it lies on, so where it meets a record leaf with `s < 0` the
/// march sees a sign change, bisects it to the face and refuses it (`d_b` there is the empty box's outside constant or
/// the leaf's `s` is not near 0). This count is the cost of that rule, reported per scene.
#[must_use]
pub fn take_empty_face_refusals() -> usize {
    EMPTY_FACE_REFUSALS.with(|c| c.replace(0))
}

/// The march's accept paths that bisect a sign change of `g` between two step ends.
///
/// Counted per path by [`count_bracket_accept`] and read by [`take_bracket_accepts`]: the reference fixed-step march,
/// a fixed-floor sub-step, the cell walk's sign-change fallback, and a plain (not floor) step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BracketPath {
    /// `SheetField::march_fixed_step`.
    FixedStep = 0,
    /// A floor step re-walked in sub-steps (`RootMode::FixedFloor`).
    FloorSub = 1,
    /// A floor step whose cell walk was clear while its ends have opposite signs (`RootMode::CellWalk`).
    WalkFallback = 2,
    /// A step that stayed inside the free ball and whose ends have opposite signs.
    Plain = 3,
}

thread_local! {
    static BRACKET_ACCEPTS: std::cell::Cell<[usize; 4]> = const { std::cell::Cell::new([0; 4]) };
    static REACH_ZERO_REFUSALS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

thread_local! {
    static WALK_FACE_REFUSALS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Count one empty-face refusal by the cell walk's face rule (a sign change across a cell face; also counted in the
/// empty-face total).
pub(crate) fn count_walk_face_refusal() {
    WALK_FACE_REFUSALS.with(|c| c.set(c.get() + 1));
}

thread_local! {
    static FALLBACK_RECORD_SKIPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Fallback bisections whose bracket ends lie one in a record cell and one not: (seen, accepted).
    static FALLBACK_FACE: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// Count one clear walk whose fallback bisection was skipped in a record cell (diagnostic only).
pub(crate) fn count_fallback_face(accepted: bool) {
    FALLBACK_FACE.with(|c| {
        let (n, a) = c.get();
        c.set((n + 1, a + usize::from(accepted)));
    });
}

/// Count one fallback bisection skipped because its crossing lies in a record cell.
pub(crate) fn count_fallback_record_skip() {
    FALLBACK_RECORD_SKIPS.with(|c| c.set(c.get() + 1));
}

thread_local! {
    static ROOT_WORK: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// Count one cell walk (`calls`) and `samples` evaluations of the exact `s` by the cell root search (diagnostic only;
/// never read by the march).
pub(crate) fn count_root_work(calls: usize, samples: usize) {
    ROOT_WORK.with(|c| {
        let (a, b) = c.get();
        c.set((a + calls, b + samples));
    });
}

/// This thread's (cell walks, exact `s` evaluations by the cell root search) since the last call, and reset them.
#[must_use]
pub fn take_root_work() -> (usize, usize) {
    ROOT_WORK.with(|c| c.replace((0, 0)))
}

/// The record march's cost report.
///
/// What this thread's marches refused, accepted and searched since the last [`take_record_march_cost`] (ruling 12:
/// the refusals belong to the cost a run reports).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RecordMarchCost {
    /// Bisected sign changes refused with one end in an empty box of a record cell.
    pub empty_face_refusals: usize,
    /// Of those, the ones refused by the cell walk's face rule (a sign change across a cell face).
    pub walk_face_refusals: usize,
    /// Bisected brackets refused because the record leaf's `s` kept its sign across them.
    pub reach_zero_refusals: usize,
    /// Accepted bisected crossings per [`BracketPath`] (fixed step, floor sub-step, walk fallback, plain).
    pub bracket_accepts: [usize; 4],
    /// Clear cell walks whose step ends' `g` changed sign at a point of a record cell: the march's fallback bisection
    /// is not taken there (a clear walk means no accepted record root in the span).
    pub fallback_record_skips: usize,
    /// Fallback bisections whose bracket straddles a record / non-record cell face (its ends read a record on one
    /// side only). Whether one is skipped depends on which side its f32 crossing point rounds to, so the march stays
    /// determinate only while the bracket accepts none of them ([`Self::fallback_face_accepts`]).
    pub fallback_face_crossings: usize,
    /// Of those, the ones the bracket accepted (a hit decided by the rounding of the crossing point to a side).
    pub fallback_face_accepts: usize,
    /// Cell walks run.
    pub walks: usize,
    /// Exact `s` evaluations by the cell root search.
    pub exact_samples: usize,
}

/// This thread's [`RecordMarchCost`] since the last call (or since the separate `take_*` counters were read), and
/// reset every counter in it.
#[must_use]
// ALLOW-UNWIRED: wiring debt plane-record-march-cost, oracle tests/test_sheet_field_plane_lol.rs::empty_box_face_refusals_are_counted_per_scene
pub fn take_record_march_cost() -> RecordMarchCost {
    let (walks, exact_samples) = take_root_work();
    RecordMarchCost {
        empty_face_refusals: take_empty_face_refusals(),
        walk_face_refusals: WALK_FACE_REFUSALS.with(|c| c.replace(0)),
        reach_zero_refusals: take_reach_zero_refusals(),
        bracket_accepts: take_bracket_accepts(),
        fallback_record_skips: FALLBACK_RECORD_SKIPS.with(|c| c.replace(0)),
        fallback_face_crossings: FALLBACK_FACE.with(|c| c.get().0),
        fallback_face_accepts: FALLBACK_FACE.with(|c| c.replace((0, 0)).1),
        walks,
        exact_samples,
    }
}

/// Count one accepted bisected crossing on `path` (diagnostic only; never read by the march).
pub(crate) fn count_bracket_accept(path: BracketPath) {
    BRACKET_ACCEPTS.with(|c| {
        let mut v = c.get();
        v[path as usize] += 1;
        c.set(v);
    });
}

/// Count one bisected bracket refused because the record leaf's `s` keeps its sign across it (the zero was the reach
/// clamp's `min(|s|, bd)` at the leaf's box face, not a zero of `s`).
pub(crate) fn count_reach_zero_refusal() {
    REACH_ZERO_REFUSALS.with(|c| c.set(c.get() + 1));
}

/// This thread's accepted bisected crossings per [`BracketPath`] since the last call, and reset them.
#[must_use]
pub fn take_bracket_accepts() -> [usize; 4] {
    BRACKET_ACCEPTS.with(|c| c.replace([0; 4]))
}

/// This thread's brackets refused on a reach-clamp zero (see [`count_reach_zero_refusal`]) since the last call, and
/// reset the count.
#[must_use]
pub fn take_reach_zero_refusals() -> usize {
    REACH_ZERO_REFUSALS.with(|c| c.replace(0))
}

/// The distance from `x` (inside `lo`..`hi`) to the box's boundary.
fn boundary_distance(x: DVec3, lo: DVec3, hi: DVec3) -> f64 {
    let a = x - lo;
    let b = hi - x;
    a.x.law_min(a.y)
        .law_min(a.z)
        .law_min(b.x.law_min(b.y).law_min(b.z))
        .law_max(0.0)
}

/// `x` clamped into the box, per axis.
fn clamp_into(x: DVec3, lo: DVec3, hi: DVec3) -> DVec3 {
    DVec3::new(
        x.x.law_max(lo.x).law_min(hi.x),
        x.y.law_max(lo.y).law_min(hi.y),
        x.z.law_max(lo.z).law_min(hi.z),
    )
}

/// The child of a split box that holds `x`: per axis the upper half when `x >= m` (x = bit 2, y = bit 1, z = bit 0).
fn child_of(x: DVec3, lo: DVec3, hi: DVec3) -> usize {
    let m = (lo + hi) * 0.5;
    (usize::from(x.x >= m.x) << 2) | (usize::from(x.y >= m.y) << 1) | usize::from(x.z >= m.z)
}

/// The value of a record tree at `x` in the box `lo`..`hi` (`x` already clamped into the box).
#[must_use]
pub fn tree_value(tree: &Built, x: DVec3, lo: DVec3, hi: DVec3) -> RecordValue {
    let (mut node, mut lo, mut hi) = (tree, lo, hi);
    loop {
        match node {
            Built::Split(kids) if kids.len() == 8 => {
                let k = child_of(x, lo, hi);
                let (clo, chi) = child_box(lo, hi, k);
                node = &kids[k];
                lo = clo;
                hi = chi;
            }
            Built::Record(r) => {
                let s = r.s(x);
                let bd = boundary_distance(x, lo, hi);
                return RecordValue {
                    s,
                    db: r.d_b(x),
                    reach: s.abs().law_min(bd),
                    leaf: true,
                };
            }
            // an empty box; a split without 8 children or an error leaf is never stored (the reader and the writer
            // refuse them), so it is read as a box no surface crosses
            _ => {
                let bd = boundary_distance(x, lo, hi);
                return RecordValue {
                    s: bd,
                    db: D_B_OUTSIDE,
                    reach: bd,
                    leaf: false,
                };
            }
        }
    }
}

impl PlaneSheet {
    /// The record cells of one ASPL sheet on `sheet`'s level index.
    ///
    /// # Errors
    /// Records built on another level index (digest, level count, a brick that is not active), as
    /// [`super::plane_file::AsplSheet::cell_boxes`] refuses them.
    pub fn from_file_sheet(
        file: &super::plane_file::AsplSheet,
        sheet: &Sheet,
    ) -> Result<Self, String> {
        let boxes = file
            .cell_boxes(sheet)
            .map_err(|e| e.message().to_string())?;
        let mut keys = Vec::with_capacity(boxes.len());
        for (li, bricks) in file.levels.iter().enumerate() {
            for br in bricks {
                for c in (0..super::BRICK * super::BRICK * super::BRICK)
                    .filter(|c| br.mask[c / 32] >> (c % 32) & 1 == 1)
                {
                    keys.push((li, br.brick as usize, c));
                }
            }
        }
        if keys.len() != boxes.len() {
            return Err(format!(
                "{} cell keys for {} stored cells",
                keys.len(),
                boxes.len()
            ));
        }
        let mut cells: Vec<Cell> = keys
            .into_iter()
            .zip(boxes)
            .map(|(key, (lo, hi, t))| Cell {
                key,
                lo,
                hi,
                tree: t.to_built(lo, hi),
            })
            .collect();
        cells.sort_by_key(|c| c.key);
        Ok(Self { cells })
    }

    /// Number of record cells.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.cells.len()
    }

    /// Whether the sheet has no record cell.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    /// The box of the record cell `(level, brick, cell)`, if it is stored.
    #[must_use]
    pub fn cell_box(&self, level: usize, brick: usize, cell: usize) -> Option<(DVec3, DVec3)> {
        let i = self
            .cells
            .binary_search_by_key(&(level, brick, cell), |c| c.key)
            .ok()?;
        Some((self.cells[i].lo, self.cells[i].hi))
    }

    /// The record value at `p` when (level, brick, cell) is a record cell; `None` otherwise.
    #[must_use]
    pub fn value_at(
        &self,
        level: usize,
        brick: usize,
        cell: usize,
        p: DVec3,
    ) -> Option<RecordValue> {
        let i = self
            .cells
            .binary_search_by_key(&(level, brick, cell), |c| c.key)
            .ok()?;
        let c = &self.cells[i];
        Some(tree_value(&c.tree, clamp_into(p, c.lo, c.hi), c.lo, c.hi))
    }
}

impl PlaneSheet {
    /// Whether a crossing at `p` in record cell `(level, brick, cell)` is accepted: the record leaf that holds the
    /// clamped point accepts it ([`super::plane_cell::PlaneRecord::accepts`]: `|s| <= tau_s` and `d_b <= band(h)`,
    /// `h` the edge of the leaf's box); an empty box never does. `None` when no stored cell has that key.
    #[must_use]
    pub fn accepts_at(
        &self,
        level: usize,
        brick: usize,
        cell: usize,
        p: DVec3,
        tau_s: f64,
    ) -> Option<bool> {
        let i = self
            .cells
            .binary_search_by_key(&(level, brick, cell), |c| c.key)
            .ok()?;
        let c = &self.cells[i];
        let x = clamp_into(p, c.lo, c.hi);
        let (mut node, mut lo, mut hi) = (&c.tree, c.lo, c.hi);
        loop {
            match node {
                Built::Split(kids) if kids.len() == 8 => {
                    let k = child_of(x, lo, hi);
                    (lo, hi) = child_box(lo, hi, k);
                    node = &kids[k];
                }
                Built::Record(r) => return Some(r.accepts(x, tau_s, cell_centre_size(lo, hi).1)),
                _ => return Some(false),
            }
        }
    }
}

/// Attach the record cells of file sheets `first..first + sheets.len()` to `sheets`.
///
/// # Errors
/// The file has fewer sheets than asked; a sheet already holds kink cells (records and triangles are never mixed in a
/// sheet); a sheet's records were built on another level index.
// ALLOW-UNWIRED: wiring debt plane-record-attach, oracle tests/test_sheet_field_plane_march.rs::attach_refuses_mixed_foreign_and_short_files
pub fn attach_planes(file: &AsplFile, sheets: &mut [Sheet], first: usize) -> Result<(), String> {
    if first + sheets.len() > file.sheets.len() {
        return Err(format!(
            "sheets {first}..{} of {} in the record file",
            first + sheets.len(),
            file.sheets.len()
        ));
    }
    for (i, sh) in sheets.iter().enumerate() {
        if sh.kink.is_some() {
            return Err(format!(
                "sheet {}: holds kink cells; a sheet takes records or triangles, never both",
                first + i
            ));
        }
    }
    let mut built = Vec::with_capacity(sheets.len());
    for (i, sh) in sheets.iter().enumerate() {
        let ps = PlaneSheet::from_file_sheet(&file.sheets[first + i], sh)
            .map_err(|e| format!("sheet {}: {e}", first + i))?;
        built.push(ps);
    }
    for (sh, ps) in sheets.iter_mut().zip(built) {
        sh.planes = Some(Arc::new(ps));
    }
    Ok(())
}
