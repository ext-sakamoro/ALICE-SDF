//! The plane-record sidecar (ASPL): the build's certified plane records on disk, read back bit for bit.
//!
//! A record cell holds a tree (design §2): a split node lists the children that hold surface, a leaf holds the
//! cell's planes as the build quantised them ([`quantise`](super::plane_cell::quantise)), its combine, and per surface
//! plane where its `d_b` comes from. The file holds only planes, no triangle and no rim segment, so a field read from it carries no
//! triangle data by construction (the ASKC sidecar is a separate file).
//!
//! On disk (little-endian):
//! - `b"ASPL"`, `u32` version, the 32-byte semantics identifier the file was written under, `u32` sheets.
//! - Per sheet: the 32-byte digest of the sheet's level index (the reader's caller compares it with the field's),
//!   `u32` levels; per level `u32` bricks, per brick `u32` brick (its active number, ascending in a level), `u32`
//!   mask\[16\] (bit `c % 32` of word `c / 32` = cell `c = x*64 + y*8 + z`, at least one bit), `u32` first (the number
//!   of the sheet's record cells before this brick); then `u32` cells, `u32` offset\[cells\] (strictly increasing from
//!   0, each cell's tree starts there and ends where the next starts, the last one at the stream's end), `u32` stream
//!   bytes, the stream. Cell order: level, brick, mask bit (word 0 bit 0 first). The file ends after the last sheet.
//! - A node: a byte `0x80` then a child mask byte (bit `k` = child `k`, x-major `x*4 + y*2 + z`, at least one bit),
//!   the children following in mask order; or a leaf: a header byte (surface planes 1-3 in bits 0-1, rim planes 0 to
//!   [`MAX_RIMS`] in bits 2-3, bits 4-7 zero), 5 bytes per surface plane then per rim plane (`qx | qy << 12` in 3
//!   bytes, the canonical octahedral code, then the `u16` offset code), the combine byte, one rim-combine byte per
//!   surface plane, one pairing byte per rim plane (its surface plane, non-decreasing).
//! - Limits: a split node is at depth 5 at most, the cell's root being depth 0 ([`D_MAX`] = 6 is the deepest leaf); a
//!   leaf has at most [`MAX_RIMS`] = 3 rim planes over all its surface planes. The canonical octahedral code
//!   ([`oct_code_is_canonical`]): `qx` and `qy` are 0 to 4095, and where one of them is 0 or 4095 (the map's edge, on
//!   which two mirrored codes are one normal) the other is 2048 or above.
//! - Combine code (5 bits): bits 0-2 kind (0 `p0`, 1 max2, 2 min2, 3 max3, 4 min3, 5 `max(pa, min(pb, pc))`, 6
//!   `min(pa, max(pb, pc))`), bits 3-4 `a` for kinds 5-6, `(b, c)` the other two indices ascending. The combine byte is
//!   the code with bits 5-7 zero. A rim-combine byte: bits 0-1 the side (0 inside, 1 outside, 2 planes), bits 2-6 the
//!   code of the combine over that plane's rim planes when the side is planes, else zero, bit 7 zero.
//!
//! Evaluation precision (version 1): a record is evaluated in f64 (`Plane::eval`, `PlaneRecord::s`), and the
//! build counts the ratio of each record's f64 evaluation error bound to m(h) / 4 (`JunctionCounts::eval_floor_ratio`,
//! a count, not a gate); below 1 the margin holds that error. A
//! reader that evaluates records in f32 is outside this version's contract: its error at part coordinates exceeds m(h)
//! at depth, so it needs a margin floor of its own before it reads these records. The format carries no precision
//! flag; a reader of another version refuses it by the version above.
//!
//! The reader refuses the file, never a cell, on any of: depth over [`D_MAX`]; a plane count outside the header
//! limits; a pairing byte at or past the surface count or out of order; a cell stream not ending at the next cell's
//! offset; an empty split; a reserved bit set; an invalid combine or rim-combine byte; a non-canonical normal code;
//! bricks not ascending, an empty mask, a wrong `first`; cell counts or offsets that do not match; bytes after the
//! last sheet.

use std::io::{self, Write};

use glam::DVec3;
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use super::kink_build::{brick_cell, cell_box, record_cells, SheetGeom};
use super::plane_cell::{
    cell_centre_size, child_box, dequantise, nearest_code, oct_code_is_canonical, Built, Combine,
    Face, NearCounts, Plane, PlaneRecord, RimPlane, RimSeg, RimSide, D_MAX, MAX_PLANES, MAX_RIMS,
};
use super::{Sheet, BRICK};
use crate::compiled::real::LawMinMax;
use crate::provenance::{Provenance, StoredForm};

/// The 4 bytes an ASPL file starts with.
pub const ASPL_MAGIC: [u8; 4] = *b"ASPL";
/// The ASPL version this crate writes and reads.
pub const ASPL_VERSION: u32 = 1;
/// The node byte of a split.
const SPLIT: u8 = 0x80;

/// Why an ASPL file or record was refused: the check that refused it, in words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsplError(String);

impl AsplError {
    /// What was refused and why.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for AsplError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ASPL: {}", self.0)
    }
}

impl std::error::Error for AsplError {}

fn err<T>(why: impl Into<String>) -> Result<T, AsplError> {
    Err(AsplError(why.into()))
}

/// A leaf as stored: the plane codes, not the planes (the planes depend on the cell box).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeafCodes {
    /// The surface planes' codes (octahedral x, y, offset).
    pub surface: Vec<[u16; 3]>,
    /// The rim planes' codes, grouped by their surface plane, ascending.
    pub rims: Vec<[u16; 3]>,
    /// The surface planes' combine.
    pub combine: Combine,
    /// Per surface plane, where its `d_b` comes from.
    pub rim_combine: Vec<RimSide>,
    /// Per rim plane, its surface plane.
    pub pairing: Vec<u8>,
}

/// A record cell's tree as stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CellTree {
    /// A certified record.
    Leaf(LeafCodes),
    /// Eight children, `None` where no face crosses.
    Split(Vec<Option<Self>>),
}

/// The code of a combine over `n` planes, or why it has none.
fn combine_code(cb: Combine, n: usize) -> Result<u8, AsplError> {
    let (kind, abc, arity) = match cb {
        Combine::One => (0u8, None, 1),
        Combine::Max2 => (1, None, 2),
        Combine::Min2 => (2, None, 2),
        Combine::Max3 => (3, None, 3),
        Combine::Min3 => (4, None, 3),
        Combine::MaxMin(a, b, c) => (5, Some((a, b, c)), 3),
        Combine::MinMax(a, b, c) => (6, Some((a, b, c)), 3),
    };
    if arity != n {
        return err(format!("combine {cb:?} over {n} planes"));
    }
    match abc {
        None => Ok(kind),
        Some((a, b, c)) => {
            let others: Vec<u8> = (0..3u8).filter(|&i| i != a).collect();
            if a > 2 || [b, c] != others[..] {
                return err(format!(
                    "combine {cb:?} is not stored ascending (b < c, both other than a)"
                ));
            }
            Ok(kind | (a << 3))
        }
    }
}

/// The combine a 5-bit code stands for over `n` planes, or why it stands for none (checks g and h).
fn combine_of_code(code: u8, n: usize) -> Result<Combine, AsplError> {
    if code >> 5 != 0 {
        return err(format!("combine code {code:#04x}: reserved bits set"));
    }
    let (kind, a) = (code & 7, (code >> 3) & 3);
    if kind == 7 {
        return err(format!("combine code {code:#04x}: kind 7"));
    }
    if kind < 5 && a != 0 {
        return err(format!(
            "combine code {code:#04x}: a bits set on kind {kind}"
        ));
    }
    if a > 2 {
        return err(format!("combine code {code:#04x}: a = {a}"));
    }
    let o: Vec<u8> = (0..3u8).filter(|&i| i != a).collect();
    let (cb, arity) = match kind {
        0 => (Combine::One, 1),
        1 => (Combine::Max2, 2),
        2 => (Combine::Min2, 2),
        3 => (Combine::Max3, 3),
        4 => (Combine::Min3, 3),
        5 => (Combine::MaxMin(a, o[0], o[1]), 3),
        _ => (Combine::MinMax(a, o[0], o[1]), 3),
    };
    if arity != n {
        return err(format!("combine code {code:#04x} over {n} planes"));
    }
    Ok(cb)
}

/// The rim-combine byte of a surface plane with `k` paired rim planes.
fn rim_combine_byte(side: RimSide, k: usize) -> Result<u8, AsplError> {
    match side {
        RimSide::Inside | RimSide::Outside if k != 0 => {
            err(format!("{side:?} with {k} rim planes"))
        }
        RimSide::Inside => Ok(0),
        RimSide::Outside => Ok(1),
        RimSide::Planes(cb) => {
            if k == 0 {
                return err("a rim combine with no rim plane");
            }
            Ok(2 | (combine_code(cb, k)? << 2))
        }
    }
}

/// The side a rim-combine byte stands for on a surface plane with `k` paired rim planes (check h).
fn rim_side_of_byte(b: u8, k: usize) -> Result<RimSide, AsplError> {
    if b >> 7 != 0 {
        return err(format!("rim-combine byte {b:#04x}: reserved bits set"));
    }
    let code = b >> 2;
    match b & 3 {
        0 | 1 if k != 0 || code != 0 => err(format!(
            "rim-combine byte {b:#04x} with {k} rim planes or code bits set"
        )),
        0 => Ok(RimSide::Inside),
        1 => Ok(RimSide::Outside),
        2 => {
            if k == 0 {
                return err(format!("rim-combine byte {b:#04x} names planes, 0 paired"));
            }
            Ok(RimSide::Planes(combine_of_code(code, k)?))
        }
        _ => err(format!("rim-combine byte {b:#04x}: side 3")),
    }
}

/// The stored code of `p` in the cell `lo`..`hi`: its nearest code, refused when the code does not read back as exactly
/// `p`. A record plane is the read-back plane of its own code, so every built record has one; the range `quantise`
/// asks of the plane a record is made from is not asked again (see [`nearest_code`]).
fn code_of(p: &Plane, lo: DVec3, hi: DVec3) -> Result<[u16; 3], AsplError> {
    let (c, h) = cell_centre_size(lo, hi);
    let Some((code, _)) = nearest_code(p, c, h) else {
        return err(format!("plane {p:?} has no code"));
    };
    let back = dequantise(code, c, h);
    let bits = |q: &Plane| [q.n.x, q.n.y, q.n.z, q.d].map(f64::to_bits);
    if bits(&back) != bits(p) {
        return err(format!(
            "plane {p:?} is not the read-back plane of its code {code:?}"
        ));
    }
    Ok(code)
}

/// The rim planes paired with surface plane `i`.
fn paired(pairing: &[u8], i: usize) -> usize {
    pairing.iter().filter(|&&s| usize::from(s) == i).count()
}

impl CellTree {
    /// The stored form of a built cell `lo`..`hi`: `None` when no face crosses it, an error for a build error (never
    /// a fallback) or a record past the file's limits.
    ///
    /// # Errors
    /// A [`Built::Error`] leaf, a tree deeper than [`D_MAX`], a record over [`MAX_PLANES`] or [`MAX_RIMS`], a combine
    /// not in its stored order, or a plane that is not the read-back plane of its code.
    pub fn from_built(b: &Built, lo: DVec3, hi: DVec3) -> Result<Option<Self>, AsplError> {
        Self::from_built_at(b, lo, hi, 0)
    }

    fn from_built_at(
        b: &Built,
        lo: DVec3,
        hi: DVec3,
        depth: u32,
    ) -> Result<Option<Self>, AsplError> {
        if depth > D_MAX {
            return err(format!("depth {depth} over D_MAX"));
        }
        match b {
            Built::Empty => Ok(None),
            Built::Error(why) => err(format!("a build error leaf at depth {depth}: {why}")),
            Built::Split(kids) => {
                if kids.len() != 8 {
                    return err(format!("a split with {} children", kids.len()));
                }
                let mut out = Vec::with_capacity(8);
                for (k, kid) in kids.iter().enumerate() {
                    let (clo, chi) = child_box(lo, hi, k);
                    out.push(Self::from_built_at(kid, clo, chi, depth + 1)?);
                }
                Ok(out.iter().any(Option::is_some).then_some(Self::Split(out)))
            }
            Built::Record(r) => Ok(Some(Self::Leaf(leaf_codes(r, lo, hi)?))),
        }
    }

    /// The built tree this stored tree reads back as in the cell `lo`..`hi`.
    #[must_use]
    pub fn to_built(&self, lo: DVec3, hi: DVec3) -> Built {
        match self {
            Self::Leaf(l) => {
                let (c, h) = cell_centre_size(lo, hi);
                Built::Record(PlaneRecord {
                    planes: l.surface.iter().map(|&q| dequantise(q, c, h)).collect(),
                    combine: l.combine,
                    rims: l
                        .rims
                        .iter()
                        .zip(&l.pairing)
                        .map(|(&q, &s)| RimPlane {
                            plane: dequantise(q, c, h),
                            surface: s,
                        })
                        .collect(),
                    rim_combine: l.rim_combine.clone(),
                })
            }
            Self::Split(kids) => Built::Split(
                kids.iter()
                    .enumerate()
                    .map(|(k, kid)| {
                        let (clo, chi) = child_box(lo, hi, k);
                        kid.as_ref().map_or(Built::Empty, |t| t.to_built(clo, chi))
                    })
                    .collect(),
            ),
        }
    }

    /// The node stream of this tree.
    ///
    /// # Errors
    /// A leaf whose counts or combines the file cannot hold (only a hand-made [`LeafCodes`]; trees from
    /// [`Self::from_built`] and [`Self::from_bytes`] were checked when they were made).
    pub(crate) fn to_bytes(&self) -> Result<Vec<u8>, AsplError> {
        let mut out = Vec::new();
        self.write(&mut out)?;
        Ok(out)
    }

    fn write(&self, out: &mut Vec<u8>) -> Result<(), AsplError> {
        match self {
            Self::Split(kids) => {
                if kids.len() != 8 || kids.iter().all(Option::is_none) {
                    return err("a split without 8 children of which one holds surface");
                }
                let mask = kids
                    .iter()
                    .enumerate()
                    .filter(|(_, k)| k.is_some())
                    .fold(0u8, |m, (k, _)| m | 1 << k);
                out.push(SPLIT);
                out.push(mask);
                for kid in kids.iter().flatten() {
                    kid.write(out)?;
                }
                Ok(())
            }
            Self::Leaf(l) => {
                let (n, nr) = (l.surface.len(), l.rims.len());
                if !(1..=MAX_PLANES).contains(&n)
                    || nr > MAX_RIMS
                    || l.pairing.len() != nr
                    || l.rim_combine.len() != n
                {
                    return err(format!("a leaf of {n} surface and {nr} rim planes"));
                }
                // n <= 3 and nr <= 3 (checked above), so both fit their 2 header bits
                out.push((n as u8) | ((nr as u8) << 2));
                for q in l.surface.iter().chain(&l.rims) {
                    if !oct_code_is_canonical(q[0], q[1]) {
                        return err(format!("normal code ({}, {}) is not canonical", q[0], q[1]));
                    }
                    let v = u32::from(q[0]) | (u32::from(q[1]) << 12);
                    out.extend_from_slice(&v.to_le_bytes()[..3]);
                    out.extend_from_slice(&q[2].to_le_bytes());
                }
                out.push(combine_code(l.combine, n)?);
                for (i, side) in l.rim_combine.iter().enumerate() {
                    out.push(rim_combine_byte(*side, paired(&l.pairing, i))?);
                }
                out.extend_from_slice(&l.pairing);
                Ok(())
            }
        }
    }

    /// The tree a cell's node stream holds; the stream must end exactly after it.
    ///
    /// # Errors
    /// Any of the reader checks of the module docs that a single cell can fail.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AsplError> {
        let mut pos = 0usize;
        let t = parse_node(bytes, &mut pos, 0)?;
        if pos != bytes.len() {
            return err(format!(
                "a cell stream of {} bytes holds a tree of {pos}",
                bytes.len()
            ));
        }
        Ok(t)
    }
}

fn leaf_codes(r: &PlaneRecord, lo: DVec3, hi: DVec3) -> Result<LeafCodes, AsplError> {
    let n = r.planes.len();
    if !(1..=MAX_PLANES).contains(&n) {
        return err(format!("{n} surface planes"));
    }
    if r.rims.len() > MAX_RIMS {
        return err(format!("{} rim planes, over MAX_RIMS", r.rims.len()));
    }
    if r.rim_combine.len() != n {
        return err(format!(
            "{} rim combines for {n} surface planes",
            r.rim_combine.len()
        ));
    }
    let pairing: Vec<u8> = r.rims.iter().map(|rp| rp.surface).collect();
    if pairing.iter().any(|&s| usize::from(s) >= n) || pairing.windows(2).any(|w| w[0] > w[1]) {
        return err(format!("pairing {pairing:?} out of range or out of order"));
    }
    combine_code(r.combine, n)?;
    for (i, side) in r.rim_combine.iter().enumerate() {
        rim_combine_byte(*side, paired(&pairing, i))?;
    }
    Ok(LeafCodes {
        surface: r
            .planes
            .iter()
            .map(|p| code_of(p, lo, hi))
            .collect::<Result<_, _>>()?,
        rims: r
            .rims
            .iter()
            .map(|rp| code_of(&rp.plane, lo, hi))
            .collect::<Result<_, _>>()?,
        combine: r.combine,
        rim_combine: r.rim_combine.clone(),
        pairing,
    })
}

fn take<'a>(bytes: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8], AsplError> {
    let Some(end) = pos.checked_add(n).filter(|&e| e <= bytes.len()) else {
        return err(format!(
            "{n} bytes wanted at {pos}, {} in the stream",
            bytes.len()
        ));
    };
    let s = &bytes[*pos..end];
    *pos = end;
    Ok(s)
}

fn parse_node(bytes: &[u8], pos: &mut usize, depth: u32) -> Result<CellTree, AsplError> {
    if depth > D_MAX {
        return err(format!("depth {depth} over D_MAX"));
    }
    let head = take(bytes, pos, 1)?[0];
    if head & SPLIT == 0 {
        return parse_leaf(head, bytes, pos);
    }
    if head != SPLIT {
        return err(format!("split byte {head:#04x}: reserved bits set"));
    }
    let mask = take(bytes, pos, 1)?[0];
    if mask == 0 {
        return err("a split with no child");
    }
    let mut kids = Vec::with_capacity(8);
    for k in 0..8 {
        kids.push(if (mask >> k) & 1 == 1 {
            Some(parse_node(bytes, pos, depth + 1)?)
        } else {
            None
        });
    }
    Ok(CellTree::Split(kids))
}

fn parse_code(bytes: &[u8], pos: &mut usize) -> Result<[u16; 3], AsplError> {
    let b = take(bytes, pos, 5)?;
    let v = u32::from(b[0]) | (u32::from(b[1]) << 8) | (u32::from(b[2]) << 16);
    // 12 bits each, so both fit u16
    let (qx, qy) = ((v & 0xfff) as u16, (v >> 12) as u16);
    if !oct_code_is_canonical(qx, qy) {
        return err(format!("normal code ({qx}, {qy}) is not canonical"));
    }
    Ok([qx, qy, u16::from_le_bytes([b[3], b[4]])])
}

fn parse_leaf(head: u8, bytes: &[u8], pos: &mut usize) -> Result<CellTree, AsplError> {
    if head >> 4 != 0 {
        return err(format!("leaf header {head:#04x}: reserved bits set"));
    }
    let (n, nr) = (usize::from(head & 3), usize::from((head >> 2) & 3));
    if n == 0 {
        return err("a leaf with no surface plane");
    }
    let surface = (0..n)
        .map(|_| parse_code(bytes, pos))
        .collect::<Result<Vec<_>, _>>()?;
    let rims = (0..nr)
        .map(|_| parse_code(bytes, pos))
        .collect::<Result<Vec<_>, _>>()?;
    let combine_byte = take(bytes, pos, 1)?[0];
    let rc_bytes = take(bytes, pos, n)?.to_vec();
    let pairing = take(bytes, pos, nr)?.to_vec();
    if pairing.iter().any(|&s| usize::from(s) >= n) {
        return err(format!("pairing {pairing:?} with {n} surface planes"));
    }
    if pairing.windows(2).any(|w| w[0] > w[1]) {
        return err(format!("pairing {pairing:?} out of order"));
    }
    let combine = combine_of_code(combine_byte, n)?;
    let rim_combine = rc_bytes
        .iter()
        .enumerate()
        .map(|(i, &b)| rim_side_of_byte(b, paired(&pairing, i)))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(CellTree::Leaf(LeafCodes {
        surface,
        rims,
        combine,
        rim_combine,
        pairing,
    }))
}

/// One brick of a level: its active number, its record-cell mask and the cells' trees in mask order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsplBrick {
    /// The brick's active number.
    pub brick: u32,
    /// Bit `c % 32` of word `c / 32`: cell `c = x*64 + y*8 + z` holds a record tree.
    pub mask: [u32; 16],
    /// The trees of the masked cells, in bit order.
    pub cells: Vec<CellTree>,
}

/// One sheet's records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsplSheet {
    /// The digest of the sheet's level index the records were built on.
    pub digest: [u8; 32],
    /// Per level, its bricks with record cells, ascending.
    pub levels: Vec<Vec<AsplBrick>>,
}

/// A whole ASPL file as read: the reader has checked that it was written under this crate's semantics identifier (or
/// one it still reproduces).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsplFile {
    /// The sheets, in the field's order.
    pub sheets: Vec<AsplSheet>,
}

fn popcount(mask: &[u32; 16]) -> usize {
    mask.iter().map(|w| w.count_ones() as usize).sum()
}

fn u32_of(n: usize, what: &str) -> Result<u32, AsplError> {
    u32::try_from(n).map_err(|_| AsplError(format!("{what} {n} over u32")))
}

fn u32_at(bytes: &[u8], pos: &mut usize) -> Result<u32, AsplError> {
    let b = take(bytes, pos, 4)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Write the ASPL file of `sheets` (one per sheet of the ASHF file, in its order) under this crate's semantics
/// identifier; returns the bytes written.
///
/// # Errors
/// [`io::ErrorKind::InvalidData`] carrying the [`AsplError`] for bricks not ascending in a level, an empty mask, a
/// mask whose bit count differs from its cells, a leaf the file cannot hold or a count over `u32` (nothing is written
/// then); the writer's own errors.
pub fn write_aspl<W: Write>(w: &mut W, sheets: &[AsplSheet]) -> io::Result<u64> {
    write_aspl_with_provenance(w, sheets, &Provenance::sdf())
}

/// [`write_aspl`] with the caller's semantics identifier in the header.
///
/// # Errors
/// As [`write_aspl`].
pub fn write_aspl_with_provenance<W: Write>(
    w: &mut W,
    sheets: &[AsplSheet],
    provenance: &Provenance,
) -> io::Result<u64> {
    let bytes = encode(sheets, &provenance.slot_for(StoredForm::PlaneRecords))
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    w.write_all(&bytes)?;
    Ok(bytes.len() as u64)
}

/// The file's bytes under the identifier `id`.
fn encode(sheets: &[AsplSheet], id: &[u8; 32]) -> Result<Vec<u8>, AsplError> {
    let mut out = Vec::new();
    out.extend_from_slice(&ASPL_MAGIC);
    out.extend_from_slice(&ASPL_VERSION.to_le_bytes());
    out.extend_from_slice(id);
    out.extend_from_slice(&u32_of(sheets.len(), "sheets")?.to_le_bytes());
    for sh in sheets {
        out.extend_from_slice(&sh.digest);
        out.extend_from_slice(&u32_of(sh.levels.len(), "levels")?.to_le_bytes());
        let mut streams: Vec<Vec<u8>> = Vec::new();
        for lv in &sh.levels {
            out.extend_from_slice(&u32_of(lv.len(), "bricks")?.to_le_bytes());
            for (i, br) in lv.iter().enumerate() {
                if i > 0 && lv[i - 1].brick >= br.brick {
                    return err(format!(
                        "bricks {} then {} not ascending",
                        lv[i - 1].brick,
                        br.brick
                    ));
                }
                if popcount(&br.mask) == 0 || popcount(&br.mask) != br.cells.len() {
                    return err(format!(
                        "brick {}: mask of {} bits for {} cells",
                        br.brick,
                        popcount(&br.mask),
                        br.cells.len()
                    ));
                }
                out.extend_from_slice(&br.brick.to_le_bytes());
                for w in br.mask {
                    out.extend_from_slice(&w.to_le_bytes());
                }
                out.extend_from_slice(&u32_of(streams.len(), "first")?.to_le_bytes());
                for t in &br.cells {
                    streams.push(t.to_bytes()?);
                }
            }
        }
        out.extend_from_slice(&u32_of(streams.len(), "cells")?.to_le_bytes());
        let mut off = 0usize;
        for s in &streams {
            out.extend_from_slice(&u32_of(off, "offset")?.to_le_bytes());
            off += s.len();
        }
        out.extend_from_slice(&u32_of(off, "stream bytes")?.to_le_bytes());
        for s in &streams {
            out.extend_from_slice(s);
        }
    }
    Ok(out)
}

impl AsplFile {
    /// The file `bytes` hold.
    ///
    /// # Errors
    /// A wrong magic or version, an identifier other than this crate's (or one it still reproduces), and every
    /// reader check of the module docs; the whole file is refused.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AsplError> {
        let mut pos = 0usize;
        if take(bytes, &mut pos, 4)? != ASPL_MAGIC {
            return err("not an ASPL file (magic)");
        }
        let version = u32_at(bytes, &mut pos)?;
        if version != ASPL_VERSION {
            return err(format!(
                "version {version}, this reader takes {ASPL_VERSION}"
            ));
        }
        let mut id = [0u8; 32];
        id.copy_from_slice(take(bytes, &mut pos, 32)?);
        crate::provenance::sdf_load_verdict(Some(id), "ASPL", false)
            .map_err(|e| AsplError(format!("semantics identifier: {e}")))?;
        let n_sheets = u32_at(bytes, &mut pos)?;
        let mut sheets = Vec::new();
        for si in 0..n_sheets {
            sheets.push(read_sheet(bytes, &mut pos, si)?);
        }
        if pos != bytes.len() {
            return err(format!("{} bytes after the last sheet", bytes.len() - pos));
        }
        Ok(Self { sheets })
    }
}

fn read_sheet(bytes: &[u8], pos: &mut usize, si: u32) -> Result<AsplSheet, AsplError> {
    let mut digest = [0u8; 32];
    digest.copy_from_slice(take(bytes, pos, 32)?);
    let n_levels = u32_at(bytes, pos)?;
    let mut heads: Vec<Vec<(u32, [u32; 16])>> = Vec::new();
    let mut running = 0usize;
    for li in 0..n_levels {
        let n_bricks = u32_at(bytes, pos)?;
        let mut lv: Vec<(u32, [u32; 16])> = Vec::new();
        for _ in 0..n_bricks {
            let brick = u32_at(bytes, pos)?;
            let mut mask = [0u32; 16];
            for w in &mut mask {
                *w = u32_at(bytes, pos)?;
            }
            let first = u32_at(bytes, pos)?;
            if lv.last().is_some_and(|&(b, _)| b >= brick) {
                return err(format!(
                    "sheet {si} level {li}: brick {brick} not ascending"
                ));
            }
            if popcount(&mask) == 0 {
                return err(format!("sheet {si} level {li} brick {brick}: empty mask"));
            }
            if usize::try_from(first).ok() != Some(running) {
                return err(format!(
                    "sheet {si} level {li} brick {brick}: first {first}, {running} cells before it"
                ));
            }
            running += popcount(&mask);
            lv.push((brick, mask));
        }
        heads.push(lv);
    }
    let cells = u32_at(bytes, pos)? as usize;
    if cells != running {
        return err(format!(
            "sheet {si}: {cells} cells, the masks hold {running}"
        ));
    }
    let offsets = (0..cells)
        .map(|_| u32_at(bytes, pos).map(|o| o as usize))
        .collect::<Result<Vec<_>, _>>()?;
    let stream_len = u32_at(bytes, pos)? as usize;
    if offsets.first().is_some_and(|&o| o != 0)
        || offsets.windows(2).any(|w| w[0] >= w[1])
        || offsets.last().is_some_and(|&o| o >= stream_len)
        || (cells == 0 && stream_len != 0)
    {
        return err(format!(
            "sheet {si}: offsets not strictly increasing from 0 below the stream's {stream_len} bytes"
        ));
    }
    let stream = take(bytes, pos, stream_len)?;
    let mut trees = offsets
        .iter()
        .enumerate()
        .map(|(i, &o)| {
            let end = offsets.get(i + 1).copied().unwrap_or(stream_len);
            CellTree::from_bytes(&stream[o..end])
                .map_err(|e| AsplError(format!("sheet {si} cell {i}: {}", e.0)))
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter();
    let levels = heads
        .into_iter()
        .map(|lv| {
            lv.into_iter()
                .map(|(brick, mask)| AsplBrick {
                    brick,
                    mask,
                    cells: trees.by_ref().take(popcount(&mask)).collect(),
                })
                .collect()
        })
        .collect();
    Ok(AsplSheet { digest, levels })
}

/// The digest of a sheet's level index (per level: `lo` and `h` as f32 bits, `nb`, the dense brick index), which an
/// ASPL sheet stores so that a reader refuses records built on another field.
#[must_use]
pub fn level_index_digest(sheet: &Sheet) -> [u8; 32] {
    let mut d = Sha256::new();
    d.update(b"ASPL level index v1");
    d.update((sheet.levels.len() as u64).to_le_bytes());
    for lv in &sheet.levels {
        for v in [lv.lo.x, lv.lo.y, lv.lo.z, lv.h] {
            d.update(v.to_bits().to_le_bytes());
        }
        for n in lv.nb {
            d.update(n.to_le_bytes());
        }
        d.update((lv.index.len() as u64).to_le_bytes());
        for k in &lv.index {
            d.update(k.to_le_bytes());
        }
    }
    d.finalize().into()
}

/// A sheet's faces and rim segments as the plane builder takes them: each rim edge with its one face (the face holding
/// both ends), that face's normal and its third corner.
///
/// # Errors
/// A rim edge no face holds.
pub fn sheet_faces(geom: &SheetGeom) -> Result<(Vec<Face>, Vec<RimSeg>), AsplError> {
    let face = |t: &[u32; 3]| {
        Face::new(
            geom.verts[t[0] as usize],
            geom.verts[t[1] as usize],
            geom.verts[t[2] as usize],
        )
    };
    let faces: Vec<Face> = geom.faces.iter().map(face).collect();
    let segs = geom
        .rim
        .iter()
        .map(|e| {
            let t = geom
                .faces
                .iter()
                .find(|t| t.contains(&e[0]) && t.contains(&e[1]))
                .ok_or_else(|| AsplError(format!("rim edge {e:?} without its face")))?;
            let third = t
                .iter()
                .find(|&&v| v != e[0] && v != e[1])
                .ok_or_else(|| AsplError(format!("rim edge {e:?}: a degenerate face {t:?}")))?;
            Ok(RimSeg {
                a: geom.verts[e[0] as usize],
                b: geom.verts[e[1] as usize],
                n: face(t).n,
                inner: geom.verts[*third as usize],
            })
        })
        .collect::<Result<_, AsplError>>()?;
    Ok((faces, segs))
}

/// One record cell of a sheet as the build made it: where it is, its box ([`cell_box`]) and its tree.
#[derive(Debug, Clone, PartialEq)]
pub struct SheetCell {
    /// The level.
    pub level: usize,
    /// The active brick.
    pub brick: usize,
    /// The cell in the brick (`x * 64 + y * 8 + z`).
    pub cell: usize,
    /// The box's lower corner.
    pub lo: DVec3,
    /// The box's upper corner.
    pub hi: DVec3,
    /// What the build made of the box.
    pub built: Built,
}

/// The record cells of a sheet ([`record_cells`]) built to [`D_MAX`], the depth the file holds, in index order; and the
/// near-ordering counts of the build (seen, empty, resolved, refused).
///
/// # Errors
/// As [`sheet_faces`].
pub fn sheet_cells(
    geom: &SheetGeom,
    sheet: &Sheet,
    eps: f64,
) -> Result<(Vec<SheetCell>, [usize; 4]), AsplError> {
    gather_cells(geom, sheet, eps, &|f, r, lo, hi| {
        super::plane_cell::build_cell_counted(f, r, lo, hi, 0, D_MAX)
    })
}

/// [`sheet_cells`] split to `d_max` instead of [`D_MAX`] (a census measures what a deeper split resolves; such cells
/// are not written).
///
/// # Errors
/// As [`sheet_faces`].
pub fn sheet_cells_to(
    geom: &SheetGeom,
    sheet: &Sheet,
    eps: f64,
    d_max: u32,
) -> Result<(Vec<SheetCell>, [usize; 4]), AsplError> {
    gather_cells(geom, sheet, eps, &move |f, r, lo, hi| {
        super::plane_cell::build_cell_counted(f, r, lo, hi, 0, d_max)
    })
}

type BuildFn<'a> = dyn Fn(&[Face], &[RimSeg], DVec3, DVec3) -> (Built, NearCounts) + Sync + 'a;

fn gather_cells(
    geom: &SheetGeom,
    sheet: &Sheet,
    eps: f64,
    build: &BuildFn<'_>,
) -> Result<(Vec<SheetCell>, [usize; 4]), AsplError> {
    let (faces, segs) = sheet_faces(geom)?;
    let out: Vec<(SheetCell, [usize; 4])> = record_cells(geom, sheet, eps)
        .into_par_iter()
        .map(|(level, brick, g)| {
            let (lo, hi) = cell_box(&sheet.levels[level], g);
            let near = super::plane_cell::faces_near_cell(&faces, lo, hi);
            let rs: Vec<RimSeg> = segs
                .iter()
                .filter(|r| r.a.law_min(r.b).cmple(hi).all() && r.a.law_max(r.b).cmpge(lo).all())
                .copied()
                .collect();
            // the counts come back with the cell's build
            let (built, nc) = build(&near, &rs, lo, hi);
            let near_counts = nc.as_array();
            let b = BRICK as i64;
            let c = g.map(|q| q.rem_euclid(b) as usize);
            let cell = SheetCell {
                level,
                brick,
                cell: (c[0] * BRICK + c[1]) * BRICK + c[2],
                lo,
                hi,
                built,
            };
            (cell, near_counts)
        })
        .collect();
    let mut near = [0usize; 4];
    for (_, n) in &out {
        for (t, v) in near.iter_mut().zip(n) {
            *t += v;
        }
    }
    Ok((out.into_iter().map(|(c, _)| c).collect(), near))
}

impl AsplSheet {
    /// The stored form of a sheet's built record cells (in index order, as [`sheet_cells`] gives them) on `sheet`'s
    /// level index: a cell no face crosses is left out of its brick's mask.
    ///
    /// # Errors
    /// Every cell the file cannot hold (a build error leaf: never a fallback), listed with its place; cells
    /// out of index order or on a level the sheet does not have.
    pub fn from_cells(sheet: &Sheet, cells: &[SheetCell]) -> Result<Self, AsplError> {
        let mut levels: Vec<Vec<AsplBrick>> = vec![Vec::new(); sheet.levels.len()];
        let mut refused = Vec::new();
        let mut last: Option<(usize, usize, usize)> = None;
        for c in cells {
            let key = (c.level, c.brick, c.cell);
            if last.is_some_and(|l| l >= key) || c.level >= levels.len() {
                return err(format!(
                    "cell {key:?} out of index order or past the levels"
                ));
            }
            last = Some(key);
            let tree = match CellTree::from_built(&c.built, c.lo, c.hi) {
                Ok(Some(t)) => t,
                Ok(None) => continue,
                Err(e) => {
                    refused.push(format!(
                        "level {} brick {} cell {} at {:?}: {}",
                        c.level, c.brick, c.cell, c.lo, e.0
                    ));
                    continue;
                }
            };
            let brick = u32_of(c.brick, "brick")?;
            let lv = &mut levels[c.level];
            if lv.last().is_none_or(|b| b.brick != brick) {
                lv.push(AsplBrick {
                    brick,
                    mask: [0; 16],
                    cells: Vec::new(),
                });
            }
            let Some(br) = lv.last_mut() else {
                return err("a brick just pushed is missing");
            };
            br.mask[c.cell / 32] |= 1 << (c.cell % 32);
            br.cells.push(tree);
        }
        if !refused.is_empty() {
            return err(format!(
                "{} cells the file cannot hold: {}",
                refused.len(),
                refused.join("; ")
            ));
        }
        Ok(Self {
            digest: level_index_digest(sheet),
            levels,
        })
    }

    /// Every stored cell with its box on `sheet`'s level index ([`cell_box`]), in file order.
    ///
    /// # Errors
    /// A digest or level count other than the sheet's (records built on another field), or a brick the level does not
    /// have.
    pub fn cell_boxes(&self, sheet: &Sheet) -> Result<Vec<(DVec3, DVec3, &CellTree)>, AsplError> {
        if self.digest != level_index_digest(sheet) || self.levels.len() != sheet.levels.len() {
            return err("the records were built on another level index (digest or level count)");
        }
        let mut out = Vec::new();
        for (lv, bricks) in sheet.levels.iter().zip(&self.levels) {
            for br in bricks {
                let mut trees = br.cells.iter();
                for cell in
                    (0..BRICK * BRICK * BRICK).filter(|c| br.mask[c / 32] >> (c % 32) & 1 == 1)
                {
                    let g = brick_cell(lv, br.brick as usize, cell).ok_or_else(|| {
                        AsplError(format!("brick {} is not active on its level", br.brick))
                    })?;
                    let (lo, hi) = cell_box(lv, g);
                    let t = trees.next().ok_or_else(|| {
                        AsplError(format!("brick {}: fewer trees than mask bits", br.brick))
                    })?;
                    out.push((lo, hi, t));
                }
            }
        }
        Ok(out)
    }
}

/// Compare a built tree with the tree a file read back as, in the cell `lo`..`hi`.
///
/// The same shape, every plane (surface and rim) bit-equal, the same combines and pairings, and at the 5 x 5 x 5 points
/// of every leaf the same bits of `s` and `d_b` and the same acceptance (at the cell's position bound); returns the
/// number of points compared.
///
/// # Errors
/// The first difference, with where it is.
pub fn same_records(built: &Built, read: &Built, lo: DVec3, hi: DVec3) -> Result<usize, AsplError> {
    let bits = |p: &Plane| [p.n.x, p.n.y, p.n.z, p.d].map(f64::to_bits);
    match (built, read) {
        (Built::Empty, Built::Empty) => Ok(0),
        (Built::Split(x), Built::Split(y)) if x.len() == 8 && y.len() == 8 => {
            let mut n = 0;
            for (k, (x, y)) in x.iter().zip(y).enumerate() {
                let (clo, chi) = child_box(lo, hi, k);
                n += same_records(x, y, clo, chi)?;
            }
            Ok(n)
        }
        (Built::Record(x), Built::Record(y)) => {
            let planes = |r: &PlaneRecord| {
                r.planes
                    .iter()
                    .chain(r.rims.iter().map(|rp| &rp.plane))
                    .map(bits)
                    .collect::<Vec<_>>()
            };
            let pairs = |r: &PlaneRecord| r.rims.iter().map(|rp| rp.surface).collect::<Vec<_>>();
            if planes(x) != planes(y)
                || x.combine != y.combine
                || x.rim_combine != y.rim_combine
                || pairs(x) != pairs(y)
            {
                return err(format!("record at {lo:?}: {x:?} read back as {y:?}"));
            }
            let (_, h) = cell_centre_size(lo, hi);
            let tau = super::plane_cell::position_bound(h);
            let mut n = 0;
            for i in 0..125 {
                let t = |k: usize| k as f64 / 4.0;
                let f = DVec3::new(t(i / 25), t((i / 5) % 5), t(i % 5));
                let p = lo + (hi - lo) * f;
                let (s0, s1, d0, d1) = (x.s(p), y.s(p), x.d_b(p), y.d_b(p));
                if s0.to_bits() != s1.to_bits()
                    || d0.to_bits() != d1.to_bits()
                    || x.accepts(p, tau, h) != y.accepts(p, tau, h)
                {
                    return err(format!("at {p:?}: s {s0} / {s1}, d_b {d0} / {d1}"));
                }
                n += 1;
            }
            Ok(n)
        }
        _ => err(format!("cell at {lo:?}: {built:?} read back as {read:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::super::plane_cell::tests::{
        box_on_floor, chain_profiles, fold, grid, layer, quad_to, LAYER_CELL,
    };
    use super::super::plane_cell::{build_cell, quantise, Face, RimSeg};
    use super::*;

    // a face past a cell's wall by less than m + pb reaches the build, whole; one farther does not. The cells are 0.25
    // wide, so m + pb = 1.716e-3: the walls at x = 0 and the faces at 0.99 and 1.01 of it
    #[test]
    fn the_build_gets_the_faces_just_past_the_wall() {
        use super::super::build::{level_from_fn, sheet};
        use super::super::kink::KinkSheet;
        let t =
            super::super::plane_cell::margin(0.25) + super::super::plane_cell::position_bound(0.25);
        let mut faces = fold(60.0, true);
        let n0 = faces.len();
        for end in [-0.99 * t, -1.01 * t] {
            faces.push(Face::new(
                DVec3::new(end - 0.2, -0.05, 0.02),
                DVec3::new(end, 0.0, 0.02),
                DVec3::new(end - 0.2, 0.05, 0.02),
            ));
        }
        let verts: Vec<DVec3> = faces.iter().flat_map(|f| f.v).collect();
        let idx: Vec<[u32; 3]> = (0..faces.len() as u32)
            .map(|k| [3 * k, 3 * k + 1, 3 * k + 2])
            .collect();
        let geom = SheetGeom {
            verts: &verts,
            faces: &idx,
            rim: &[],
            slab: 0.5,
            uv: None,
            nrm: None,
        };
        let ks = KinkSheet::from_geom(&geom);
        let tris: Vec<u32> = (0..idx.len() as u32).collect();
        let lv = level_from_fn(
            glam::Vec3::splat(-1.0),
            0.25,
            [1, 1, 1],
            |_c, _e| true,
            |p| {
                let (s, db, _) = ks.eval_all(p.as_dvec3(), &tris, &[]).expect("faces");
                vec![s as f32, db as f32]
            },
        )
        .expect("level");
        let sh = sheet(vec![lv]).expect("sheet");
        let seen = std::sync::Mutex::new((0usize, 0usize));
        let (cells, _) = gather_cells(&geom, &sh, 0.01, &|f, r, lo, hi| {
            if lo.x == 0.0 && lo.y <= 0.0 && hi.y >= 0.0 && lo.z <= 0.02 && hi.z >= 0.02 {
                let has = |k: usize| f.iter().any(|g| g.v == faces[n0 + k].v);
                let mut s = seen.lock().expect("lock");
                s.0 += 1;
                s.1 += usize::from(has(0) && !has(1));
            }
            super::super::plane_cell::build_cell_counted(f, r, lo, hi, 0, D_MAX)
        })
        .expect("cells");
        let (at, good) = *seen.lock().expect("lock");
        assert!(!cells.is_empty() && at > 0, "{at} cells at the wall");
        assert_eq!(at, good, "cells with the near face and without the far one");
    }

    /// Every plane of two built trees bit-equal, and the same shape.
    fn same_bits(a: &Built, b: &Built) -> Result<(), String> {
        let pb = |p: &Plane| [p.n.x, p.n.y, p.n.z, p.d].map(f64::to_bits);
        match (a, b) {
            (Built::Empty, Built::Empty) => Ok(()),
            (Built::Split(x), Built::Split(y)) if x.len() == y.len() => {
                x.iter().zip(y).try_for_each(|(x, y)| same_bits(x, y))
            }
            (Built::Record(x), Built::Record(y)) => {
                let all = |r: &PlaneRecord| {
                    r.planes
                        .iter()
                        .chain(r.rims.iter().map(|rp| &rp.plane))
                        .map(pb)
                        .collect::<Vec<_>>()
                };
                let pair = |r: &PlaneRecord| r.rims.iter().map(|rp| rp.surface).collect::<Vec<_>>();
                if all(x) != all(y)
                    || x.combine != y.combine
                    || x.rim_combine != y.rim_combine
                    || pair(x) != pair(y)
                {
                    return Err(format!("records differ: {x:?} / {y:?}"));
                }
                Ok(())
            }
            _ => Err(format!("shapes differ: {:?} / {:?}", a.stats(), b.stats())),
        }
    }

    /// Every record leaf of a tree with its box.
    fn leaves(b: &Built, lo: DVec3, hi: DVec3, out: &mut Vec<(PlaneRecord, DVec3, DVec3)>) {
        match b {
            Built::Record(r) => out.push((r.clone(), lo, hi)),
            Built::Split(k) => {
                for (i, kid) in k.iter().enumerate() {
                    let (clo, chi) = child_box(lo, hi, i);
                    leaves(kid, clo, chi, out);
                }
            }
            _ => {}
        }
    }

    /// The three segments of a profile (p, q, outward normal), in (u, v)
    type ProfileSegs = [((f64, f64), (f64, f64), (f64, f64)); 3];

    /// The chain outline of a profile: the flat sheet z = 0 on the side opposite the outward normals, and its rim.
    fn chain_outline(segs: &ProfileSegs, flip: bool) -> (Vec<Face>, Vec<RimSeg>) {
        let sign = if flip { -1.0 } else { 1.0 };
        let rims: Vec<RimSeg> = segs
            .iter()
            .map(|&((pu, pv), (qu, qv), (nu, nv))| {
                let (a, b) = (DVec3::new(pu, pv, 0.0), DVec3::new(qu, qv, 0.0));
                RimSeg {
                    a,
                    b,
                    n: DVec3::Z,
                    inner: 0.5 * (a + b) - DVec3::new(nu, nv, 0.0) * (0.5 * sign),
                }
            })
            .collect();
        let end = segs[2].1;
        let pieces: [Vec<(f64, f64)>; 2] = if flip {
            [
                vec![(-1.0, 0.0), (0.0, 0.0), (0.0, 3.0), (-1.0, 3.0)],
                vec![(0.0, 0.1), end, (1.0, 3.0), (0.0, 3.0)],
            ]
        } else {
            [
                vec![(-1.0, -1.0), (0.0, -1.0), (0.0, 0.0), (-1.0, 0.0)],
                vec![(0.0, -1.0), (1.0, -1.0), end, (0.0, 0.1)],
            ]
        };
        let sheet = pieces
            .iter()
            .flat_map(|pc| {
                let p = |k: usize| DVec3::new(pc[k].0, pc[k].1, 0.0);
                quad_to(p(0), p(1), p(2), p(3), DVec3::Z)
            })
            .collect();
        (sheet, rims)
    }

    /// The scenes of the round trip: (name, built tree, cell box).
    fn scenes() -> Vec<(String, Built, DVec3, DVec3)> {
        let mut v = Vec::new();
        let (lo, hi) = (
            DVec3::new(0.2, -0.125, -0.125),
            DVec3::new(0.45, 0.125, 0.125),
        );
        for convex in [true, false] {
            let b = build_cell(&fold(60.0, convex), &[], lo, hi, 0);
            v.push((format!("fold 60 convex {convex}"), b, lo, hi));
        }
        let (lo, hi) = (DVec3::new(-0.1, -0.1, -0.1), DVec3::new(0.15, 0.15, 0.15));
        for flip in [false, true] {
            let b = build_cell(&box_on_floor(flip), &[], lo, hi, 0);
            v.push((format!("box on floor flip {flip}"), b, lo, hi));
        }
        let (lo, hi) = (DVec3::new(-0.1, -0.1, -0.05), DVec3::new(0.1, 0.1, 0.15));
        let (lo_r, hi_r) = (DVec3::new(-0.1, -0.05, -0.1), DVec3::new(0.1, 0.15, 0.1));
        for (name, segs, _) in chain_profiles() {
            for flip in [false, true] {
                let sign = if flip { -1.0 } else { 1.0 };
                let faces: Vec<Face> = segs
                    .iter()
                    .flat_map(|&((pu, pv), (qu, qv), (nu, nv))| {
                        quad_to(
                            DVec3::new(pu, -1.0, pv),
                            DVec3::new(qu, -1.0, qv),
                            DVec3::new(qu, 1.0, qv),
                            DVec3::new(pu, 1.0, pv),
                            DVec3::new(nu, 0.0, nv) * sign,
                        )
                    })
                    .collect();
                let b = build_cell(&faces, &[], lo, hi, 0);
                v.push((format!("chain {name} surface flip {flip}"), b, lo, hi));
                let (sheet, rims) = chain_outline(&segs, flip);
                let b = build_cell(&sheet, &rims, lo_r, hi_r, 0);
                v.push((format!("chain {name} outline flip {flip}"), b, lo_r, hi_r));
            }
        }
        // rim-cover cells no face crosses: the rim runs along y at x = 0 on the sheet z = 0,
        // its face on x < 0; the cell past the rim gets the extension plane z = 0, and its rim plane x = 0 is stored when
        // it is within the cell's offset range (side Planes) and not when the whole cell is past it (side Outside)
        let rim = RimSeg {
            a: DVec3::new(0.0, -1.0, 0.0),
            b: DVec3::new(0.0, 1.0, 0.0),
            n: DVec3::Z,
            inner: DVec3::new(-0.5, 0.0, 0.0),
        };
        for (name, lo, hi) in [
            (
                "rim cover, rim plane past the cell (Outside)",
                DVec3::new(0.3, -0.1, -0.1),
                DVec3::new(0.5, 0.1, 0.1),
            ),
            (
                "rim cover, rim plane in range (Planes)",
                DVec3::new(0.05, -0.1, -0.1),
                DVec3::new(0.25, 0.1, 0.1),
            ),
        ] {
            v.push((name.into(), build_cell(&[], &[rim], lo, hi, 0), lo, hi));
        }
        // a split tree: two same-facing layers separate into children
        let (lo, hi) = LAYER_CELL;
        let mut same = layer(0.0, true);
        same.extend(layer(-0.02, true));
        v.push((
            "same-facing layers (split)".into(),
            build_cell(&same, &[], lo, hi, 0),
            lo,
            hi,
        ));
        v
    }

    // oracle: write -> read gives every plane bit-equal to the plane the certificate accepted,
    // and s / d_b bit-equal at the 125 grid points of every leaf; each scene builds without error, and the set holds
    // a split, a rim leaf and a two-level combine (so the round trip is not vacuous)
    #[test]
    fn a_built_tree_reads_back_bit_for_bit() {
        let mut failed = Vec::new();
        let (mut splits, mut rim_leaves, mut two_level, mut points) = (0, 0, 0, 0usize);
        let mut outside = 0;
        let all = scenes();
        assert!(!all.is_empty());
        for (name, b, lo, hi) in &all {
            let st = b.stats();
            if st.errors != 0 || st.records == 0 {
                failed.push(format!("{name}: built {st:?}"));
                continue;
            }
            splits += usize::from(st.depth > 0);
            let tree = match CellTree::from_built(b, *lo, *hi) {
                Ok(Some(t)) => t,
                other => {
                    failed.push(format!("{name}: write {other:?}"));
                    continue;
                }
            };
            let back = match tree.to_bytes().and_then(|s| CellTree::from_bytes(&s)) {
                Ok(t) => t.to_built(*lo, *hi),
                Err(e) => {
                    failed.push(format!("{name}: {e}"));
                    continue;
                }
            };
            if let Err(e) = same_bits(b, &back) {
                failed.push(format!("{name}: {e}"));
            }
            let (mut l0, mut l1) = (Vec::new(), Vec::new());
            leaves(b, *lo, *hi, &mut l0);
            leaves(&back, *lo, *hi, &mut l1);
            if l0.len() != l1.len() {
                failed.push(format!(
                    "{name}: {} leaves read back as {}",
                    l0.len(),
                    l1.len()
                ));
            }
            for ((r0, clo, chi), (r1, _, _)) in l0.iter().zip(&l1) {
                rim_leaves += usize::from(!r0.rims.is_empty());
                outside += usize::from(r0.rim_combine.contains(&RimSide::Outside));
                two_level += usize::from(matches!(
                    r0.combine,
                    Combine::MaxMin(..) | Combine::MinMax(..)
                ));
                for x in grid(*clo, *chi) {
                    points += 1;
                    let (s0, s1, d0, d1) = (r0.s(x), r1.s(x), r0.d_b(x), r1.d_b(x));
                    if s0.to_bits() != s1.to_bits() || d0.to_bits() != d1.to_bits() {
                        failed.push(format!("{name}: at {x} s {s0} / {s1}, d_b {d0} / {d1}"));
                        break;
                    }
                }
            }
        }
        eprintln!(
            "round trip: {} scenes, {splits} split, {rim_leaves} rim leaves, {outside} outside, {two_level} two-level, {points} points",
            all.len()
        );
        assert!(failed.is_empty(), "{} failed: {failed:#?}", failed.len());
        assert!(
            splits > 0 && rim_leaves > 0 && outside > 0 && two_level > 0 && points > 0,
            "a scene kind is missing"
        );
    }

    /// A valid file of the round-trip scenes: one sheet, cells of brick 3 (level 0) and of bricks 1 and 5 (level 1).
    /// The bytes [`write_aspl`] writes for `f`'s sheets.
    fn file_bytes(f: &AsplFile) -> Vec<u8> {
        let mut out = Vec::new();
        let n = write_aspl(&mut out, &f.sheets).expect("write");
        assert_eq!(n, out.len() as u64);
        out
    }

    fn sample() -> AsplFile {
        let trees: Vec<CellTree> = scenes()
            .iter()
            .filter_map(|(_, b, lo, hi)| CellTree::from_built(b, *lo, *hi).ok().flatten())
            .collect();
        assert!(trees.len() >= 6, "{} trees", trees.len());
        assert!(
            trees[..6].iter().any(|t| matches!(t, CellTree::Leaf(_))),
            "no leaf cell in the sample"
        );
        let mask_of = |bits: &[usize]| {
            let mut m = [0u32; 16];
            for &c in bits {
                m[c / 32] |= 1 << (c % 32);
            }
            m
        };
        let mut cells = trees.into_iter();
        let mut take_n = |n: usize| cells.by_ref().take(n).collect::<Vec<_>>();
        let split = scenes()
            .iter()
            .rev()
            .find_map(|(_, b, lo, hi)| match CellTree::from_built(b, *lo, *hi) {
                Ok(Some(t @ CellTree::Split(_))) => Some(t),
                _ => None,
            })
            .expect("a split tree");
        let mut lv1b5 = take_n(1);
        lv1b5.push(split);
        AsplFile {
            sheets: vec![AsplSheet {
                digest: [9u8; 32],
                levels: vec![
                    vec![AsplBrick {
                        brick: 3,
                        mask: mask_of(&[0, 33, 511]),
                        cells: take_n(3),
                    }],
                    vec![
                        AsplBrick {
                            brick: 1,
                            mask: mask_of(&[5]),
                            cells: take_n(1),
                        },
                        AsplBrick {
                            brick: 5,
                            mask: mask_of(&[64, 65]),
                            cells: lv1b5,
                        },
                    ],
                ],
            }],
        }
    }

    #[test]
    fn a_file_reads_back_as_written() {
        let f = sample();
        let bytes = file_bytes(&f);
        assert_eq!(AsplFile::from_bytes(&bytes).expect("read"), f);
    }

    // byte positions in the sample file (module docs): magic 4 + version 4 + semantics 32 + sheets 4 = 44; digest 32
    // -> levels at 76; level 0: bricks at 80, brick 3 at 84, mask 88..152, first at 152; level 1: bricks at 156, brick
    // 1 at 160 (mask 164..228, first 228), brick 5 at 232 (first 300); cells at 304, 6 offsets 308..332, stream bytes
    // at 332, the stream from 336
    const CELLS_AT: usize = 304;
    const STREAM_AT: usize = 336;

    fn get_u32(b: &[u8], at: usize) -> u32 {
        u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
    }

    fn put_u32(b: &mut [u8], at: usize, v: u32) {
        b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    /// Where cell `i`'s stream starts in the sample file.
    fn cell_at(b: &[u8], i: usize) -> usize {
        STREAM_AT + get_u32(b, CELLS_AT + 4 + 4 * i) as usize
    }

    // the crafted files of the reader checks: each starts from the valid sample and
    // breaks one thing, and must be refused by that check's own message; the layout is asserted against the sample
    // first, so a moved field fails here and not as a refusal for another reason
    #[test]
    fn crafted_files_are_refused_by_their_check() {
        let good = file_bytes(&sample());
        assert!(AsplFile::from_bytes(&good).is_ok());
        assert_eq!(get_u32(&good, 84), 3, "brick of level 0");
        assert_eq!(get_u32(&good, 160), 1, "first brick of level 1");
        assert_eq!(get_u32(&good, 228), 3, "first of brick 1 at level 1");
        assert_eq!(get_u32(&good, CELLS_AT), 6, "cells");
        assert_eq!(get_u32(&good, CELLS_AT + 4), 0, "offset 0");
        assert_eq!(
            STREAM_AT + get_u32(&good, STREAM_AT - 4) as usize,
            good.len(),
            "the stream ends the file"
        );
        let tree_of = |i: usize| {
            let f = sample();
            f.sheets[0]
                .levels
                .iter()
                .flatten()
                .flat_map(|b| b.cells.clone())
                .nth(i)
                .expect("cell")
        };
        let leaf = (0..6)
            .find(|&i| matches!(tree_of(i), CellTree::Leaf(_)))
            .expect("a leaf");
        let split = cell_at(&good, 5);
        assert!(
            matches!(tree_of(5), CellTree::Split(_)),
            "cell 5 is the split"
        );
        let at = cell_at(&good, leaf);
        let n_planes = usize::from(good[at] & 3) + usize::from((good[at] >> 2) & 3);
        let mut run = 0;
        let mut case = |name: &str, f: &dyn Fn(&mut Vec<u8>), want: &str| {
            run += 1;
            let mut b = good.clone();
            f(&mut b);
            assert_ne!(b, good, "{name}: the crafted file is the valid one");
            match AsplFile::from_bytes(&b) {
                Ok(_) => panic!("{name}: read a file it must refuse"),
                Err(e) => assert!(
                    e.message().contains(want),
                    "{name}: refused for another reason: {e} (want {want})"
                ),
            }
        };
        // (a) depth: the split cell (the last) wrapped in D_MAX single-child splits
        case(
            "a depth",
            &|b| {
                let mut deep = Vec::new();
                for _ in 0..D_MAX {
                    deep.extend_from_slice(&[SPLIT, 1]);
                }
                let grow = deep.len();
                b.splice(split..split, deep).for_each(drop);
                let len = get_u32(b, STREAM_AT - 4);
                put_u32(b, STREAM_AT - 4, len + grow as u32);
            },
            "over D_MAX",
        );
        // (b) a leaf with no surface plane
        case("b surface 0", &|b| b[at] &= !3, "no surface plane");
        // (f) reserved bits: leaf header bit 5, split low bit
        case("f leaf bit 5", &|b| b[at] |= 0x20, "reserved");
        case("f split bit 0", &|b| b[split] |= 1, "reserved");
        // (e) a split with no child
        case("e empty split", &|b| b[split + 1] = 0, "no child");
        // (m) a non-canonical normal code: qx = 0 and qy = 1 (its mirror qy = 4094 is the stored one)
        case(
            "m non-canonical",
            &|b| {
                b[at + 1] = 0;
                b[at + 2] = 0x10;
                b[at + 3] = 0;
            },
            "not canonical",
        );
        // (g) combine byte kind 7; (h) rim-combine side 3
        case("g kind 7", &|b| b[at + 1 + 5 * n_planes] = 7, "kind 7");
        case("h side 3", &|b| b[at + 2 + 5 * n_planes] = 3, "side 3");
        // (i) bricks not ascending (level 1: 1 then 5 -> 6 then 5)
        case("i ascending", &|b| put_u32(b, 160, 6), "not ascending");
        // (j) an empty mask; a wrong first
        case(
            "j empty mask",
            &|b| {
                for w in 0..16 {
                    put_u32(b, 164 + 4 * w, 0);
                }
            },
            "empty mask",
        );
        case("j first", &|b| put_u32(b, 228, 4), "cells before it");
        // (k) the cell count, equal adjacent offsets, a decreasing offset
        case("k cells", &|b| put_u32(b, CELLS_AT, 7), "the masks hold");
        case(
            "k equal offsets",
            &|b| {
                let o = get_u32(b, CELLS_AT + 8);
                put_u32(b, CELLS_AT + 12, o);
            },
            "strictly increasing",
        );
        case(
            "k decreasing",
            &|b| put_u32(b, CELLS_AT + 12, 0),
            "strictly increasing",
        );
        // (d) a cell stream longer than its tree: the next cell's offset one byte later
        case(
            "d trailing",
            &|b| {
                let o = get_u32(b, CELLS_AT + 8);
                put_u32(b, CELLS_AT + 8, o + 1);
            },
            "holds a tree of",
        );
        // (l) a byte after the last sheet
        case("l trailing", &|b| b.push(0), "after the last sheet");
        assert_eq!(run, 16);
    }

    /// A hand-made leaf: `n` surface and `pairing.len()` rim planes, all with the canonical code (2048, 2048, 0),
    /// the given combine byte and rim-combine bytes.
    fn leaf_bytes(n: u8, combine: u8, rim_combine: &[u8], pairing: &[u8]) -> Vec<u8> {
        let nr = pairing.len() as u8;
        let mut b = vec![n | (nr << 2)];
        for _ in 0..n + nr {
            b.extend_from_slice(&[0x00, 0x08, 0x80, 0, 0]);
        }
        b.push(combine);
        b.extend_from_slice(rim_combine);
        b.extend_from_slice(pairing);
        b
    }

    // the leaf checks the sample file cannot reach (its leaves pair every rim plane with surface plane 0): (c) pairing
    // range and order, (h) an Outside side with a paired rim plane; each crafted leaf differs from a valid control
    // leaf in the one byte under test, and the control is read
    #[test]
    fn crafted_leaves_are_refused_by_their_check() {
        // 2 surface planes (Max2), 1 rim plane each (Planes One)
        let control = leaf_bytes(2, 1, &[2, 2], &[0, 1]);
        let t = CellTree::from_bytes(&control).expect("the control leaf reads");
        assert!(matches!(&t, CellTree::Leaf(l) if l.pairing == [0, 1] && l.surface.len() == 2));
        assert_eq!(
            t.to_bytes().expect("write"),
            control,
            "the control leaf writes back"
        );
        let one = leaf_bytes(1, 0, &[2], &[0]);
        assert!(
            CellTree::from_bytes(&one).is_ok(),
            "the 1-plane control reads"
        );
        let cases: [(&str, Vec<u8>, &str); 3] = [
            (
                "c range",
                leaf_bytes(2, 1, &[2, 2], &[0, 2]),
                "with 2 surface planes",
            ),
            (
                "c order",
                leaf_bytes(2, 1, &[2, 2], &[1, 0]),
                "out of order",
            ),
            (
                "h outside with a rim plane",
                leaf_bytes(1, 0, &[1], &[0]),
                "with 1 rim planes",
            ),
        ];
        for (name, bytes, want) in cases {
            match CellTree::from_bytes(&bytes) {
                Ok(t) => panic!("{name}: read a leaf it must refuse: {t:?}"),
                Err(e) => assert!(
                    e.message().contains(want),
                    "{name}: refused for another reason: {e} (want {want})"
                ),
            }
        }
    }

    // a code is found again from the plane it reads back as: normals over the octahedron, its fold edge and a corner
    // included, with offsets at the middle and at both ends of the range. At an end the plane's offset worked out again
    // can round to just over h, where `quantise` (its range is for the plane a record is made from) refuses it
    #[test]
    fn a_read_back_plane_gives_its_own_code_at_both_ends_of_the_offset_range() {
        let (mut seen, mut past) = (0u32, 0u32);
        for i in 0..40u32 {
            let at = f64::from(i);
            let h = [0.5, 0.25, 0.031_25][i as usize % 3];
            let lo = DVec3::new(0.5 * at - 7.0, 3.0 - 0.25 * at, 40.0 + at) * h;
            let (lo, hi) = (lo, lo + DVec3::splat(h));
            let (c, size) = cell_centre_size(lo, hi);
            let inner = (1..40u16).flat_map(|a| (1..40u16).map(move |b| (a * 101, b * 97)));
            let fold_edge = [
                (0, 3000),
                (3000, 0),
                (4095, 2048),
                (2048, 4095),
                (4095, 4095),
            ];
            for (x, y) in inner.chain(fold_edge) {
                assert!(oct_code_is_canonical(x, y));
                for off in [0, 1, 32_767, 65_534, 65_535] {
                    let p = dequantise([x, y, off], c, size);
                    seen += 1;
                    past += u32::from(quantise(&p, c, size).is_none());
                    let code = code_of(&p, lo, hi);
                    assert_eq!(code, Ok([x, y, off]), "cell {lo} size {h}");
                }
            }
        }
        assert_eq!(seen, 40 * (39 * 39 + 5) * 5);
        assert!(
            past > 0,
            "no plane here rounds to past the range: nothing tested"
        );
        // a plane no code reads back as is still refused: past the end by one step, one bit off, not a number
        let (lo, hi) = (DVec3::ZERO, DVec3::ONE);
        let (c, h) = cell_centre_size(lo, hi);
        let end = dequantise([2000, 1000, 65_535], c, h);
        for d in [
            end.d + h / 65_535.0,
            end.d.next_up(),
            f64::NAN,
            f64::INFINITY,
        ] {
            let e = code_of(&Plane { n: end.n, d }, lo, hi).expect_err("a foreign plane");
            assert!(e.message().contains("read-back"), "{d}: {e}");
        }
    }

    // the writer refuses what the file cannot hold or must not hold (never a fallback)
    #[test]
    fn the_writer_refuses_errors_and_out_of_range_records() {
        let (lo, hi) = (DVec3::ZERO, DVec3::ONE);
        assert!(CellTree::from_built(&Built::Error("x".into()), lo, hi).is_err());
        let split_with_error = Built::Split(
            (0..8)
                .map(|k| {
                    if k == 3 {
                        Built::Error("deep".into())
                    } else {
                        Built::Empty
                    }
                })
                .collect(),
        );
        let e = CellTree::from_built(&split_with_error, lo, hi)
            .expect_err("an error leaf inside a split");
        assert!(e.message().contains("build error"), "{e}");
        assert_eq!(CellTree::from_built(&Built::Empty, lo, hi), Ok(None));
        assert_eq!(
            CellTree::from_built(&Built::Split(vec![Built::Empty; 8]), lo, hi),
            Ok(None)
        );
        let (c, h) = cell_centre_size(lo, hi);
        let p = |n: DVec3, d: f64| quantise(&Plane { n, d }, c, h).expect("in range").1;
        let z = p(DVec3::Z, 0.5);
        // 4 rim planes: over MAX_RIMS
        let rec = PlaneRecord {
            planes: vec![z],
            combine: Combine::One,
            rims: (0..4)
                .map(|i| RimPlane {
                    plane: p(DVec3::X, 0.1 + 0.2 * f64::from(i)),
                    surface: 0,
                })
                .collect(),
            rim_combine: vec![RimSide::Planes(Combine::Max3)],
        };
        let e = CellTree::from_built(&Built::Record(rec), lo, hi).expect_err("4 rim planes");
        assert!(e.message().contains("MAX_RIMS"), "{e}");
        // a two-level combine not in stored order
        let rec = PlaneRecord {
            planes: vec![z, p(DVec3::X, 0.5), p(DVec3::Y, 0.5)],
            combine: Combine::MinMax(0, 2, 1),
            rims: Vec::new(),
            rim_combine: vec![RimSide::Inside; 3],
        };
        let e = CellTree::from_built(&Built::Record(rec), lo, hi).expect_err("b > c");
        assert!(e.message().contains("ascending"), "{e}");
        // a plane that is not the read-back plane of a code
        let rec = PlaneRecord {
            planes: vec![Plane {
                n: DVec3::Z,
                d: 0.5 + 1e-9,
            }],
            combine: Combine::One,
            rims: Vec::new(),
            rim_combine: vec![RimSide::Inside],
        };
        let e = CellTree::from_built(&Built::Record(rec), lo, hi).expect_err("unquantised plane");
        assert!(e.message().contains("read-back"), "{e}");
    }

    // every combine code: a valid one reads back as the combine it was made from, over its arity only, and every
    // other byte is refused at every arity
    #[test]
    fn combine_codes_round_trip_over_their_arity_only() {
        let all = [
            (Combine::One, 1),
            (Combine::Max2, 2),
            (Combine::Min2, 2),
            (Combine::Max3, 3),
            (Combine::Min3, 3),
            (Combine::MaxMin(0, 1, 2), 3),
            (Combine::MaxMin(1, 0, 2), 3),
            (Combine::MaxMin(2, 0, 1), 3),
            (Combine::MinMax(0, 1, 2), 3),
            (Combine::MinMax(1, 0, 2), 3),
            (Combine::MinMax(2, 0, 1), 3),
        ];
        let mut codes = Vec::new();
        for (cb, n) in all {
            let code = combine_code(cb, n).expect("valid");
            assert_eq!(combine_of_code(code, n), Ok(cb));
            for m in (1..=3).filter(|&m| m != n) {
                assert!(
                    combine_of_code(code, m).is_err(),
                    "{cb:?} read over {m} planes"
                );
            }
            codes.push(code);
        }
        let mut uniq = codes.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(uniq.len(), all.len(), "two combines share a code");
        let mut refused = 0;
        for b in (0..=255u8).filter(|b| !codes.contains(b)) {
            for n in 1..=3 {
                assert!(combine_of_code(b, n).is_err(), "{b:#04x} over {n}");
                refused += 1;
            }
        }
        assert_eq!(refused, (256 - all.len()) * 3);
    }
}
