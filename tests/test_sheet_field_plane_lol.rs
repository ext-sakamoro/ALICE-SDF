//! The plane-record law (docs/law/plane_record.lol) against the march's reader: the scenes for the evaluator written
//! from the statement alone (scripts/plane_record_lol_eval.py).
//!
//! Each scene is a small open mesh built into a sheet field on a level whose corner and cell size are not powers of
//! 2; its record cells are written with `write_aspl` and read back. For 1000 points per scene (a stored cell picked by a
//! fixed-seed generator, the point inside the cell box, just outside it, on its faces or on its split planes) the
//! march's reader [`PlaneSheet::value_at`] gives `s`, `d_b`, the step bound and whether a record leaf answered. With
//! `ALICE_SDF_LOL_DIR` set, the test writes per scene the ASPL file, the level index and the points with those values
//! (binary64 bits), and the evaluator recomputes every value from the statement and the ASPL bytes and compares bit for
//! bit (both sides are exact IEEE binary64 operations in the same order, so the tolerance is 0).
//!
//! Scenes: folds at 6 angles (convex and concave edges, rims), a convex and a concave three-face corner, a corner where
//! a concave edge meets two convex ones and its mirror (`max(pa, min(pb, pc))` and `min(pa, max(pb, pc))`), and a
//! four-face apex (more planes than one record holds: the cell splits).

use std::fmt::Write as _;

use alice_sdf::sheet_field::build::{level_from_fn, sheet};
use alice_sdf::sheet_field::kink::KinkSheet;
use alice_sdf::sheet_field::kink_build::SheetGeom;
use alice_sdf::sheet_field::plane_cell::{
    band, build_cell_counted, child_box, Built, Combine, RimSide, D_MAX,
};
use alice_sdf::sheet_field::plane_file::{
    sheet_cells, sheet_faces, write_aspl, AsplFile, AsplSheet, SheetCell,
};
use alice_sdf::sheet_field::plane_march::{
    attach_planes, take_bracket_accepts, take_empty_face_refusals, take_reach_zero_refusals,
    take_record_march_cost, PlaneSheet,
};
use alice_sdf::sheet_field::{MarchResult, RootMode, Sheet, SheetField, ValidRule, BRICK, JUMP_S};
use glam::{DVec3, Vec3};

const H: f32 = 0.3;
const POINTS: usize = 1000;

fn dsin(x: f64) -> f64 {
    f64::from(alice_det_math::sin_cos(x as f32).0)
}

fn dcos(x: f64) -> f64 {
    f64::from(alice_det_math::sin_cos(x as f32).1)
}

type Mesh = (Vec<DVec3>, Vec<[u32; 3]>, Vec<[u32; 2]>);

/// Two 3 x 1 strips meeting at the x axis at `phi` (a sharp fold), with their rim.
fn fold(phi: f64) -> Mesh {
    let (c, s) = (dcos(phi), dsin(phi));
    let v = vec![
        DVec3::new(0.0, 0.0, 0.0),
        DVec3::new(3.0, 0.0, 0.0),
        DVec3::new(0.0, 1.0, 0.0),
        DVec3::new(3.0, 1.0, 0.0),
        DVec3::new(0.0, c, s),
        DVec3::new(3.0, c, s),
    ];
    let f = vec![[0, 1, 2], [1, 3, 2], [0, 4, 1], [1, 4, 5]];
    let rim = vec![[0, 2], [2, 3], [3, 1], [0, 4], [4, 5], [5, 1]];
    (v, f, rim)
}

/// Quads (corners counter-clockwise seen from the normal side) as a mesh, and its boundary edges as the rim.
fn quads(qs: &[[DVec3; 4]], flip: bool) -> Mesh {
    fn id(p: DVec3, v: &mut Vec<DVec3>) -> u32 {
        if let Some(i) = v.iter().position(|q| *q == p) {
            i as u32
        } else {
            v.push(p);
            (v.len() - 1) as u32
        }
    }
    let mut v: Vec<DVec3> = Vec::new();
    let mut f = Vec::new();
    let mut edges: Vec<[u32; 2]> = Vec::new();
    for q in qs {
        let k = q.map(|p| id(p, &mut v));
        let (a, b) = if flip {
            ([k[0], k[2], k[1]], [k[0], k[3], k[2]])
        } else {
            ([k[0], k[1], k[2]], [k[0], k[2], k[3]])
        };
        f.push(a);
        f.push(b);
        for i in 0..4 {
            edges.push([k[i], k[(i + 1) % 4]]);
        }
    }
    // the rim: quad edges used once (an edge shared by two quads is interior)
    let rim = edges
        .iter()
        .filter(|e| {
            edges
                .iter()
                .filter(|o| (o[0] == e[0] && o[1] == e[1]) || (o[0] == e[1] && o[1] == e[0]))
                .count()
                == 1
        })
        .copied()
        .collect();
    (v, f, rim)
}

const fn p(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

/// Three faces of the unit cube meeting at (1, 1, 1): a convex corner (`flip` = the concave one).
fn corner(flip: bool) -> Mesh {
    quads(
        &[
            [p(0., 0., 1.), p(1., 0., 1.), p(1., 1., 1.), p(0., 1., 1.)],
            [p(1., 0., 0.), p(1., 1., 0.), p(1., 1., 1.), p(1., 0., 1.)],
            [p(0., 1., 0.), p(0., 1., 1.), p(1., 1., 1.), p(1., 1., 0.)],
        ],
        flip,
    )
}

/// The top of an L-shaped block at its inner corner (1, 1, 1): the two walls meet in a concave edge, each meets the top
/// in a convex one (`flip`: the mirror, one convex edge and two concave).
fn mixed(flip: bool) -> Mesh {
    quads(
        &[
            [p(0., 0., 1.), p(1., 0., 1.), p(1., 1., 1.), p(0., 1., 1.)],
            [p(1., 0., 1.), p(2., 0., 1.), p(2., 1., 1.), p(1., 1., 1.)],
            [p(0., 1., 1.), p(1., 1., 1.), p(1., 2., 1.), p(0., 2., 1.)],
            [p(1., 1., 0.), p(1., 2., 0.), p(1., 2., 1.), p(1., 1., 1.)],
            [p(1., 1., 0.), p(1., 1., 1.), p(2., 1., 1.), p(2., 1., 0.)],
        ],
        flip,
    )
}

/// Four triangles of a square pyramid with its apex at (1, 1, 1).
fn apex() -> Mesh {
    let v = vec![
        p(0., 0., 0.),
        p(2., 0., 0.),
        p(2., 2., 0.),
        p(0., 2., 0.),
        p(1., 1., 1.),
    ];
    let f = vec![[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]];
    let rim = vec![[0, 1], [1, 2], [2, 3], [3, 0]];
    (v, f, rim)
}

/// Five strips folded up and down along x, the four creases inside one level cell: more planes than one record holds, so
/// the cell splits, and the rim at the strips' ends runs through the split leaves.
fn zigzag() -> Mesh {
    let xs = [0.6, 0.83, 0.90, 0.98, 1.05, 1.3];
    let z = |i: usize| if i.is_multiple_of(2) { 0.59 } else { 0.61 };
    let qs: Vec<[DVec3; 4]> = (0..xs.len() - 1)
        .map(|i| {
            let (a, b) = ((xs[i], z(i)), (xs[i + 1], z(i + 1)));
            [
                p(a.0, 0.05, a.1),
                p(b.0, 0.05, b.1),
                p(b.0, 1.15, b.1),
                p(a.0, 1.15, a.1),
            ]
        })
        .collect();
    quads(&qs, false)
}

/// Where the ray `o + d t` enters the sheet's first level box (`t >= 0`, 1e-4 inside), or `None` when it misses it.
fn level_entry(o: Vec3, d: Vec3, sh: &Sheet) -> Option<f32> {
    level_span(o, d, sh).map(|(t0, _)| t0)
}

/// The ray's entry into and exit from the sheet's first level box (`t >= 0`, each 1e-4 inside), or `None` when it
/// misses it.
fn level_span(o: Vec3, d: Vec3, sh: &Sheet) -> Option<(f32, f32)> {
    let lv = &sh.levels[0];
    let lo = lv.lo;
    let hi =
        lo + Vec3::new(lv.nb[0] as f32, lv.nb[1] as f32, lv.nb[2] as f32) * (BRICK as f32 * lv.h);
    let (mut t0, mut t1) = (0.0f32, f32::INFINITY);
    for a in 0..3 {
        if d[a] == 0.0 {
            if o[a] < lo[a] || o[a] > hi[a] {
                return None;
            }
            continue;
        }
        let (u, v) = ((lo[a] - o[a]) / d[a], (hi[a] - o[a]) / d[a]);
        t0 = t0.max(u.min(v));
        t1 = t1.min(u.max(v));
    }
    (t0 + 1e-4 < t1 - 1e-4).then_some((t0 + 1e-4, t1 - 1e-4))
}

struct Scene {
    name: String,
    /// The tie scene's cell whose record holds one plane twice (its points tie in the plane selection).
    tie_cell: Option<(usize, usize, usize)>,
    sheet: Sheet,
    stored: AsplSheet,
    bytes: Vec<u8>,
}

/// The scene, or why its records cannot be written (a cell the build could not certify).
fn build(
    name: &str,
    (v, f, rim): &Mesh,
    (h, slab, nb, cover, tie): SceneGrid,
) -> Result<Scene, String> {
    let geom = SheetGeom {
        verts: v,
        faces: f,
        rim,
        slab,
        uv: None,
        nrm: None,
    };
    let ks = KinkSheet::from_geom(&geom);
    let tris: Vec<u32> = (0..f.len() as u32).collect();
    let segs: Vec<u32> = (0..rim.len() as u32).collect();
    let lv = level_from_fn(
        // the tie scene's level sits on whole multiples of h = 0.25, so cell boxes have a face at exactly 0
        if tie {
            Vec3::new(-1.0, -1.021, -1.007)
        } else {
            Vec3::new(-1.013, -1.021, -1.007)
        },
        h,
        nb,
        |_c, _e| true,
        |q| {
            let (s, db, _) = ks.eval_all(q.as_dvec3(), &tris, &segs).expect("faces");
            vec![s as f32, db as f32]
        },
    )
    .expect("level");
    let sh = sheet(vec![lv]).expect("sheet");
    let (mut cells, _) = sheet_cells(&geom, &sh).expect("cells");
    if cover {
        cells = with_outside_cover(&geom, &sh, cells);
    }
    let tie_cell = tie.then(|| with_doubled_plane(&mut cells));
    let stored =
        AsplSheet::from_cells(&sh, &cells).map_err(|e| format!("{name}: {}", e.message()))?;
    let mut bytes = Vec::new();
    write_aspl(&mut bytes, std::slice::from_ref(&stored)).expect("write");
    Ok(Scene {
        name: name.to_string(),
        tie_cell,
        sheet: sh,
        stored,
        bytes,
    })
}

/// A scene's level: cell size, slab, bricks, and whether to add rim-cover cells past the rim's offset range.
/// The last flag builds the tie scene (see [`with_doubled_plane`] and the tie points of [`points`]).
type SceneGrid = (f32, f64, [u32; 3], bool, bool);

/// Make the first single-plane record a Max2 of that plane with itself, rim side Inside on the first copy and Outside
/// on the second: both copies give the same value at every point, so the selected plane is decided by the tie rule
/// alone (the lower index: d_b Inside) and a rule that took the later index reads d_b Outside. Returns the cell's key.
fn with_doubled_plane(cells: &mut [SheetCell]) -> (usize, usize, usize) {
    let c = cells
        .iter_mut()
        .find(|c| matches!(&c.built, Built::Record(r) if r.planes.len() == 1))
        .expect("a single-plane record");
    let Built::Record(r) = &mut c.built else {
        unreachable!()
    };
    r.planes = vec![r.planes[0]; 2];
    r.combine = Combine::Max2;
    r.rims = Vec::new();
    r.rim_combine = vec![RimSide::Inside, RimSide::Outside];
    (c.level, c.brick, c.cell)
}

/// `cells` with up to 4 more: boxes no face crosses whose build is a record with a surface plane on rim side Outside
/// (the rim plane lies past the box's offset range). The sheet's own cover reaches only cells within that range, so
/// side Outside is in no scene's file otherwise; the law evaluates a record whatever cell holds it, and each added
/// record is the builder's own output for its box (`build_cell_counted` with the sheet's rim segments, as `sheet_cells` builds
/// a rim-cover cell).
fn with_outside_cover(geom: &SheetGeom, sh: &Sheet, cells: Vec<SheetCell>) -> Vec<SheetCell> {
    let (faces, segs) = sheet_faces(geom).expect("faces");
    let lv = &sh.levels[0];
    let (nb, h) = (lv.nb, f64::from(lv.h));
    let held: std::collections::HashSet<(usize, usize)> =
        cells.iter().map(|c| (c.brick, c.cell)).collect();
    let mut out = cells;
    let mut added = 0;
    for (p, &k) in lv.index.iter().enumerate() {
        let Ok(brick) = usize::try_from(k) else {
            continue;
        };
        let (nb1, nb2) = (nb[1] as usize, nb[2] as usize);
        let bxyz = [p / (nb1 * nb2), (p / nb2) % nb1, p % nb2];
        for cell in 0..BRICK * BRICK * BRICK {
            if added == 4 || held.contains(&(brick, cell)) {
                continue;
            }
            let cxyz = [cell / 64, (cell / 8) % 8, cell % 8];
            let g = |a: usize| f64::from(lv.lo[a]) + (bxyz[a] * BRICK + cxyz[a]) as f64 * h;
            let lo = DVec3::new(g(0), g(1), g(2));
            let hi = lo + DVec3::splat(h);
            let crossed = faces.iter().any(|f| {
                let mn = f.v[0].min(f.v[1]).min(f.v[2]);
                let mx = f.v[0].max(f.v[1]).max(f.v[2]);
                mn.cmple(hi).all() && mx.cmpge(lo).all()
            });
            if crossed {
                continue;
            }
            let built = build_cell_counted(&[], &segs, lo, hi, 0, D_MAX).0;
            if matches!(&built, Built::Record(r) if r.rim_combine.contains(&RimSide::Outside)) {
                out.push(SheetCell {
                    level: 0,
                    brick,
                    cell,
                    lo,
                    hi,
                    built,
                });
                added += 1;
            }
        }
    }
    assert!(
        added > 0,
        "no box past the rim builds a record on side Outside"
    );
    out.sort_by_key(|c| (c.level, c.brick, c.cell));
    out
}

/// `m` moved by `t` (the tie scene puts the plane x = 0, a cell face of its level, across the sheet's interior).
/// A mesh reflected in z about z = 0.043, which maps the level's z grid (-1.007 + 0.3 k) onto itself, with its winding
/// reversed so each face keeps its side.
fn mirrored_z((v, f, rim): Mesh) -> Mesh {
    (
        v.into_iter()
            .map(|p| DVec3::new(p.x, p.y, 0.086 - p.z))
            .collect(),
        f.into_iter().map(|[a, b, c]| [a, c, b]).collect(),
        rim,
    )
}

fn shifted((v, f, rim): Mesh, t: DVec3) -> Mesh {
    (v.into_iter().map(|p| p + t).collect(), f, rim)
}

/// The scenes whose records the file can hold, and the ones it cannot (printed; the evaluator's census then says
/// which combine kinds the written scenes still cover).
fn scenes() -> (Vec<Scene>, Vec<String>) {
    let base = (H, 2.0 * f64::from(H), [3, 2, 2], false, false);
    let mut meshes: Vec<(String, Mesh, SceneGrid)> = [20.0f64, 60.0, 120.0, -60.0, 45.0, -135.0]
        .iter()
        .map(|phi| (format!("fold{phi}"), fold(phi.to_radians()), base))
        .collect();
    // fold -135 reflected in z: its empty box lies above the leaf, so a ray crosses that face in the other direction
    meshes.push((
        "fold-135_mirror".into(),
        mirrored_z(fold((-135f64).to_radians())),
        base,
    ));
    meshes.push(("corner_convex".into(), corner(false), base));
    meshes.push(("corner_concave".into(), corner(true), base));
    meshes.push(("corner_mixed".into(), mixed(false), base));
    meshes.push(("corner_mixed_mirror".into(), mixed(true), base));
    meshes.push(("apex4".into(), apex(), base));
    meshes.push(("zigzag5".into(), zigzag(), base));
    // a finer level, and rim-cover cells past the rim's offset range (rim side Outside)
    meshes.push((
        "fold60_h01".into(),
        fold(60f64.to_radians()),
        (0.1, 0.2, [5, 3, 3], false, false),
    ));
    meshes.push((
        "fold60_cover".into(),
        fold(60f64.to_radians()),
        (H, 2.0 * f64::from(H), [3, 2, 2], true, false),
    ));
    // ties: a record whose two planes are one plane, and points at x = -0 on cell faces at x = +0
    meshes.push((
        "fold60_ties".into(),
        shifted(fold(60f64.to_radians()), DVec3::new(-0.6, 0.0, 0.0)),
        (0.25, 0.5, [3, 2, 2], false, true),
    ));
    let (mut ok, mut refused) = (Vec::new(), Vec::new());
    for (name, m, grid) in &meshes {
        match build(name, m, *grid) {
            Ok(sc) => ok.push(sc),
            Err(e) => refused.push(e),
        }
    }
    (ok, refused)
}

/// splitmix64: the fixed-seed point generator (the points are written out, so the evaluator does not regenerate them).
struct Rng(u64);

impl Rng {
    const fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The stored cells of a scene as (level, active brick, cell), in file order.
fn keys(stored: &AsplSheet) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    for (li, bricks) in stored.levels.iter().enumerate() {
        for br in bricks {
            for c in (0..BRICK * BRICK * BRICK).filter(|c| br.mask[c / 32] >> (c % 32) & 1 == 1) {
                out.push((li, br.brick as usize, c));
            }
        }
    }
    out
}

/// Points on the surface of a split leaf's record and past its rim by more than the leaf's band and less than its cell's,
/// at most 4 per leaf: a crossing there is refused, and accepted by a rule that takes the cell's edge for the leaf's.
/// Returns (cell ordinal, point).
fn between_bands(sc: &Scene) -> Vec<(usize, DVec3)> {
    fn walk(b: &Built, lo: DVec3, hi: DVec3, cell_h: f64, out: &mut Vec<DVec3>) {
        match b {
            Built::Split(kids) => {
                for (k, kid) in kids.iter().enumerate() {
                    let (clo, chi) = child_box(lo, hi, k);
                    walk(kid, clo, chi, cell_h, out);
                }
            }
            Built::Record(rec) => {
                let (inner, outer) = (band((hi - lo).max_element()), band(cell_h));
                if inner >= outer {
                    return;
                }
                let past = inner.midpoint(outer);
                for rim in rec.rims.iter().take(4) {
                    let (sp, rp) = (&rec.planes[usize::from(rim.surface)], &rim.plane);
                    // the two planes meet at right angles: two moves land on both
                    let mut x = 0.5 * (lo + hi);
                    x -= sp.n * sp.eval(x);
                    x += rp.n * (past - rp.eval(x));
                    let d = rec.d_b(x);
                    let inside = x.cmpgt(lo).all() && x.cmplt(hi).all();
                    if inside && rec.s(x).abs() < 0.5 * f64::from(JUMP_S) && d > inner && d < outer
                    {
                        out.push(x);
                    }
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    let boxes = sc.stored.cell_boxes(&sc.sheet).expect("boxes");
    for (k, (lo, hi, t)) in boxes.into_iter().enumerate() {
        let mut xs = Vec::new();
        walk(
            &t.to_built(lo, hi),
            lo,
            hi,
            (hi - lo).max_element(),
            &mut xs,
        );
        out.extend(xs.into_iter().map(|x| (k, x)));
    }
    out
}

/// Per point: (cell ordinal, p, [s, d_b, reach], flags: 1 = in a record leaf, 2 = a crossing there is accepted with
/// tau_s = JUMP_S), and the counts (in record leaves, clamped, on a split plane).
#[allow(clippy::type_complexity)]
fn points(sc: &Scene, seed: u64) -> (Vec<(usize, DVec3, [f64; 3], u8)>, [usize; 3]) {
    let ps = PlaneSheet::from_file_sheet(
        &AsplFile::from_bytes(&sc.bytes)
            .unwrap_or_else(|e| panic!("{}", e.message()))
            .sheets[0],
        &sc.sheet,
    )
    .expect("attach");
    let ks = keys(&sc.stored);
    let boxes = sc.stored.cell_boxes(&sc.sheet).expect("boxes");
    assert_eq!(ks.len(), boxes.len());
    assert!(!ks.is_empty(), "{}: no record cell", sc.name);
    let mut rng = Rng(seed);
    let mut out = Vec::with_capacity(POINTS);
    let (mut leaf, mut clamped, mut on_mid) = (0, 0, 0);
    for i in 0..POINTS {
        let k = (rng.next() % ks.len() as u64) as usize;
        let (lo, hi, _) = &boxes[k];
        let u = [rng.unit(), rng.unit(), rng.unit()].map(|t| t * 1.2 - 0.1);
        let axis = (rng.next() % 3) as usize;
        let mut x = DVec3::new(
            lo.x + u[0] * (hi.x - lo.x),
            lo.y + u[1] * (hi.y - lo.y),
            lo.z + u[2] * (hi.z - lo.z),
        );
        match i % 8 {
            // on the cell's first split plane in one axis (the upper child takes it)
            0 => {
                x[axis] = lo[axis].midpoint(hi[axis]);
                on_mid += 1;
            }
            // on a cell face
            1 => {
                x[axis] = if rng.next() & 1 == 0 {
                    lo[axis]
                } else {
                    hi[axis]
                };
            }
            _ => {}
        }
        if (0..3).any(|a| x[a] < lo[a] || x[a] > hi[a]) {
            clamped += 1;
        }
        let (l, b, c) = ks[k];
        let v = ps.value_at(l, b, c, x).expect("a stored cell answers");
        leaf += usize::from(v.leaf);
        let acc = ps
            .accepts_at(l, b, c, x, f64::from(JUMP_S))
            .expect("a stored cell answers");
        out.push((
            k,
            x,
            [v.s, v.db, v.reach],
            u8::from(v.leaf) | u8::from(acc) << 1,
        ));
    }
    // the tie scene: 20 points in the doubled-plane cell, and per cell with a face at x = +0 a point at x = -0 on it
    // (the clamp takes max(-0, +0) = +0, so the distance to that face is +0 and so is the step bound)
    if let Some(tk) = sc.tie_cell {
        let mut ties = Vec::new();
        let k = ks
            .iter()
            .position(|&q| q == tk)
            .expect("the doubled-plane cell");
        for _ in 0..20 {
            let (lo, hi, _) = &boxes[k];
            let u = DVec3::new(rng.unit(), rng.unit(), rng.unit());
            ties.push((k, *lo + (*hi - *lo) * (0.05 + 0.9 * u)));
        }
        let mut zero_faces = 0;
        for (k, (lo, hi, _)) in boxes.iter().enumerate() {
            if lo.x.to_bits() == 0 && zero_faces < 20 {
                let mut x = 0.5 * (*lo + *hi);
                x.x = -0.0;
                ties.push((k, x));
                zero_faces += 1;
            }
        }
        assert!(
            zero_faces > 0,
            "{}: no record cell with a face at x = +0",
            sc.name
        );
        for (k, x) in ties {
            let (l, b, c) = ks[k];
            let v = ps.value_at(l, b, c, x).expect("a stored cell answers");
            leaf += usize::from(v.leaf);
            let acc = ps
                .accepts_at(l, b, c, x, f64::from(JUMP_S))
                .expect("a stored cell answers");
            out.push((
                k,
                x,
                [v.s, v.db, v.reach],
                u8::from(v.leaf) | u8::from(acc) << 1,
            ));
        }
    }
    for (k, x) in between_bands(sc) {
        let (l, b, c) = ks[k];
        let v = ps.value_at(l, b, c, x).expect("a stored cell answers");
        let acc = ps
            .accepts_at(l, b, c, x, f64::from(JUMP_S))
            .expect("a stored cell answers");
        assert!(
            v.leaf && !acc,
            "{}: {x:?} past the leaf's band is accepted",
            sc.name
        );
        leaf += 1;
        out.push((k, x, [v.s, v.db, v.reach], 1));
    }
    (out, [leaf, clamped, on_mid])
}

fn json(sc: &Scene, pts: &[(usize, DVec3, [f64; 3], u8)], aspl: &str) -> String {
    let mut s = String::new();
    let _ = write!(
        s,
        "{{\"scene\": \"{}\", \"aspl\": \"{aspl}\", \"levels\": [",
        sc.name
    );
    for (i, lv) in sc.sheet.levels.iter().enumerate() {
        let _ = write!(
            s,
            "{}{{\"lo\": [{}, {}, {}], \"h\": {}, \"nb\": [{}, {}, {}], \"index\": {:?}}}",
            if i > 0 { ", " } else { "" },
            lv.lo.x.to_bits(),
            lv.lo.y.to_bits(),
            lv.lo.z.to_bits(),
            lv.h.to_bits(),
            lv.nb[0],
            lv.nb[1],
            lv.nb[2],
            lv.index
        );
    }
    s.push_str("], \"points\": [");
    for (i, (k, x, v, leaf)) in pts.iter().enumerate() {
        let _ = write!(
            s,
            "{}[{k}, {}, {}, {}, {}, {}, {}, {}]",
            if i > 0 { ", " } else { "" },
            x.x.to_bits(),
            x.y.to_bits(),
            x.z.to_bits(),
            v[0].to_bits(),
            v[1].to_bits(),
            v[2].to_bits(),
            leaf
        );
    }
    s.push_str("]}\n");
    s
}

// the scenes the evaluator reads: every scene has record cells and points in record leaves; with ALICE_SDF_LOL_DIR set
// the files are written there (the gate script runs the evaluator on them)
#[test]
fn plane_record_scenes_for_the_lol_evaluator() {
    let dir = std::env::var_os("ALICE_SDF_LOL_DIR").map(std::path::PathBuf::from);
    if let Some(d) = &dir {
        std::fs::create_dir_all(d).expect("dir");
    }
    let (mut total, mut between) = (0, 0);
    let (scenes, refused) = scenes();
    // a scene whose build holds a cell it could not certify cannot be written; the known one is named and stays in
    // the output, any other fails the test
    for e in &refused {
        if e.starts_with("apex4:") {
            println!("lol scene FAIL-known, excluded (the builder refuses it): {e}");
        } else {
            panic!("lol scene not written: {e}");
        }
    }
    assert!(!scenes.is_empty(), "no scene could be written");
    for (n, sc) in scenes.iter().enumerate() {
        let (pts, [leaf, clamped, on_mid]) = points(sc, 0x5eed_0000 + n as u64);
        assert!(pts.len() >= POINTS);
        assert!(leaf > 0, "{}: no point in a record leaf", sc.name);
        println!(
            "lol scene {}: {} record cells, {} bytes, {} points ({leaf} in record leaves, {clamped} clamped, {on_mid} on a split plane)",
            sc.name,
            keys(&sc.stored).len(),
            sc.bytes.len(),
            pts.len()
        );
        if let Some(d) = &dir {
            let aspl = format!("{}.aspl", sc.name);
            std::fs::write(d.join(&aspl), &sc.bytes).expect("write aspl");
            std::fs::write(d.join(format!("{}.json", sc.name)), json(sc, &pts, &aspl))
                .expect("write json");
        }
        total += pts.len();
        between += between_bands(sc).len();
    }
    assert!(
        between > 0,
        "no point between a split leaf's band and its cell's"
    );
    println!("lol scenes: {between} points between a split leaf's band and its cell's");
    println!("lol scenes: {total} points written: {}", dir.is_some());
}

// An empty box reads s = +bd on either side of the solid, so where it meets a record leaf
// with s < 0 the march bisects a sign change to the face and refuses it. The count of those refusals is the rule's cost,
// printed per scene over a fixed ray bundle (rays from 26 directions around the scene's mesh, 4 offsets each); the
// march must stay decided on every ray
#[test]
fn empty_box_face_refusals_are_counted_per_scene() {
    let mut total = 0usize;
    let mut paths = [0usize; 4];
    let mut reach_zero = 0usize;
    let mut fallback_skips = 0usize;
    let (mut face_fallbacks, mut face_fallback_accepts) = (0usize, 0usize);
    let (mut all_restarts, mut all_bit_equal) = (0usize, 0usize);
    let mut max_dev = 0.0f64;
    for sc in scenes().0 {
        let mut sh = sc.sheet.clone();
        let file = AsplFile::from_bytes(&sc.bytes).unwrap_or_else(|e| panic!("{}", e.message()));
        attach_planes(&file, std::slice::from_mut(&mut sh), 0).expect("attach");
        let field = SheetField::new(vec![sh], ValidRule::CellV1);
        let centre = Vec3::new(1.0, 0.6, 0.5);
        let (mut rays, mut hits) = (0usize, 0usize);
        let (mut restarts, mut bit_equal) = (0usize, 0usize);
        let _ = take_empty_face_refusals();
        let _ = take_bracket_accepts();
        let _ = take_reach_zero_refusals();
        let mut bundle = Vec::new();
        for dx in -1i32..=1 {
            for dy in -1i32..=1 {
                for dz in -1i32..=1 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let dir = Vec3::new(dx as f32, dy as f32, dz as f32).normalize();
                    for k in 0..4 {
                        let off = Vec3::new(0.13 * k as f32, -0.07 * k as f32, 0.05 * k as f32);
                        // from where the ray enters the level: outside it the walk steps by the band bound (3 coarse
                        // cells), which these fixture levels, with surface near their boundary, do not honour
                        let o0 = centre + off + dir * 2.5;
                        let Some(te) = level_entry(o0, -dir, &sc.sheet) else {
                            continue;
                        };
                        let o = o0 - dir * te;
                        bundle.push((o, -dir));
                        rays += 1;
                        let first = field.march_decided(o, -dir, 5.0).expect("decided");
                        match first {
                            MarchResult::Hit(_) => hits += 1,
                            MarchResult::Miss => {}
                            MarchResult::Undecided => panic!("{}: undecided", sc.name),
                        }
                        // start-t invariance: the same ray started 0.03, 0.07 and 0.11 further along (still before
                        // the first hit) gives the same hit, within dt + 4 ulp. Not bit-equal: the later origin is
                        // o + d t0 rounded to f32 (up to half an ulp off per coordinate), so the second march samples
                        // other f32 points and its steps fall elsewhere. Bound: each march places the root at the
                        // midpoint of a bracket at most 1 f32 ulp of t wide, or at the cell walk's root (bisected to
                        // below that); the origin rounding moves the crossing by at most 1 ulp along d (|d| = 1, a
                        // simple root); with t <= 1 here that is 4 f32::EPSILON in all (2 brackets + 2 roundings).
                        // dt (1e-4 H) is the stepped reference's resolution, the bound every march-against-reference
                        // comparison of these tests uses; the largest difference seen is printed.
                        if let MarchResult::Hit(h0) = first {
                            for t0 in [0.03f32, 0.07, 0.11] {
                                if t0 >= h0.t {
                                    continue;
                                }
                                let again = field
                                    .march_decided(o - dir * t0, -dir, 5.0 - t0)
                                    .expect("decided");
                                let MarchResult::Hit(h1) = again else {
                                    panic!("{}: hit {} from 0, {again:?} from {t0}", sc.name, h0.t);
                                };
                                let t1 = f64::from(t0) + f64::from(h1.t);
                                let tol = 1e-4 * f64::from(H) + 4.0 * f64::from(f32::EPSILON);
                                assert!(
                                    (t1 - f64::from(h0.t)).abs() <= tol,
                                    "{}: hit {} from 0, {t1} from {t0}",
                                    sc.name,
                                    h0.t
                                );
                                restarts += 1;
                                max_dev = max_dev.max((t1 - f64::from(h0.t)).abs());
                                bit_equal += usize::from(t1 == f64::from(h0.t));
                            }
                        }
                    }
                }
            }
        }
        // and through every empty box the scene's points fell in, along the 3 axes both ways (the rays the rule's cost
        // falls on: they cross the empty box's faces into the record leaves beside it)
        let (pts, _) = points(&sc, 0x5eed_0000);
        let mut through = 0usize;
        for (_, x, _, _) in pts.iter().filter(|q| q.3 & 1 == 0).take(16) {
            for dir in [Vec3::X, Vec3::Y, Vec3::Z, -Vec3::X, -Vec3::Y, -Vec3::Z] {
                let o = x.as_vec3() - dir * 1.5;
                rays += 1;
                through += 1;
                match field.march_decided(o, dir, 3.0).expect("decided") {
                    MarchResult::Hit(_) => hits += 1,
                    MarchResult::Miss => {}
                    MarchResult::Undecided => panic!("{}: undecided", sc.name),
                }
            }
        }
        // the oracle's two reference marches on the bundle, so their bisected accepts are counted too
        let mut ff = field.clone();
        ff.set_root_mode(RootMode::FixedFloor);
        for (o, d) in &bundle {
            let _ = ff.march_decided(*o, *d, 5.0).expect("decided");
            let _ = field.march_fixed_step(*o, *d, 5.0, 0.002);
        }
        let cost = take_record_march_cost();
        println!("record march cost {}: {cost:?}", sc.name);
        let refused = cost.empty_face_refusals;
        total += refused;
        let acc = cost.bracket_accepts;
        let rz = cost.reach_zero_refusals;
        fallback_skips += cost.fallback_record_skips;
        face_fallbacks += cost.fallback_face_crossings;
        face_fallback_accepts += cost.fallback_face_accepts;
        for (a, b) in paths.iter_mut().zip(acc) {
            *a += b;
        }
        reach_zero += rz;
        all_restarts += restarts;
        all_bit_equal += bit_equal;
        println!(
            "bisected accepts {}: fixed step {} floor sub {} walk fallback {} plain {}; reach-zero refusals {rz}",
            sc.name, acc[0], acc[1], acc[2], acc[3]
        );
        println!(
            "empty box face refusals {}: {refused} over {rays} rays ({through} through empty boxes, {hits} hits)",
            sc.name
        );
        assert!(hits > 0, "{}: the bundle hits nothing", sc.name);
        assert!(
            restarts > 0,
            "{}: no hit compared from a later start",
            sc.name
        );
        println!(
            "start invariance {}: {restarts} hits compared from later starts ({bit_equal} bit-equal)",
            sc.name
        );
    }
    println!("empty box face refusals: {total} over all scenes");
    println!(
        "bisected accepts over all scenes: fixed step {} floor sub {} walk fallback {} plain {}; reach-zero refusals {reach_zero}",
        paths[0], paths[1], paths[2], paths[3]
    );
    println!(
        "start invariance over all scenes: {all_restarts} compared, {all_bit_equal} bit-equal, largest difference {max_dev:e}"
    );
    assert!(all_restarts > 0, "start invariance compared nothing");
    // the walk fallback's skip of a record cell reads the side its f32 crossing point rounds to; across a record /
    // non-record face that is a coin flip, harmless only while the bracket accepts none of those crossings (the walk's
    // face rule has already decided that face). Pinned so a change that lets one through goes red here
    println!(
        "fallback brackets across a record / non-record face: {face_fallbacks}, accepted {face_fallback_accepts}"
    );
    assert!(
        face_fallbacks > 0,
        "no fallback bracket across a record / non-record face was judged"
    );
    assert_eq!(
        face_fallback_accepts, 0,
        "fallback brackets across a record / non-record face accepted"
    );
    // after the sign fix (g carries s's sign on a leaf face) no bracket stays inside one leaf of one sign
    assert_eq!(reach_zero, 0, "reach-zero refusals over the scenes");
    // the walk fallback is removed in record cells (contract: a clear walk means no accepted record root in its
    // span, the_cell_walk_clear_means_no_accepted_record_root_in_its_span), so it accepts nothing here; the march
    // still takes it there (counted as skipped)
    assert_eq!(paths[2], 0, "the walk fallback accepted in a record cell");
    assert!(
        fallback_skips > 0,
        "no clear walk with a g sign change in a record cell was met"
    );
    for (name, n) in [
        ("fixed step", paths[0]),
        ("floor sub", paths[1]),
        ("plain", paths[3]),
    ] {
        assert!(n > 0, "no bisected accept came through the {name} path");
    }
}

/// The record cells of a scene, found from a point by their level grid (finest level first, as the march looks them up).
struct RecordIndex {
    ps: PlaneSheet,
    /// Per record cell: its box and its decoded tree.
    trees: Vec<(DVec3, DVec3, Built)>,
    keys: Vec<(usize, usize, usize)>,
    grid: std::collections::HashMap<(usize, [i64; 3]), usize>,
    levels: Vec<(DVec3, f64)>,
}

impl RecordIndex {
    fn new(sc: &Scene) -> Self {
        let ps = PlaneSheet::from_file_sheet(
            &AsplFile::from_bytes(&sc.bytes)
                .unwrap_or_else(|e| panic!("{}", e.message()))
                .sheets[0],
            &sc.sheet,
        )
        .expect("attach");
        let keys = keys(&sc.stored);
        let boxes = sc.stored.cell_boxes(&sc.sheet).expect("boxes");
        let levels: Vec<(DVec3, f64)> = sc
            .sheet
            .levels
            .iter()
            .map(|l| (l.lo.as_dvec3(), f64::from(l.h)))
            .collect();
        let mut grid = std::collections::HashMap::new();
        for (k, ((li, _, _), (lo, _, _))) in keys.iter().zip(&boxes).enumerate() {
            let (llo, h) = levels[*li];
            let i = ((*lo - llo) / h).round();
            grid.insert((*li, [i.x as i64, i.y as i64, i.z as i64]), k);
        }
        assert_eq!(
            grid.len(),
            keys.len(),
            "{}: two record cells on one grid cell",
            sc.name
        );
        let trees = boxes
            .into_iter()
            .map(|(lo, hi, t)| (lo, hi, t.to_built(lo, hi)))
            .collect();
        Self {
            ps,
            trees,
            keys,
            grid,
            levels,
        }
    }

    /// Whether the record rule holds at `p`, read from the decoded record and not through the march's own acceptance:
    /// `|s| <= JUMP_S` and `d_b <= band(h)`, `h` the edge of the leaf's box.
    fn within_band(&self, p: DVec3) -> bool {
        for (li, (llo, h)) in self.levels.iter().enumerate() {
            let i = ((p - *llo) / *h).floor();
            let Some(&k) = self.grid.get(&(li, [i.x as i64, i.y as i64, i.z as i64])) else {
                continue;
            };
            let (mut lo, mut hi, ref tree) = self.trees[k];
            let mut node = tree;
            loop {
                match node {
                    Built::Split(kids) => {
                        let up = p.cmpge(0.5 * (lo + hi));
                        let c = usize::from(up.x) << 2 | usize::from(up.y) << 1 | usize::from(up.z);
                        (lo, hi) = child_box(lo, hi, c);
                        node = &kids[c];
                    }
                    Built::Record(r) => {
                        return r.s(p).abs() <= f64::from(JUMP_S)
                            && r.d_b(p) <= band((hi - lo).max_element());
                    }
                    _ => return false,
                }
            }
        }
        false
    }

    /// (s, in a record leaf, accepted) at `p`, when a record cell holds it.
    fn at(&self, p: DVec3) -> Option<(f64, bool, bool)> {
        for (li, (llo, h)) in self.levels.iter().enumerate() {
            let i = ((p - *llo) / *h).floor();
            if let Some(&k) = self.grid.get(&(li, [i.x as i64, i.y as i64, i.z as i64])) {
                let (l, b, c) = self.keys[k];
                let v = self.ps.value_at(l, b, c, p).expect("a stored cell answers");
                let acc = self
                    .ps
                    .accepts_at(l, b, c, p, f64::from(JUMP_S))
                    .expect("answers");
                return Some((v.s, v.leaf, acc));
            }
        }
        None
    }

    /// Every accepted root of the record `s` along `o + d t` for `t` in `[ta, tb]`, stepped by `dt` at the f32 points
    /// the march samples: a sign change between two record-leaf samples whose midpoint accepts (a sample
    /// in an empty box, or outside every record cell, breaks the chain).
    fn roots(&self, o: Vec3, d: Vec3, ta: f64, tb: f64, dt: f64) -> Vec<f64> {
        let at = |t: f64| (o + d * t as f32).as_dvec3();
        let mut out = Vec::new();
        let mut prev: Option<(f64, f64)> = None;
        let n = ((tb - ta) / dt).ceil() as usize;
        for i in 0..=n {
            let t = (ta + i as f64 * dt).min(tb);
            let cur = self.at(at(t)).filter(|v| v.1).map(|v| (t, v.0));
            if let (Some((tp, sp)), Some((_, sc))) = (prev, cur) {
                let tm = tp.midpoint(t);
                if (sp < 0.0) != (sc < 0.0) && self.at(at(tm)).is_some_and(|v| v.1 && v.2) {
                    out.push(tm);
                }
            }
            prev = cur;
        }
        out
    }
}

// the cell walk's contract: Clear means the record s has no accepted root in the span (a root it refused at an empty
// box's face is not one). Checked over spans of 0.05 along the rays of every scene against the stepped record roots:
// a root more than dt + 4 ulp inside a span the walk calls clear is a violation; a root within that of a span end is
// counted apart (the walk and the stepping round the end differently). The march's fallback after a clear walk (a
// bisection of g between the step's ends) relies on this contract being false somewhere; in record cells it is not.
#[test]
fn the_cell_walk_clear_means_no_accepted_record_root_in_its_span() {
    let dt = 1e-4;
    let tol = dt + 4.0 * f64::from(f32::EPSILON);
    let (mut spans, mut clear, mut root_spans, mut ref_roots, mut at_ends) = (0usize, 0, 0, 0, 0);
    let mut violations = Vec::new();
    // rays, and rays whose spans stop before the ray's level exit (must be 0)
    let (mut rays, mut cut_short) = (0usize, 0usize);
    // the two crossing directions of an empty box's face: leaving a leaf into the empty box (fold -135, refused, no
    // root) and leaving the empty box into a leaf (its mirror, refused, then the leaf's root): (spans, face-rule
    // refusals, spans with a refusal whose walk found a root)
    let mut by_scene: std::collections::BTreeMap<&str, (usize, usize, usize, usize)> = [
        ("fold-135", (0, 0, 0, 0)),
        ("fold-135_mirror", (0, 0, 0, 0)),
    ]
    .into_iter()
    .collect();
    let _ = take_record_march_cost();
    for sc in scenes().0 {
        let idx = RecordIndex::new(&sc);
        let mut sh = sc.sheet.clone();
        let file = AsplFile::from_bytes(&sc.bytes).unwrap_or_else(|e| panic!("{}", e.message()));
        attach_planes(&file, std::slice::from_mut(&mut sh), 0).expect("attach");
        let centre = Vec3::new(1.0, 0.6, 0.5);
        // the bundle of the sweep (from one centre, 26 directions), and on the two empty-box scenes also +-Z rays across
        // the empty box's face (x near 0, y over the leaf's root): (origin outside the level, direction, span phase)
        let mut bundle: Vec<(Vec3, Vec3, f64)> = Vec::new();
        for dx in -1i32..=1 {
            for dy in -1i32..=1 {
                for dz in -1i32..=1 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let dir = Vec3::new(dx as f32, dy as f32, dz as f32).normalize();
                    for k in 0..2 {
                        let off = Vec3::new(0.13 * k as f32, -0.07 * k as f32, 0.05 * k as f32);
                        bundle.push((centre + off + dir * 2.5, -dir, 0.0));
                    }
                }
            }
        }
        if sc.name.starts_with("fold-135") {
            for x in [-0.005f32, -0.000_5, 0.005] {
                // around y = -0.6835, where fold -135's empty box lies under the leaf's cell face (its record cells
                // are empty only there, measured; at y = -0.701 and -0.704 the cell below is a leaf)
                for j in 0..9 {
                    let y = -0.6835 + 0.001 * (j - 4) as f32;
                    for d in [Vec3::Z, -Vec3::Z] {
                        // span starts staggered by 0.005 so some span starts between the leaf's root and the face
                        for phase in 0..10 {
                            bundle.push((
                                Vec3::new(x, y, 0.0) - d * 2.5,
                                d,
                                0.005 * f64::from(phase),
                            ));
                        }
                    }
                }
            }
        }
        for (o0, d, phase) in bundle {
            let Some((te, tx)) = level_span(o0, d, &sc.sheet) else {
                continue;
            };
            let o = o0 + d * te;
            // the ray runs to its level exit (a fixed length cut the -Z rays above the fold's face off before it)
            let exit = f64::from(tx - te);
            let tend = exit;
            let roots = idx.roots(o, d, 0.0, tend, dt);
            ref_roots += roots.len();
            rays += 1;
            let mut covered = 0.0f64;
            for j in 0.. {
                // the first span [0, phase], then spans of 0.05 from the phase, up to the exit
                let ta = if j == 0 {
                    0.0
                } else {
                    phase + f64::from(j - 1) * 0.05
                };
                if ta >= tend {
                    break;
                }
                let tb = if j == 0 { phase } else { (ta + 0.05).min(tend) };
                if tb <= ta {
                    continue;
                }
                covered = covered.max(tb);
                spans += 1;
                let w = sh.walk_first_root_hook(o, d, ta as f32, tb as f32, ValidRule::CellV1);
                let cost = take_record_march_cost();
                let refused = cost.walk_face_refusals;
                if let Some(e) = by_scene.get_mut(sc.name.as_str()) {
                    e.0 += 1;
                    e.1 += refused;
                    e.2 += usize::from(refused > 0 && matches!(w, Some(Some(_))));
                    e.3 += cost.empty_face_refusals;
                }
                match w {
                    Some(None) => {
                        clear += 1;
                        for &r in roots.iter().filter(|&&r| r >= ta && r <= tb) {
                            if r > ta + tol && r < tb - tol {
                                violations.push((sc.name.clone(), o, d, ta, tb, r));
                            } else {
                                at_ends += 1;
                            }
                        }
                    }
                    Some(Some(_)) => root_spans += 1,
                    None => panic!("{}: walk exhausted", sc.name),
                }
            }
            // against the exit itself, not `tend`: a shortened `tend` must show here
            if covered < exit {
                cut_short += 1;
            }
        }
    }
    println!(
        "cell walk contract: {spans} spans, {clear} clear, {root_spans} with a root, {ref_roots} stepped record roots, \
         {at_ends} within tol of a clear span's end, {} violations {:?}",
        violations.len(),
        violations.iter().take(4).collect::<Vec<_>>()
    );
    assert!(
        spans > 0 && clear > 0 && root_spans > 0 && ref_roots > 0,
        "the contract compared nothing"
    );
    println!(
        "cell walk contract by crossing direction (spans, walk face-rule refusals, those then a root, all empty-box \
         refusals): leaf -> empty box {:?}, empty box -> leaf {:?}",
        by_scene["fold-135"], by_scene["fold-135_mirror"]
    );
    println!("cell walk sweep rays: {rays}, ending before their level exit {cut_short}");
    assert!(rays > 0, "the sweep cast no ray");
    assert_eq!(
        cut_short, 0,
        "sweep rays whose spans stop before the level exit"
    );
    // leaving a leaf into the empty box, the sweep's spans start far above the face: the cell's exact search
    // (cellroot.rs, exact_cell_root) brackets the face crossing and refuses it before the walk's own face rule is reached
    // (measured: on the -Z ray at y = -0.6835, all 600 span starts from face - 0.06 to face - 0.0001 answer clear with
    // one empty-box refusal and no walk face-rule refusal); the walk's face rule in this direction is reached from an
    // origin just above the face (a_walk_from_the_leaf_into_the_empty_box_refuses_the_face)
    assert!(
        by_scene["fold-135"].3 > 0,
        "no empty-box refusal leaving a leaf into the empty box"
    );
    assert!(
        by_scene["fold-135_mirror"].1 > 0 && by_scene["fold-135_mirror"].2 > 0,
        "no face-rule refusal leaving the empty box into a leaf with the leaf's root found"
    );
    assert!(
        violations.is_empty(),
        "the walk called {} spans clear past a record root",
        violations.len()
    );
}

// The first root at a face between two record cells: each record holds its zero within position_bound of the
// surface, so on the two sides of a face the zeros may sit a few 1e-5 apart, the nearer cell's just before the face
// and the farther cell's just past it. The march returns the first root along the ray, the nearer cell's, from every
// start: a ray along a cell axis through such a face (the nearer cell's s changes sign between the start and the
// face, the farther cell's s at the face has the start's sign) must hit at or before the face, on a zero of the nearer
// cell's record. Judged over the record/record faces of the scenes: on 5 lines across each face the nearer cell's zero
// on the face is bisected, and up to 2 points a few 1e-6 from it where the two zeros lie on either side of the face
// are taken, both directions, 3 starts in the nearer cell; the count judged is asserted non-zero
#[test]
fn the_first_root_at_a_record_record_face_is_the_nearer_cells() {
    use alice_sdf::sheet_field::plane_cell::position_bound;
    use alice_sdf::sheet_field::plane_march::EvalSource;
    let (mut judged, mut excluded) = (0usize, 0usize);
    let mut max_dev = 0.0f64;
    let mut fails = Vec::new();
    for sc in scenes().0 {
        let mut sh = sc.sheet.clone();
        let file = AsplFile::from_bytes(&sc.bytes).unwrap_or_else(|e| panic!("{}", e.message()));
        attach_planes(&file, std::slice::from_mut(&mut sh), 0).expect("attach");
        let probe = sh.clone();
        let records = RecordIndex::new(&sc);
        let field = SheetField::new(vec![sh], ValidRule::CellV1);
        let lv = &probe.levels[0];
        let h = lv.h;
        let pb = position_bound(f64::from(h)) as f32;
        let n = [
            lv.nb[0] as i32 * BRICK as i32,
            lv.nb[1] as i32 * BRICK as i32,
            lv.nb[2] as i32 * BRICK as i32,
        ];
        let rec = |p: Vec3| {
            let v = probe.sample(p, ValidRule::CellV1);
            (v.source == EvalSource::Record).then_some(v.s)
        };
        let mut scene_judged = 0usize;
        for ax in 0..3usize {
            let (u, v) = ((ax + 1) % 3, (ax + 2) % 3);
            let mut e = Vec3::ZERO;
            e[ax] = 1.0;
            for i in 0..n[0] {
                for j in 0..n[1] {
                    for k in 0..n[2] {
                        let c = [i, j, k];
                        if c[ax] + 1 >= n[ax] {
                            continue;
                        }
                        let mut face = lv.lo + Vec3::new(i as f32, j as f32, k as f32) * h;
                        face[ax] += h;
                        let mut mid = face;
                        mid[u] += 0.5 * h;
                        mid[v] += 0.5 * h;
                        if rec(mid - e * 1e-5).is_none() || rec(mid + e * 1e-5).is_none() {
                            continue;
                        }
                        for sgn in [1.0f32, -1.0] {
                            let d = e * sgn;
                            let near = |q: Vec3| rec(q - d * 1e-5);
                            let far = |q: Vec3| rec(q + d * 1e-5);
                            for a in 0..5 {
                                let at = |w: f32| {
                                    let mut q = face;
                                    q[u] += (a as f32 + 0.5) / 5.0 * h;
                                    q[v] += w * h;
                                    q
                                };
                                let mut w0 = 0.0f32;
                                let Some(mut s0) = near(at(w0)) else { continue };
                                for m in 1..=64 {
                                    let w1 = m as f32 / 64.0;
                                    let Some(s1) = near(at(w1)) else { break };
                                    if (s1 < 0.0) != (s0 < 0.0) {
                                        let (mut l, mut r) = (w0, w1);
                                        for _ in 0..40 {
                                            let mm = f32::midpoint(l, r);
                                            match near(at(mm)) {
                                                Some(sm) if (sm < 0.0) == (s0 < 0.0) => l = mm,
                                                Some(_) => r = mm,
                                                None => break,
                                            }
                                        }
                                        let mut taken = 0usize;
                                        for k in -40i32..=40 {
                                            // up to 2 points per zero crossing of the line (the judging cost)
                                            if taken == 2 {
                                                break;
                                            }
                                            let mut q = at(l);
                                            q[v] += k as f32 * 2e-6;
                                            let (Some(s_near), Some(s_far)) = (near(q), far(q))
                                            else {
                                                continue;
                                            };
                                            if s_near.abs() > 2.0 * pb || s_far.abs() > 2.0 * pb {
                                                continue;
                                            }
                                            let mut any = false;
                                            for back in [0.35f32, 0.6, 0.85] {
                                                let o = q - d * (back * h);
                                                let Some(s_start) = rec(o) else { continue };
                                                if (s_start < 0.0) == (s_near < 0.0)
                                                    || (s_far < 0.0) != (s_start < 0.0)
                                                {
                                                    continue;
                                                }
                                                let t_face = back * h;
                                                // the nearer cell's first zero on the ray: the first sign change of
                                                // its own s over 256 steps to 1e-5 before the face, bisected in f64
                                                let s_at = |t: f64| rec(o + d * t as f32);
                                                let t_end = f64::from(t_face) - 1e-5;
                                                // the span's end read the way the scan reads it (from o): its sign
                                                // must differ from the start's, else the zero lies in the last 1e-5
                                                // before the face (read from q it may round to the other sign)
                                                if s_at(t_end)
                                                    .is_none_or(|s| (s < 0.0) == (s_start < 0.0))
                                                {
                                                    continue;
                                                }
                                                let mut zero = None;
                                                let mut ta = 0.0f64;
                                                let mut sa = f64::from(s_start);
                                                for m in 1..=256 {
                                                    let tb = t_end * f64::from(m) / 256.0;
                                                    let Some(sb) = s_at(tb) else { break };
                                                    let sb = f64::from(sb);
                                                    if (sb < 0.0) != (sa < 0.0) {
                                                        let (mut l, mut r, mut sl) = (ta, tb, sa);
                                                        for _ in 0..60 {
                                                            let mm = l.midpoint(r);
                                                            let Some(sm) = s_at(mm) else { break };
                                                            if (f64::from(sm) < 0.0) == (sl < 0.0) {
                                                                l = mm;
                                                                sl = f64::from(sm);
                                                            } else {
                                                                r = mm;
                                                            }
                                                        }
                                                        zero = Some(l.midpoint(r));
                                                        break;
                                                    }
                                                    ta = tb;
                                                    sa = sb;
                                                }
                                                let Some(t_z) = zero else {
                                                    fails.push(format!(
                                                        "{} q {q} d {d} back {back}: no zero of the nearer cell found",
                                                        sc.name
                                                    ));
                                                    continue;
                                                };
                                                // that zero is a crossing only where the record rule holds at its own
                                                // point; past the rim's band the march rightly refuses it, and the
                                                // case is not judged (the rule is read from the decoded record, so a
                                                // march that refuses too much fails here)
                                                let z = (o + d * t_z as f32).as_dvec3();
                                                if !records.within_band(z) {
                                                    excluded += 1;
                                                    continue;
                                                }
                                                any = true;
                                                judged += 1;
                                                scene_judged += 1;
                                                // the march's root and this zero are both bisected to well below an
                                                // f32 ulp of t; each is then read at f32 points o + d t, whose
                                                // coordinates round by half an ulp of |p|: 4 ulp of t + |o| bounds the
                                                // two roundings on each side
                                                let tol = 4.0
                                                    * f64::from(f32::EPSILON)
                                                    * (f64::from(t_face)
                                                        + f64::from(o.abs().max_element()));
                                                match field.march_decided(o, d, 2.0 * h).expect("decided") {
                                                    MarchResult::Hit(hit) => {
                                                        let dev = f64::from(hit.t) - t_z;
                                                        max_dev = max_dev.max(dev.abs());
                                                        if dev.abs() > tol {
                                                            fails.push(format!(
                                                                "{} q {q} d {d} back {back}: hit t {} zero t {t_z} (off {dev:e}, tol {tol:e}) face t {t_face}{}",
                                                                sc.name,
                                                                hit.t,
                                                                if hit.t > t_face { " past the face" } else { "" }
                                                            ));
                                                        }
                                                    }
                                                    other => fails.push(format!(
                                                        "{} q {q} d {d} back {back}: {other:?}, zero t {t_z}",
                                                        sc.name
                                                    )),
                                                }
                                            }
                                            taken += usize::from(any);
                                        }
                                    }
                                    w0 = w1;
                                    s0 = s1;
                                }
                            }
                        }
                    }
                }
            }
        }
        println!(
            "record/record first root {}: judged {scene_judged}",
            sc.name
        );
    }
    println!(
        "record/record first root: judged {judged}, wrong {}, excluded (zero past the rim) {excluded}, largest |hit - zero| {max_dev:e}",
        fails.len()
    );
    assert!(
        judged > 0,
        "no record/record face with a zero on both sides was judged"
    );
    assert!(
        fails.is_empty(),
        "the march returned a root past the face (the farther cell's) or no root: {} of {judged}\n{}",
        fails.len(),
        fails.iter().take(12).cloned().collect::<Vec<_>>().join("\n")
    );
}
