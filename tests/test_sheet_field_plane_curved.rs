//! Plane records on curved surfaces: the record cover of `kink_build::record_cells` (an s cell wherever the trilinear
//! `s` may put its zero farther than `position_bound(h)` from a face crossing the cell) against the ASKC kink cover at
//! a fixed `eps = 0.01`.
//!
//! On a curved patch the trilinear `s` of a cell of size `h` departs from each face plane by about `κh²/8` (`κ` the
//! curvature), so with the bound `position_bound(h)` (about `4e-4` at `h = 0.3`) far more cells are flagged than at
//! `0.01`, and each flagged cell needs a record whose planes certify a curved patch (at most `MAX_PLANES` planes within
//! the margin), or it splits toward `D_MAX`. The scenes are cylinder and sphere patches (with their rim) over radii
//! that span `κh²/8` from below `position_bound(h)` to above `0.01`; per scene and per cover the test counts the
//! flagged cells, the records by plane count, the splits, the deepest split, the error leaves, the record bytes and the
//! build time. The gate: every error leaf on either cover is the named refusal of an apex (a record holds at most
//! `MAX_PLANES` planes, so 4 or more faces meeting at a mesh vertex have none) at or within one leaf edge of a mesh
//! vertex, no error for any other reason, every ASKC s cell also an S1 s cell, cells built on both.

// the build time is measured with the wall clock (reported only, never compared)
#![allow(clippy::disallowed_methods)]

use std::time::Instant;

use alice_sdf::sheet_field::build::{level_from_fn, sheet};
use alice_sdf::sheet_field::kink::KinkSheet;
use alice_sdf::sheet_field::kink_build::{record_s_cell_boxes, s_cell_boxes, SheetGeom};
use alice_sdf::sheet_field::plane_cell::{
    build_cell_counted, child_box, position_bound, Built, Face, RimSeg, D_MAX, MAX_PLANES,
};
use alice_sdf::sheet_field::plane_file::sheet_faces;
use glam::{DVec3, Vec3};

fn dsin(x: f64) -> f64 {
    f64::from(alice_det_math::sin_cos(x as f32).0)
}

fn dcos(x: f64) -> f64 {
    f64::from(alice_det_math::sin_cos(x as f32).1)
}

type Mesh = (Vec<DVec3>, Vec<[u32; 3]>, Vec<[u32; 2]>);

const H: f32 = 0.3;
/// The ASKC kink cover's tolerance the records' own cover is compared with.
const EPS_ASKC: f64 = 0.01;
/// The patches' triangle edge (well below `h`, so a cell holds many facets of the curve).
const STEP: f64 = 0.04;

/// A grid of `nu x nv` quads over `f(u, v)` (u, v in 0..=1), two triangles each, with the grid's boundary as the rim.
fn grid(nu: u32, nv: u32, f: &dyn Fn(f64, f64) -> DVec3) -> Mesh {
    let mut v = Vec::new();
    for i in 0..=nu {
        for j in 0..=nv {
            v.push(f(
                f64::from(i) / f64::from(nu),
                f64::from(j) / f64::from(nv),
            ));
        }
    }
    let id = |i: u32, j: u32| i * (nv + 1) + j;
    let mut fs = Vec::new();
    for i in 0..nu {
        for j in 0..nv {
            fs.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            fs.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    let mut rim = Vec::new();
    for i in 0..nu {
        rim.push([id(i, 0), id(i + 1, 0)]);
        rim.push([id(i, nv), id(i + 1, nv)]);
    }
    for j in 0..nv {
        rim.push([id(0, j), id(0, j + 1)]);
        rim.push([id(nu, j), id(nu, j + 1)]);
    }
    (v, fs, rim)
}

fn steps(len: f64) -> u32 {
    (len / STEP).ceil().max(2.0) as u32
}

/// A patch of the cylinder of radius `r` about the x axis (x from 0 to `len`), its arc at most `2 half` long and at
/// most 0.9 of a half circle, lowest along y = 1.4, z = 0.4.
fn cylinder(r: f64, len: f64, half: f64) -> Mesh {
    let half = (half / r).min(0.45 * std::f64::consts::PI);
    grid(steps(len), steps(2.0 * half * r), &|u, v| {
        let th = (2.0 * v - 1.0) * half;
        DVec3::new(len * u, 1.4 + r * dsin(th), 0.4 + r * (1.0 - dcos(th)))
    })
}

/// A patch of the sphere of radius `r` over the square |x - 1.5|, |y - 1.4| <= a (a = min(`half`, 0.6 r)), lowest at
/// (1.5, 1.4, 0.4).
fn sphere(r: f64, half: f64) -> Mesh {
    let a = (0.6 * r).min(half);
    let n = steps(2.0 * a);
    grid(n, n, &|u, v| {
        let (x, y) = ((2.0 * u - 1.0) * a, (2.0 * v - 1.0) * a);
        DVec3::new(1.5 + x, 1.4 + y, 0.4 + r - (r * r - x * x - y * y).sqrt())
    })
}

#[derive(Default, Debug)]
struct Tally {
    cells: usize,
    records: usize,
    by_planes: [usize; 4],
    splits: usize,
    deepest: u32,
    errors: usize,
    bytes: usize,
    error_leaves: Vec<ErrorLeaf>,
}

/// One error leaf: its box and the builder's reason.
#[derive(Clone, Debug)]
struct ErrorLeaf {
    lo: DVec3,
    hi: DVec3,
    reason: String,
}

impl ErrorLeaf {
    /// The distance from the box to the nearest mesh vertex, in leaf edges (0: the box holds one).
    fn vertex_distance(&self, verts: &[DVec3]) -> f64 {
        verts
            .iter()
            .map(|v| (*v - v.clamp(self.lo, self.hi)).length())
            .fold(f64::INFINITY, f64::min)
            / (self.hi - self.lo).max_element()
    }

    /// Whether this is the one refusal a smooth mesh may leave: "apex: k planes" with k over `MAX_PLANES`, at or
    /// within one leaf edge of a mesh vertex.
    fn is_apex_at_a_vertex(&self, verts: &[DVec3]) -> bool {
        let planes = self
            .reason
            .strip_prefix("apex: ")
            .and_then(|r| r.strip_suffix(" planes"))
            .and_then(|k| k.parse::<usize>().ok());
        planes.is_some_and(|k| k > MAX_PLANES) && self.vertex_distance(verts) <= 1.0
    }
}

impl Tally {
    fn walk(&mut self, b: &Built, lo: DVec3, hi: DVec3, depth: u32) {
        match b {
            Built::Empty => {}
            Built::Record(r) => {
                self.records += 1;
                self.by_planes[r.planes.len()] += 1;
                self.deepest = self.deepest.max(depth);
                // the census's bytes: 5 per plane (surface and rim), 1 combine byte, 1 per surface plane with rim planes
                let rim_combines = (0..r.planes.len())
                    .filter(|&i| r.rim_combine_of(i).is_some())
                    .count();
                self.bytes += 1 + 5 * (r.planes.len() + r.rims.len()) + rim_combines;
            }
            Built::Split(c) => {
                self.splits += 1;
                self.bytes += 1;
                for (k, x) in c.iter().enumerate() {
                    let (clo, chi) = child_box(lo, hi, k);
                    self.walk(x, clo, chi, depth + 1);
                }
            }
            Built::Error(e) => {
                self.errors += 1;
                self.deepest = self.deepest.max(depth);
                self.error_leaves.push(ErrorLeaf {
                    lo,
                    hi,
                    reason: e.clone(),
                });
            }
        }
    }
}

/// Build a record in every box (the faces and rim segments meeting it, as the ASPL writer gathers them).
fn build_boxes(boxes: &[(DVec3, f64)], faces: &[Face], segs: &[RimSeg]) -> (Tally, f64) {
    let t0 = Instant::now();
    let mut t = Tally::default();
    for &(lo, size) in boxes {
        let hi = lo + DVec3::splat(size);
        let near: Vec<Face> = faces
            .iter()
            .filter(|f| {
                let mn = f.v[0].min(f.v[1]).min(f.v[2]);
                let mx = f.v[0].max(f.v[1]).max(f.v[2]);
                mn.cmple(hi).all() && mx.cmpge(lo).all()
            })
            .copied()
            .collect();
        let rs: Vec<RimSeg> = segs
            .iter()
            .filter(|r| r.a.min(r.b).cmple(hi).all() && r.a.max(r.b).cmpge(lo).all())
            .copied()
            .collect();
        t.cells += 1;
        t.walk(
            &build_cell_counted(&near, &rs, lo, hi, 0, D_MAX).0,
            lo,
            hi,
            0,
        );
    }
    (t, t0.elapsed().as_secs_f64())
}

/// The boxes of a cover as exact keys (lower corner and size bits): both covers come from one level index, so a cell
/// both flag has the same key in each.
type BoxKeys = std::collections::BTreeSet<([u64; 3], u64)>;

fn box_keys(boxes: &[(DVec3, f64)]) -> BoxKeys {
    boxes
        .iter()
        .map(|(lo, h)| {
            (
                [lo.x.to_bits(), lo.y.to_bits(), lo.z.to_bits()],
                h.to_bits(),
            )
        })
        .collect()
}

/// One scene measured under both covers: (surface cells, the S1 tally and boxes, the ASKC tally and boxes); the build
/// times are printed.
fn measure(kind: &str, r: f64, mesh: &Mesh) -> (usize, (Tally, BoxKeys), (Tally, BoxKeys)) {
    let pb = position_bound(f64::from(H));
    let (v, f, rim) = mesh;
    let geom = SheetGeom {
        verts: v,
        faces: f,
        rim,
        slab: 2.0 * f64::from(H),
        uv: None,
        nrm: None,
    };
    let ks = KinkSheet::from_geom(&geom);
    let tris: Vec<u32> = (0..f.len() as u32).collect();
    let segs: Vec<u32> = (0..rim.len() as u32).collect();
    let lv = level_from_fn(
        Vec3::new(-1.013, -1.021, -1.007),
        H,
        [3, 2, 2],
        |_c, _e| true,
        |q| {
            let (s, db, _) = ks.eval_all(q.as_dvec3(), &tris, &segs).expect("faces");
            vec![s as f32, db as f32]
        },
    )
    .expect("level");
    let sh = sheet(vec![lv]).expect("sheet");
    let (faces, rsegs) = sheet_faces(&geom).expect("faces");
    // every surface cell (no tolerance is negative), the records' cover and the ASKC cover
    let surface = s_cell_boxes(&geom, &sh, -1.0).len();
    let (b1, b0) = (
        record_s_cell_boxes(&geom, &sh),
        s_cell_boxes(&geom, &sh, EPS_ASKC),
    );
    let (t1, dt1) = build_boxes(&b1, &faces, &rsegs);
    let (t0, dt0) = build_boxes(&b0, &faces, &rsegs);
    let kh = f64::from(H) * f64::from(H) / r / 8.0;
    println!(
        "curved {kind} R {r} (kh^2/8 {kh:.2e}, pb {pb:.2e}): surface cells {surface}; \
         S1 cells {} records {} by planes {:?} splits {} deepest {} errors {} bytes {} {:.2}s; \
         eps {EPS_ASKC} cells {} records {} by planes {:?} splits {} deepest {} errors {} bytes {} {:.2}s",
        t1.cells, t1.records, &t1.by_planes[1..], t1.splits, t1.deepest, t1.errors, t1.bytes, dt1,
        t0.cells, t0.records, &t0.by_planes[1..], t0.splits, t0.deepest, t0.errors, t0.bytes, dt0,
    );
    for e in t1.error_leaves.iter().chain(&t0.error_leaves) {
        println!(
            "  error leaf ({kind} R {r}): {}, nearest mesh vertex {:.3} leaf edges away",
            e.reason,
            e.vertex_distance(v)
        );
    }
    (surface, (t1, box_keys(&b1)), (t0, box_keys(&b0)))
}

/// The sweep: per scene, every error leaf is an apex refusal at a mesh vertex, S1 covers every cell the ASKC cover does
/// (the sets, not only the counts), S1 flags cells the ASKC cover leaves out where only S1 can (R >= 20, below), and
/// cells are built.
fn sweep(scenes: &[(&str, f64, Mesh)]) {
    let mut other = Vec::new();
    let mut compared = [0usize; 2];
    let mut rows = Vec::new();
    for (kind, r, mesh) in scenes {
        let (surface, (t1, k1), (t0, k0)) = measure(kind, *r, mesh);
        // the records' bound pb(h) is below eps, so every ASKC s cell is an S1 s cell: the ASKC set is a subset
        let missing = k0.difference(&k1).count();
        assert_eq!(
            missing,
            0,
            "{kind} R {r}: {missing} of the {} eps {EPS_ASKC} s cells are not S1 s cells",
            k0.len()
        );
        assert_eq!(
            (k1.len(), k0.len()),
            (t1.cells, t0.cells),
            "{kind} R {r}: boxes vs cells built"
        );
        // at R 20 a cell's deviation from its plane, kh^2/8 = h^2/(8R) = 5.6e-4, is above pb(h) = 4.09e-4 and below
        // eps: S1 flags cells the ASKC cover does not (a cover built at eps in place of pb(h) gives equal sets: red)
        if *r >= 20.0 {
            assert!(
                k1.len() > k0.len(),
                "{kind} R {r}: S1 flags {} cells, eps {EPS_ASKC} {} (S1 must flag more)",
                k1.len(),
                k0.len()
            );
        }
        for e in t1.error_leaves.iter().chain(&t0.error_leaves) {
            if !e.is_apex_at_a_vertex(&mesh.0) {
                other.push(format!("{kind} R {r}: {}", e.reason));
            }
        }
        compared[0] += t1.cells;
        compared[1] += t0.cells;
        rows.push((kind.to_string(), *r, surface, t1.cells, t0.cells));
    }
    println!("curved cover (kind, R, surface cells, S1 cells, eps {EPS_ASKC} cells): {rows:?}");
    assert!(
        compared[0] > 0 && compared[1] > 0,
        "no cell built on a cover: {compared:?}"
    );
    assert!(
        other.is_empty(),
        "{} error leaves are not apex refusals at a mesh vertex: {other:?}",
        other.len()
    );
}

// the rule of the sweep refuses every other error: another reason at a vertex, an apex no record limit explains, and an
// apex refusal away from every vertex
#[test]
fn only_an_apex_refusal_at_a_mesh_vertex_is_allowed() {
    let verts = [DVec3::new(0.5, 0.5, 0.5)];
    let leaf = |x: f64, reason: &str| ErrorLeaf {
        lo: DVec3::new(x, 0.0, 0.0),
        hi: DVec3::new(x + 1.0, 1.0, 1.0),
        reason: reason.to_string(),
    };
    for (x, reason, allowed) in [
        (0.0, "apex: 4 planes", true),
        (1.25, "apex: 5 planes", true),
        (1.75, "apex: 4 planes", false),
        (0.0, "apex: 3 planes", false),
        (0.0, "apex", false),
        (0.0, "coverage: a facet is outside its plane's part", false),
        (0.0, "extra zero set: plane 0", false),
    ] {
        assert_eq!(
            leaf(x, reason).is_apex_at_a_vertex(&verts),
            allowed,
            "{reason} at x {x}"
        );
    }
}

// short patches (a 1.2 long cylinder, caps at most 0.6 wide) at three radii: kh^2/8 above eps, between pb(h) and
// eps, and just above pb(h) (where only S1 flags the cells)
#[test]
fn records_on_curved_patches_against_the_askc_cover() {
    let mut scenes = Vec::new();
    for r in [0.5f64, 2.0, 20.0] {
        scenes.push(("cylinder", r, cylinder(r, 1.2, 0.6)));
        scenes.push(("sphere", r, sphere(r, 0.3)));
    }
    sweep(&scenes);
}

// the full sweep (3 long cylinders and caps up to 1.8 wide at six radii, about 12 minutes in release); its last
// result is recorded with the plane record design.
#[test]
#[ignore = "measurement: the full curved sweep, about 12 minutes in release (run with --ignored --nocapture)"]
fn records_on_curved_patches_full_sweep() {
    let mut scenes = Vec::new();
    for r in [0.5f64, 1.0, 2.0, 5.0, 20.0] {
        scenes.push(("cylinder", r, cylinder(r, 3.0, 0.9)));
        scenes.push(("sphere", r, sphere(r, 0.9)));
    }
    scenes.push(("cylinder", 0.2, cylinder(0.2, 3.0, 0.9)));
    sweep(&scenes);
}

// a sphere cap narrower than one cell (R 0.2 at h 0.3, kh about 1.5): apex refusals at its mesh vertices only
#[test]
fn a_cap_narrower_than_a_cell_leaves_only_apex_refusals() {
    sweep(&[("sphere", 0.2, sphere(0.2, 0.9))]);
}
