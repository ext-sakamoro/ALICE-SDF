//! Arc bend: the child is unchanged behind a start point, follows an arc of set length, and is
//! straight again beyond it.
//!
//! Every expected value is a closed form in f64 written here from the definition of the shape. No
//! helper of the node is called.
//!
//! | # | Shape or rule | Expected |
//! |---|---|---|
//! | O1 | tube on the line through the start | torus piece and two straight cylinders |
//! | O2 | tube beside that line | the same with the major radius changed by the offset |
//! | O3 | box inside the arc | ring sector: two arcs, two radial faces, two flat faces |
//! | O4 | value against the closed-form distance, also round the arc's centre | never larger |
//! | O5 | value inside the shape's reach | the distance itself on the outer side and deep in the straight parts, `q D / (1 + κ D)` on the inner side |
//! | O6 | pairs of points across every seam | the value changes at most by their distance |
//! | O7 | angle 0, also stored and read by every path | the child, bit for bit |
//! | O8 | behind the start | the child, bit for bit |
//! | O9 | interval of a box | contains the surface it crosses, width bounded |
//! | O10 | each shader language | O1 to O3 again, points at and beyond a quarter turn |
//!
//! O1 to O3 run through every path of [`PATHS`]. A path that ran and compared nothing fails.
//!
//! # Tolerances
//!
//! With `u = 2^-24`, points and parts within `P` of the origin, arc length `L`, curvature `κ`:
//!
//! - the frame coordinates cost at most `10uP`, the coordinate across the bend `u(6P + 5κP²)` more,
//!   the child `6uP` and the value law `6uP`. A child turned and moved into place costs `16uP`
//!   more. [`Case::t1`] is the sum, `uP(44 + 5κP)`, for a shape that does not depend on the
//!   position along the bend
//! - that position is known to `u(13P/q + 5L)`, and the value multiplies its error by `q`:
//!   [`Case::t2`] adds `u(13P + 5L)`
//! - a shader's own arc tangent, division and square root add `40uL + 8uP` ([`Case::t_shader`]).
//!   This assumes that the compiler neither reorders nor fuses the arithmetic, so on a GPU the
//!   comparison is a measurement on the device that ran it
//!
//! Author: Moroya Sakamoto
#![allow(
    clippy::disallowed_methods,
    reason = "test code: the platform libm and fused mul_add serve as independent references"
)]

#[path = "common/field_shaders.rs"]
mod field_shaders;
#[cfg(feature = "gpu")]
#[path = "common/gpu_batches.rs"]
mod gpu_batches;

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use alice_sdf::compiled::{CompileError, CompiledSdf};
use alice_sdf::eval::{eval, eval_gradient, eval_material, eval_rest_point, eval_scaled};
use alice_sdf::interval::{eval_interval, eval_lipschitz, Vec3Interval};
use alice_sdf::optimize::optimize;
use alice_sdf::transforms::{ArcBend, ArcBendError};
use alice_sdf::types::Aabb;
use alice_sdf::SdfNode;
use field_shaders::{Job, Run};
use glam::{DMat3, DVec3, Quat, Vec3};

/// Half the spacing of f32 at 1
const U: f64 = 1.0 / 16_777_216.0;

/// Points further than this from the start are not used
const REACH: f64 = 4.0;

/// Every path the bend is to support. `check_path` has one arm per name
const PATHS: [&str; 13] = [
    "eval",
    "optimized",
    "scaled",
    "material",
    "rest point",
    "gradient",
    "interval",
    "glsl",
    "glsl scaled",
    "hlsl",
    "blinkscript",
    "wgsl",
    "msl",
];

// === Points ===

/// Deterministic numbers in [0, 1)
struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn within(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    /// A direction, uniform on the sphere
    fn direction(&mut self) -> DVec3 {
        let z = self.within(-1.0, 1.0);
        let a = self.within(0.0, TAU);
        let r = (1.0 - z * z).sqrt();
        DVec3::new(r * a.cos(), r * a.sin(), z)
    }
}

// === The bend, written from its definition ===

/// A bend in a frame. Rest coordinates are `s` along the child, `n` towards the centre, `z` across
struct Case {
    name: String,
    start: Vec3,
    along: Vec3,
    toward: Vec3,
    length: f32,
    angle: f32,
    /// the frame as columns: along, towards, across
    frame: DMat3,
}

impl Case {
    fn new(name: &str, start: Vec3, turn: Quat, length: f32, angle: f32) -> Self {
        let (along, toward) = (turn * Vec3::X, turn * Vec3::Y);
        let u = along.as_dvec3().normalize();
        let e = toward.as_dvec3();
        let e = (e - u * e.dot(u)).normalize();
        Self {
            name: format!("{name}, angle {angle}"),
            start,
            along,
            toward,
            length,
            angle,
            frame: DMat3::from_cols(u, e, u.cross(e)),
        }
    }

    fn bend(&self) -> ArcBend {
        ArcBend::new(self.start, self.along, self.toward, self.length, self.angle)
            .unwrap_or_else(|e| panic!("{}: {e}", self.name))
    }

    fn len(&self) -> f64 {
        f64::from(self.length)
    }

    fn turn(&self) -> f64 {
        f64::from(self.angle)
    }

    fn curvature(&self) -> f64 {
        self.turn() / self.len()
    }

    fn radius(&self) -> f64 {
        self.len() / self.turn()
    }

    /// The unit of the shapes: the radius, at most 1
    fn size(&self) -> f64 {
        self.radius().min(1.0)
    }

    /// Frame coordinates to the world
    fn world(&self, local: DVec3) -> DVec3 {
        self.start.as_dvec3() + self.frame * local
    }

    /// World to frame coordinates
    fn local(&self, p: Vec3) -> DVec3 {
        self.frame.transpose() * (p.as_dvec3() - self.start.as_dvec3())
    }

    /// The angle turned by at rest position `s`
    fn angle_at(&self, s: f64) -> f64 {
        s.clamp(0.0, self.len()) * self.curvature()
    }

    /// Where the rest point `(s, n, z)` is drawn, in frame coordinates
    fn drawn(&self, s: f64, n: f64, z: f64) -> DVec3 {
        let (sin, cos) = self.angle_at(s).sin_cos();
        let r = self.radius();
        let beyond = s - s.clamp(0.0, self.len());
        // 1 - cos as 2 sin²(φ/2): r is 1000 at the smallest angle
        let half = (self.angle_at(s) / 2.0).sin();
        DVec3::new(
            (r - n) * sin + beyond * cos,
            r * 2.0 * half * half + n * cos + beyond * sin,
            z,
        )
    }

    /// The largest coordinate in use
    fn extent(&self) -> f64 {
        REACH + self.start.as_dvec3().length()
    }

    fn t1_at(&self, extent: f64) -> f64 {
        U * extent * (44.0 + 5.0 * self.curvature() * extent)
    }

    fn t1(&self) -> f64 {
        self.t1_at(self.extent())
    }

    fn t2(&self) -> f64 {
        self.t1() + U * (13.0 * self.extent() + 5.0 * self.len())
    }

    fn t_shader(&self) -> f64 {
        self.t2() + U * (40.0 * self.len() + 8.0 * self.extent())
    }

    /// `node`, built with x along the child, y towards the centre and z across, put in the frame
    fn place(&self, node: SdfNode, at: DVec3, axes: DMat3) -> SdfNode {
        let turn = glam::DQuat::from_mat3(&(self.frame * axes)).as_quat();
        let to = self.world(at).as_vec3();
        node.rotate(turn).translate(to.x, to.y, to.z)
    }
}

/// Two frames, angles from almost none to almost a half turn. At angle 2 and length 1 a quarter
/// turn is reached at the f32 height 0.5 exactly
fn cases() -> Vec<Case> {
    let turned = Quat::from_euler(glam::EulerRot::XYZ, 0.7, -1.1, 0.4);
    let mut out = Vec::new();
    for angle in [1e-3, 0.4, std::f32::consts::FRAC_PI_2, 2.0, 3.1] {
        out.push(Case::new("plain", Vec3::ZERO, Quat::IDENTITY, 1.0, angle));
    }
    for angle in [0.4, 2.2] {
        let start = Vec3::new(0.3, -0.2, 0.4);
        out.push(Case::new("turned", start, turned, 0.7, angle));
    }
    out
}

// === The shapes and their closed forms ===

#[derive(Clone, Copy)]
enum Shape {
    /// An endless tube parallel to the child's line, `n0` towards the centre
    Tube { n0: f64, rho: f64 },
    /// A box inside the arc, `[lo, hi]` in s and n, `half` across
    Block { s: [f64; 2], n: [f64; 2], half: f64 },
}

/// Distance to a segment, all in a plane
fn to_segment(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy);
    let t = t.clamp(0.0, 1.0);
    (p[0] - a[0] - t * dx).hypot(p[1] - a[1] - t * dy)
}

impl Shape {
    /// The child, placed in the case's frame
    fn child(self, case: &Case) -> SdfNode {
        match self {
            Self::Tube { n0, rho } => {
                // the primitive runs along its y: its x is n, its y is s, its z is -z
                let axes = DMat3::from_cols(DVec3::Y, DVec3::X, DVec3::NEG_Z);
                let tube = SdfNode::infinite_cylinder(rho as f32);
                case.place(tube, DVec3::new(0.0, n0, 0.0), axes)
            }
            Self::Block { s, n, half } => {
                let size = [s[1] - s[0], n[1] - n[0], 2.0 * half];
                let block = SdfNode::box3d(size[0] as f32, size[1] as f32, size[2] as f32);
                let at = DVec3::new(s[0].midpoint(s[1]), n[0].midpoint(n[1]), 0.0);
                case.place(block, at, DMat3::IDENTITY)
            }
        }
    }

    /// The rest point `(s, n, z)` in the primitive's own coordinates
    fn own(self, rest: DVec3) -> DVec3 {
        match self {
            Self::Tube { n0, .. } => DVec3::new(rest.y - n0, rest.x, -rest.z),
            Self::Block { s, n, .. } => DVec3::new(
                rest.x - s[0].midpoint(s[1]),
                rest.y - n[0].midpoint(n[1]),
                rest.z,
            ),
        }
    }

    /// The child's own distance at a rest point
    fn rest_distance(self, rest: DVec3) -> f64 {
        match self {
            Self::Tube { n0, rho } => (rest.y - n0).hypot(rest.z) - rho,
            Self::Block { s, n, half } => {
                let own = self.own(rest).abs();
                let q = own - DVec3::new((s[1] - s[0]) / 2.0, (n[1] - n[0]) / 2.0, half);
                q.max(DVec3::ZERO).length() + q.max_element().min(0.0)
            }
        }
    }

    /// Signed distance to the bent shape at frame coordinates `p`. Material beyond the centre has no
    /// place in the bent shape, so a block that reaches past it ends there
    fn distance(self, case: &Case, p: DVec3) -> f64 {
        let (r, turn) = (case.radius(), case.turn());
        // polar coordinates round the centre, 0 at the start of the arc
        let polar = p.x.atan2(r - p.y);
        let from_centre = p.x.hypot(p.y - r);
        match self {
            Self::Tube { n0, rho } => {
                let behind = p.x.max(0.0).hypot(p.y - n0);
                let (sin, cos) = turn.sin_cos();
                let end = case.drawn(case.len(), n0, 0.0);
                let (dx, dy) = (p.x - end.x, p.y - end.y);
                let beyond = (dx * cos + dy * sin).min(0.0).hypot(dy * cos - dx * sin);
                let mut in_plane = behind.min(beyond);
                if (0.0..=turn).contains(&polar) {
                    in_plane = in_plane.min((from_centre - (r - n0)).abs());
                }
                in_plane.hypot(p.z) - rho
            }
            Self::Block { s, n, half } => {
                let (inner, outer) = ((r - n[1]).max(0.0), r - n[0]);
                let (first, last) = (case.angle_at(s[0]), case.angle_at(s[1]));
                let within = (first..=last).contains(&polar);
                let q = [p.x, p.y - r];
                let mut edge = f64::INFINITY;
                for a in [first, last] {
                    let at = |k: f64| [k * a.sin(), -k * a.cos()];
                    edge = edge.min(to_segment(q, at(inner), at(outer)));
                }
                if within {
                    edge = edge.min((from_centre - outer).abs());
                    edge = edge.min((from_centre - inner).abs());
                }
                let inside = within && (inner..=outer).contains(&from_centre);
                let flat = if inside { -edge } else { edge };
                let across = p.z.abs() - half;
                flat.max(0.0).hypot(across.max(0.0)) + flat.max(across).min(0.0)
            }
        }
    }
}

/// O1, O2 on both sides of the line, O3
fn shapes(case: &Case) -> [(&'static str, Shape); 4] {
    let k = case.size();
    let l = case.len();
    [
        (
            "O1 tube",
            Shape::Tube {
                n0: 0.0,
                rho: 0.3 * k,
            },
        ),
        (
            "O2 tube, inner side",
            Shape::Tube {
                n0: 0.4 * k,
                rho: 0.3 * k,
            },
        ),
        (
            "O2 tube, outer side",
            Shape::Tube {
                n0: -0.5 * k,
                rho: 0.3 * k,
            },
        ),
        (
            "O3 block",
            Shape::Block {
                s: [0.2 * l, 0.8 * l],
                n: [-0.4 * k, 0.5 * k],
                half: 0.3 * k,
            },
        ),
    ]
}

/// Blocks round the arc's centre: two past it, one just short of it, one that ends inside the arc.
/// The second one past it is nearer to one end: with a block in the middle of the arc, both rest
/// points of a point behind the start and beyond the end give the same value
fn centre_blocks(case: &Case) -> [(&'static str, Shape); 4] {
    let (r, l, k) = (case.radius(), case.len(), case.size());
    let block = |s: [f64; 2], n: [f64; 2]| Shape::Block {
        s: [s[0] * l, s[1] * l],
        n,
        half: 0.3 * k,
    };
    [
        (
            "past the centre",
            block([0.2, 0.8], [r - 1.2 * k, r + 0.3 * k]),
        ),
        (
            "past the centre, nearer to the start",
            block([0.1, 0.4], [r - 1.2 * k, r + 0.3 * k]),
        ),
        (
            "short of the centre",
            block([0.2, 0.8], [r - 0.8 * k, r - 0.03 * k]),
        ),
        (
            "ends inside the arc",
            block([0.35, 0.6], [-0.4 * k, 0.5 * k]),
        ),
    ]
}

/// A point on or beside the surface of a bent shape
struct Sample {
    rest: DVec3,
    /// the outward normal of the bent surface, frame coordinates
    normal: DVec3,
    /// -1 inside, 0 on the surface, 1 outside
    side: f64,
    p: Vec3,
}

impl Case {
    fn piece(&self, s: f64) -> usize {
        usize::from(s >= 0.0) + usize::from(s >= self.len())
    }

    /// Points on the surface, and a fiftieth of the size to either side of it, of a shape
    fn samples(&self, shape: Shape, count: usize, reach: f64, rng: &mut Rng) -> Vec<Sample> {
        let off = 0.02 * self.size();
        let quarter = FRAC_PI_2 / self.curvature();
        let mut out = Vec::new();
        for i in 0..count {
            let side = [0.0, 1.0, -1.0][i % 3];
            // the outward normal in rest coordinates; it keeps its components when drawn
            let (mut rest, normal) = match shape {
                Shape::Tube { n0, rho } => {
                    let a = rng.within(0.0, TAU);
                    let normal = DVec3::new(0.0, a.cos(), a.sin());
                    let s = rng.within(-1.5, 1.5 + self.len());
                    (DVec3::new(s, n0, 0.0) + normal * rho, normal)
                }
                Shape::Block { s, n, half } => {
                    // clear of the edges, where the normal is not defined
                    let mut in_face = |lo: f64, hi: f64| {
                        let gap = 0.1 * (hi - lo);
                        rng.within(lo + gap, hi - gap)
                    };
                    let mut at = DVec3::new(
                        in_face(s[0], s[1]),
                        in_face(n[0], n[1]),
                        in_face(-half, half),
                    );
                    let (axis, high) = (i / 3 % 3, i / 9 % 2);
                    at[axis] = [[s[0], s[1]], [n[0], n[1]], [-half, half]][axis][high];
                    let mut normal = DVec3::ZERO;
                    normal[axis] = [-1.0, 1.0][high];
                    (at, normal)
                }
            };
            // some points exactly a quarter turn on, where 1 - κy is 0
            if i % 7 == 0 && normal.x == 0.0 && quarter < 0.79 * self.len() {
                rest.x = quarter;
            }
            rest += normal * (side * off);
            let (sin, cos) = self.angle_at(rest.x).sin_cos();
            let turned = DVec3::new(
                normal.x * cos - normal.y * sin,
                normal.x * sin + normal.y * cos,
                normal.z,
            );
            let local = self.drawn(rest.x, rest.y, rest.z);
            if local.length() <= reach {
                out.push(Sample {
                    rest,
                    normal: turned,
                    side,
                    p: self.world(local).as_vec3(),
                });
            }
        }
        out
    }
}

/// What failed, with the first few cases, and how many comparisons were made
#[derive(Default)]
struct Tally {
    compared: usize,
    failed: usize,
    first: Vec<String>,
}

impl Tally {
    fn check(&mut self, ok: bool, what: impl FnOnce() -> String) {
        self.compared += 1;
        if !ok {
            self.failed += 1;
            if self.first.len() < 6 {
                self.first.push(what());
            }
        }
    }

    #[track_caller]
    fn finish(self, name: &str, least: usize) {
        println!("{name}: {} compared, {} failed", self.compared, self.failed);
        assert!(
            self.failed == 0,
            "{name}: {} of {} failed, first\n{}",
            self.failed,
            self.compared,
            self.first.join("\n")
        );
        assert!(
            self.compared >= least,
            "{name}: only {} compared, at least {least} expected",
            self.compared
        );
    }
}

// === O1 to O3 through every path ===

/// The bent trees of all cases and shapes, their samples as jobs, and what each job came from
struct Batch {
    cases: Vec<Case>,
    /// (case, name, shape) per tree
    of: Vec<(usize, &'static str, Shape)>,
    trees: Vec<SdfNode>,
    jobs: Vec<Job>,
    samples: Vec<Sample>,
}

fn batch(count: usize) -> Batch {
    let cases = cases();
    let mut rng = Rng(0x0a7c_be4d);
    let mut b = Batch {
        cases: Vec::new(),
        of: Vec::new(),
        trees: Vec::new(),
        jobs: Vec::new(),
        samples: Vec::new(),
    };
    for (c, case) in cases.iter().enumerate() {
        for (name, shape) in shapes(case) {
            let tree = b.trees.len();
            b.of.push((c, name, shape));
            b.trees
                .push(shape.child(case).arc_bend_cut_at_centre(case.bend()));
            for s in case.samples(shape, count, REACH, &mut rng) {
                b.jobs.push((tree, s.p));
                b.samples.push(s);
            }
        }
    }
    b.cases = cases;
    b
}

/// Compares the values of one path with the closed forms. Points of every oracle, and of a tube all
/// three pieces, have to be there
fn check_values(path: &str, b: &Batch, values: &[f32], tolerance: impl Fn(&Case, Shape) -> f64) {
    assert_eq!(values.len(), b.jobs.len(), "{path}: one value per point");
    let mut tally = Tally::default();
    let mut pieces = vec![[0usize; 3]; b.trees.len()];
    for ((job, sample), value) in b.jobs.iter().zip(&b.samples).zip(values) {
        let (c, name, shape) = b.of[job.0];
        let case = &b.cases[c];
        let v = f64::from(*value);
        let d = shape.distance(case, case.local(sample.p));
        let t = tolerance(case, shape);
        // not above the distance, and on the right side of the surface
        let ok = v.abs() <= d.abs() + t && (sample.side == 0.0 || v * sample.side > 0.0);
        tally.check(ok, || {
            let at = sample.rest;
            format!(
                "{}, {name}, rest {at}: {v:e}, distance {d:e} ± {t:.1e}",
                case.name
            )
        });
        pieces[job.0][case.piece(sample.rest.x)] += 1;
    }
    for ((c, name, shape), count) in b.of.iter().zip(&pieces) {
        let covered = match shape {
            Shape::Tube { .. } => count.iter().all(|n| *n > 0),
            Shape::Block { .. } => count[1] > 0,
        };
        assert!(covered, "{path}: {}, {name}: {count:?}", b.cases[*c].name);
    }
    tally.finish(path, 1000);
}

fn position_tolerance(case: &Case, shape: Shape) -> f64 {
    match shape {
        Shape::Tube { .. } => case.t1(),
        Shape::Block { .. } => case.t2(),
    }
}

#[allow(dead_code, reason = "used only with a shader feature")]
fn check_shader(path: &str, b: &Batch, run: Run) {
    match run {
        Run::Values(v) => check_values(path, b, &v, |case, _| case.t_shader()),
        Run::Skipped(why) => println!("{path}: NOT RUN, {why}"),
    }
}

/// The value times the scale is the child's distance at the rest point
fn check_scale(path: &str, b: &Batch, pairs: &[(f32, f32)], tolerance: impl Fn(&Case) -> f64) {
    let mut tally = Tally::default();
    for ((job, sample), (v, scale)) in b.jobs.iter().zip(&b.samples).zip(pairs) {
        let (c, name, shape) = b.of[job.0];
        let case = &b.cases[c];
        let f = shape.rest_distance(sample.rest).abs();
        let got = f64::from(v.abs()) * f64::from(*scale);
        // the rest position's error is the drawn one's divided by q
        let q = 1.0 - case.curvature() * sample.rest.y.max(0.0);
        let t = tolerance(case) / q + 8.0 * U * f;
        tally.check((got - f).abs() <= t, || {
            format!(
                "{}, {name}, rest {}: |{v:e}| x {scale} = {got:e}, child {f:e} ± {t:.1e}",
                case.name, sample.rest
            )
        });
    }
    tally.finish(&format!("{path}, value x scale"), 1000);
}

fn check_material() {
    let mut rng = Rng(0x3a7e);
    let mut tally = Tally::default();
    let mut found = [[0usize; 3]; 2];
    for case in cases() {
        let (l, w) = (case.len(), 0.25 * case.size());
        let part = |s: [f64; 2]| Shape::Block {
            s,
            n: [-w, w],
            half: w,
        };
        let parts = [[-1.5, 0.45 * l], [0.55 * l, 1.5 + l]];
        let node = part(parts[0])
            .child(&case)
            .with_material(1)
            .union(part(parts[1]).child(&case).with_material(2))
            .arc_bend_cut_at_centre(case.bend());
        for i in 0..400 {
            let which = i % 2;
            let s = rng.within(parts[which][0], parts[which][1]);
            let (n, z) = (rng.within(-w, w), rng.within(-w, w));
            let p = case.world(case.drawn(s, n, z)).as_vec3();
            let got = eval_material(&node, p);
            found[which][case.piece(s)] += 1;
            tally.check(got == which as u32 + 1, || {
                format!("{}, s {s:.3} n {n:.3}: material {got}", case.name)
            });
        }
    }
    // the first part has the straight piece behind the start, the second the one beyond the arc
    assert!(found[0][0] > 0 && found[0][1] > 0, "{found:?}");
    assert!(found[1][1] > 0 && found[1][2] > 0, "{found:?}");
    tally.finish("material", 1000);
}

fn check_rest_point(b: &Batch) {
    let mut tally = Tally::default();
    for (job, sample) in b.jobs.iter().zip(&b.samples) {
        let (c, name, _) = b.of[job.0];
        let case = &b.cases[c];
        let got = eval_rest_point(&b.trees[job.0], sample.p);
        // in the node's frame: the translate and rotate that place the part are mapped back through
        let want = case.world(sample.rest);
        let q = (1.0 - case.curvature() * sample.rest.y).min(1.0);
        let t = case.t1() + U * (13.0 * case.extent() / q + 5.0 * case.len());
        let ok = got.is_some_and(|g| (g.as_dvec3() - want).length() <= t);
        tally.check(ok, || {
            format!("{}, {name}: {got:?}, expected {want} ± {t:.1e}", case.name)
        });
    }
    tally.finish("rest point", 1000);
}

fn check_gradient() {
    // the step of the numerical gradient. An error T of the values turns the direction by at most
    // √3 T / (step · |gradient|), and |gradient| is at least q on the surface
    const STEP: f64 = 1e-4;
    let mut rng = Rng(0x96ad);
    let mut tally = Tally::default();
    for case in cases() {
        for (name, shape) in shapes(&case) {
            let node = shape.child(&case).arc_bend_cut_at_centre(case.bend());
            for sample in case.samples(shape, 600, 1.0, &mut rng) {
                let q = (1.0 - case.curvature() * sample.rest.y).min(1.0);
                if sample.side != 0.0 || q < 0.5 {
                    continue;
                }
                let extent = 1.0 + case.start.as_dvec3().length();
                let value = case.t1_at(extent) + U * (13.0 * extent + 5.0 * case.len());
                let sine = 3f64.sqrt() * value / (STEP * q);
                assert!(sine < 0.6, "{}: no usable bound, {sine}", case.name);
                let g = eval_gradient(&node, sample.p).as_dvec3();
                let along = g.normalize_or_zero().dot(case.frame * sample.normal);
                // 1e-3: the surface curves within a step
                let least = (1.0 - sine * sine).sqrt() - 1e-3;
                tally.check(along >= least, || {
                    format!(
                        "{}, {name}, rest {}: cosine {along:.4}, least {least:.4}",
                        case.name, sample.rest
                    )
                });
            }
        }
    }
    tally.finish("gradient", 1000);
}

/// O9
fn check_interval(b: &Batch) {
    const HALF: f32 = 0.01;
    let mut tally = Tally::default();
    for (job, sample) in b.jobs.iter().zip(&b.samples) {
        if sample.side != 0.0 {
            continue;
        }
        let (c, name, shape) = b.of[job.0];
        let case = &b.cases[c];
        let t = position_tolerance(case, shape);
        let (lo, hi) = (sample.p - Vec3::splat(HALF), sample.p + Vec3::splat(HALF));
        let got = eval_interval(&b.trees[job.0], Vec3Interval::from_bounds(lo, hi));
        let (a, z) = (f64::from(got.lo), f64::from(got.hi));
        // the surface goes through the box; a field of slope 1 spans at most the diagonal round it
        let width = 2.0 * 3f64.sqrt() * f64::from(HALF);
        let crosses = a <= t && z >= -t;
        let tight = z - a <= width * (1.0 + 1e-3) + 4.0 * t;
        let corners = [lo, hi, sample.p].into_iter().all(|p| {
            let v = eval(&b.trees[job.0], p);
            got.lo <= v && v <= got.hi
        });
        tally.check(crosses && tight && corners, || {
            format!(
                "{}, {name}, rest {}: [{a:e}, {z:e}]",
                case.name, sample.rest
            )
        });
    }
    tally.finish("interval", 1000);
}

/// One path of [`PATHS`], by name
fn check_path(path: &str) {
    let b = batch(300);
    match path {
        "eval" => {
            let values: Vec<f32> = b.jobs.iter().map(|j| eval(&b.trees[j.0], j.1)).collect();
            check_values(path, &b, &values, position_tolerance);
        }
        "optimized" => {
            let trees: Vec<SdfNode> = b.trees.iter().map(optimize).collect();
            let values: Vec<f32> = b.jobs.iter().map(|j| eval(&trees[j.0], j.1)).collect();
            check_values(path, &b, &values, position_tolerance);
        }
        "scaled" => {
            let pairs: Vec<(f32, f32)> = b
                .jobs
                .iter()
                .map(|j| eval_scaled(&b.trees[j.0], j.1))
                .collect();
            for (j, (v, _)) in b.jobs.iter().zip(&pairs) {
                assert_eq!(v.to_bits(), eval(&b.trees[j.0], j.1).to_bits(), "{}", j.1);
            }
            let values: Vec<f32> = pairs.iter().map(|p| p.0).collect();
            check_values(path, &b, &values, position_tolerance);
            check_scale(path, &b, &pairs, Case::t2);
        }
        "material" => check_material(),
        "rest point" => check_rest_point(&b),
        "gradient" => check_gradient(),
        "interval" => check_interval(&b),
        #[cfg(feature = "glsl")]
        "glsl" => check_shader(path, &b, field_shaders::glsl("arc_glsl", &b.trees, &b.jobs)),
        #[cfg(feature = "glsl")]
        "glsl scaled" => match field_shaders::glsl_scaled("arc_scaled", &b.trees, &b.jobs) {
            Run::Values(v) => {
                let pairs: Vec<(f32, f32)> =
                    v.as_chunks::<2>().0.iter().map(|&[v, s]| (v, s)).collect();
                let values: Vec<f32> = pairs.iter().map(|p| p.0).collect();
                check_values(path, &b, &values, |case, _| case.t_shader());
                check_scale(path, &b, &pairs, Case::t_shader);
            }
            Run::Skipped(why) => println!("{path}: NOT RUN, {why}"),
        },
        #[cfg(feature = "hlsl")]
        "hlsl" => check_shader(path, &b, field_shaders::hlsl("arc_hlsl", &b.trees, &b.jobs)),
        #[cfg(feature = "blinkscript")]
        "blinkscript" => {
            let run = field_shaders::blinkscript("arc_blink", &b.trees, &b.jobs);
            check_shader(path, &b, run);
        }
        #[cfg(feature = "gpu")]
        "wgsl" => check_shader(path, &b, field_shaders::wgsl(&b.trees, &b.jobs)),
        #[cfg(all(feature = "msl", target_os = "macos"))]
        "msl" => check_shader(path, &b, field_shaders::msl(&b.trees, &b.jobs)),
        other => {
            assert!(PATHS.contains(&other), "{other} is not a path");
            println!("{other}: NOT RUN, its feature is off or it needs another system");
        }
    }
}

/// One test per path, and the list they are made from is [`PATHS`]
macro_rules! path_tests {
    ($($test:ident => $path:literal),+ $(,)?) => {
        $(
            #[test]
            fn $test() {
                check_path($path);
            }
        )+

        #[test]
        fn every_path_has_a_test() {
            assert_eq!([$($path),+], PATHS);
        }
    };
}

path_tests! {
    shapes_through_eval => "eval",
    shapes_through_optimized => "optimized",
    shapes_through_scaled => "scaled",
    shapes_through_material => "material",
    shapes_through_rest_point => "rest point",
    shapes_through_gradient => "gradient",
    shapes_through_interval => "interval",
    shapes_through_glsl => "glsl",
    shapes_through_glsl_scaled => "glsl scaled",
    shapes_through_hlsl => "hlsl",
    shapes_through_blinkscript => "blinkscript",
    shapes_through_wgsl => "wgsl",
    shapes_through_msl => "msl",
}

// === O4 to O6: the value law ===

/// O4: a point is never further from the surface than its value says, near the arc's centre too
#[test]
fn the_value_is_at_most_the_distance() {
    let mut rng = Rng(0x04);
    let mut tally = Tally::default();
    let mut away = 0;
    for case in cases() {
        let t = case.t2();
        let centre = DVec3::new(0.0, case.radius(), 0.0);
        let near_centre = centre.length() + 1.0 <= REACH;
        for (name, shape) in shapes(&case).into_iter().chain(centre_blocks(&case)) {
            // a block round a far centre is outside the range the tolerance is for
            if !near_centre && name.contains("the centre") {
                continue;
            }
            let node = shape.child(&case).arc_bend_cut_at_centre(case.bend());
            for i in 0..3000 {
                let local = if i % 2 == 0 || !near_centre {
                    rng.direction() * (REACH * rng.unit().cbrt())
                } else {
                    centre + rng.direction() * (case.size() * rng.unit())
                };
                if local.length() > REACH {
                    continue;
                }
                let p = case.world(local).as_vec3();
                let q = case.local(p);
                let d = shape.distance(&case, q);
                let v = f64::from(eval(&node, p));
                tally.check(v.abs() <= d.abs() + t, || {
                    format!("{}, {name}, {q}: {v:e}, distance {d:e}", case.name)
                });
                // not trivially: away from the surface and the centre line the value is not 0
                let from_centre = q.x.hypot(q.y - case.radius());
                if d.abs() > 0.01 && from_centre > 0.01 {
                    away += 1;
                    tally.check(v * d > 0.0, || {
                        format!(
                            "{}, {name}, {q}: {v:e} where the distance is {d:e}",
                            case.name
                        )
                    });
                }
            }
        }
    }
    assert!(away > 10_000, "{away}");
    tally.finish("O4", 30_000);
}

/// O5: the value itself on O1, whose child's distance and bent distance are the same number where
/// the nearest piece is the point's own
#[test]
fn the_value_is_the_distance_where_nothing_is_stretched() {
    let mut rng = Rng(0x05);
    let mut tally = Tally::default();
    let mut zones = [0usize; 4];
    for case in cases() {
        let (k, l, kappa) = (case.size(), case.len(), case.curvature());
        let shape = shapes(&case)[0].1;
        let node = shape.child(&case).arc_bend_cut_at_centre(case.bend());
        let end = case.drawn(l, 0.0, 0.0);
        let (sin, cos) = case.turn().sin_cos();
        for _ in 0..4000 {
            let s = rng.within(-2.0, 2.0 + l);
            let n = rng.within(-2.0 * k, 0.9 * k);
            let z = rng.within(-k, k);
            let local = case.drawn(s, n, z);
            if local.length() > REACH {
                continue;
            }
            let p = case.world(local).as_vec3();
            let q = case.local(p);
            // behind the start and beyond the end at once: two rest points, not compared here
            let beyond = (q.x - end.x) * cos + (q.y - end.y) * sin;
            if q.x <= 0.0 && beyond >= 0.0 {
                continue;
            }
            let d = shape.distance(&case, q);
            let (zone, want) = if s <= 0.0 || s >= l {
                let depth = if s <= 0.0 { -s } else { s - l };
                if d.abs() > depth {
                    continue;
                }
                (if s <= 0.0 { 0 } else { 3 }, d)
            } else if n > 0.0 {
                (1, d * (1.0 - kappa * n) / (1.0 + kappa * d.abs()))
            } else {
                if d.abs() > -n {
                    continue;
                }
                (2, d)
            };
            zones[zone] += 1;
            let v = f64::from(eval(&node, p));
            tally.check((v - want).abs() <= case.t1(), || {
                format!(
                    "{}, zone {zone}, rest ({s:.3}, {n:.3}, {z:.3}): {v:e}, expected {want:e}",
                    case.name
                )
            });
        }
    }
    println!("O5 zones: behind, inner, outer, beyond {zones:?}");
    assert!(zones.iter().all(|n| *n > 500), "{zones:?}");
    tally.finish("O5", 4000);
}

/// O6: the value changes at most by the distance between two points, across every seam
#[test]
fn the_value_has_slope_at_most_one_across_every_seam() {
    let mut rng = Rng(0x06);
    let mut tally = Tally::default();
    for case in cases().into_iter().filter(|c| c.radius() + 1.0 <= REACH) {
        let (r, turn, t) = (case.radius(), case.turn(), case.t2());
        // directions from the centre: both ends of the arc, the lines level with the centre behind
        // it, the line where the nearer rest point changes, and the lines square to the ends
        let rays = [
            0.0,
            turn,
            PI,
            PI + turn,
            PI + turn / 2.0,
            -FRAC_PI_2,
            turn + FRAC_PI_2,
        ];
        for (name, shape) in shapes(&case).into_iter().chain(centre_blocks(&case)) {
            let node = shape.child(&case).arc_bend_cut_at_centre(case.bend());
            for i in 0..2800 {
                let from = |a: f64, k: f64, z: f64| DVec3::new(k * a.sin(), r - k * a.cos(), z);
                let step = 0.05 * case.size() * rng.unit().powi(3);
                let z = rng.within(-0.5, 0.5) * case.size();
                let (a, b) = if i % 8 < 7 {
                    let k = rng.within(0.0, REACH - r);
                    let side = DVec3::new(rays[i % 8].cos(), rays[i % 8].sin(), 0.0);
                    let at = from(rays[i % 8], k, z);
                    (at - side * step, at + side * step)
                } else {
                    // the circle as far from the centre as the start is, and through the centre
                    let a = rng.within(0.0, TAU);
                    let k = if i % 16 == 7 { r } else { 0.0 };
                    (from(a, k - step, z), from(a, k + step, z))
                };
                let (a, b) = (case.world(a).as_vec3(), case.world(b).as_vec3());
                let gap = (a.as_dvec3() - b.as_dvec3()).length();
                let change = f64::from(eval(&node, a)) - f64::from(eval(&node, b));
                tally.check(change.abs() <= gap + 2.0 * t, || {
                    format!("{}, {name}, {a} to {b}: {change:e} over {gap:e}", case.name)
                });
            }
        }
    }
    tally.finish("O6", 30_000);
}

// === O7, O8: the child itself ===

fn stored(node: &SdfNode) -> String {
    serde_json::to_string(node).expect("write")
}

/// `node`'s stored text with the number of `field` replaced
fn with_field(node: &SdfNode, field: &str, value: serde_json::Value) -> String {
    let mut tree: serde_json::Value = serde_json::from_str(&stored(node)).expect("read");
    let bend = &mut tree["ArcBend"]["bend"];
    assert!(bend.get(field).is_some(), "no {field} in {bend}");
    bend[field] = value;
    tree.to_string()
}

/// O7: built, built with -0 and loaded from a file
#[test]
fn angle_zero_is_the_child_bit_for_bit() {
    let mut rng = Rng(0x07);
    let mut compared = 0;
    for case in cases() {
        for (_, shape) in shapes(&case) {
            let child = shape.child(&case);
            let bent = child.clone().arc_bend_cut_at_centre(case.bend());
            let zero = |angle: f32| {
                let bend = ArcBend::new(case.start, case.along, case.toward, case.length, angle)
                    .expect("angle 0 is allowed");
                child.clone().arc_bend_cut_at_centre(bend)
            };
            let text = with_field(&bent, "angle", serde_json::json!(0.0));
            let loaded: SdfNode = serde_json::from_str(&text).expect("angle 0 loads");
            for node in [zero(0.0), zero(-0.0), loaded] {
                assert_eq!(
                    eval_lipschitz(&node).to_bits(),
                    eval_lipschitz(&child).to_bits()
                );
                for _ in 0..60 {
                    let p = (rng.direction() * rng.within(0.0, REACH)).as_vec3();
                    assert_eq!(eval(&node, p).to_bits(), eval(&child, p).to_bits(), "{p}");
                    let (a, b) = (eval_scaled(&node, p), eval_scaled(&child, p));
                    assert_eq!(
                        (a.0.to_bits(), a.1.to_bits()),
                        (b.0.to_bits(), b.1.to_bits())
                    );
                    assert_eq!(eval_rest_point(&node, p), eval_rest_point(&child, p), "{p}");
                    compared += 1;
                }
            }
        }
    }
    assert!(compared > 1000, "{compared}");
}

/// O8: behind the start by more than the child's distance
#[test]
fn behind_the_start_is_the_child_bit_for_bit() {
    let mut rng = Rng(0x08);
    let mut compared = 0;
    for case in cases() {
        let end = case.drawn(case.len(), 0.0, 0.0);
        let (sin, cos) = case.turn().sin_cos();
        for (name, shape) in shapes(&case) {
            let child = shape.child(&case);
            let node = child.clone().arc_bend_cut_at_centre(case.bend());
            for _ in 0..1000 {
                let local = rng.direction() * rng.within(0.0, REACH);
                let p = case.world(local).as_vec3();
                let q = case.local(p);
                let beyond = (q.x - end.x) * cos + (q.y - end.y) * sin;
                let want = eval(&child, p);
                let deep = f64::from(want.abs()) <= -q.x - case.t1();
                // one rest point only, and not behind the centre
                if !deep || beyond >= -case.t1() || q.y >= case.radius() - case.t1() {
                    continue;
                }
                assert_eq!(
                    eval(&node, p).to_bits(),
                    want.to_bits(),
                    "{}, {name}",
                    case.name
                );
                compared += 1;
            }
        }
    }
    assert!(compared > 1000, "{compared}");
}

// === The centre line and far points ===

/// Beside the centre line the value is small and the child is far away: the scale says so, and a
/// hit test that uses it takes the surface and not the line. On the line itself the value is 0 and
/// no finite scale can help
#[test]
fn the_centre_line_is_not_a_hit_and_the_surface_is() {
    const EPSILON: f64 = 1e-3;
    let mut rng = Rng(0x55);
    let (mut line, mut surface) = (Tally::default(), Tally::default());
    let mut small = 0;
    for case in cases().into_iter().filter(|c| c.radius() + 1.0 <= REACH) {
        for (name, shape) in shapes(&case) {
            let node = shape.child(&case).arc_bend_cut_at_centre(case.bend());
            let hit = |p: Vec3| {
                let (v, scale) = eval_scaled(&node, p);
                (f64::from(v.abs()) * f64::from(scale) < EPSILON, v, scale)
            };
            for _ in 0..300 {
                let a = rng.within(0.0, TAU);
                let k = rng.within(0.1, 0.9) * EPSILON;
                let z = rng.within(-0.2, 0.2) * case.size();
                let at = DVec3::new(k * a.sin(), case.radius() - k * a.cos(), z);
                let (taken, v, scale) = hit(case.world(at).as_vec3());
                small += usize::from(f64::from(v.abs()) < EPSILON);
                line.check(!taken && v > 0.0, || {
                    format!(
                        "{}, {name}, {k:e} from the line: {v:e} x {scale}",
                        case.name
                    )
                });
            }
            for sample in case.samples(shape, 300, REACH, &mut rng) {
                if sample.side == 0.0 {
                    let (taken, v, scale) = hit(sample.p);
                    surface.check(taken, || {
                        format!("{}, {name}, {}: {v:e} x {scale}", case.name, sample.rest)
                    });
                }
            }
        }
    }
    // angle 2, length 1: the centre is at the f32 height 0.5 exactly
    let case = Case::new("plain", Vec3::ZERO, Quat::IDENTITY, 1.0, 2.0);
    let node = shapes(&case)[0].1.child(&case);
    let node = node.arc_bend_cut_at_centre(case.bend());
    for z in [-0.3, 0.0, 0.2] {
        let (v, scale) = eval_scaled(&node, Vec3::new(0.0, 0.5, z));
        assert_eq!(v, 0.0, "on the centre line, z {z}");
        assert!(
            scale.is_finite(),
            "on the centre line, z {z}: scale {scale}"
        );
    }
    surface.finish("surface points are hits", 1000);
    line.finish("points beside the centre line are not hits", 1000);
    assert!(small > 1000, "the value is small beside the line: {small}");
}

/// Far away the value is not NaN, not negative and not a surface, although squares overflow f32
#[test]
fn far_points_are_far() {
    let mut tally = Tally::default();
    let mut pieces = [0usize; 3];
    for case in cases() {
        let half = case.turn() / 2.0;
        let (sin, cos) = case.turn().sin_cos();
        // behind the start, out through the arc, and on along its end
        let ways = [
            DVec3::NEG_X,
            DVec3::new(half.sin(), -half.cos(), 0.0),
            DVec3::new(cos, sin, 0.0),
        ];
        for (name, shape) in shapes(&case) {
            let node = shape.child(&case).arc_bend_cut_at_centre(case.bend());
            for (piece, way) in ways.into_iter().enumerate() {
                for across in [0.0, 0.5] {
                    let way = (way + DVec3::Z * across).normalize();
                    // along its own line the tube is never far
                    if across == 0.0 && piece != 1 && matches!(shape, Shape::Tube { .. }) {
                        continue;
                    }
                    for far in [1e10, 1e19, 1e25, 1e30] {
                        let v = eval(&node, (case.frame * way * far).as_vec3());
                        pieces[piece] += 1;
                        // NaN fails the comparison
                        tally.check(v > 1.0, || {
                            format!("{}, {name}, {far:e} along {way}: {v:e}", case.name)
                        });
                    }
                }
            }
        }
    }
    assert!(pieces.iter().all(|n| *n > 0), "{pieces:?}");
    tally.finish("far points", 200);
}

#[test]
fn a_point_that_is_not_a_number_gives_none() {
    let case = &cases()[1];
    let node = shapes(case)[0].1.child(case);
    let node = node.arc_bend_cut_at_centre(case.bend());
    for p in [
        Vec3::new(f32::NAN, 0.0, 0.0),
        Vec3::new(0.0, f32::NAN, 0.0),
        Vec3::new(0.5, 0.0, f32::NAN),
    ] {
        assert!(eval(&node, p).is_nan(), "{p}");
    }
}

// === Bounds, refusals, the stored form ===

/// The bend has slope 1 of its own: `max(l, 1)` over a child of slope `l`
#[test]
fn the_lipschitz_bound_is_the_larger_of_one_and_the_childs() {
    let identity = glam::Mat4::IDENTITY.to_cols_array();
    let case = &cases()[1];
    let mut compared = 0;
    for l in [0.5f32, 1.0, 2.0] {
        let child = SdfNode::sphere(0.2).projective_transform(identity, l);
        assert_eq!(eval_lipschitz(&child), l, "the child's own bound");
        let got = eval_lipschitz(&child.arc_bend_cut_at_centre(case.bend()));
        assert!(
            got >= l.max(1.0) && got <= l.max(1.0) * (1.0 + 1e-6),
            "child {l}: {got}"
        );
        compared += 1;
    }
    assert_eq!(compared, 3);
}

#[test]
fn a_child_that_would_be_cut_is_refused() {
    let mut compared = 0;
    for case in cases().iter().filter(|c| c.radius() + 1.0 <= REACH) {
        let (r, k) = (case.radius(), case.size());
        let block = |to: f64| {
            let shape = Shape::Block {
                s: [0.2 * case.len(), 0.8 * case.len()],
                n: [-0.4 * k, to],
                half: 0.3 * k,
            };
            shape.child(case)
        };
        let around = |half: f64| {
            let c = case.start;
            Aabb::new(c - Vec3::splat(half as f32), c + Vec3::splat(half as f32))
        };
        let wide = around(REACH);
        let cuts = |child: SdfNode, bounds: Aabb| child.arc_bend(case.bend(), bounds).err();
        let refused = Some(ArcBendError::CutsChild);

        assert_eq!(
            cuts(block(r + 0.3 * k), wide),
            refused,
            "{}: past",
            case.name
        );
        assert_eq!(cuts(block(r - 0.1 * k), wide), None, "{}: short", case.name);
        // solid without end: it fills the space beyond the centre
        let solid = SdfNode::plane(case.along, 100.0);
        assert!(eval(&solid, case.world(DVec3::Y * 2.0 * r).as_vec3()) < 0.0);
        assert_eq!(cuts(solid, wide), refused, "{}: unbounded", case.name);
        // the same child, used only in a box that ends before the centre
        let short = around(0.5 * r);
        assert_eq!(cuts(block(r + 0.3 * k), short), None, "{}: box", case.name);
        // the constructor that says it cuts takes it
        let node = block(r + 0.3 * k).arc_bend_cut_at_centre(case.bend());
        assert!(eval(&node, case.start).is_finite());
        compared += 5;
    }
    assert!(compared >= 20, "{compared}");
}

/// (start, along, toward, length, angle, the refusal)
type Refusal = (Vec3, Vec3, Vec3, f32, f32, ArcBendError);

fn refusals() -> Vec<Refusal> {
    use ArcBendError as E;
    let (o, x, y) = (Vec3::ZERO, Vec3::X, Vec3::Y);
    let bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    let mut out = Vec::new();
    for v in bad {
        out.push((Vec3::new(0.0, v, 0.0), x, y, 1.0, 0.5, E::Start));
        out.push((o, Vec3::new(1.0, v, 0.0), y, 1.0, 0.5, E::Frame));
        out.push((o, x, Vec3::new(0.0, 1.0, v), 1.0, 0.5, E::Frame));
        out.push((o, x, y, v, 0.5, E::Length));
        out.push((o, x, y, 1.0, v, E::Angle));
    }
    out.push((o, o, y, 1.0, 0.5, E::Frame));
    out.push((o, x, o, 1.0, 0.5, E::Frame));
    out.push((o, x, x * 2.0, 1.0, 0.5, E::Frame));
    out.push((o, x, -x, 1.0, 0.5, E::Frame));
    out.push((o, x, y, 0.0, 0.5, E::Length));
    out.push((o, x, y, -1.0, 0.5, E::Length));
    out.push((o, x, y, 1.0, -0.5, E::Angle));
    out.push((o, x, y, 1.0, 3.2, E::Angle));
    // beyond 1e30
    out.push((Vec3::new(0.0, 0.0, 2e30), x, y, 1.0, 0.5, E::Start));
    out.push((Vec3::new(-2e30, 0.0, 0.0), x, y, 1.0, 0.5, E::Start));
    out.push((o, x, y, 2e30, 0.5, E::Length));
    // the radius is 1e31, and 1e-7
    out.push((o, x, y, 1.0, 1e-31, E::Curvature));
    out.push((o, x, y, 1e-7, 1.0, E::Curvature));
    // the curvature is not a normal f32 (1e-40), and it overflows (3e39)
    out.push((o, x, y, 1e10, 1e-30, E::Curvature));
    out.push((o, x, y, 1e-39, 3.0, E::Curvature));
    out
}

#[test]
fn a_parameter_out_of_range_is_refused_by_name() {
    let mut tally = Tally::default();
    for (start, along, toward, length, angle, want) in refusals() {
        let got = ArcBend::new(start, along, toward, length, angle).err();
        tally.check(got == Some(want), || {
            format!(
                "start {start} along {along} toward {toward} length {length} angle {angle}: {got:?}, expected {want:?}"
            )
        });
    }
    tally.finish("refusals", 30);
}

/// The children of the two tests below: distances every path has
fn plain_children() -> Vec<SdfNode> {
    let turn = Quat::from_euler(glam::EulerRot::XYZ, 0.3, -0.5, 0.9);
    vec![
        SdfNode::sphere(0.4),
        SdfNode::box3d(0.8, 0.3, 0.5)
            .rotate(turn)
            .translate(0.3, -0.2, 0.1),
    ]
}

/// At the ends of the accepted range no step overflows into a value that is not a number, at points
/// as far away as the range goes
#[test]
fn the_ends_of_the_range_give_numbers() {
    const FAR: f32 = 1e30;
    let mut trees = Vec::new();
    // radius 1e30, 1e-6 and 1, the last from a length and an angle that are both 1e-30
    let arcs = [
        (FAR, 1.0),
        (FAR, 3.1),
        (1.0, 1e-30),
        (1e-6, 1.0),
        (4e-6, 3.1),
        (1e-30, 1e-30),
    ];
    for (length, angle) in arcs {
        for at in [-FAR, 0.0, FAR] {
            let bend = ArcBend::new(Vec3::new(at, -at, at), Vec3::X, Vec3::Y, length, angle)
                .unwrap_or_else(|e| {
                    panic!("start {at:e}, length {length:e}, angle {angle:e}: {e}")
                });
            for child in plain_children() {
                trees.push(child.arc_bend_cut_at_centre(bend));
            }
        }
    }
    let ends = [-FAR, -1.0, 0.0, 1e-6, FAR];
    let mut points = Vec::new();
    for x in ends {
        for y in ends {
            points.extend(ends.map(|z| Vec3::new(x, y, z)));
        }
    }
    let jobs: Vec<Job> = (0..trees.len())
        .flat_map(|t| points.iter().map(move |p| (t, *p)))
        .collect();
    let least = jobs.len();
    assert_eq!(least, 6 * 3 * 2 * 125);

    let mut tally = Tally::default();
    for (t, p) in &jobs {
        let (v, scale) = eval_scaled(&trees[*t], *p);
        let i = eval_interval(&trees[*t], Vec3Interval::from_bounds(*p, *p));
        let holds = i.lo <= v && v <= i.hi;
        tally.check(!v.is_nan() && scale.is_finite() && holds, || {
            format!(
                "tree {t}, {p:?}: {v:e} x {scale:e} in {:e} to {:e}",
                i.lo, i.hi
            )
        });
    }
    tally.finish("range, eval", least);
    let check = |path: &str, run: Run| match run {
        Run::Values(values) => {
            assert_eq!(values.len(), jobs.len(), "{path}");
            let mut tally = Tally::default();
            for ((t, p), v) in jobs.iter().zip(values) {
                tally.check(!v.is_nan(), || format!("tree {t}, {p:?}: {v:e}"));
            }
            tally.finish(&format!("range, {path}"), least);
        }
        Run::Skipped(why) => println!("range, {path}: NOT RUN, {why}"),
    };
    #[cfg(feature = "glsl")]
    check("glsl", field_shaders::glsl("arc_ends", &trees, &jobs));
    #[cfg(feature = "hlsl")]
    check("hlsl", field_shaders::hlsl("arc_ends", &trees, &jobs));
    let _ = check;
}

/// A stored angle of 0 is the child in every path that reads a stored tree, bit for bit
#[test]
fn a_stored_angle_of_zero_is_the_child_in_every_language() {
    let case = &cases()[1];
    let children = plain_children();
    let n = children.len();
    let bent: Vec<SdfNode> = children
        .iter()
        .map(|c| c.clone().arc_bend_cut_at_centre(case.bend()))
        .collect();
    let mut trees: Vec<SdfNode> = bent
        .iter()
        .map(|b| {
            let text = with_field(b, "angle", serde_json::json!(0.0));
            serde_json::from_str(&text).expect("angle 0 loads")
        })
        .collect();
    trees.extend(children);
    let mut rng = Rng(0x0a);
    let points: Vec<Vec3> = (0..300)
        .map(|_| (rng.direction() * rng.within(0.0, 2.0)).as_vec3())
        .collect();
    let jobs: Vec<Job> = (0..trees.len())
        .flat_map(|t| points.iter().map(move |p| (t, *p)))
        .collect();
    // the bend moves these children, so a path that kept the stored one would show
    for (b, child) in bent.iter().zip(&trees[n..]) {
        let moved = points.iter().filter(|p| eval(b, **p) != eval(child, **p));
        assert!(moved.count() > 100, "the bend changes nothing here");
    }
    let check = |path: &str, run: Run| match run {
        Run::Values(values) => {
            // the first half of the jobs is the stored trees, the second the children
            let (of_stored, of_child) = values.split_at(values.len() / 2);
            assert_eq!(of_stored.len() % (n * points.len()), 0, "{path}");
            let mut tally = Tally::default();
            for (i, (a, b)) in of_stored.iter().zip(of_child).enumerate() {
                tally.check(a.to_bits() == b.to_bits(), || {
                    format!("value {i}: {a:e}, the child {b:e}")
                });
            }
            tally.finish(&format!("stored 0, {path}"), n * points.len());
        }
        Run::Skipped(why) => println!("stored 0, {path}: NOT RUN, {why}"),
    };
    let each =
        |f: &dyn Fn(usize, Vec3) -> f32| Run::Values(jobs.iter().map(|j| f(j.0, j.1)).collect());

    check("eval", each(&|t, p| eval(&trees[t], p)));
    let compiled: Vec<CompiledSdf> = trees
        .iter()
        .map(|t| CompiledSdf::try_compile(t).unwrap_or_else(|e| panic!("bytecode: {e}")))
        .collect();
    let run = each(&|t, p| alice_sdf::compiled::eval_compiled(&compiled[t], p));
    check("bytecode", run);
    #[cfg(feature = "jit")]
    {
        use alice_sdf::compiled::jit::JitCompiledSdf;
        let compiled: Vec<JitCompiledSdf> = trees
            .iter()
            .map(|t| JitCompiledSdf::compile(t).unwrap_or_else(|e| panic!("jit: {e}")))
            .collect();
        check("jit", each(&|t, p| compiled[t].eval(p)));
    }
    #[cfg(feature = "rust")]
    {
        use alice_sdf::compiled::RustSource;
        let source = |t: &SdfNode| {
            RustSource::transpile(t)
                .unwrap_or_else(|e| panic!("Rust source: {e}"))
                .source()
                .to_owned()
        };
        for t in 0..n {
            assert_eq!(source(&trees[t]), source(&trees[t + n]), "Rust source, {t}");
        }
        println!("stored 0, rust source: {n} compared, 0 failed");
    }
    #[cfg(feature = "glsl")]
    {
        check("glsl", field_shaders::glsl("arc_zero", &trees, &jobs));
        let run = field_shaders::glsl_scaled("arc_zero_scaled", &trees, &jobs);
        check("glsl scaled", run);
    }
    #[cfg(feature = "hlsl")]
    check("hlsl", field_shaders::hlsl("arc_zero", &trees, &jobs));
    #[cfg(feature = "blinkscript")]
    {
        let run = field_shaders::blinkscript("arc_zero_blink", &trees, &jobs);
        check("blinkscript", run);
    }
    #[cfg(feature = "gpu")]
    {
        check("wgsl", field_shaders::wgsl(&trees, &jobs));
        for axis in 0..3 {
            check("wgsl rest", wgsl_rest(&trees, &jobs, axis));
        }
    }
    #[cfg(all(feature = "msl", target_os = "macos"))]
    check("msl", field_shaders::msl(&trees, &jobs));
}

/// One coordinate of the WGSL text's rest point, per job
#[cfg(feature = "gpu")]
fn wgsl_rest(trees: &[SdfNode], jobs: &[Job], axis: usize) -> Run {
    use alice_sdf::compiled::{GpuError, GpuEvaluator, TranspileMode, WgslShader};
    let mut out = Vec::new();
    for (t, tree) in trees.iter().enumerate() {
        let mut shader = WgslShader::transpile_with_rest_point(tree, TranspileMode::Hardcoded)
            .unwrap_or_else(|e| panic!("rest point, tree {t}: {e}"));
        shader.source = shader.source.replace("fn sdf_eval(", "fn sdf_eval_d(");
        shader.source.push_str(&format!(
            "\nfn sdf_eval(p: vec3<f32>) -> f32 {{ return sdf_eval_rest(p)[{axis}]; }}\n"
        ));
        let gpu = match GpuEvaluator::from_shader(&shader) {
            Ok(g) => g,
            Err(GpuError::NoAdapter) => {
                assert!(
                    std::env::var_os("ALICE_SDF_REQUIRE_GPU").is_none(),
                    "ALICE_SDF_REQUIRE_GPU is set but no adapter was found"
                );
                return Run::Skipped("no GPU adapter");
            }
            Err(e) => panic!("rest point, tree {t}: {e}"),
        };
        let points: Vec<Vec3> = jobs.iter().filter(|j| j.0 == t).map(|j| j.1).collect();
        out.extend(gpu_batches::eval_in_batches(&gpu, &points).expect("evaluated"));
    }
    Run::Values(out)
}

#[test]
fn the_directions_are_made_square_and_unit() {
    let bend = ArcBend::new(
        Vec3::ZERO,
        Vec3::X * 2.0,
        Vec3::new(3.0, 0.5, 0.0),
        1.0,
        0.5,
    )
    .expect("not parallel");
    assert!(
        (bend.along() - Vec3::X).length() <= 1e-6,
        "{}",
        bend.along()
    );
    assert!(
        (bend.toward() - Vec3::Y).length() <= 1e-6,
        "{}",
        bend.toward()
    );
}

/// Written and read back, a tree gives the same bits, and only the five parameters are in the file
#[test]
fn the_stored_form_is_the_five_parameters() {
    let mut rng = Rng(0x57);
    let mut compared = 0;
    for case in cases() {
        let shape = shapes(&case)[3].1;
        let node = shape.child(&case).arc_bend_cut_at_centre(case.bend());
        let text = stored(&node);
        let tree: serde_json::Value = serde_json::from_str(&text).expect("read");
        let mut keys: Vec<&str> = tree["ArcBend"]["bend"]
            .as_object()
            .expect("an object")
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        assert_eq!(keys, ["along", "angle", "length", "start", "toward"]);
        let back: SdfNode = serde_json::from_str(&text).expect("loads");
        for _ in 0..200 {
            let p = case
                .world(rng.direction() * rng.within(0.0, REACH))
                .as_vec3();
            assert_eq!(eval(&back, p).to_bits(), eval(&node, p).to_bits(), "{p}");
            compared += 1;
        }
    }
    assert!(compared >= 1000, "{compared}");
}

#[test]
fn a_stored_parameter_out_of_range_does_not_load() {
    use serde_json::json;
    let case = &cases()[1];
    let node = shapes(case)[3].1.child(case);
    let node = node.arc_bend_cut_at_centre(case.bend());
    let good = with_field(&node, "angle", json!(0.5));
    assert!(serde_json::from_str::<SdfNode>(&good).is_ok(), "{good}");
    let mut tally = Tally::default();
    for (field, value) in [
        ("angle", json!(3.2)),
        ("angle", json!(-0.5)),
        ("length", json!(0.0)),
        ("length", json!(-1.0)),
        ("length", json!(1e-39)),
        ("length", json!(1e-7)),
        ("length", json!(1e31)),
        ("start", json!([1e31, 0.0, 0.0])),
        ("along", json!([0.0, 0.0, 0.0])),
        ("toward", json!([0.0, 0.0, 0.0])),
        ("toward", json!([1.0, 0.0, 0.0])),
    ] {
        let text = with_field(&node, field, value.clone());
        let loaded = serde_json::from_str::<SdfNode>(&text).is_ok();
        tally.check(!loaded, || format!("{field} = {value} loads"));
    }
    tally.finish("stored refusals", 11);
}

/// The paths without a law for the bend say so, with its name
#[test]
fn the_paths_without_the_bend_refuse_it_by_name() {
    let case = &cases()[1];
    let node = shapes(case)[0].1.child(case);
    let node = node.arc_bend_cut_at_centre(case.bend());
    let is_named =
        |e: &CompileError| matches!(e, CompileError::UnsupportedPrimitive(n) if n == "ArcBend");
    let mut compared = 0;

    let bytecode = CompiledSdf::try_compile(&node).expect_err("refused");
    assert!(is_named(&bytecode), "bytecode: {bytecode}");
    compared += 1;

    #[cfg(feature = "rust")]
    {
        use alice_sdf::compiled::{RustSource, RustTranspileError};
        let e = RustSource::transpile(&node).expect_err("refused");
        assert!(
            matches!(&e, RustTranspileError::Compile(c) if is_named(c)),
            "Rust source: {e}"
        );
        compared += 1;
    }
    #[cfg(feature = "jit")]
    {
        use alice_sdf::compiled::jit::{JitCompiledSdf, JitError};
        let e = JitCompiledSdf::compile(&node).expect_err("refused");
        assert!(
            matches!(&e, JitError::UnsupportedNode(n) if n == "ArcBend"),
            "JIT: {e}"
        );
        compared += 1;
    }
    println!("refused by name: {compared} paths");
    assert!(compared >= 1);
}
