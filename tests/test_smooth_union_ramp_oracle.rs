//! Smooth union ramp: a quartic smooth union whose width runs along a direction, with its second
//! child moved inward by a part of the added width.
//!
//! The children are half spaces, so the children's values, the ramps, the width and the inward move
//! have closed forms in f64, written here from the definition. No helper of the node is called.
//!
//! | # | Rule | Points that count |
//! |---|---|---|
//! | O1 | the width along its ramp | inside the place ramp, inside the blend |
//! | O2 | the cut of the width | inside the back ramp, where width was added, inside the blend |
//! | O3 | the inward move fades | inside the fade ramp, where width was added, second child nearer |
//! | O4 | the inward move without a blend | outside the blend, second child nearer: `b + s` |
//! | O5 | equal widths are the quartic `SmoothBlend` | CPU: the same bits; elsewhere within `T` |
//! | O6 | before the place ramp it is `SmoothBlend` with `k0` | as O5 |
//! | O7 | widths of 0 and below `2^-126` are no blend | both sides of a ramp's start; `a = b + s` with either width; the guard's text in every language |
//! | O8 | slope at most the reported bound | pairs across each ramp's ends and the blend's edge |
//! | O9 | the interval of a box contains the values | boxes across the same places |
//! | O10 | the stored form | the same bits; one refused file per parameter |
//! | O11 | each child is evaluated once | 24 nodes, each the second child of the next |
//! | O12 | gradient | points of O1 to O4 |
//! | O13 | material and rest point are those of the nearer child after the move | `b < a < b + s` |
//! | O14 | the JSON check names the node | one accepted form, one refused per parameter |
//!
//! O1 to O7 run through every path of [`PATHS`], and each rule is counted by itself in each path: a
//! path that ran and did not reach a rule fails.
//!
//! # `|a - b| = k`
//!
//! There the node gives the smaller child, `SmoothBlend` may subtract a trace: its `x (1/k)` can be
//! one rounding below 1, so `q <= 2^-24` and `k q^3 (4 - q) / 16 <= k 2^-74`. O5 and O6 hold these
//! points to `T` in a set of their own, not to bits.
//!
//! # Tolerances
//!
//! With `u = 2^-24` and `R = Σ|g_i p_i| + |e|` for a ramp `g·p + e`:
//!
//! - a ramp is off by `5uR` (four roundings, and one of `g` and `e`), so its step by
//!   `E = 7.5uR + 4u`
//! - the width by `E_k = Δ (E_place + cut E_back) + 6u k1`
//! - the inward move by `E_s = share (E_k + Δ E_fade) + 4u share Δ`
//! - the value by `T = max(E_a, E_b + E_s) + (3/16) E_k + 8u max(|v|, k1)`, with `E_a` and `E_b` the
//!   half spaces' own `4u (Σ|n_i p_i| + |d|)`
//!
//! This assumes rounding to nearest and that a compiler neither reorders nor fuses the arithmetic,
//! so on a GPU the comparison is a measurement on the device that ran it.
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

use alice_sdf::compiled::{CompileError, CompiledSdf};
use alice_sdf::diff::{apply_patch, tree_diff, DiffOp};
use alice_sdf::eval::{eval, eval_gradient, eval_material, eval_rest_point, eval_scaled};
use alice_sdf::interval::{eval_interval, eval_lipschitz, Vec3Interval};
use alice_sdf::llm_schema::{schema_summary, validate_sdf_json};
use alice_sdf::operations::{
    BlendMode, RampSpan, SmoothKernel, SmoothUnionRampData, SmoothUnionRampError,
};
use alice_sdf::optimize::optimize;
use alice_sdf::types::SdfTree;
use alice_sdf::SdfNode;
use field_shaders::{Job, Run};
use glam::{DVec3, Quat, Vec3};

/// Half the spacing of f32 at 1
const U: f64 = 1.0 / 16_777_216.0;

/// `2^-126`, the smallest width that blends
const LEAST_WIDTH: f64 = f32::MIN_POSITIVE as f64;

/// Every path the node is to support with a value. `run_path` has one arm per name
const PATHS: [&str; 9] = [
    "eval",
    "optimized",
    "scaled",
    "glsl",
    "glsl scaled",
    "hlsl",
    "blinkscript",
    "wgsl",
    "msl",
];

/// The rules counted in every path of [`PATHS`]
const RULES: [&str; 11] = [
    "O1 width",
    "O2 cut",
    "O3 fade",
    "O4 move without a blend",
    "O5 equal widths",
    "O5 at |a - b| = k",
    "O6 before the ramp",
    "O6 at |a - b| = k",
    "O7 round the start, from 0",
    "O7 a = b + s, width 0",
    "O7 a = b + s, width below 2^-126",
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

    fn point(&mut self, centre: DVec3, half: f64) -> Vec3 {
        let mut at = |c: f64| self.within(c - half, c + half);
        DVec3::new(at(centre.x), at(centre.y), at(centre.z)).as_vec3()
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

// === The law, written from its definition ===

/// A ramp `g·p + e` in f64
#[derive(Clone, Copy)]
struct Line {
    g: DVec3,
    e: f64,
}

impl Line {
    fn of(span: &RampSpan) -> Self {
        let length = f64::from(span.to) - f64::from(span.from);
        let unit = span.direction.as_dvec3().normalize();
        Self {
            g: unit / length,
            e: -(unit.dot(span.point.as_dvec3()) + f64::from(span.from)) / length,
        }
    }

    fn at(&self, p: DVec3) -> f64 {
        self.g.dot(p) + self.e
    }

    /// `R`
    fn size(&self, p: DVec3) -> f64 {
        (self.g * p).abs().element_sum() + self.e.abs()
    }

    /// `E`, the error of the step
    fn step_error(&self, p: DVec3) -> f64 {
        7.5 * U * self.size(p) + 4.0 * U
    }
}

fn step(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn step_slope(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    6.0 * t * (1.0 - t)
}

/// A deliberate change of the law, to see that the points can tell it from the law
#[derive(Clone, Copy, Debug)]
enum Change {
    Nothing,
    PlaceIsOne,
    NoCut,
    NoFade,
    MovesFirst,
    MovesOutward,
    KernelOfK0,
    LinearStep,
    FadeReversed,
    ShareOfWholeWidth,
}

/// Every quantity of the law at a point
#[derive(Clone, Copy)]
struct At {
    place: f64,
    back: f64,
    fade: f64,
    a: f64,
    b: f64,
    k: f64,
    s: f64,
    x: f64,
    v: f64,
}

struct Case {
    name: &'static str,
    data: SmoothUnionRampData,
    children: [SdfNode; 2],
    /// the children's normals and distances, as the nodes hold them
    planes: [(DVec3, f64); 2],
    centre: DVec3,
}

const fn span(point: Vec3, direction: Vec3, from: f32, to: f32) -> RampSpan {
    RampSpan {
        point,
        direction,
        from,
        to,
    }
}

impl Case {
    fn new(name: &'static str, data: SmoothUnionRampData, planes: [(Vec3, f32); 2]) -> Self {
        let children = planes.map(|(n, d)| SdfNode::plane(n, d));
        let held = [&children[0], &children[1]].map(|node| match node {
            SdfNode::Plane { normal, distance } => (normal.as_dvec3(), f64::from(*distance)),
            other => panic!("not a plane: {other:?}"),
        });
        Self {
            name,
            data,
            children,
            planes: held,
            centre: data.place.point.as_dvec3(),
        }
    }

    fn node(&self) -> SdfNode {
        let [a, b] = self.children.clone();
        a.smooth_union_ramp(b, self.data)
            .unwrap_or_else(|e| panic!("{}: {e}", self.name))
    }

    fn lines(&self) -> [Line; 3] {
        [&self.data.place, &self.data.back, &self.data.fade].map(Line::of)
    }

    fn widths(&self) -> [f64; 4] {
        let d = &self.data;
        [d.k0, d.k1, d.share, d.cut].map(f64::from)
    }

    fn at(&self, p: Vec3) -> At {
        self.changed(p.as_dvec3(), Change::Nothing)
    }

    fn changed(&self, p: DVec3, change: Change) -> At {
        let [k0, k1, share, cut] = self.widths();
        let [place, back, fade] = self.lines().map(|l| l.at(p));
        let shape = |t: f64| match change {
            Change::LinearStep => t.clamp(0.0, 1.0),
            _ => step(t),
        };
        let m = match change {
            Change::PlaceIsOne => 1.0,
            _ => shape(place),
        };
        let n = match change {
            Change::NoCut => 0.0,
            _ => shape(back),
        };
        let left = match change {
            Change::NoFade => 1.0,
            Change::FadeReversed => shape(fade),
            _ => 1.0 - shape(fade),
        };
        let k = k0 + (k1 - k0) * (1.0 - cut * n) * m;
        let added = match change {
            Change::ShareOfWholeWidth => k,
            _ => k - k0,
        };
        let s = match change {
            Change::MovesOutward => -share * added * left,
            _ => share * added * left,
        };
        let [a, b] = self.planes.map(|(n, d)| n.dot(p) - d);
        let (first, second) = match change {
            Change::MovesFirst => (a + s, b),
            _ => (a, b + s),
        };
        let x = (first - second).abs();
        let width = match change {
            Change::KernelOfK0 => k0,
            _ => k,
        };
        let deficit = if width >= LEAST_WIDTH && x < width {
            let q = 1.0 - x / width;
            width * q.powi(3) * (4.0 - q) / 16.0
        } else {
            0.0
        };
        At {
            place,
            back,
            fade,
            a,
            b,
            k,
            s,
            x,
            v: first.min(second) - deficit,
        }
    }

    /// The errors of the width and of the inward move
    fn place_errors(&self, p: DVec3) -> (f64, f64) {
        let [k0, k1, share, cut] = self.widths();
        let [place, back, fade] = self.lines().map(|l| l.step_error(p));
        let wider = k1 - k0;
        let of_k = wider * (place + cut * back) + 6.0 * U * k1;
        let of_s = share * (of_k + wider * fade) + 4.0 * U * share * wider;
        (of_k, of_s)
    }

    fn child_errors(&self, p: DVec3) -> [f64; 2] {
        self.planes
            .map(|(n, d)| 4.0 * U * ((n * p).abs().element_sum() + d.abs()))
    }

    /// `T`
    fn tolerance(&self, p: Vec3) -> f64 {
        let p = p.as_dvec3();
        let (of_k, of_s) = self.place_errors(p);
        let [of_a, of_b] = self.child_errors(p);
        let v = self.changed(p, Change::Nothing).v;
        of_a.max(of_b + of_s) + 3.0 / 16.0 * of_k + 8.0 * U * v.abs().max(f64::from(self.data.k1))
    }

    /// The slope the definition allows: the children's slopes and what the ramps add
    fn slope_bound(&self, of_a: f64, of_b: f64) -> f64 {
        let [k0, k1, share, cut] = self.widths();
        let [place, back, fade] = self.lines().map(|l| l.g.length());
        let wider = k1 - k0;
        let of_k = 1.5 * wider * (place + cut * back);
        let of_fade = 1.5 * share * wider * fade;
        (of_a + 3.0 / 16.0 * of_k).max(of_b + share.max(3.0 / 16.0) * of_k + of_fade)
    }
}

/// A law turned by `turn` about `at`, over two half spaces at a right angle that meet there. Each
/// ramp is a direction, its start and its end
fn turned(
    name: &'static str,
    turn: Quat,
    at: Vec3,
    [k0, k1, share, cut]: [f32; 4],
    ramps: [(Vec3, f32, f32); 3],
) -> Case {
    let [place, back, fade] = ramps.map(|(d, from, to)| span(at, turn * d, from, to));
    let data = SmoothUnionRampData {
        k0,
        k1,
        share,
        cut,
        place,
        back,
        fade,
    };
    let plane = |n: Vec3| (turn * n, (turn * n).dot(at));
    Case::new(name, data, [plane(Vec3::X), plane(Vec3::Y)])
}

/// Laws with every part at work, turned, moved and of different sizes
fn cases() -> Vec<Case> {
    vec![
        turned(
            "along the axes",
            Quat::IDENTITY,
            Vec3::ZERO,
            [0.1, 0.6, 0.7, 0.6],
            [
                (Vec3::Z, -0.8, 0.2),
                (Vec3::new(1.0, 1.0, 0.0), -0.5, 0.6),
                (Vec3::new(1.0, -0.4, 0.0), -0.6, 0.7),
            ],
        ),
        turned(
            "turned, from no width",
            Quat::from_rotation_y(0.7) * Quat::from_rotation_x(-0.4),
            Vec3::new(0.3, -0.2, 0.5),
            [0.0, 0.5, 1.0, 1.0],
            [
                (Vec3::new(0.2, 0.1, 1.0), -0.9, 0.5),
                (Vec3::new(-1.0, 0.3, 0.5), -0.2, 0.9),
                (Vec3::new(0.0, 1.0, 0.3), -0.9, 0.3),
            ],
        ),
        turned(
            "far from the origin",
            Quat::from_rotation_z(1.1) * Quat::from_rotation_y(-0.5),
            Vec3::new(3.0, -2.0, 1.0),
            [0.25, 0.75, 0.4, 0.3],
            [
                (Vec3::new(1.0, 1.0, 1.0), -0.4, 0.8),
                (Vec3::new(0.0, -1.0, 1.0), -0.7, 0.4),
                (Vec3::new(1.0, 0.0, -0.6), -0.5, 1.0),
            ],
        ),
        turned(
            "no move, all cut",
            Quat::from_rotation_x(2.0),
            Vec3::new(-0.5, 0.1, 0.0),
            [0.2, 0.9, 0.0, 1.0],
            [
                (Vec3::new(0.0, 0.4, 1.0), -0.7, 0.7),
                (Vec3::new(1.0, 0.2, -0.3), -0.6, 0.6),
                (Vec3::new(0.0, 0.0, 1.0), -0.5, 0.5),
            ],
        ),
    ]
}

/// Two half spaces through the origin, `a = x` and `b = y`, and ramps along z that start at 0
fn axis_case(name: &'static str, k0: f32, k1: f32, share: f32) -> Case {
    let along_z = span(Vec3::ZERO, Vec3::Z, 0.0, 1.0);
    let data = SmoothUnionRampData {
        k0,
        k1,
        share,
        cut: 0.0,
        place: along_z,
        back: along_z,
        fade: span(Vec3::ZERO, Vec3::X, -1.0, 2.0),
    };
    Case::new(name, data, [(Vec3::X, 0.0), (Vec3::Y, 0.0)])
}

/// Coordinates with `|x - y|` exactly `k` in f32, a zero of either sign included
fn edges(k: f32) -> [[f32; 2]; 8] {
    let all = [
        [k, 0.0],
        [k, -0.0],
        [0.0, k],
        [-0.0, k],
        [-k, 0.0],
        [0.0, -k],
        [2.0 * k, k],
        [k, 2.0 * k],
    ];
    for [x, y] in all {
        assert_eq!((x - y).abs().to_bits(), k.to_bits(), "{x}, {y}");
    }
    all
}

struct Trial {
    case: usize,
    rule: usize,
    p: Vec3,
}

struct Batch {
    cases: Vec<Case>,
    trials: Vec<Trial>,
}

impl Batch {
    fn add(&mut self, rule_name: &str, case: usize, p: Vec3) {
        self.trials.push(Trial {
            case,
            rule: rule(rule_name),
            p,
        });
    }

    fn jobs(&self) -> Vec<Job> {
        self.trials.iter().map(|t| (t.case, t.p)).collect()
    }

    fn trees(&self) -> Vec<SdfNode> {
        self.cases.iter().map(Case::node).collect()
    }
}

fn rule(name: &str) -> usize {
    RULES
        .iter()
        .position(|r| *r == name)
        .unwrap_or_else(|| panic!("no rule {name}"))
}

/// The rules of O1 to O4 and O6 that decide the value at a point
fn rules_at(at: &At) -> Vec<&'static str> {
    let inside = |r: f64| r > 0.0 && r < 1.0;
    let nearer = at.b + at.s < at.a;
    let blends = at.x < at.k;
    [
        ("O1 width", inside(at.place) && blends),
        ("O2 cut", inside(at.back) && at.place > 0.0 && blends),
        ("O3 fade", inside(at.fade) && at.place > 0.0 && nearer),
        (
            "O4 move without a blend",
            at.x > at.k && at.s > 0.0 && nearer,
        ),
        ("O6 before the ramp", at.place < -1e-3 && blends),
    ]
    .into_iter()
    .filter(|(_, decides)| *decides)
    .map(|(name, _)| name)
    .collect()
}

fn batch() -> Batch {
    let mut rng = Rng(0x05e1_f00d);
    let mut b = Batch {
        cases: cases(),
        trials: Vec::new(),
    };
    for c in 0..b.cases.len() {
        for _ in 0..3000 {
            let p = rng.point(b.cases[c].centre, 1.2);
            for name in rules_at(&b.cases[c].at(p)) {
                b.add(name, c, p);
            }
        }
    }

    // O5: one width, and no width at all; the share must not matter
    for (k, share) in [(0.35, 0.8), (0.026_251_834, 1.0), (0.0, 0.5)] {
        let c = b.cases.len();
        b.cases.push(axis_case("equal widths", k, k, share));
        for _ in 0..400 {
            b.add("O5 equal widths", c, rng.point(DVec3::ZERO, 0.5));
        }
        if k > 0.0 {
            for [x, y] in edges(k) {
                b.add("O5 at |a - b| = k", c, Vec3::new(x, y, 0.3));
            }
        }
    }

    // O6 on the edge of the blend
    for k0 in [0.2, 0.026_251_834] {
        let c = b.cases.len();
        b.cases
            .push(axis_case("before the ramp", k0, k0 + 0.4, 0.9));
        for [x, y] in edges(k0) {
            b.add("O6 at |a - b| = k", c, Vec3::new(x, y, -0.25));
        }
    }

    // O7: the width is z²(3 - 2z) beyond z = 0
    let c = b.cases.len();
    b.cases.push(axis_case("from no width", 0.0, 1.0, 0.6));
    for i in 0..400 {
        let near = 10f64.powf(rng.within(-6.0, -0.5));
        let z = if i % 2 == 0 { near } else { -near };
        let x = rng.within(-0.5, 0.5);
        let y = x + rng.within(-1.0, 1.0) * near * near;
        let p = DVec3::new(x, y, z).as_vec3();
        b.add("O7 round the start, from 0", c, p);
        // up to the start the width and the move are 0, so a = b is a = b + s
        let t = x as f32;
        let z = if i % 4 == 0 { 0.0 } else { -(near as f32) };
        b.add("O7 a = b + s, width 0", c, Vec3::new(t, t, z));
    }
    // no move here: a = b is a = b + s although the width is not 0
    let c = b.cases.len();
    b.cases
        .push(axis_case("from no width, no move", 0.0, 1.0, 0.0));
    for _ in 0..200 {
        // 3 z² from 3e-42 to 2.7e-39: held by f32, and 1 / k is not
        let z = 10f64.powf(rng.within(-21.0, -19.53)) as f32;
        let t = rng.within(-0.5, 0.5) as f32;
        b.add("O7 a = b + s, width below 2^-126", c, Vec3::new(t, t, z));
    }
    b
}

/// Fewest points of a rule in a path
fn least(rule: usize) -> usize {
    if RULES[rule].ends_with("= k") {
        16
    } else {
        200
    }
}

/// Compares one path with the closed forms, each rule by itself
fn check_values(path: &str, b: &Batch, values: &[f32]) {
    assert_eq!(values.len(), b.trials.len(), "{path}: one value per point");
    let mut tallies: Vec<Tally> = RULES.iter().map(|_| Tally::default()).collect();
    for (t, value) in b.trials.iter().zip(values) {
        let case = &b.cases[t.case];
        let at = case.at(t.p);
        let tol = case.tolerance(t.p);
        // where O4 decides, the value is the second child moved, whatever the kernel is
        let want = if RULES[t.rule].starts_with("O4") {
            at.b + at.s
        } else {
            at.v
        };
        // false for a value that is not a number
        let ok = (f64::from(*value) - want).abs() <= tol;
        tallies[t.rule].check(ok, || {
            format!(
                "{} at {}: {value:e}, expected {want:e} ± {tol:.1e}",
                case.name, t.p
            )
        });
    }
    for (i, tally) in tallies.into_iter().enumerate() {
        tally.finish(&format!("{path}, {}", RULES[i]), least(i));
    }
}

fn check_run(path: &str, b: &Batch, run: Run) {
    match run {
        Run::Values(v) => check_values(path, b, &v),
        Run::Skipped(why) => println!("{path}: NOT RUN, {why}"),
    }
}

/// One path of [`PATHS`], by name
fn run_path(path: &str) {
    let b = batch();
    let (trees, jobs) = (b.trees(), b.jobs());
    match path {
        "eval" => {
            let values = jobs.iter().map(|j| eval(&trees[j.0], j.1)).collect();
            check_run(path, &b, Run::Values(values));
        }
        "optimized" => {
            let trees: Vec<SdfNode> = trees.iter().map(optimize).collect();
            let values = jobs.iter().map(|j| eval(&trees[j.0], j.1)).collect();
            check_run(path, &b, Run::Values(values));
        }
        "scaled" => {
            let mut values = Vec::new();
            for (t, p) in &jobs {
                let (v, scale) = eval_scaled(&trees[*t], *p);
                assert_eq!(v.to_bits(), eval(&trees[*t], *p).to_bits(), "{p}");
                assert_eq!(scale.to_bits(), 1f32.to_bits(), "{p}");
                values.push(v);
            }
            check_run(path, &b, Run::Values(values));
        }
        #[cfg(feature = "glsl")]
        "glsl" => check_run(path, &b, field_shaders::glsl("ramp_glsl", &trees, &jobs)),
        #[cfg(feature = "glsl")]
        "glsl scaled" => {
            let run = match field_shaders::glsl_scaled("ramp_scaled", &trees, &jobs) {
                Run::Values(v) => {
                    let pairs = v.as_chunks::<2>().0;
                    assert!(pairs.iter().all(|p| p[1].to_bits() == 1f32.to_bits()));
                    Run::Values(pairs.iter().map(|p| p[0]).collect())
                }
                skipped @ Run::Skipped(_) => skipped,
            };
            check_run(path, &b, run);
        }
        #[cfg(feature = "hlsl")]
        "hlsl" => check_run(path, &b, field_shaders::hlsl("ramp_hlsl", &trees, &jobs)),
        #[cfg(feature = "blinkscript")]
        "blinkscript" => {
            let run = field_shaders::blinkscript("ramp_blink", &trees, &jobs);
            check_run(path, &b, run);
        }
        #[cfg(feature = "gpu")]
        "wgsl" => check_run(path, &b, field_shaders::wgsl(&trees, &jobs)),
        #[cfg(all(feature = "msl", target_os = "macos"))]
        "msl" => check_run(path, &b, field_shaders::msl(&trees, &jobs)),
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
                run_path($path);
            }
        )+

        #[test]
        fn every_path_has_a_test() {
            assert_eq!([$($path),+], PATHS);
        }
    };
}

path_tests! {
    the_law_through_eval => "eval",
    the_law_through_optimized => "optimized",
    the_law_through_scaled => "scaled",
    the_law_through_glsl => "glsl",
    the_law_through_glsl_scaled => "glsl scaled",
    the_law_through_hlsl => "hlsl",
    the_law_through_blinkscript => "blinkscript",
    the_law_through_wgsl => "wgsl",
    the_law_through_msl => "msl",
}

/// The points can tell the law from each change of it: enough of them differ by more than twice
/// `T`, so a path within `T` of the changed law is not within `T` of the law
#[test]
fn every_change_of_the_law_shows_in_the_points() {
    let b = batch();
    let mut compared = 0;
    for change in [
        Change::PlaceIsOne,
        Change::NoCut,
        Change::NoFade,
        Change::MovesFirst,
        Change::MovesOutward,
        Change::KernelOfK0,
        Change::LinearStep,
        Change::FadeReversed,
        Change::ShareOfWholeWidth,
    ] {
        let seen = b
            .trials
            .iter()
            .filter(|t| {
                let case = &b.cases[t.case];
                let v = case.changed(t.p.as_dvec3(), change).v;
                (v - case.at(t.p).v).abs() > 2.0 * case.tolerance(t.p)
            })
            .count();
        println!("{change:?}: {seen} of {} points", b.trials.len());
        assert!(seen >= 200, "{change:?}: only {seen} points show it");
        compared += 1;
    }
    assert_eq!(compared, 9);
}

// === O5, O6: SmoothBlend itself ===

/// `case` with its first child replaced, and the quartic `SmoothBlend` of the same children
fn with_blend(case: &Case, first: &SdfNode) -> [SdfNode; 2] {
    let second = &case.children[1];
    let ramp = first
        .clone()
        .smooth_union_ramp(second.clone(), case.data)
        .expect("in range");
    let blend = first.clone().smooth_blend(
        second.clone(),
        case.data.k0,
        SmoothKernel::Quartic,
        BlendMode::Union,
    );
    [ramp, blend]
}

/// The same bits as `SmoothBlend` away from `|a - b| = k`, and within `T` there. `z` is where the
/// points lie along the ramps
fn check_as_blend(name: &str, cases: &[Case], z: [f64; 2], rng: &mut Rng) {
    let mut bits = Tally::default();
    let mut edge = Tally::default();
    let mut traces = 0;
    let mut blended = 0;
    for case in cases {
        let [node, blend] = with_blend(case, &case.children[0]);
        let k = case.data.k0;
        let reach = 2.0 * f64::from(k) + 0.1;
        for _ in 0..40 {
            let mut p = rng.point(DVec3::ZERO, reach);
            p.z = rng.within(z[0], z[1]) as f32;
            // a = x and b = y
            if (p.x - p.y).abs() == k {
                continue;
            }
            blended += usize::from((p.x - p.y).abs() < k);
            let (got, want) = (eval(&node, p), eval(&blend, p));
            bits.check(got.to_bits() == want.to_bits(), || {
                format!("k {k:e} at {p}: {got:e}, SmoothBlend {want:e}")
            });
        }

        // b = -0 with a well beyond the blend: the zero keeps its sign
        let p = Vec3::new(-1.0, -0.0, -0.3);
        assert_eq!(eval(&case.children[1], p).to_bits(), (-0f32).to_bits());
        let [far, far_blend] = with_blend(case, &SdfNode::plane(Vec3::NEG_X, -10.0));
        let (got, want) = (eval(&far, p), eval(&far_blend, p));
        assert_eq!(want.to_bits(), (-0f32).to_bits(), "SmoothBlend keeps it");
        bits.check(got.to_bits() == want.to_bits(), || {
            format!("k {k:e} at {p}, b = -0: {got:e}, SmoothBlend {want:e}")
        });

        if k == 0.0 {
            continue;
        }
        for [x, y] in edges(k) {
            let p = Vec3::new(x, y, z[0] as f32);
            let (got, want) = (eval(&node, p), eval(&blend, p));
            let t = case.tolerance(p);
            let ok = (f64::from(got) - case.at(p).v).abs() <= t
                && (f64::from(got) - f64::from(want)).abs() <= t;
            edge.check(ok, || {
                format!("k {k:e} at {p}: {got:e}, SmoothBlend {want:e} ± {t:.1e}")
            });
            traces += usize::from(got.to_bits() != want.to_bits());
        }
    }
    println!("{name}: {blended} points in a blend, {traces} traces at |a - b| = k");
    assert!(blended >= 1000, "{name}: {blended} points in a blend");
    bits.finish(&format!("{name}, bits"), 5000);
    edge.finish(&format!("{name}, |a - b| = k"), 1000);
}

/// Widths with full significands, 0 and the smallest that blends
fn widths(rng: &mut Rng) -> Vec<f32> {
    let mut out: Vec<f32> = (0..300)
        .map(|_| 10f64.powf(rng.within(-3.0, 0.3)) as f32)
        .collect();
    out.extend([0.0, f32::MIN_POSITIVE, 0.026_251_834]);
    out
}

#[test]
fn equal_widths_are_smooth_blend_bit_for_bit() {
    let mut rng = Rng(0x0e05);
    let all: Vec<Case> = widths(&mut rng)
        .into_iter()
        .map(|k| axis_case("equal widths", k, k, rng.unit() as f32))
        .collect();
    // inside the place ramp, where a width that is not equal would change
    check_as_blend("equal widths", &all, [0.2, 1.5], &mut rng);
}

#[test]
fn before_the_ramp_it_is_smooth_blend_bit_for_bit() {
    let mut rng = Rng(0x0e06);
    let all: Vec<Case> = widths(&mut rng)
        .into_iter()
        .map(|k| axis_case("before the ramp", k, k + 0.5, rng.unit() as f32))
        .collect();
    check_as_blend("before the ramp", &all, [-1.5, -0.01], &mut rng);
}

// === O8, O9: bounds ===

/// The places where the law changes its form
const SEAMS: [&str; 7] = [
    "place starts",
    "place ends",
    "back starts",
    "back ends",
    "fade starts",
    "fade ends",
    "|a - b - s| = k",
];

/// Signed quantities that are 0 at the places of [`SEAMS`]
fn seams_at(at: &At) -> [f64; 7] {
    [
        at.place,
        at.place - 1.0,
        at.back,
        at.back - 1.0,
        at.fade,
        at.fade - 1.0,
        at.x - at.k,
    ]
}

#[test]
fn the_slope_across_every_seam_is_within_the_bound() {
    let mut rng = Rng(0x510e);
    let mut tallies: Vec<Tally> = SEAMS.iter().map(|_| Tally::default()).collect();
    for case in cases() {
        let node = case.node();
        let bound = f64::from(eval_lipschitz(&node));
        for (i, tally) in tallies.iter_mut().enumerate() {
            let side = |p: DVec3| seams_at(&case.changed(p, Change::Nothing))[i];
            for _ in 0..400 {
                let mut lo = rng.point(case.centre, 1.2).as_dvec3();
                let mut hi = rng.point(case.centre, 1.2).as_dvec3();
                let below = side(lo) < 0.0;
                if below == (side(hi) < 0.0) {
                    continue;
                }
                let along = (hi - lo).normalize();
                for _ in 0..60 {
                    let mid = (lo + hi) * 0.5;
                    if (side(mid) < 0.0) == below {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let half = 10f64.powf(rng.within(-3.5, -1.3));
                let (p, q) = ((lo - along * half).as_vec3(), (lo + along * half).as_vec3());
                let d = (p.as_dvec3() - q.as_dvec3()).length();
                let t = case.tolerance(p).max(case.tolerance(q));
                let slope = (f64::from(eval(&node, p)) - f64::from(eval(&node, q))).abs() / d;
                tally.check(slope <= bound + 2.0 * t / d, || {
                    format!("{} at {lo}: slope {slope}, bound {bound}", case.name)
                });
            }
        }
    }
    for (name, tally) in SEAMS.iter().zip(tallies) {
        tally.finish(&format!("slope, {name}"), 100);
    }
}

/// Each term of the bound by itself, reached to within 5 percent: a bound without the term is broken
#[test]
fn every_term_of_the_slope_bound_is_reached() {
    // 0.5 long from the origin along x; or so long that its slope hardly counts, passed or not begun
    let short = span(Vec3::ZERO, Vec3::X, 0.0, 0.5);
    let passed = span(Vec3::ZERO, Vec3::Y, -300.0, -100.0);
    let ahead = span(Vec3::ZERO, Vec3::Y, 100.0, 300.0);
    let law = |share: f32, cut: f32, place, back, fade| SmoothUnionRampData {
        k0: 0.1,
        k1: 0.6,
        share,
        cut,
        place,
        back,
        fade,
    };
    let far = (Vec3::Y, -10.0);
    let (rises, falls) = ((Vec3::X, 0.0), (Vec3::NEG_X, 0.0));
    let mut compared = 0;
    for (name, data, planes) in [
        (
            "the move grows with the width",
            law(1.0, 0.0, short, ahead, ahead),
            [far, rises],
        ),
        (
            "the move fades",
            law(1.0, 0.0, passed, ahead, short),
            [far, falls],
        ),
        (
            "the width is cut",
            law(1.0, 1.0, passed, short, ahead),
            [far, falls],
        ),
        (
            "the kernel deepens with the width",
            law(0.0, 0.0, short, ahead, ahead),
            [falls, falls],
        ),
    ] {
        let case = Case::new(name, data, planes);
        let node = case.node();
        let bound = case.slope_bound(1.0, 1.0);
        let got = f64::from(eval_lipschitz(&node));
        assert!(
            got >= bound * (1.0 - 1e-6) && got <= bound * (1.0 + 1e-5),
            "{name}: reported {got}, expected {bound}"
        );
        let mut most = 0f64;
        for i in 0..300u16 {
            let x = -0.1 + 0.7 * f32::from(i) / 300.0;
            let (p, q) = (Vec3::new(x, 0.0, 0.0), Vec3::new(x + 0.01, 0.0, 0.0));
            let d = f64::from(q.x) - f64::from(p.x);
            let t = case.tolerance(p).max(case.tolerance(q));
            let slope = (f64::from(eval(&node, p)) - f64::from(eval(&node, q))).abs() / d;
            assert!(slope <= got + 2.0 * t / d, "{name} at {x}: {slope} > {got}");
            most = most.max(slope);
            compared += 1;
        }
        println!("{name}: slope up to {most:.4}, bound {got:.4}");
        assert!(
            most >= 0.95 * got,
            "{name}: slope only up to {most} of {got}"
        );
    }
    assert_eq!(compared, 1200);
}

/// The bound follows the slopes of the children
#[test]
fn the_slope_bound_follows_the_children() {
    let identity = glam::Mat4::IDENTITY.to_cols_array();
    let ball = |l: f32| SdfNode::sphere(0.2).projective_transform(identity, l);
    let mut compared = 0;
    for case in cases() {
        for [la, lb] in [[0.5f32, 2.0], [2.0, 0.5], [1.0, 1.0], [4.0, 1.0]] {
            let node = ball(la)
                .smooth_union_ramp(ball(lb), case.data)
                .expect("in range");
            let want = case.slope_bound(f64::from(la), f64::from(lb));
            let got = f64::from(eval_lipschitz(&node));
            assert!(
                got >= want * (1.0 - 1e-6) && got <= want * (1.0 + 1e-5),
                "{} over {la} and {lb}: {got}, expected {want}",
                case.name
            );
            compared += 1;
        }
    }
    assert_eq!(compared, 16);
}

#[test]
fn the_interval_of_a_box_contains_the_values() {
    let mut rng = Rng(0x1e09);
    let mut tallies: Vec<Tally> = SEAMS.iter().map(|_| Tally::default()).collect();
    let mut before = Tally::default();
    for case in cases() {
        let node = case.node();
        for _ in 0..600 {
            let half = 10f64.powf(rng.within(-2.0, -0.4));
            let c = rng.point(case.centre, 1.2).as_dvec3();
            let (lo, hi) = ((c - half).as_vec3(), (c + half).as_vec3());
            let mut points: Vec<Vec3> = Vec::new();
            for x in [lo.x, hi.x] {
                for y in [lo.y, hi.y] {
                    for z in [lo.z, hi.z] {
                        points.push(Vec3::new(x, y, z));
                    }
                }
            }
            points.extend((0..12).map(|_| rng.point(c, half).clamp(lo, hi)));
            let ats: Vec<At> = points.iter().map(|p| case.at(*p)).collect();
            let got = eval_interval(&node, Vec3Interval::from_bounds(lo, hi));
            let (from, to) = (f64::from(got.lo), f64::from(got.hi));
            let ok = points.iter().all(|p| {
                let (v, t) = (f64::from(eval(&node, *p)), case.tolerance(*p));
                v >= from - t && v <= to + t
            });
            for (i, tally) in tallies.iter_mut().enumerate() {
                let sides = ats.iter().filter(|at| seams_at(at)[i] < 0.0).count();
                if sides > 0 && sides < ats.len() {
                    tally.check(ok, || format!("{}, [{lo}, {hi}]: {got:?}", case.name));
                }
            }
            // a box before the place ramp holds the first width only, and no move
            if ats[..8].iter().all(|at| at.place < -1e-3) {
                let lowest = ats[..8]
                    .iter()
                    .fold(f64::MAX, |l, at| l.min(at.a).min(at.b));
                let least = lowest - 3.0 / 16.0 * f64::from(case.data.k0) - 1e-5;
                before.check(ok && from >= least, || {
                    format!("{}, [{lo}, {hi}]: {got:?}, least {least}", case.name)
                });
            }
        }
    }
    for (name, tally) in SEAMS.iter().zip(tallies) {
        tally.finish(&format!("interval, {name}"), 100);
    }
    before.finish("interval, before the ramp", 50);
}

// === O10, O14: the stored form, refusals ===

/// The node of [`cases`] whose stored text the tests change
fn sample() -> SdfNode {
    cases()[0].node()
}

fn stored(node: &SdfNode) -> String {
    serde_json::to_string(node).expect("write")
}

/// `text` with the value at `path` below the node's `ramp` replaced; `root` leads to the node
fn with_field(text: &str, root: &[&str], path: &[&str], value: &serde_json::Value) -> String {
    let mut tree: serde_json::Value = serde_json::from_str(text).expect("read");
    let mut at = &mut tree;
    for key in root.iter().chain(&["SmoothUnionRamp", "ramp"]).chain(path) {
        at = at
            .get_mut(*key)
            .unwrap_or_else(|| panic!("no {key} on the way to {path:?}"));
    }
    *at = value.clone();
    tree.to_string()
}

struct Refusal {
    path: Vec<&'static str>,
    value: serde_json::Value,
    error: SmoothUnionRampError,
}

/// One stored value per way a parameter can be out of range. The other parameters are those of
/// [`sample`]: `k0` 0.1, `k1` 0.6
fn refusals() -> Vec<Refusal> {
    use serde_json::json;
    use SmoothUnionRampError as E;
    let mut all = Vec::new();
    let mut add = |path: &[&'static str], value: serde_json::Value, error: E| {
        all.push(Refusal {
            path: path.to_vec(),
            value,
            error,
        });
    };
    add(&["k0"], json!(-0.1), E::Width);
    add(&["k0"], json!(0.7), E::Width);
    add(&["k1"], json!(0.05), E::Width);
    add(&["k1"], json!(1e39), E::Width);
    add(&["k1"], json!(1.0001e30), E::Range);
    add(&["share"], json!(-0.01), E::Share);
    add(&["share"], json!(1.01), E::Share);
    add(&["cut"], json!(-0.01), E::Cut);
    add(&["cut"], json!(1.01), E::Cut);
    for ramp in ["place", "back", "fade"] {
        add(&[ramp, "direction"], json!([0.0, 0.0, 0.0]), E::Ramp);
        add(&[ramp, "direction"], json!([1e39, 0.0, 0.0]), E::Ramp);
        add(&[ramp, "to"], json!(-5.0), E::Ramp);
        add(&[ramp, "to"], json!(1.0001e30), E::Range);
        add(&[ramp, "point"], json!([1e17, 1e17, 1e17]), E::Range);
    }
    all
}

#[test]
fn the_stored_form_is_the_parameters() {
    let mut rng = Rng(0x5703);
    let mut compared = 0;
    for case in cases() {
        let node = case.node();
        let text = stored(&node);
        let tree: serde_json::Value = serde_json::from_str(&text).expect("read");
        let keys = |v: &serde_json::Value| {
            let mut keys: Vec<String> = v.as_object().expect("an object").keys().cloned().collect();
            keys.sort_unstable();
            keys.join(" ")
        };
        let ramp = &tree["SmoothUnionRamp"]["ramp"];
        assert_eq!(keys(ramp), "back cut fade k0 k1 place share");
        for part in ["place", "back", "fade"] {
            assert_eq!(keys(&ramp[part]), "direction from point to");
        }
        let back: SdfNode = serde_json::from_str(&text).expect("loads");
        for _ in 0..300 {
            let p = rng.point(case.centre, 1.5);
            assert_eq!(eval(&back, p).to_bits(), eval(&node, p).to_bits(), "{p}");
            compared += 1;
        }
    }
    assert_eq!(compared, 1200);
}

#[test]
fn a_stored_parameter_out_of_range_is_refused_by_name() {
    let text = stored(&sample());
    assert!(serde_json::from_str::<SdfNode>(&text).is_ok(), "{text}");
    let mut tally = Tally::default();
    for r in refusals() {
        let changed = with_field(&text, &[], &r.path, &r.value);
        let said = match serde_json::from_str::<SdfNode>(&changed) {
            Ok(_) => "it loads".to_owned(),
            Err(e) => e.to_string(),
        };
        tally.check(said.contains(&r.error.to_string()), || {
            format!("{:?} = {}: {said}, expected {}", r.path, r.value, r.error)
        });
    }
    tally.finish("stored refusals", 24);
}

#[test]
fn the_json_check_names_the_node_and_refuses_each_parameter() {
    assert!(schema_summary().contains("SmoothUnionRamp"));
    let text = serde_json::to_string(&SdfTree::new(sample())).expect("write");
    let (tree, _) = validate_sdf_json(&text).expect("accepted").into_parts();
    assert_eq!(format!("{:?}", tree.root), format!("{:?}", sample()));

    let mut tally = Tally::default();
    for r in refusals() {
        let changed = with_field(&text, &["root"], &r.path, &r.value);
        let said = validate_sdf_json(&changed).map_or_else(|e| e, |_| "accepted".to_owned());
        tally.check(said.contains(&r.error.to_string()), || {
            format!("{:?} = {}: {said}, expected {}", r.path, r.value, r.error)
        });
    }
    // the children are looked at too, both of them
    for bad_first in [true, false] {
        let (good, bad) = (SdfNode::sphere(1.0), SdfNode::sphere(-2.0));
        let (a, b) = if bad_first { (bad, good) } else { (good, bad) };
        let node = a.smooth_union_ramp(b, cases()[0].data).expect("in range");
        let text = serde_json::to_string(&SdfTree::new(node)).expect("write");
        let said = validate_sdf_json(&text).map_or_else(|e| e, |_| "accepted".to_owned());
        tally.check(said.contains("Sphere radius must be positive"), || {
            format!("bad child, first {bad_first}: {said}")
        });
    }
    tally.finish("refused by the JSON check", 26);
}

/// Each limit from both sides, and values that are not numbers, which JSON cannot hold
#[test]
fn the_constructor_refuses_what_is_out_of_range() {
    use SmoothUnionRampError as E;
    let good = cases()[0].data;
    let unit = span(Vec3::ZERO, Vec3::X, 0.0, 1.0);
    let set = |change: &dyn Fn(&mut SmoothUnionRampData)| {
        let mut d = good;
        change(&mut d);
        SdfNode::sphere(1.0)
            .smooth_union_ramp(SdfNode::sphere(1.0), d)
            .err()
    };
    let place = |s: RampSpan| set(&|d| d.place = s);
    let to = |to: f32| place(RampSpan { to, ..unit });
    let at = |x: f32| {
        place(RampSpan {
            point: Vec3::new(x, 0.0, 0.0),
            ..unit
        })
    };
    let along = |x: f32| {
        place(RampSpan {
            direction: Vec3::new(x, 0.0, 0.0),
            ..unit
        })
    };
    let widths = |k0: f32, k1: f32| {
        set(&|d| {
            d.k0 = k0;
            d.k1 = k1;
        })
    };
    let share = |v: f32| set(&|d| d.share = v);
    let cut = |v: f32| set(&|d| d.cut = v);
    let table = [
        ("as it is", set(&|_| ()), None),
        ("no widths", widths(0.0, 0.0), None),
        ("widest", widths(0.1, 1e30), None),
        ("too wide", widths(0.1, 1e30f32.next_up()), Some(E::Range)),
        ("both too wide", widths(2e30, 2e30), Some(E::Range)),
        ("k0 below 0", widths(-0.1, 0.6), Some(E::Width)),
        ("k1 below k0", widths(0.6, 0.1), Some(E::Width)),
        ("k0 not a number", widths(f32::NAN, 0.6), Some(E::Width)),
        ("k1 not a number", widths(0.1, f32::NAN), Some(E::Width)),
        ("k1 infinite", widths(0.1, f32::INFINITY), Some(E::Width)),
        ("share 0", share(0.0), None),
        ("share 1", share(1.0), None),
        ("share over 1", share(1f32.next_up()), Some(E::Share)),
        ("share not a number", share(f32::NAN), Some(E::Share)),
        ("cut 0", cut(0.0), None),
        ("cut 1", cut(1.0), None),
        ("cut over 1", cut(1f32.next_up()), Some(E::Cut)),
        ("cut not a number", cut(f32::NAN), Some(E::Cut)),
        ("empty ramp", to(0.0), Some(E::Ramp)),
        ("end not a number", to(f32::NAN), Some(E::Ramp)),
        ("shortest", to(1.0001e-15), None),
        ("too short", to(0.9999e-15), Some(E::Range)),
        ("longest", to(0.9999e30), None),
        ("too long", to(1.0001e30), Some(E::Range)),
        ("farthest", at(0.9999e15), None),
        ("too far", at(1.0001e15), Some(E::Range)),
        ("farthest behind", at(-0.9999e15), None),
        ("too far behind", at(-1.0001e15), Some(E::Range)),
        ("point not a number", at(f32::NAN), Some(E::Range)),
        ("direction not a number", along(f32::NAN), Some(E::Ramp)),
        ("direction not a unit vector", along(1e-30), None),
    ];
    let mut tally = Tally::default();
    for (name, got, want) in table {
        tally.check(got == want, || {
            format!("{name}: {got:?}, expected {want:?}")
        });
    }
    tally.finish("limits", 31);
}

/// The largest parameters give numbers
#[test]
fn the_ends_of_the_range_give_numbers() {
    let long = span(Vec3::ZERO, Vec3::X, 0.0, 0.9999e30);
    let short = span(Vec3::ZERO, Vec3::X, 0.0, 1.0001e-15);
    let mut compared = 0;
    for ramp in [long, short] {
        for (k0, k1) in [(0.0, 0.0), (0.0, 1e30), (1e30, 1e30), (0.0, 1e-44)] {
            let data = SmoothUnionRampData {
                k0,
                k1,
                share: 1.0,
                cut: 1.0,
                place: ramp,
                back: ramp,
                fade: ramp,
            };
            let node = SdfNode::plane(Vec3::X, 0.0)
                .smooth_union_ramp(SdfNode::plane(Vec3::Y, 0.0), data)
                .expect("in range");
            for x in [-1e6f32, -1.0, -1e-15, 0.0, 5e-16, 1.0, 1e6] {
                let v = eval(&node, Vec3::new(x, 0.5, 0.0));
                assert!(v.is_finite(), "{data:?} at {x}: {v}");
                compared += 1;
            }
            // 1e30 over 1e-15 is more than f32 holds: the bound is then infinite, and still a bound
            assert!(eval_lipschitz(&node) >= 1.0, "{data:?}");
        }
    }
    assert_eq!(compared, 56);
}

/// The paths without a law for the node say so, with its name
#[test]
fn the_paths_without_the_node_refuse_it_by_name() {
    let node = sample();
    let is_named = |e: &CompileError| matches!(e, CompileError::UnsupportedPrimitive(n) if n == "SmoothUnionRamp");
    let mut compared = 0;

    // every bytecode evaluator, SIMD and the refit included, starts from this
    for tree in [node.clone(), node.clone().translate(1.0, 0.0, 0.0)] {
        let e = CompiledSdf::try_compile(&tree).expect_err("refused");
        assert!(is_named(&e), "bytecode: {e}");
        compared += 1;
    }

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
            matches!(&e, JitError::UnsupportedNode(n) if n == "SmoothUnionRamp"),
            "JIT: {e}"
        );
        compared += 1;
    }
    println!("refused by name: {compared} paths");
    assert!(compared >= 2);
}

/// A patch reaches either child
#[test]
fn a_patch_changes_either_child() {
    let case = &cases()[0];
    let old = case.node();
    let [a, b] = case.children.clone();
    let moved = SdfNode::plane(Vec3::new(0.3, 1.0, 0.0), 0.05);
    let mut compared = 0;
    let second = a
        .smooth_union_ramp(moved.clone(), case.data)
        .expect("in range");
    let first = moved.smooth_union_ramp(b, case.data).expect("in range");
    for (child, new) in [(0, first), (1, second)] {
        let patch = tree_diff(&old, &new);
        // the changed child alone: a patch that replaces the whole node would apply as well
        assert!(
            matches!(&patch.ops[..], [DiffOp::Replace { path, .. }] if path[..] == [child]),
            "child {child}: {:?}",
            patch.ops
        );
        let got = apply_patch(&old, &patch).expect("applies");
        assert_eq!(format!("{got:?}"), format!("{new:?}"));
        compared += 1;
    }
    assert_eq!(compared, 2);
}

// === O11: one evaluation per child ===

/// 24 nodes, each the second child of the next, round a ball with a radius found nowhere else
fn nested() -> SdfNode {
    let case = &cases()[0];
    (0..24).fold(SdfNode::sphere(0.328_125), |inner, _| {
        case.children[0]
            .clone()
            .smooth_union_ramp(inner, case.data)
            .expect("in range")
    })
}

/// One evaluation per child is 24 steps, two are 16 million: 1000 points take either far less than
/// the limit or many times more
#[test]
fn a_child_is_evaluated_once() {
    let node = nested();
    let case = &cases()[0];
    let mut rng = Rng(0x0b0b);
    let start = std::time::Instant::now();
    let mut compared = 0;
    for _ in 0..1000 {
        let p = rng.point(DVec3::ZERO, 1.0);
        let v = eval(&node, p);
        assert!(v.is_finite(), "{p}: {v}");
        assert_eq!(eval_scaled(&node, p).0.to_bits(), v.to_bits(), "{p}");
        let got = eval_interval(&node, Vec3Interval::from_bounds(p, p + 0.01));
        let t = 24.0 * case.tolerance(p) as f32;
        assert!(got.lo - t <= v && v <= got.hi + t, "{p}: {v}, {got:?}");
        assert!(eval_lipschitz(&node) >= 1.0);
        compared += 1;
        assert!(start.elapsed().as_secs() < 10, "{compared} points in 10 s");
    }
    assert_eq!(compared, 1000);
}

/// O7 in the source text: a guard put back to `k > 0` changes no value where the arithmetic drops a
/// NaN or flushes small numbers, so the comparison itself is looked for in every language
#[test]
fn the_guard_against_the_smallest_widths_is_in_every_language() {
    let texts = [
        (
            "cpu",
            include_str!("../src/operations/smooth_union_ramp.rs"),
            "k >= f32::MIN_POSITIVE && x < k",
        ),
        (
            "glsl",
            include_str!("../src/compiled/glsl/transpiler.rs"),
            "if (k >= 1.1754944e-38 && x < k)",
        ),
        (
            "hlsl",
            include_str!("../src/compiled/hlsl/transpiler.rs"),
            "if (k >= 1.1754944e-38 && x < k)",
        ),
        (
            "wgsl",
            include_str!("../src/compiled/wgsl/transpiler.rs"),
            "if (k >= 1.1754944e-38 && x < k)",
        ),
    ];
    for (language, text, guard) in texts {
        assert_eq!(text.matches(guard).count(), 1, "{language}: {guard}");
    }
    assert_eq!(
        "1.1754944e-38".parse::<f32>().map(f32::to_bits),
        Ok(f32::MIN_POSITIVE.to_bits())
    );
}

#[cfg(any(feature = "glsl", feature = "hlsl", feature = "gpu"))]
#[test]
fn a_child_is_written_once() {
    let node = nested();
    let mut texts: Vec<(&str, String)> = Vec::new();
    #[cfg(feature = "glsl")]
    {
        use alice_sdf::compiled::{GlslShader, GlslTranspileMode};
        let text = GlslShader::transpile(&node, GlslTranspileMode::Hardcoded).source;
        texts.push(("glsl", text));
    }
    #[cfg(feature = "hlsl")]
    {
        use alice_sdf::compiled::{HlslShader, HlslTranspileMode};
        let text = HlslShader::transpile(&node, HlslTranspileMode::Hardcoded).source;
        texts.push(("hlsl", text));
    }
    #[cfg(feature = "gpu")]
    {
        use alice_sdf::compiled::{TranspileMode, WgslShader};
        let text = WgslShader::transpile(&node, TranspileMode::Hardcoded).source;
        texts.push(("wgsl", text));
    }
    for (language, text) in &texts {
        assert_eq!(text.matches("0.328125").count(), 1, "{language}: the ball");
        // the helper's definition, then one call per node
        let calls = text.matches("alice_union_ramp(").count();
        assert_eq!(calls, 1 + 24, "{language}: calls");
        println!("{language}: 24 nodes, the innermost child once");
    }
    assert!(!texts.is_empty());
}

// === O12: gradient ===

impl Case {
    /// The gradient of the closed form, and its error in f32: the errors of the ramps' slopes
    /// (`S'` turns at most by 6 per unit), of the width, of the move and of the children's weights
    /// (whose slope in `q` is at most 3/4), carried through the products
    fn gradient(&self, p: Vec3) -> (DVec3, f64) {
        let at = self.at(p);
        let p = p.as_dvec3();
        let [k0, k1, share, cut] = self.widths();
        let wider = k1 - k0;
        let lines = self.lines();
        let [place, back, fade] = lines;
        let kept = 1.0 - cut * step(at.back);
        let of_k = place.g * (wider * kept * step_slope(at.place))
            - back.g * (wider * cut * step(at.place) * step_slope(at.back));
        let left = 1.0 - step(at.fade);
        let of_s = of_k * (share * left) - fade.g * (share * (at.k - k0) * step_slope(at.fade));
        let [ga, gb] = self.planes.map(|(n, _)| n);
        let moved = gb + of_s;

        let [ep, eb, ef] = lines.map(|l| l.step_error(p));
        let [sp, sb, sf] = lines.map(|l| 30.0 * U * l.size(p) + 8.0 * U);
        let [lp, lb, lf] = lines.map(|l| l.g.length());
        let slope = 1.5 * wider * (lp + cut * lb);
        let (e_k, e_s) = self.place_errors(p);
        let e_of_k =
            wider * (lp * (sp + 1.5 * cut * eb) + cut * lb * (1.5 * ep + sb)) + 8.0 * U * slope;
        let e_of_s = share
            * (e_of_k
                + slope * ef
                + lf * (1.5 * e_k + wider * sf)
                + 8.0 * U * (slope + 1.5 * wider * lf));

        let nearer_first = at.a <= at.b + at.s;
        if at.x >= at.k {
            let g = if nearer_first { ga } else { moved };
            return (g, e_of_s + 16.0 * U * (1.0 + of_s.length() + slope));
        }
        let t = at.x / at.k;
        let q = 1.0 - t;
        let far = q * q * (3.0 - q) / 4.0;
        let (wa, wb) = if nearer_first {
            (1.0 - far, far)
        } else {
            (far, 1.0 - far)
        };
        let deepens = 3.0 / 16.0 * (1.0 - t * t).powi(2);
        let g = ga * wa + moved * wb - of_k * deepens;
        let [ea, eb] = self.child_errors(p);
        let e_q = (ea + eb + e_s + e_k) / at.k + 4.0 * U;
        // d/dt of (3/16)(1 - t²)² is at most 0.29
        let e = 0.75 * e_q * (2.0 + of_s.length())
            + e_of_s
            + 0.29 * e_q * slope
            + 3.0 / 16.0 * e_of_k
            + 16.0 * U * (2.0 + of_s.length() + slope);
        (g, e)
    }
}

#[test]
fn the_gradient_is_the_closed_form() {
    let b = batch();
    let trees = b.trees();
    let mut tallies: Vec<Tally> = RULES.iter().map(|_| Tally::default()).collect();
    for t in &b.trials {
        let case = &b.cases[t.case];
        // O1 to O4, where the weights' error, which grows as 1 / k, still leaves a bound of use
        if t.rule > 3 || case.at(t.p).k < 0.01 {
            continue;
        }
        let (want, e) = case.gradient(t.p);
        assert!(e < 1e-2, "{} at {}: no usable bound, {e}", case.name, t.p);
        let got = eval_gradient(&trees[t.case], t.p).as_dvec3();
        tallies[t.rule].check((got - want).length() <= e, || {
            format!("{} at {}: {got}, expected {want} ± {e:.1e}", case.name, t.p)
        });
    }
    for (i, tally) in tallies.into_iter().enumerate().take(4) {
        tally.finish(&format!("gradient, {}", RULES[i]), 200);
    }
}

// === O13: material and rest point ===

/// How far the first child is posed along its own surface
const POSED: f32 = 2.0;

/// Points clear of every tie, those with `b < a < b + s` first, and which child is nearer there
struct Choice {
    node: SdfNode,
    /// the first child's pose, along its surface
    offset: Vec3,
    /// each point, and whether the first child is the nearer one after the move
    points: Vec<(Vec3, bool)>,
    /// how many of them have `b < a < b + s`
    #[cfg_attr(
        not(feature = "gpu"),
        allow(dead_code, reason = "read by the GPU test")
    )]
    turned: usize,
}

impl Choice {
    fn rest_point(&self, p: Vec3, first: bool) -> Vec3 {
        if first {
            p - self.offset
        } else {
            p
        }
    }
}

fn choices() -> Vec<Choice> {
    let mut rng = Rng(0x3a7e);
    let mut out = Vec::new();
    for case in cases().into_iter().filter(|c| c.data.share > 0.0) {
        let [a, b] = case.children.clone();
        let offset = case.planes[0].0.as_vec3().any_orthonormal_vector() * POSED;
        let first = a.rigid_pose(Quat::IDENTITY, offset).with_material(7);
        let node = first
            .smooth_union_ramp(b.with_material(9), case.data)
            .expect("in range");
        let (mut points, mut plain) = (Vec::new(), Vec::new());
        for _ in 0..20_000 {
            let p = rng.point(case.centre, 1.2);
            let at = case.at(p);
            let clear = (at.a - at.b).abs().min((at.a - at.b - at.s).abs()) > 1e-3;
            if clear && at.b < at.a && at.a < at.b + at.s {
                points.push((p, true));
            } else if clear && plain.len() < 400 {
                plain.push((p, at.a < at.b));
            }
        }
        let turned = points.len();
        assert!(turned >= 100, "{}: {turned} points", case.name);
        points.extend(plain);
        out.push(Choice {
            node,
            offset,
            points,
            turned,
        });
    }
    assert_eq!(out.len(), 3);
    out
}

#[test]
fn the_material_is_that_of_the_nearer_child_after_the_move() {
    let mut tally = Tally::default();
    for c in choices() {
        for (p, first) in &c.points {
            let got = eval_material(&c.node, *p);
            let want = if *first { 7 } else { 9 };
            tally.check(got == want, || format!("{p}: {got}, expected {want}"));
        }
    }
    tally.finish("material", 1500);
}

/// More than the pose's subtraction and a GPU's rotation by the identity can be off, and far less
/// than [`POSED`]
const REST_ERROR: f32 = 1e-5;

#[test]
fn the_rest_point_is_that_of_the_nearer_child_after_the_move() {
    let mut tally = Tally::default();
    for c in choices() {
        for (p, first) in &c.points {
            let want = c.rest_point(*p, *first);
            let got = eval_rest_point(&c.node, *p);
            let ok = got.is_some_and(|g| (g - want).length() <= REST_ERROR);
            tally.check(ok, || format!("{p}: {got:?}, expected {want}"));
        }
    }
    tally.finish("rest point", 1500);
}

/// `expression` of `p` over the module of `shader` and `more`, at the points; nothing without a GPU
#[cfg(feature = "gpu")]
fn wgsl_values(
    mut shader: alice_sdf::compiled::WgslShader,
    more: &str,
    expression: &str,
    points: &[Vec3],
) -> Option<Vec<f32>> {
    use alice_sdf::compiled::{GpuError, GpuEvaluator};
    shader.source = shader.source.replace("fn sdf_eval(", "fn sdf_eval_d(");
    shader.source.push_str(&format!(
        "\n{more}\nfn sdf_eval(p: vec3<f32>) -> f32 {{ return {expression}; }}\n"
    ));
    match GpuEvaluator::from_shader(&shader) {
        Ok(gpu) => Some(gpu_batches::eval_in_batches(&gpu, points).expect("evaluated")),
        Err(GpuError::NoAdapter) => {
            assert!(
                std::env::var_os("ALICE_SDF_REQUIRE_GPU").is_none(),
                "ALICE_SDF_REQUIRE_GPU is set but no adapter was found"
            );
            println!("wgsl: NOT RUN, no GPU adapter");
            None
        }
        Err(e) => panic!("{expression}: {e}"),
    }
}

#[cfg(feature = "gpu")]
#[test]
fn the_wgsl_rest_point_is_that_of_the_nearer_child_after_the_move() {
    use alice_sdf::compiled::{TranspileMode, WgslShader};
    let mut tally = Tally::default();
    for c in choices() {
        let points: Vec<Vec3> = c.points.iter().map(|p| p.0).collect();
        for axis in 0..3 {
            let shader = WgslShader::transpile_with_rest_point(&c.node, TranspileMode::Hardcoded)
                .unwrap_or_else(|e| panic!("rest point: {e}"));
            let expression = format!("sdf_eval_rest(p)[{axis}]");
            let Some(got) = wgsl_values(shader, "", &expression, &points) else {
                return;
            };
            assert_eq!(got.len(), points.len());
            for ((p, first), got) in c.points.iter().zip(got) {
                let want = c.rest_point(*p, *first)[axis];
                tally.check((got - want).abs() <= REST_ERROR, || {
                    format!("{p}, axis {axis}: {got}, expected {want}")
                });
            }
        }
    }
    tally.finish("wgsl rest point", 4500);
}

/// The WGSL material function evaluates every part with a material at the point it is given and takes
/// the nearest: it does not walk the tree, so no node above a part changes the choice
#[cfg(feature = "gpu")]
#[test]
#[ignore = "known defect: SDF-WGSL-MATERIAL-UNDER-NODES-001: sdf_eval_material compares the parts with a material at the root point, without the transforms and blends above them, so at b < a < b + s it gives the second child's id and eval_material the first's"]
fn the_wgsl_material_is_that_of_the_nearer_child_after_the_move() {
    use alice_sdf::compiled::{TranspileMode, WgslShader};
    let mut tally = Tally::default();
    for c in choices() {
        let points: Vec<Vec3> = c.points[..c.turned].iter().map(|p| p.0).collect();
        let mode = TranspileMode::Hardcoded;
        let text = WgslShader::transpile_material(&c.node, mode);
        assert!(text.contains("fn sdf_eval_material("), "both ids are found");
        let shader = WgslShader::transpile(&c.node, mode);
        let Some(got) = wgsl_values(shader, &text, "sdf_eval_material(p)", &points) else {
            return;
        };
        assert_eq!(got.len(), points.len());
        for (p, got) in points.iter().zip(got) {
            let want = eval_material(&c.node, *p);
            tally.check(got == want as f32, || {
                format!("{p}: shader {got}, CPU {want}")
            });
        }
    }
    tally.finish("wgsl material", 300);
}
