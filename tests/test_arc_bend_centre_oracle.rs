//! Arc bend round the arc's centre: the value itself in every shader language, and the rest point
//! of the WGSL text.
//!
//! The expected value is the value law written in polar coordinates round the centre, in f64. The
//! shapes of `test_arc_bend_oracle.rs` stay short of the centre, so the three rules there (the cut
//! at the centre, the distance to the centre line behind it, the height in the straight part not
//! taken) decide nothing in a shader. Here each of them has to decide points.
//!
//! Tolerance, with `u = 2^-24`, `P` the largest coordinate, `L` the length and `κ` the curvature:
//! `u(P(65 + 5κP) + 45L)`, the sum of the frame, the child, the value law and a shader's own arc
//! tangent, division and square root.
//!
//! Author: Moroya Sakamoto
#![allow(
    clippy::disallowed_methods,
    reason = "test code: the platform libm serves as an independent reference"
)]

#[path = "common/field_shaders.rs"]
mod field_shaders;
#[cfg(feature = "gpu")]
#[path = "common/gpu_batches.rs"]
mod gpu_batches;

use std::f64::consts::{FRAC_PI_2, TAU};

use alice_sdf::eval::eval;
use alice_sdf::transforms::ArcBend;
use alice_sdf::SdfNode;
use field_shaders::{Job, Run};
use glam::{Quat, Vec3};

const U: f64 = 1.0 / 16_777_216.0;
const REACH: f64 = 4.0;
const CUT: usize = 0;
const CENTRE: usize = 1;
const OTHER: usize = 2;

/// Deterministic numbers in [0, 1)
struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A child whose distance is known: a ball, or a tube along the child's line
#[derive(Clone, Copy)]
struct Child {
    /// Position along the line, `None` for the tube
    s: Option<f64>,
    n: f64,
    radius: f64,
}

impl Child {
    fn node(self) -> SdfNode {
        let r = self.radius as f32;
        match self.s {
            Some(s) => SdfNode::sphere(r).translate(s as f32, self.n as f32, 0.0),
            // the primitive runs along y
            None => SdfNode::infinite_cylinder(r)
                .rotate(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2))
                .translate(0.0, self.n as f32, 0.0),
        }
    }

    fn distance(self, s: f64, n: f64, z: f64) -> f64 {
        let along = self.s.map_or(0.0, |c| s - c);
        along.hypot(n - self.n).hypot(z) - self.radius
    }
}

struct Expected {
    value: f64,
    rest: [f64; 3],
    /// Which of the three rules decided the value
    by: [bool; 3],
    /// How far the point is from where the rest point jumps
    #[cfg(feature = "gpu")]
    jump: f64,
}

/// The value law from the angle and the distance round the centre. The bend starts at the origin,
/// runs along x and turns towards y
fn expected(length: f64, angle: f64, child: Child, p: [f64; 3]) -> Expected {
    let big = length / angle;
    let [x, y, z] = p;
    let r = x.hypot(y - big);
    // from the start of the arc, 0 to a full turn
    let turn = x.atan2(big - y).rem_euclid(TAU);
    // height and depth in the straight part before the arc, and in the one after it
    let (n0, a0) = (big - r * turn.cos(), -r * turn.sin());
    let (n1, a1) = (big - r * (turn - angle).cos(), r * (turn - angle).sin());
    let (before, after) = (a0 >= 0.0, a1 >= 0.0);
    let (s, n, depth) = if before && (!after || n0 <= n1) {
        (-a0, n0, a0)
    } else if after {
        (length + a1, n1, a1)
    } else {
        (turn * big, big - r, 0.0)
    };
    let mut by = [false; 3];
    let inside = child.distance(s, n, z);
    let f = inside.max(n - big);
    by[CUT] = f > inside;
    let mut value = if n >= big {
        by[CENTRE] = r < f;
        f.min(r)
    } else {
        let free = (r - big).max(depth).max(0.0);
        let more = (f.abs() - free).max(0.0);
        (f.abs().min(free) + (r - free) * more / (big + more)).copysign(f)
    };
    if before && after {
        let other = n0.max(n1) - big;
        by[OTHER] = other < value;
        value = value.min(other);
    }
    Expected {
        value,
        rest: [s, n, z],
        by,
        #[cfg(feature = "gpu")]
        jump: if before && after {
            (n0 - n1).abs()
        } else {
            f64::INFINITY
        },
    }
}

struct Scene {
    length: f64,
    angle: f64,
    child: Child,
}

impl Scene {
    fn node(&self) -> SdfNode {
        let bend = ArcBend::new(
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y,
            self.length as f32,
            self.angle as f32,
        )
        .expect("the bend is in range");
        self.child.node().arc_bend_cut_at_centre(bend)
    }

    fn tolerance(&self) -> f64 {
        let k = self.angle / self.length;
        U * (REACH * (65.0 + 5.0 * k * REACH) + 45.0 * self.length)
    }
}

fn scenes() -> Vec<Scene> {
    let mut out = Vec::new();
    // f32 numbers, so that the reference gets the ones the node gets
    for angle in [0.5f32, std::f32::consts::FRAC_PI_2, 2.0, 2.5, 3.1] {
        for length in [1.0, 0.5] {
            let angle = f64::from(angle);
            let big = length / angle;
            let k = big.min(1.0);
            for (s, n, radius) in [
                (None, 0.0, 0.3 * k),
                (Some(0.2 * length), 0.3 * k, 0.5 * k),
                // reaches past the centre
                (Some(0.3 * length), big - 0.1 * k, 0.5 * k),
            ] {
                let near = |v: f64| f64::from(v as f32);
                let child = Child {
                    s: s.map(near),
                    n: near(n),
                    radius: near(radius),
                };
                out.push(Scene {
                    length,
                    angle,
                    child,
                });
            }
        }
    }
    out
}

/// Points round the centre and, a third of them, anywhere
fn jobs(scenes: &[Scene]) -> Vec<Job> {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::new();
    for (i, scene) in scenes.iter().enumerate() {
        let big = scene.length / scene.angle;
        for j in 0..600 {
            let a = TAU * rng.unit();
            let z = (2.0 * rng.unit() - 1.0) * big.min(1.0);
            let (r, centre) = if j % 3 == 0 {
                (3.5 * rng.unit(), 0.0)
            } else {
                (1.5 * big.min(1.0) * rng.unit(), big)
            };
            let p = Vec3::new(
                (r * a.sin()) as f32,
                (centre - r * a.cos()) as f32,
                z as f32,
            );
            if p.length() < REACH as f32 {
                out.push((i, p));
            }
        }
    }
    out
}

fn wide(p: Vec3) -> [f64; 3] {
    p.to_array().map(f64::from)
}

fn check(path: &str, scenes: &[Scene], jobs: &[Job], values: &[f32]) {
    assert_eq!(values.len(), jobs.len(), "{path}: one value per point");
    let (mut failed, mut worst, mut first) = (0, 0.0f64, String::new());
    let mut by = [0usize; 3];
    for ((i, p), v) in jobs.iter().zip(values) {
        let scene = &scenes[*i];
        let want = expected(scene.length, scene.angle, scene.child, wide(*p));
        for (n, b) in by.iter_mut().zip(want.by) {
            *n += usize::from(b);
        }
        let off = (f64::from(*v) - want.value).abs() / scene.tolerance();
        // a value that is not a number is a failure as well
        if off.is_nan() || off > 1.0 {
            failed += 1;
            if first.is_empty() {
                first = format!("scene {i}, {p}: {v:e}, expected {:e}", want.value);
            }
        } else {
            worst = worst.max(off);
        }
    }
    println!(
        "{path} round the centre: {} compared, {failed} failed, worst {worst:.2} of the tolerance; cut {}, centre {}, other part {}",
        jobs.len(),
        by[CUT],
        by[CENTRE],
        by[OTHER]
    );
    assert!(by.iter().all(|n| *n >= 100), "{path}: rules {by:?}");
    assert_eq!(failed, 0, "{path}: first {first}");
}

fn check_run(path: &str, scenes: &[Scene], jobs: &[Job], run: Run) {
    match run {
        Run::Values(v) => check(path, scenes, jobs, &v),
        Run::Skipped(why) => println!("{path} round the centre: NOT RUN, {why}"),
    }
}

#[test]
fn values_round_the_centre() {
    let scenes = scenes();
    let jobs = jobs(&scenes);
    let trees: Vec<SdfNode> = scenes.iter().map(Scene::node).collect();
    let values = jobs.iter().map(|(i, p)| eval(&trees[*i], *p)).collect();
    check_run("eval", &scenes, &jobs, Run::Values(values));
    #[cfg(feature = "glsl")]
    check_run(
        "glsl",
        &scenes,
        &jobs,
        field_shaders::glsl("centre_glsl", &trees, &jobs),
    );
    #[cfg(feature = "hlsl")]
    check_run(
        "hlsl",
        &scenes,
        &jobs,
        field_shaders::hlsl("centre_hlsl", &trees, &jobs),
    );
    #[cfg(feature = "blinkscript")]
    check_run(
        "blinkscript",
        &scenes,
        &jobs,
        field_shaders::blinkscript("centre_blink", &trees, &jobs),
    );
    #[cfg(feature = "gpu")]
    check_run("wgsl", &scenes, &jobs, field_shaders::wgsl(&trees, &jobs));
    #[cfg(all(feature = "msl", target_os = "macos"))]
    check_run("msl", &scenes, &jobs, field_shaders::msl(&trees, &jobs));
}

/// The rest point of the bend in WGSL. The translate that places the part is not undone
#[cfg(feature = "gpu")]
#[test]
fn the_wgsl_rest_point_is_the_unbent_point() {
    use alice_sdf::compiled::{GpuError, GpuEvaluator, TranspileMode, WgslShader};
    let mut compared = 0;
    for angle in [0.5f32, std::f32::consts::FRAC_PI_2, 2.5] {
        let scene = Scene {
            length: 1.0,
            angle: f64::from(angle),
            child: Child {
                s: Some(0.5),
                n: 0.0,
                radius: 0.125,
            },
        };
        let shader = WgslShader::transpile_with_rest_point(&scene.node(), TranspileMode::Hardcoded)
            .expect("the bend is followed");
        // clear of the centre and of the line where the rest point jumps
        let big = scene.length / scene.angle;
        let points: Vec<Vec3> = jobs(std::slice::from_ref(&scene))
            .into_iter()
            .map(|j| j.1)
            .filter(|p| {
                let q = wide(*p);
                let want = expected(scene.length, scene.angle, scene.child, q);
                q[0].hypot(q[1] - big) > 0.25 * big && want.jump > 1e-3
            })
            .collect();
        for axis in 0..3 {
            let mut one = shader.clone();
            one.source = one.source.replace("fn sdf_eval(", "fn sdf_eval_d(");
            one.source.push_str(&format!(
                "\nfn sdf_eval(p: vec3<f32>) -> f32 {{ return sdf_eval_rest(p)[{axis}]; }}\n"
            ));
            let gpu = match GpuEvaluator::from_shader(&one) {
                Ok(g) => g,
                Err(GpuError::NoAdapter) => {
                    assert!(
                        std::env::var_os("ALICE_SDF_REQUIRE_GPU").is_none(),
                        "ALICE_SDF_REQUIRE_GPU is set but no adapter was found"
                    );
                    println!("wgsl rest point: NOT RUN, no GPU adapter");
                    return;
                }
                Err(e) => panic!("WGSL rest point: {e}"),
            };
            let got = gpu_batches::eval_in_batches(&gpu, &points).expect("evaluated");
            for (p, v) in points.iter().zip(got) {
                let want = expected(scene.length, scene.angle, scene.child, wide(*p)).rest;
                // the position along the arc is known to the tolerance over q, q > 1/4 here
                let t = 4.0 * scene.tolerance();
                assert!(
                    (f64::from(v) - want[axis]).abs() <= t,
                    "angle {angle}, {p}, axis {axis}: {v}, expected {} ± {t:.1e}",
                    want[axis]
                );
                compared += 1;
            }
        }
    }
    println!("wgsl rest point: {compared} compared, 0 failed");
    assert!(compared > 1000, "{compared}");
}

/// The reference itself against points known without it
#[test]
fn the_reference_gives_the_known_points() {
    let child = Child {
        s: Some(0.5),
        n: 0.0,
        radius: 0.125,
    };
    // a quarter turn of length 1: the ball sits half way, at 45 degrees
    let big = 1.0 / FRAC_PI_2;
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let at = [big * half, big * (1.0 - half), 0.0];
    let e = expected(1.0, FRAC_PI_2, child, at);
    assert!((e.rest[0] - 0.5).abs() < 1e-12 && e.rest[1].abs() < 1e-12);
    assert!((e.value + 0.125 * big / (big + 0.125)).abs() < 1e-12);
    // one unit beyond the end, which runs along +y
    let e = expected(1.0, FRAC_PI_2, child, [big, big + 1.0, 0.0]);
    assert!((e.rest[0] - 2.0).abs() < 1e-12 && e.rest[1].abs() < 1e-12);
    // on the centre line
    let e = expected(1.0, FRAC_PI_2, child, [0.0, big, 0.0]);
    assert!(e.value.abs() < 1e-12);
}
