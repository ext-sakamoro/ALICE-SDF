//! Smooth union whose width runs along a direction: the value, slope, gradient, interval, material
//! and rest point against a second way of writing the law, in f64.
//!
//! The reference does not use the crate's form. The width is a mix `k0 (1 - M) + k1 M`, the ramp is
//! a square and its remainder, and the blend is the one-sided polynomial in `(b - a)/k`. Gradients
//! are differences of the reference.
//!
//! Tolerance, `u = 2^-24`, `R` the sum of the sizes of a ramp's terms: a ramp's smooth value is known
//! to `E = 7.5uR + 4u`, the width to `Δ(E_m + c E_n) + 6u k1`, the shift to `τ(E_k + Δ E_h) + 4uτΔ`,
//! the value to the children's own error, the shift's, 3/16 of the width's and `8u max(|v|, k1)`.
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

use alice_sdf::eval::{eval, eval_gradient, eval_material, eval_rest_point};
use alice_sdf::interval::{eval_interval, eval_lipschitz, Vec3Interval};
use alice_sdf::operations::{BlendMode, SmoothKernel};
use alice_sdf::SdfNode;
use field_shaders::{Job, Run};
use glam::Vec3;

const U: f64 = 1.0 / 16_777_216.0;
/// Below this a width counts as none
const LEAST: f64 = f32::MIN_POSITIVE as f64;
/// Least number of points a rule has to decide
const LEAST_POINTS: usize = 100;

type V = [f64; 3];
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn wide(p: Vec3) -> V {
    p.to_array().map(f64::from)
}

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn within(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
    fn direction(&mut self) -> Vec3 {
        loop {
            let v = Vec3::new(
                self.within(-1.0, 1.0) as f32,
                self.within(-1.0, 1.0) as f32,
                self.within(-1.0, 1.0) as f32,
            );
            if (0.3..1.0).contains(&v.length()) {
                return v.normalize();
            }
        }
    }
    fn point(&mut self, reach: f64) -> Vec3 {
        Vec3::new(
            self.within(-reach, reach) as f32,
            self.within(-reach, reach) as f32,
            self.within(-reach, reach) as f32,
        )
    }
}

/// From 0 at `from` to 1 at `to`, lengths along `along` measured from `at`
#[derive(Clone, Copy, Debug)]
struct Ramp {
    at: Vec3,
    along: Vec3,
    from: f32,
    to: f32,
}

impl Ramp {
    /// Position on the ramp, not cut, and the sum of the sizes of its terms
    fn place(&self, p: V) -> (f64, f64) {
        let d = wide(self.along);
        let size = dot(d, d).sqrt();
        let (from, len) = (
            f64::from(self.from),
            f64::from(self.to) - f64::from(self.from),
        );
        let at = wide(self.at);
        let terms: V = std::array::from_fn(|i| p[i] * d[i] / size / len);
        let e = -(dot(at, d) / size + from) / len;
        (
            terms.iter().sum::<f64>() + e,
            terms.iter().map(|t| t.abs()).sum::<f64>() + e.abs(),
        )
    }
    fn steepness(&self) -> f64 {
        1.5 / (f64::from(self.to) - f64::from(self.from))
    }
}

/// The cubic step as a square and what is left of it: exact for places next to 0
fn step(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t + 2.0 * t * t * (1.0 - t)
}
fn step_error(size: f64) -> f64 {
    7.5 * U * size + 4.0 * U
}

#[derive(Clone, Copy, Debug)]
struct Law {
    k0: f32,
    k1: f32,
    share: f32,
    cut: f32,
    width: Ramp,
    cut_back: Ramp,
    fade: Ramp,
}

/// What the law gives from the children's values, and which rules had a say
struct At {
    value: f64,
    k: f64,
    shift: f64,
    /// Tolerance, without the children's own
    error: f64,
    m: f64,
    n: f64,
    h: f64,
    blends: bool,
}

impl Law {
    fn at(&self, a: f64, b: f64, p: V) -> At {
        let [(rm, sm), (rn, sn), (rh, sh)] =
            [self.width, self.cut_back, self.fade].map(|r| r.place(p));
        let (m, n, h) = (step(rm), step(rn), step(rh));
        let (k0, k1) = (f64::from(self.k0), f64::from(self.k1));
        let (share, cut) = (f64::from(self.share), f64::from(self.cut));
        let mix = m - cut * m * n;
        let k = k0 * (1.0 - mix) + k1 * mix;
        let shift = share * (k1 - k0) * mix * step(1.0 - rh);
        let far = b + shift;
        let blends = k >= LEAST && (a - far).abs() < k;
        let value = if blends {
            let x = (far - a) / k;
            far - k * (x + 1.0) * (x + 1.0) * (3.0 - x * (x - 2.0)) / 16.0
        } else if a <= far {
            a
        } else {
            far
        };
        let d = k1 - k0;
        let ek = d * (step_error(sm) + cut * step_error(sn)) + 6.0 * U * k1;
        let es = share * (ek + d * step_error(sh)) + 4.0 * U * share * d;
        At {
            value,
            k,
            shift,
            error: es + 0.1875 * ek + 8.0 * U * value.abs().max(k1),
            m,
            n,
            h,
            blends,
        }
    }

    /// The bound of the slope for children of slope `la` and `lb`
    fn bound(&self, la: f64, lb: f64) -> f64 {
        let d = f64::from(self.k1) - f64::from(self.k0);
        let share = f64::from(self.share);
        let grow = d * (self.width.steepness() + f64::from(self.cut) * self.cut_back.steepness());
        let blended = la + grow * 3.0 / 16.0;
        let shifted = lb + grow * share.max(3.0 / 16.0) + share * d * self.fade.steepness();
        blended.max(shifted)
    }
}

/// Half space: `n.p - d`
#[derive(Clone, Copy, Debug)]
struct Half {
    n: Vec3,
    d: f32,
}
impl Half {
    fn node(self) -> SdfNode {
        // not `SdfNode::plane`: the normal is used as it is
        SdfNode::Plane {
            normal: self.n,
            distance: self.d,
        }
    }
    fn value(self, p: V) -> f64 {
        dot(wide(self.n), p) - f64::from(self.d)
    }
    fn error(self, p: V) -> f64 {
        let n = wide(self.n);
        4.0 * U
            * (n.iter().zip(p).map(|(a, b)| (a * b).abs()).sum::<f64>() + f64::from(self.d).abs())
    }
}

#[derive(Clone, Copy, Debug)]
struct Scene {
    a: Half,
    b: Half,
    law: Law,
}

impl Scene {
    fn node(&self) -> SdfNode {
        node(self.a.node(), self.b.node(), &self.law).expect("the law is in range")
    }
    fn at(&self, p: V) -> At {
        let mut at = self.law.at(self.a.value(p), self.b.value(p), p);
        at.error += self.a.error(p).max(self.b.error(p));
        at
    }
}

// ---------------------------------------------------------------------------------------------
// The only place that names the node's own API
// ---------------------------------------------------------------------------------------------
fn node(a: SdfNode, b: SdfNode, law: &Law) -> Result<SdfNode, String> {
    use alice_sdf::operations::{RampSpan, SmoothUnionRampData};
    let ramp = |r: Ramp| RampSpan {
        point: r.at,
        direction: r.along,
        from: r.from,
        to: r.to,
    };
    a.smooth_union_ramp(
        b,
        SmoothUnionRampData {
            k0: law.k0,
            k1: law.k1,
            share: law.share,
            cut: law.cut,
            place: ramp(law.width),
            back: ramp(law.cut_back),
            fade: ramp(law.fade),
        },
    )
    .map_err(|e| format!("{e:?}"))
}

fn some_ramp(rng: &mut Rng) -> Ramp {
    let along = rng.direction() * rng.within(0.5, 2.0) as f32;
    let len = rng.within(0.4, 1.5);
    let from = rng.within(-0.6, 0.2) as f32;
    Ramp {
        at: rng.point(0.2),
        along,
        from,
        to: from + len as f32,
    }
}

fn some_scenes(count: usize, seed: u64) -> Vec<Scene> {
    let mut rng = Rng(seed);
    (0..count)
        .map(|i| {
            let half = |rng: &mut Rng, slope: f64| Half {
                n: rng.direction() * slope as f32,
                d: rng.within(-0.2, 0.2) as f32,
            };
            let slope = if i % 3 == 0 {
                1.0
            } else {
                rng.within(0.4, 1.0)
            };
            let (a, b) = (half(&mut rng, 1.0), half(&mut rng, slope));
            let k0 = if i % 4 == 0 {
                0.0
            } else {
                rng.within(0.01, 0.2) as f32
            };
            let law = Law {
                k0,
                k1: k0 + rng.within(0.1, 0.5) as f32,
                share: if i % 5 == 1 {
                    0.0
                } else {
                    rng.within(0.2, 1.0) as f32
                },
                cut: match i % 5 {
                    2 => 0.0,
                    3 => 1.0,
                    _ => rng.within(0.2, 0.9) as f32,
                },
                width: some_ramp(&mut rng),
                cut_back: some_ramp(&mut rng),
                fade: some_ramp(&mut rng),
            };
            Scene { a, b, law }
        })
        .collect()
}

/// `k0 = 0`, both children the same half space, and a width ramp from the origin along x: at x <= 0
/// the width is 0 and the children are equal, just above it the width is smaller than any normal number
fn tie_scene() -> Scene {
    let ramp = |along| Ramp {
        at: Vec3::ZERO,
        along,
        from: 0.0,
        to: 1.0,
    };
    let half = Half { n: Vec3::Z, d: 0.0 };
    Scene {
        a: half,
        b: half,
        law: Law {
            k0: 0.0,
            k1: 0.25,
            share: 0.0,
            cut: 0.0,
            width: ramp(Vec3::X),
            cut_back: ramp(Vec3::Y),
            fade: ramp(Vec3::Y),
        },
    }
}

fn scenes() -> Vec<Scene> {
    let mut all = some_scenes(40, 0x9e37_79b9_7f4a_7c15);
    all.push(tie_scene());
    all
}

fn jobs(scenes: &[Scene]) -> Vec<Job> {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut out = Vec::new();
    for i in 0..scenes.len() - 1 {
        for _ in 0..1500 {
            out.push((i, rng.point(1.0)));
        }
    }
    let tie = scenes.len() - 1;
    for j in 0..400 {
        let y = rng.within(-1.0, 1.0) as f32;
        let z = rng.within(-1.0, 1.0) as f32;
        // width 0, then widths under the least normal number, then anything
        let x = match j % 4 {
            0 => -rng.unit() as f32,
            1 | 2 => 10.0f64.powf(rng.within(-21.7, -18.8)) as f32,
            _ => rng.unit() as f32,
        };
        out.push((tie, Vec3::new(x, y, z)));
    }
    out
}

const RULES: [&str; 9] = [
    "ramp in blend",
    "cut in blend",
    "fade",
    "shift without blend",
    "outside the ramp",
    "k0 = 0 before the ramp",
    "k0 = 0 in the ramp",
    "equal children, no width",
    "equal children, tiny width",
];

fn rules(scene: &Scene, p: V, at: &At) -> [bool; 9] {
    let (a, b) = (scene.a.value(p), scene.b.value(p));
    let (inside, nearer) = (at.m > 0.0 && at.m < 1.0, b + at.shift < a);
    let zero = scene.law.k0 == 0.0;
    [
        inside && at.blends,
        at.n > 0.0 && at.n < 1.0 && at.m > 0.0 && scene.law.cut > 0.0 && at.blends,
        at.h > 0.0 && at.h < 1.0 && at.shift > 0.0 && nearer,
        at.shift > 0.0 && nearer && !at.blends,
        at.m == 0.0 && at.blends,
        zero && at.m == 0.0,
        zero && at.m > 0.0 && at.blends,
        a == b + at.shift && at.k == 0.0,
        a == b + at.shift && at.k > 0.0 && at.k < LEAST,
    ]
}

/// What failed, or nothing; the caller goes on with the next path and fails at the end
#[must_use]
fn check(path: &str, scenes: &[Scene], jobs: &[Job], run: Run) -> Option<String> {
    let values = match run {
        Run::Values(v) => v,
        Run::Skipped(why) => {
            println!("{path}: NOT RUN, {why}");
            return None;
        }
    };
    assert_eq!(values.len(), jobs.len(), "{path}: one value per point");
    let (mut failed, mut worst, mut first) = (0, 0.0f64, String::new());
    let (mut met, mut missed) = ([0usize; 9], [0usize; 9]);
    for ((i, p), v) in jobs.iter().zip(&values) {
        let scene = &scenes[*i];
        let q = wide(*p);
        let at = scene.at(q);
        let off = (f64::from(*v) - at.value).abs() / at.error;
        let bad = off.is_nan() || off > 1.0;
        for (r, on) in rules(scene, q, &at).into_iter().enumerate() {
            met[r] += usize::from(on);
            missed[r] += usize::from(on && bad);
        }
        if bad {
            failed += 1;
            if first.is_empty() {
                first = format!(
                    "scene {i}, {p:?}: {v:e}, expected {:e} ± {:e}",
                    at.value, at.error
                );
            }
        } else {
            worst = worst.max(off);
        }
    }
    println!(
        "{path}: {} compared, {failed} failed, worst {worst:.2} of the tolerance",
        jobs.len()
    );
    for r in 0..RULES.len() {
        println!("  {}: {} points, {} failed", RULES[r], met[r], missed[r]);
    }
    assert!(
        met.iter().all(|n| *n >= LEAST_POINTS),
        "{path}: rules {met:?}"
    );
    (failed > 0).then(|| format!("{path}: {failed} failed, first {first}"))
}

#[test]
fn the_value_in_every_language() {
    let scenes = scenes();
    let jobs = jobs(&scenes);
    let trees: Vec<SdfNode> = scenes.iter().map(Scene::node).collect();
    let values = jobs.iter().map(|(i, p)| eval(&trees[*i], *p)).collect();
    let mut wrong = vec![check("eval", &scenes, &jobs, Run::Values(values))];
    #[cfg(feature = "glsl")]
    wrong.push(check(
        "glsl",
        &scenes,
        &jobs,
        field_shaders::glsl("ramp2_glsl", &trees, &jobs),
    ));
    #[cfg(feature = "hlsl")]
    wrong.push(check(
        "hlsl",
        &scenes,
        &jobs,
        field_shaders::hlsl("ramp2_hlsl", &trees, &jobs),
    ));
    #[cfg(feature = "blinkscript")]
    wrong.push(check(
        "blinkscript",
        &scenes,
        &jobs,
        field_shaders::blinkscript("ramp2_blink", &trees, &jobs),
    ));
    #[cfg(feature = "gpu")]
    wrong.push(check(
        "wgsl",
        &scenes,
        &jobs,
        field_shaders::wgsl(&trees, &jobs),
    ));
    #[cfg(all(feature = "msl", target_os = "macos"))]
    wrong.push(check(
        "msl",
        &scenes,
        &jobs,
        field_shaders::msl(&trees, &jobs),
    ));
    let wrong: Vec<String> = wrong.drain(..).flatten().collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The reference against points known without it, and against the law as it is usually written
#[test]
fn the_reference_agrees_with_the_written_law() {
    let mut compared = 0;
    let scenes = scenes();
    for (i, p) in jobs(&scenes) {
        let scene = &scenes[i];
        let (law, p) = (scene.law, wide(p));
        let (a, b) = (scene.a.value(p), scene.b.value(p));
        let s3 = |r: Ramp| {
            let t = r.place(p).0.clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let (k0, k1, c) = (f64::from(law.k0), f64::from(law.k1), f64::from(law.cut));
        let k = k0 + (k1 - k0) * (1.0 - c * s3(law.cut_back)) * s3(law.width);
        let s = f64::from(law.share) * (k - k0) * (1.0 - s3(law.fade));
        let q = if k >= LEAST {
            (1.0 - (a - b - s).abs() / k).max(0.0)
        } else {
            0.0
        };
        let v = a.min(b + s) - k * q * q * q * (4.0 - q) / 16.0;
        assert!((v - scene.at(p).value).abs() < 1e-14, "scene {i}, {p:?}");
        compared += 1;
    }
    println!("reference: {compared} compared");
    assert!(compared > 10_000);
    // equal children at full width: 3/16 of the width under them, shifted child without fade
    let tie = tie_scene();
    assert!((tie.at([1.0, 0.0, 0.5]).value - (0.5 - 0.25 * 3.0 / 16.0)).abs() < 1e-15);
    // half way up the ramp the width is half
    assert!((tie.at([0.5, 0.0, 0.0]).k - 0.125).abs() < 1e-15);
}

/// Chords of any length, a third of them along the gradient and short ones across the ends of the
/// ramps, and what the crate reports as its bound
#[test]
fn the_slope_stays_under_the_bound() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let mut scenes = some_scenes(60, 0x0bad_cafe_1234_5677);
    let general = scenes.len();
    // one scene per term of the bound: the children's slope and that term point the same way
    let flat = |at: f32| Ramp {
        at: Vec3::ZERO,
        along: Vec3::Y,
        from: at,
        to: at + 1000.0,
    };
    let run = Ramp {
        at: Vec3::ZERO,
        along: Vec3::X,
        from: -0.5,
        to: 0.5,
    };
    let back = Ramp {
        along: Vec3::NEG_X,
        ..run
    };
    let one = flat(-1e6);
    let zero = flat(1e6);
    let base = Law {
        k0: 0.01,
        k1: 0.5,
        share: 1.0,
        cut: 0.0,
        width: run,
        cut_back: zero,
        fade: zero,
    };
    let (up, down, high) = (
        Half { n: Vec3::X, d: 0.0 },
        Half {
            n: Vec3::NEG_X,
            d: 0.0,
        },
        Half {
            n: Vec3::Y,
            d: -50.0,
        },
    );
    scenes.extend([
        // the shift by the width
        Scene {
            a: high,
            b: up,
            law: base,
        },
        // the shift by its fade
        Scene {
            a: high,
            b: up,
            law: Law {
                width: one,
                fade: back,
                ..base
            },
        },
        // the shift by the cut
        Scene {
            a: high,
            b: up,
            law: Law {
                width: one,
                cut_back: back,
                cut: 1.0,
                ..base
            },
        },
        // the blend by the width alone, both children the same
        Scene {
            a: down,
            b: down,
            law: Law { share: 0.0, ..base },
        },
    ]);
    let (mut compared, mut over, mut worst) = (0usize, 0usize, 0.0f64);
    let mut ends = 0usize;
    for (i, scene) in scenes.iter().enumerate() {
        let tree = scene.node();
        // a plane reports 1, also where its normal is shorter
        let bound = scene.law.bound(1.0, 1.0);
        let reported = f64::from(eval_lipschitz(&tree));
        assert!(
            (reported / bound - 1.0).abs() < 1e-5,
            "scene {i}: reports {reported}, the derived bound is {bound}"
        );
        // a steeper child in the first place and in the second: each has its own part of the bound
        for (first, name) in [(true, "first"), (false, "second")] {
            let other = scene.a.node();
            let (nested, want) = if first {
                (
                    node(tree.clone(), other, &scene.law),
                    scene.law.bound(bound, 1.0),
                )
            } else {
                (
                    node(other, tree.clone(), &scene.law),
                    scene.law.bound(1.0, bound),
                )
            };
            let got = f64::from(eval_lipschitz(&nested.expect("in range")));
            assert!(
                (got / want - 1.0).abs() < 1e-5,
                "scene {i}, steeper {name}: {got}, {want}"
            );
        }
        let mut steepest = 0.0f64;
        for j in 0..4000 {
            let mut p = rng.point(1.0);
            let mut dir = rng.direction();
            let mut length = 10.0f64.powf(rng.within(-3.0, -0.3));
            if j % 3 == 1 {
                dir = eval_gradient(&tree, p).normalize_or_zero();
            } else if j % 3 == 2 {
                // across one end of one ramp
                let r = [scene.law.width, scene.law.cut_back, scene.law.fade][j / 3 % 3];
                if r.from.abs() < 10.0 {
                    let d = r.along.normalize();
                    let end = if j % 2 == 0 { r.from } else { r.to };
                    p += d * (end - (p - r.at).dot(d) - 5e-4);
                    dir = d;
                    length = 1e-3;
                    ends += 1;
                }
            }
            let q = p + dir * length as f32;
            let gap = (q.as_dvec3() - p.as_dvec3()).length();
            if gap < 5e-4 {
                continue;
            }
            let rise = (f64::from(eval(&tree, q)) - f64::from(eval(&tree, p))).abs();
            let allowed = scene.at(wide(p)).error + scene.at(wide(q)).error;
            compared += 1;
            over += usize::from(!(rise <= bound * gap + allowed));
            steepest = steepest.max(rise / gap / bound);
        }
        worst = worst.max(steepest);
        if i >= general {
            println!(
                "  term {}: steepest {steepest:.3} of the bound",
                i - general
            );
            assert!(steepest > 0.95, "term {}: {steepest}", i - general);
        }
    }
    println!("slope: {compared} chords, {ends} across a ramp's end, {over} over, worst {worst:.4}");
    assert!(compared > 100_000 && ends > 10_000);
    assert_eq!(over, 0);
}

/// Equal widths, and points where nothing is shifted: the plain blend, bit for bit on the CPU
#[test]
fn without_added_width_it_is_the_plain_blend() {
    let mut rng = Rng(0x77);
    let (mut equal, mut outside, mut minus, mut on_end) = (0, 0, 0, 0);
    let plain = |s: &Scene| {
        s.a.node().smooth_blend(
            s.b.node(),
            s.law.k0,
            SmoothKernel::Quartic,
            BlendMode::Union,
        )
    };
    for (i, mut scene) in some_scenes(40, 0x5151_5151_0001).into_iter().enumerate() {
        let (own, other) = (scene.node(), plain(&scene));
        scene.law.k1 = scene.law.k0;
        let same = scene.node();
        for _ in 0..2000 {
            let p = rng.point(1.0);
            let want = eval(&other, p);
            let (one, two) = (eval(&scene.a.node(), p), eval(&scene.b.node(), p));
            if (one - two).abs() == scene.law.k0 {
                // where the blend ends the plain one may leave a trace: held to the tolerance below
                on_end += 1;
            } else {
                assert_eq!(
                    eval(&same, p).to_bits(),
                    want.to_bits(),
                    "scene {i}, {p:?}, equal widths"
                );
                equal += 1;
            }
            // clear of the start, where the f32 ramp may already have begun
            if scene.law.width.place(wide(p)).0 < -1e-5 {
                assert_eq!(
                    eval(&own, p).to_bits(),
                    want.to_bits(),
                    "scene {i}, {p:?}, outside"
                );
                outside += 1;
            }
        }
    }
    // a second child of -0 far from the first
    let mut scene = tie_scene();
    scene.a = Half {
        n: Vec3::Y,
        d: -10.0,
    };
    scene.b = Half {
        n: Vec3::NEG_X,
        d: 0.0,
    };
    for (k0, k1) in [(0.0f32, 0.0f32), (0.1, 0.1), (0.1, 0.3)] {
        for share in [0.0f32, 1.0] {
            scene.law = Law {
                k0,
                k1,
                share,
                ..scene.law
            };
            scene.law.width.at = Vec3::X;
            for (y, z) in [(-0.0f32, -0.0f32), (-0.25, -0.5), (-0.5, 0.25)] {
                // the ramp starts at 1: no width is added here
                let p = Vec3::new(0.0, y, z);
                let b = eval(&scene.b.node(), p);
                let want = eval(&plain(&scene), p);
                assert_eq!(
                    eval(&scene.node(), p).to_bits(),
                    want.to_bits(),
                    "{p:?}, b {b:?}"
                );
                minus += usize::from(want.to_bits() == (-0.0f32).to_bits());
            }
        }
    }
    // exactly |a - b| = k: equal to the tolerance, not to the bit
    let (mut ends, mut differ, mut most) = (0, 0, 0.0f64);
    scene.a = Half { n: Vec3::Y, d: 0.0 };
    scene.b = Half { n: Vec3::X, d: 0.0 };
    for i in 1..=2000u16 {
        let k = f32::from(i) * 0.000_37;
        scene.law.k0 = k;
        scene.law.k1 = k;
        for p in [Vec3::new(k, 0.0, 0.1), Vec3::new(0.0, k, 0.1)] {
            let (one, two) = (eval(&scene.a.node(), p), eval(&scene.b.node(), p));
            assert_eq!((one - two).abs().to_bits(), k.to_bits(), "{p:?}");
            let (got, want) = (eval(&scene.node(), p), eval(&plain(&scene), p));
            let gap = (f64::from(got) - f64::from(want)).abs();
            assert!(gap <= scene.at(wide(p)).error, "{p:?}, k {k}: {gap}");
            differ += usize::from(got.to_bits() != want.to_bits());
            most = most.max(gap);
            ends += 1;
        }
    }
    println!("plain blend: {equal} equal widths, {outside} outside the ramp, {minus} at -0");
    println!(
        "  at |a - b| = k: {ends} held to the tolerance ({on_end} more met by chance, not compared), {differ} differ in bits, most {most:e}"
    );
    assert!(equal > 10_000 && outside > 1000 && minus > 0 && ends == 4000);
}

#[test]
fn laws_out_of_range_are_refused() {
    let ok = some_scenes(3, 0x99)[1].law;
    let make = |law: Law| {
        let half = |n| Half { n, d: 0.0 };
        node(half(Vec3::X).node(), half(Vec3::Y).node(), &law)
    };
    assert!(make(ok).is_ok());
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    let mut refused: Vec<(&str, Law)> = vec![
        (
            "k1 under k0",
            Law {
                k0: 0.3,
                k1: 0.299_999_98,
                ..ok
            },
        ),
        ("k0 negative", Law { k0: -0.1, ..ok }),
        ("k0 nan", Law { k0: nan, ..ok }),
        ("k1 nan", Law { k1: nan, ..ok }),
        ("k1 infinite", Law { k1: inf, ..ok }),
        ("k1 above 1e30", Law { k1: 1.1e30, ..ok }),
        ("share negative", Law { share: -0.01, ..ok }),
        ("share above 1", Law { share: 1.01, ..ok }),
        ("share nan", Law { share: nan, ..ok }),
        ("cut negative", Law { cut: -0.01, ..ok }),
        ("cut above 1", Law { cut: 1.01, ..ok }),
        ("cut nan", Law { cut: nan, ..ok }),
    ];
    let bad = |r: Ramp| {
        [
            ("ends equal", Ramp { to: r.from, ..r }),
            (
                "ends swapped",
                Ramp {
                    from: r.to,
                    to: r.from,
                    ..r
                },
            ),
            ("end nan", Ramp { to: nan, ..r }),
            ("start nan", Ramp { from: nan, ..r }),
            ("end infinite", Ramp { to: inf, ..r }),
            (
                "no direction",
                Ramp {
                    along: Vec3::ZERO,
                    ..r
                },
            ),
            (
                "direction nan",
                Ramp {
                    along: Vec3::new(nan, 1.0, 0.0),
                    ..r
                },
            ),
            (
                "direction infinite",
                Ramp {
                    along: Vec3::new(inf, 1.0, 0.0),
                    ..r
                },
            ),
            (
                "point nan",
                Ramp {
                    at: Vec3::new(nan, 0.0, 0.0),
                    ..r
                },
            ),
            // 1/length above 1e15, and the start of the ramp more than 1e15 lengths away
            (
                "too steep",
                Ramp {
                    at: Vec3::ZERO,
                    from: 0.0,
                    to: 9e-16,
                    ..r
                },
            ),
            (
                "too far",
                Ramp {
                    at: r.along.normalize() * 2e15,
                    from: 0.0,
                    to: 1.0,
                    ..r
                },
            ),
        ]
    };
    for (name, r) in bad(ok.width) {
        refused.push((name, Law { width: r, ..ok }));
    }
    for (name, r) in bad(ok.cut_back) {
        refused.push((name, Law { cut_back: r, ..ok }));
    }
    for (name, r) in bad(ok.fade) {
        refused.push((name, Law { fade: r, ..ok }));
    }
    for (name, law) in &refused {
        assert!(make(*law).is_err(), "{name} was accepted");
    }
    let steep = Ramp {
        at: Vec3::ZERO,
        from: 0.0,
        to: 1.2e-15,
        ..ok.width
    };
    let far = Ramp {
        at: ok.width.along.normalize() * 9e14,
        from: 0.0,
        to: 1.0,
        ..ok.width
    };
    let allowed = [
        (
            "both widths 0",
            Law {
                k0: 0.0,
                k1: 0.0,
                ..ok
            },
        ),
        ("equal widths", Law { k1: ok.k0, ..ok }),
        ("k1 at 9e29", Law { k1: 9e29, ..ok }),
        (
            "share 1, cut 1",
            Law {
                share: 1.0,
                cut: 1.0,
                ..ok
            },
        ),
        (
            "share 0, cut 0",
            Law {
                share: 0.0,
                cut: 0.0,
                ..ok
            },
        ),
        ("steep", Law { width: steep, ..ok }),
        ("far", Law { width: far, ..ok }),
    ];
    for (name, law) in &allowed {
        assert!(
            make(*law).is_ok(),
            "{name} was refused: {:?}",
            make(*law).err()
        );
    }
    println!(
        "range: {} refused, {} allowed",
        refused.len(),
        allowed.len()
    );
    assert!(refused.len() == 45 && allowed.len() == 7);
}

/// Where the second child is the nearer one only before it is moved, the first one is drawn
#[test]
fn the_material_follows_the_moved_child() {
    let mut rng = Rng(0x31);
    let (mut compared, mut moved) = (0, 0);
    for (i, mut scene) in some_scenes(20, 0x4242_4242).into_iter().enumerate() {
        scene.law.share = 1.0;
        let tree = node(
            scene.a.node().with_material(3),
            scene.b.node().with_material(7),
            &scene.law,
        )
        .expect("in range");
        for _ in 0..3000 {
            let p = rng.point(1.0);
            let q = wide(p);
            let (a, b) = (scene.a.value(q), scene.b.value(q));
            let s = scene.law.at(a, b, q).shift;
            if (a - b - s).abs() > 1e-4 {
                let want = if a < b + s { 3 } else { 7 };
                assert_eq!(eval_material(&tree, p), want, "scene {i}, {p:?}");
                compared += 1;
                moved += usize::from(b < a && a < b + s);
            }
        }
    }
    println!("material: {compared} compared, {moved} where the move decides");
    assert!(compared > 10_000 && moved >= LEAST_POINTS);
}

/// A tree and its points with the rest point each has to have
type RestPoints = (SdfNode, Vec<(Vec3, Vec3)>);

/// Trees with a bent second child, whose rest point is not the point itself; the number of points
/// where the move decides. At most `most` points of a tree
fn rest_points(most: usize) -> (Vec<RestPoints>, usize) {
    use alice_sdf::transforms::ArcBend;
    let mut rng = Rng(0x32);
    let mut moved = 0;
    let mut trees = Vec::new();
    for mut scene in some_scenes(20, 0x4242_4242) {
        scene.law.share = 1.0;
        let bend = ArcBend::new(Vec3::splat(-1.5), Vec3::X, Vec3::Y, 4.0, 0.8).expect("in range");
        let rod = SdfNode::sphere(0.5).arc_bend_cut_at_centre(bend);
        let bent = node(scene.a.node(), rod.clone(), &scene.law).expect("in range");
        let mut kept = Vec::new();
        for _ in 0..3000 {
            let p = rng.point(1.0);
            let q = wide(p);
            let (a, b) = (scene.a.value(q), f64::from(eval(&rod, p)));
            let s = scene.law.at(a, b, q).shift;
            let of_rod = eval_rest_point(&rod, p).expect("the bend is followed");
            if kept.len() < most && (a - b - s).abs() > 1e-4 && (of_rod - p).length() > 0.05 {
                kept.push((p, if a < b + s { p } else { of_rod }));
                moved += usize::from(b < a && a < b + s);
            }
        }
        trees.push((bent, kept));
    }
    (trees, moved)
}

#[test]
fn the_rest_point_follows_the_moved_child() {
    let (trees, moved) = rest_points(3000);
    let mut compared = 0;
    for (i, (tree, points)) in trees.iter().enumerate() {
        for (p, want) in points {
            let got = eval_rest_point(tree, *p).expect("both children are followed");
            assert!(
                (got - *want).length() < 1e-6,
                "tree {i}, {p:?}: rest {got:?}, {want:?}"
            );
            compared += 1;
        }
    }
    println!("rest point: {compared} compared, {moved} where the move decides");
    assert!(compared > 10_000 && moved >= LEAST_POINTS);
}

#[cfg(feature = "gpu")]
#[test]
fn the_wgsl_rest_point_follows_the_moved_child() {
    use alice_sdf::compiled::{GpuError, GpuEvaluator, TranspileMode, WgslShader};
    let (trees, moved) = rest_points(600);
    let mut compared = 0;
    for (i, (tree, points)) in trees.iter().enumerate() {
        let shader = WgslShader::transpile_with_rest_point(tree, TranspileMode::Hardcoded)
            .expect("both children are followed");
        let at: Vec<Vec3> = points.iter().map(|p| p.0).collect();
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
            let got = gpu_batches::eval_in_batches(&gpu, &at).expect("evaluated");
            assert_eq!(got.len(), at.len());
            for ((p, want), v) in points.iter().zip(got) {
                assert!(
                    (v - want[axis]).abs() < 1e-3,
                    "tree {i}, {p:?}, axis {axis}: {v}, {want:?}"
                );
                compared += 1;
            }
        }
    }
    println!("wgsl rest point: {compared} compared, 0 failed");
    assert!(compared > 10_000 && moved >= LEAST_POINTS);
}

#[test]
fn the_interval_holds_every_value() {
    let mut rng = Rng(0x8181);
    let (mut compared, mut inside, mut plain, mut narrow) = (0, 0, 0, 0);
    for (i, scene) in some_scenes(40, 0x6006_0001).into_iter().enumerate() {
        let tree = scene.node();
        for _ in 0..60 {
            let low = rng.point(1.0);
            let size = Vec3::new(rng.unit() as f32, rng.unit() as f32, rng.unit() as f32) * 0.4;
            let range = eval_interval(&tree, Vec3Interval::from_bounds(low, low + size));
            let mut free = true;
            for j in 0..40 {
                // corners as well
                let part = if j < 8 {
                    Vec3::new((j & 1) as f32, (j >> 1 & 1) as f32, (j >> 2) as f32)
                } else {
                    Vec3::new(rng.unit() as f32, rng.unit() as f32, rng.unit() as f32)
                };
                let p = low + size * part;
                let (v, at) = (f64::from(eval(&tree, p)), scene.at(wide(p)));
                let (lo, hi) = (
                    f64::from(range.lo) - at.error,
                    f64::from(range.hi) + at.error,
                );
                assert!(
                    lo <= v && v <= hi,
                    "scene {i}, {p:?}: {v} outside {range:?}"
                );
                compared += 1;
                inside += usize::from(at.m > 0.0 && at.blends);
                free &= at.m == 0.0;
            }
            if free {
                // no added width in the box: as narrow as the plain blend's
                let k = scene.law.k0;
                let other = scene.a.node().smooth_blend(
                    scene.b.node(),
                    k,
                    SmoothKernel::Quartic,
                    BlendMode::Union,
                );
                let want = eval_interval(&other, Vec3Interval::from_bounds(low, low + size));
                let width = |r: alice_sdf::interval::Interval| f64::from(r.hi) - f64::from(r.lo);
                let corner = [low, low + size].map(|c| scene.law.width.place(wide(c)).0);
                plain += 1;
                narrow += usize::from(
                    width(range) <= width(want) + 1e-5 || corner[0].max(corner[1]) > 0.0,
                );
            }
        }
    }
    println!("interval: {compared} compared, {inside} in ramp and blend, {narrow} of {plain} boxes before the ramp as narrow as the plain blend");
    assert!(inside > 1000 && plain >= LEAST_POINTS);
    assert!(narrow * 10 >= plain * 9, "{narrow} of {plain}");
}

/// Against central differences of the reference
#[test]
fn the_gradient_is_the_slope_of_the_law() {
    let mut met = [0usize; 9];
    let (mut compared, mut worst) = (0, 0.0f64);
    let scenes = scenes();
    for (i, p) in jobs(&scenes) {
        let scene = &scenes[i];
        let q = wide(p);
        let at = scene.at(q);
        let gap = (scene.a.value(q) - scene.b.value(q) - at.shift).abs();
        // `min` has a corner where nothing blends, and the blend is steep where the width is small
        if at.k < 0.01 && gap < 1e-3 {
            continue;
        }
        let h = 1e-5;
        let want: V = std::array::from_fn(|c| {
            let (mut lo, mut hi) = (q, q);
            lo[c] -= h;
            hi[c] += h;
            (scene.at(hi).value - scene.at(lo).value) / (2.0 * h)
        });
        let got = wide(eval_gradient(&scene.node(), p));
        let off = (0..3).map(|c| (got[c] - want[c]).abs()).fold(0.0, f64::max);
        // second derivatives of the blend and the ramps times h, and f32 through them
        assert!(off < 2e-3, "scene {i}, {p:?}: {got:?}, expected {want:?}");
        worst = worst.max(off);
        compared += 1;
        for (n, on) in met.iter_mut().zip(rules(scene, q, &at)) {
            *n += usize::from(on);
        }
    }
    println!("gradient: {compared} compared, worst {worst:.1e}, rules {met:?}");
    assert!(met[..7].iter().all(|n| *n >= LEAST_POINTS), "{met:?}");
}

/// The node 24 deep in its own second child: one reading of each child is 24 steps, two are 16 million
#[test]
fn each_child_is_read_once() {
    let law = some_scenes(3, 0x99)[1].law;
    let mut tree = SdfNode::sphere(0.5);
    for _ in 0..24 {
        tree = node(SdfNode::sphere(0.25), tree, &law).expect("in range");
    }
    let start = std::time::Instant::now();
    let mut sum = 0.0;
    for i in 0..100 {
        sum += eval(&tree, Vec3::new(0.01 * i as f32, 0.2, 0.1));
        assert!(
            start.elapsed().as_secs() < 5,
            "{i} points: {:?}",
            start.elapsed()
        );
    }
    let time = start.elapsed();
    println!("24 deep: 100 points in {time:?}, sum {sum}");
    assert!(sum.is_finite());
}

/// Stored and read back: the same bits, and a file whose widths are swapped is refused
#[test]
fn stored_and_read_back() {
    let mut scene = some_scenes(3, 0x99)[1];
    scene.law.k0 = 0.123;
    scene.law.k1 = 0.456;
    let tree = scene.node();
    let text = serde_json::to_string(&tree).expect("write");
    let back: SdfNode = serde_json::from_str(&text).expect("read");
    let mut rng = Rng(5);
    for _ in 0..2000 {
        let p = rng.point(1.0);
        assert_eq!(eval(&tree, p).to_bits(), eval(&back, p).to_bits(), "{p:?}");
    }
    assert_eq!(
        (text.matches("0.123").count(), text.matches("0.456").count()),
        (1, 1),
        "{text}"
    );
    for bad in ["0.001", "-1.0", "null", "1e31"] {
        let text = text.replace("0.456", bad);
        assert!(
            serde_json::from_str::<SdfNode>(&text).is_err(),
            "k1 = {bad} was loaded"
        );
    }
}
