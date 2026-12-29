//! `SdfNode::SmoothBlend` (circular / quartic / sigmoid / cubic / soft quadratic kernels) against
//! closed forms derived from geometry, independent of the implementation.
//!
//! Each kernel is a smooth minimum `smin(a, b)` of two distances, written as
//! `(a + b)/2 − H(|a − b|)`; `H(x) = x/2` outside the blend recovers `min`.
//!
//! * **Quartic** (C2, finite support `|a − b| < k`): `H(x) = x/2 + k·g(x/k)`
//!   with `g(s) = (1 − s)³(3 + s)/16`, the quartic with `g(1) = g'(1) = g''(1) = 0`
//!   (joins `min` with two continuous derivatives) and `g'(0) = −1/2`,
//!   `g'''(0) = 0` (cancels the kink of `min` at `a = b` to second order).
//!   Deficit at `a = b`: `3k/16`.
//! * **Circular** (C1, finite support): every level set is a circular arc
//!   tangent to the two lines of `min`'s level set, `smin = (a+b)/2 − k +
//!   √(k²/2 − (a − b)²/4)` for `|a − b| < k`. Deficit: `k(1 − 1/√2)`.
//! * **Sigmoid** (C∞, unbounded support): `smin = m − x / (eˣᐟᵏ − 1)` with
//!   `m = min(a, b)`, `x = |a − b|`; the limit at `x = 0` is `m − k`. Deficit: `k`.
//!
//! * **Cubic** (C2 at the end of its finite support): `H(x) = x/2 + k·g(x/k)` with
//!   `g(s) = (1 − s)³/6`, the cubic with `g(1) = g'(1) = g''(1) = 0` and `g'(0) = −1/2`.
//!   Deficit: `k/6`. The same law as the free function `smooth_min_cubic`, and no other
//!   kernel's at a scaled width.
//! * **`QuadraticSoftFifth`** (C2 at the end of its finite support): with `w = k/1.1` and `h = 1 − x/w`
//!   the deficit is `w/4 · g(h)`, `g(h) = h² + 1/300` from `h = 0.1` on and `(h + 0.1)³/0.6` for
//!   `−0.1 < h < 0.1`. Deficit: `k(1 + 1/300)/4.4`.
//!
//! Modes: intersection is `−smin(−a, −b)`, subtraction of `b` from `a` is
//! `−smin(−a, b)` (the conventions of the existing smooth operators).
//!
//! Oracles: f64 closed forms on a grid; the deficit at `a = b`; exact `min`
//! outside the blend (finite-support kernels, bit-exact); points constructed
//! on the circular kernel's arc give a constant value; a sampled Lipschitz
//! bound on a blended scene (0 pairs compared = fail); finite output for
//! finite input; and the five kernels differ (a swapped kernel table fails).
#![allow(
    clippy::disallowed_methods,
    reason = "test code: the platform libm serves as the independent reference"
)]
#![allow(clippy::float_cmp)]

use alice_sdf::operations::{smooth_blend, BlendMode, SmoothKernel};
use alice_sdf::prelude::*;

const KERNELS: [SmoothKernel; 5] = [
    SmoothKernel::Circular,
    SmoothKernel::Quartic,
    SmoothKernel::Sigmoid,
    SmoothKernel::Cubic,
    SmoothKernel::QuadraticSoftFifth,
];
const MODES: [BlendMode; 3] = [
    BlendMode::Union,
    BlendMode::Intersection,
    BlendMode::Subtraction,
];

/// The closed-form smooth minimum in f64.
fn smin_ref(kernel: SmoothKernel, a: f64, b: f64, k: f64) -> f64 {
    let m = a.min(b);
    let x = (a - b).abs();
    match kernel {
        SmoothKernel::Quartic => {
            if x >= k {
                m
            } else {
                let s = x / k;
                f64::midpoint(a, b) - (x / 2.0 + k * (1.0 - s).powi(3) * (3.0 + s) / 16.0)
            }
        }
        SmoothKernel::Cubic => {
            if x >= k {
                m
            } else {
                f64::midpoint(a, b) - (x / 2.0 + k * (1.0 - x / k).powi(3) / 6.0)
            }
        }
        SmoothKernel::QuadraticSoftFifth => {
            let w = k / 1.1;
            let h = 1.0 - x / w;
            let g = if h >= 0.1 {
                h * h + 1.0 / 300.0
            } else if h > -0.1 {
                (h + 0.1).powi(3) / 0.6
            } else {
                0.0
            };
            m - w / 4.0 * g
        }
        SmoothKernel::Circular => {
            if x >= k {
                m
            } else {
                f64::midpoint(a, b) - k + (k * k / 2.0 - x * x / 4.0).sqrt()
            }
        }
        SmoothKernel::Sigmoid => {
            if x == 0.0 {
                m - k
            } else {
                m - x / (x / k).exp_m1()
            }
        }
    }
}

fn blend_ref(kernel: SmoothKernel, mode: BlendMode, a: f64, b: f64, k: f64) -> f64 {
    match mode {
        BlendMode::Union => smin_ref(kernel, a, b, k),
        BlendMode::Intersection => -smin_ref(kernel, -a, -b, k),
        BlendMode::Subtraction => -smin_ref(kernel, -a, b, k),
    }
}

fn deficit(kernel: SmoothKernel) -> f64 {
    match kernel {
        SmoothKernel::Quartic => 3.0 / 16.0,
        SmoothKernel::Circular => 1.0 - std::f64::consts::FRAC_1_SQRT_2,
        SmoothKernel::Sigmoid => 1.0,
        SmoothKernel::Cubic => 1.0 / 6.0,
        SmoothKernel::QuadraticSoftFifth => (1.0 + 1.0 / 300.0) / 4.4,
    }
}

fn grid() -> Vec<f32> {
    (-40..=40).map(|i| i as f32 * 0.0375).collect()
}

#[test]
fn every_kernel_and_mode_matches_its_closed_form() {
    let mut compared = 0usize;
    for kernel in KERNELS {
        for mode in MODES {
            for &k in &[0.05f32, 0.3, 1.0] {
                let mut worst = 0.0f64;
                for &a in &grid() {
                    for &b in &grid() {
                        let got = f64::from(smooth_blend(a, b, k, kernel, mode));
                        let want =
                            blend_ref(kernel, mode, f64::from(a), f64::from(b), f64::from(k));
                        let err = (got - want).abs() / (1.0 + want.abs());
                        worst = worst.max(err);
                        compared += 1;
                    }
                }
                assert!(
                    worst <= 2e-6,
                    "{kernel:?} {mode:?} k={k}: worst relative error {worst:e}"
                );
            }
        }
    }
    assert_eq!(compared, 5 * 3 * 3 * 81 * 81);
}

#[test]
fn deficit_at_equal_distances() {
    for kernel in KERNELS {
        for &k in &[0.1f32, 0.5, 2.0] {
            for &a in &[-1.0f32, 0.0, 0.7] {
                let got = f64::from(smooth_blend(a, a, k, kernel, BlendMode::Union));
                let want = f64::from(a) - deficit(kernel) * f64::from(k);
                assert!(
                    (got - want).abs() <= 2e-6 * (1.0 + want.abs()),
                    "{kernel:?} k={k} a={a}: got {got}, want {want}"
                );
            }
        }
    }
}

/// Outside the blend the finite-support kernels are `min` to the bit.
#[test]
fn finite_support_kernels_are_min_outside_the_blend() {
    let mut compared = 0;
    for kernel in [
        SmoothKernel::Circular,
        SmoothKernel::Quartic,
        SmoothKernel::Cubic,
        SmoothKernel::QuadraticSoftFifth,
    ] {
        for &k in &[0.05f32, 0.3, 1.0] {
            for &a in &grid() {
                for &b in &grid() {
                    if (a - b).abs() >= k {
                        assert_eq!(
                            smooth_blend(a, b, k, kernel, BlendMode::Union),
                            a.min(b),
                            "{kernel:?} k={k} a={a} b={b}"
                        );
                        compared += 1;
                    }
                }
            }
        }
    }
    assert!(compared > 10_000, "compared {compared}");
}

/// The sigmoid kernel has unbounded support, but its deficit decays like
/// `x·e^(−x/k)`: at `|a − b| = 20k` it is below 1e-6 of the distance.
#[test]
fn sigmoid_tail_reaches_min() {
    for &k in &[0.05f32, 0.3] {
        let a = 0.25f32;
        let b = a + 20.0 * k;
        let got = smooth_blend(a, b, k, SmoothKernel::Sigmoid, BlendMode::Union);
        assert!(got <= a, "sigmoid must not exceed min");
        assert!(a - got < 1e-6, "k={k}: deficit {}", a - got);
    }
}

/// Construct points on one level set of the circular kernel from geometry:
/// in `u = (a + b)/2`, `v = (a − b)/2`, the level set `smin = c` is the arc
/// of radius `ρ = k/√2` centred at `(c + √2ρ, 0)`, for `|v| ≤ ρ/√2`.
#[test]
fn circular_kernel_level_sets_are_arcs() {
    let k = 0.8f64;
    let rho = k / std::f64::consts::SQRT_2;
    for &c in &[-0.4f64, 0.0, 0.3] {
        for i in 0..=20 {
            // |v| from 0 to ρ/√2, both signs
            let v = (i as f64 / 20.0 - 0.5) * 2.0 * rho / std::f64::consts::SQRT_2 * 0.999;
            let u = c + std::f64::consts::SQRT_2 * rho - (rho * rho - v * v).sqrt();
            let (a, b) = (u + v, u - v);
            let got = smooth_blend(
                a as f32,
                b as f32,
                k as f32,
                SmoothKernel::Circular,
                BlendMode::Union,
            );
            assert!((f64::from(got) - c).abs() < 2e-6, "c={c} v={v}: got {got}");
        }
    }
}

/// Every kernel is a convex combination of the two gradients (weights in
/// [0, 1] summing to 1), so the blend of two 1-Lipschitz fields is
/// 1-Lipschitz. Sampled on a scene of two spheres and a box.
#[test]
fn blended_scene_is_one_lipschitz() {
    let a = SdfNode::sphere(0.6).translate(-0.35, 0.0, 0.0);
    let b = SdfNode::box3d(0.4, 0.5, 0.3).translate(0.4, 0.1, 0.0);
    for kernel in KERNELS {
        for mode in MODES {
            let node = SdfNode::smooth_blend(a.clone(), b.clone(), 0.35, kernel, mode);
            let mut pairs = 0;
            let mut worst = 0.0f32;
            let mut s = 0x9e37_79b9u32;
            let mut rnd = || {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32) * 3.0 - 1.5
            };
            for _ in 0..4000 {
                let p = Vec3::new(rnd(), rnd(), rnd());
                let d = Vec3::new(rnd(), rnd(), rnd()) * 0.02;
                let q = p + d;
                let len = d.length();
                if len < 1e-4 {
                    continue;
                }
                let ratio = (eval(&node, p) - eval(&node, q)).abs() / len;
                worst = worst.max(ratio);
                pairs += 1;
            }
            assert!(pairs > 3000, "{kernel:?} {mode:?}: only {pairs} pairs");
            assert!(
                worst <= 1.0 + 2e-3,
                "{kernel:?} {mode:?}: difference quotient {worst}"
            );
        }
    }
}

#[test]
fn finite_input_gives_finite_output() {
    let vals = [
        -1e30f32,
        -1e6,
        -1.0,
        -1e-30,
        0.0,
        1e-30,
        1.0,
        1e6,
        1e30,
        f32::MAX,
        -f32::MAX,
    ];
    for kernel in KERNELS {
        for mode in MODES {
            for &k in &[1e-6f32, 0.5, 1e6] {
                for &a in &vals {
                    for &b in &vals {
                        let r = smooth_blend(a, b, k, kernel, mode);
                        assert!(r.is_finite(), "{kernel:?} {mode:?} k={k} a={a} b={b}: {r}");
                    }
                }
            }
        }
    }
}

/// A non-positive width is `min` (no blend), for every kernel.
#[test]
fn non_positive_width_is_min() {
    for kernel in KERNELS {
        for &k in &[0.0f32, -0.5] {
            assert_eq!(smooth_blend(0.2, 0.3, k, kernel, BlendMode::Union), 0.2);
            assert_eq!(smooth_blend(0.3, 0.3, k, kernel, BlendMode::Union), 0.3);
        }
    }
}

/// The five kernels give five different values inside the blend, so a
/// table that maps one kernel to another's law fails here.
#[test]
fn kernels_are_distinct() {
    let v: Vec<f32> = KERNELS
        .iter()
        .map(|&kn| smooth_blend(0.1, 0.15, 0.4, kn, BlendMode::Union))
        .collect();
    let mut pairs = 0;
    for i in 0..v.len() {
        for j in 0..i {
            assert!((v[i] - v[j]).abs() > 1e-3, "{v:?}");
            pairs += 1;
        }
    }
    assert_eq!(pairs, 10);
}

/// The cubic kernel is the free function `smooth_min_cubic` at the same width, and is not at 1.4 and
/// 1.6 times the width.
#[test]
fn cubic_kernel_is_the_cubic_smooth_minimum_at_the_same_width() {
    use alice_sdf::operations::smooth_min_cubic;
    let (mut inside, mut worst) = (0, 0.0f32);
    let mut off = [0.0f32; 2];
    for &k in &[0.05f32, 0.3, 1.0] {
        for &a in &grid() {
            for &b in &grid() {
                let got = smooth_blend(a, b, k, SmoothKernel::Cubic, BlendMode::Union);
                worst = worst.max((got - smooth_min_cubic(a, b, k)).abs());
                for (o, f) in off.iter_mut().zip([1.4f32, 1.6]) {
                    *o = o.max((got - smooth_min_cubic(a, b, k * f)).abs());
                }
                inside += usize::from((a - b).abs() < k);
            }
        }
    }
    assert!(inside > 5_000, "{inside} pairs inside the blend");
    assert!(worst < 1e-6, "same width: {worst}");
    assert!(off[0] > 0.05 && off[1] > 0.08, "other widths: {off:?}");
}

/// The quadratic with the soft end in its three zones: the closed form in each, the polynomial smooth
/// union of the width `k/1.1` less `w/1200` where the soft end is over, and `min` to the bit beyond `k`.
#[test]
fn soft_quadratic_is_the_quadratic_less_a_constant_and_ends_at_its_width() {
    use alice_sdf::operations::smooth_min;
    let kernel = SmoothKernel::QuadraticSoftFifth;
    let mut zones = [0usize; 3];
    let mut worst = [0.0f64; 2];
    for &k in &[0.05f32, 0.3, 1.0] {
        let (kd, w) = (f64::from(k), f64::from(k) / 1.1);
        for &a in &[-0.7f32, 0.0, 0.4] {
            for i in 0..=2400 {
                let b = a + k * (i as f32 / 2000.0);
                let got = smooth_blend(a, b, k, kernel, BlendMode::Union);
                let h = 1.0 - (f64::from(a) - f64::from(b)).abs() / w;
                let off = f64::from(got) - smin_ref(kernel, f64::from(a), f64::from(b), kd);
                worst[0] = worst[0].max(off.abs());
                if h > 0.1 {
                    zones[0] += 1;
                    let plain = f64::from(smooth_min(a, b, (kd / 1.1) as f32));
                    worst[1] = worst[1].max((f64::from(got) - (plain - w / 1200.0)).abs());
                } else if h > -0.1 {
                    zones[1] += 1;
                } else {
                    zones[2] += 1;
                    if (a - b).abs() >= k {
                        assert_eq!(got, a.min(b), "k={k} a={a} b={b}");
                    }
                }
            }
        }
    }
    assert!(zones.iter().all(|&n| n > 1000), "places {zones:?}");
    assert!(worst[0] < 4e-7, "against the closed form: {}", worst[0]);
    assert!(worst[1] < 4e-7, "against the quadratic: {}", worst[1]);
}

/// The second derivative of the blend along `x` runs through both seams without a jump; that of the plain
/// quadratic, read in the same way, jumps at its end.
///
/// The limit, for the width k = 1 and the step e = 1/100: the second derivative rises to 0.55/k over the
/// soft end, which is 2k/11 long, so from one second difference to the next it changes by at most
/// (0.55/k)·e/(2k/11) = 0.03025. A value is off by at most 6e-8 (its own rounding and that of its place),
/// and two second differences hold 8 values, each over e²: 8 · 6e-8 / e² = 0.0048. The plain quadratic
/// changes by all of 0.55 at one place, of which one step shows at least half.
#[test]
fn soft_quadratic_has_no_jump_in_its_second_derivative() {
    use alice_sdf::operations::smooth_min;
    // the largest change from one second difference to the next, in units of 1/k, step k/100
    let largest = |f: &dyn Fn(f32) -> f32| {
        let at = |i: i32| f64::from(f(i as f32 / 100.0));
        let second = |i: i32| (at(i + 1) - 2.0 * at(i) + at(i - 1)) * 1e4;
        (2..125).fold(0.0f64, |m, i| m.max((second(i + 1) - second(i)).abs()))
    };
    let kernel = SmoothKernel::QuadraticSoftFifth;
    let soft = largest(&|x| smooth_blend(0.0, x, 1.0, kernel, BlendMode::Union));
    let plain = largest(&|x| smooth_min(0.0, x, 1.0 / 1.1));
    let (step, rounding) = (0.01f64, 8.0 * 6e-8 * 1e4);
    let limit = 0.55 * step / (2.0 / 11.0) + rounding;
    assert!(soft < limit, "the soft end jumps by {soft}, limit {limit}");
    let half = 0.5 * 0.55 - rounding;
    assert!(
        plain > half,
        "the control doesn't jump: {plain}, at least {half}"
    );
}

/// The weights of the blend are the derivatives of the closed form, in each of the three zones of the
/// quadratic with the soft end: the difference quotient of the separately written value, step k/10000.
#[test]
fn soft_quadratic_weights_are_the_difference_quotients_in_every_zone() {
    use alice_sdf::operations::smooth_blend_weights;
    let kernel = SmoothKernel::QuadraticSoftFifth;
    let mut zones = [0usize; 3];
    let mut worst = [0.0f64; 3];
    for &k in &[0.05f32, 0.3, 1.0] {
        let kd = f64::from(k);
        let e = kd * 1e-4;
        for i in 1..=2400 {
            let x = k * (i as f32 / 2000.0);
            let xd = f64::from(x);
            let want =
                (smin_ref(kernel, 0.0, xd + e, kd) - smin_ref(kernel, 0.0, xd - e, kd)) / (2.0 * e);
            let (near, far) = smooth_blend_weights(0.0, x, k, kernel, BlendMode::Union);
            let h = 1.0 - xd * 1.1 / kd;
            let zone = if h > 0.1 {
                0
            } else {
                1 + usize::from(h <= -0.1)
            };
            zones[zone] += 1;
            let off = (f64::from(far) - want)
                .abs()
                .max((f64::from(near) - (1.0 - want)).abs());
            worst[zone] = worst[zone].max(off);
        }
    }
    assert!(zones.iter().all(|&n| n > 1000), "places {zones:?}");
    assert!(
        worst.iter().all(|&w| w < 4e-7),
        "full, soft end, beyond: {worst:?}"
    );
}

/// The bound the interval evaluator subtracts is at least the deficit at equal distances and at most
/// one part in a thousand above it, for every kernel.
#[test]
fn deficit_bound_covers_the_deficit_closely() {
    for kernel in KERNELS {
        let bound = f64::from(kernel.max_deficit_per_width());
        let exact = deficit(kernel);
        assert!(
            bound >= exact && bound <= exact * 1.001,
            "{kernel:?}: bound {bound}, deficit {exact}"
        );
    }
}

/// The numbers written in a shader text, in order (names such as `f32` are not numbers).
fn numbers(text: &str) -> Vec<&str> {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'))
        .filter(|t| t.starts_with(|c: char| c.is_ascii_digit()))
        .collect()
}

/// The WGSL text of every kernel carries the numbers of its GLSL and HLSL text, in the same order. The
/// HLSL text is compiled and compared with the CPU elsewhere.
#[test]
fn shader_texts_of_a_kernel_carry_the_same_numbers() {
    use alice_sdf::operations::{
        smooth_blend_helper_glsl, smooth_blend_helper_hlsl, smooth_blend_helper_name,
        smooth_blend_helper_wgsl,
    };
    for kernel in KERNELS {
        let name = smooth_blend_helper_name(kernel);
        let wgsl = numbers(smooth_blend_helper_wgsl(name).unwrap());
        assert!(wgsl.len() >= 3, "{name}: {wgsl:?}");
        assert_eq!(
            numbers(smooth_blend_helper_glsl(name).unwrap()),
            wgsl,
            "{name}"
        );
        assert_eq!(
            numbers(smooth_blend_helper_hlsl(name).unwrap()),
            wgsl,
            "{name}"
        );
    }
}

/// The tree evaluator, the compiled bytecode and the operator agree to the bit.
#[test]
fn tree_and_compiled_agree() {
    let a = SdfNode::sphere(0.6).translate(-0.35, 0.0, 0.0);
    let b = SdfNode::box3d(0.4, 0.5, 0.3).translate(0.4, 0.1, 0.0);
    for kernel in KERNELS {
        for mode in MODES {
            let node = SdfNode::smooth_blend(a.clone(), b.clone(), 0.35, kernel, mode);
            let compiled = CompiledSdf::compile(&node);
            for i in 0..200 {
                let t = i as f32 / 200.0;
                let p = Vec3::new(t * 2.0 - 1.0, (t * 7.0).sin() * 0.8, (t * 3.0).cos() * 0.5);
                let tree = eval(&node, p);
                let comp = eval_compiled(&compiled, p);
                assert_eq!(
                    tree.to_bits(),
                    comp.to_bits(),
                    "{kernel:?} {mode:?} at {p:?}"
                );
            }
        }
    }
}

/// The analytic gradient (`eval_gradient`, from `smooth_blend_weights`)
/// against central differences of the tree evaluator, away from the
/// operands' own creases.
#[test]
fn analytic_gradient_matches_central_differences() {
    use alice_sdf::eval::eval_gradient;
    let a = SdfNode::sphere(0.6).translate(-0.35, 0.0, 0.0);
    let b = SdfNode::sphere(0.5).translate(0.4, 0.1, 0.0);
    let h = 1e-3f32;
    for kernel in KERNELS {
        for mode in MODES {
            let node = SdfNode::smooth_blend(a.clone(), b.clone(), 0.35, kernel, mode);
            let mut compared = 0;
            let mut worst = 0.0f32;
            for i in 0..400 {
                let t = i as f32 / 400.0;
                let p = Vec3::new(t * 2.4 - 1.2, (t * 13.0).sin() * 0.9, (t * 5.0).cos() * 0.7);
                // skip the spheres' centres, where their own gradient is undefined
                if (p - Vec3::new(-0.35, 0.0, 0.0)).length() < 0.05
                    || (p - Vec3::new(0.4, 0.1, 0.0)).length() < 0.05
                {
                    continue;
                }
                let fd = Vec3::new(
                    eval(&node, p + Vec3::X * h) - eval(&node, p - Vec3::X * h),
                    eval(&node, p + Vec3::Y * h) - eval(&node, p - Vec3::Y * h),
                    eval(&node, p + Vec3::Z * h) - eval(&node, p - Vec3::Z * h),
                ) / (2.0 * h);
                let g = eval_gradient(&node, p);
                worst = worst.max((g - fd).length());
                compared += 1;
            }
            assert!(compared > 350, "{kernel:?} {mode:?}: {compared}");
            assert!(
                worst < 5e-3,
                "{kernel:?} {mode:?}: |grad − fd| up to {worst}"
            );
        }
    }
}

/// `.asdf.json` round trip keeps the kernel and mode (bit-identical
/// distances), and a reader refuses a kernel or mode name it does not know.
#[test]
fn asdf_json_round_trip_and_unknown_names() {
    use alice_sdf::io::{from_json_string, to_json_string};
    let a = SdfNode::sphere(0.6).translate(-0.35, 0.0, 0.0);
    let b = SdfNode::box3d(0.4, 0.5, 0.3).translate(0.4, 0.1, 0.0);
    for kernel in KERNELS {
        for mode in MODES {
            let node = SdfNode::smooth_blend(a.clone(), b.clone(), 0.35, kernel, mode);
            let json = to_json_string(&SdfTree::new(node.clone())).unwrap();
            let back = from_json_string(&json).unwrap().root;
            for i in 0..50 {
                let p = Vec3::new(i as f32 * 0.04 - 1.0, 0.1, -0.2);
                assert_eq!(eval(&node, p).to_bits(), eval(&back, p).to_bits());
            }
            let kname = format!("\"{kernel:?}\"");
            let mname = format!("\"{mode:?}\"");
            assert!(json.contains(&kname) && json.contains(&mname), "{json}");
            let bad_kernel = json.replace(&kname, "\"Hyperbolic\"");
            assert!(
                from_json_string(&bad_kernel).is_err(),
                "unknown kernel accepted"
            );
            let bad_mode = json.replace(&mname, "\"Xor\"");
            assert!(
                from_json_string(&bad_mode).is_err(),
                "unknown mode accepted"
            );
        }
    }
}
