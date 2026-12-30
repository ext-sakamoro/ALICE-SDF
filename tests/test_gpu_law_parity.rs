//! GPU ↔ CPU parity for the laws touched by the 1.10.3 / 1.11.0 parity work:
//! cell / sector snapping (`floor(x + 0.5)`, `p * (1 / s)` operands), the
//! `x < 0 ? -1 : 1` sign convention (pyramid, hex prism), scale applied after
//! non-linear blends, the stable exp-smooth form, and the taper law (the
//! WGSL / GLSL / HLSL transpilers emitted `1 + y * f` — a mirrored taper —
//! until 1.11.0).
//!
//! Runs the WGSL path through `GpuEvaluator` when an adapter is available and
//! skips otherwise (CI runners have no GPU; run locally after touching a law,
//! the port parity rule).
//!
//! Author: Moroya Sakamoto
#![allow(
    clippy::disallowed_methods,
    reason = "test code: the platform libm and fused mul_add serve as independent references"
)]
#![cfg(feature = "gpu")]

mod common;

#[path = "common/gpu_batches.rs"]
mod gpu_batches;

use alice_sdf::compiled::{GpuEvaluator, TranspileMode, WgslShader};
use alice_sdf::prelude::*;
use glam::Vec2;

/// Deterministic LCG points in a ±3 box, plus the cell / sector / base-plane
/// ties the laws are sensitive to.
fn points(n: usize) -> Vec<Vec3> {
    let mut state: u64 = 0x6e01_5e00_0000_0001;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (((state >> 40) as f32) / ((1u64 << 24) as f32)).mul_add(6.0, -3.0)
    };
    let mut pts: Vec<Vec3> = (0..n).map(|_| Vec3::new(next(), next(), next())).collect();
    for i in -6..=6 {
        let v = i as f32 * 0.5;
        pts.push(Vec3::new(v, 0.0, 0.0));
        pts.push(Vec3::new(0.0, v, 0.0));
        pts.push(Vec3::new(v, v, -v));
    }
    pts
}

fn gpu_or_skip(node: &SdfNode) -> Option<GpuEvaluator> {
    // the shader GpuEvaluator::new builds, checked as SPIR-V before any driver sees it
    if let Ok(shader) = WgslShader::try_transpile_with_node_data(node, TranspileMode::Hardcoded) {
        common::spirv::assert_wgsl_encodes(&shader.to_compute_shader());
    }
    match GpuEvaluator::new(node) {
        Ok(g) => Some(g),
        Err(e) => {
            // CI's gpu-parity job (software Vulkan / lavapipe) sets
            // ALICE_SDF_REQUIRE_GPU=1 so that "no adapter" is a failure, not a
            // silent skip — this test is the only oracle for the transpilers.
            assert!(
                std::env::var_os("ALICE_SDF_REQUIRE_GPU").is_none(),
                "ALICE_SDF_REQUIRE_GPU is set but no GPU adapter was found: {e}"
            );
            eprintln!("skipping GPU law parity: {e}");
            None
        }
    }
}

fn assert_gpu_matches_cpu(name: &str, node: &SdfNode, abs_tol: f32) {
    let Some(gpu) = gpu_or_skip(node) else {
        return;
    };
    let pts = points(2048);
    let got = gpu.eval_batch(&pts).expect("gpu eval");
    let mut worst = (0.0_f32, Vec3::ZERO, 0.0_f32, 0.0_f32);
    for (p, g) in pts.iter().zip(&got) {
        let c = eval(node, *p);
        // relative: the taper guard makes |d| ~ 1e6 on its singular plane
        let diff = (g - c).abs() / c.abs().max(1.0);
        if diff > worst.0 {
            worst = (diff, *p, c, *g);
        }
    }
    assert!(
        worst.0 <= abs_tol,
        "{name}: GPU/CPU drift {:.3e} at {:?} (cpu={} gpu={})",
        worst.0,
        worst.1,
        worst.2,
        worst.3
    );
    eprintln!(
        "{name}: max |gpu - cpu| = {:.3e} over {} points",
        worst.0,
        pts.len()
    );
}

/// The quadratic Bezier at `p = ky - kx * kx = 0` and just below it (ALICE-Law G3).
///
/// The GPU text takes `sqrt(kx * kx - ky)` in the three-root branch where it took
/// `sqrt(-p)`; at `p = +0` those differ in the sign of zero. That branch runs only for
/// `h = q * q + 4 * p^3 < 0`, which needs `p < 0`: at `p = ±0`, `h = q * q ± 0 >= 0`
/// and the one-root branch runs. With `p0 = p1` (so `kx = kz = 0`) and a sample on the
/// line through `p0` perpendicular to `p2 - p0` (so `ky = 0`), `p` and `q` are exactly
/// 0; a small step along `p2 - p0` gives a tiny negative `p` in the three-root branch.
/// oracle: on that line the curve's nearest point is `p0`, so the swept distance is the
/// child's at `(|z|, y)` (a sphere: `sqrt(z^2 + y^2) - r`), independent of either branch.
#[test]
fn bezier_at_p_zero_and_just_below_gpu_matches_cpu() {
    let r = 0.1_f32;
    let node = SdfNode::sphere(r).sweep_bezier(Vec2::ZERO, Vec2::ZERO, Vec2::new(1.0, 0.0));
    let mut pts = Vec::new();
    for &x in &[0.0_f32, 1e-7, 1e-5, 1e-3] {
        for &y in &[-0.2_f32, 0.0, 0.15] {
            for k in -5..=5 {
                pts.push(Vec3::new(x, y, k as f32 * 0.1));
            }
        }
    }
    // the CPU reference, against the closed form on the perpendicular line
    for p in pts.iter().filter(|p| p.x == 0.0) {
        let want = (p.z * p.z + p.y * p.y).sqrt() - r;
        let got = eval(&node, *p);
        assert!(
            (got - want).abs() <= 1e-6,
            "cpu at {p:?}: {got} want {want}"
        );
    }
    let Some(gpu) = gpu_or_skip(&node) else {
        return;
    };
    let got = gpu_batches::eval_in_batches(&gpu, &pts).expect("gpu eval");
    assert_eq!(got.len(), pts.len());
    for (p, g) in pts.iter().zip(&got) {
        let c = eval(&node, *p);
        assert!(
            g.is_finite() && (g - c).abs() <= 1e-5,
            "{p:?}: cpu={c} gpu={g}"
        );
    }
    eprintln!(
        "bezier at p = 0 and just below: {} points, GPU = CPU within 1e-5",
        pts.len()
    );
}

fn offset_sphere() -> SdfNode {
    SdfNode::sphere(0.3).translate(0.6, 0.0, 0.0)
}

#[test]
fn taper_gpu_matches_cpu() {
    // pre-1.11.0 the shader mirrored the taper (1 + y f instead of 1 - y f)
    assert_gpu_matches_cpu("taper", &SdfNode::box3d(1.0, 1.0, 1.0).taper(0.5), 1e-4);
    assert_gpu_matches_cpu(
        "taper_negative",
        &SdfNode::box3d(1.0, 1.0, 1.0).taper(-0.5),
        1e-4,
    );
}

#[test]
fn repeat_laws_gpu_match_cpu_at_ties() {
    assert_gpu_matches_cpu(
        "repeat_infinite_offset",
        &offset_sphere().repeat_infinite(2.0, 2.0, 2.0),
        1e-4,
    );
    assert_gpu_matches_cpu(
        "repeat_finite_offset",
        &offset_sphere().repeat_finite([3, 2, 3], Vec3::splat(2.0)),
        1e-4,
    );
    assert_gpu_matches_cpu(
        "repeat_cells_mirror",
        &offset_sphere()
            .repeat_cells(Vec3::splat(2.0), None, true)
            .unwrap(),
        1e-4,
    );
    assert_gpu_matches_cpu(
        "repeat_cells_finite_mirror",
        &offset_sphere()
            .repeat_cells(Vec3::splat(2.0), Some([3, 2, 3]), true)
            .unwrap(),
        1e-4,
    );
    // atan2 on the GPU is not libm, so an *exact* sector tie (count 4 on the
    // diagonals, odd counts at π) can resolve differently on the GPU — that is
    // the documented GPU transcendental domain, not a law drift. Count 6 has no
    // tie on the sample grid; away from ties the sector choice must agree.
    assert_gpu_matches_cpu(
        "polar_repeat_offset",
        &SdfNode::sphere(0.3)
            .translate(0.8, 0.0, 0.2)
            .polar_repeat(6),
        5e-3,
    );
}

/// 3.1.0: the shaders' `alice_atan2` returns the CPU law's exact constants on
/// the axes (`atan2(±0, x < 0) = ±π`, `atan2(y, ±0) = ±π/2`), so a sector
/// boundary that lies on an axis (odd counts at π, count 4 at ±π/2) snaps to
/// the same sector as the CPU. The diagonal ties of count 4 depend on the
/// GPU's `atan` last ulp and stay in the tolerance domain.
#[test]
fn polar_axis_ties_gpu_match_cpu() {
    let Some(_) = gpu_or_skip(&SdfNode::sphere(1.0)) else {
        return;
    };
    let base = SdfNode::sphere(0.3).translate(0.8, 0.0, 0.2);
    for count in [3u32, 5, 7] {
        let node = base.clone().polar_repeat(count);
        let gpu = GpuEvaluator::new(&node).expect("gpu");
        let mut pts = Vec::new();
        for i in 1..=12 {
            let v = i as f32 * 0.25;
            // on the -x axis (angle π), +x axis (0) and both z half-axes (±π/2)
            pts.push(Vec3::new(-v, 0.1, 0.0));
            pts.push(Vec3::new(-v, 0.1, -0.0));
            pts.push(Vec3::new(v, 0.1, 0.0));
            pts.push(Vec3::new(0.0, 0.1, v));
            pts.push(Vec3::new(0.0, 0.1, -v));
            pts.push(Vec3::new(-0.0, 0.1, -v));
        }
        let got = gpu_batches::eval_in_batches(&gpu, &pts).expect("gpu eval");
        for (p, g) in pts.iter().zip(&got) {
            let c = eval(&node, *p);
            assert!(
                (g - c).abs() <= 1e-4 * c.abs().max(1.0),
                "polar_repeat({count}) @ {p:?}: gpu {g} vs cpu {c}"
            );
        }
    }
}

#[test]
fn sign_convention_gpu_matches_cpu() {
    assert_gpu_matches_cpu("pyramid", &SdfNode::pyramid(1.5), 1e-4);
    assert_gpu_matches_cpu("hex_prism", &SdfNode::hex_prism(1.0, 0.5), 1e-4);
}

#[test]
fn scale_after_blend_gpu_matches_cpu() {
    assert_gpu_matches_cpu(
        "scale_exp_smooth_union",
        &SdfNode::sphere(1.0)
            .exp_smooth_union(SdfNode::sphere(1.0).translate(1.0, 0.0, 0.0), 0.8625)
            .scale(0.25),
        1e-4,
    );
    assert_gpu_matches_cpu(
        "scale_smooth_union_round",
        &offset_sphere()
            .smooth_union(SdfNode::box3d(0.5, 0.5, 0.5), 0.4)
            .scale(0.5)
            .round(0.1)
            .scale(2.0),
        1e-4,
    );
}

#[test]
fn exp_smooth_far_gpu_matches_cpu() {
    // d ≫ k: the textbook form underflowed to log(0); the stable form is finite
    assert_gpu_matches_cpu(
        "exp_smooth_union_far",
        &SdfNode::sphere(0.05)
            .exp_smooth_union(SdfNode::box3d(1.5, 1.5, 0.05), 0.125)
            .scale(0.25),
        1e-4,
    );
}

/// The five GDF polyhedra had no shader helper at all until 1.10.3 (the
/// walker emitted `sdf_tetrahedron(...)` but no transpiler defined it), and
/// `ColumnsUnion` emitted a truncated declaration. Both were found by
/// `tests/test_transpiler_naga_validate.rs`; this pins the ported laws.
#[test]
fn polyhedra_and_columns_gpu_match_cpu() {
    assert_gpu_matches_cpu("tetrahedron", &SdfNode::tetrahedron(0.7), 1e-5);
    assert_gpu_matches_cpu("dodecahedron", &SdfNode::dodecahedron(0.7), 1e-5);
    assert_gpu_matches_cpu("icosahedron", &SdfNode::icosahedron(0.7), 1e-5);
    assert_gpu_matches_cpu(
        "truncated_octahedron",
        &SdfNode::truncated_octahedron(0.7),
        1e-5,
    );
    assert_gpu_matches_cpu(
        "truncated_icosahedron",
        &SdfNode::truncated_icosahedron(0.7),
        1e-5,
    );
    assert_gpu_matches_cpu(
        "columns_union",
        &SdfNode::sphere(0.8).columns_union(SdfNode::box3d(1.0, 0.5, 0.5), 0.3, 3.0),
        1e-4,
    );
}

/// On and beside the middle planes of an ellipsoid the shader's root search keeps its digits as the
/// CPU's does (`tests/test_ellipsoid_middle_plane_oracle.rs` compares the CPU with known distances):
/// the grid of [`points`] has no place that close to a plane without lying on it.
#[test]
fn ellipsoid_beside_its_middle_planes_gpu_matches_cpu() {
    for radii in [
        [1.3_f32, 1.1, 1.0],
        [1.0, 2.0, 2.0],
        [3.0, 0.5, 1.0],
        [1.0, 1.0, 1.0],
    ] {
        let node = SdfNode::ellipsoid(radii[0], radii[1], radii[2]);
        let Some(gpu) = gpu_or_skip(&node) else {
            return;
        };
        let mut pts = Vec::new();
        for axis in 0..3 {
            for off in [
                0.0, 1e-14, 1e-12, 1e-10, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2,
            ] {
                for k in 0..25 {
                    let mut p = [0.0_f32; 3];
                    p[axis] = if k % 2 == 0 { off } else { -off };
                    p[(axis + 1) % 3] = 0.06 * (k % 5) as f32;
                    p[(axis + 2) % 3] = -0.06 * (k / 5) as f32;
                    pts.push(Vec3::from_array(p));
                }
            }
        }
        let got = gpu_batches::eval_in_batches(&gpu, &pts).expect("gpu eval");
        assert_eq!(got.len(), 825);
        for (p, g) in pts.iter().zip(&got) {
            let c = eval(&node, *p);
            assert!(
                (g - c).abs() <= 1e-5 * c.abs().max(1.0),
                "ellipsoid {radii:?} at {p:?}: gpu {g}, cpu {c}"
            );
        }
        eprintln!("ellipsoid {radii:?}: {} places by its planes", pts.len());
    }
}

/// Laws replaced with exact forms in 1.11.0 (methods also known from Inigo
/// Quilez's articles; the previous
/// versions jumped or were not distance fields; found by the Lipschitz
/// property test). Shader helpers are mirrored line by line.
#[test]
fn iq_exact_ports_gpu_match_cpu() {
    assert_gpu_matches_cpu("egg", &SdfNode::egg(1.0, 0.4), 1e-5);
    assert_gpu_matches_cpu(
        "horseshoe",
        &SdfNode::horseshoe(0.8, 0.9, 0.6, 0.2, 0.3),
        1e-5,
    );
    // pow(x, 1/3) / acos on the GPU are not libm: 1e-4 relative
    assert_gpu_matches_cpu("blobby_cross", &SdfNode::blobby_cross(1.2, 0.5), 1e-4);
    assert_gpu_matches_cpu(
        "sweep_bezier",
        &SdfNode::sphere(0.3).sweep_bezier(
            glam::Vec2::new(-1.5, -0.5),
            glam::Vec2::new(0.0, 1.5),
            glam::Vec2::new(1.5, -0.5),
        ),
        1e-4,
    );
    assert_gpu_matches_cpu(
        "stairs",
        &SdfNode::try_stairs(0.4, 0.3, 5, 0.5).expect("5 steps"),
        1e-5,
    );
    // sin / cos / atan2 on the GPU are not libm: 1e-4 relative
    assert_gpu_matches_cpu("helix", &SdfNode::helix(1.0, 0.2, 0.7, 1.5), 1e-4);
    assert_gpu_matches_cpu("ellipsoid", &SdfNode::ellipsoid(1.2, 0.6, 0.9), 1e-5);
    assert_gpu_matches_cpu("ellipsoid_flat", &SdfNode::ellipsoid(1.0, 1.0, 0.1), 1e-5);
    assert_gpu_matches_cpu(
        "ellipsoid_axis_aligned_queries",
        &SdfNode::ellipsoid(3.0, 1.0, 0.5).translate(0.5, 0.0, 0.0),
        1e-5,
    );
}

/// Worst relative drift of `got` from the tree evaluator over `pts`.
fn projective_worst(node: &SdfNode, pts: &[Vec3], got: &[f32]) -> (f32, Vec3, f32, f32) {
    let mut worst = (0.0_f32, Vec3::ZERO, 0.0_f32, 0.0_f32);
    for (p, g) in pts.iter().zip(got) {
        let c = eval(node, *p);
        let diff = (g - c).abs() / c.abs().max(1.0);
        if diff > worst.0 {
            worst = (diff, *p, c, *g);
        }
    }
    worst
}

/// `ProjectiveTransform` away from the identity through the WGSL transpiler,
/// at the corpus sweep's tolerance. The corpus entry is the identity, which a
/// transpiler that forwards the child (as all three did until this test)
/// also renders correctly.
#[test]
fn projective_transform_wgsl_matches_cpu() {
    let node = common::corpus::projective_nonidentity();
    let pts = points(2048);
    common::corpus::assert_projective_case_discriminates(&pts, 1e-4);
    let Some(gpu) = gpu_or_skip(&node) else {
        return;
    };
    let got = gpu.eval_batch(&pts).expect("gpu eval");
    assert_eq!(got.len(), pts.len());
    let w = projective_worst(&node, &pts, &got);
    eprintln!(
        "WGSL projective parity: {} points, worst {:.3e} at {:?}",
        pts.len(),
        w.0,
        w.1
    );
    assert!(
        w.0 <= 1e-4,
        "projective: WGSL/CPU drift {:.3e} at {:?} (cpu={} gpu={})",
        w.0,
        w.1,
        w.2,
        w.3
    );
}

/// The GLSL transpiler's output on the GPU (wgpu compiles it through naga's
/// GLSL front end) against the CPU, over the whole corpus. Until 2.1.0 the
/// GLSL path was only parsed and validated (`test_transpiler_naga_validate`);
/// this is its execution oracle, the same standing as the WGSL one.
#[cfg(feature = "glsl")]
mod glsl_execution {
    use super::*;
    use alice_sdf::compiled::glsl::{GlslShader, GlslTranspileMode};

    #[test]
    fn every_corpus_node_matches_cpu_through_glsl() {
        use alice_sdf::compiled::shader_unsupported_nodes;
        // `corpus()` lives in tests/common; the WGSL tests above use hand-picked
        // laws, the GLSL oracle covers every node the transpilers accept.
        let corpus = crate::common::corpus::corpus();
        // Random points only: the appended ties (`atan2(0, -1) = π` on a sector
        // boundary) are where naga's GLSL `atan(y, x)` lowering and the CPU
        // disagree on the sign of π — a documented platform-dependent tie
        // (`repeat_laws_gpu_match_cpu_at_ties` pins the WGSL side).
        let pts: Vec<Vec3> = points(1024).into_iter().take(1024).collect();
        let mut failures = Vec::new();
        let mut checked = 0usize;
        for (name, node) in corpus {
            // Nodes the transpilers cannot express evaluate their child as-is
            // (`shader_unsupported_nodes` is the single list); they are not a
            // parity question until they are implemented.
            if !shader_unsupported_nodes(&node).is_empty() {
                continue;
            }
            let shader = GlslShader::transpile(&node, GlslTranspileMode::Hardcoded);
            let gpu = match GpuEvaluator::from_glsl_compute(&common::spirv::checked_glsl(
                shader.to_vulkan_compute_shader(),
            ))
            .map(|c| c.into_parts().0)
            {
                Ok(g) => g,
                Err(e) => {
                    assert!(
                        std::env::var_os("ALICE_SDF_REQUIRE_GPU").is_none(),
                        "{name}: ALICE_SDF_REQUIRE_GPU is set but the GLSL module failed: {e}"
                    );
                    eprintln!("skipping GLSL execution parity ({name}): {e}");
                    return;
                }
            };
            // the long programs in small submits: on a software rasteriser the limit's points are
            // more than one wait's work. The time and the zeros go to the log, so a slow or
            // unfinished dispatch shows which node it was
            let long = name.starts_with("loft") || name.contains("stack");
            let started = std::time::Instant::now();
            if long {
                eprintln!("GLSL parity {name}: dispatching");
            }
            let got = if long {
                gpu_batches::eval_in_small_batches(&gpu, &pts, 64)
            } else {
                gpu_batches::eval_in_batches(&gpu, &pts)
            }
            .unwrap_or_else(|e| panic!("{name}: gpu eval after {:?}: {e}", started.elapsed()));
            if long {
                eprintln!(
                    "GLSL parity {name}: {:.2} s, {} of {} results exactly zero",
                    started.elapsed().as_secs_f32(),
                    got.iter().filter(|g| **g == 0.0).count(),
                    got.len()
                );
            }
            let mut worst = 0.0f32;
            let mut max_abs = 0.0f32;
            for (p, g) in pts.iter().zip(&got) {
                let c = eval(&node, *p);
                let tol = 1e-4 * c.abs().max(1.0);
                let diff = (g - c).abs();
                max_abs = max_abs.max(diff);
                if diff > tol && diff > worst {
                    worst = diff;
                }
            }
            checked += 1;
            // the loft laws are long programs: their compared count and largest difference go to
            // the log, so a run shows they were measured and by how much
            if name.starts_with("loft") {
                eprintln!(
                    "GLSL parity {name}: {} points, max |gpu - cpu| {max_abs:.3e}",
                    pts.len()
                );
            }
            if worst > 0.0 {
                failures.push(format!("{name}: GLSL/CPU drift {worst:.3e}"));
            }
        }
        eprintln!("GLSL execution parity: {checked} corpus nodes");
        assert!(checked > 100, "corpus too small: {checked}");
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// `ProjectiveTransform` away from the identity through the GLSL
    /// transpiler (the corpus entry is the identity, see
    /// `projective_transform_wgsl_matches_cpu`).
    #[test]
    fn projective_transform_glsl_matches_cpu() {
        let node = crate::common::corpus::projective_nonidentity();
        let pts = points(2048);
        crate::common::corpus::assert_projective_case_discriminates(&pts, 1e-4);
        let shader = GlslShader::transpile(&node, GlslTranspileMode::Hardcoded);
        let gpu = match GpuEvaluator::from_glsl_compute(&common::spirv::checked_glsl(
            shader.to_vulkan_compute_shader(),
        ))
        .map(|c| c.into_parts().0)
        {
            Ok(g) => g,
            Err(e) => {
                assert!(
                    std::env::var_os("ALICE_SDF_REQUIRE_GPU").is_none(),
                    "ALICE_SDF_REQUIRE_GPU is set but the GLSL module failed: {e}"
                );
                eprintln!("skipping GLSL projective parity: {e}");
                return;
            }
        };
        let got = gpu.eval_batch(&pts).expect("gpu eval");
        assert_eq!(got.len(), pts.len());
        let w = super::projective_worst(&node, &pts, &got);
        eprintln!(
            "GLSL projective parity: {} points, worst {:.3e} at {:?}",
            pts.len(),
            w.0,
            w.1
        );
        assert!(
            w.0 <= 1e-4,
            "projective: GLSL/CPU drift {:.3e} at {:?} (cpu={} gpu={})",
            w.0,
            w.1,
            w.2,
            w.3
        );
    }
}

/// Every corpus node through the WGSL path. The hand-picked tests above
/// cover the laws touched by specific fixes; this one is the blanket oracle
/// (16 of 142 nodes drifted when it was first run in 2.1.0 — heart / pie /
/// vesica / box frame / three TPMS / columns / bend / extrude / displacement
/// / octant mirror were different laws in the shaders, and rounded cylinder
/// was wrong on the CPU).
#[test]
fn every_corpus_node_matches_cpu_through_wgsl() {
    use alice_sdf::compiled::shader_unsupported_nodes;
    // Random points only — exact ties (a sector boundary at atan2 = π, a
    // columns cell boundary) are platform-dependent on the GPU and are
    // pinned separately by `repeat_laws_gpu_match_cpu_at_ties`.
    let pts: Vec<Vec3> = points(1024).into_iter().take(1024).collect();
    let mut failures = Vec::new();
    let mut checked = 0usize;
    for (name, node) in common::corpus::corpus() {
        if !shader_unsupported_nodes(&node).is_empty() {
            continue;
        }
        let Some(gpu) = gpu_or_skip(&node) else {
            return;
        };
        let got = gpu.eval_batch(&pts).expect("gpu eval");
        let mut worst = 0.0f32;
        let mut max_abs = 0.0f32;
        for (p, g) in pts.iter().zip(&got) {
            let c = eval(&node, *p);
            let tol = 1e-4 * c.abs().max(1.0);
            let diff = (g - c).abs();
            max_abs = max_abs.max(diff);
            if diff > tol && diff > worst {
                worst = diff;
            }
        }
        checked += 1;
        // the loft laws are long programs: their compared count and largest difference go to
        // the log, so a run shows they were measured and by how much
        if name.starts_with("loft") {
            eprintln!(
                "WGSL parity {name}: {} points, max |gpu - cpu| {max_abs:.3e}",
                pts.len()
            );
        }
        if worst > 0.0 {
            failures.push(format!("{name}: WGSL/CPU drift {worst:.3e}"));
        }
    }
    eprintln!("WGSL execution parity: {checked} corpus nodes");
    assert!(checked > 100, "corpus too small: {checked}");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[cfg(feature = "glsl")]
mod glsl_axis_ties {
    use super::*;
    use alice_sdf::compiled::{GlslShader, GlslTranspileMode};

    /// GLSL twin of `polar_axis_ties_gpu_match_cpu`: naga's GLSL `atan(y, x)`
    /// lowering disagreed with the CPU on the sign of π at `atan2(0, -x)`
    /// (why `every_corpus_node_matches_cpu_through_glsl` samples random
    /// points only); `alice_atan2` pins those ties.
    #[test]
    fn polar_axis_ties_glsl_match_cpu() {
        let base = SdfNode::sphere(0.3).translate(0.8, 0.0, 0.2);
        for count in [3u32, 5, 7] {
            let node = base.clone().polar_repeat(count);
            let shader = GlslShader::transpile(&node, GlslTranspileMode::Hardcoded);
            let gpu = match GpuEvaluator::from_glsl_compute(&common::spirv::checked_glsl(
                shader.to_vulkan_compute_shader(),
            ))
            .map(|c| c.into_parts().0)
            {
                Ok(g) => g,
                Err(e) => {
                    assert!(
                        std::env::var_os("ALICE_SDF_REQUIRE_GPU").is_none(),
                        "ALICE_SDF_REQUIRE_GPU is set but the GLSL module failed: {e}"
                    );
                    eprintln!("skipping GLSL axis ties: {e}");
                    return;
                }
            };
            let mut pts = Vec::new();
            for i in 1..=12 {
                let v = i as f32 * 0.25;
                pts.push(Vec3::new(-v, 0.1, 0.0));
                pts.push(Vec3::new(-v, 0.1, -0.0));
                pts.push(Vec3::new(v, 0.1, 0.0));
                pts.push(Vec3::new(0.0, 0.1, v));
                pts.push(Vec3::new(0.0, 0.1, -v));
                pts.push(Vec3::new(-0.0, 0.1, -v));
            }
            let got = gpu_batches::eval_in_batches(&gpu, &pts).expect("gpu eval");
            for (p, g) in pts.iter().zip(&got) {
                let c = eval(&node, *p);
                assert!(
                    (g - c).abs() <= 1e-4 * c.abs().max(1.0),
                    "polar_repeat({count}) @ {p:?}: glsl {g} vs cpu {c}"
                );
            }
        }
    }
}
