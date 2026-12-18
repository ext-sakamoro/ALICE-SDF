//! The loft and stack scenes the shader data oracles share (`test_shader_data_bounds.rs`,
//! `test_shader_read_ranges.rs`), and the contraction budget measured on them
#![allow(dead_code, reason = "each test file uses part of the shared scenes")]

use alice_sdf::prelude::*;
use glam::Vec2;

pub fn circle(r: f32, c: Vec2, m: usize) -> Vec<Vec2> {
    (0..m)
        .map(|j| {
            let (s, co) = alice_det_math::sin_cos(std::f32::consts::TAU * j as f32 / m as f32);
            c + Vec2::new(co, s) * r
        })
        .collect()
}

/// A smooth stack whose data block exceeds the array limit: 70 levels of two loops of 120 control
/// points
pub fn big_smooth_stack() -> SdfNode {
    let levels: Vec<f32> = (0..70).map(|i| -0.35 + 0.01 * i as f32).collect();
    let loops = levels
        .iter()
        .map(|&y| {
            vec![
                circle(0.12 + 0.05 * y, Vec2::new(-0.15, 0.0), 120),
                circle(0.1, Vec2::new(0.15, 0.02 * y), 120),
            ]
        })
        .collect();
    SdfNode::smooth_section_stack(levels, loops, 0.01, 0.1).expect("a valid stack")
}

pub fn section_stack() -> SdfNode {
    let levels = vec![0.0, 0.2, 0.4, 0.6];
    let loops = levels
        .iter()
        .map(|&y| {
            vec![
                circle(0.2 + 0.1 * y, Vec2::ZERO, 24),
                circle(0.05, Vec2::new(0.05, 0.0), 8),
            ]
        })
        .collect();
    SdfNode::section_stack(levels, loops).expect("a valid section stack")
}

pub fn lofts() -> SdfNode {
    let ellipse = |a: f32, b: f32| -> Vec<Vec2> {
        circle(1.0, Vec2::ZERO, 12)
            .iter()
            .map(|p| Vec2::new(a * p.x, b * p.y))
            .collect()
    };
    let curves = SdfNode::loft_curves_capped(
        vec![
            Vec3::ZERO,
            Vec3::new(0.03, 0.3, 0.0),
            Vec3::new(0.05, 0.6, 0.02),
        ],
        Vec3::X,
        vec![ellipse(0.2, 0.12), ellipse(0.18, 0.13), ellipse(0.15, 0.1)],
        [[0.1, 0.0, 0.0], [0.15, 0.06, -0.03]],
    )
    .expect("capped curve loft");
    let polar = SdfNode::loft_capped(
        vec![
            Vec3::ZERO,
            Vec3::new(0.02, 0.3, 0.0),
            Vec3::new(0.0, 0.6, 0.03),
        ],
        Vec3::Z,
        1,
        vec![
            vec![0.15, 0.01, 0.0],
            vec![0.17, 0.0, 0.01],
            vec![0.12, 0.0, 0.0],
        ],
        [0.08, 0.12],
    )
    .expect("capped polar loft");
    curves.union(polar.translate(0.5, 0.0, 0.0))
}

/// The scenes of [`trees`], in its order, without building them
pub const SCENES: &[&str] = &["big_smooth_stack", "section_stack", "lofts", "all"];

/// The parts of [`UNION_SCENE`] in union order, each with its offset (a zero offset adds no
/// translate)
pub const UNION_OFFSETS: &[(&str, [f32; 3])] = &[
    ("big_smooth_stack", [0.0, 0.0, 0.0]),
    ("section_stack", [0.8, 0.0, 0.0]),
    ("lofts", [0.0, 0.0, 0.8]),
];

/// The hard union (a plain `min`) of the parts, left to right, each moved by its offset
///
/// # Panics
/// When `parts` is empty
#[must_use]
pub fn union_of(parts: Vec<(SdfNode, [f32; 3])>) -> SdfNode {
    parts
        .into_iter()
        .map(|(n, [x, y, z])| {
            if x == 0.0 && y == 0.0 && z == 0.0 {
                n
            } else {
                n.translate(x, y, z)
            }
        })
        .reduce(SdfNode::union)
        .expect("a union of no parts")
}

/// The operands of the hard unions at the root of `node`, left to right (a node that is not a
/// hard union is its own single operand, so a smooth union at the root gives one)
#[must_use]
pub fn hard_union_operands(node: &SdfNode) -> Vec<&SdfNode> {
    match node {
        SdfNode::Union { a, b } => {
            let mut v = hard_union_operands(a);
            v.extend(hard_union_operands(b));
            v
        }
        other => vec![other],
    }
}

/// The tree of one scene of [`SCENES`]
#[must_use]
pub fn tree(scene: &str) -> SdfNode {
    match scene {
        "big_smooth_stack" => big_smooth_stack(),
        "section_stack" => section_stack(),
        "lofts" => lofts(),
        "all" => union_of(UNION_OFFSETS.iter().map(|(n, o)| (tree(n), *o)).collect()),
        _ => panic!("no scene {scene}"),
    }
}

pub fn trees() -> Vec<(&'static str, SdfNode)> {
    SCENES.iter().map(|n| (*n, tree(n))).collect()
}

/// The largest gap between the scene's HLSL text compiled as C++ with `-ffp-contract=fast` and
/// with `-ffp-contract=off`, relative to `max(1, |cpu|)`, over the dense points of
/// `test_shader_read_ranges.rs::the_contraction_gap_is_inside_its_budget`, times 4, rounded up over
/// an aarch64 gcc, an arm64 clang and an x86-64 gcc build at `-march=x86-64-v3` (the gaps of the
/// x86-64 build on Ubuntu 26.04: 2.28e-7, 2.31e-7, 2.63e-7; `big_smooth_stack` was raised
/// from 9.1e-7 by it). MEASURED, not derived (no forward error analysis of
/// these laws exists), and the factor 4 is chosen, not derived: a margin for sites a driver fuses
/// that the C++ compiler did not. Removed when no wgpu backend contracts. It stands for what a compiler that fuses `a * b + c` may change, and is the
/// bound the wgpu arm of
/// `test_shader_data_bounds.rs::no_checked_read_leaves_its_proven_range_on_the_gpu` tolerates.
/// The scene `all` is not in this list: it is the hard union (a plain `min`, no smooth blend) of
/// the three, its value at a point is one part's value at that point less the part's offset (the
/// offset subtraction rounds the same in both builds, and `min` adds no arithmetic), and which
/// part wins moves whenever a part's far field changes, so its budget is derived as the largest of
/// the parts' (see [`contraction_budget`]) instead of measured A smooth union would add its own
/// arithmetic and this derivation would not hold for it
pub const CONTRACTION_BUDGET: &[(&str, f32)] = &[
    ("big_smooth_stack", 9.2e-7),
    ("section_stack", 9.3e-7),
    ("lofts", 1.06e-6),
];

/// The scene that is the union of every scene in [`CONTRACTION_BUDGET`]
pub const UNION_SCENE: &str = "all";

/// The contraction budget of a scene: measured for each part, the largest of the parts' for the
/// union (a pinned union budget below a part's would turn red each time a part's far field moves
/// which part wins a point, without any arithmetic having changed)
#[must_use]
pub fn contraction_budget(scene: &str) -> f32 {
    if scene == UNION_SCENE {
        return CONTRACTION_BUDGET
            .iter()
            .map(|(_, b)| *b)
            .fold(0.0, f32::max);
    }
    CONTRACTION_BUDGET
        .iter()
        .find(|(n, _)| *n == scene)
        .map_or_else(|| panic!("no budget for {scene}"), |(_, b)| *b)
}

/// Whether two GPU values of the same point differ by no more than the scene's budget
#[must_use]
pub fn within_contraction_budget(x: f32, y: f32, cpu: f32, budget: f32) -> bool {
    x.is_finite() && y.is_finite() && (x - y).abs() <= budget * cpu.abs().max(1.0)
}
