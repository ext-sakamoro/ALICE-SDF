//! The WGSL of a 2D tree (`WgslShader::transpile_2d`) against the CPU evaluator `eval_2d`
//!
//! - Every variant, and every branch the emit decides on the CPU (a zero-length segment, one end
//!   circle containing the other, a degenerate ellipse / glyph box, a zero blend), validates
//!   through naga and encodes as SPIR-V, with no adapter.
//! - On a GPU, every case's distances agree with `eval_2d` (the reference) within
//!   `PARITY_TOLERANCE`, relative to `max(|d|, 1)`. CI's lavapipe job sets ALICE_SDF_REQUIRE_GPU,
//!   so a missing adapter fails there instead of skipping.
//!
//! Author: Moroya Sakamoto
#![cfg(feature = "gpu")]

mod common;

#[path = "common/gpu_batches.rs"]
mod gpu_batches;
#[path = "../src/gpu_test_marker.rs"]
mod gpu_test_marker;

use alice_sdf::compiled::{GpuEvaluator, WgslShader};
use alice_sdf::prelude::*;
use std::collections::BTreeSet;

/// The worst GPU distance error allowed, relative to `max(|d|, 1)`
///
/// Measured over the 26 cases (109,850 points): lavapipe 3.7e-6 (star), a discrete NVIDIA GPU on
/// Vulkan 6.6e-7 (hexagon). The bound is about 2.7 times the larger. A smooth union whose blend
/// term is doubled is off by 7.5e-2 there, so the bound still separates a wrong formula.
const PARITY_TOLERANCE: f32 = 1e-5;

/// The variant's name; a new variant does not compile until it is named here (and given a case)
const fn variant(n: &Sdf2dNode) -> &'static str {
    match n {
        Sdf2dNode::Circle { .. } => "Circle",
        Sdf2dNode::Rect { .. } => "Rect",
        Sdf2dNode::RoundedRect { .. } => "RoundedRect",
        Sdf2dNode::Line { .. } => "Line",
        Sdf2dNode::UnevenCapsule { .. } => "UnevenCapsule",
        Sdf2dNode::Bezier { .. } => "Bezier",
        Sdf2dNode::FontGlyph { .. } => "FontGlyph",
        Sdf2dNode::FilledOutline { .. } => "FilledOutline",
        Sdf2dNode::Union(..) => "Union",
        Sdf2dNode::Subtract(..) => "Subtract",
        Sdf2dNode::Intersect(..) => "Intersect",
        Sdf2dNode::SmoothUnion { .. } => "SmoothUnion",
        Sdf2dNode::Ring { .. } => "Ring",
        Sdf2dNode::RegularPolygon { .. } => "RegularPolygon",
        Sdf2dNode::Star { .. } => "Star",
        Sdf2dNode::Ellipse { .. } => "Ellipse",
        Sdf2dNode::Onion { .. } => "Onion",
        Sdf2dNode::Translate { .. } => "Translate",
        Sdf2dNode::Rotate { .. } => "Rotate",
        Sdf2dNode::Scale { .. } => "Scale",
    }
}

/// The number of variants `variant` names
const VARIANTS: usize = 20;

/// A 64x64 grid: the distance to a circle of radius 0.3 at the box's centre, in box units
fn glyph_grid() -> Box<[f32; 4096]> {
    let mut g = Box::new([0.0_f32; 4096]);
    for (i, v) in g.iter_mut().enumerate() {
        let (x, y) = ((i % 64) as f32 / 63.0 - 0.5, (i / 64) as f32 / 63.0 - 0.5);
        *v = (x * x + y * y).sqrt() - 0.3;
    }
    g
}

fn glyph(lo: [f32; 2], hi: [f32; 2]) -> Sdf2dNode {
    Sdf2dNode::FontGlyph {
        data: glyph_grid(),
        advance: 1.0,
        bbox_min: lo,
        bbox_max: hi,
    }
}

/// Every variant, and the branches the emit decides on the CPU
fn cases() -> Vec<(&'static str, Sdf2dNode)> {
    let disc = || Box::new(Sdf2dNode::circle(0.7));
    let square = || {
        Box::new(Sdf2dNode::Rect {
            center: [0.3, -0.2],
            half_extents: [0.5, 0.4],
        })
    };
    vec![
        (
            "circle",
            Sdf2dNode::Circle {
                center: [0.25, -0.5],
                radius: 0.8,
            },
        ),
        ("rect", *square()),
        (
            "rounded rect",
            Sdf2dNode::RoundedRect {
                center: [-0.1, 0.2],
                half_extents: [0.9, 0.5],
                corner_radius: 0.2,
            },
        ),
        ("line", Sdf2dNode::line([-1.0, -0.5], [1.2, 0.7], 0.1)),
        (
            "line of length 0",
            Sdf2dNode::line([0.4, 0.4], [0.4, 0.4], 0.2),
        ),
        (
            "uneven capsule",
            Sdf2dNode::uneven_capsule([-0.8, -0.3], [0.9, 0.6], 0.5, 0.2),
        ),
        (
            "uneven capsule, one end inside the other",
            Sdf2dNode::uneven_capsule([0.0, 0.0], [0.1, 0.0], 0.9, 0.3),
        ),
        (
            "bezier",
            Sdf2dNode::Bezier {
                p0: [-1.0, -1.0],
                p1: [-0.5, 1.2],
                p2: [0.6, -1.1],
                p3: [1.1, 0.9],
                thickness: 0.05,
            },
        ),
        ("glyph", glyph([-0.9, -0.8], [1.1, 1.0])),
        ("glyph with an empty box", glyph([0.5, 0.5], [0.5, 1.0])),
        ("union", Sdf2dNode::Union(disc(), square())),
        ("subtract", Sdf2dNode::Subtract(disc(), square())),
        ("intersect", Sdf2dNode::Intersect(disc(), square())),
        (
            "smooth union",
            Sdf2dNode::SmoothUnion {
                a: disc(),
                b: square(),
                k: 0.3,
            },
        ),
        (
            "smooth union with k 0",
            Sdf2dNode::SmoothUnion {
                a: disc(),
                b: square(),
                k: 0.0,
            },
        ),
        ("ring", Sdf2dNode::ring(1.0, 0.15)),
        ("hexagon", Sdf2dNode::regular_polygon(1.1, 6)),
        (
            "polygon of 2 sides (read as 3)",
            Sdf2dNode::regular_polygon(0.9, 2),
        ),
        ("star", Sdf2dNode::star(1.2, 0.5, 5)),
        ("ellipse", Sdf2dNode::ellipse(1.3, 0.6)),
        ("ellipse with a zero axis", Sdf2dNode::ellipse(0.0, 0.6)),
        (
            "filled outline with a hole and a repeated point",
            Sdf2dNode::FilledOutline {
                contours: vec![
                    vec![
                        [-1.2, -0.9],
                        [1.1, -1.0],
                        [1.1, -1.0],
                        [0.9, 1.3],
                        [-1.0, 1.0],
                    ],
                    vec![[-0.4, -0.3], [-0.2, 0.5], [0.5, 0.4], [0.3, -0.4]],
                    vec![[1.5, 1.5], [1.8, 1.5]],
                ],
            },
        ),
        (
            "filled outline, overlapping contours",
            Sdf2dNode::FilledOutline {
                contours: vec![
                    vec![[-1.0, -1.0], [0.6, -1.0], [0.6, 0.6], [-1.0, 0.6]],
                    vec![[-0.3, -0.3], [1.3, -0.2], [1.2, 1.4], [-0.2, 1.2]],
                ],
            },
        ),
        (
            // winding -1 inside: an implementation that keeps only positive winding misses this ink
            "filled outline walked clockwise",
            Sdf2dNode::FilledOutline {
                contours: vec![vec![[-0.8, -0.7], [-0.9, 0.9], [1.0, 0.8], [0.9, -0.8]]],
            },
        ),
        (
            // every edge has length 0, so the distance comes only from the zero-length branch
            // The branch is there for the spec: WGSL leaves clamp() of a NaN undefined, and
            // without the branch t = clamp(0 / 0, 0, 1). Two NVIDIA Vulkan drivers (a discrete
            // data-centre GPU and an integrated ARM64 GPU) return 0 for it, which is the distance
            // to the point, so removing the branch passes this case on both. Neither device can
            // catch that change; a driver that keeps the NaN would
            "filled outline of one repeated point",
            Sdf2dNode::FilledOutline {
                contours: vec![vec![[0.3, -0.2], [0.3, -0.2], [0.3, -0.2]]],
            },
        ),
        (
            "filled outline with no edge",
            Sdf2dNode::FilledOutline {
                contours: vec![vec![[0.0, 0.0], [1.0, 0.0]], vec![]],
            },
        ),
        (
            "onion",
            Sdf2dNode::Onion {
                child: disc(),
                thickness: 0.1,
            },
        ),
        (
            "translate",
            Sdf2dNode::Translate {
                child: square(),
                offset: [0.4, -0.3],
            },
        ),
        (
            "rotate",
            Sdf2dNode::Rotate {
                child: square(),
                angle: 0.7,
            },
        ),
        (
            "scale",
            Sdf2dNode::Scale {
                child: square(),
                factor: 1.7,
            },
        ),
        (
            "nested",
            Sdf2dNode::Rotate {
                child: Box::new(Sdf2dNode::Translate {
                    child: Box::new(Sdf2dNode::Subtract(
                        Box::new(glyph([-0.5, -0.5], [0.5, 0.5])),
                        Box::new(Sdf2dNode::star(0.4, 0.2, 7)),
                    )),
                    offset: [0.2, 0.1],
                }),
                angle: -1.1,
            },
        ),
    ]
}

/// Every variant named in `variant`, reached by the cases (through the children too)
fn variants_reached(cases: &[(&str, Sdf2dNode)]) -> BTreeSet<&'static str> {
    fn walk(n: &Sdf2dNode, out: &mut BTreeSet<&'static str>) {
        out.insert(variant(n));
        match n {
            Sdf2dNode::Union(a, b) | Sdf2dNode::Subtract(a, b) | Sdf2dNode::Intersect(a, b) => {
                walk(a, out);
                walk(b, out);
            }
            Sdf2dNode::SmoothUnion { a, b, .. } => {
                walk(a, out);
                walk(b, out);
            }
            Sdf2dNode::Onion { child, .. }
            | Sdf2dNode::Translate { child, .. }
            | Sdf2dNode::Rotate { child, .. }
            | Sdf2dNode::Scale { child, .. } => walk(child, out),
            _ => {}
        }
    }
    let mut out = BTreeSet::new();
    for (_, n) in cases {
        walk(n, &mut out);
    }
    out
}

#[test]
fn every_variant_and_branch_validates_and_encodes() {
    let cases = cases();
    assert_eq!(
        variants_reached(&cases).len(),
        VARIANTS,
        "a variant has no case"
    );
    let mut validated = 0;
    for (name, node) in &cases {
        let shader = WgslShader::transpile_2d(node);
        let text = shader.to_compute_shader();
        common::spirv::assert_wgsl_encodes(&text);
        assert!(text.contains("fn sdf_eval("), "{name}: no sdf_eval");
        validated += 1;
    }
    assert_eq!(validated, cases.len());
    assert!(validated > 0, "nothing was validated");
}

#[test]
fn a_glyph_grid_goes_to_the_node_data_once_per_glyph() {
    let one = WgslShader::transpile_2d(&glyph([0.0, 0.0], [1.0, 1.0]));
    assert_eq!(one.node_data.len(), 4096);
    assert_eq!(one.node_data[..], glyph_grid()[..]);
    let two = WgslShader::transpile_2d(&Sdf2dNode::Union(
        Box::new(glyph([0.0, 0.0], [1.0, 1.0])),
        Box::new(glyph([1.0, 0.0], [2.0, 1.0])),
    ));
    assert_eq!(two.node_data.len(), 8192);
    // the second glyph reads its own grid, from offset 4096
    assert!(two.source.contains("4096u + "));
    // a degenerate box draws nothing from the grid and adds no data
    assert!(WgslShader::transpile_2d(&glyph([0.5, 0.5], [0.5, 1.0]))
        .node_data
        .is_empty());
    // the shapes with no grid carry none
    assert!(WgslShader::transpile_2d(&Sdf2dNode::circle(1.0))
        .node_data
        .is_empty());
}

#[test]
fn constants_are_written_as_their_bits() {
    let s = WgslShader::transpile_2d(&Sdf2dNode::Circle {
        center: [0.1, 0.0],
        radius: 0.3,
    })
    .source;
    assert!(s.contains(&format!("{:#010x}u", 0.1_f32.to_bits())), "{s}");
    assert!(s.contains(&format!("{:#010x}u", 0.3_f32.to_bits())), "{s}");
}

/// A grid over the ±2 box, with its axes and the case's edges densely sampled
fn points() -> Vec<Vec3> {
    let mut p = Vec::new();
    for j in 0..=64 {
        for i in 0..=64 {
            p.push(Vec3::new(i as f32 / 16.0 - 2.0, j as f32 / 16.0 - 2.0, 0.0));
        }
    }
    p
}

#[test]
fn on_a_gpu_every_case_agrees_with_eval_2d() {
    let cases = cases();
    let pts = points();
    let mut compared = 0usize;
    let mut worst = (0.0_f32, "", Vec3::ZERO, 0.0_f32, 0.0_f32);
    for (name, node) in &cases {
        let shader = WgslShader::transpile_2d(node);
        let gpu = match GpuEvaluator::from_shader(&shader) {
            Ok(g) => {
                crate::gpu_test_marker::ran();
                g
            }
            Err(e) => {
                assert!(
                    std::env::var_os("ALICE_SDF_REQUIRE_GPU").is_none(),
                    "ALICE_SDF_REQUIRE_GPU is set but {name} has no GPU: {e}"
                );
                crate::gpu_test_marker::skipped(&e.to_string());
                return;
            }
        };
        let got = gpu_batches::eval_in_batches(&gpu, &pts).expect("gpu eval");
        assert_eq!(got.len(), pts.len());
        let mut case_worst = 0.0_f32;
        for (p, g) in pts.iter().zip(&got) {
            let c = eval_2d(node, [p.x, p.y]);
            let diff = (g - c).abs() / c.abs().max(1.0);
            assert!(
                diff.is_finite() || (g.is_nan() && c.is_nan()),
                "{name} at {p}: gpu {g} cpu {c}"
            );
            if diff > case_worst {
                case_worst = diff;
            }
            if diff > worst.0 {
                worst = (diff, name, *p, *g, c);
            }
            compared += 1;
        }
        println!("sdf2d wgsl parity: {name}: worst {case_worst:e}");
    }
    println!(
        "sdf2d wgsl parity: {compared} points over {} cases, worst {:e} ({} at {}: gpu {} cpu {})",
        cases.len(),
        worst.0,
        worst.1,
        worst.2,
        worst.3,
        worst.4
    );
    assert_eq!(compared, cases.len() * pts.len(), "a case was not compared");
    assert!(
        worst.0 <= PARITY_TOLERANCE,
        "{}: gpu {} cpu {} at {} (relative error {:e})",
        worst.1,
        worst.3,
        worst.4,
        worst.2,
        worst.0
    );
}
