//! Bent stacks, bars and joins that act by place: the nodes a limb-like shape is put together from
//!
//! A stack of sections along a line that bends once, a bar whose radius passes through four values,
//! a union whose width fades with the place, one trunk with two branches, a turn that stops, a turn
//! that comes in between two heights and a value added by place. Each value printed is checked
//! against what the law says at that place; the full oracles are
//! `tests/test_bent_section_stack_oracle.rs`, `tests/test_profiled_bar_oracle.rs`,
//! `tests/test_join_around_oracle.rs`, `tests/test_branch_join_oracle.rs`,
//! `tests/test_twist_stop_oracle.rs`, `tests/test_rotation_by_height_oracle.rs` and
//! `tests/test_add_by_place_oracle.rs`.
//!
//! # Running
//! ```bash
//! cargo run --example bent_and_joined
//! ```
//!
//! Author: Moroya Sakamoto

use alice_sdf::modifiers::{HeightAxis, RotationByHeight, TwistStop};
use alice_sdf::operations::{
    AddByPlaceData, BranchCleft, BranchFade, BranchJoin, BranchSide, BranchSwell, Fade, FadeOf,
    JoinAroundData, SmoothKernel,
};
use alice_sdf::prelude::*;
use alice_sdf::primitives::{
    BarDivisor, BarRadii, BentLine, BentSectionStack, BentSectionStackData, ProfiledBar, SectionRow,
};

fn check(name: &str, got: f32, want: f32) {
    println!("  {name:<44} {got:>10.6}  (expected {want:>10.6})");
    assert!((got - want).abs() <= 1e-5, "{name}: {got} vs {want}");
}

fn inside(name: &str, got: f32) {
    println!("  {name:<44} {got:>10.6}  (inside)");
    assert!(got < 0.0, "{name}: {got}");
}

fn span(from: f32, to: f32) -> BranchFade {
    BranchFade { from, to }
}

fn side(x: f32) -> BranchSide {
    BranchSide {
        point: Vec3::new(x, 0.0, 0.0),
        width: 0.1,
        fade: span(0.5, 1.0),
        forward: Vec3::Z,
        front: span(0.0, 0.3),
        cut: 0.5,
        swell: BranchSwell {
            amount: 0.01,
            reach: 0.2,
            skin: 0.2,
            towards: Vec3::Y,
            turned: span(-0.1, 0.1),
            fade: span(0.5, 1.0),
        },
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("ALICE-SDF — bent stacks, bars and joins by place");

    // an elliptic tube along a line that turns by 0.5 rad between the heights 0.5 and 1.5
    let row = SectionRow {
        half_width: 0.4,
        front: 0.3,
        back: -0.3,
        middle: 0.0,
    };
    let tube = BentSectionStackData {
        rows: vec![row; 5],
        first: -1.0,
        spacing: 0.5,
        exponent: 2.0,
        line: BentLine {
            start: 0.5,
            length: 1.0,
            angle: 0.5,
            ease: 0.0,
            depth: 0.0,
        },
        lowest: -1.0,
        highest: 1.0,
        end_join: 0.1,
        reach: 0.2,
        inward: 0.0,
        rest: [0.0; 2],
        soft: None,
    };
    let radius = BentSectionStack::from_data(tube.clone())?.tightest_radius();
    // an ellipse curves most at the ends of its long axis: b² / a
    println!("  tightest radius of the tube {radius:.4} (b² / a = 0.225)");
    assert!((radius - 0.225).abs() < 0.01, "tightest radius {radius}");
    let bent = SdfNode::bent_section_stack(tube)?;
    inside("bent_section_stack on its line", eval(&bent, Vec3::ZERO));

    let bar = SdfNode::profiled_bar(ProfiledBar {
        a: Vec3::ZERO,
        b: Vec3::X,
        radii: BarRadii::Through([0.2, 0.3, 0.25, 0.2]),
        bow: 0.1,
        across: Vec3::Y,
        flatten: 0.8,
        ease: 0.1,
        shortest: 1e-3,
        divisor: BarDivisor::Full,
    })?;
    inside("profiled_bar in its middle", eval(&bar, Vec3::X * 0.5));

    // the width is full within 0.2 of the origin and gone from 1.0 on
    let near = Fade {
        of: FadeOf::Distance { point: Vec3::ZERO },
        from: 1.0,
        to: 0.2,
    };
    let (a, b) = (
        SdfNode::sphere(0.3),
        SdfNode::sphere(0.3).translate(0.4, 0.0, 0.0),
    );
    let joined = a.clone().join_around(
        b.clone(),
        JoinAroundData {
            width: 0.1,
            kernel: SmoothKernel::Cubic,
            fade: near,
            least: None,
            swell: None,
        },
    )?;
    let far = Vec3::new(0.2, 1.5, 0.0);
    check(
        "join_around past its fade: the union",
        eval(&joined, far),
        eval(&a.clone().union(b), far),
    );

    let trunk = SdfNode::branch_join(
        SdfNode::sphere(0.5),
        SdfNode::box3d(0.2, 0.9, 0.2).translate(0.3, -0.5, 0.0),
        SdfNode::box3d(0.2, 0.9, 0.2).translate(-0.3, -0.5, 0.0),
        BranchJoin {
            sides: [side(0.3), side(-0.3)],
            cleft: BranchCleft {
                width: 0.1,
                full: 0.05,
                soften: 0.001,
                turn: 0.5,
                meet: 0.05,
                fade: span(0.3, 0.6),
            },
        },
    )?;
    inside("branch_join in the trunk", eval(&trunk, Vec3::ZERO));

    let block = SdfNode::box3d(0.5, 1.0, 0.3);
    let stopped = block.clone().twist_stop(TwistStop {
        angle: 0.4,
        start: -0.2,
        length: 0.5,
        ease: 0.1,
    })?;
    let below = Vec3::new(0.4, -0.3, 0.1);
    check(
        "twist_stop before its start: the child",
        eval(&stopped, below),
        eval(&block, below),
    );

    let nodded = block.clone().rotation_by_height(RotationByHeight {
        axis: HeightAxis::Level,
        centre: Vec3::ZERO,
        angle: 0.3,
        from: -0.2,
        to: 0.6,
    })?;
    check(
        "rotation_by_height below its span: the child",
        eval(&nodded, below),
        eval(&block, below),
    );

    let raised = a.clone().add_by_place(AddByPlaceData {
        amount: 0.05,
        fades: vec![near],
        other: None,
    })?;
    check(
        "add_by_place at its point: the whole amount",
        eval(&raised, Vec3::ZERO),
        eval(&a, Vec3::ZERO) + 0.05,
    );
    check(
        "add_by_place past its fade: the child",
        eval(&raised, far),
        eval(&a, far),
    );
    Ok(())
}
