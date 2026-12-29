//! The box of parts put together with faded joins, a turn that stops, a value added by place and bars.
//!
//! oracle: a place the evaluator calls inside (`value ≤ 0`) lies in the box, over places spread through a
//! room much larger than the shape; and the box isn't larger than the spread of those places by more than
//! the blend can explain (a box of the whole room would hold them too).
//!
//! Author: Moroya Sakamoto
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use alice_sdf::eval::eval;
use alice_sdf::operations::{
    AddByPlaceData, BlendMode, Fade, FadeOf, JoinAroundData, SmoothKernel, Swell,
};
use alice_sdf::tight_aabb::{analytic_aabb, AnalyticAabb};
use alice_sdf::types::{
    BarDivisor, BranchCleft, BranchFade, BranchJoin, BranchSide, BranchSwell, ProfiledBar, SdfNode,
    TwistStop,
};
use glam::Vec3;

const ROOM: f32 = 2.5;

fn ball(x: f32, r: f32) -> SdfNode {
    SdfNode::sphere(r).translate(x, 0.2, 0.0)
}

fn everywhere() -> Fade {
    Fade {
        of: FadeOf::Distance { point: Vec3::ZERO },
        from: 90.0,
        to: 80.0,
    }
}

fn joined(swell: Option<f32>) -> SdfNode {
    ball(-0.5, 0.6)
        .join_around(
            ball(0.5, 0.6),
            JoinAroundData {
                width: 0.6,
                kernel: SmoothKernel::Cubic,
                fade: everywhere(),
                swell: swell.map(|height| Swell {
                    height,
                    reach: 0.8,
                    fades: vec![everywhere()],
                }),
            },
        )
        .expect("a valid join")
}

fn bar(flatten: f32, bow: f32) -> SdfNode {
    SdfNode::profiled_bar(ProfiledBar {
        a: Vec3::new(-0.6, -0.4, 0.1),
        b: Vec3::new(0.7, 0.5, -0.2),
        radii: [0.2, 0.45, 0.4, 0.15],
        bow,
        across: Vec3::Z,
        flatten,
        ease: 0.2,
        shortest: 1e-3,
        divisor: BarDivisor::Full,
    })
    .expect("a valid bar")
}

/// A ball with two balls below it, every fade open in the room.
fn branched(amount: f32) -> SdfNode {
    let open = BranchFade {
        from: 80.0,
        to: 90.0,
    };
    let side = |x| BranchSide {
        point: Vec3::new(x, 0.0, 0.0),
        width: 0.6,
        fade: open,
        forward: Vec3::Z,
        front: open,
        cut: 0.0,
        swell: BranchSwell {
            amount,
            reach: 0.8,
            skin: 9.0,
            towards: Vec3::Y,
            turned: BranchFade {
                from: -90.0,
                to: -80.0,
            },
            fade: open,
        },
    };
    SdfNode::branch_join(
        ball(0.0, 0.7),
        SdfNode::sphere(0.5).translate(0.5, -0.7, 0.0),
        SdfNode::sphere(0.5).translate(-0.5, -0.7, 0.0),
        BranchJoin {
            sides: [side(0.4), side(-0.4)],
            cleft: BranchCleft {
                width: 0.5,
                full: 0.05,
                soften: 0.001,
                turn: 0.5,
                meet: 0.1,
                fade: open,
            },
        },
    )
    .expect("a valid join")
}

/// `spare`: how much longer than the spread of the inside places the box may be, in each direction
fn check(name: &str, node: &SdfNode, spare: f32) {
    let AnalyticAabb::Bounded(b) = analytic_aabb(node) else {
        panic!("{name}: no box");
    };
    let (mut least, mut most, mut n) = (Vec3::INFINITY, Vec3::NEG_INFINITY, 0);
    for i in 0..200_000 {
        let u = |m: f64| (f64::from(i) * m).fract() as f32;
        let p = (Vec3::new(u(0.819_172_513), u(0.671_043_607), u(0.549_700_478)) * 2.0 - Vec3::ONE)
            * ROOM;
        if eval(node, p) <= 0.0 {
            assert!(
                p.cmpge(b.min).all() && p.cmple(b.max).all(),
                "{name}: {p} is inside and out of {} {}",
                b.min,
                b.max
            );
            (least, most) = (least.min(p), most.max(p));
            n += 1;
        }
    }
    assert!(n > 500, "{name}: {n} places inside");
    let more = (b.max - b.min) - (most - least);
    assert!(
        more.max_element() <= spare,
        "{name}: the box is {more} too long"
    );
}

#[test]
fn the_box_holds_the_inside() {
    let stop = TwistStop {
        angle: 0.9,
        start: -0.5,
        length: 1.1,
        ease: 0.1,
    };
    let add = |amount: f32| AddByPlaceData {
        amount,
        fades: vec![Fade {
            of: FadeOf::Along {
                point: Vec3::ZERO,
                direction: Vec3::X,
            },
            from: -0.2,
            to: 0.3,
        }],
    };
    // the blend lets each side grow by width/6 = .1, the swell by its height; the places miss the
    // outermost layer of the shape by a few hundredths
    check("join", &joined(None), 0.4);
    check("join with a swell", &joined(Some(0.1)), 0.6);
    check("join with a hollow", &joined(Some(-0.1)), 0.4);
    // three balls grow by (.6 + .5)/6 each way, the swell adds its amount
    check("two branches", &branched(0.0), 0.6);
    check("two branches with swells", &branched(0.1), 0.8);
    // a turned bar: its box is that of the ring it turns in
    check(
        "turn that stops",
        &bar(1.0, 0.0).twist_stop(stop).expect("a valid turn"),
        1.6,
    );
    check(
        "added",
        &ball(0.3, 0.6).add_by_place(add(-0.15)).expect("a value"),
        0.5,
    );
    check(
        "taken away",
        &ball(0.3, 0.6).add_by_place(add(0.15)).expect("a value"),
        0.4,
    );
    // the widest radius is taken for the whole length: .45 for .2 and .15 at the ends
    check("bar", &bar(1.0, 0.0), 0.8);
    check("flat bar", &bar(1.6, 0.0), 1.6);
    check("bowed bar", &bar(1.0, 0.25), 1.4);
    let blend = |mode| ball(-0.4, 0.7).smooth_blend(ball(0.4, 0.7), 0.6, SmoothKernel::Cubic, mode);
    check("smooth union", &blend(BlendMode::Union), 0.4);
    check("smooth intersection", &blend(BlendMode::Intersection), 0.8);
    check("smooth subtraction", &blend(BlendMode::Subtraction), 1.2);
}
