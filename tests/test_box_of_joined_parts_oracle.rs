//! The box of parts put together with faded joins, a turn that stops, a value added by place and bars.
//!
//! oracle: a place the evaluator calls inside (`value ≤ 0`) lies in the box, over places spread through a
//! room much larger than the shape; and the box isn't larger than the spread of those places by more than
//! the blend can explain (a box of the whole room would hold them too).
//!
//! Author: Moroya Sakamoto
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
#![allow(
    clippy::disallowed_methods,
    reason = "test code: the platform libm serves as the independent reference"
)]

use alice_sdf::eval::eval;
use alice_sdf::operations::{
    AddByPlaceData, BlendMode, Fade, FadeOf, JoinAroundData, LeastWidth, OtherAmount, SmoothKernel,
    Swell,
};
use alice_sdf::tight_aabb::{analytic_aabb, AnalyticAabb};
use alice_sdf::types::{
    BarDivisor, BarRadii, BranchCleft, BranchFade, BranchJoin, BranchSide, BranchSwell,
    ProfiledBar, SdfNode, TwistStop,
};
use glam::{Quat, Vec3};

const ROOM: f32 = 2.5;

fn ball(x: f32, r: f32) -> SdfNode {
    SdfNode::sphere(r).translate(x, 0.2, 0.0)
}

const fn everywhere() -> Fade {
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
                extra: 0.0,
                kernel: SmoothKernel::Cubic,
                fade: everywhere(),
                least: None,
                round: None,
                swell: swell.map(|height| Swell {
                    height,
                    reach: 0.8,
                    fades: vec![everywhere()],
                }),
            },
        )
        .expect("a valid join")
}

/// Two balls of radius .6 in one place, joined with a least width of .6 above a width of .1: a ball of radius .7
fn joined_with_a_least_width() -> SdfNode {
    let join = JoinAroundData {
        width: 0.1,
        extra: 0.0,
        kernel: SmoothKernel::Cubic,
        fade: everywhere(),
        least: Some(LeastWidth {
            least: 0.6,
            turn: 0.1,
        }),
        round: None,
        swell: None,
    };
    ball(0.0, 0.6)
        .join_around(ball(0.0, 0.6), join)
        .expect("a valid join")
}

/// Two balls of radius .6 in one place, joined with a width of 0 and an added length of .6: a ball of radius .7
fn joined_with_an_added_length() -> SdfNode {
    let join = JoinAroundData {
        width: 0.0,
        extra: 0.6,
        kernel: SmoothKernel::Cubic,
        fade: everywhere(),
        least: None,
        round: None,
        swell: None,
    };
    ball(0.0, 0.6)
        .join_around(ball(0.0, 0.6), join)
        .expect("a valid join")
}

/// Three balls of radius .6 in one place, every width 0, the lengths `sides` and .5 (cleft) added: a ball
fn branched_with_added_lengths(sides: [f32; 2]) -> SdfNode {
    let node = branched(0.0);
    let SdfNode::BranchJoin { join, .. } = &node else {
        panic!("a branch join");
    };
    let mut data = join.data().clone();
    for (side, extra) in data.sides.iter_mut().zip(sides) {
        (side.width, side.extra) = (0.0, extra);
    }
    (data.cleft.width, data.cleft.extra) = (0.0, 0.5);
    let ball = || ball(0.0, 0.6);
    SdfNode::branch_join(ball(), ball(), ball(), data).expect("a valid join")
}

/// Two balls of radius .6 in one place, joined with a width of .3 and an added length of .3: a ball of radius .7
///
/// The larger of the two instead of their sum would give .65.
fn joined_with_a_width_and_a_length() -> SdfNode {
    let join = JoinAroundData {
        width: 0.3,
        extra: 0.3,
        kernel: SmoothKernel::Cubic,
        fade: everywhere(),
        least: None,
        round: None,
        swell: None,
    };
    ball(0.0, 0.6)
        .join_around(ball(0.0, 0.6), join)
        .expect("a valid join")
}

/// Three balls of radius .6 in one place, .3 + .3 at both sides and .25 + .25 between them: a ball
///
/// Both sides have gone `g = .6/6 = .1` into the trunk, so `h = g²/(2 g + .001) = .0498`, nearly five times the
/// `full` of .01: the cleft has all of its width.
fn branched_with_widths_and_lengths() -> SdfNode {
    let node = branched(0.0);
    let SdfNode::BranchJoin { join, .. } = &node else {
        panic!("a branch join");
    };
    let mut data = join.data().clone();
    for side in &mut data.sides {
        (side.width, side.extra) = (0.3, 0.3);
    }
    (data.cleft.width, data.cleft.extra, data.cleft.full) = (0.25, 0.25, 0.01);
    let ball = || ball(0.0, 0.6);
    SdfNode::branch_join(ball(), ball(), ball(), data).expect("a valid join")
}

fn bar(flatten: f32, bow: f32) -> SdfNode {
    SdfNode::profiled_bar(ProfiledBar {
        a: Vec3::new(-0.6, -0.4, 0.1),
        b: Vec3::new(0.7, 0.5, -0.2),
        radii: BarRadii::Through([0.2, 0.45, 0.4, 0.15]),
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
        extra: 0.0,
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
                extra: 0.0,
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

/// Radii of the bar at its ends, and the largest one: at `t = .466` by `r(t)` worked out on 100,001 places
const ENDS: f32 = 0.2 + 0.15;
const WIDEST: f32 = 0.494_3;

/// How much of the shape the places miss at both ends of a direction, where it ends as a ball of radius `r`
///
/// The cap of height `h` holds `π h² r`; the places are `COUNT/(2 room)³` a unit of volume. The cap no place
/// falls into has fewer than 9 (`exp(−9)` for places thrown at random, and these are spread more evenly).
fn missed(room: f32, r: f32) -> f32 {
    let dense = COUNT as f32 / (2.0 * room).powi(3);
    2.0 * (9.0 / (std::f32::consts::PI * dense * r)).sqrt()
}

const COUNT: i32 = 200_000;

/// `spare`: how much longer than the spread of the inside places the box may be, along x, y and z
fn check(failed: &mut Vec<String>, name: &str, node: &SdfNode, spare: Vec3) {
    check_in(ROOM, failed, name, node, spare);
}

/// The same with the places spread through a room of another half length
fn check_in(room: f32, failed: &mut Vec<String>, name: &str, node: &SdfNode, spare: Vec3) {
    let AnalyticAabb::Bounded(b) = analytic_aabb(node) else {
        failed.push(format!("{name}: no box"));
        return;
    };
    let (mut least, mut most, mut n) = (Vec3::INFINITY, Vec3::NEG_INFINITY, 0);
    let (mut out, mut one) = (0, Vec3::ZERO);
    for i in 0..COUNT {
        let u = |m: f64| (f64::from(i) * m).fract() as f32;
        let p = (Vec3::new(u(0.819_172_513), u(0.671_043_607), u(0.549_700_478)) * 2.0 - Vec3::ONE)
            * room;
        if eval(node, p) <= 0.0 {
            if !(p.cmpge(b.min).all() && p.cmple(b.max).all()) {
                (out, one) = (out + 1, p);
            }
            (least, most) = (least.min(p), most.max(p));
            n += 1;
        }
    }
    let more = (b.max - b.min) - (most - least);
    println!("{name}: {n} places inside, {out} outside the box, the box is {more} longer, allowed {spare}");
    if n <= 500 {
        failed.push(format!("{name}: only {n} places inside"));
    }
    if out > 0 {
        failed.push(format!(
            "{name}: {out} places inside the shape are outside the box {} {}, one is {one}",
            b.min, b.max
        ));
    }
    if !more.cmple(spare).all() {
        failed.push(format!("{name}: the box is {more} longer, allowed {spare}"));
    }
}

/// Every shape is read; the test ends by naming all that failed.
///
/// What a box may be longer by comes from the formulas of the shape and of its box: the box's length less a
/// length the shape surely has, and [`missed`].
#[test]
fn the_box_holds_the_inside() {
    let mut failed = Vec::new();
    let f = &mut failed;
    let all = Vec3::splat;
    // a join of width w lies between the smaller value and that − w/6 − the swell's height: the box is that
    // of the parts, w/6 + height longer at each end, and the shape holds the parts
    let part = missed(ROOM, 0.5);
    let join = 2.0 * 0.6 / 6.0;
    check(f, "join", &joined(None), all(join + part));
    let swell = joined(Some(0.1));
    check(f, "join with a swell", &swell, all(join + 0.2 + part));
    let hollow = joined(Some(-0.1));
    // the hollow takes away: at most its height at each end
    check(f, "join with a hollow", &hollow, all(join + 0.2 + part));
    // the box of a ball of radius .6 with .6/6 at each end is the ball's own
    let least = joined_with_a_least_width();
    check(f, "join with a least width", &least, all(missed(ROOM, 0.7)));
    let longer = joined_with_an_added_length();
    check(
        f,
        "join with an added length",
        &longer,
        all(missed(ROOM, 0.7)),
    );
    // the same width in two halves: the larger half alone would leave out what lies past .65
    let halves = joined_with_a_width_and_a_length();
    check(
        f,
        "join with a width and a length",
        &halves,
        all(missed(ROOM, 0.7)),
    );
    // .6 at both sides and .5 between them: .6/6 + .5/6 deeper, the ball's own box
    let deepest = (0.6 + 0.5) / 6.0;
    let both = branched_with_added_lengths([0.6, 0.6]);
    let own = missed(ROOM, 0.6 + deepest);
    check(f, "branches with added lengths", &both, all(own));
    // the same in halves: with the larger half alone the box ends .05 (sides) or .042 (cleft) before the skin
    let halves = branched_with_widths_and_lengths();
    check(f, "branches with widths and lengths", &halves, all(own));
    // at one side only: the sides differ by .1, so the cleft goes .5 (1 − .1/.5)³/6 below the deeper one
    let radius = 0.6 + 0.1 + 0.5 * 0.8_f32.powi(3) / 6.0;
    let spare = all(2.0 * (0.6 + deepest - radius) + missed(ROOM, radius));
    for sides in [[0.6, 0.0], [0.0, 0.6]] {
        let one = branched_with_added_lengths(sides);
        check(f, "branches with a length at one side", &one, spare);
    }
    // two joins, .6 and .5 wide
    let two = 2.0 * (0.6 + 0.5) / 6.0;
    check(f, "two branches", &branched(0.0), all(two + part));
    check(
        f,
        "two branches with swells",
        &branched(0.1),
        all(two + 0.2 + part),
    );
    // the bar's box: the axis and the widest radius at each end; the bar: the axis and its own end radii
    let tip = missed(ROOM, 0.15);
    let round = 2.0 * WIDEST - ENDS + tip;
    check(f, "bar", &bar(1.0, 0.0), all(round));
    // 1.6 times as wide along z, and along z only
    let flat = Vec3::new(round, round, 1.6 * (2.0 * WIDEST - ENDS) + tip);
    check(f, "flat bar", &bar(1.6, 0.0), flat);
    // the bow reaches .25 to one side along z
    let bowed = Vec3::new(round, round, round + 0.25);
    check(f, "bowed bar", &bar(1.0, 0.25), bowed);
    // the turn keeps the heights. Across, the box is the ring through the corner of the bar's own box; the shape
    // holds the discs at the two ends, turned by the angle at their heights
    let (angle, start, length) = (0.9_f32, -0.5_f32, 1.1_f32);
    let stop = TwistStop {
        angle,
        start,
        length,
        ease: 0.1,
    };
    let ring = 2.0 * (0.05 + 0.65 + WIDEST).hypot(0.05 + 0.15 + WIDEST);
    let end = |x: f32, y: f32, z: f32, way: f32| {
        let (s, c) = (way * angle * (y - start) / length).sin_cos();
        (x * c + z * s, z * c - x * s)
    };
    // whichever way it turns: the shorter of the two
    let across = |way: f32| {
        let (low, high) = (end(-0.6, -0.4, 0.1, way), end(0.7, 0.5, -0.2, way));
        ((high.0 - low.0).abs(), (high.1 - low.1).abs())
    };
    let (one, other) = (across(1.0), across(-1.0));
    let turned = Vec3::new(
        ring - one.0.min(other.0) - ENDS + tip,
        round,
        ring - one.1.min(other.1) - ENDS + tip,
    );
    check(
        f,
        "turn that stops",
        &bar(1.0, 0.0).twist_stop(stop).expect("a valid turn"),
        turned,
    );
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
        other: None,
    };
    // the amount moves the surface by at most .15 at each end, and the box follows only outwards
    let added = |amount| ball(0.3, 0.6).add_by_place(add(amount)).expect("a value");
    check(f, "added", &added(-0.15), all(0.3 + part));
    check(f, "taken away", &added(0.15), all(0.3 + part));
    // two amounts: what the second one adds counts too
    let mut both = add(0.15);
    both.other = Some(OtherAmount {
        amount: -0.15,
        fade: both.fades[0],
    });
    let both = ball(0.3, 0.6).add_by_place(both).expect("a value");
    check(f, "second amount added", &both, all(0.3 + part));
    let blend = |mode| ball(-0.4, 0.7).smooth_blend(ball(0.4, 0.7), 0.6, SmoothKernel::Cubic, mode);
    // the union as the join above; the other two lie at most w/6 = .1 above the larger value, so the shape
    // holds the place where both parts are .1 deep
    check(
        f,
        "smooth union",
        &blend(BlendMode::Union),
        all(join + part),
    );
    // balls of radius .6 at ±.4: .4 long and 2 sqrt(.6² − .4²) high; the box is .6 and 1.4
    let high = 1.4 - 2.0 * (0.36_f32 - 0.16).sqrt();
    // it holds .252, 403 places of the large room; a room of half the length has 8 times as many. The shape lies
    // in both balls, so within .9 of the middle, and the room still goes on past its box on every side
    let near = 0.5 * ROOM;
    check_in(
        near,
        f,
        "smooth intersection",
        &blend(BlendMode::Intersection),
        Vec3::new(0.2, high, high) + all(missed(near, 0.5)),
    );
    // the ball of radius .6 at −.4 outside the one of .8 at .4: from −1 to where they cross, and 1.2 high; the
    // box is the first part's, 1.4
    let cross = (0.36 - 0.64) / 1.6;
    check(
        f,
        "smooth subtraction",
        &blend(BlendMode::Subtraction),
        Vec3::new(1.4 - (cross + 1.0), 0.2, 0.2) + all(part),
    );
    assert!(
        failed.is_empty(),
        "{} failed:\n{}",
        failed.len(),
        failed.join("\n")
    );
}

/// How far a bar reaches along the unit `u`: the evaluator's own last inside place, over 201 heights of the bar
///
/// The step of a stretched ball's far place along `u` is `(u + (s² − 1)(u · n) n) / sqrt(1 + (s² − 1)(u · n)²)`
/// times the radius; it is square to the axis when `u` and `n` are, so the place keeps its foot. How long the step
/// is comes from the evaluator, by halving.
fn far(node: &SdfNode, bar: &ProfiledBar, turn: Quat, u: Vec3) -> f32 {
    let (n, s) = (turn * bar.across, bar.flatten);
    let (a, b) = (turn * bar.a, turn * bar.b);
    let step = u + n * ((s * s - 1.0) * u.dot(n));
    let step = step / step.dot(u).sqrt();
    let mut most = f32::NEG_INFINITY;
    for i in 0..=200 {
        let t = i as f32 / 200.0;
        let on = a + (b - a) * t + n * (bar.bow * 16.0 * t * t * (1.0 - t) * (1.0 - t));
        if eval(node, on) > 0.0 {
            continue;
        }
        let (mut inside, mut outside) = (0.0, 2.0);
        for _ in 0..25 {
            let k = f32::midpoint(inside, outside);
            if eval(node, on + step * k) <= 0.0 {
                inside = k;
            } else {
                outside = k;
            }
        }
        most = most.max((on + step * inside).dot(u));
    }
    most
}

/// The box ends at the bar's far skin: not a hundredth before it, and not a hundredth behind it.
///
/// Along a direction square to the bar's axis its box is as short as can be, but for the end the bow leaves.
/// The bars lie in the plane square to that direction at any angle, are flattened or thickened at any angle
/// round their axis, are bowed to both sides, and are turned by their own ends or by a turn of the whole node.
#[test]
fn the_box_ends_at_the_far_skin_of_a_bar() {
    let (mut failed, mut read) = (Vec::new(), 0);
    let along = [
        (Vec3::Z, Vec3::X, Vec3::Y),
        (Vec3::X, Vec3::Y, Vec3::Z),
        (Vec3::Y, Vec3::Z, Vec3::X),
    ];
    for (up, one, two) in along {
        for angle in [0.0_f32, 0.6, 2.2] {
            let axis = one * angle.cos() + two * angle.sin();
            let side = axis.cross(up);
            for lean in [0.0_f32, 0.5, 1.2, 1.571] {
                let across = up * lean.cos() + side * lean.sin();
                for flatten in [0.4_f32, 1.0, 1.6, 2.5] {
                    // the bowed ones are widest in the middle, where the bow is
                    // a straight radius is widest at an end, where the easing holds the foot back by .09375 e:
                    // 5.4e-5 of radius with e = 0.004, up to 2.5 times that along the thickened direction
                    let waisted = BarRadii::Through([0.2, 0.45, 0.45, 0.2]);
                    for (bow, radii, ease) in [
                        (0.0, BarRadii::Through([0.2, 0.45, 0.4, 0.15]), 0.1),
                        (0.25, waisted, 0.1),
                        (-0.25, waisted, 0.1),
                        (0.0, BarRadii::Linear([0.2, 0.4]), 0.004),
                    ] {
                        let data = ProfiledBar {
                            a: axis * -0.7 + up * 0.1,
                            b: axis * 0.7 + up * 0.1,
                            radii,
                            bow,
                            across,
                            flatten,
                            ease,
                            shortest: 1e-3,
                            divisor: BarDivisor::Full,
                        };
                        let bar = SdfNode::profiled_bar(data.clone()).expect("a valid bar");
                        // a turn of the whole node about `up`, which keeps the reach along it
                        let turns = [Quat::IDENTITY, Quat::from_axis_angle(up, 0.7)];
                        for (way, turn) in turns.into_iter().enumerate() {
                            let node = if way == 0 {
                                bar.clone()
                            } else {
                                bar.clone().rotate(turn)
                            };
                            let AnalyticAabb::Bounded(b) = analytic_aabb(&node) else {
                                failed.push("no box".to_string());
                                continue;
                            };
                            for (end, u) in [(b.max.dot(up), up), (-b.min.dot(up), -up)] {
                                let skin = far(&node, &data, turn, u);
                                read += 1;
                                let more = end - skin;
                                // against the bow the widest place has moved away from this end
                                let towards = bow * (turn * across).dot(u) > -1e-3;
                                if more < -1e-6 || (towards && more > 3e-4) {
                                    failed.push(format!(
                                        "{u} axis {axis} across {across} flatten {flatten} bow {bow} turn {way}: \
                                         the box ends at {end}, the skin at {skin}"
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    println!("{read} ends read");
    assert!(read == 3 * 3 * 4 * 4 * 4 * 2 * 2, "{read} ends read");
    assert!(
        failed.is_empty(),
        "{} of {read} failed:\n{}",
        failed.len(),
        failed.join("\n")
    );
}
