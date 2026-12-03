//! Oracle for `Sdf2dNode::FilledOutline`: the signed distance of a filled outline
//!
//! Expected values are closed forms on axis-aligned squares whose coordinates and distances are
//! exact in `f32` (oracle: the distance to the nearest edge of a square, negative where the
//! non-zero winding number holds). They are written here, not computed with the evaluator.
//!
//! Author: Moroya Sakamoto

use alice_sdf::sdf2d::{eval_2d, Sdf2dNode};

/// A square from `lo` to `hi`, counter-clockwise
fn square(lo: f32, hi: f32) -> Vec<[f32; 2]> {
    vec![[lo, lo], [hi, lo], [hi, hi], [lo, hi]]
}

const fn filled(contours: Vec<Vec<[f32; 2]>>) -> Sdf2dNode {
    Sdf2dNode::FilledOutline { contours }
}

const fn bits(v: f32) -> u32 {
    v.to_bits()
}

/// Inside is the distance to the nearest edge, negated; outside the distance to the nearest edge
#[test]
fn a_square_is_negative_inside_and_positive_outside() {
    let n = filled(vec![square(0.0, 1.0)]);
    for (p, want) in [
        ([0.5, 0.5], -0.5),
        ([0.25, 0.5], -0.25),
        ([0.5, 0.875], -0.125),
        ([2.0, 0.5], 1.0),
        ([0.5, -0.25], 0.25),
        ([-3.0, 0.5], 3.0),
        // the nearest point is the corner (1, 1): a 3-4-5 triangle
        ([1.75, 2.0], 1.25),
    ] {
        assert_eq!(bits(eval_2d(&n, p)), bits(want), "at {p:?}");
    }
}

/// The non-zero rule: the same square walked clockwise is ink too
#[test]
fn orientation_does_not_change_the_ink() {
    let mut cw = square(0.0, 1.0);
    cw.reverse();
    let n = filled(vec![cw]);
    assert_eq!(bits(eval_2d(&n, [0.5, 0.5])), bits(-0.5));
    assert_eq!(bits(eval_2d(&n, [2.0, 0.5])), bits(1.0));
}

/// A hole walked the other way has winding 0, so its middle is outside, at the distance to the hole's edge
#[test]
fn a_reversed_inner_contour_is_a_hole() {
    let mut hole = square(1.0, 3.0);
    hole.reverse();
    let n = filled(vec![square(0.0, 4.0), hole]);
    assert_eq!(bits(eval_2d(&n, [2.0, 2.0])), bits(1.0));
    // in the ring between the two squares
    assert_eq!(bits(eval_2d(&n, [0.5, 2.0])), bits(-0.5));
    assert_eq!(bits(eval_2d(&n, [5.0, 2.0])), bits(1.0));
}

/// Two overlapping squares walked the same way have winding 2 where they overlap: still ink
#[test]
fn overlap_with_winding_two_is_ink() {
    let n = filled(vec![square(0.0, 4.0), square(1.0, 3.0)]);
    assert_eq!(bits(eval_2d(&n, [2.0, 2.0])), bits(-1.0));
}

/// Contours with fewer than 3 points add no ink and no edges, as the outline shader skips them
#[test]
fn short_contours_are_skipped() {
    let base = filled(vec![square(0.0, 1.0)]);
    let with_short = filled(vec![
        vec![[5.0, 5.0], [6.0, 5.0]],
        square(0.0, 1.0),
        vec![[0.5, 0.5]],
        vec![],
    ]);
    for p in [[0.5, 0.5], [4.0, 5.0], [5.5, 5.0], [0.5, 0.5]] {
        assert_eq!(
            bits(eval_2d(&with_short, p)),
            bits(eval_2d(&base, p)),
            "at {p:?}"
        );
    }
}

/// No edge at all: the distance is the outline shader's far value, 1e10
#[test]
fn no_contour_is_far_away() {
    assert_eq!(bits(eval_2d(&filled(vec![]), [0.0, 0.0])), bits(1e10));
    assert_eq!(
        bits(eval_2d(
            &filled(vec![vec![[0.0, 0.0], [1.0, 0.0]]]),
            [3.0, 3.0]
        )),
        bits(1e10)
    );
}

/// A zero-length edge (a repeated point) measures to the point, not a division by zero
#[test]
fn a_repeated_point_is_a_point() {
    let n = filled(vec![vec![
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ]]);
    let d = eval_2d(&n, [0.5, 0.5]);
    assert!(d.is_finite());
    assert_eq!(bits(d), bits(-0.5));
}

/// A contour whose points all coincide has only zero-length edges: it measures to that point (a
/// 3-4-5 triangle here), and adds no ink
#[test]
fn a_contour_of_one_repeated_point_measures_to_the_point() {
    let n = filled(vec![vec![[2.0, 2.0], [2.0, 2.0], [2.0, 2.0]]]);
    assert_eq!(bits(eval_2d(&n, [5.0, 6.0])), bits(5.0));
    assert_eq!(bits(eval_2d(&n, [2.0, 2.0])), bits(0.0));
}
