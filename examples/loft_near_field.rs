//! A straight loft whose own field stands out to the width of the blend above it
//! (`LoftOption::NearField`): where another body meets its side, the blend reads one smooth field.
//!
//!     cargo run --example loft_near_field
//!
//! Author: Moroya Sakamoto

use alice_sdf::eval::eval;
use alice_sdf::prelude::Vec3;
use alice_sdf::primitives::loft::LoftOption;
use alice_sdf::SdfNode;

fn main() {
    let width = 0.4;
    // a stem that narrows upwards; near it the value is the distance over a divisor below 3
    let stem = SdfNode::loft_with_options(
        vec![Vec3::ZERO, 2.0 * Vec3::Y],
        Vec3::Z,
        0,
        vec![vec![1.0], vec![1.0], vec![0.8], vec![0.5]],
        [0.0, 0.0],
        vec![LoftOption::NearField(3.0 * width)],
    )
    .expect("a straight axis and a distance above 0");
    let ball = SdfNode::sphere(0.5).translate(1.3, 0.9, 0.0);
    let joined = stem.clone().smooth_union(ball, width);

    let beside = Vec3::new(1.5, 1.4, 0.0);
    println!(
        "beside the stem: {:.4}, with the ball blended in: {:.4}",
        eval(&stem, beside),
        eval(&joined, beside)
    );
    let refused = SdfNode::loft_with_options(
        vec![Vec3::ZERO, Vec3::Y, Vec3::new(0.5, 2.0, 0.0)],
        Vec3::Z,
        0,
        vec![vec![1.0], vec![0.5]],
        [0.0, 0.0],
        vec![LoftOption::NearField(width)],
    )
    .expect_err("a bent axis has no near field");
    println!("refused: {refused}");
}
