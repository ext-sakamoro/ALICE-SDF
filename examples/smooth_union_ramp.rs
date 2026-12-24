//! A post on a slab whose fillet grows from nothing to its full width along the slab
//! (`SdfNode::smooth_union_ramp`): a plain union at one side, a smooth union at the other.
//!
//!     cargo run --example smooth_union_ramp
//!
//! Author: Moroya Sakamoto

use alice_sdf::eval::{eval, eval_scaled};
use alice_sdf::operations::{RampSpan, SmoothUnionRampData, SmoothUnionRampError};
use alice_sdf::prelude::Vec3;
use alice_sdf::SdfNode;

fn main() {
    // the slab's top is y = 0; the post's sides are x = ±0.3 and z = ±1
    let slab = || SdfNode::box3d(4.0, 0.4, 4.0).translate(0.0, -0.2, 0.0);
    let post = || SdfNode::box3d(0.6, 2.0, 2.0).translate(0.0, 1.0, 0.0);
    let along = |direction: Vec3, from: f32, to: f32| RampSpan {
        point: Vec3::ZERO,
        direction,
        from,
        to,
    };
    let data = SmoothUnionRampData {
        k0: 0.0,
        k1: 0.4,
        // half of the added width is also taken off the slab
        share: 0.5,
        // nothing is cut back, so where the back ramp lies does not matter
        cut: 0.0,
        place: along(Vec3::Z, -0.5, 0.5),
        back: along(Vec3::Z, 2.0, 3.0),
        fade: along(Vec3::X, 0.3, 1.3),
    };
    let joined = post()
        .smooth_union_ramp(slab(), data)
        .expect("the parameters are in range");

    // on the edge between the post and the slab both children are 0
    for (name, z, width, moved) in [
        ("before the ramp", -0.6, 0.0, 0.0),
        ("half way", 0.0, 0.2, 0.1),
        ("beyond the ramp", 0.6, 0.4, 0.2),
    ] {
        let p = Vec3::new(0.3, 0.0, z);
        let (v, scale) = eval_scaled(&joined, p);
        // a = 0 and b + s = moved: min(a, b + s) - D(moved, width)
        let q: f32 = if width > 0.0 {
            1.0 - moved / width
        } else {
            0.0
        };
        let expected = -(width * q * q * q * (4.0 - q) / 16.0);
        assert!(
            (v - expected).abs() < 1e-6,
            "{name}: value {v}, expected {expected}"
        );
        assert_eq!(v.to_bits(), eval(&joined, p).to_bits(), "the value of eval");
        assert_eq!(scale.to_bits(), 1f32.to_bits(), "no local factor");
        println!("{name}: width {width}, value {v:+.5}");
    }

    // a width that shrinks along the ramp is refused by name
    let shrinks = SmoothUnionRampData { k1: -0.1, ..data };
    let refused = post().smooth_union_ramp(slab(), shrinks).err();
    assert_eq!(refused, Some(SmoothUnionRampError::Width));
    println!("a width below k0: {}", SmoothUnionRampError::Width);
}
