//! A straight bar bent a quarter turn along an arc (`transforms::ArcBend`): unchanged behind the
//! start, round the arc, and straight again beyond it.
//!
//! `SdfNode::arc_bend` proves that the bar stays short of the arc's centre inside the box of use.
//! `SdfNode::arc_bend_cut_at_centre` takes a child that does not, and cuts it there.
//!
//!     cargo run --example arc_bend
//!
//! Author: Moroya Sakamoto

use alice_sdf::eval::{eval, eval_scaled};
use alice_sdf::prelude::Vec3;
use alice_sdf::transforms::{ArcBend, ArcBendError};
use alice_sdf::types::Aabb;
use alice_sdf::SdfNode;

fn main() {
    // from x = -1 to x = 3, 0.2 thick; the arc starts at the origin and is 1 long
    let bar = |height: f32| SdfNode::box3d(4.0, height, 0.2).translate(1.0, 0.0, 0.0);
    let quarter = std::f32::consts::FRAC_PI_2;
    let bend = ArcBend::new(Vec3::ZERO, Vec3::X, Vec3::Y, 1.0, quarter).expect("in range");
    let used = Aabb::new(Vec3::splat(-4.0), Vec3::splat(4.0));

    let bent = bar(0.2)
        .arc_bend(bend, used)
        .expect("the bar is thinner than the radius");

    // the arc ends at (r, r), where the bar runs along +y and its inner face looks to -x
    let r = 1.0 / quarter;
    for (name, p) in [
        ("behind the start", Vec3::new(-0.5, 0.1, 0.0)),
        (
            "half way round",
            Vec3::new(0.0, r, 0.0) + Vec3::new(1.0, -1.0, 0.0).normalize() * (r - 0.1),
        ),
        ("beyond the end", Vec3::new(r - 0.1, r + 0.5, 0.0)),
    ] {
        let d = eval(&bent, p);
        let (same, scale) = eval_scaled(&bent, p);
        assert!(
            d.abs() < 1e-5,
            "{name}: the inner face is at {p}, value {d}"
        );
        assert_eq!(
            d.to_bits(),
            same.to_bits(),
            "eval_scaled gives eval's value"
        );
        println!("{name}: value {d:+.2e}, scale {scale:.3}");
    }

    // a bar that reaches past the centre has no place there: refused, or cut when asked for
    let refused = bar(3.0).arc_bend(bend, used).err();
    assert_eq!(refused, Some(ArcBendError::CutsChild));
    let cut = bar(3.0).arc_bend_cut_at_centre(bend);
    let inside = Vec3::new(0.0, r, 0.0) + Vec3::new(1.0, -1.0, 0.0).normalize() * 0.1;
    assert!(eval(&cut, inside) < 0.0, "solid up to the centre");
    println!("a bar past the centre: {}", ArcBendError::CutsChild);
}
