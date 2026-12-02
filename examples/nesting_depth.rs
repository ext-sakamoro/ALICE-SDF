//! How deep a tree is before it is stored: `SdfNode::nesting_depth` counts the longest path
//! with an explicit stack, so a caller can refuse a tree its reader would refuse
//! (`.asdf` reads at most 1024 levels) on any thread. `SdfNode::children` lists a node's
//! direct children.
//!
//! Run: `cargo run --example nesting_depth`
//!
//! Author: Moroya Sakamoto

use alice_sdf::SdfNode;

fn main() {
    let mut tree = SdfNode::sphere(1.0).smooth_union(SdfNode::box3d(0.5, 0.5, 0.5), 0.1);
    for i in 0..2_000_u16 {
        tree = tree.translate(0.0, f32::from(i % 3) * 0.01, 0.0);
    }
    let depth = tree.nesting_depth();
    let children = tree.children().count();
    println!("depth {depth}, direct children of the root {children}");
    assert_eq!(depth, 2_002);
    assert_eq!(children, 1);
}
