//! Does every loft with a near field stand out far enough for the nodes above it?
//!
//! A smooth blend reads its children away from their surfaces, so a
//! [`SdfNode::LoftWithOptions`] needs a near field as wide as the blends above it read. The loft
//! cannot judge that: it does not see the tree. A distance that is too small is not an error of the
//! field, which stays a correct bound; the blend's shape suffers. [`near_field_shortfalls`] reads the
//! tree and lists every such loft whose distance is too small, or for which the need is not known.
//!
//! # The rule
//!
//! "A node is read to the level `l`" means that only points where its value is at most `l` can matter
//! to the final surface. The top of the tree is read to 0. Going down:
//!
//! | node, read to `l` | its children are read to |
//! |---|---|
//! | [`SmoothBlend`](SdfNode::SmoothBlend), quartic, union, width `K` | `l + K` |
//! | the same, intersection | `l` |
//! | union, intersection | `l` |
//! | a subtraction, plain or quartic | `l` for the operand that is cut; not known for the one that cuts |
//! | translate, rotate, mirror | `l` |
//! | scale; projective transform with an affine matrix: the child's value times one `c > 0` | `l / c` |
//! | round by `r` | `l + r` |
//! | every other node | not known |
//!
//! - Quartic union: with `|a − b| = K (1 − q)` the larger child is
//!   `v + K (1 − q + q³ (4 − q) / 16)`, at most `v + K`; from `|a − b| = K` on it does not enter the
//!   value.
//! - Intersections: the value is at least each child's. A subtraction is an intersection with the
//!   negated second operand, which says nothing of how far outside that operand is read.
//! - Every node of the table is monotone in the child, and above its level the child cannot bring the
//!   node down to the node's own level.
//!
//! So the widths of blends above one another add up. A loft read to `l > 0` needs a near field
//! distance of at least `L_w l`, `L_w` as in [`crate::primitives::loft`]: where its own field is at
//! most `l`, the surface is no farther than that, and the loft's value is its own field. `L_w` does not
//! depend on the distance the loft was given, so one reading is enough to rebuild it. The need is a
//! safe bound, not the least distance that would do.
//!
//! Oracle: `tests/test_near_field_shortfalls.rs`.
//!
//! Author: Moroya Sakamoto

use crate::compiled::real::LawMinMax;
use crate::coplanar::variant_name;
use crate::diff::{node_children, TreePath};
use crate::operations::{BlendMode, SmoothKernel};
use crate::primitives::loft;
use crate::SdfNode;
use std::cmp::Ordering;

/// A loft whose near field is too narrow for the nodes above it, or for which that is not known
#[derive(Debug, Clone, PartialEq)]
pub struct NearFieldShortfall {
    /// Where the loft is: the child taken at each node from the top
    pub path: TreePath,
    /// The near field distance the loft has
    pub given: f32,
    /// What is wrong with it
    pub reason: ShortfallReason,
}

/// Why a loft is listed by [`near_field_shortfalls`]
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum ShortfallReason {
    /// The distance is below what the nodes above need
    TooSmall {
        /// The nodes above read the loft where its value is at most this
        level: f32,
        /// The distance needed: a loft built again with it is not listed
        needed: f32,
    },
    /// The rule has no line for a node above the loft, so no distance is known to be enough
    NotKnown {
        /// The variant name of that node, the one nearest to the top if there are several
        node: String,
    },
}

/// How far a node is read
#[derive(Clone, Copy)]
enum Reading<'a> {
    /// Where its value is at most this
    Level(f64),
    /// Not known, because of this node above
    Stopped(&'a SdfNode),
}

/// Every loft with a near field in `tree` whose distance is too small for the nodes above it, or
/// cannot be judged, in the order of the tree.
///
/// Empty means that each one is judged and large enough (or that there is none). Other lofts are not
/// looked at. A part of the tree that is shared is listed once for each place it is used in.
#[must_use]
pub fn near_field_shortfalls(tree: &SdfNode) -> Vec<NearFieldShortfall> {
    let mut found = Vec::new();
    let mut path = TreePath::new();
    // A stack of its own, so that a deep tree does not end the thread's: the node, how far it is read,
    // its depth and its place among its parent's children
    let mut stack = vec![(tree, Reading::Level(0.0), 0, 0)];
    while let Some((node, reading, depth, place)) = stack.pop() {
        if depth > 0 {
            path.truncate(depth - 1);
            path.push(place);
        }
        if let SdfNode::LoftWithOptions {
            harmonics,
            rows,
            caps,
            bounds,
            options,
            ..
        } = node
        {
            let given = loft::near_distance(options);
            let reason = match reading {
                Reading::Level(level) => {
                    let factor = loft::near_factor(rows, *harmonics, *caps, bounds);
                    let needed = needed_distance(level, factor);
                    // no order: a bound written by hand that is no number
                    given
                        .partial_cmp(&needed)
                        .is_none_or(Ordering::is_lt)
                        .then_some(ShortfallReason::TooSmall {
                            level: level as f32,
                            needed,
                        })
                }
                Reading::Stopped(by) => Some(ShortfallReason::NotKnown {
                    node: variant_name(by),
                }),
            };
            if let Some(reason) = reason {
                found.push(NearFieldShortfall {
                    path: path.clone(),
                    given,
                    reason,
                });
            }
            continue;
        }
        let children = node_children(node);
        let readings = match reading {
            Reading::Level(level) => {
                child_levels(node, level).map(|l| l.map_or(Reading::Stopped(node), Reading::Level))
            }
            Reading::Stopped(_) => [reading; 2],
        };
        for (i, child) in children.into_iter().enumerate().rev() {
            // no node has more than two children; a third would be read as the second, never dropped
            stack.push((child, readings[i.min(1)], depth + 1, i));
        }
    }
    found
}

/// The levels to which the first and second child of a node read to `level` are read; `None` where the
/// rule has no line. A node with one child has it first
fn child_levels(node: &SdfNode, level: f64) -> [Option<f64>; 2] {
    let both = [Some(level); 2];
    let of_product = |c: f32| {
        // written so that NaN is no factor
        let level = (c > 0.0).then(|| level / f64::from(c));
        [level, None]
    };
    let levels = match node {
        SdfNode::Union { .. } | SdfNode::Intersection { .. } => both,
        SdfNode::Subtraction { .. } => [Some(level), None],
        SdfNode::SmoothBlend {
            k,
            kernel: SmoothKernel::Quartic,
            mode,
            ..
        } => match mode {
            // a width that is not above 0, NaN too, is no blend
            BlendMode::Union => {
                let width = if *k > 0.0 { f64::from(*k) } else { 0.0 };
                [Some(level + width); 2]
            }
            BlendMode::Intersection => both,
            BlendMode::Subtraction => [Some(level), None],
        },
        SdfNode::Translate { .. } | SdfNode::Rotate { .. } | SdfNode::Mirror { .. } => {
            [Some(level), None]
        }
        SdfNode::Scale { factor, .. } => of_product(*factor),
        // the last row of an affine matrix is (0, 0, 0, m), m not 0: the same factor everywhere
        SdfNode::ProjectiveTransform {
            inv_matrix: m,
            lipschitz_bound,
            ..
        } if m[3] == 0.0 && m[7] == 0.0 && m[11] == 0.0 && m[15] != 0.0 => {
            of_product((1.0 / m[15]).abs().law_min(*lipschitz_bound))
        }
        SdfNode::Round { radius, .. } => [Some(level + f64::from(*radius)), None],
        _ => [None, None],
    };
    levels.map(|l| l.filter(|l| l.is_finite()))
}

/// `factor · level`, rounded up; 0 for a loft that is read only on its surface or inside it, where the
/// far bound never acts
fn needed_distance(level: f64, factor: f32) -> f32 {
    if level <= 0.0 {
        return 0.0;
    }
    let exact = f64::from(factor) * level;
    let near = exact as f32;
    if f64::from(near) < exact {
        near.next_up()
    } else {
        near
    }
}
