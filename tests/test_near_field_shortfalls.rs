//! `near_field_shortfalls`: does it list the lofts whose near field is too narrow for the blends above?
//!
//! - The distance needed is `L_w l`: `l` the level to which the nodes above read the loft, added up by
//!   hand for each tree below, and for circles with flat ends `L_w = L = 1 + 1.1 x .3 x 7 / 2 = 2.155`
//!   (rows with a largest step of .3, 7 steps over a length of 2). At that distance the list is empty,
//!   1 % below it the loft is listed, with its place and its level.
//! - Under a node the rule has no line for, the loft is listed with that node's name.
//! - A tree read from a file, or written by hand without the constructor, is judged like any other.
//! - `a_blend_reads_the_loft_no_farther_than_its_level` checks the rule itself. Two scenes of blends
//!   above one another are contoured here in f64 from closed forms. At the points of the final surface
//!   where the loft enters the blends, the crate's loft must still be its own field `F / L`, and the
//!   largest value read must lie below the level and above .8 of it, which shows that the scene reaches
//!   far enough to test the rule.
//!
//! Closed forms: the radius is the uniform cubic B-spline of the rows with reflected ends, `F` the
//! extrusion of `rho - r(y)`, a blend `min(a, b) - k q^3 (4 - q) / 16` with `q = 1 - |a - b| / k`.
//!
//! Author: Moroya Sakamoto
#![allow(
    clippy::disallowed_methods,
    reason = "test code: the platform libm serves as an independent reference"
)]

use alice_sdf::near_field::{near_field_shortfalls, NearFieldShortfall, ShortfallReason};
use alice_sdf::operations::{BlendMode, SmoothKernel};
use alice_sdf::prelude::*;
use alice_sdf::primitives::loft::LoftOption;
use alice_sdf::transforms::ArcBend;
use glam::DVec3;

const ROWS: [f64; 8] = [1.0, 1.0, 1.0, 1.0, 1.0, 0.8, 0.5, 0.5];
const LENGTH: f64 = 2.0;
/// `L` of the loft above
const DIVISOR: f64 = 2.155;
/// The largest relative error of one f32 operation
const U: f64 = 1.0 / 16_777_216.0;

fn loft(w: f32) -> SdfNode {
    SdfNode::loft_with_options(
        vec![Vec3::ZERO, Vec3::new(0.0, LENGTH as f32, 0.0)],
        Vec3::Z,
        0,
        ROWS.iter().map(|&r| vec![r as f32]).collect(),
        [0.0, 0.0],
        vec![LoftOption::NearField(w)],
    )
    .expect("a straight loft of circles")
}

fn ball() -> SdfNode {
    SdfNode::sphere(0.6).translate(1.45, 1.1, 0.0)
}

fn blend(a: SdfNode, b: SdfNode, k: f32) -> SdfNode {
    a.smooth_blend(b, k, SmoothKernel::Quartic, BlendMode::Union)
}

/// The identity with `m` as its last element, so that points are divided by `m`
const fn affine(m: f32) -> [f32; 16] {
    let mut matrix = [0.0; 16];
    matrix[0] = 1.0;
    matrix[5] = 1.0;
    matrix[10] = 1.0;
    matrix[15] = m;
    matrix
}

/// A tree over the loft it is given, the level by hand, the loft's place
type Case = (&'static str, fn(SdfNode) -> SdfNode, f64, &'static [usize]);

const CASES: [Case; 18] = [
    ("one blend", |n| blend(n, ball(), 0.4), 0.4, &[0]),
    (
        "two blends, the loft second in the outer one",
        |n| blend(ball(), blend(n, ball(), 0.3), 0.3),
        0.6,
        &[1, 0],
    ),
    (
        // .2, then .2 + .4 = .6, the sink takes .1 away, then .5 + .2
        "three blends, a sink on the loft's side of the middle one",
        |n| {
            let inner = blend(n, ball(), 0.2).round(-0.1);
            blend(blend(inner, ball(), 0.4), ball(), 0.2)
        },
        0.7,
        &[0, 0, 0, 0],
    ),
    (
        "a union between two blends",
        |n| blend(ball().union(blend(n, ball(), 0.2)), ball(), 0.4),
        0.6,
        &[0, 1, 0],
    ),
    (
        "an intersection",
        |n| blend(ball().intersection(n), ball(), 0.4),
        0.4,
        &[0, 1],
    ),
    (
        "the operand that is cut",
        |n| blend(n.subtract(ball()), ball(), 0.4),
        0.4,
        &[0, 0],
    ),
    (
        "a mirror",
        |n| blend(n.mirror(true, false, false), ball(), 0.4),
        0.4,
        &[0, 0],
    ),
    (
        "a move and a turn",
        |n| {
            let moved = n.rotate_euler(0.3, 0.2, 0.1).translate(0.5, 0.0, 0.1);
            blend(moved, ball(), 0.4)
        },
        0.4,
        &[0, 0, 0],
    ),
    (
        "a scale by 2",
        |n| blend(n.scale(2.0), ball(), 0.4),
        0.2,
        &[0, 0],
    ),
    (
        // .2, over .5, then .4 more
        "a scale by 1/2 between two blends",
        |n| blend(blend(n, ball(), 0.4).scale(0.5), ball(), 0.2),
        0.8,
        &[0, 0, 0],
    ),
    (
        "a projective transform of bound .5",
        |n| blend(n.projective_transform(affine(1.0), 0.5), ball(), 0.4),
        0.8,
        &[0, 0],
    ),
    (
        "a projective transform that divides by 2",
        |n| blend(n.projective_transform(affine(-2.0), 1.0), ball(), 0.4),
        0.8,
        &[0, 0],
    ),
    (
        // the child's value is taken times the smaller of 1 / |m| and the bound; without a bound that
        // is 1 / |1| = 1, and the level stays
        "a projective transform whose bound is no number has none",
        |n| blend(n.projective_transform(affine(1.0), f32::NAN), ball(), 0.4),
        0.4,
        &[0, 0],
    ),
    ("a rounding alone", |n| n.round(0.1), 0.1, &[0]),
    (
        "a quartic intersection blend adds nothing",
        |n| {
            let cut = n.smooth_blend(ball(), 0.3, SmoothKernel::Quartic, BlendMode::Intersection);
            blend(cut, ball(), 0.4)
        },
        0.4,
        &[0, 0],
    ),
    (
        "the operand a quartic blend cuts",
        |n| {
            let cut = n.smooth_blend(ball(), 0.3, SmoothKernel::Quartic, BlendMode::Subtraction);
            blend(cut, ball(), 0.4)
        },
        0.4,
        &[0, 0],
    ),
    (
        "a width that is no number is no blend",
        |n| blend(blend(n, ball(), f32::NAN), ball(), 0.4),
        0.4,
        &[0, 0],
    ),
    (
        "a width below 0 is no blend",
        |n| blend(blend(n, ball(), -0.3), ball(), 0.4),
        0.4,
        &[0, 0],
    ),
];

/// The one loft listed, its level and the distance it needs
fn too_small<'a>(what: &str, list: &'a [NearFieldShortfall]) -> (&'a NearFieldShortfall, f64, f32) {
    let [one] = list else {
        panic!("{what}: {} lofts listed", list.len());
    };
    let ShortfallReason::TooSmall { level, needed } = one.reason else {
        panic!("{what}: {:?}", one.reason);
    };
    (one, f64::from(level), needed)
}

#[test]
fn the_levels_of_the_nodes_above_add_up() {
    // In units of U: L 12 (counted in test_loft_with_options.rs), the product with L2 = 1 one, the widths
    // as f32 one, the result one. The level alone: the widths and the result
    let allowed = 16.0 * U;
    for (what, over, level, path) in CASES {
        let by_hand = DIVISOR * level;
        let tiny = near_field_shortfalls(&over(loft(1e-6)));
        let (_, _, needed) = too_small(what, &tiny);
        assert!(
            (f64::from(needed) / by_hand - 1.0).abs() <= allowed,
            "{what}: {needed} needed, by hand {by_hand}"
        );

        // the distance it names is enough, and so is the one by hand with the tolerance added
        for w in [needed, (by_hand * (1.0 + 2.0 * allowed)) as f32] {
            let list = near_field_shortfalls(&over(loft(w)));
            assert!(list.is_empty(), "{what}, w {w}: {list:?}");
        }

        let below = (0.99 * by_hand) as f32;
        let list = near_field_shortfalls(&over(loft(below)));
        let (one, read_to, again) = too_small(what, &list);
        assert_eq!(one.path, path, "{what}");
        assert_eq!(one.given.to_bits(), below.to_bits(), "{what}");
        assert_eq!(
            again.to_bits(),
            needed.to_bits(),
            "{what}: w moved the need"
        );
        assert!(
            (read_to / level - 1.0).abs() <= allowed,
            "{what}: level {read_to}, by hand {level}"
        );
    }
}

#[test]
fn a_loft_that_no_blend_reads_needs_nothing() {
    let narrow = || loft(f32::MIN_POSITIVE);
    for (what, tree) in [
        ("alone", narrow()),
        ("in a union", ball().union(narrow())),
        ("sunk", narrow().round(-0.1)),
        (
            "a sink deeper than the blend",
            blend(narrow().round(-0.5), ball(), 0.4),
        ),
        ("no loft", blend(ball(), ball(), 0.4)),
        (
            "a plain loft",
            blend(
                SdfNode::loft(
                    vec![Vec3::ZERO, Vec3::Y],
                    Vec3::Z,
                    0,
                    vec![vec![1.0], vec![0.5]],
                )
                .expect("a loft"),
                ball(),
                0.4,
            ),
        ),
    ] {
        let list = near_field_shortfalls(&tree);
        assert!(list.is_empty(), "{what}: {list:?}");
    }
}

#[test]
fn a_node_without_a_rule_is_named() {
    let wide = || loft(1e6);
    let quarter = ArcBend::new(Vec3::ZERO, Vec3::Y, Vec3::X, 4.0, 0.5).expect("a bend");
    let mut perspective = affine(1.0);
    perspective[3] = 0.1;
    let other = |kernel| wide().smooth_blend(ball(), 0.2, kernel, BlendMode::Union);
    let cases: [(&str, SdfNode, &str, &[usize]); 15] = [
        (
            "an arc bend",
            wide().arc_bend_cut_at_centre(quarter),
            "ArcBend",
            &[0],
        ),
        ("a twist", wide().twist(0.1), "Twist", &[0]),
        (
            "the circular kernel",
            other(SmoothKernel::Circular),
            "SmoothBlend",
            &[0],
        ),
        (
            "the sigmoid kernel",
            other(SmoothKernel::Sigmoid),
            "SmoothBlend",
            &[0],
        ),
        (
            "the polynomial union",
            wide().smooth_union(ball(), 0.2),
            "SmoothUnion",
            &[0],
        ),
        (
            "the side that cuts",
            ball().subtract(wide()),
            "Subtraction",
            &[1],
        ),
        (
            "the side a quartic blend cuts with",
            ball().smooth_blend(wide(), 0.2, SmoothKernel::Quartic, BlendMode::Subtraction),
            "SmoothBlend",
            &[1],
        ),
        (
            "a perspective",
            wide().projective_transform(perspective, 1.0),
            "ProjectiveTransform",
            &[0],
        ),
        (
            "a projective transform without a scale",
            wide().projective_transform(affine(0.0), 1.0),
            "ProjectiveTransform",
            &[0],
        ),
        ("a scale of 0", wide().scale(0.0), "Scale", &[0]),
        ("a scale below 0", wide().scale(-2.0), "Scale", &[0]),
        (
            "a scale that is no number",
            wide().scale(f32::NAN),
            "Scale",
            &[0],
        ),
        (
            "an infinite width",
            blend(wide(), ball(), f32::INFINITY),
            "SmoothBlend",
            &[0],
        ),
        (
            "a radius that is no number",
            wide().round(f32::NAN),
            "Round",
            &[0],
        ),
        (
            // known nodes below the stop do not make it known again; the upper stop is named
            "a stop above known nodes and another stop",
            blend(blend(wide(), ball(), 0.2).twist(0.1), ball(), 0.2)
                .arc_bend_cut_at_centre(quarter),
            "ArcBend",
            &[0, 0, 0, 0],
        ),
    ];
    for (what, tree, name, path) in &cases {
        let list = near_field_shortfalls(tree);
        let [one] = &list[..] else {
            panic!("{what}: {} lofts listed", list.len());
        };
        let expected = ShortfallReason::NotKnown {
            node: (*name).to_string(),
        };
        assert_eq!(one.reason, expected, "{what}");
        assert_eq!(one.path, *path, "{what}");
        assert_eq!(one.given, 1e6, "{what}");
    }
}

#[test]
fn every_loft_is_listed_in_the_order_of_the_tree() {
    // needs .4 L = .862: narrow, wide enough, and narrow under a twist
    let tree = blend(
        loft(0.1).union(loft(0.9)),
        loft(0.9).twist(0.1).union(loft(0.2)),
        0.4,
    );
    let list = near_field_shortfalls(&tree);
    let paths: Vec<&[usize]> = list.iter().map(|s| &s.path[..]).collect();
    let expected: [&[usize]; 3] = [&[0, 0], &[1, 0, 0], &[1, 1]];
    assert_eq!(paths, expected);
    assert_eq!(
        list.iter().map(|s| s.given).collect::<Vec<_>>(),
        [0.1f32, 0.9, 0.2]
    );
}

#[test]
fn a_stored_distance_made_too_small_is_listed() {
    let built = blend(loft(0.9), ball(), 0.4);
    assert!(near_field_shortfalls(&built).is_empty());
    let mut stored = serde_json::to_value(&built).expect("serialise");
    let option = &mut stored["SmoothBlend"]["a"]["LoftWithOptions"]["options"][0]["NearField"];
    assert!(option.is_number(), "the option's place in the stored form");
    *option = serde_json::json!(0.25);
    let read: SdfNode = serde_json::from_value(stored).expect("a valid distance loads");
    let list = near_field_shortfalls(&read);
    let (one, _, needed) = too_small("read from a file", &list);
    assert_eq!((one.given, &one.path[..]), (0.25, &[0][..]));
    assert!((f64::from(needed) / (0.4 * DIVISOR) - 1.0).abs() <= 16.0 * U);
}

#[test]
fn a_loft_written_without_its_option_is_listed() {
    let mut node = loft(1e6);
    let SdfNode::LoftWithOptions { options, .. } = &mut node else {
        panic!("another node");
    };
    options.clear();
    let list = near_field_shortfalls(&blend(node, ball(), 0.4));
    assert_eq!(too_small("no option", &list).0.given, 0.0);
}

#[test]
fn a_deep_tree_does_not_end_the_stack() {
    const DEPTH: usize = 100_000;
    let mut tree = loft(0.1);
    for _ in 0..DEPTH {
        tree = tree.translate(0.0, 0.0, 0.0);
    }
    let list = near_field_shortfalls(&blend(tree, ball(), 0.4));
    assert_eq!(list.len(), 1);
    assert_eq!(list[0].path.len(), DEPTH + 1);
}

/// `F / L` of the loft in f64
fn own_field(p: DVec3) -> f64 {
    let last = ROWS.len() - 1;
    let at = |j: isize| -> f64 {
        if j < 0 {
            2.0 * ROWS[0] - ROWS[1]
        } else if j as usize > last {
            2.0 * ROWS[last] - ROWS[last - 1]
        } else {
            ROWS[j as usize]
        }
    };
    let s = (p.y / LENGTH * last as f64).clamp(0.0, last as f64);
    let i = (s as usize).min(last - 1);
    let (t, i) = (s - i as f64, i as isize);
    let u = 1.0 - t;
    let radius = (u * u * u * at(i - 1)
        + (3.0 * t * t * t - 6.0 * t * t + 4.0) * at(i)
        + (-3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0) * at(i + 1)
        + t * t * t * at(i + 2))
        / 6.0;
    let side = p.x.hypot(p.z) - radius;
    let end = (-p.y).max(p.y - LENGTH);
    (side.max(end).min(0.0) + side.max(0.0).hypot(end.max(0.0))) / DIVISOR
}

/// One blend above the last: a sphere, the width, and how far what is below is sunk first
struct Above {
    centre: [f64; 3],
    radius: f64,
    width: f64,
    sink: f64,
}

struct Scene {
    name: &'static str,
    above: Vec<Above>,
    level: f64,
}

impl Scene {
    fn all() -> [Self; 2] {
        let above = |centre, radius, width, sink| Above {
            centre,
            radius,
            width,
            sink,
        };
        [
            Self {
                name: "two blends",
                above: vec![
                    above([1.45, 1.1, 0.0], 0.6, 0.3, 0.0),
                    above([1.55, 1.0, 0.75], 0.5, 0.3, 0.0),
                ],
                level: 0.6,
            },
            Self {
                name: "three blends and a sink",
                above: vec![
                    above([1.26, 0.98, -0.58], 0.53, 0.2, 0.0),
                    above([1.63, 1.54, -0.84], 0.49, 0.4, 0.1),
                    above([1.59, 1.34, -0.75], 0.62, 0.2, 0.0),
                ],
                level: 0.7,
            },
        ]
    }

    fn node(&self, w: f32) -> SdfNode {
        self.above.iter().fold(loft(w), |below, a| {
            let [x, y, z] = a.centre.map(|c| c as f32);
            let below = if a.sink > 0.0 {
                below.round(-a.sink as f32)
            } else {
                below
            };
            let sphere = SdfNode::sphere(a.radius as f32).translate(x, y, z);
            blend(below, sphere, a.width as f32)
        })
    }

    /// The tree's value in f64, and whether the loft enters it: at each blend what is below must be
    /// less than the width above the sphere
    fn value(&self, p: DVec3) -> (f64, bool) {
        self.above
            .iter()
            .fold((own_field(p), true), |(v, read), s| {
                let a = v + s.sink;
                let b = (p - DVec3::from(s.centre)).length() - s.radius;
                let q = (1.0 - (a - b).abs() / s.width).max(0.0);
                let v = a.min(b) - s.width * q * q * q * (4.0 - q) / 16.0;
                (v, read && a - b < s.width)
            })
    }

    /// Points of the surface on lines along x, found by bisection between sign changes
    fn skin(&self) -> Vec<DVec3> {
        const STEP: f64 = 0.02;
        let mut out = Vec::new();
        for i in 0..39 {
            for j in 0..61 {
                let at =
                    |x: f64| DVec3::new(x, 0.05 + 0.05 * f64::from(i), -1.5 + 0.05 * f64::from(j));
                let inside = |x: f64| self.value(at(x)).0 <= 0.0;
                let mut before = inside(0.0);
                for k in 1..180 {
                    let x = STEP * f64::from(k);
                    let now = inside(x);
                    if now != before {
                        let (mut lo, mut hi) = (x - STEP, x);
                        for _ in 0..40 {
                            let mid = f64::midpoint(lo, hi);
                            if inside(mid) == before {
                                lo = mid;
                            } else {
                                hi = mid;
                            }
                        }
                        out.push(at(hi));
                    }
                    before = now;
                }
            }
        }
        out
    }
}

#[test]
fn a_blend_reads_the_loft_no_farther_than_its_level() {
    // The loft's value, counted as in test_loft_near_field_values.rs in units of U, to first order:
    // coordinates of the axis up to 2, points up to 4.5 from its ends, circles, short coordinates.
    // axis point 10.4, frame 28, place in the section 10.4 + 4.5 x 33.2 = 160, along the axis 32, radius
    // 1.05 x 32 + 17 = 51, side 160 + 51 + 2 x 4.5 + 3 = 223, end 10.4 + 4.5 x 9 = 51,
    // F = hypot(223, 51) + 2 x 2 = 233, over L 108, the divisor and the quotient 13 x .7 = 9: 117
    const OWN: f64 = 128.0 * U;
    // The whole tree on its surface: a blend's value moves no more than its operands; 16 roundings of
    // values up to 4.5 for each sphere and blend, of which there are at most three
    const TREE: f64 = OWN + 3.0 * 16.0 * 4.5 * U;
    for scene in Scene::all() {
        let list = near_field_shortfalls(&scene.node(1e-6));
        let (_, _, w) = too_small(scene.name, &list);
        let (tree, node) = (scene.node(w), loft(w));
        assert!(near_field_shortfalls(&tree).is_empty(), "{}", scene.name);

        let (mut read, mut largest, mut worst) = (0, 0.0f64, 0.0f64);
        for q in scene.skin() {
            // the f32 point is where both sides are read
            let p = q.as_vec3();
            let q = p.as_dvec3();
            assert!(q.length() <= 4.5 && (q - DVec3::Y * LENGTH).length() <= 4.5);
            let (value, enters) = scene.value(q);
            let off = (f64::from(eval(&tree, p)) - value).abs();
            assert!(off <= TREE, "{}, {p}: the tree is off by {off}", scene.name);
            if !enters {
                continue;
            }
            let own = own_field(q);
            worst = worst.max((f64::from(eval(&node, p)) - own).abs());
            largest = largest.max(own);
            read += 1;
        }
        println!(
            "{}: {read} points read the loft, up to {largest:.4} of {}, off by {worst:.2e}",
            scene.name, scene.level
        );
        assert!(read > 1000, "{}: {read} points", scene.name);
        assert!(
            worst <= OWN,
            "{}: the loft is not its own field, by {worst}",
            scene.name
        );
        assert!(
            largest <= scene.level && largest > 0.8 * scene.level,
            "{}: read up to {largest}, level {}",
            scene.name,
            scene.level
        );
    }
}
