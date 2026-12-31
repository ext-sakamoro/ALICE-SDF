//! `SdfNode::Ellipsoid` on and beside its middle planes.
//!
//! oracle (f64, written out here, without any search): choose the nearest surface point `x` and a
//! `t ≥ 0` first. With the half axes `e`, the smallest `m`, and `c_i = (e_i² − m²)/m²`, the place
//! `p_i = x_i (t + c_i)/(1 + c_i)` lies on the normal through `x`, `x` is its nearest surface point
//! (Eberly, "Distance from a Point to an Ellipse, an Ellipsoid, or a Hyperellipsoid", §2: the root
//! with `t + c_i ≥ 0` for every axis is the global minimum), and its signed distance is
//! `(t − 1) m² |(x_i/e_i²)|`. `t = 0` is the middle plane of the smallest half axis, reached with a
//! nearest point off that plane exactly where `e_i |p_i| < e_i² − m²` can hold for the other axes.
//!
//! tolerance: 16 units, a unit being f32's step (`2⁻²³`) times `|p| + e_max`, counted before any run.
//! With `u = 2⁻²⁴`: the terms `(e_i p_i/m²/(t + c_i))²` carry at most 25 u each and their sum 3 more,
//! and their sum is 1 at the root, so the function whose zero is searched is off by at most 28 u; the
//! distance changes by at most half of that times `e_max`, 14 u = 7 units. The nearest point's
//! coordinates carry 11 u of at most `e_max`, 5.5 units. The place's own rounding, the difference, the
//! squares and the root add 5 u of `|p| + e_max`, 2.5 units. Together 15, taken as 16.
//!
//! Author: Moroya Sakamoto
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
#![allow(
    clippy::disallowed_methods,
    reason = "test code: the platform libm serves as the independent reference"
)]

use alice_sdf::compiled::{eval_compiled, eval_compiled_simd, CompiledSdf, Vec3x8};
use alice_sdf::eval::eval;
use alice_sdf::types::SdfNode;
use glam::Vec3;

/// Largest error allowed, in units of `2⁻²³ (|p| + e_max)`
const UNITS: f64 = 16.0;

/// Half axes: a ball but for the last digits, nearly a ball, ordinary, flat, long, and three with two
/// or three equal axes
const AXES: [[f32; 3]; 10] = [
    [1.000_002, 1.000_001, 1.0],
    [1.05, 1.04, 1.0],
    [1.3, 1.1, 1.0],
    [3.0, 2.0, 1.0],
    [20.0, 3.0, 1.0],
    [100.0, 100.0, 1.0],
    [100.0, 1.0, 1.0],
    [2.0, 2.0, 1.0],
    [2.0, 1.0, 1.0],
    [1.0, 1.0, 1.0],
];

/// The six orders of the axes
const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// One place with its distance, known before the crate is asked
struct Known {
    /// Half axes in the node's own order
    axes: [f32; 3],
    place: Vec3,
    distance: f64,
    /// Distance from the middle plane of the smallest half axis, over that half axis
    off_plane: f64,
    /// Whether `e_i |p_i| < e_i² − m²` holds for both other axes: the nearest point leaves the plane
    lifts: bool,
    /// The axis whose middle plane the direction leans to
    leans: Option<usize>,
}

/// The place whose nearest surface point is `e_i dir_i` (`dir` a unit vector) at the parameter `t`
fn known(e: [f32; 3], dir: [f64; 3], t: f64, order: [usize; 3], signs: u64) -> Known {
    let e64 = e.map(f64::from);
    let m = e64[2];
    let least = m * m;
    let mut p = [0.0; 3];
    let mut normal = 0.0;
    let mut lifts = true;
    for i in 0..3 {
        let x = e64[i] * dir[i];
        let c = (e64[i] - m) * (e64[i] + m) / (m * m);
        p[i] = x * (t + c) / (1.0 + c);
        normal += (x / (e64[i] * e64[i])).powi(2);
        lifts &= i == 2 || e64[i] * p[i] < e64[i] * e64[i] - least;
    }
    let mut axes = [0.0; 3];
    let mut place = [0.0; 3];
    for (k, &i) in order.iter().enumerate() {
        axes[k] = e[i];
        place[k] = if signs >> k & 1 == 1 { -p[i] } else { p[i] } as f32;
    }
    Known {
        axes,
        place: Vec3::from_array(place),
        distance: (t - 1.0) * m * m * normal.sqrt(),
        off_plane: p[2] / m,
        lifts,
        leans: None,
    }
}

/// A unit vector of the first octant; with `leans` it leans to that axis' middle plane
fn direction(rng: &mut Lcg, leans: Option<usize>) -> [f64; 3] {
    loop {
        let mut d = [rng.next(), rng.next(), rng.next()];
        if let Some(i) = leans {
            d[i] *= 10f64.powf(-6.0 * rng.next());
        }
        let l = d.iter().map(|v| v * v).sum::<f64>().sqrt();
        if l > 0.1 && l <= 1.0 {
            return d.map(|v| v / l);
        }
    }
}

/// `|got − distance|` in units; a value that is not finite is infinitely far off
fn units(k: &Known, got: f32) -> f64 {
    let e_max = k.axes.iter().copied().fold(0.0, f32::max);
    let unit = f64::from(f32::EPSILON) * f64::from(k.place.length() + e_max);
    if got.is_finite() {
        (f64::from(got) - k.distance).abs() / unit
    } else {
        f64::INFINITY
    }
}

/// The ways a value is asked for: the tree walk, the bytecode, and the bytecode's lanes
fn values(k: &Known) -> [(&'static str, f32); 3] {
    let [x, y, z] = k.axes;
    let node = SdfNode::Ellipsoid {
        radii: Vec3::new(x, y, z),
    };
    let compiled = CompiledSdf::compile(&node);
    [
        ("eval", eval(&node, k.place)),
        ("eval_compiled", eval_compiled(&compiled, k.place)),
        (
            "eval_compiled_simd",
            eval_compiled_simd(&compiled, Vec3x8::splat(k.place)).to_array()[5],
        ),
    ]
}

/// Compares every place in all three ways and names the worst of each distance class
fn compare(name: &str, places: &[Known]) {
    let mut wrong = 0usize;
    let mut worst = (0.0f64, String::new());
    for k in places {
        for (way, got) in values(k) {
            let off = units(k, got);
            wrong += usize::from(off > UNITS);
            if off > worst.0 {
                worst = (
                    off,
                    format!(
                        "{way}: axes {:?} place {:?}, {:e} half axes off the plane: {got} instead of {}",
                        k.axes, k.place, k.off_plane, k.distance
                    ),
                );
            }
        }
    }
    println!(
        "{name}: {} places, 3 ways each, worst {:.2} units",
        places.len(),
        worst.0
    );
    assert!(places.len() >= 1000, "{name}: only {} places", places.len());
    assert!(
        wrong == 0,
        "{name}: {wrong} of {} values are off by more than {UNITS} units; worst {}, {}",
        3 * places.len(),
        worst.0,
        worst.1
    );
}

/// How many places of each set of half axes lean to the middle plane of each axis
fn leaning(places: &[Known]) -> [[usize; 3]; AXES.len()] {
    let mut count = [[0; 3]; AXES.len()];
    for k in places {
        let ratio = |e: [f32; 3]| {
            let mut e = e.map(f64::from);
            e.sort_by(|a, b| b.total_cmp(a));
            e.map(|v| v / e[2])
        };
        let of = ratio(k.axes);
        let set = AXES
            .iter()
            .position(|&e| {
                ratio(e)
                    .iter()
                    .zip(of)
                    .all(|(a, b)| (a / b - 1.0).abs() < 3e-7)
            })
            .expect("one of the sets");
        if let Some(i) = k.leans {
            count[set][i] += 1;
        }
    }
    count
}

/// Places with `t` from `10^lo` to `10^hi` (or exactly 0), all axes, orders, signs and three sizes.
/// About a quarter of the directions lean to a middle plane. Which one leans, and where to, is taken from the turn
/// after the 180 of axes, sizes and orders, so that each of these meets each of those.
fn places(seed: u64, lo: f64, hi: f64, on_the_plane: bool) -> Vec<Known> {
    let mut rng = Lcg(seed);
    let mut out = Vec::new();
    for k in 0..5400usize {
        let turn = k / (AXES.len() * 3 * ORDERS.len());
        let leans = (turn % 4 == 3).then_some(turn / 4 % 3);
        let e = AXES[k % AXES.len()].map(|v| v * [1.0, 0.037, 250.0][k / AXES.len() % 3]);
        let order = ORDERS[k / (AXES.len() * 3) % ORDERS.len()];
        let dir = direction(&mut rng, leans);
        let t = 10f64.powf(lo + (hi - lo) * rng.next());
        let t = if on_the_plane { 0.0 } else { t };
        out.push(Known {
            leans,
            ..known(e, dir, t, order, (rng.next() * 8.0) as u64)
        });
    }
    let count = leaning(&out);
    assert!(
        count.iter().flatten().all(|&n| n > 0),
        "a set never leans to one of its middle planes: {count:?}"
    );
    out
}

/// On the plane itself and up to 1e-4 half axes beside it, where the nearest point leaves the plane.
/// Up to 7.0.0 the root was searched as `t − 1`, which has no digits left for a small `t`: the value
/// was off by up to a third of the half axis or minus infinity.
#[test]
fn beside_the_middle_plane_the_distance_is_exact() {
    for (name, lo, hi) in [
        ("up to 1e-10 half axes", -20.0, -10.0),
        ("1e-10 to 1e-8", -10.0, -8.0),
        ("1e-8 to 1e-7", -8.0, -7.0),
        ("1e-7 to 1e-6", -7.0, -6.0),
        ("1e-6 to 1e-5", -6.0, -5.0),
        ("1e-5 to 1e-4", -5.0, -4.0),
    ] {
        let mut set = places(7, lo, hi, false);
        set.retain(|k| k.lifts && k.off_plane > 0.0);
        // where both other half axes are longer than the smallest the nearest point can leave the plane
        for (e, n) in AXES.iter().zip(leaning(&set)) {
            let kept: usize = n.iter().sum();
            assert_eq!(kept > 0, e[1] > e[2], "{name}: {e:?} leans {n:?} times");
        }
        compare(name, &set);
    }
}

/// On the plane the nearest point follows without a search, unless the half axes are equal but for
/// their last digits: there the rounding of `e_i² − m²` sends the place to the search in the plane
#[test]
fn on_the_middle_plane_the_distance_is_exact() {
    compare("on the plane", &places(11, 0.0, 0.0, true));
}

/// Beside the plane, but where the nearest point stays by the plane: these places were right before,
/// so they show that the test above fails for the plane's own reason
#[test]
fn beside_the_plane_far_out_the_distance_is_exact() {
    let mut rng = Lcg(13);
    let mut set = Vec::new();
    for k in 0..5400usize {
        let e = AXES[k % AXES.len()];
        let mut dir = direction(&mut rng, None);
        dir[2] = 10f64.powf(-4.0 - 5.0 * rng.next());
        let l = dir.iter().map(|v| v * v).sum::<f64>().sqrt();
        let t = 1.0 + 3.0 * rng.next();
        let one = known(
            e,
            dir.map(|v| v / l),
            t,
            ORDERS[k / AXES.len() % ORDERS.len()],
            (rng.next() * 8.0) as u64,
        );
        if !one.lifts && one.off_plane > 0.0 {
            set.push(one);
        }
    }
    compare("beside the plane, far out", &set);
}

/// The rest of space, inside and outside
#[test]
fn away_from_the_middle_planes_the_distance_is_exact() {
    compare("inside", &places(17, -4.0, 0.0, false));
    compare("outside", &places(19, 0.0, 3.0, false));
}

/// Two places one step of f32 apart, on the plane and beside it, differ by no more than their tolerances
#[test]
fn the_value_does_not_jump_at_the_plane() {
    let mut compared = 0usize;
    let mut wrong = Vec::new();
    for k in &places(23, 0.0, 0.0, true) {
        let at = eval(
            &SdfNode::Ellipsoid {
                radii: Vec3::from_array(k.axes),
            },
            k.place,
        );
        let m = k.axes.iter().copied().fold(f32::MAX, f32::min);
        for off in [f32::MIN_POSITIVE, 1e-30, 1e-20, 1e-12, 1e-9, 1e-8, 1e-7] {
            // the axis on which the place is exactly 0 is the smallest one
            let mut p = k.place.to_array();
            let Some(i) = (0..3).find(|&i| k.axes[i] <= m && p[i] == 0.0) else {
                continue;
            };
            p[i] = off * m;
            let beside = eval(
                &SdfNode::Ellipsoid {
                    radii: Vec3::from_array(k.axes),
                },
                Vec3::from_array(p),
            );
            compared += 1;
            let allowed = 2.0 * UNITS + f64::from(off) / f64::from(f32::EPSILON);
            if units(k, beside) > allowed || !beside.is_finite() || !at.is_finite() {
                wrong.push(format!("{:?} at {p:?}: {at} and {beside}", k.axes));
            }
        }
    }
    println!("{compared} pairs across the plane");
    assert!(compared >= 1000, "only {compared} pairs");
    assert!(
        wrong.is_empty(),
        "{} of {compared} pairs jump, first: {}",
        wrong.len(),
        wrong[0]
    );
}

/// The oracle itself, against places whose distance needs no formula: a ball, and the centre
#[test]
fn the_expected_values_hold_where_they_are_known_otherwise() {
    let ball = known([1.0; 3], [0.6, 0.0, 0.8], 2.5, ORDERS[0], 0);
    assert!((f64::from(ball.place.length()) - 2.5).abs() < 1e-6);
    assert!((ball.distance - 1.5).abs() < 1e-12);
    // the centre of an ellipsoid is its smallest half axis away from the surface
    let centre = known([3.0, 2.0, 1.0], [0.0, 0.0, 1.0], 0.0, ORDERS[3], 0);
    assert_eq!(centre.place, Vec3::ZERO);
    assert!((centre.distance + 1.0).abs() < 1e-12);
    // a wrong value is counted as wrong
    assert!(units(&centre, -1.001) > UNITS && units(&centre, f32::NAN) > UNITS);
}
