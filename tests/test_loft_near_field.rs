//! What a smooth blend sees of a loft: its field away from the surface.
//!
//! A blend of width k reads a child's value and slope wherever the two values differ by less than
//! k, so up to k off the surface. A loft whose field changes its divisor, or goes over to another
//! bound, inside that range gives the blend a harder fold than the blend's width asks for. A loft with a
//! near field as wide as the blend needs keeps one field there.
//!
//! Two made-up scenes, each a straight loft of circles (axis from the origin to (0, 2, 0), flat
//! ends) blended with a sphere, read in the plane z = 0:
//! - `the_fold_of_a_blend_is_as_round_as_with_one_divisor`: rows of unequal slope, so the divisor of a
//!   loft without a near field changes along the axis and away from the surface;
//! - `the_far_bound_leaves_the_field_a_blend_reads`: rows whose bounds are all equal, so there is one
//!   divisor already and only the far bound can change the value.
//!
//! Expected values are written here in f64 from closed forms, never from the crate: the radius is
//! the uniform cubic B-spline of the rows with reflected ends, `F` is the extrusion of
//! `rho - r(y)`, the divisor is `L = 1 + 1.1 G` with `G` the largest slope between two rows, the
//! blend is `min(a, b) - k q^3 (4 - q) / 16` with `q = 1 - |a - b| / k`.
//!
//! Author: Moroya Sakamoto
#![allow(
    clippy::disallowed_methods,
    reason = "test code: the platform libm serves as an independent reference"
)]

use alice_sdf::operations::{BlendMode, SmoothKernel};
use alice_sdf::prelude::*;
use alice_sdf::primitives::loft::LoftOption;
use glam::DVec2;

/// The loft's length along y
const LENGTH: f64 = 2.0;
/// The blend's width in both references
const WIDTH: f64 = 0.4;
/// The contour's step
const STEP: f64 = 0.005;
/// Half the distance over which a slope is read: large against the f32 grid of values near 1
const REACH: f64 = 1e-3;
/// The contour ends where it has passed the sphere's widest part
const RIGHT_END: f64 = 1.45;

/// A sphere centred in the plane z = 0
#[derive(Clone, Copy)]
struct Ball {
    centre: DVec2,
    radius: f64,
}

impl Ball {
    fn value(self, p: DVec2) -> f64 {
        (p - self.centre).length() - self.radius
    }

    fn node(self) -> SdfNode {
        SdfNode::sphere(self.radius as f32).translate(
            self.centre.x as f32,
            self.centre.y as f32,
            0.0,
        )
    }
}

/// The loft of circles from its closed form, one divisor
struct Reference<'a> {
    rows: &'a [f64],
}

impl Reference<'_> {
    fn radius(&self, y: f64) -> f64 {
        let last = self.rows.len() - 1;
        let at = |j: isize| -> f64 {
            if j < 0 {
                2.0 * self.rows[0] - self.rows[1]
            } else if j as usize > last {
                2.0 * self.rows[last] - self.rows[last - 1]
            } else {
                self.rows[j as usize]
            }
        };
        let s = (y / LENGTH * last as f64).clamp(0.0, last as f64);
        let i = (s as usize).min(last - 1);
        let (t, i) = (s - i as f64, i as isize);
        let u = 1.0 - t;
        let weights = [
            u * u * u,
            3.0 * t * t * t - 6.0 * t * t + 4.0,
            -3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0,
            t * t * t,
        ];
        (weights[0] * at(i - 1)
            + weights[1] * at(i)
            + weights[2] * at(i + 1)
            + weights[3] * at(i + 2))
            / 6.0
    }

    fn divisor(&self) -> f64 {
        let step = self
            .rows
            .windows(2)
            .map(|w| (w[0] - w[1]).abs())
            .fold(0.0, f64::max);
        1.0 + 1.1 * step * (self.rows.len() - 1) as f64 / LENGTH
    }

    fn value(&self, p: DVec2) -> f64 {
        let side = p.x.abs() - self.radius(p.y);
        let end = (-p.y).max(p.y - LENGTH);
        (side.max(end).min(0.0) + side.max(0.0).hypot(end.max(0.0))) / self.divisor()
    }

    fn node(&self) -> SdfNode {
        // A blend of width WIDTH reads the loft's values up to WIDTH, and a circle's skin is no farther
        // than the divisor times the value
        SdfNode::loft_with_options(
            vec![Vec3::ZERO, Vec3::new(0.0, LENGTH as f32, 0.0)],
            Vec3::Z,
            0,
            self.rows.iter().map(|&r| vec![r as f32]).collect(),
            [0.0, 0.0],
            vec![LoftOption::NearField((self.divisor() * WIDTH) as f32)],
        )
        .expect("a straight loft of circles")
    }
}

fn blend(a: f64, b: f64, k: f64) -> f64 {
    let q = (1.0 - (a - b).abs() / k).max(0.0);
    a.min(b) - k * q * q * q * (4.0 - q) / 16.0
}

const fn at(p: DVec2) -> Vec3 {
    Vec3::new(p.x as f32, p.y as f32, 0.0)
}

/// The slope of `f` at `p`, by central differences
fn slope(f: &dyn Fn(DVec2) -> f64, p: DVec2) -> DVec2 {
    let (x, y) = (DVec2::new(REACH, 0.0), DVec2::new(0.0, REACH));
    DVec2::new(f(p + x) - f(p - x), f(p + y) - f(p - y)) / (2.0 * REACH)
}

/// Points and unit normals of the zero contour of `f`, `STEP` apart, from the place of it nearest to
/// `start` up and round the fold to the sphere's right side
fn contour(f: &dyn Fn(DVec2) -> f64, start: DVec2) -> Vec<(DVec2, DVec2)> {
    let onto = |mut p: DVec2| {
        for _ in 0..5 {
            let n = slope(f, p);
            p -= n * (f(p) / n.length_squared());
        }
        p
    };
    let mut p = onto(start);
    let mut out = Vec::new();
    for _ in 0..((2.1 / STEP) as usize) {
        let n = slope(f, p).normalize();
        out.push((p, n));
        p = onto(p + STEP * DVec2::new(-n.y, n.x));
        if p.x > RIGHT_END {
            break;
        }
    }
    out
}

/// The largest turn of the normal over `chord` along the contour, in degrees, where it is, and over
/// how many chords it was read
fn hardest_fold(contour: &[(DVec2, DVec2)], chord: f64) -> (f64, DVec2, usize) {
    let k = (chord / STEP).round() as usize;
    let mut worst = (0.0, DVec2::ZERO, 0);
    for w in contour.windows(k + 1) {
        let turn = {
            let (a, b) = (w[0].1, w[k].1);
            a.perp_dot(b).atan2(a.dot(b)).abs().to_degrees()
        };
        worst.2 += 1;
        if turn > worst.0 {
            (worst.0, worst.1) = (turn, w[k / 2].0);
        }
    }
    worst
}

/// The `x` in `[lo, hi]` at which the falling function `f` reaches 0
fn root_of_falling(f: &dyn Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    assert!(f(lo) > 0.0 && f(hi) < 0.0, "no root between {lo} and {hi}");
    for _ in 0..60 {
        let mid = f64::midpoint(lo, hi);
        if f(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    f64::midpoint(lo, hi)
}

#[test]
fn the_fold_of_a_blend_is_as_round_as_with_one_divisor() {
    let reference = Reference {
        rows: &[1.0, 1.0, 1.0, 1.0, 1.0, 0.8, 0.5, 0.5],
    };
    let ball = Ball {
        centre: DVec2::new(1.45, 1.1),
        radius: 0.6,
    };
    let beside = |y: f64| DVec2::new(reference.radius(y), y);

    // The sharp corner of the two bodies below the sphere, and the way out of it halfway between
    // their normals. Every blend compared here crosses that way at the same distance, so that a
    // softer fold is never bought with more material
    let corner = beside(root_of_falling(&|y| ball.value(beside(y)), 0.0, 1.1));
    let rise = (reference.radius(corner.y + 1e-5) - reference.radius(corner.y - 1e-5)) / 2e-5;
    let out =
        (DVec2::new(1.0, -rise).normalize() + (corner - ball.centre) / ball.radius).normalize();
    let expected = |p: DVec2| blend(reference.value(p), ball.value(p), WIDTH);
    let fill = root_of_falling(&|t| -expected(corner + t * out), 0.0, 1.2);
    let place = corner + fill * out;

    let (loft, sphere) = (reference.node(), ball.node());
    let blended = |k: f64| {
        loft.clone().smooth_blend(
            sphere.clone(),
            k as f32,
            SmoothKernel::Quartic,
            BlendMode::Union,
        )
    };
    let width = root_of_falling(&|k| f64::from(eval(&blended(k), at(place))), 1e-3, 3.0);
    let node = blended(width);

    let start = beside(0.15);
    let wanted = contour(&expected, start);
    let found = contour(&|p| f64::from(eval(&node, at(p))), start);
    println!(
        "corner {corner:.3}, fill {fill:.4}, contour points {} and {}",
        wanted.len(),
        found.len()
    );
    for chord in [0.05, 0.1, 0.2, 0.4] {
        let (a, pa, na) = hardest_fold(&wanted, chord);
        let (b, pb, nb) = hardest_fold(&found, chord);
        println!(
            "turn over {chord}: closed form {a:.2} deg at {pa:.2} ({na} chords), \
             loft {b:.2} deg at {pb:.2} ({nb} chords)"
        );
    }
    println!("blend width at that fill: closed form {WIDTH}, loft {width:.4}");

    let (own, _, own_chords) = hardest_fold(&wanted, 0.05);
    let (turn, _, chords) = hardest_fold(&found, 0.05);
    let mut wrong = Vec::new();
    // The contour runs up the loft, round the fold and to the sphere's side
    if own_chords < 100 || chords < 100 {
        wrong.push(format!(
            "only {own_chords} and {chords} chords were compared"
        ));
    }
    // 25.80 is the closed form's value for steps going to 0; at STEP it reads .03 less, slopes read
    // on f32 values add up to .04 and the equal fill .01: together .08
    if (own - 25.80).abs() > 0.08 {
        wrong.push(format!(
            "the reader gives {own:.3} deg for the closed form, not 25.80"
        ));
    }
    // 25.80 plus twice that error, rounded up
    if turn > 26.0 {
        wrong.push(format!(
            "the fold turns {turn:.2} deg over .05, at most 26.0 allowed"
        ));
    }
    // Without this a loft that needs a much wider blend for the same fill could pass on a soft fold
    if (width / WIDTH - 1.0).abs() > 0.01 {
        wrong.push(format!(
            "the blend needs width {width:.4} for the fill that takes {WIDTH}"
        ));
    }
    assert!(wrong.is_empty(), "{}", wrong.join("; "));
}

#[test]
fn the_far_bound_leaves_the_field_a_blend_reads() {
    let reference = Reference {
        rows: &[1.0, 1.0, 0.3, 0.3],
    };
    let ball = Ball {
        centre: DVec2::new(1.4, 1.0),
        radius: 0.6,
    };
    let expected = |p: DVec2| blend(reference.value(p), ball.value(p), WIDTH);
    let loft = reference.node();

    // The places the blend reads: on its own surface, where the two values differ by less than its
    // width
    let (mut read, mut differ, mut highest) = (0, 0, 0.0f64);
    let mut worst = (0.0f64, Vec3::ZERO);
    for (p, _) in contour(&expected, DVec2::new(reference.radius(0.05), 0.05)) {
        if (reference.value(p) - ball.value(p)).abs() >= WIDTH {
            continue;
        }
        let q = at(p);
        // At the rounded place, so that the rounding of the place is no difference
        let own = reference.value(DVec2::new(f64::from(q.x), f64::from(q.y)));
        let off = (f64::from(eval(&loft, q)) - own).abs();
        read += 1;
        highest = highest.max(own);
        // Values below .3 and coordinates below 2: some ten steps of a few units of 1.2e-7, times 5.
        // NaN counts as a difference
        if off.is_nan() || off > 1e-5 {
            differ += 1;
        }
        if off.is_nan() || off > worst.0 {
            worst = (off, q);
        }
    }
    println!(
        "{read} places read, highest value there {highest:.3}; the loft differs at {differ}, \
         most {:.4} at {:.3}",
        worst.0, worst.1
    );
    assert!(read >= 130, "only {read} places were read");
    assert!(
        differ == 0,
        "the loft's value is not its own field at {differ} of {read} places a blend of width \
         {WIDTH} reads, off by up to {:.4} at {:.3}",
        worst.0,
        worst.1
    );
}
