//! The value of a straight loft up to a distance `w` from its surface, and just beyond it.
//!
//! A loft asked for a near field of `w` returns its own field, one divisor and nothing else, at every
//! outside point no farther than `w` from the solid. Beyond `w` the far bound may take over; the value
//! then lies between the own field and the distance.
//!
//! - `the_own_field_stands_within_the_distance_asked_for`: outside points of any distance up to `w`;
//! - `the_own_field_stands_up_to_that_distance_and_is_a_bound_beyond`: points whose distance is in
//!   `[0.98 w, w]`, and points in `(w, 1.02 w]`.
//!
//! Eight lofts: circles and two harmonics, flat ends and domes, each on an axis whose points are
//! short binary fractions and on an oblique axis whose points are not.
//!
//! # The expected value
//!
//! Written here in f64 from the closed forms, over the f32 inputs the loft is given; no function of the
//! crate takes part. In the frame of the axis (`T` along it, `N` toward `up`, `B = T x N`) a point is
//! `(rho, theta, y)`, `y` along the axis of length `l`:
//! - `r(y, theta)`: the uniform cubic B-spline of the rows' radii, end rows reflected;
//! - `g = rho - r`, `F = hypot(max(g, 0) / L2, max(-y, y - l, 0))` outside;
//! - `L = 1 + 1.1 G`, `G` = the largest sum of coefficient changes between two rows, times
//!   `(rows - 1) / l`;
//! - `L2 = sqrt(1 + (dmax / (rmin / 2))^2)`, `rmin` and `dmax` the least radius and the largest
//!   `|dr/dtheta|` over `64 (K + 1)` angles per row, widened by half a step times the next derivative's
//!   bound; 1 for circles;
//! - a dome of height `H` over the end row: `max((hypot(rho / r_end, h / H) - 1) / Lq, -h)` with
//!   `Lq = max(sqrt(1 / lo^2 + d^2 / lo^4), 1 / H)`, `lo` and `d` those bounds of the end row;
//! - the own field `f` = the least of `F / L` and the domes.
//!
//! # The tolerance
//!
//! The loft computes in f32. The difference to the f64 value is counted here to first order, before
//! any run, in units of `u = 2^-24` (the largest relative error of one operation). `Closed::own`
//! is this list line by line; no number in it was read from a run.
//!
//! Lengths: `A` the largest coordinate of the axis points, `l` the axis length, `D` the larger distance
//! of the point to the two axis ends, `R` the largest radius, `K` the harmonics (at most 2), `H` the
//! largest sum of `|a_k| + |b_k|` of a row, `S1` and `S2` the same with weights `k` and `k^2`.
//!
//! 1. **The axis curve.** Two points continued by reflection: the cubic through them has the
//!    coefficients `k1 = 2 (P1 - P0)`, `k2 = 0`, `k3 = 0`.
//!    - Short coordinates: sums and small multiples of them are exact. Left are the product `k1 t` (4 A)
//!      and the sum with `2 P0` (2 A), halved: 3 A per component. The direction before normalising is
//!      exact.
//!    - Any coordinates: the reflected points carry 3 A each. `k1`: 3 + 4 = 7. `k2` =
//!      `2a - 5b + 4c - d`: 6 + 5 + 3 + 3 + 3 = 20. `k3` = `-a + 3b - 3c + d`: 3 + 3 + 2 + 3 + 3 + 3 = 17.
//!      Position: `(7 + 4) + 2 + 20 + 2 + 17 + 2 = 54`, halved: 27 A per component. Direction:
//!      `(7 + 2 x 20 + 3 x 17 + 4 + 4) / 2 = 53 A`.
//!    - As vectors `sqrt(3)` times that: `point`, and `bent` relative to `l`. Normalising adds 5:
//!      `tangent = bent + 5`.
//! 2. **The closest parameter.** One Newton step solves the straight axis, so only the last step's
//!    residual counts: the point's error, `p - C` rounded (D), the product with the direction (3 D) and
//!    the direction's error (`bent` D); then `s` and the row parameter rounded (l each):
//!    `along = point + 4 D + bent D + 2 l`. Next to an end the end itself is taken when its rounded
//!    squared distance is the smaller one, up to some 1e-3 before the true place. All rows here end in two
//!    equal rows, so the radius is constant there up to the third power of that distance and nothing is
//!    added.
//! 3. **The frame.** `up - T (up . T)`: twice the tangent's error, 3 for the product, 1 each for the
//!    scaling and the difference; divided by `q`, the sine of the angle between `up` and the axis; 5 for
//!    normalising: `normal = (2 tangent + 5) / q + 5`. The cross product adds the tangent's error and 3.
//!    Both as one: `frame`.
//! 4. **The place in the section plane.** `plane = point + D (1 + 3 sqrt(2) + frame)`: the axis point,
//!    `p - C` rounded, two products, the frame. The error along the axis does not enter, it is square to
//!    the plane. `rho` adds 2 rho.
//! 5. **The radius.** A row: K for the sums (K R); per harmonic two products and a sum, the rotation's
//!    recurrence 2 (k - 1), the length of the computed `(cos, sin)` 3.5 k: at most 5.5 K H. The B-spline
//!    weights: 1 + 5.3 + 4.9 + 0.5 = 12 together, times R; the weighted sum 4 R; the reflected rows, of
//!    weight at most 1/6, R/6 and a third more of the rows' own error. The closest parameter's error
//!    times the largest slope G along the axis. The angle's error times `dr/dtheta`: `plane` times
//!    `dmax / rmin`, since `rho >= rmin` outside.
//!    `radius = G along + 17 R + 4/3 (K R + 5.5 K H) + (dmax / rmin) plane`.
//! 6. **The bounds of the section.** An angle below `2 pi` is off by 4, its cosine and sine by 2 each: 7
//!    per harmonic number; with the operations `rmin` is off by `(K + 1) R + 10 S1`, `dmax` by `13 S2`.
//!    `L2` relative: both relative errors and 3. `Lq` relative: twice the first, once the second, and 4.
//!    For circles both bounds are exact and `L2 = 1`.
//! 7. **The own field.** `side = (rho's + radius + g) / L2 + g / L2 (e_L2 + 1)`;
//!    `end = point + D (4 + tangent)`; `F`: `hypot(side, end) + 2 F`; `f = F / L`: that over L, and
//!    `f (12 + 1)`, 12 being the count for `L` (9.5 for the closed form from the f32 inputs, rounded up).
//! 8. **A dome.** With `1 / (r_end Lq) <= 1` and `1 / (H Lq) <= 1`:
//!    `hypot(rho's + (rho / r_end) (K R + 5.5 K H + (dmax / rmin) plane) + rho, end + h) + 3 hypot(rho, h) + value (e_Lq + 1)`. The least of
//!    two values is off by at most the larger of their errors.
//! 9. **The join.** Within `w` the join's argument is at most 0; rounding can make it positive by `e`, and
//!    the join adds `e^2 / (2 k)`, `k = R / 80`. `e` is the error of the far bound (planes over the
//!    coordinates `X`: `X (frame + tangent + 8) + point + 25 R`) and of `f`. Beyond `w` the far bound's
//!    own error is added to the upper limit.
//!
//! Author: Moroya Sakamoto
#![allow(
    clippy::disallowed_methods,
    reason = "test code: the platform libm serves as an independent reference"
)]

use alice_sdf::prelude::*;
use alice_sdf::primitives::loft::LoftOption;
use glam::{DVec2, DVec3};
use std::f64::consts::TAU;

/// The distance `w` up to which the loft's own field is asked to stand
const NEAR: f32 = 0.6;
/// The largest relative error of one f32 operation
const U: f64 = 1.0 / 16_777_216.0;
/// The radii all rows are made from: uneven slopes, two equal rows at each end
const RADII: [f64; 8] = [1.0, 1.0, 1.0, 1.0, 1.0, 0.8, 0.5, 0.5];

/// A loft as it is given to the crate
struct Shape {
    name: String,
    ends: [Vec3; 2],
    up: Vec3,
    harmonics: u32,
    rows: Vec<Vec<f32>>,
    caps: [f32; 2],
    /// The axis points are short binary fractions: their sums are exact in f32
    short: bool,
}

impl Shape {
    fn all() -> Vec<Self> {
        let mut out = Vec::new();
        for (axis, ends, up, short) in [
            (
                "short axis",
                [Vec3::new(0.5, -0.25, 0.0), Vec3::new(0.5, 1.75, 0.0)],
                Vec3::Z,
                true,
            ),
            (
                "oblique axis",
                [Vec3::new(0.5, 0.9, 0.5), Vec3::new(-0.3, 0.2, 1.1)],
                Vec3::X,
                false,
            ),
        ] {
            for (section, harmonics, parts) in [
                ("circles", 0, &[1.0][..]),
                ("two harmonics", 2, &[1.0, 0.12, -0.08, 0.10, 0.05][..]),
            ] {
                // The low dome: its value rises only a tenth as fast as the distance beside its rim
                for (close, caps) in [("flat ends", [0.0, 0.0]), ("domes", [0.1, 0.9])] {
                    out.push(Self {
                        name: format!("{section}, {close}, {axis}"),
                        ends,
                        up,
                        harmonics,
                        rows: RADII
                            .iter()
                            .map(|r| parts.iter().map(|c| (c * r) as f32).collect())
                            .collect(),
                        caps,
                        short,
                    });
                }
            }
        }
        out
    }

    fn node(&self) -> SdfNode {
        SdfNode::loft_with_options(
            self.ends.to_vec(),
            self.up,
            self.harmonics,
            self.rows.clone(),
            self.caps,
            vec![LoftOption::NearField(NEAR)],
        )
        .expect("a straight loft")
    }
}

/// A row's radius at the angle with cosine and sine `c`, `s`
fn row_radius(row: &[f64], c: f64, s: f64) -> f64 {
    let (mut r, mut ck, mut sk) = (row[0], c, s);
    for pair in row[1..].chunks(2) {
        r += pair[0] * ck + pair[1] * sk;
        (ck, sk) = (ck * c - sk * s, sk * c + ck * s);
    }
    r
}

/// The largest over the rows of the sum of `k^power (|a_k| + |b_k|)`
fn weighted(rows: &[Vec<f64>], power: i32) -> f64 {
    rows.iter()
        .map(|row| {
            row[1..]
                .chunks(2)
                .zip(1i32..)
                .map(|(pair, k)| f64::from(k).powi(power) * (pair[0].abs() + pair[1].abs()))
                .sum::<f64>()
        })
        .fold(0.0, f64::max)
}

/// The least radius and the largest `|dr/dtheta|` of a row, widened by the sampling
fn section_bounds(row: &[f64]) -> (f64, f64) {
    let one = [row.to_vec()];
    let count = 64 * (row.len() / 2 + 1);
    let half = TAU / count as f64 / 2.0;
    let (mut lo, mut turn) = (f64::INFINITY, 0.0f64);
    for j in 0..count {
        let theta = j as f64 * 2.0 * half;
        lo = lo.min(row_radius(row, theta.cos(), theta.sin()));
        let slope: f64 = row[1..]
            .chunks(2)
            .zip(1i32..)
            .map(|(pair, k)| {
                let k = f64::from(k);
                k * (pair[1] * (k * theta).cos() - pair[0] * (k * theta).sin())
            })
            .sum();
        turn = turn.max(slope.abs());
    }
    (
        lo - half * weighted(&one, 1),
        turn + half * weighted(&one, 2),
    )
}

/// The own field at a place
struct Own {
    value: f64,
    /// The tolerance of `value`
    allowed: f64,
    /// The far bound's own error
    far: f64,
}

/// The closed form of a [`Shape`] in f64 (see the head of this file)
struct Closed<'a> {
    shape: &'a Shape,
    origin: DVec3,
    /// `N`, `B`, `T`
    frame: [DVec3; 3],
    length: f64,
    rows: Vec<Vec<f64>>,
    caps: [f64; 2],
    /// The largest slope of the radius along the axis
    growth: f64,
    divisor: f64,
    /// The least radius and the largest `|dr/dtheta|` over all rows
    section: (f64, f64),
    section_divisor: f64,
    dome_divisors: [f64; 2],
    largest: f64,
}

impl<'a> Closed<'a> {
    fn new(shape: &'a Shape) -> Self {
        let [origin, end] = shape.ends.map(|p| p.as_dvec3());
        let length = (end - origin).length();
        let along = (end - origin) / length;
        let up = shape.up.as_dvec3();
        let normal = (up - along * up.dot(along)).normalize();
        let rows: Vec<Vec<f64>> = shape
            .rows
            .iter()
            .map(|row| row.iter().map(|&c| f64::from(c)).collect())
            .collect();
        let step = rows
            .windows(2)
            .map(|w| {
                w[0].iter()
                    .zip(&w[1])
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f64>()
            })
            .fold(0.0, f64::max);
        let growth = step * (rows.len() - 1) as f64 / length;
        let each: Vec<(f64, f64)> = rows.iter().map(|row| section_bounds(row)).collect();
        let section = each.iter().fold((f64::INFINITY, 0.0f64), |(lo, d), e| {
            (lo.min(e.0), d.max(e.1))
        });
        let caps = shape.caps.map(f64::from);
        let dome = |(lo, d): (f64, f64), cap: f64| {
            if cap > 0.0 {
                (1.0 / lo).hypot(d / (lo * lo)).max(1.0 / cap)
            } else {
                1.0
            }
        };
        let largest = rows.iter().map(|row| row[0]).fold(0.0, f64::max) + weighted(&rows, 0);
        Self {
            shape,
            origin,
            frame: [normal, along.cross(normal), along],
            length,
            growth,
            divisor: 1.0 + 1.1 * growth,
            section,
            section_divisor: 1.0f64.hypot(section.1 / (0.5 * section.0)),
            dome_divisors: [dome(each[0], caps[0]), dome(each[rows.len() - 1], caps[1])],
            rows,
            caps,
            largest,
        }
    }

    /// The point in the frame of the axis
    fn local(&self, p: Vec3) -> DVec3 {
        let v = p.as_dvec3() - self.origin;
        let [n, b, t] = self.frame;
        DVec3::new(v.dot(n), v.dot(b), v.dot(t))
    }

    /// The nearest f32 point to a place given in the frame of the axis
    fn world(&self, q: DVec3) -> Vec3 {
        let [n, b, t] = self.frame;
        (self.origin + n * q.x + b * q.y + t * q.z).as_vec3()
    }

    fn radius(&self, y: f64, c: f64, s: f64) -> f64 {
        let last = self.rows.len() - 1;
        let at = |j: isize| {
            let row = |i: usize| row_radius(&self.rows[i], c, s);
            if j < 0 {
                2.0 * row(0) - row(1)
            } else if j as usize > last {
                2.0 * row(last) - row(last - 1)
            } else {
                row(j as usize)
            }
        };
        let place = (y / self.length * last as f64).clamp(0.0, last as f64);
        let i = (place as usize).min(last - 1);
        let (t, i) = (place - i as f64, i as isize);
        let v = 1.0 - t;
        (v * v * v * at(i - 1)
            + (3.0 * t * t * t - 6.0 * t * t + 4.0) * at(i)
            + (-3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0) * at(i + 1)
            + t * t * t * at(i + 2))
            / 6.0
    }

    /// Cosine and sine of the angle of a place
    fn angle(q: DVec3) -> (f64, f64) {
        let rho = q.x.hypot(q.y);
        if rho > 0.0 {
            (q.x / rho, q.y / rho)
        } else {
            (1.0, 0.0)
        }
    }

    /// The own field at a place in the frame, with its tolerances (see the head of this file)
    fn own(&self, q: DVec3) -> Own {
        let (c, s) = Self::angle(q);
        let rho = q.x.hypot(q.y);
        let g = rho - self.radius(q.z, c, s);
        let past = (-q.z).max(q.z - self.length);
        let across = g / self.section_divisor;
        let extruded = across.max(past).min(0.0) + across.max(0.0).hypot(past.max(0.0));
        let mut value = extruded / self.divisor;

        let harmonics = f64::from(self.shape.harmonics);
        let big = self.largest;
        let (least, turn) = self.section;
        let biggest_coordinate = self
            .shape
            .ends
            .iter()
            .map(|p| f64::from(p.abs().max_element()))
            .fold(0.0, f64::max);
        let far_end = q
            .length()
            .max((q - DVec3::new(0.0, 0.0, self.length)).length());
        // 1
        let (point, bent) = if self.shape.short {
            (3.0f64.sqrt() * 3.0 * biggest_coordinate, 0.0)
        } else {
            (
                3.0f64.sqrt() * 27.0 * biggest_coordinate,
                3.0f64.sqrt() * 53.0 * biggest_coordinate / self.length,
            )
        };
        let tangent = bent + 5.0;
        // 2
        let along = point + 4.0 * far_end + bent * far_end + 2.0 * self.length;
        // 3
        let up = self.shape.up.as_dvec3().normalize();
        let sine = up.cross(self.frame[2]).length();
        let normal = (2.0 * tangent + 5.0) / sine + 5.0;
        let frame = normal.hypot(normal + tangent + 3.0);
        // 4
        let plane = point + far_end * (1.0 + 3.0 * 2.0f64.sqrt() + frame);
        let from_axis = plane + 2.0 * rho;
        // 5
        let row = harmonics * (big + 5.5 * weighted(&self.rows, 0));
        let swing = turn / least * plane;
        let radius = self.growth * along + 17.0 * big + 4.0 / 3.0 * row + swing;
        // 6
        let (e_least, e_turn) = if turn > 0.0 {
            (
                (harmonics + 1.0) * big + 10.0 * weighted(&self.rows, 1),
                13.0 * weighted(&self.rows, 2) / turn,
            )
        } else {
            (0.0, 0.0)
        };
        let e_section = if turn > 0.0 {
            e_turn + e_least / least + 3.0
        } else {
            0.0
        };
        let e_dome = 2.0 * e_least / least + e_turn + 4.0;
        // 7
        let outside = across.max(0.0);
        let side =
            (from_axis + radius + g.max(0.0)) / self.section_divisor + outside * (e_section + 1.0);
        let end = point + far_end * (4.0 + tangent);
        let mut error =
            (side.hypot(end) + 2.0 * extruded.abs()) / self.divisor + value.abs() * 13.0;
        // 8
        for e in 0..2 {
            let cap = self.caps[e];
            if cap <= 0.0 {
                continue;
            }
            let height = if e == 0 { -q.z } else { q.z - self.length };
            let edge = row_radius(
                &self.rows[if e == 0 { 0 } else { self.rows.len() - 1 }],
                c,
                s,
            );
            let dome =
                (((rho / edge).hypot(height / cap) - 1.0) / self.dome_divisors[e]).max(-height);
            error = error.max(
                (from_axis + rho / edge * (row + swing) + rho).hypot(end + height.abs())
                    + 3.0 * rho.hypot(height)
                    + dome.abs() * (e_dome + 1.0),
            );
            value = value.min(dome);
        }
        // 9
        let coordinates = self.origin.length() + q.length();
        let far = (coordinates * (frame + tangent + 8.0) + point + 25.0 * big) * U;
        // The largest radius is at least the largest mean radius
        let join = self.rows.iter().map(|row| row[0]).fold(0.0, f64::max) / 80.0;
        let argument = far + error * U;
        Own {
            value,
            allowed: error * U + argument * argument / (2.0 * join),
            far,
        }
    }

    /// The surface at the angle `theta`: `t` in `[0, 1]` the start's closure from its middle to its rim,
    /// `[1, 2]` along the axis, `[2, 3]` the end's closure from its rim to its middle
    fn surface(&self, theta: f64, t: f64) -> DVec3 {
        let (s, c) = theta.sin_cos();
        let (rho, z) = if (1.0..=2.0).contains(&t) {
            let y = (t - 1.0) * self.length;
            (self.radius(y, c, s), y)
        } else {
            let (e, out, inner) = if t < 1.0 {
                (0, -1.0, t)
            } else {
                (1, 1.0, 3.0 - t)
            };
            let edge = row_radius(&self.rows[e * (self.rows.len() - 1)], c, s);
            let (share, lift) = if self.caps[e] > 0.0 {
                (inner * TAU / 4.0).sin_cos()
            } else {
                (inner, 0.0)
            };
            (
                share * edge,
                e as f64 * self.length + out * lift * self.caps[e],
            )
        };
        DVec3::new(rho * c, rho * s, z)
    }

    /// The nearest surface point found and its distance: a grid, then steps halved down to 1e-6. What it
    /// finds is a surface point, so the true distance is never larger
    fn nearest(&self, q: DVec3) -> (f64, DVec3) {
        let off = |a: DVec2| (self.surface(a.x, a.y) - q).length();
        let mut best = (f64::INFINITY, DVec2::ZERO);
        for i in 0..36 {
            for j in 0..=60 {
                let a = DVec2::new(f64::from(i) * TAU / 36.0, f64::from(j) / 20.0);
                let d = off(a);
                if d < best.0 {
                    best = (d, a);
                }
            }
        }
        let mut step = DVec2::new(TAU / 72.0, 1.0 / 40.0);
        for _ in 0..400 {
            let from = best;
            for (x, y) in [
                (1.0, 0.0),
                (-1.0, 0.0),
                (0.0, 1.0),
                (0.0, -1.0),
                (1.0, 1.0),
                (1.0, -1.0),
                (-1.0, 1.0),
                (-1.0, -1.0),
            ] {
                let mut a = from.1 + step * DVec2::new(x, y);
                a.y = a.y.clamp(0.0, 3.0);
                let d = off(a);
                if d < best.0 {
                    best = (d, a);
                }
            }
            if best.0 >= from.0 {
                step *= 0.5;
                if step.y < 1e-6 {
                    break;
                }
            }
        }
        (best.0, self.surface(best.1.x, best.1.y))
    }

    /// Whether a surface point at the place's own angle is within `limit`: then the distance is too
    fn within(&self, q: DVec3, limit: f64) -> bool {
        let theta = q.y.atan2(q.x);
        (0..=96).any(|j| (self.surface(theta, f64::from(j) / 32.0) - q).length() <= limit)
    }
}

fn random(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 24) as f64 / (1u64 << 40) as f64
    }
}

/// A place in the box around the loft, `margin` wider than its surface
fn somewhere(closed: &Closed<'_>, margin: f64, next: &mut impl FnMut() -> f64) -> DVec3 {
    let side = closed.largest + margin;
    let (low, high) = (
        -closed.caps[0] - margin,
        closed.length + closed.caps[1] + margin,
    );
    DVec3::new(
        side * (2.0 * next() - 1.0),
        side * (2.0 * next() - 1.0),
        low + (high - low) * next(),
    )
}

/// Compared points, and the worst of them by its share of the tolerance
#[derive(Default)]
struct Tally {
    compared: usize,
    wrong: usize,
    share: f64,
    off: f64,
    allowed: f64,
    at: Vec3,
}

impl Tally {
    /// `off`: how far the value is outside what is expected. NaN counts as wrong
    fn add(&mut self, off: f64, allowed: f64, at: Vec3) {
        self.compared += 1;
        let share = if off.is_nan() {
            f64::INFINITY
        } else {
            off / allowed
        };
        self.wrong += usize::from(share > 1.0);
        if share > self.share {
            (self.share, self.off, self.allowed, self.at) = (share, off, allowed, at);
        }
    }

    fn line(&self, what: &str) -> String {
        format!(
            "{what}: {} of {} points wrong, worst {:.3e} of {:.3e} allowed at {:.3}",
            self.wrong, self.compared, self.off, self.allowed, self.at
        )
    }
}

#[test]
fn the_own_field_stands_within_the_distance_asked_for() {
    const EACH: usize = 1_250;
    let near = f64::from(NEAR);
    let mut wrong = Vec::new();
    let mut compared = 0;
    for (shape, seed) in Shape::all().iter().zip(1..) {
        let (closed, node, mut next) = (Closed::new(shape), shape.node(), random(seed));
        let mut tally = Tally::default();
        for _ in 0..40 * EACH {
            if tally.compared == EACH {
                break;
            }
            let p = closed.world(somewhere(&closed, near, &mut next));
            // The place the loft is asked at, after its rounding to f32
            let q = closed.local(p);
            let own = closed.own(q);
            if own.value > 0.0 && closed.within(q, near) {
                let off = (f64::from(eval(&node, p)) - own.value).abs();
                tally.add(off, own.allowed, p);
            }
        }
        let line = tally.line(&shape.name);
        println!("within: {line}");
        compared += tally.compared;
        if tally.wrong > 0 || tally.compared < EACH {
            wrong.push(line);
        }
    }
    assert!(compared >= 10_000, "only {compared} points were compared");
    assert!(
        wrong.is_empty(),
        "the loft's value is not its own field within {NEAR}: {}",
        wrong.join("; ")
    );
}

#[test]
fn the_own_field_stands_up_to_that_distance_and_is_a_bound_beyond() {
    const EACH: usize = 200;
    let near = f64::from(NEAR);
    let mut wrong = Vec::new();
    let (mut before, mut beyond) = (0, 0);
    for (shape, seed) in Shape::all().iter().zip(101..) {
        let (closed, node, mut next) = (Closed::new(shape), shape.node(), random(seed));
        let (mut last, mut after) = (Tally::default(), Tally::default());
        for _ in 0..10 * EACH {
            if last.compared >= EACH && after.compared >= EACH {
                break;
            }
            // From a place farther out back toward its nearest surface point: that point stays the
            // nearest one on the whole way
            let start = somewhere(&closed, 1.5 * near, &mut next);
            let (reach, foot) = closed.nearest(start);
            if closed.own(start).value <= 0.0 || reach <= 1.02 * near {
                continue;
            }
            let way = (start - foot) / reach;
            let share = 0.02 * next();
            for distance in [near * (1.0 - share), near * (1.0 + share)] {
                let p = closed.world(foot + distance * way);
                let q = closed.local(p);
                let own = closed.own(q);
                let (d, _) = closed.nearest(q);
                let value = f64::from(eval(&node, p));
                if d >= 0.98 * near && d <= near {
                    last.add((value - own.value).abs(), own.allowed, p);
                } else if d > near && d <= 1.02 * near {
                    let (below, above) = (own.value - value, value - d - own.far);
                    // A NaN would vanish in the larger of the two
                    let off = if value.is_nan() {
                        value
                    } else {
                        below.max(above)
                    };
                    after.add(off, own.allowed, p);
                }
            }
        }
        for (what, tally) in [("up to it", &last), ("beyond it", &after)] {
            let line = tally.line(&format!("{}, {what}", shape.name));
            println!("{line}");
            if tally.wrong > 0 || tally.compared < EACH {
                wrong.push(line);
            }
        }
        before += last.compared;
        beyond += after.compared;
    }
    assert!(
        before >= 1_600 && beyond >= 1_600,
        "only {before} and {beyond} points were compared"
    );
    assert!(
        wrong.is_empty(),
        "at the distance {NEAR} the loft's value leaves its own field too early, or passes the \
         distance: {}",
        wrong.join("; ")
    );
}
