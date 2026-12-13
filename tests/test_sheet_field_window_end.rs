//! The march samples the end of its window: a crossing in the last step, between the last full step and `tmax`, is
//! found (CPU `SheetField` marches and, with the `gpu` feature, the WGSL march through the production dispatch).
//!
//! Field: one sheet built from `s = z`. A ray starts at height `D` on either side of the plane z = 0, at an angle
//! `theta` off the plane's normal (0, 30 and 75 degrees), and marches toward it. The march is judged against the
//! field, not against the geometry: the stored field puts its zero up to one half quantisation level off z = 0
//! (`tests/test_sheet_field_quantise_zero.rs`, a defect of the field judged there), so the crossing `t0` is the zero
//! of the field's own `g` along the ray, found by bisecting the sign of `eval` in f64 (eval only, no march code). The
//! geometry gives only the bracket (`D / cos(theta)` within 0.02) and the side. Expected values:
//! - `tmax = t0 + delta`, `delta` in (0, MIN_STEP): the crossing is inside the window: a hit at `t0` (within `TOL_T`);
//! - `tmax = t0 - delta`: the crossing is beyond the window: a miss.
//!
//! Window convention (a window that ends exactly on a zero, `tmax = t0`). The march reads `g = 0` as non-negative
//! (`(g < 0) != (g_prev < 0)`), and at `tmax` there is no further step to find a zero the last sample landed on. So
//! the window is `[0, tmax)` for a ray coming from `g > 0` and `[0, tmax]` for a ray coming from `g < 0`: from
//! `g > 0` the ray hits only when the sample at `tmax` has `g < 0`, from `g < 0` when it has `g >= 0`. This is a
//! convention of the window's end, not the mid-ray rule (mid-ray, a sample on a zero is followed by a step that finds
//! it). With `tmax` on the field's own zero every such case lies inside the rounding band of `g` (`B` below), so
//! the convention is judged on the march's own decision data, never skipped:
//! - CPU: the march samples at `point_at(o, d, t)`, and `eval(point_at(o, d, t))` reads the same `g` there bit for
//!   bit (asserted). The march reports which rule decided (`march_decision`): an end-sign change, a root inside a
//!   floor step (CellWalk's walk or a FixedFloor sub-sample, which may sit an ulp before `tmax` with no end-sign
//!   change), or no crossing. The outcome must be that rule applied to those values.
//! - GPU: WGSL may contract to FMA and does not fix the operation order, so the shader's own `g` at its last sample
//!   (`MarchStats::ray_end_g`) and the rule it reports (`MarchStats::ray_decided_by`) are the judge, the same rule
//!   as on the CPU; a miss's `g` must also lie within `B` of the CPU's `eval` there.
//!
//! `B`, the f32 disagreement of two evaluations of `g` at the same `t`: `|grad g|` (1 for this field: `s = z`
//! quantised with scale = range / 255 reads back with slope 1 within 1e-6) x the position error of
//! `o + d t` with or without FMA, 2 ulp of `max(|o|, |t d|)` per component (x sqrt 3 for the three), plus the
//! dequantised trilinear's rounding: values below 1.1 through 7 lerps and one multiply-add, 8 ulp of 1.1
//! (1.0e-6). Here `max(|o|, |t d|) <= 1.37` (ulp 1.19e-7), so `B <= 4.2e-7 + 1.0e-6`; computed per ray.
//! The mesh truth caster of the gates counts hits in the open window `(0, tmax)`: a
//! zero exactly at `tmax` approached from `g < 0` is a field hit and a truth miss, judged by `accepts_within`.
//!
//! Marches: the default root mode (CellWalk) and FixedFloor on the BVH march, and the linear march (`march_linear`,
//! no BVH), each with the decided step budget. Vacuity, per group (march x side x sign of delta): for `+delta` the
//! count of hits whose crossing was in the cut last step (the last recorded step's unclamped end passes `tmax`); for
//! `-delta` the count of misses whose cut step's unclamped end would have passed the crossing (a march without the
//! clamp samples beyond `tmax` there and reports a hit outside the window). Each count must be > 0. Those counts come
//! from the march's step records and are coverage only; correctness is the geometry and the `g` reference.
//! Teeth: a march that stops at `tmax` without sampling there misses the `+delta` cut cases; a march that samples
//! past `tmax` hits the `-delta` cut cases.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use alice_sdf::sheet_field::build::{level_from_fn, sheet};
use alice_sdf::sheet_field::{
    decided_steps, point_at, DecidedBy, MarchResult, RootMode, SheetField, ValidRule,
    FLOOR_SUBSAMPLES,
};
use glam::Vec3;

/// How far the march's hit may lie from the field's zero `t0`. Derivation (the terms add):
/// - the march bisects the step whose ends change sign 30 times; that step is at most the free-ball step, below
///   0.6 here (the farthest start), so 0.6 / 2^30 = 5.6e-10;
/// - the f32 position `origin + dir * t` near t <= 0.6 rounds by at most 2^-24 * 1.6 (|origin| + t) = 9.5e-8 in
///   position, so the same `g` is read up to that far along the ray from where t says;
/// - `g` itself is the dequantised trilinear in f32: a few ulp of values below 1 (1e-6), over the slope of `g`
///   along the ray, at least cos 75 deg * 0.5 (the smallest level step over 0.25) = 0.13: 7.7e-6;
/// - `t0` is bisected 60 times on a bracket of 0.04 (3.5e-20) and rounded to f32 (3.6e-8).
///
/// Sum below 1e-5; the tolerance is 10x that, and still 38x below the quantisation offset (3.8e-3) it must not hide.
const TOL_T: f32 = 1e-4;
/// The angles off the plane's normal (degrees).
const ANGLES: [f32; 3] = [0.0, 30.0, 75.0];
/// Window ends inside the last step: every delta is below `MIN_STEP` (0.01).
const DELTAS: [f32; 4] = [0.0005, 0.002, 0.005, 0.009];

fn plane(mode: RootMode) -> SheetField {
    let lv = level_from_fn(
        Vec3::new(-2.0 + 0.013, -2.0 + 0.021, -1.0 + 0.007),
        0.25,
        [2, 2, 1],
        |_c, _e| true,
        |p| vec![p.z, -10.0],
    )
    .unwrap();
    let mut f = SheetField::new(vec![sheet(vec![lv]).unwrap()], ValidRule::CellV1);
    f.set_root_mode(mode);
    f
}

/// The marches under test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum March {
    CellWalk,
    FixedFloor,
    Linear,
}
const MARCHES: [March; 3] = [March::CellWalk, March::FixedFloor, March::Linear];

fn field_for(m: March) -> SheetField {
    plane(if m == March::FixedFloor {
        RootMode::FixedFloor
    } else {
        RootMode::CellWalk
    })
}

/// One ray: origin, unit direction, the crossing's `t0`, and which side it comes from.
#[derive(Clone, Copy, Debug)]
struct Ray {
    o: Vec3,
    d: Vec3,
    t0: f32,
    from_positive: bool,
}

/// The zero of `g` along the ray, by bisecting the sign of `eval`'s `g` in f64 over `[a, b]` (the field's own zero).
/// The bracket must hold exactly one sign change: its ends differ in sign, and a scan at steps of at most 1e-4 finds
/// exactly one change (else the case fails, it is not skipped).
fn field_zero(f: &SheetField, o: Vec3, d: Vec3, a: f64, b: f64) -> f32 {
    let neg = |t: f64| f.eval(o + d * t as f32).1 < 0.0;
    let (mut lo, mut hi) = (a, b);
    let na = neg(lo);
    assert_ne!(
        na,
        neg(hi),
        "no sign change of g along {o} + t {d} in [{a}, {b}]"
    );
    let k = ((b - a) / 1e-4).ceil() as usize;
    let changes = (0..k)
        .filter(|&i| {
            neg(a + (b - a) * i as f64 / k as f64) != neg(a + (b - a) * (i + 1) as f64 / k as f64)
        })
        .count();
    assert_eq!(
        changes,
        1,
        "{changes} sign changes of g along {o} + t {d} in [{a}, {b}] (scan step {:e})",
        (b - a) / k as f64
    );
    for _ in 0..60 {
        let m = lo.midpoint(hi);
        if neg(m) == na {
            lo = m;
        } else {
            hi = m;
        }
    }
    lo.midpoint(hi) as f32
}

/// Rays at 40 heights x 3 start points x 3 angles x 2 sides, each with `t0` = the field's zero along it; every ray
/// stays inside the field's box up to `t0 + 0.01` (x travels at most 0.56 tan 75 deg = 2.09 from x <= -0.47, so x
/// stays below 1.62 against the box's 2.013).
fn rays() -> Vec<Ray> {
    let f = plane(RootMode::CellWalk);
    let mut v = Vec::new();
    for i in 0..40 {
        let dist = 0.02 + 0.0137 * i as f32;
        for (k, x) in [(0, -0.89f32), (1, -1.37), (2, -0.47)] {
            for deg in ANGLES {
                let (sn, cs) = alice_det_math::sin_cos(deg.to_radians());
                for from_positive in [true, false] {
                    let (z, dz) = if from_positive {
                        (dist, -cs)
                    } else {
                        (-dist, cs)
                    };
                    let o = Vec3::new(x, 0.07 * k as f32, z);
                    let d = Vec3::new(sn, 0.0, dz).normalize();
                    let geo = f64::from(dist / cs);
                    let t0 = field_zero(&f, o, d, (geo - 0.02).max(0.0), geo + 0.02);
                    v.push(Ray {
                        o,
                        d,
                        t0,
                        from_positive,
                    });
                }
            }
        }
    }
    v
}

fn run(f: &SheetField, m: March, r: &Ray, tmax: f32) -> MarchResult {
    match m {
        March::Linear => f.march_linear(r.o, r.d, tmax, decided_steps(tmax).unwrap()),
        _ => f.march_decided(r.o, r.d, tmax).unwrap(),
    }
}

fn check(want: Option<f32>, got: &MarchResult) -> bool {
    match (want, got) {
        (Some(t0), MarchResult::Hit(h)) => (h.t - t0).abs() <= TOL_T,
        (None, MarchResult::Miss) => true,
        _ => false,
    }
}

/// Whether the case is decided by the cut last step (see the module doc), from the BVH march's step records in the
/// field's root mode (the linear march takes the same steps: it equals the BVH march).
fn cut_case(f: &SheetField, r: &Ray, tmax: f32, plus: bool) -> bool {
    let (m, rec) = f.march_profile(r.o, r.d, tmax).unwrap();
    if plus {
        matches!(m, MarchResult::Hit(_)) && rec.last().is_some_and(|s| s.t + s.step > tmax)
    } else {
        // the last record is the sample at tmax; the one before it took the cut step
        matches!(m, MarchResult::Miss)
            && rec.len() >= 2
            && rec[rec.len() - 1].t == tmax
            && rec[rec.len() - 2].t + rec[rec.len() - 2].step > r.t0
    }
}

const fn label(from_positive: bool, plus: bool) -> (&'static str, &'static str) {
    (
        if from_positive { "g>0" } else { "g<0" },
        if plus { "+delta" } else { "-delta" },
    )
}

#[test]
fn a_crossing_in_the_last_step_is_found_and_one_beyond_is_not_on_the_cpu() {
    let rs = rays();
    let mut bad = Vec::new();
    let mut unexercised = Vec::new();
    let mut n = 0usize;
    for m in MARCHES {
        let f = field_for(m);
        for from_positive in [true, false] {
            for plus in [true, false] {
                let mut cut = 0usize;
                for r in rs.iter().filter(|r| r.from_positive == from_positive) {
                    for delta in DELTAS {
                        let (tmax, want) = if plus {
                            (r.t0 + delta, Some(r.t0))
                        } else {
                            (r.t0 - delta, None)
                        };
                        let got = run(&f, m, r, tmax);
                        n += 1;
                        if !check(want, &got) {
                            bad.push(format!(
                                "{m:?} {r:?} tmax {tmax}: want {want:?}, got {got:?}"
                            ));
                        }
                        if cut_case(&f, r, tmax, plus) {
                            cut += 1;
                        }
                    }
                }
                let (side, sign) = label(from_positive, plus);
                eprintln!("window end (cpu): {m:?} {side} {sign}: {cut} cases decided by the cut last step");
                if cut == 0 {
                    unexercised.push(format!("{m:?} {side} {sign}"));
                }
            }
        }
    }
    assert!(n > 0, "0 cases compared");
    eprintln!("window end (cpu): {n} cases, {} wrong", bad.len());
    // wrong cases first (a mutant's red count), then coverage
    assert!(
        bad.is_empty(),
        "{} of {n} cases wrong:\n{}",
        bad.len(),
        bad.join("\n")
    );
    assert!(
        unexercised.is_empty(),
        "no case decided by the cut last step (not exercised): {unexercised:?}"
    );
}

/// `tmax = t0` exactly: whether the convention makes it a hit, from the sign of the march's own `g` at its last sample.
fn exact_end_hits(from_positive: bool, g_end: f32) -> bool {
    if from_positive {
        g_end < 0.0
    } else {
        g_end >= 0.0
    }
}

/// The rule [`RootMode::FixedFloor`] decides a hit by, recomputed from `eval` alone (the march's own label and
/// counters are not read): on a floor step from `t_prev` to `t_last` the march reads `FLOOR_SUBSAMPLES` evenly spaced
/// sub-samples (the same f32 formula, the last at `t_last`) and takes the first whose sign (g = 0 reads non-negative)
/// differs from the one before; that first change at the last sub-sample is the end sign, earlier a root inside the
/// step. Off a floor step the step's own ends decide (the end sign). `None`: no sub-sample changes sign, so no
/// FixedFloor hit can come from this step. The second value is the deciding sub-sample's index (1..=n; n off a floor
/// step).
fn fixed_floor_rule(
    f: &SheetField,
    r: &Ray,
    t_prev: f32,
    t_last: f32,
    floor: bool,
) -> Option<(DecidedBy, u32)> {
    let g = |t: f32| f.eval(point_at(r.o, r.d, t)).1;
    let n = FLOOR_SUBSAMPLES;
    if !floor {
        return ((g(t_last) < 0.0) != (g(t_prev) < 0.0)).then_some((DecidedBy::EndSign, n));
    }
    let mut gq = g(t_prev);
    for j in 1..=n {
        let tj = if j == n {
            t_last
        } else {
            t_prev + (t_last - t_prev) * j as f32 / n as f32
        };
        let gj = g(tj);
        if (gj < 0.0) != (gq < 0.0) {
            return Some((
                if j == n {
                    DecidedBy::EndSign
                } else {
                    DecidedBy::Root
                },
                j,
            ));
        }
        gq = gj;
    }
    None
}

/// The f32 disagreement bound `B` of two evaluations of `g` at `t` along the ray (module doc).
fn band(r: &Ray, t: f32) -> f32 {
    let ulp = |x: f32| f32::from_bits(x.abs().to_bits() + 1) - x.abs();
    let m = r.o.abs().max_element().max((r.d * t).abs().max_element());
    3f32.sqrt() * 2.0 * ulp(m) + 8.0 * ulp(1.1)
}

/// The window ends on the field's zero (`tmax = t0`). Each march's outcome must be the rule it reports applied to its
/// own last sample (module doc), its `g` bit for bit `eval`'s there, and for FixedFloor the reported rule itself is
/// recomputed from `eval` at the march's last step ([`fixed_floor_rule`]): a hit decided at the floor step's last
/// sub-sample is the end sign, an earlier one a root. Teeth: labelling every FixedFloor sub-sample hit a root, or
/// exchanging the two labels, fails the cases decided at the last sub-sample (at least one is required).
#[test]
fn a_window_ending_on_the_zero_follows_the_window_convention_on_the_cpu() {
    let rs = rays();
    let mut bad = Vec::new();
    let (mut n, mut in_band) = (0usize, 0usize);
    let (mut end_sign, mut root, mut miss) = (0usize, 0usize, 0usize);
    // FixedFloor hits by the recomputed rule: decided at the last sub-sample of a floor step, earlier in one, or off a
    // floor step
    let (mut ff_last, mut ff_inner, mut ff_off) = (0usize, 0usize, 0usize);
    for m in MARCHES {
        let f = field_for(m);
        for r in &rs {
            let tmax = r.t0;
            let (got, dec) = f.march_decision(
                r.o,
                r.d,
                tmax,
                decided_steps(tmax).unwrap(),
                m == March::Linear,
            );
            n += 1;
            let g_eval = f.eval(point_at(r.o, r.d, dec.t_last)).1;
            if f.eval(point_at(r.o, r.d, tmax)).1.abs() <= band(r, tmax) {
                in_band += 1;
            }
            let why = if dec.g_last.is_nan() || dec.g_last.to_bits() != g_eval.to_bits() {
                Some(format!(
                    "the march's g {:e} is not eval's {g_eval:e} at t {}",
                    dec.g_last, dec.t_last
                ))
            } else {
                match (&got, dec.by) {
                    (MarchResult::Hit(h), DecidedBy::Root) => {
                        root += 1;
                        (h.t > tmax || (h.t - r.t0).abs() > TOL_T)
                            .then(|| format!("root at {} beyond tmax or off the zero", h.t))
                    }
                    (MarchResult::Hit(h), DecidedBy::EndSign) => {
                        end_sign += 1;
                        if (h.t - r.t0).abs() > TOL_T {
                            Some(format!("hit at {} off the zero", h.t))
                        } else if !exact_end_hits(r.from_positive, dec.g_last) {
                            Some(format!(
                                "end-sign hit, but g at its last sample {:e} keeps the start's side",
                                dec.g_last
                            ))
                        } else {
                            None
                        }
                    }
                    (MarchResult::Miss, DecidedBy::NoCrossing) => {
                        miss += 1;
                        if dec.t_last != tmax {
                            Some(format!("miss whose last sample {} is not tmax", dec.t_last))
                        } else if exact_end_hits(r.from_positive, dec.g_last) {
                            Some(format!(
                                "miss, but g at tmax {:e} is on the far side",
                                dec.g_last
                            ))
                        } else {
                            None
                        }
                    }
                    (other, by) => Some(format!("{other:?} decided by {by:?}")),
                }
            };
            // the label itself: a FixedFloor hit must carry the rule recomputed from eval at the march's own step
            let why = why.or_else(|| {
                if m != March::FixedFloor || !matches!(got, MarchResult::Hit(_)) {
                    return None;
                }
                match fixed_floor_rule(&f, r, dec.t_prev, dec.t_last, dec.floor_step) {
                    None => Some(format!(
                        "FixedFloor hit from a step [{}, {}] (floor {}) with no sign change in its sub-samples",
                        dec.t_prev, dec.t_last, dec.floor_step
                    )),
                    Some((want, j)) => {
                        match (dec.floor_step, j == FLOOR_SUBSAMPLES) {
                            (false, _) => ff_off += 1,
                            (true, true) => ff_last += 1,
                            (true, false) => ff_inner += 1,
                        }
                        (want != dec.by).then(|| {
                            format!(
                                "FixedFloor hit labelled {:?}, the sub-samples say {want:?} (first change at {j} of \
                                 {FLOOR_SUBSAMPLES}, floor step {})",
                                dec.by, dec.floor_step
                            )
                        })
                    }
                }
            });
            if let Some(w) = why {
                bad.push(format!("{m:?} {r:?}: {w}"));
            }
        }
    }
    eprintln!(
        "window end (cpu, tmax on the zero): {n} cases, {in_band} with |g(tmax)| inside B; decided by end sign \
         {end_sign}, root {root}, no crossing {miss}; FixedFloor hits: at the last sub-sample of a floor step \
         {ff_last}, at an earlier one {ff_inner}, off a floor step {ff_off}; {} wrong",
        bad.len()
    );
    assert!(
        bad.is_empty(),
        "{} of {n} cases wrong:\n{}",
        bad.len(),
        bad.join("\n")
    );
    assert_eq!(n, MARCHES.len() * rs.len(), "0 cases compared");
    assert!(
        in_band > 0,
        "no case has tmax inside the rounding band: the convention was not exercised"
    );
    // the FixedFloor label has teeth only where a floor step's last sub-sample decides
    assert!(
        ff_last > 0,
        "no FixedFloor hit is decided at the last sub-sample of a floor step: its end-sign label is not exercised"
    );
}

#[cfg(feature = "gpu")]
mod gpu {
    use super::*;
    use alice_sdf::sheet_field::gpu::GpuSheetField;

    /// The largest |g_gpu - g_cpu| / B measured over the misses of the window that ends on the zero (A100, 0.056 at
    /// 791b825c), rounded up: a ratchet on the shader's value, lowered when a run measures less.
    const OBSERVED_OVER_B: f32 = 0.06;

    fn gpu(f: &SheetField) -> Option<GpuSheetField> {
        match GpuSheetField::new(f) {
            Ok(g) => {
                println!("gpu-test: ran window_end");
                Some(g)
            }
            Err(e) => {
                assert!(
                    std::env::var("ALICE_SDF_REQUIRE_GPU").is_err(),
                    "ALICE_SDF_REQUIRE_GPU set but no GPU: {e}"
                );
                eprintln!("gpu-test: skipped window_end (no GPU: {e})");
                None
            }
        }
    }

    /// The same cases on the WGSL march (CellWalk, the only mode it runs), through `march_batch_decided`.
    #[test]
    fn a_crossing_in_the_last_step_is_found_and_one_beyond_is_not_on_the_gpu() {
        let f = plane(RootMode::CellWalk);
        let Some(g) = gpu(&f) else { return };
        let rs = rays();
        let mut bad = Vec::new();
        let mut unexercised = Vec::new();
        let mut n = 0usize;
        for from_positive in [true, false] {
            for plus in [true, false] {
                let mut cut = 0usize;
                for r in rs.iter().filter(|r| r.from_positive == from_positive) {
                    for delta in DELTAS {
                        let (tmax, want) = if plus {
                            (r.t0 + delta, Some(r.t0))
                        } else {
                            (r.t0 - delta, None)
                        };
                        let got = g.march_batch_decided(&[r.o], r.d, tmax).expect("march");
                        n += 1;
                        if !check(want, &got[0]) {
                            bad.push(format!(
                                "{r:?} tmax {tmax}: want {want:?}, got {:?}",
                                got[0]
                            ));
                        }
                        if cut_case(&f, r, tmax, plus) {
                            cut += 1;
                        }
                    }
                }
                let (side, sign) = label(from_positive, plus);
                eprintln!(
                    "window end (gpu): {side} {sign}: {cut} cases decided by the cut last step"
                );
                if cut == 0 {
                    unexercised.push(format!("{side} {sign}"));
                }
            }
        }
        assert!(n > 0, "0 cases compared");
        eprintln!("window end (gpu): {n} cases, {} wrong", bad.len());
        assert!(
            bad.is_empty(),
            "{} of {n} cases wrong:\n{}",
            bad.len(),
            bad.join("\n")
        );
        assert!(
            unexercised.is_empty(),
            "no case decided by the cut last step (not exercised): {unexercised:?}"
        );
    }

    /// `tmax = t0` on the shader, judged on the shader's own decision data (`ray_end_g`, `ray_decided_by`) by the
    /// rule the CPU test applies: a hit by an end-sign change has its last sample's `g` on the far side, a hit by a
    /// root of the cell walk lies at the zero and not beyond `tmax`, a miss has no crossing and `g` at `tmax` on the
    /// start's side. A miss's `g` must also lie within `B` of the CPU's `eval` (module doc). `B` is derived and is never
    /// tightened by a fit: the largest |g_gpu - g_cpu| / B per start side is printed (the margin a mutant is read by),
    /// and the largest over all misses must not exceed [`OBSERVED_OVER_B`] (a ratchet: lowered when a run measures
    /// less, never raised without a reviewed derivation).
    #[test]
    fn a_window_ending_on_the_zero_follows_the_window_convention_on_the_gpu() {
        let f = plane(RootMode::CellWalk);
        let Some(g) = gpu(&f) else { return };
        let rs = rays();
        let mut bad = Vec::new();
        let (mut n, mut end_sign, mut root, mut misses) = (0usize, 0usize, 0usize, 0usize);
        // largest |g_gpu - g_cpu| / B over the misses, per start side (g>0, g<0)
        let mut worst = [0f32; 2];
        for r in &rs {
            let got = g.march_batch_decided(&[r.o], r.d, r.t0).expect("march");
            let stats = g.last_march_stats();
            let (g_gpu, by) = (stats.ray_end_g[0], stats.ray_decided_by[0]);
            n += 1;
            let why = if g_gpu.is_nan() {
                Some("no g read back".to_string())
            } else {
                match (&got[0], by) {
                    (MarchResult::Hit(h), Some(DecidedBy::EndSign)) => {
                        end_sign += 1;
                        if (h.t - r.t0).abs() > TOL_T {
                            Some(format!("hit at {} off the zero", h.t))
                        } else if !exact_end_hits(r.from_positive, g_gpu) {
                            Some(format!(
                                "end-sign hit, but the shader's g {g_gpu:e} keeps the start's side"
                            ))
                        } else {
                            None
                        }
                    }
                    (MarchResult::Hit(h), Some(DecidedBy::Root)) => {
                        root += 1;
                        (h.t > r.t0 || (h.t - r.t0).abs() > TOL_T)
                            .then(|| format!("root at {} beyond tmax or off the zero", h.t))
                    }
                    (MarchResult::Miss, Some(DecidedBy::NoCrossing)) => {
                        misses += 1;
                        let g_cpu = f.eval(point_at(r.o, r.d, r.t0)).1;
                        let b = band(r, r.t0);
                        let diff = (g_gpu - g_cpu).abs();
                        let w = &mut worst[usize::from(!r.from_positive)];
                        // (a NaN diff is a wrong case below; max leaves it out of the margin)
                        *w = w.max(diff / b);
                        // NaN (a shader g that is not a number) fails here too
                        if !diff.is_finite() || diff > b {
                            Some(format!(
                                "shader g {g_gpu:e} vs cpu eval {g_cpu:e}: {diff:e} beyond B {b:e}"
                            ))
                        } else if exact_end_hits(r.from_positive, g_gpu) {
                            Some(format!(
                                "miss, but the shader's g at tmax {g_gpu:e} is on the far side"
                            ))
                        } else {
                            None
                        }
                    }
                    (other, by) => Some(format!("{other:?} decided by {by:?}")),
                }
            };
            if let Some(w) = why {
                bad.push(format!("{r:?}: {w}"));
            }
        }
        eprintln!(
            "window end (gpu, tmax on the zero): {n} cases; decided by end sign {end_sign}, root {root}, no crossing \
             {misses}; {} wrong",
            bad.len()
        );
        // the margin line the mutant script reads (one value per start side, in units of B)
        eprintln!(
            "window end (gpu) margin |g_gpu - g_cpu| / B: g>0 {:.4} g<0 {:.4} (ratchet {OBSERVED_OVER_B})",
            worst[0], worst[1]
        );
        assert!(
            bad.is_empty(),
            "{} of {n} cases wrong:\n{}",
            bad.len(),
            bad.join("\n")
        );
        assert_eq!(n, rs.len(), "0 cases compared");
        assert!(misses > 0, "no miss: the shader's g was never compared");
        let largest = worst[0].max(worst[1]);
        assert!(
            largest <= OBSERVED_OVER_B,
            "largest |g_gpu - g_cpu| / B {largest} over the ratchet {OBSERVED_OVER_B}"
        );
    }
}
