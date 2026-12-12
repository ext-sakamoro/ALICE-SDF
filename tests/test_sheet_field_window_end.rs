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
//! it). The reference is the march's own `g` at its own last sample: on the CPU `eval` at `origin + dir * tmax`
//! (the march's point and arithmetic: `t` is `tmax` itself and Rust does not contract `origin + dir * t`), on the GPU
//! the shader's readback (`MarchStats::ray_end_g`) for a miss, so an FMA or ordering difference in the shader
//! cannot flip the expectation. The mesh truth caster of the gates counts hits in the open window `(0, tmax)`: a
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
use alice_sdf::sheet_field::{decided_steps, MarchResult, RootMode, SheetField, ValidRule};
use glam::Vec3;

/// How far the march's hit may lie from the field's zero `t0`. Derivation (the terms add):
/// - the march bisects the step whose ends change sign 30 times; that step is at most the free-ball step, below
///   0.6 here (the farthest start), so 0.6 / 2^30 = 5.6e-10;
/// - the f32 position `origin + dir * t` near t <= 0.6 rounds by at most 2^-24 * 1.6 (|origin| + t) = 9.5e-8 in
///   position, so the same `g` is read up to that far along the ray from where t says;
/// - `g` itself is the dequantised trilinear in f32: a few ulp of values below 1 (1e-6), over the slope of `g`
///   along the ray, at least cos 75 deg * 0.5 (the smallest level step over 0.25) = 0.13: 7.7e-6;
/// - `t0` is bisected 60 times on a bracket of 0.04 (3.5e-20) and rounded to f32 (3.6e-8).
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
        let m = 0.5 * (lo + hi);
        if neg(m) == na {
            lo = m;
        } else {
            hi = m;
        }
    }
    (0.5 * (lo + hi)) as f32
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
                let (sn, cs) = deg.to_radians().sin_cos();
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

fn label(from_positive: bool, plus: bool) -> (&'static str, &'static str) {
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

#[test]
fn a_window_ending_on_the_zero_follows_the_window_convention_on_the_cpu() {
    let rs = rays();
    let mut n = 0usize;
    let mut hits = 0usize;
    for m in MARCHES {
        let f = field_for(m);
        for r in &rs {
            let g_end = f.eval(r.o + r.d * r.t0).1;
            assert!(
                g_end.is_finite(),
                "{r:?}: the window's end is outside the field"
            );
            let got = run(&f, m, r, r.t0);
            let hit = matches!(got, MarchResult::Hit(_));
            assert_eq!(
                hit,
                exact_end_hits(r.from_positive, g_end),
                "{m:?} {r:?}: g at tmax {g_end:e}, got {got:?}"
            );
            hits += usize::from(hit);
            n += 1;
        }
    }
    eprintln!("window end (cpu, tmax on the zero): {n} cases, {hits} hits");
    assert_eq!(n, MARCHES.len() * rs.len(), "0 cases compared");
}

#[cfg(feature = "gpu")]
mod gpu {
    use super::*;
    use alice_sdf::sheet_field::gpu::GpuSheetField;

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

    /// `tmax = t0` on the shader: a miss is checked against the shader's own `g` read back at its last sample. A hit
    /// needs no readback: with the zero at `tmax`, the only sign change the shader can bisect is between its last
    /// full step and the sample at `tmax`, so a hit means that sample had the far sign, as the convention requires
    /// (the hit is still checked to lie at the zero).
    #[test]
    fn a_window_ending_on_the_zero_follows_the_window_convention_on_the_gpu() {
        let f = plane(RootMode::CellWalk);
        let Some(g) = gpu(&f) else { return };
        let rs = rays();
        let mut n = 0usize;
        let mut hits = 0usize;
        for r in &rs {
            let got = g.march_batch_decided(&[r.o], r.d, r.t0).expect("march");
            let stats = g.last_march_stats();
            match got[0] {
                MarchResult::Hit(h) => {
                    assert!(
                        (h.t - r.t0).abs() <= TOL_T,
                        "{r:?}: hit at {} away from the zero",
                        h.t
                    );
                    hits += 1;
                }
                MarchResult::Miss => {
                    let g_end = stats.ray_end_g[0];
                    assert!(g_end.is_finite(), "{r:?}: no g read back for the miss");
                    assert!(
                        !exact_end_hits(r.from_positive, g_end),
                        "{r:?}: miss, but the shader's g at tmax {g_end:e} makes it a hit"
                    );
                }
                ref other => panic!("{r:?}: {other:?}"),
            }
            n += 1;
        }
        eprintln!("window end (gpu, tmax on the zero): {n} cases, {hits} hits");
        assert_eq!(n, rs.len(), "0 cases compared");
    }
}
