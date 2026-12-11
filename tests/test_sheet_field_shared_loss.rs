//! The shared sheet-field device after a loss: a field on the process's shared device whose read goes over its wait
//! bound abandons that device. The next shared field must not be handed the abandoned device. It is either built on a
//! fresh device (not abandoned, and its march works) or refused, and a refusal names the first field that lost a
//! device (this test's thread).
//!
//! This test has a test binary (a process) of its own: abandoning the shared device on purpose would reach every
//! other GPU test of a shared binary.
#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::cast_precision_loss)]

use alice_sdf::compiled::GpuError;
use alice_sdf::sheet_field::build::{level_from_fn, sheet};
use alice_sdf::sheet_field::gpu::GpuSheetField;
use alice_sdf::sheet_field::{MarchResult, Sheet, SheetField, ValidRule};
use glam::Vec3;
use std::time::Duration;

fn square(z: f32, half: f32) -> Sheet {
    let lo = Vec3::new(-8.0 + 0.013, -8.0 + 0.021, z - 1.0 + 0.007);
    let lv = level_from_fn(
        lo,
        0.25,
        [8, 8, 1],
        |_c, _e| true,
        |p| {
            let (dx, dy) = (p.x.abs() - half, p.y.abs() - half);
            vec![
                p.z - z,
                Vec3::new(dx.max(0.0), dy.max(0.0), 0.0).length() + dx.max(dy).min(0.0),
            ]
        },
    )
    .unwrap();
    sheet(vec![lv]).unwrap()
}

/// 100 flat squares 0.01 apart, every box overlapping: the deepest live list the tests build
fn deep() -> SheetField {
    SheetField::new(
        (0..100).map(|k| square(0.01 * k as f32, 5.0)).collect(),
        ValidRule::CellV1,
    )
}

fn origins(n: usize) -> Vec<Vec3> {
    (0..n)
        .map(|i| {
            let (a, b) = (
                (i % 211) as f32 / 211.0,
                (i / 211) as f32 / (n / 211 + 1) as f32,
            );
            Vec3::new(-6.0 + 12.0 * a, -6.0 + 12.0 * b, 5.0)
        })
        .collect()
}

#[test]
fn the_next_shared_field_after_a_loss_is_not_handed_the_abandoned_device() {
    let f = deep();
    let g = match GpuSheetField::new(&f) {
        Ok(g) => g,
        Err(e) => {
            assert!(
                std::env::var("ALICE_SDF_REQUIRE_GPU").is_err(),
                "ALICE_SDF_REQUIRE_GPU set but no GPU: {e}"
            );
            eprintln!("gpu-test: skipped (no GPU: {e})");
            return;
        }
    };
    g.set_dispatch_wait(Duration::ZERO);
    let os = origins(20_000);
    assert!(
        matches!(
            g.march_batch_decided(&os, -Vec3::Z, 10.0),
            Err(GpuError::DispatchDidNotFinish { .. })
        ),
        "a zero wait did not abandon the shared device"
    );
    assert!(
        g.device_abandoned(),
        "the shared device is not marked abandoned"
    );
    let me = std::thread::current().name().unwrap_or("").to_string();
    match GpuSheetField::new(&f) {
        Ok(h) => {
            assert!(
                !h.device_abandoned(),
                "the next shared field was handed the abandoned device"
            );
            let r = h.march_batch_decided(&os[..2_000], -Vec3::Z, 10.0).unwrap();
            assert!(
                r.iter().any(|m| matches!(m, MarchResult::Hit(_))),
                "the fresh device's march found no hit"
            );
        }
        Err(e) => {
            let m = e.to_string();
            assert!(
                m.contains("first lost by") && m.contains(&me),
                "a refusal after the loss does not name the first field that lost a device ({me}): {m}"
            );
        }
    }
}
