//! The upload decides admission by the speed table: `GpuSheetField::new` returns what `admitted_row` decides for
//! this machine's adapter (refused with the same error kind, or admitted). Own test binary: it reads the process's
//! table, so no other test may set `ALICE_SDF_ADAPTER_SPEEDS` beside it.
//!
//! The expected outcome comes from the table and the adapter's identity, not from the upload: an adapter with no row
//! (any GPU the crate's table does not name) expects `AdapterSpeedUnknown`; a lower-bound row (the CI's lavapipe)
//! expects `DeviceTooSlow`; a measured row under the budget expects an upload. An upload that skipped the decision
//! would succeed on the first two.
#![cfg(feature = "gpu")]

use alice_sdf::compiled::GpuError;
use alice_sdf::gpu_context::GpuContext;
use alice_sdf::sheet_field::build::{level_from_fn, sheet};
use alice_sdf::sheet_field::gpu::{admitted_row, adapter_speeds, GpuSheetField, DISPATCH_WAIT};
use alice_sdf::sheet_field::{SheetField, ValidRule};
use glam::Vec3;

fn plane() -> SheetField {
    let lv = level_from_fn(
        Vec3::new(-2.0 + 0.013, -2.0 + 0.021, -1.0 + 0.007),
        0.25,
        [2, 2, 1],
        |_c, _e| true,
        |p| vec![p.z, -10.0],
    )
    .unwrap();
    SheetField::new(vec![sheet(vec![lv]).unwrap()], ValidRule::CellV1)
}

#[test]
fn the_upload_returns_the_table_decision_for_this_adapter() {
    let ctx = match GpuContext::request_with_adapter_storage_limits("admission wiring") {
        Ok(c) => c,
        Err(e) => {
            assert!(
                std::env::var("ALICE_SDF_REQUIRE_GPU").is_err(),
                "ALICE_SDF_REQUIRE_GPU set but no GPU: {e}"
            );
            eprintln!("gpu-test: skipped (no GPU: {e})");
            return;
        }
    };
    let rows = adapter_speeds().expect("the speed tables parse");
    let want = admitted_row(&rows, ctx.adapter_info(), DISPATCH_WAIT).map(|_| ());
    let got = GpuSheetField::new(&plane()).map(|_| ());
    eprintln!("admission wiring: table says {want:?}, upload gave {got:?}");
    match (&want, &got) {
        (Ok(()), Ok(())) => {}
        (Err(GpuError::AdapterSpeedUnknown { .. }), Err(GpuError::AdapterSpeedUnknown { .. })) => {}
        (Err(GpuError::DeviceTooSlow { .. }), Err(GpuError::DeviceTooSlow { .. })) => {}
        _ => panic!("the upload's admission differs from the table's: table {want:?}, upload {got:?}"),
    }
}
