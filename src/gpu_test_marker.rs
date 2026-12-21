//! Test support: the one producer of the `gpu-test:` lines that scripts/gpu_test_count.py counts
//!
//! A GPU test that finds no usable device returns early, and libtest reports it `ok` exactly like a test
//! that ran, so `ok` alone cannot tell a run from a skip. Every GPU test therefore says which it was, once,
//! as `gpu-test: ran <test>` or `gpu-test: skipped <test>: <reason>`, and the CI lanes count those lines
//! against the number each lane must run (run with `--nocapture`).
//!
//! This file is compiled into the library's unit tests (`#[cfg(all(test, feature = "gpu"))]` in src/lib.rs)
//! and into each integration test that has a GPU test (`#[path = "../src/gpu_test_marker.rs"] mod ...;`).
//! It is never part of the library's public API.
//!
//! The test's name is the name of the current thread, which libtest sets to the test's path (the unit test
//! `tests::unit_a`, the integration test `integ_a`) both with `--test-threads=1` and with several threads.
//! That is checked, not assumed: a thread without a name, or named `main`, is not a libtest test thread,
//! and the marker panics instead of printing a line without the test's name. The printed name puts the
//! test binary's crate name in front (`alice_sdf::tests::unit_a`, `test_x::integ_a`): integration test
//! files may hold tests of the same name, and one CI step may write several binaries into one log.
//!
//! One test says one thing. A second call in the same test: `ran` after `ran`, or `skipped` after `skipped`,
//! prints nothing more (a helper that makes two devices calls it twice, and the test is still counted once);
//! `skipped` after `ran`, or `ran` after `skipped`, panics, as the test cannot have done both.
//!
//! With `ALICE_SDF_REQUIRE_GPU` set (the GPU lanes of CI), a skip is a failure instead.
// Every item carries `#[cfg(test)]`: the file is compiled only into tests (the lib's `cfg(test)` module and the
// integration test binaries, which `cargo test` also builds with `cfg(test)`).
// ALLOW-DEAD: each test binary that includes this file calls only part of it (ran / skipped / opt-in)
#![allow(dead_code)]

use std::cell::Cell;

#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Said {
    Nothing,
    Ran,
    Skipped,
}

thread_local! {
    static SAID: Cell<Said> = const { Cell::new(Said::Nothing) };
}

/// The current libtest test's name (its path), from the thread libtest runs it on
#[cfg(test)]
pub fn test_name() -> String {
    let t = std::thread::current();
    match t.name() {
        // the test binary's crate name first: two integration test files may hold tests of
        // the same name, and one CI step may run several binaries into one log
        Some(n) if !n.is_empty() && n != "main" => format!("{}::{n}", env!("CARGO_CRATE_NAME")),
        other => panic!(
            "gpu-test marker called outside a libtest test thread (thread name {other:?}): \
             the marker needs the test's name"
        ),
    }
}

#[cfg(test)]
pub fn say(now: Said) -> Option<String> {
    let name = test_name();
    let before = SAID.with(Cell::get);
    match (before, now) {
        (Said::Nothing, _) => {
            SAID.with(|s| s.set(now));
            Some(name)
        }
        (a, b) if a == b => None,
        (a, b) => {
            panic!("gpu-test marker: {name} said {a:?} and then {b:?}; a test either runs or skips")
        }
    }
}

/// This test has a GPU and goes on to use it
#[cfg(test)]
pub fn ran() {
    if let Some(name) = say(Said::Ran) {
        println!("gpu-test: ran {name}");
    }
}

/// [`ran`] for a test on a sheet field's device, with the march speed the device was given at upload and where it
/// came from (the speed table, or measured at upload for an adapter with no row), so a timeout on a device that was
/// measured at upload can be read from the log
#[cfg(test)]
pub fn ran_with_speed(ns_per_tick: f64, source: &dyn std::fmt::Debug) {
    if let Some(name) = say(Said::Ran) {
        let source = format!("{source:?}").replace(['\n', '\r'], " ");
        println!("gpu-test: ran {name} speed {ns_per_tick:.4e} ns/tick from {source}");
    }
}

/// This test has no usable GPU (`reason`) and returns; a failure instead when `ALICE_SDF_REQUIRE_GPU` is set
#[cfg(test)]
pub fn skipped(reason: &str) {
    let name = test_name();
    assert!(
        std::env::var_os("ALICE_SDF_REQUIRE_GPU").is_none(),
        "ALICE_SDF_REQUIRE_GPU is set but {name} has no GPU: {reason}"
    );
    say_skipped(reason);
}

/// This test runs only when its opt-in variable is set, and it is not (`reason` names the variable): a skip that
/// does not depend on the device, so `ALICE_SDF_REQUIRE_GPU` does not turn it into a failure. It is still a
/// `skipped` line, which every lane counts against the skips it declares
#[cfg(test)]
pub fn skipped_not_opted_in(reason: &str) {
    say_skipped(&format!("opt-in: {reason}"));
}

fn say_skipped(reason: &str) {
    if let Some(name) = say(Said::Skipped) {
        // one line: a reason with a line break would put the rest outside the marker
        let reason = reason.replace(['\n', '\r'], " ");
        println!("gpu-test: skipped {name}: {reason}");
    }
}
