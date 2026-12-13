//! Build stamp for the Python binding: the git commit the extension was built from, and whether the tracked tree
//! differed from it. With the `python` feature the commit is required: a build outside a git checkout, or without a
//! `git` on PATH, fails here by name, and there is no fallback string. Without the feature nothing runs.
//!
//! Read in the binding as `ALICE_SDF_BUILD_COMMIT` (40 hex) and the cfg `alice_sdf_build_dirty` (set only when dirty), exposed as
//! `alice_sdf.build_commit()` / `alice_sdf.build_dirty()`. `dirty` is `git status --porcelain --untracked-files=no` being
//! non-empty when the build script ran: a tracked file differs from the commit (an untracked file reaches the build only
//! through a tracked one that names it, and a venv or build output inside the checkout is not a change) (run without the index lock, so it never rewrites the index and retriggers itself); the script reruns
//! when `src/`, `Cargo.toml`, `Cargo.lock`, this file, git's `HEAD` or its index change.
//! `git_stamp` is shared with `tests/test_build_stamp.rs` (included by path), which checks it on temporary repositories.

use std::path::Path;
use std::process::Command;

/// `(commit, dirty)` of the git checkout at `dir`, or an error naming what is missing.
pub fn git_stamp(dir: &Path) -> Result<(String, bool), String> {
    let run = |args: &[&str]| -> Result<String, String> {
        // safe.directory: the Linux wheels are built in a container whose user does not own the checkout, and git
        // refuses such a repository without it; this only reads the repository being built
        let out = Command::new("git")
            .arg("-c")
            .arg(format!("safe.directory={}", dir.display()))
            .args(args)
            .current_dir(dir)
            .output()
            .map_err(|e| format!("cannot run git {args:?} in {}: {e}", dir.display()))?;
        if !out.status.success() {
            return Err(format!(
                "git {args:?} in {} failed: {}",
                dir.display(),
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        String::from_utf8(out.stdout).map_err(|e| format!("git {args:?} printed non-UTF-8: {e}"))
    };
    let commit = run(&["rev-parse", "HEAD"])?.trim().to_string();
    if commit.len() != 40 || !commit.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "git rev-parse HEAD in {} gave {commit:?}, not a 40-hex commit",
            dir.display()
        ));
    }
    let dirty = !run(&[
        "--no-optional-locks",
        "status",
        "--porcelain",
        "--untracked-files=no",
    ])?
    .trim()
    .is_empty();
    Ok((commit, dirty))
}

/// Where git keeps `name` (`HEAD`, `index`) for the checkout at `dir`, so the stamp is rebuilt when it moves.
fn git_path(dir: &Path, name: &str) -> Result<std::path::PathBuf, String> {
    let out = Command::new("git")
        .arg("-c")
        .arg(format!("safe.directory={}", dir.display()))
        .args(["rev-parse", "--git-path", name])
        .current_dir(dir)
        .output()
        .map_err(|e| format!("cannot run git rev-parse --git-path {name}: {e}"))?;
    let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if !out.status.success() || p.is_empty() {
        return Err(format!(
            "git rev-parse --git-path {name} in {} gave nothing",
            dir.display()
        ));
    }
    Ok(dir.join(p))
}

// ALLOW-DEAD: tests/test_build_stamp.rs includes this file by path for git_stamp and never calls main
#[allow(dead_code)]
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-check-cfg=cfg(alice_sdf_build_dirty)");
    if std::env::var_os("CARGO_FEATURE_PYTHON").is_none() {
        return;
    }
    let dir = std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR");
    let dir = Path::new(&dir);
    let (commit, dirty) = match git_stamp(dir) {
        Ok(s) => s,
        Err(e) => panic!(
            "alice-sdf build stamp: the python feature records the git commit of the build and needs a git checkout \
             with git on PATH: {e}"
        ),
    };
    for p in ["src", "Cargo.toml", "Cargo.lock"] {
        println!("cargo:rerun-if-changed={p}");
    }
    for name in ["HEAD", "index"] {
        match git_path(dir, name) {
            Ok(p) => println!("cargo:rerun-if-changed={}", p.display()),
            Err(e) => panic!("alice-sdf build stamp: {e}"),
        }
    }
    println!("cargo:rustc-env=ALICE_SDF_BUILD_COMMIT={commit}");
    if dirty {
        println!("cargo:rustc-cfg=alice_sdf_build_dirty");
    }
}
