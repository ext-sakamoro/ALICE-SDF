//! The build stamp of the Python binding (build.rs `git_stamp`, included here by path so the test runs the shipped
//! function). Oracle: `git rev-parse HEAD` and `git status --porcelain` run by this test on temporary repositories,
//! not by the function under test.
//! - a clean repository: the stamp is its HEAD, not dirty; after a second commit the stamp follows the new HEAD
//!   (a constant or cached stamp fails here);
//! - a tracked file modified: dirty;
//! - a directory that is not a git checkout: an error naming git, no fallback value; a repository without a commit: an
//!   error naming `rev-parse HEAD` (git status alone would succeed there);
//! - an untracked file alone (a venv or build output inside the checkout): not dirty.
//!
//! The compiled value is checked in python/tests/smoke.py (`build_commit()` == `git rev-parse HEAD`): a test binary
//! with the `python` feature does not link (pyo3 `extension-module` leaves the interpreter symbols to the host).

#[allow(dead_code)]
#[path = "../build.rs"]
mod build_script;

use std::path::{Path, PathBuf};
use std::process::Command;

fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .args(args)
        .current_dir(dir)
        .output()
        .expect("git runs");
    assert!(
        out.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .expect("utf-8")
        .trim()
        .to_string()
}

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("alice_sdf_stamp_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("temp dir");
    d
}

fn repo(tag: &str) -> PathBuf {
    let d = temp_dir(tag);
    git(&d, &["init", "-q"]);
    git(&d, &["config", "user.email", "stamp@test.invalid"]);
    git(&d, &["config", "user.name", "stamp test"]);
    git(&d, &["config", "commit.gpgsign", "false"]);
    std::fs::write(d.join("a.txt"), "one\n").expect("write");
    git(&d, &["add", "a.txt"]);
    git(&d, &["commit", "-q", "-m", "one"]);
    d
}

#[test]
fn clean_repository_stamps_its_head_and_follows_a_new_commit() {
    let d = repo("clean");
    let head1 = git(&d, &["rev-parse", "HEAD"]);
    assert_eq!(build_script::git_stamp(&d), Ok((head1.clone(), false)));
    std::fs::write(d.join("a.txt"), "two\n").expect("write");
    git(&d, &["commit", "-q", "-am", "two"]);
    let head2 = git(&d, &["rev-parse", "HEAD"]);
    assert_ne!(head1, head2);
    assert_eq!(build_script::git_stamp(&d), Ok((head2, false)));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn modified_tracked_file_is_dirty() {
    let d = repo("dirty");
    std::fs::write(d.join("a.txt"), "changed\n").expect("write");
    assert!(
        !git(&d, &["status", "--porcelain"]).is_empty(),
        "the fixture is dirty by git's own account"
    );
    let head = git(&d, &["rev-parse", "HEAD"]);
    assert_eq!(build_script::git_stamp(&d), Ok((head, true)));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn not_a_checkout_is_an_error_naming_git() {
    let d = temp_dir("nogit");
    // a parent directory that is a checkout would answer for this one; GIT_CEILING_DIRECTORIES is not set by the
    // function, so check the precondition instead of assuming it
    let probe = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(&d)
        .output()
        .expect("git runs");
    assert!(
        !probe.status.success(),
        "temp dir {} sits inside a git checkout; the case cannot be tested here",
        d.display()
    );
    let e = build_script::git_stamp(&d).expect_err("no git checkout");
    assert!(e.contains("git"), "{e}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn repository_without_a_commit_is_an_error_naming_head() {
    // git status works here and rev-parse HEAD does not, so a fallback value for the commit would be returned
    let d = temp_dir("unborn");
    git(&d, &["init", "-q"]);
    assert!(git(&d, &["status", "--porcelain"]).is_empty());
    let e = build_script::git_stamp(&d).expect_err("no commit to stamp");
    assert!(e.contains("rev-parse") && e.contains("HEAD"), "{e}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn untracked_file_alone_is_not_dirty() {
    let d = repo("untracked");
    std::fs::write(d.join("venv_like.txt"), "not tracked\n").expect("write");
    let head = git(&d, &["rev-parse", "HEAD"]);
    assert_eq!(build_script::git_stamp(&d), Ok((head, false)));
    let _ = std::fs::remove_dir_all(&d);
}
