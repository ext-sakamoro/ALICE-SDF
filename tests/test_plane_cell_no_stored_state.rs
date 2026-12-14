//! The plane cell build is a function of its arguments: the source of the files it runs (`plane_cell.rs`, and
//! `compiled/real.rs` for the min / max it calls) holds no stored state, so no build can read what an earlier build
//! left (a margin kept from another cell's size, counts of another build). Checked on the source text: no
//! `thread_local!`, no `static mut`, no `static` item of any type, outside comments. Every file must be read and
//! hold code lines, or the check compared nothing and fails.

use std::path::Path;

const FILES: [&str; 2] = ["src/sheet_field/plane_cell.rs", "src/compiled/real.rs"];

/// The stored-state constructs in one line of code (comments removed), as (what, line).
fn stored_state(code: &str) -> Option<&'static str> {
    let t = code.trim_start();
    if code.contains("thread_local!") {
        return Some("thread_local!");
    }
    let words: Vec<&str> = t
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|w| !w.is_empty())
        .collect();
    // a `static` item: `static NAME`, `pub static NAME`, `pub(crate) static NAME`, `static mut NAME` (a `'static`
    // lifetime is not an item: it follows a quote)
    for (i, w) in words.iter().enumerate() {
        if *w != "static" {
            continue;
        }
        let at = t.find("static").unwrap_or(0);
        let lifetime = t[..at].ends_with('\'');
        if lifetime {
            continue;
        }
        let first = i == 0 || matches!(words[..i], ["pub"] | ["pub", "crate"] | ["pub", "super"]);
        if first {
            return Some(if words.get(i + 1) == Some(&"mut") {
                "static mut"
            } else {
                "static item"
            });
        }
    }
    None
}

/// `line` without a `//` comment (no string in these files holds `//` before code on the same line).
fn code_of(line: &str) -> &str {
    line.find("//").map_or(line, |k| &line[..k])
}

#[test]
fn the_plane_cell_build_holds_no_stored_state() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = 0;
    let mut lines = 0;
    let mut found = Vec::new();
    for f in FILES {
        let text = std::fs::read_to_string(root.join(f)).unwrap_or_else(|e| panic!("{f}: {e}"));
        files += 1;
        let mut code_lines = 0;
        for (k, line) in text.lines().enumerate() {
            let code = code_of(line);
            if code.trim().is_empty() {
                continue;
            }
            code_lines += 1;
            if let Some(what) = stored_state(code) {
                found.push(format!("{f}:{}: {what}: {}", k + 1, line.trim()));
            }
        }
        assert!(code_lines > 100, "{f}: {code_lines} code lines read");
        lines += code_lines;
    }
    assert_eq!(files, FILES.len());
    eprintln!(
        "[no stored state] {files} files, {lines} code lines compared, {} found",
        found.len()
    );
    assert!(
        found.is_empty(),
        "stored state in the build:\n{}",
        found.join("\n")
    );
}

// the check's own teeth, on literal lines: each stored-state form is found, the look-alikes are not
#[test]
fn the_stored_state_check_finds_each_form() {
    for (line, want) in [
        ("thread_local! {", Some("thread_local!")),
        (
            "    static ARM_H: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };",
            Some("static item"),
        ),
        ("static mut N: usize = 0;", Some("static mut")),
        (
            "pub static CACHE: OnceLock<u8> = OnceLock::new();",
            Some("static item"),
        ),
        (
            "pub(crate) static C: AtomicUsize = AtomicUsize::new(0);",
            Some("static item"),
        ),
        ("    + 'static", None),
        ("fn f(x: &'static str) {}", None),
        ("let static_ok = 1;", None),
        ("const K: f64 = 5.5e-3;", None),
    ] {
        assert_eq!(stored_state(line), want, "{line}");
    }
    assert_eq!(
        code_of("let a = 1; // static mut in a comment"),
        "let a = 1; "
    );
}
