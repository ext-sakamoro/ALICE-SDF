//! The alice-det-math functions `src/` calls are exactly the ones `SDF_SEMANTICS_ID` folds
//! (`DET_MATH_FUNCTIONS`), both ways: a call that is not in the list would let its arithmetic
//! change without the identifier, and a listed function nobody calls would move the identifier for
//! nothing (ALICE-Law G6)
//!
//! `ALICE-Law`'s `scripts/fold_set_check.py` asks the same question from outside, with the function
//! table of the resolved alice-det-math. This is the same reading, so that every `cargo test` of
//! this crate asks it: tokens without comments and literals, `#[cfg(test)]` items left out, full
//! paths, `use` trees (grouped, nested, renamed), a renamed crate (`use alice_det_math as dm;`),
//! every method when a type is named (`w.norm(..)` names no path), the functions a kernel constant
//! belongs to. A name that resolves to nothing is refused, never skipped. Two rules are narrower
//! here: the import of a whole module is refused (the script counts all its functions), and the
//! names come from `alice_det_math::FUNCTION_PINS` instead of the path table. What only the script
//! refuses: names built by `paste!`, `include!`, paths in attribute strings, `#[path]` files

use alice_sdf::DET_MATH_FUNCTIONS;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const CRATE: &str = "alice_det_math";

/// Items of alice-det-math that name or compare identifiers, or return bits as they are
const NO_ARITHMETIC: &[&str] = &[
    "SEMANTICS_ID",
    "PREVIOUS_SEMANTICS_IDS",
    "FUNCTION_PINS",
    "function_pin",
    "assert_function_pins",
    "check_semantics",
    "check_semantics_against",
    "verify_semantics_against",
    "SemanticsCheck",
    "SemanticsMismatch",
    "semantics",
    "law_bits",
];

/// The modules a function is also reached through
const MODULES: &[&str] = &["single", "double", "ops", "simd", "metric", "erf"];

/// A type and the prefix of its methods' names in `FUNCTION_PINS`
const TYPES: &[(&str, &str)] = &[
    ("metric::MetricWeights", "metric_"),
    ("ops::Select", "ops_"),
    ("Select", "ops_"),
];

/// The kernel constants (`alice_det_math::consts`) and the functions whose law reads them: a
/// shader or a JIT emitted from the constant emits those functions
const CONSTANTS: &[(&[&str], &[&str])] = &[
    (
        &[
            "COS_P",
            "SIN_P",
            "FRAC_2_PI",
            "PIO2_1",
            "PIO2_2",
            "PIO2_3",
            "PIO2_4",
            "SPLIT_MASK",
        ],
        &["cos", "sin", "sin_cos"],
    ),
    (&["EXP_HI", "EXP_LO", "EXP_P", "LOG2E"], &["exp"]),
    (&["LN2_HI", "LN2_LO"], &["exp", "ln"]),
    (&["LG1", "LG2", "LG3", "LG4", "SQRT2_BITS"], &["ln"]),
];

/// What a reading found: the functions called, how many paths named the crate, what was refused
#[derive(Clone, Default)]
struct Calls {
    functions: BTreeSet<String>,
    paths: usize,
    refused: Vec<String>,
}

impl Calls {
    /// One path after the crate's name
    fn resolve(&mut self, path: &[String]) {
        self.paths += 1;
        let joined = path.join("::");
        let names = || alice_det_math::FUNCTION_PINS.iter().map(|(n, _)| *n);
        if NO_ARITHMETIC.contains(&path[0].as_str()) || joined == "simd::MetricWeightsX8::splat" {
            return;
        }
        let of_type = TYPES.iter().find(|(t, _)| {
            joined
                .strip_prefix(t)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with("::"))
        });
        if let Some((_, prefix)) = of_type {
            self.functions
                .extend(names().filter(|n| n.starts_with(prefix)).map(str::to_owned));
            return;
        }
        let known = match path {
            [f] => names().find(|n| n == f),
            [m, f] if MODULES.contains(&m.as_str()) => names().find(|n| n == f),
            _ => None,
        };
        if let Some(f) = known {
            self.functions.insert(f.to_owned());
            return;
        }
        let constant = match path {
            [m, c] if m == "consts" => CONSTANTS
                .iter()
                .find(|(names, _)| names.contains(&c.as_str())),
            _ => None,
        };
        let Some((_, functions)) = constant else {
            self.refused
                .push(format!("{CRATE}::{joined} names no function"));
            return;
        };
        self.functions
            .extend(functions.iter().map(|f| (*f).to_owned()));
    }

    /// The `use` tree at `at`, under `prefix`; the index after it
    fn use_tree(&mut self, toks: &[String], mut at: usize, prefix: &[String]) -> usize {
        let mut path = prefix.to_vec();
        while at < toks.len() {
            match toks[at].as_str() {
                "{" => {
                    at += 1;
                    while at < toks.len() && toks[at] != "}" {
                        at = self.use_tree(toks, at, &path);
                        if toks.get(at).is_some_and(|t| t == ",") {
                            at += 1;
                        }
                    }
                    return at + 1;
                }
                "*" => {
                    self.refused
                        .push(format!("a glob import of {CRATE}::{}", path.join("::")));
                    return at + 1;
                }
                name => path.push(name.to_owned()),
            }
            at += 1;
            if toks.get(at).is_some_and(|t| t == "::") {
                at += 1;
                continue;
            }
            if toks.get(at).is_some_and(|t| t == "as") {
                at += 2;
            }
            if path.last().is_some_and(|t| t == "self") {
                path.pop();
            }
            if path.is_empty() {
                self.refused
                    .push(format!("`use {CRATE}::{{self}}`: an alias of the crate"));
            } else {
                self.resolve(&path);
            }
            return at;
        }
        at
    }

    /// Every use of the crate in one Rust source
    fn read(&mut self, text: &str) {
        let toks = without_test_items(&tokens(text));
        let is = |i: usize, t: &str| toks.get(i).is_some_and(|x| x == t);
        // `use alice_det_math as dm;` at the top of the file, wherever in it
        let mut names = vec![CRATE.to_owned()];
        let mut depth = 0_i32;
        for i in 0..toks.len() {
            depth += i32::from(is(i, "{")) - i32::from(is(i, "}"));
            let at = i + 1 + usize::from(is(i + 1, "::"));
            if is(i, "use") && is(at, CRATE) && is(at + 1, "as") {
                if depth > 0 || (i > 0 && (is(i - 1, "pub") || is(i - 1, ")"))) {
                    self.refused.push(format!(
                        "`use {CRATE} as ..` public or inside a module is not followed"
                    ));
                } else if let Some(alias) = toks.get(at + 2) {
                    names.push(alias.clone());
                }
            }
        }
        let mut i = 0;
        while i < toks.len() {
            let at = i + 1 + usize::from(is(i + 1, "::"));
            if is(i, "use") && toks.get(at).is_some_and(|t| names.contains(t)) {
                if is(at + 1, "::") {
                    i = self.use_tree(&toks, at + 2, &[]);
                    continue;
                }
                if is(at + 1, "as") {
                    i = at + 3;
                    continue;
                }
            }
            if !names.contains(&toks[i]) {
                i += 1;
                continue;
            }
            let starts = i == 0
                || toks[i - 1] != "::"
                || i < 2
                || !is_name(&toks[i - 2])
                || ["crate", "self", "super"].contains(&toks[i - 2].as_str());
            let mut path = Vec::new();
            let mut j = i + 1;
            while starts && is(j, "::") && toks.get(j + 1).is_some_and(|t| is_name(t)) {
                path.push(toks[j + 1].clone());
                j += 2;
            }
            // `f::<T>` ends a path; `::$name`, `::*` and `::{` outside a `use` are not read
            if path.is_empty() || (is(j, "::") && !is(j + 1, "<")) {
                self.refused
                    .push(format!("`{}` here starts no path this can read", toks[i]));
            } else {
                self.resolve(&path);
            }
            i = j;
        }
    }

    /// What differs from `list`: a refused use, a called function not in it, a listed one not
    /// called; nothing read is a difference too
    fn differences(&self, list: &[&str]) -> Vec<String> {
        let mut out = self.refused.clone();
        if self.paths == 0 {
            out.push(format!("no use of {CRATE} read (compared nothing)"));
        }
        let listed: BTreeSet<&str> = list.iter().copied().collect();
        let called: BTreeSet<&str> = self.functions.iter().map(String::as_str).collect();
        out.extend(
            called
                .difference(&listed)
                .map(|f| format!("{f} is called and not listed")),
        );
        out.extend(
            listed
                .difference(&called)
                .map(|f| format!("{f} is listed and not called")),
        );
        out
    }
}

fn is_name(t: &str) -> bool {
    t.starts_with(|c: char| c.is_alphabetic() || c == '_')
}

/// Where the string, raw string, char literal or comment at `i` ends, `None` when there is none
fn literal_or_comment_end(s: &[char], i: usize) -> Option<usize> {
    let find = |from: usize, pat: &[char]| {
        (from..s.len())
            .find(|&k| s[k..].starts_with(pat))
            .map_or(s.len(), |k| k + pat.len())
    };
    if s[i..].starts_with(&['/', '/']) {
        return Some(find(i, &['\n']));
    }
    if s[i..].starts_with(&['/', '*']) {
        let (mut depth, mut k) = (1, i + 2);
        while k < s.len() && depth > 0 {
            let step = match &s[k..] {
                ['/', '*', ..] => 1,
                ['*', '/', ..] => -1,
                _ => 0,
            };
            depth += step;
            k += if step == 0 { 1 } else { 2 };
        }
        return Some(k);
    }
    // the prefix letters of a literal: b, c, r, br, cr
    let mut q = i;
    if matches!(s[q], 'b' | 'c') {
        q += 1;
    }
    if s.get(q) == Some(&'r') {
        let hashes = s[q + 1..].iter().take_while(|&&c| c == '#').count();
        if s.get(q + 1 + hashes) == Some(&'"') {
            let mut end = vec!['"'];
            end.resize(1 + hashes, '#');
            return Some(find(q + 2 + hashes, &end));
        }
    }
    match s.get(q) {
        Some('"') => {
            let mut k = q + 1;
            while k < s.len() && s[k] != '"' {
                k += if s[k] == '\\' { 2 } else { 1 };
            }
            Some(k + 1)
        }
        // a char literal; a lifetime has no quote right after one character
        Some('\'') if s.get(q + 1) == Some(&'\\') => Some(find(q + 3, &['\''])),
        Some('\'') if s.get(q + 2) == Some(&'\'') => Some(q + 3),
        _ => None,
    }
}

/// Names (`r#` dropped), `::` and single punctuation; comments, literals and numbers are gone
fn tokens(text: &str) -> Vec<String> {
    let s: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < s.len() {
        if let Some(end) = literal_or_comment_end(&s, i) {
            i = end;
        } else if s[i].is_alphanumeric() || s[i] == '_' {
            let raw = s[i..].starts_with(&['r', '#']);
            let from = i + if raw { 2 } else { 0 };
            let len = s[from..]
                .iter()
                .take_while(|c| c.is_alphanumeric() || **c == '_')
                .count();
            if !s[i].is_ascii_digit() {
                out.push(s[from..from + len].iter().collect());
            }
            i = from + len;
        } else if s[i..].starts_with(&[':', ':']) {
            out.push("::".to_owned());
            i += 2;
        } else {
            if !s[i].is_whitespace() {
                out.push(s[i].to_string());
            }
            i += 1;
        }
    }
    out
}

/// The tokens without the `#[cfg(test)]` items, each up to its closing brace or its `;`. On
/// anything but an item (a field, a statement) the attribute removes nothing: more is read
fn without_test_items(toks: &[String]) -> Vec<String> {
    const CFG_TEST: [&str; 7] = ["#", "[", "cfg", "(", "test", ")", "]"];
    const ITEMS: [&str; 14] = [
        "mod", "fn", "use", "struct", "enum", "union", "impl", "const", "static", "trait", "type",
        "extern", "unsafe", "async",
    ];
    let is = |i: usize, t: &str| toks.get(i).is_some_and(|x| x == t);
    let past_bracket = |mut i: usize, open: &str, close: &str| {
        let mut depth = 0_i32;
        while i < toks.len() {
            depth += i32::from(is(i, open)) - i32::from(is(i, close));
            i += 1;
            if depth == 0 {
                break;
            }
        }
        i
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        if !CFG_TEST.iter().enumerate().all(|(k, t)| is(i + k, t)) {
            out.push(toks[i].clone());
            i += 1;
            continue;
        }
        let mut item = i + CFG_TEST.len();
        while is(item, "#") {
            item = past_bracket(item + 1, "[", "]");
        }
        let mut word = item;
        if is(word, "pub") {
            word += 1;
            if is(word, "(") {
                word = past_bracket(word, "(", ")");
            }
        }
        let is_item = toks
            .get(word)
            .is_some_and(|t| ITEMS.contains(&t.as_str()) || (is_name(t) && is(word + 1, "!")));
        if !is_item {
            i += CFG_TEST.len();
            continue;
        }
        let mut depth = 0_i32;
        i = item;
        while i < toks.len() {
            match toks[i].as_str() {
                "{" | "(" | "[" => depth += 1,
                "}" | ")" | "]" => depth -= 1,
                _ => {}
            }
            i += 1;
            if depth == 0 && (is(i - 1, "}") || is(i - 1, ";")) {
                break;
            }
        }
    }
    out
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("a source folder") {
        let path = entry.expect("an entry").path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// The calls of the whole `src/`, and how many files were read
fn calls_of_src() -> (Calls, usize) {
    let mut files = Vec::new();
    rust_files(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &mut files,
    );
    let mut calls = Calls::default();
    for file in &files {
        let before = calls.refused.len();
        calls.read(&std::fs::read_to_string(file).expect("a UTF-8 source"));
        for refused in &mut calls.refused[before..] {
            *refused = format!("{}: {refused}", file.display());
        }
    }
    (calls, files.len())
}

fn calls_in(text: &str) -> Calls {
    let mut calls = Calls::default();
    calls.read(text);
    calls
}

#[test]
fn the_list_is_the_functions_the_source_calls() {
    let (calls, files) = calls_of_src();
    println!(
        "{files} files, {} paths, {} functions",
        calls.paths,
        calls.functions.len()
    );
    assert!(files > 100, "read {files} files");
    assert_eq!(calls.differences(DET_MATH_FUNCTIONS), [""; 0]);
    // the reading starts from the crate's own name: a rename in the manifest would hide every call
    let manifest =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"))
            .expect("the manifest");
    assert!(!manifest.contains("package = \"alice-det-math\""));
}

/// `tanh64` is a function of alice-det-math this crate does not call: a call of it planted in each
/// form next to the real source is the one difference
#[test]
fn a_call_missing_from_the_list_is_found_in_every_form() {
    assert!(!DET_MATH_FUNCTIONS.contains(&"tanh64"));
    let forms = [
        "fn f(x: f64) -> f64 { alice_det_math::tanh64(x) }",
        "fn f(x: f64) -> f64 { ::alice_det_math::double::tanh64(x) }",
        "fn f(x: f64) -> f64 { crate::alice_det_math::tanh64(x) }",
        "fn f() -> fn(f64) -> f64 { alice_det_math::tanh64 }",
        "use alice_det_math::tanh64;\nfn f(x: f64) -> f64 { tanh64(x) }",
        "pub use alice_det_math::tanh64;",
        "use alice_det_math::tanh64 as t;\nfn f(x: f64) -> f64 { t(x) }",
        "use alice_det_math::{sqrt64, tanh64};",
        "use alice_det_math::{sqrt64, tanh64 as t};",
        "use alice_det_math::{metric::{lerp, norm_l2}, double::{sin64, tanh64}};",
        "use ::alice_det_math::{double::{tanh64 as t,},};",
        "fn f(x: f64) -> f64 { dm::tanh64(x) }\nuse alice_det_math as dm;",
        "use alice_det_math as dm;\nuse dm::{sqrt64, double::tanh64};",
        "#[cfg(test)]\nmod tests { fn g() {} }\nfn f(x: f64) -> f64 { alice_det_math::tanh64(x) }",
        "fn f<'a>(s: &'a str) -> f64 { let _ = ('\"', '\\'', r#\"\"\"#); alice_det_math::tanh64(0.0) }",
    ];
    let (of_src, _) = calls_of_src();
    for form in forms {
        let mut calls = of_src.clone();
        calls.read(form);
        assert_eq!(
            calls.differences(DET_MATH_FUNCTIONS),
            ["tanh64 is called and not listed"],
            "{form}"
        );
    }
}

/// A listed function whose last call is gone is the other difference
#[test]
fn a_listed_function_nobody_calls_is_found() {
    let (calls, _) = calls_of_src();
    let mut list = DET_MATH_FUNCTIONS.to_vec();
    list.push("tanh64");
    assert_eq!(
        calls.differences(&list),
        ["tanh64 is listed and not called"]
    );
}

/// Text that only looks like a call, and a call in a test item, count nothing; a source without
/// any use of the crate is a difference by itself
#[test]
fn what_is_no_call_counts_nothing_and_nothing_read_is_red() {
    let none = [
        "",
        "// alice_det_math::tanh64(x)\nfn f() {}",
        "/* a /* nested */ alice_det_math::tanh64 */",
        "const S: &str = \"alice_det_math::tanh64\";",
        "const S: &str = r#\"a \" alice_det_math::tanh64\"#;",
        "#[cfg(test)]\nmod tests { use alice_det_math::tanh64; }",
        "#[cfg(test)]\n#[allow(dead_code)]\npub(crate) fn f() { alice_det_math::tanh64(0.0); }",
        "#[cfg(test)]\nuse alice_det_math::tanh64;",
    ];
    for text in none {
        let calls = calls_in(text);
        assert_eq!(calls.paths, 0, "{text}");
        assert_eq!(
            calls.differences(&[]),
            ["no use of alice_det_math read (compared nothing)"],
            "{text}"
        );
    }
}

/// A use this cannot read is refused, not skipped
#[test]
fn a_use_that_cannot_be_read_is_red() {
    for text in [
        "use alice_det_math::*;",
        "use alice_det_math::metric;",
        "use alice_det_math::{self as dm};",
        "use alice_det_math::no_such_function;",
        "pub use alice_det_math as dm;",
        "mod m { use alice_det_math as dm; }",
        "extern crate alice_det_math;",
        "macro_rules! m { ($f:ident) => { alice_det_math::$f(0.0) } }",
        "fn f() { m!(alice_det_math) }",
    ] {
        assert_eq!(calls_in(text).refused.len(), 1, "{text}");
    }
}

/// A type counts all its methods and a kernel constant the functions whose law reads it
#[test]
fn a_type_counts_its_methods_and_a_constant_its_functions() {
    let methods = calls_in("use alice_det_math::metric::MetricWeights;");
    assert_eq!(methods.functions.len(), 8);
    assert!(methods.functions.iter().all(|f| f.starts_with("metric_")));
    let read = |text: &str| calls_in(text).functions.into_iter().collect::<Vec<_>>();
    assert_eq!(
        read("use alice_det_math::consts::{SIN_P, LN2_HI};"),
        ["cos", "exp", "ln", "sin", "sin_cos"]
    );
    let known: Vec<&str> = alice_det_math::FUNCTION_PINS
        .iter()
        .map(|(n, _)| *n)
        .collect();
    for (_, functions) in CONSTANTS {
        assert!(functions.iter().all(|f| known.contains(f)));
    }
}
