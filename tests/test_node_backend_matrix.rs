//! Which `SdfNode` variant reaches which backend, checked against the ledger
//! `docs/node-support.md`.
//!
//! The evaluators and transpilers dispatch on `SdfNode` with `match`. Where a
//! `match` has no `_ =>` arm, rustc already refuses a variant that has no arm
//! (GLSL / WGSL / HLSL / BlinkScript), but an arm can still forward the child
//! unchanged: `ProjectiveTransform` did so in all three shader languages while
//! `shader_unsupported_nodes` reported nothing. Where a `match` has a wildcard
//! arm, a new variant compiles and falls into it silently: the tree evaluator returns `f32::MAX`,
//! the interval evaluator returns `Interval::EVERYTHING`. This test runs every
//! variant through the backends whose outcome can be observed at run time and
//! records the result per variant:
//!
//! | column     | `ok` means                                     | otherwise              |
//! |------------|------------------------------------------------|------------------------|
//! | `eval`     | a finite distance other than `f32::MAX`        | `fallback`             |
//! | `interval` | a bounded enclosure over a ±2 box              | `everything`           |
//! | `compile`  | `CompiledSdf::try_compile` returns `Ok`        | `err`                  |
//! | `jit`      | `JitCompiledSdf::compile` returns `Ok` (`jit`) | `err`                  |
//! | `jit_simd` | `JitSimdSdf::compile` of the compiled tree     | `err`, `-` (no bytecode) |
//! | `msl`      | `MslShader::transpile` returns `Ok` (`msl`)    | `err`                  |
//! | `glsl` / `wgsl` / `hlsl` | the emit is not the child's emit forwarded unchanged (`glsl` / `gpu` / `hlsl`) | `pass-through`, `err` (refused) |
//! | `rust`     | `RustSource::transpile` returns `Ok` (`rust`)  | `err`                  |
//! | `ffi`      | a constructor `alice_sdf_<name>` in `src/ffi/` | `missing`              |
//! | `python`   | a constructor `fn <name>(` in `src/python/`    | `missing`              |
//!
//! The two binding columns are matched by name (the variant in snake case,
//! `2D` as `_2d`, `Subtraction` as `subtract`, and the few names in
//! `binding_aliases`), so they say whether a constructor of that name exists,
//! not that it builds the right variant.
//!
//! Checks (each one fails the test):
//! - every variant of `SdfNode` (read from `src/types/mod.rs`) is the top-level
//!   variant of at least one entry (the shared corpus, plus `Triangle` and
//!   `Bezier`, which the compiler rejects and the corpus therefore leaves out), so a new variant without a corpus
//!   entry is caught here instead of falling through every `_ =>` arm unseen
//! - the measured cells equal the committed ledger, in both directions: a backend
//!   that stops handling a variant fails, and so does one that starts handling
//!   it until the ledger records the change
//! - the ledger lists exactly the variants of the enum, and at least one cell
//!   was compared
//! - no transpiler forwards the child of a node that changes the distance
//!   unless `shader_unsupported_nodes` names it, and every one-child variant
//!   other than the distance-transparent ones has an entry that changes the
//!   distance (an identity instance cannot tell a transform from a
//!   pass-through)
//! - every public way from a tree to shader text or a GPU that returns a `Result`
//!   or an `Option` refuses a tree with a node that has no shader text, as the
//!   root and as a child, without a panic
//! - every public way that returns shader text directly panics for such a tree with
//!   the node's name, and writes no value in its place
//!
//! Columns of a feature that is off in this build are not compared. CI runs the
//! test with `jit,msl,rust,glsl,hlsl` so every column is compared there
//! (`msl` turns on `gpu`, which carries the WGSL transpiler), and with `ffi` and
//! `volume` for the ways to shader text those features add.
//!
//! Regenerate the ledger after an intended change (every feature on):
//! `ALICE_SDF_WRITE_NODE_SUPPORT=1 cargo test --features jit,msl,rust,glsl,hlsl --test test_node_backend_matrix`
//!
//! Author: Moroya Sakamoto

mod common;

#[cfg(any(
    feature = "hlsl",
    all(feature = "ffi", any(feature = "glsl", feature = "gpu"))
))]
#[path = "common/temp.rs"]
mod temp;

use alice_sdf::interval::{eval_interval, Vec3Interval};
use alice_sdf::prelude::*;
use common::corpus::corpus;
use std::collections::BTreeMap;
use std::fmt::Write as _;

const LEDGER: &str = "docs/node-support.md";
const COLUMNS: [&str; NCOL] = [
    "eval", "interval", "compile", "jit", "jit_simd", "msl", "glsl", "wgsl", "hlsl", "rust", "ffi",
    "python",
];
const NCOL: usize = 12;

/// Variant names of `SdfNode`, in declaration order, read from the source.
fn enum_variants() -> Vec<String> {
    enum_variants_in(include_str!("../src/types/mod.rs"))
}

/// `enum_variants` over a given source. Line endings are normalised first: a
/// Windows checkout with `core.autocrlf` gives CRLF, and `include_str!` keeps it.
fn enum_variants_in(src: &str) -> Vec<String> {
    let src = src.replace("\r\n", "\n");
    let src = src.as_str();
    let start = src
        .find("pub enum SdfNode {")
        .expect("pub enum SdfNode in src/types/mod.rs");
    let body = &src[start..];
    let end = body.find("\n}\n").expect("end of enum SdfNode");
    let mut out = Vec::new();
    for line in body[..end].lines().skip(1) {
        // a variant starts at four spaces of indentation with an upper-case name
        if let Some(rest) = line.strip_prefix("    ") {
            if rest.starts_with(' ') {
                continue;
            }
            let name: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric())
                .collect();
            if name.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                out.push(name);
            }
        }
    }
    out
}

/// The top-level variant of a node, from its `Debug` form.
fn variant_of(node: &SdfNode) -> String {
    format!("{node:?}")
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric())
        .collect()
}

fn eval_cell(node: &SdfNode) -> &'static str {
    let pts = [
        Vec3::new(0.3, -0.2, 0.1),
        Vec3::new(1.7, 0.4, -0.9),
        Vec3::ZERO,
    ];
    let ok = pts.iter().any(|&p| {
        let d = eval(node, p);
        d.is_finite() && d != f32::MAX
    });
    if ok {
        "ok"
    } else {
        "fallback"
    }
}

fn interval_cell(node: &SdfNode) -> &'static str {
    let b = Vec3Interval::from_bounds(Vec3::splat(-2.0), Vec3::splat(2.0));
    let i = eval_interval(node, b);
    if i.lo.is_finite() || i.hi.is_finite() {
        "ok"
    } else {
        "everything"
    }
}

fn compile_cell(node: &SdfNode) -> &'static str {
    if CompiledSdf::try_compile(node).is_ok() {
        "ok"
    } else {
        "err"
    }
}

#[cfg(feature = "jit")]
fn jit_cell(node: &SdfNode) -> Option<&'static str> {
    Some(
        if alice_sdf::compiled::jit::JitCompiledSdf::compile(node).is_ok() {
            "ok"
        } else {
            "err"
        },
    )
}
#[cfg(not(feature = "jit"))]
const fn jit_cell(_: &SdfNode) -> Option<&'static str> {
    None
}

#[cfg(feature = "jit")]
fn jit_simd_cell(node: &SdfNode) -> Option<&'static str> {
    let Ok(c) = CompiledSdf::try_compile(node) else {
        return Some("-");
    };
    Some(
        if alice_sdf::compiled::jit::JitSimdSdf::compile(&c).is_ok() {
            "ok"
        } else {
            "err"
        },
    )
}
#[cfg(not(feature = "jit"))]
const fn jit_simd_cell(_: &SdfNode) -> Option<&'static str> {
    None
}

#[cfg(feature = "msl")]
fn msl_cell(node: &SdfNode) -> Option<&'static str> {
    use alice_sdf::compiled::{msl::MslShader, TranspileMode};
    Some(
        if MslShader::transpile(node, TranspileMode::Hardcoded).is_ok() {
            "ok"
        } else {
            "err"
        },
    )
}
#[cfg(not(feature = "msl"))]
const fn msl_cell(_: &SdfNode) -> Option<&'static str> {
    None
}

/// Sample points for "does this node change the distance": a ±2 grid at 0.5.
fn distance_grid() -> Vec<Vec3> {
    let mut v = Vec::new();
    for i in -4..=4 {
        for j in -4..=4 {
            for k in -4..=4 {
                v.push(
                    Vec3::new(i as f32, j as f32, k as f32) * 0.5 + Vec3::new(0.03, -0.02, 0.01),
                );
            }
        }
    }
    v
}

/// The tree evaluator returns something other than the child's distance at
/// some grid point.
fn changes_distance(node: &SdfNode, child: &SdfNode) -> bool {
    distance_grid()
        .iter()
        .any(|&p| eval(node, p).to_bits() != eval(child, p).to_bits())
}

/// `pass-through` when `node` has exactly one child, changes the distance on
/// the CPU, and `emit` returns byte-for-byte the child's own source; `ok`
/// otherwise; `err` when `emit` refuses the tree.
#[cfg(any(feature = "glsl", feature = "gpu", feature = "hlsl"))]
fn transpile_cell(node: &SdfNode, emit: impl Fn(&SdfNode) -> Option<String>) -> &'static str {
    let Some(text) = emit(node) else {
        return "err";
    };
    match common::corpus::single_child(node) {
        Some(child) if changes_distance(node, &child) && emit(&child).as_ref() == Some(&text) => {
            "pass-through"
        }
        _ => "ok",
    }
}

#[cfg(feature = "glsl")]
fn glsl_emit(node: &SdfNode) -> Option<String> {
    use alice_sdf::compiled::glsl::{GlslShader, GlslTranspileMode};
    GlslShader::try_transpile(node, GlslTranspileMode::Hardcoded)
        .ok()
        .map(|s| s.source)
}
#[cfg(feature = "glsl")]
fn glsl_cell(node: &SdfNode) -> Option<&'static str> {
    Some(transpile_cell(node, glsl_emit))
}
#[cfg(not(feature = "glsl"))]
const fn glsl_cell(_: &SdfNode) -> Option<&'static str> {
    None
}

#[cfg(feature = "gpu")]
fn wgsl_emit(node: &SdfNode) -> Option<String> {
    use alice_sdf::compiled::{TranspileMode, WgslShader};
    WgslShader::try_transpile(node, TranspileMode::Hardcoded)
        .ok()
        .map(|s| s.source)
}
#[cfg(feature = "gpu")]
fn wgsl_cell(node: &SdfNode) -> Option<&'static str> {
    Some(transpile_cell(node, wgsl_emit))
}
#[cfg(not(feature = "gpu"))]
const fn wgsl_cell(_: &SdfNode) -> Option<&'static str> {
    None
}

#[cfg(feature = "hlsl")]
fn hlsl_emit(node: &SdfNode) -> Option<String> {
    use alice_sdf::compiled::hlsl::{HlslShader, HlslTranspileMode};
    HlslShader::try_transpile(node, HlslTranspileMode::Hardcoded)
        .ok()
        .map(|s| s.source)
}
#[cfg(feature = "hlsl")]
fn hlsl_cell(node: &SdfNode) -> Option<&'static str> {
    Some(transpile_cell(node, hlsl_emit))
}
#[cfg(not(feature = "hlsl"))]
const fn hlsl_cell(_: &SdfNode) -> Option<&'static str> {
    None
}

#[cfg(feature = "rust")]
fn rust_cell(node: &SdfNode) -> Option<&'static str> {
    Some(
        if alice_sdf::compiled::rust::RustSource::transpile(node).is_ok() {
            "ok"
        } else {
            "err"
        },
    )
}
#[cfg(not(feature = "rust"))]
const fn rust_cell(_: &SdfNode) -> Option<&'static str> {
    None
}

/// `Circle2D` -> `circle_2d`, `ExpSmoothSubtraction` -> `exp_smooth_subtract`.
fn constructor_name(variant: &str) -> String {
    let v = variant
        .replace("2D", "_2d")
        .replace("Subtraction", "Subtract");
    // `_` before an upper-case letter that follows a lower-case letter or a digit,
    // so an acronym stays one word (`IWP` -> `iwp`, `FischerKochS` -> `fischer_koch_s`)
    let mut out = String::new();
    let mut prev: Option<char> = None;
    for c in v.chars() {
        if c.is_ascii_uppercase()
            && prev.is_some_and(|p| p.is_ascii_lowercase() || p.is_ascii_digit())
        {
            out.push('_');
        }
        out.push(c.to_ascii_lowercase());
        prev = Some(c);
    }
    out
}

/// Constructor names that differ from `constructor_name` in one binding:
/// (variant, ffi name, python name).
fn binding_aliases(variant: &str) -> (Option<&'static str>, Option<&'static str>) {
    match variant {
        "Box3d" => (Some("box"), None),
        "SdfSkinning" => (Some("skinning"), None),
        "RepeatInfinite" => (Some("repeat"), Some("repeat")),
        "ScaleNonUniform" => (None, Some("scale_xyz")),
        "Diamond" => (None, Some("diamond_shape")),
        "Stairs" => (None, Some("stairs_shape")),
        _ => (None, None),
    }
}

fn read_tree(dir: &str) -> String {
    fn walk(p: &std::path::Path, out: &mut String) {
        let mut entries: Vec<_> = std::fs::read_dir(p)
            .expect("read binding dir")
            .flatten()
            .collect();
        entries.sort_by_key(std::fs::DirEntry::path);
        for e in entries {
            let path = e.path();
            if path.is_dir() {
                walk(&path, out);
            } else if path.extension().is_some_and(|x| x == "rs") {
                *out += &std::fs::read_to_string(&path).expect("read binding source");
                out.push('\n');
            }
        }
    }
    let mut s = String::new();
    walk(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(dir),
        &mut s,
    );
    assert!(s.len() > 1000, "{dir}: no source read");
    s
}

fn has_fn(src: &str, name: &str) -> bool {
    // `fn name(` / `fn name<` as a whole word
    let pat = format!("fn {name}");
    src.match_indices(&pat).any(|(i, _)| {
        let before_ok = i == 0 || !src.as_bytes()[i - 1].is_ascii_alphanumeric();
        let after = src[i + pat.len()..].trim_start();
        before_ok && (after.starts_with('(') || after.starts_with('<'))
    })
}

/// (ffi, python) cells of one variant.
fn binding_cells(variant: &str, ffi: &str, py: &str) -> (&'static str, &'static str) {
    let base = constructor_name(variant);
    let (fa, pa) = binding_aliases(variant);
    let f = has_fn(ffi, &format!("alice_sdf_{base}"))
        || fa.is_some_and(|a| has_fn(ffi, &format!("alice_sdf_{a}")));
    let p = has_fn(py, &base) || pa.is_some_and(|a| has_fn(py, a));
    (
        if f { "ok" } else { "missing" },
        if p { "ok" } else { "missing" },
    )
}

/// The shared corpus holds only compilable trees (the parity tests compile every
/// entry). Variants the compiler rejects on purpose are added here, so their
/// row records that rejection instead of being missing.
fn entries() -> Vec<(&'static str, SdfNode)> {
    let mut v = corpus();
    v.push((
        "triangle",
        SdfNode::triangle(
            Vec3::new(-0.5, 0.0, 0.0),
            Vec3::new(0.5, 0.0, 0.0),
            Vec3::new(0.0, 0.6, 0.2),
        ),
    ));
    // The corpus `projective_transform` is the identity, which a transpiler
    // that forwards the child also renders correctly.
    v.push((
        "projective_transform_nonidentity",
        common::corpus::projective_nonidentity(),
    ));
    v.push((
        "bezier",
        SdfNode::bezier(
            Vec3::new(-0.6, 0.0, 0.0),
            Vec3::new(0.0, 0.8, 0.0),
            Vec3::new(0.6, 0.0, 0.0),
            0.1,
        ),
    ));
    v.extend(without_bytecode());
    v
}

/// One tree of each further variant the compiler refuses
fn without_bytecode() -> Vec<(&'static str, SdfNode)> {
    let fade = alice_sdf::operations::Fade {
        of: alice_sdf::operations::FadeOf::Distance { point: Vec3::ZERO },
        from: 1.0,
        to: 0.2,
    };
    let around = alice_sdf::operations::JoinAroundData {
        width: 0.1,
        extra: 0.0,
        kernel: alice_sdf::operations::SmoothKernel::Cubic,
        fade,
        least: None,
        round: None,
        swell: None,
    };
    let span = |from, to| alice_sdf::operations::BranchFade { from, to };
    let side = |x| alice_sdf::operations::BranchSide {
        point: Vec3::new(x, 0.0, 0.0),
        width: 0.1,
        extra: 0.0,
        fade: span(0.5, 1.0),
        forward: Vec3::Z,
        front: span(0.0, 0.3),
        cut: 0.5,
        swell: alice_sdf::operations::BranchSwell {
            amount: 0.01,
            reach: 0.2,
            skin: 0.2,
            towards: Vec3::Y,
            turned: span(-0.1, 0.1),
            fade: span(0.5, 1.0),
        },
    };
    let branches = alice_sdf::operations::BranchJoin {
        sides: [side(0.3), side(-0.3)],
        cleft: alice_sdf::operations::BranchCleft {
            width: 0.1,
            extra: 0.0,
            full: 0.05,
            soften: 0.001,
            turn: 0.5,
            meet: 0.05,
            fade: span(0.3, 0.6),
        },
    };
    vec![
        (
            "profiled_bar",
            SdfNode::profiled_bar(alice_sdf::primitives::ProfiledBar {
                a: Vec3::ZERO,
                b: Vec3::X,
                radii: alice_sdf::primitives::BarRadii::Through([0.2, 0.3, 0.25, 0.2]),
                bow: 0.1,
                across: Vec3::Y,
                flatten: 0.8,
                ease: 0.1,
                shortest: 1e-3,
                divisor: alice_sdf::primitives::BarDivisor::Full,
            })
            .expect("a valid bar"),
        ),
        (
            "bent_section_stack",
            SdfNode::bent_section_stack(alice_sdf::primitives::BentSectionStackData {
                rows: vec![
                    alice_sdf::primitives::SectionRow {
                        half_width: 0.4,
                        front: 0.3,
                        back: -0.3,
                        middle: 0.0,
                    };
                    5
                ],
                first: -1.0,
                spacing: 0.5,
                exponent: 2.0,
                line: alice_sdf::primitives::BentLine {
                    start: 0.5,
                    length: 1.0,
                    angle: 0.5,
                    ease: 0.0,
                    depth: 0.0,
                },
                lowest: -1.0,
                highest: 1.0,
                end_join: 0.1,
                reach: [0.2; 2],
                inward: 0.0,
                rest: [0.0; 2],
                soft: None,
            })
            .expect("a valid stack"),
        ),
        (
            "join_around",
            SdfNode::sphere(0.3)
                .join_around(SdfNode::box3d(0.5, 0.5, 0.5), around)
                .expect("a valid join"),
        ),
        (
            "branch_join",
            SdfNode::branch_join(
                SdfNode::sphere(0.5),
                SdfNode::box3d(0.2, 0.9, 0.2).translate(0.3, -0.5, 0.0),
                SdfNode::box3d(0.2, 0.9, 0.2).translate(-0.3, -0.5, 0.0),
                branches,
            )
            .expect("a valid join"),
        ),
        (
            "twist_stop",
            SdfNode::box3d(0.5, 0.5, 0.5)
                .twist_stop(alice_sdf::modifiers::TwistStop {
                    angle: 0.4,
                    start: -0.2,
                    length: 0.5,
                    ease: 0.1,
                })
                .expect("a valid turn"),
        ),
        (
            "add_by_place",
            SdfNode::sphere(0.3)
                .add_by_place(alice_sdf::operations::AddByPlaceData {
                    amount: 0.05,
                    fades: vec![fade],
                    other: None,
                })
                .expect("a valid fade"),
        ),
        (
            "rotation_by_height",
            SdfNode::box3d(0.5, 0.5, 0.5)
                .rotation_by_height(alice_sdf::modifiers::RotationByHeight {
                    axis: alice_sdf::modifiers::HeightAxis::Level,
                    centre: Vec3::ZERO,
                    angle: 0.3,
                    from: -0.4,
                    to: 0.6,
                })
                .expect("a valid nod"),
        ),
    ]
}

/// Per variant, per column: the outcomes of every corpus entry of that variant
/// (joined with `/` when they differ). `None` for a column whose feature is off.
fn measure() -> BTreeMap<String, [Option<String>; NCOL]> {
    let mut acc: BTreeMap<String, [Vec<&'static str>; NCOL]> = BTreeMap::new();
    let mut seen_feature = [
        true, true, true, false, false, false, false, false, false, false, true, true,
    ];
    let ffi = read_tree("src/ffi");
    let py = read_tree("src/python");
    for (_name, node) in entries() {
        let (f, p) = binding_cells(&variant_of(&node), &ffi, &py);
        let cells = [
            Some(eval_cell(&node)),
            Some(interval_cell(&node)),
            Some(compile_cell(&node)),
            jit_cell(&node),
            jit_simd_cell(&node),
            msl_cell(&node),
            glsl_cell(&node),
            wgsl_cell(&node),
            hlsl_cell(&node),
            rust_cell(&node),
            Some(f),
            Some(p),
        ];
        let row = acc.entry(variant_of(&node)).or_default();
        for (i, c) in cells.iter().enumerate() {
            if let Some(c) = c {
                seen_feature[i] = true;
                if !row[i].contains(c) {
                    row[i].push(c);
                }
            }
        }
    }
    acc.into_iter()
        .map(|(k, v)| {
            let cols = std::array::from_fn(|i| {
                seen_feature[i].then(|| {
                    let mut s = v[i].clone();
                    s.sort_unstable();
                    s.join("/")
                })
            });
            (k, cols)
        })
        .collect()
}

fn render(variants: &[String], m: &BTreeMap<String, [Option<String>; NCOL]>) -> String {
    let mut out = String::from(
        "# SdfNode backend support\n\n\
_Generated by `tests/test_node_backend_matrix.rs` (`ALICE_SDF_WRITE_NODE_SUPPORT=1 cargo test --features jit,msl,rust,glsl,hlsl --test test_node_backend_matrix`); \
no timestamp, the file changes only when its content does._\n\n\
Every `SdfNode` variant, run through the backends whose outcome can be observed at run time, \
using the shared test corpus (`tests/common/corpus.rs`). CI fails when a cell changes and this file does not.\n\n\
| Column | `ok` | otherwise |\n|--------|------|-----------|\n\
| `eval` | the tree evaluator returns a finite distance other than `f32::MAX` | `fallback`: the unknown-variant arm |\n\
| `interval` | `eval_interval` returns a bounded enclosure over a ±2 box | `everything`: no pruning for this variant |\n\
| `compile` | `CompiledSdf::try_compile` succeeds | `err` |\n\
| `jit` | `JitCompiledSdf::compile` (scalar tree JIT) succeeds (`jit` feature) | `err` |\n\
| `jit_simd` | `JitSimdSdf::compile` of the compiled tree succeeds (`jit` feature) | `err`; `-` when the tree does not compile |\n\
| `msl` | `MslShader::transpile` succeeds (`msl` feature) | `err` |\n\
| `glsl` / `wgsl` / `hlsl` | the emitted source is not the child's source forwarded unchanged, for a node whose tree evaluator changes the child's distance (`glsl` / `gpu` / `hlsl` features; `msl` turns on `gpu`) | `pass-through`; `err` when the tree is refused |\n\
| `rust` | `RustSource::transpile` succeeds (`rust` feature) | `err` |\n\
| `ffi` | a constructor `alice_sdf_<name>` exists in `src/ffi/` (matched by name) | `missing` |\n\
| `python` | a constructor `fn <name>(` exists in `src/python/` (matched by name) | `missing` |\n\n\
GLSL, WGSL, HLSL and BlinkScript share one dispatch (`transpile_node_inner` in \
`src/compiled/transpiler_common.rs`) whose `match` has no wildcard arm, so rustc rejects a variant without an arm \
(`transpiler_dispatch_has_no_wildcard_arm` keeps it that way); the three shader columns check that the arm does \
more than forward the child (BlinkScript is the HLSL body). `ProjectiveTransform` is measured with the corpus \
identity and a non-identity matrix.\n\n\
| Variant | eval | interval | compile | jit | jit_simd | msl | glsl | wgsl | hlsl | rust | ffi | python |\n\
|---------|------|----------|---------|-----|----------|-----|------|------|------|------|-----|--------|\n",
    );
    for v in variants {
        let row = m.get(v).expect("every variant is measured");
        let cells: Vec<String> = row
            .iter()
            .map(|c| c.clone().unwrap_or_else(|| "?".into()))
            .collect();
        out += &format!("| `{v}` | {} |\n", cells.join(" | "));
    }
    out
}

/// Ledger rows: variant -> cells.
fn parse_ledger(text: &str) -> BTreeMap<String, Vec<String>> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let Some(rest) = line.strip_prefix("| `") else {
            continue;
        };
        let Some((name, tail)) = rest.split_once("` |") else {
            continue;
        };
        if !name.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
            continue; // the column legend rows start with a lower-case name
        }
        let cells: Vec<String> = tail
            .split('|')
            .map(|c| c.trim().to_string())
            .filter(|c| !c.is_empty())
            .collect();
        out.insert(name.to_string(), cells);
    }
    out
}

#[test]
fn every_variant_reaches_the_backends_the_ledger_records() {
    let variants = enum_variants();
    assert!(
        variants.len() >= 100,
        "read only {} variants from src/types/mod.rs",
        variants.len()
    );
    let m = measure();

    let missing: Vec<&String> = variants.iter().filter(|v| !m.contains_key(*v)).collect();
    assert!(
        missing.is_empty(),
        "SdfNode variants with no entry in tests/common/corpus.rs (add one): {missing:?}"
    );
    let unknown: Vec<&String> = m.keys().filter(|k| !variants.contains(k)).collect();
    assert!(
        unknown.is_empty(),
        "corpus top-level variants not in the enum: {unknown:?}"
    );

    let path = format!("{}/{LEDGER}", env!("CARGO_MANIFEST_DIR"));
    if std::env::var_os("ALICE_SDF_WRITE_NODE_SUPPORT").is_some() {
        assert!(
            m.values().all(|r| r.iter().all(Option::is_some)),
            "write the ledger with every feature column on: --features jit,msl,rust,glsl,hlsl"
        );
        std::fs::write(&path, render(&variants, &m)).expect("write ledger");
        return;
    }

    let ledger =
        parse_ledger(&std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{LEDGER}: {e}")));
    let ledger_names: Vec<&String> = ledger.keys().collect();
    let mut sorted_variants: Vec<&String> = variants.iter().collect();
    sorted_variants.sort();
    let without: Vec<String> = variants
        .iter()
        .filter(|v| !ledger.contains_key(*v))
        .map(|v| {
            let cells: Vec<&str> = m[v].iter().map(|c| c.as_deref().unwrap_or("?")).collect();
            format!("| `{v}` | {} |", cells.join(" | "))
        })
        .collect();
    assert_eq!(
        ledger_names,
        sorted_variants,
        "{LEDGER} does not list exactly the SdfNode variants; measured rows it has not (`?`: feature off):\n{}",
        without.join("\n")
    );

    let mut diffs = Vec::new();
    let mut compared = 0usize;
    for v in &variants {
        let row = &m[v];
        let want = &ledger[v];
        assert_eq!(
            want.len(),
            COLUMNS.len(),
            "{LEDGER}: row `{v}` has {} cells",
            want.len()
        );
        for (i, col) in COLUMNS.iter().enumerate() {
            if let Some(got) = &row[i] {
                compared += 1;
                if got != &want[i] {
                    diffs.push(format!("{v}.{col}: measured `{got}`, ledger `{}`", want[i]));
                }
            }
        }
    }
    assert!(
        compared >= variants.len() * 3,
        "compared only {compared} cells"
    );
    assert!(
        diffs.is_empty(),
        "backend support changed ({} cells); if intended, regenerate {LEDGER} \
         (ALICE_SDF_WRITE_NODE_SUPPORT=1 cargo test --features jit,msl,rust,glsl,hlsl --test test_node_backend_matrix):\n  {}",
        diffs.len(),
        diffs.join("\n  ")
    );
}

#[test]
fn the_enum_reader_finds_the_variants_it_should() {
    let v = enum_variants();
    for name in [
        "Sphere",
        "Box3d",
        "MetricBall",
        "MetricBlend",
        "Union",
        "Translate",
        "Twist",
        "WithMaterial",
        "Terrain",
    ] {
        assert!(
            v.contains(&name.to_string()),
            "{name} not read from src/types/mod.rs"
        );
    }
    // field names (indented deeper) are not variants
    assert!(!v
        .iter()
        .any(|n| n == "Radius" || n.chars().next().is_some_and(char::is_lowercase)));
}

#[test]
fn constructor_names_follow_the_binding_convention() {
    assert_eq!(constructor_name("Circle2D"), "circle_2d");
    assert_eq!(constructor_name("RoundedRect2D"), "rounded_rect_2d");
    assert_eq!(
        constructor_name("ExpSmoothSubtraction"),
        "exp_smooth_subtract"
    );
    assert_eq!(constructor_name("Box3d"), "box3d");
    assert_eq!(constructor_name("IWP"), "iwp");
    assert_eq!(constructor_name("FischerKochS"), "fischer_koch_s");
    assert!(has_fn(
        "pub extern \"C\" fn alice_sdf_box(x: f32)",
        "alice_sdf_box"
    ));
    assert!(!has_fn(
        "pub extern \"C\" fn alice_sdf_box_frame(x: f32)",
        "alice_sdf_box"
    ));
    assert!(!has_fn("fn my_alice_sdf_box(", "alice_sdf_box"));
}

/// The body of every `match node {` in `src`, with comments removed.
fn match_bodies(src: &str) -> Vec<String> {
    let src = src.replace("\r\n", "\n");
    let code: String = src
        .lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");
    let mut bodies = Vec::new();
    for (m, _) in code.match_indices("match node {") {
        let start = m + "match node {".len();
        let mut depth = 1;
        let mut end = None;
        for (i, c) in code[start..].char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(start + i);
                        break;
                    }
                }
                _ => {}
            }
        }
        bodies.push(code[start..end.expect("unbalanced match")].to_string());
    }
    bodies
}

/// The `match node` bodies that name at least 100 `SdfNode` variants (found by what they are,
/// not where they sit): the transpilers' dispatcher and the per-node tables beside it
fn big_matches(src: &str) -> Vec<String> {
    match_bodies(src)
        .into_iter()
        .filter(|b| b.matches("SdfNode::").count() >= 100)
        .collect()
}

/// The transpilers' dispatcher: the one big `match node` that emits through
/// `transpile_node_inner`; none or more than one is a failure
fn dispatch_body(src: &str) -> String {
    let dispatchers: Vec<String> = big_matches(src)
        .into_iter()
        .filter(|b| b.contains("transpile_node_inner("))
        .collect();
    assert_eq!(
        dispatchers.len(),
        1,
        "expected exactly one `match node` naming 100 or more SdfNode variants that emits code"
    );
    dispatchers.into_iter().next().unwrap_or_default()
}

/// Whether a `match` body has a `_ =>` arm at its top level.
fn has_top_level_wildcard(body: &str) -> bool {
    let mut depth = 0i32;
    let mut top = String::new();
    for c in body.chars() {
        match c {
            '{' | '(' | '[' => depth += 1,
            '}' | ')' | ']' => depth -= 1,
            _ if depth == 0 => top.push(c),
            _ => {}
        }
    }
    // an arm may carry attributes (`#[allow(..)] _ => ..`): their brackets are
    // already dropped above, so skip the `#` that is left, and a leading `|`
    top.split([',', '\n']).any(|arm| {
        let a = arm.trim_start_matches(|c: char| c.is_whitespace() || c == '#' || c == '|');
        a.starts_with("_ =>") || a.starts_with("_ if ") || a == "_"
    })
}

#[test]
fn transpiler_dispatch_has_no_wildcard_arm() {
    let body = dispatch_body(include_str!("../src/compiled/transpiler_common.rs"));
    assert!(
        body.matches("SdfNode::").count() >= 100,
        "the dispatcher no longer names every SdfNode"
    );
    assert!(
        !has_top_level_wildcard(&body),
        "the dispatcher gained a `_ =>` arm: a new SdfNode variant would compile without a shader law"
    );
    // every other per-node table of the transpilers is exhaustive too
    let big = big_matches(include_str!("../src/compiled/transpiler_common.rs"));
    assert!(big.len() >= 2, "{} big `match node` tables", big.len());
    for table in &big {
        assert!(
            !has_top_level_wildcard(table),
            "a per-node table has a `_ =>` arm"
        );
    }
    // the finder: a small `match node` anywhere is not the dispatcher, and two big ones fail
    let arms = (0..100).fold(String::new(), |mut a, i| {
        writeln!(a, "SdfNode::V{i} {{ .. }} => {i},").expect("write to a String");
        a
    });
    let one = format!("fn a() {{ match node {{ SdfNode::X {{ .. }} => 0, _ => 1 }} }}\nfn b() {{ match node {{ {arms} SdfNode::W {{ c }} => self.transpile_node_inner(c), }} }}");
    assert!(dispatch_body(&one).contains("SdfNode::V99"));
    let two = format!("{one}\nfn c() {{ match node {{ {arms} SdfNode::W {{ c }} => self.transpile_node_inner(c), }} }}");
    // a big table that does not emit is not the dispatcher
    let table = format!("{one}\nfn d() {{ match node {{ {arms} }} }}");
    assert!(dispatch_body(&table).contains("transpile_node_inner("));
    assert!(std::panic::catch_unwind(|| dispatch_body(&two)).is_err());
    assert!(std::panic::catch_unwind(|| dispatch_body("fn a() {}")).is_err());
    // the scanner itself: a wildcard at the top level is found, one inside an arm is not
    assert!(has_top_level_wildcard(
        "SdfNode::A { .. } => 1,\n    _ => 0,"
    ));
    assert!(!has_top_level_wildcard(
        "SdfNode::A { x } => match x { _ => 0 },"
    ));
    assert!(has_top_level_wildcard(
        "SdfNode::A { .. } => 1,\n    #[allow(unreachable_patterns)] _ => 0,"
    ));
    assert!(has_top_level_wildcard(
        "SdfNode::A { .. } => 1,\n    _ if false => 0,"
    ));
}

#[test]
fn the_source_readers_accept_crlf_line_endings() {
    // a Windows checkout with core.autocrlf=true hands include_str! CRLF text
    let lf = include_str!("../src/types/mod.rs");
    let crlf = lf.replace("\r\n", "\n").replace('\n', "\r\n");
    assert_eq!(enum_variants_in(&crlf), enum_variants_in(lf));
    let common = include_str!("../src/compiled/transpiler_common.rs");
    let common_crlf = common.replace("\r\n", "\n").replace('\n', "\r\n");
    assert_eq!(
        dispatch_body(&common_crlf).len(),
        dispatch_body(common).len()
    );
}

/// `SdfCategory::count()` is a hand-written table; count the categories of one
/// node per variant so a new variant cannot leave it stale (4.0.0 added
/// `MetricBall` / `MetricBlend` and the table was not updated).
#[test]
fn category_counts_match_one_node_per_variant() {
    let variants = enum_variants();
    let mut seen = std::collections::BTreeMap::new();
    for (_, node) in entries() {
        seen.entry(variant_of(&node))
            .or_insert_with(|| node.category());
    }
    assert_eq!(
        seen.len(),
        variants.len(),
        "corpus does not cover every variant, the counts below would be partial"
    );
    for cat in [
        SdfCategory::Primitive,
        SdfCategory::Operation,
        SdfCategory::Transform,
        SdfCategory::Modifier,
    ] {
        let measured = seen.values().filter(|c| **c == cat).count() as u32;
        assert_eq!(cat.count(), measured, "SdfCategory::{cat:?}::count()");
    }
    assert_eq!(SdfCategory::total() as usize, variants.len());
}

/// Variants whose tree evaluator returns the child's distance by definition, so
/// forwarding the child is the faithful emit.
const DISTANCE_TRANSPARENT: [&str; 3] = ["Animated", "Pose", "WithMaterial"];

/// Every one-child variant except the distance-transparent ones has an entry
/// that changes the distance; otherwise the transpiler columns would compare
/// an identity with an identity (the corpus `projective_transform` alone read
/// `ok` while all three transpilers forwarded the child).
#[test]
fn every_one_child_variant_has_an_entry_that_changes_the_distance() {
    let mut one_child: BTreeMap<String, bool> = BTreeMap::new();
    for (_name, node) in entries() {
        if let Some(child) = common::corpus::single_child(&node) {
            *one_child.entry(variant_of(&node)).or_default() |= changes_distance(&node, &child);
        }
    }
    // one entry per `child: Arc<Self>` field of the enum
    let declared =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/types/mod.rs"))
            .expect("read src/types/mod.rs")
            .matches("child: Arc<Self>")
            .count();
    assert!(
        declared >= 30,
        "read only {declared} one-child variants from src/types/mod.rs"
    );
    assert_eq!(
        one_child.len(),
        declared,
        "the serde child reader found {} one-child variants, the enum declares {declared}: {:?}",
        one_child.len(),
        one_child.keys().collect::<Vec<_>>()
    );
    let trivial: Vec<&String> = one_child
        .iter()
        .filter(|(v, changes)| !**changes && !DISTANCE_TRANSPARENT.contains(&v.as_str()))
        .map(|(v, _)| v)
        .collect();
    assert!(
        trivial.is_empty(),
        "one-child variants whose every entry leaves the distance unchanged \
         (add a non-trivial entry): {trivial:?}"
    );
    for v in DISTANCE_TRANSPARENT {
        assert_eq!(
            one_child.get(v),
            Some(&false),
            "{v} is not distance-transparent"
        );
    }
}

/// No transpiler forwards the child of a node that changes the distance while
/// `shader_unsupported_nodes` says the node is supported.
#[cfg(all(feature = "glsl", feature = "gpu", feature = "hlsl"))]
#[test]
fn no_transpiler_silently_forwards_a_child() {
    use alice_sdf::compiled::shader_unsupported_nodes;
    type Emit = fn(&SdfNode) -> Option<String>;
    let langs: [(&str, Emit); 3] = [
        ("glsl", glsl_emit),
        ("wgsl", wgsl_emit),
        ("hlsl", hlsl_emit),
    ];
    let mut lies = Vec::new();
    let mut checked = 0usize;
    for (name, node) in entries() {
        let Some(child) = common::corpus::single_child(&node) else {
            continue;
        };
        if !changes_distance(&node, &child) {
            continue;
        }
        checked += 1;
        for (lang, emit) in langs {
            let text = emit(&node);
            assert_eq!(
                text.is_none(),
                !shader_unsupported_nodes(&node).is_empty(),
                "{name}: {lang} refuses exactly the nodes reported as without shader text"
            );
            if text.is_some() && text == emit(&child) {
                lies.push(format!("{name}: {lang} forwards the child unchanged"));
            }
        }
    }
    assert!(
        checked >= 40,
        "only {checked} one-child entries change the distance"
    );
    assert!(
        lies.is_empty(),
        "transpilers forward the child of a node they report as supported:\n  {}",
        lies.join("\n  ")
    );
}

/// One public way from a tree to shader text or a GPU: its name, whether its
/// refusal can carry the node's name, and the call (`Err` with the refusal's text)
#[cfg(any(feature = "glsl", feature = "gpu", feature = "hlsl", feature = "rust"))]
type Way = (&'static str, bool, fn(&SdfNode) -> Result<(), String>);

/// The Nanite material export through `export`: a refusal that touched a file is reported as such
#[cfg(feature = "hlsl")]
fn nanite_way(
    export: impl Fn(&SdfNode, &std::path::Path) -> Result<(), alice_sdf::io::IoError>,
    node: &SdfNode,
) -> Result<(), String> {
    let dir = temp::TempDir::new("alice_sdf_refused_material");
    let (new, old) = (dir.join("new.usf"), dir.join("old.usf"));
    std::fs::write(&old, "kept").expect("write the older file");
    let text = match (export(node, &new), export(node, &old)) {
        (Err(e), Err(_)) => e.to_string(),
        _ => return Ok(()),
    };
    if new.exists() {
        return Err("left a file behind".to_owned());
    }
    if std::fs::read(&old).expect("read the older file") != b"kept" {
        return Err("changed the older file".to_owned());
    }
    Err(text)
}

#[cfg(all(
    feature = "ffi",
    any(feature = "glsl", feature = "gpu", feature = "hlsl")
))]
mod c_abi {
    use alice_sdf::ffi::{SdfHandle, SdfResult, StringResult};
    use alice_sdf::prelude::*;
    use std::os::raw::c_char;

    extern "C" {
        fn alice_sdf_load(path: *const c_char) -> SdfHandle;
        fn alice_sdf_free(node: SdfHandle);
        fn alice_sdf_free_string(s: *mut c_char);
        #[cfg(feature = "gpu")]
        pub fn alice_sdf_to_wgsl(node: SdfHandle) -> StringResult;
        #[cfg(feature = "hlsl")]
        pub fn alice_sdf_to_hlsl(node: SdfHandle) -> StringResult;
        #[cfg(feature = "glsl")]
        pub fn alice_sdf_to_glsl(node: SdfHandle) -> StringResult;
    }

    /// `emit` on `node`, which reaches the C ABI through a saved file (the ABI has no
    /// constructor for every node)
    pub fn way(
        emit: unsafe extern "C" fn(SdfHandle) -> StringResult,
        node: &SdfNode,
    ) -> Result<(), String> {
        let dir = super::temp::TempDir::new("alice_sdf_refused_c_abi");
        let path = dir.join("tree.asdf.json");
        alice_sdf::save(&SdfTree::new(node.clone()), &path).expect("save the tree");
        let c_path = std::ffi::CString::new(path.to_str().expect("a UTF-8 path")).expect("no NUL");
        alice_sdf::ffi::clear_last_error();
        // SAFETY: `c_path` is a NUL-terminated string that outlives the call; the handle is used
        // while it is registered and freed once; the string is the callee's own or null
        let result = unsafe {
            let handle = alice_sdf_load(c_path.as_ptr());
            assert!(!handle.is_null(), "the saved tree loads");
            let r = emit(handle);
            alice_sdf_free(handle);
            alice_sdf_free_string(r.data);
            r.result
        };
        match result {
            SdfResult::Ok => Ok(()),
            SdfResult::CompileError => Err(alice_sdf::ffi::take_last_error().unwrap_or_default()),
            other => Err(format!("{other:?} instead of CompileError")),
        }
    }
}

/// The result of a way: `Err` with the refusal's text
#[cfg(any(feature = "glsl", feature = "gpu", feature = "hlsl", feature = "rust"))]
fn text<T, E: std::fmt::Display>(r: Result<T, E>) -> Result<(), String> {
    r.map(drop).map_err(|e| e.to_string())
}

/// `SceneShaderBuilder::try_build` in one language (an `Option`, so its refusal has no text)
#[cfg(any(feature = "glsl", feature = "gpu", feature = "hlsl"))]
fn scene(node: &SdfNode, language: ShaderLanguage) -> Result<(), String> {
    SceneShaderBuilder::new(node, language)
        .try_build()
        .map(drop)
        .ok_or_else(|| "none".to_owned())
}

#[cfg(feature = "gpu")]
fn gpu_ways(out: &mut Vec<Way>) {
    use alice_sdf::compiled::{CompiledSdf, GpuEvaluator, InstancedSdf, TranspileMode, WgslShader};
    use alice_sdf::mesh::gpu_marching_cubes::{gpu_marching_cubes, GpuMarchingCubesConfig};
    const M: TranspileMode = TranspileMode::Hardcoded;
    out.push(("WgslShader::try_transpile", true, |n| {
        text(WgslShader::try_transpile(n, M))
    }));
    out.push(("WgslShader::try_transpile_with_node_data", true, |n| {
        text(WgslShader::try_transpile_with_node_data(n, M))
    }));
    out.push((
        "WgslShader::try_transpile_with_node_data_checked",
        true,
        |n| text(WgslShader::try_transpile_with_node_data_checked(n, M)),
    ));
    out.push(("WgslShader::try_transpile_union_skip_count", true, |n| {
        text(WgslShader::try_transpile_union_skip_count(n, M))
    }));
    out.push(("WgslShader::transpile_with_rest_point", true, |n| {
        text(WgslShader::transpile_with_rest_point(n, M))
    }));
    // the evaluators refuse before they request a device, so no GPU is needed
    out.push(("GpuEvaluator::new", true, |n| text(GpuEvaluator::new(n))));
    out.push(("GpuEvaluator::new_checked", true, |n| {
        text(GpuEvaluator::new_checked(n))
    }));
    out.push(("GpuEvaluator::new_async", true, |n| {
        text(pollster::block_on(GpuEvaluator::new_async(n)))
    }));
    out.push(("GpuEvaluator::new_dynamic", true, |n| {
        text(GpuEvaluator::new_dynamic(n))
    }));
    out.push(("gpu_marching_cubes", true, |n| {
        let config = GpuMarchingCubesConfig::default();
        text(gpu_marching_cubes(
            n,
            Vec3::splat(-1.0),
            Vec3::splat(1.0),
            &config,
        ))
    }));
    out.push(("InstancedSdf::gpu_instance_limit", true, |n| {
        text(InstancedSdf::gpu_instance_limit(n))
    }));
    out.push(("InstancedSdf::try_to_instanced_wgsl", true, |n| {
        text(InstancedSdf::try_to_instanced_wgsl(n))
    }));
    out.push(("InstancedSdf::instance_upload_for", true, |n| {
        let held = InstancedSdf::new(CompiledSdf::compile(&SdfNode::sphere(0.3)));
        text(held.instance_upload_for(n))
    }));
    out.push(("SceneShaderBuilder::try_build (WGSL)", false, |n| {
        scene(n, ShaderLanguage::Wgsl)
    }));
}

#[cfg(feature = "volume")]
fn volume_ways(out: &mut Vec<Way>) {
    use alice_sdf::volume::gpu_bake::{gpu_bake_volume, gpu_bake_volume_with_normals};
    use alice_sdf::volume::BakeConfig;
    out.push(("gpu_bake_volume", true, |n| {
        text(gpu_bake_volume(n, &BakeConfig::default()))
    }));
    out.push(("gpu_bake_volume_with_normals", true, |n| {
        text(gpu_bake_volume_with_normals(
            n,
            &BakeConfig::default(),
            1e-3,
        ))
    }));
}

#[cfg(feature = "glsl")]
fn glsl_ways(out: &mut Vec<Way>) {
    use alice_sdf::compiled::glsl::{GlslShader, GlslTranspileMode};
    const M: GlslTranspileMode = GlslTranspileMode::Hardcoded;
    out.push(("GlslShader::try_transpile", true, |n| {
        text(GlslShader::try_transpile(n, M))
    }));
    out.push(("GlslShader::try_transpile_with_version", true, |n| {
        text(GlslShader::try_transpile_with_version(n, M, 330))
    }));
    out.push(("GlslShader::try_transpile_with_scale", true, |n| {
        text(GlslShader::try_transpile_with_scale(n, M))
    }));
    out.push(("GlslShader::try_transpile_with_live_pull", true, |n| {
        text(GlslShader::try_transpile_with_live_pull(n))
    }));
    out.push(("SceneShaderBuilder::try_build (GLSL)", false, |n| {
        scene(n, ShaderLanguage::Glsl)
    }));
}

#[cfg(feature = "hlsl")]
fn hlsl_ways(out: &mut Vec<Way>) {
    use alice_sdf::compiled::hlsl::{HlslShader, HlslTranspileMode};
    use alice_sdf::io::nanite::{
        export_nanite_hlsl_material, export_nanite_hlsl_material_with_provenance,
    };
    const M: HlslTranspileMode = HlslTranspileMode::Hardcoded;
    out.push(("HlslShader::try_transpile", true, |n| {
        text(HlslShader::try_transpile(n, M))
    }));
    out.push(("HlslShader::try_transpile_checked", true, |n| {
        text(HlslShader::try_transpile_checked(n, M))
    }));
    out.push(("SceneShaderBuilder::try_build (HLSL)", false, |n| {
        scene(n, ShaderLanguage::Hlsl)
    }));
    out.push(("export_nanite_hlsl_material", true, |n| {
        nanite_way(|n, p| export_nanite_hlsl_material(n, p), n)
    }));
    out.push(("export_nanite_hlsl_material_with_provenance", true, |n| {
        let id = alice_sdf::provenance::Provenance::sdf();
        nanite_way(
            |n, p| export_nanite_hlsl_material_with_provenance(n, p, &id),
            n,
        )
    }));
}

#[cfg(feature = "rust")]
fn rust_ways(out: &mut Vec<Way>) {
    use alice_sdf::compiled::{RustSource, RustTranspileOptions};
    out.push(("RustSource::transpile", true, |n| {
        text(RustSource::transpile(n))
    }));
    out.push(("RustSource::transpile_with", true, |n| {
        text(RustSource::transpile_with(
            n,
            &RustTranspileOptions::default(),
        ))
    }));
}

/// Every [`Way`] of this build
#[cfg(any(feature = "glsl", feature = "gpu", feature = "hlsl", feature = "rust"))]
fn ways() -> Vec<Way> {
    let mut out: Vec<Way> = Vec::new();
    #[cfg(feature = "gpu")]
    gpu_ways(&mut out);
    #[cfg(feature = "volume")]
    volume_ways(&mut out);
    #[cfg(feature = "glsl")]
    glsl_ways(&mut out);
    #[cfg(feature = "hlsl")]
    hlsl_ways(&mut out);
    #[cfg(feature = "rust")]
    rust_ways(&mut out);
    #[cfg(feature = "msl")]
    out.push(("MslShader::transpile", true, |n| {
        use alice_sdf::compiled::{msl::MslShader, TranspileMode};
        text(MslShader::transpile(n, TranspileMode::Hardcoded))
    }));
    #[cfg(all(feature = "ffi", feature = "gpu"))]
    out.push(("alice_sdf_to_wgsl", true, |n| {
        c_abi::way(c_abi::alice_sdf_to_wgsl, n)
    }));
    #[cfg(all(feature = "ffi", feature = "hlsl"))]
    out.push(("alice_sdf_to_hlsl", true, |n| {
        c_abi::way(c_abi::alice_sdf_to_hlsl, n)
    }));
    #[cfg(all(feature = "ffi", feature = "glsl"))]
    out.push(("alice_sdf_to_glsl", true, |n| {
        c_abi::way(c_abi::alice_sdf_to_glsl, n)
    }));
    out
}

/// Every tree of the two tests below: (the node's name, where it stands, the tree). The nodes are the
/// ones whose shader cells are `err` in the committed ledger, each built here; none of the names comes
/// from the transpilers' own list.
#[cfg(any(feature = "glsl", feature = "gpu", feature = "hlsl", feature = "rust"))]
fn trees_without_shader_text() -> Vec<(String, &'static str, SdfNode)> {
    use std::collections::BTreeSet;
    let nodes: Vec<(String, SdfNode)> = without_bytecode()
        .into_iter()
        .map(|(_, n)| (variant_of(&n), n))
        .collect();
    let built: BTreeSet<&str> = nodes.iter().map(|(n, _)| n.as_str()).collect();
    let shader_cells: Vec<usize> = (0..NCOL)
        .filter(|&i| matches!(COLUMNS[i], "msl" | "glsl" | "wgsl" | "hlsl"))
        .collect();
    assert_eq!(shader_cells.len(), 4, "the ledger's shader columns");
    let ledger = parse_ledger(include_str!("../docs/node-support.md"));
    let refused: BTreeSet<&str> = ledger
        .iter()
        .filter(|(_, cells)| shader_cells.iter().any(|&i| cells[i] == "err"))
        .map(|(name, _)| name.as_str())
        .collect();
    assert!(!refused.is_empty(), "no node is refused in the ledger");
    assert_eq!(
        built, refused,
        "one tree here per node the ledger records as refused"
    );
    nodes
        .into_iter()
        .flat_map(|(name, node)| {
            let child = SdfNode::sphere(0.3).union(node.clone());
            [(name.clone(), "root", node), (name, "child", child)]
        })
        .collect()
}

/// A tree with a node that has no shader text is refused by every public way that returns a
/// `Result` or an `Option`, as the root and as a child of a union: no panic, and the node's name in
/// the refusal wherever its type carries text.
#[cfg(any(feature = "glsl", feature = "gpu", feature = "hlsl", feature = "rust"))]
#[test]
fn every_way_that_can_refuse_refuses_a_tree_without_shader_text() {
    let trees = trees_without_shader_text();
    let ways = ways();
    assert!(!ways.is_empty(), "no way to shader text in this build");
    if cfg!(all(
        feature = "msl",
        feature = "glsl",
        feature = "hlsl",
        feature = "rust",
        feature = "ffi",
        feature = "volume"
    )) {
        assert_eq!(ways.len(), 32, "a way was added or dropped");
    }
    let mut wrong = Vec::new();
    let mut calls = 0usize;
    for (name, place, tree) in &trees {
        for (way, carries_name, call) in &ways {
            calls += 1;
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| call(tree))) {
                Err(_) => wrong.push(format!("{way}: panicked for {name} ({place})")),
                Ok(Ok(())) => wrong.push(format!("{way}: took {name} ({place})")),
                Ok(Err(text)) if *carries_name && !text.contains(name.as_str()) => {
                    wrong.push(format!("{way}: {name} ({place}) not named: {text}"));
                }
                Ok(Err(_)) => {}
            }
        }
    }
    assert!(calls > 0 && calls == trees.len() * ways.len());
    assert!(
        wrong.is_empty(),
        "{} of {calls} calls:\n  {}",
        wrong.len(),
        wrong.join("\n  ")
    );
    println!("{} ways x {} trees refused", ways.len(), trees.len());

    // the ways whose refusal says nothing do build a tree with shader text
    for (way, _, call) in ways.iter().filter(|w| !w.1) {
        assert_eq!(call(&SdfNode::sphere(0.3)), Ok(()), "{way}: a sphere");
    }
}

/// One public way that returns shader text directly: its name and the call
#[cfg(any(feature = "glsl", feature = "gpu", feature = "hlsl"))]
type PlainWay = (&'static str, fn(&SdfNode) -> String);

/// Every [`PlainWay`] of this build
#[cfg(any(feature = "glsl", feature = "gpu", feature = "hlsl"))]
fn plain_ways() -> Vec<PlainWay> {
    let mut out: Vec<PlainWay> = Vec::new();
    #[cfg(feature = "gpu")]
    {
        use alice_sdf::compiled::{InstancedSdf, TranspileMode, WgslShader};
        const M: TranspileMode = TranspileMode::Hardcoded;
        let wgsl: [PlainWay; 7] = [
            ("WgslShader::transpile", |n| {
                WgslShader::transpile(n, M).source
            }),
            ("WgslShader::transpile_with_node_data", |n| {
                WgslShader::transpile_with_node_data(n, M).source
            }),
            ("WgslShader::transpile_with_union_bounds", |n| {
                WgslShader::transpile_with_union_bounds(n, M).source
            }),
            ("WgslShader::transpile_union_skip_count", |n| {
                WgslShader::transpile_union_skip_count(n, M).source
            }),
            // empty text for a tree without a material, so the tree carries one
            ("WgslShader::transpile_material", |n| {
                WgslShader::transpile_material(&n.clone().with_material(1), M)
            }),
            (
                "InstancedSdf::to_instanced_wgsl",
                InstancedSdf::to_instanced_wgsl,
            ),
            ("SceneShaderBuilder::build (WGSL)", |n| {
                SceneShaderBuilder::new(n, ShaderLanguage::Wgsl).build()
            }),
        ];
        out.extend(wgsl);
    }
    #[cfg(feature = "glsl")]
    {
        use alice_sdf::compiled::glsl::{GlslShader, GlslTranspileMode};
        const M: GlslTranspileMode = GlslTranspileMode::Hardcoded;
        let glsl: [PlainWay; 5] = [
            ("GlslShader::transpile", |n| {
                GlslShader::transpile(n, M).source
            }),
            ("GlslShader::transpile_with_version", |n| {
                GlslShader::transpile_with_version(n, M, 330).source
            }),
            ("GlslShader::transpile_with_scale", |n| {
                GlslShader::transpile_with_scale(n, M).source
            }),
            ("GlslShader::transpile_with_live_pull", |n| {
                GlslShader::transpile_with_live_pull(n).source
            }),
            ("SceneShaderBuilder::build (GLSL)", |n| {
                SceneShaderBuilder::new(n, ShaderLanguage::Glsl).build()
            }),
        ];
        out.extend(glsl);
    }
    #[cfg(feature = "hlsl")]
    {
        use alice_sdf::compiled::hlsl::{HlslShader, HlslTranspileMode};
        let hlsl: [PlainWay; 2] = [
            ("HlslShader::transpile", |n| {
                HlslShader::transpile(n, HlslTranspileMode::Hardcoded).source
            }),
            ("SceneShaderBuilder::build (HLSL)", |n| {
                SceneShaderBuilder::new(n, ShaderLanguage::Hlsl).build()
            }),
        ];
        out.extend(hlsl);
    }
    out
}

/// A public way that returns shader text directly cannot refuse, so for a tree with a node that has
/// no shader text it panics with the node's name: none of them writes a value in the node's place.
#[cfg(any(feature = "glsl", feature = "gpu", feature = "hlsl"))]
#[test]
fn every_plain_way_names_a_node_without_shader_text() {
    let trees = trees_without_shader_text();
    let ways = plain_ways();
    assert!(!ways.is_empty(), "no way to shader text in this build");
    if cfg!(all(feature = "gpu", feature = "glsl", feature = "hlsl")) {
        assert_eq!(ways.len(), 14, "a way was added or dropped");
    }
    let mut wrong = Vec::new();
    let mut calls = 0usize;
    for (name, place, tree) in &trees {
        for (way, call) in &ways {
            calls += 1;
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| call(tree))) {
                Ok(_) => wrong.push(format!("{way}: wrote a text for {name} ({place})")),
                Err(payload) => {
                    let text = payload
                        .downcast_ref::<String>()
                        .map_or("(no text)", String::as_str);
                    if !text.contains(name.as_str()) {
                        wrong.push(format!("{way}: {name} ({place}) not named: {text}"));
                    }
                }
            }
        }
    }
    assert!(calls > 0 && calls == trees.len() * ways.len());
    assert!(
        wrong.is_empty(),
        "{} of {calls} calls:\n  {}",
        wrong.len(),
        wrong.join("\n  ")
    );
    println!("{} plain ways x {} trees named", ways.len(), trees.len());

    // the same calls on a tree with shader text: a text, no panic
    for (way, call) in &ways {
        assert!(!call(&SdfNode::sphere(0.3)).is_empty(), "{way}: a sphere");
    }
}
