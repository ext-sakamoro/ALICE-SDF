//! `SdfNode::children` and `SdfNode::nesting_depth`.
//!
//! Oracles: the enum's own declaration (each variant's `Arc<Self>` fields, read from
//! `src/types/mod.rs`), the definition of depth (a leaf is 1, a node is one more than its
//! deepest child), and field order (`a` before `b`, `inner` before `outer`).
//!
//! Author: Moroya Sakamoto

use std::collections::BTreeMap;

use alice_sdf::SdfNode;

const ENUM_SOURCE: &str = include_str!("../src/types/mod.rs");
const WALK_SOURCE: &str = include_str!("../src/types/drop.rs");

/// Variant name -> its `Arc<Self>` fields, in declaration order, from the enum's source.
fn declared_child_fields() -> BTreeMap<String, Vec<String>> {
    let start = ENUM_SOURCE.find("pub enum SdfNode {").expect("the enum");
    let body = &ENUM_SOURCE[start..];
    let body = &body[..body.find("\n}\n").expect("the enum's end")];
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut current: Option<String> = None;
    for line in body.lines().skip(1) {
        if let Some(rest) = line.strip_prefix("    ") {
            if rest.starts_with(|c: char| c.is_ascii_uppercase()) {
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                out.entry(name.clone()).or_default();
                current = Some(name);
                continue;
            }
        }
        if let (Some(v), Some((name, ty))) = (&current, line.trim().split_once(':')) {
            let ty = ty.trim().trim_end_matches(',');
            if ty == "Arc<Self>" || ty == "Arc<SdfNode>" {
                out.get_mut(v)
                    .expect("declared")
                    .push(name.trim().to_owned());
            }
        }
    }
    out
}

/// Variant name -> the fields the shared walk (`for_each_child!` in `src/types/drop.rs`)
/// binds in its pattern and passes to `visit`, from its source.
fn walked_child_fields(source: &str) -> BTreeMap<String, Vec<String>> {
    let start = source
        .find("macro_rules! for_each_child")
        .expect("the walk");
    let body = &source[start..];
    let body = &body[..body.find("\n    }};\n}").expect("the walk's end")];
    let mut out = BTreeMap::new();
    let mut pending: Vec<(String, Vec<String>)> = Vec::new();
    let mut open: Vec<(String, Vec<String>)> = Vec::new();
    let mut visited: Vec<String> = Vec::new();
    let close = |open: &mut Vec<(String, Vec<String>)>,
                 visited: &mut Vec<String>,
                 out: &mut BTreeMap<String, Vec<String>>| {
        for (name, bound) in open.drain(..) {
            let walked = bound.into_iter().filter(|f| visited.contains(f)).collect();
            out.insert(name, walked);
        }
        visited.clear();
    };
    // a pattern may stand on several lines: they are read as one
    let mut lines: Vec<String> = Vec::new();
    for line in body.lines().map(str::trim) {
        match lines.last_mut() {
            Some(l) if l.contains("Self::") && l.contains('{') && !l.contains('}') => {
                l.push(' ');
                l.push_str(line);
            }
            _ => lines.push(line.to_owned()),
        }
    }
    for line in &lines {
        let pat = line.trim_start_matches("| ");
        if let Some(rest) = pat.strip_prefix("Self::") {
            if !pending.is_empty() || open.is_empty() {
                // a new arm's patterns begin: the previous arm is complete
            }
            let name: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            let inner = rest[name.len()..]
                .trim()
                .trim_start_matches('{')
                .split('}')
                .next()
                .unwrap_or("");
            let fields = inner
                .split(',')
                .map(str::trim)
                .filter(|f| !f.is_empty() && *f != "..")
                .map(str::to_owned)
                .collect();
            pending.push((name, fields));
        }
        if line.contains("=>") {
            close(&mut open, &mut visited, &mut out);
            open = std::mem::take(&mut pending);
        }
        if let Some(arg) = line
            .strip_prefix("visit(")
            .and_then(|l| l.strip_suffix(");"))
        {
            visited.push(arg.to_owned());
        }
    }
    close(&mut open, &mut visited, &mut out);
    out
}

#[test]
fn every_variant_walks_exactly_its_child_fields() {
    let declared = declared_child_fields();
    let walked = walked_child_fields(WALK_SOURCE);
    assert!(declared.len() > 100, "read {} variants", declared.len());
    assert!(
        declared.values().filter(|f| !f.is_empty()).count() > 20,
        "variants with children: {}",
        declared.values().filter(|f| !f.is_empty()).count()
    );
    let mut wrong = Vec::new();
    for (name, fields) in &declared {
        match walked.get(name) {
            Some(w) if w == fields => {}
            Some(w) => wrong.push(format!("{name}: declares {fields:?}, walks {w:?}")),
            None => wrong.push(format!("{name}: not in the walk")),
        }
    }
    for name in walked.keys() {
        if !declared.contains_key(name) {
            wrong.push(format!("{name}: walked but not declared"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The reader itself: a pattern on several lines gives its fields, and a visit left out of such an arm
/// is missing in what it reads
#[test]
fn a_visit_left_out_is_read_as_missing() {
    let arm = "visit(trunk);\n                visit(left);\n                visit(right);\n";
    assert_eq!(WALK_SOURCE.matches(arm).count(), 1);
    assert!(
        WALK_SOURCE.contains("Self::BranchJoin {\n"),
        "no pattern on several lines left to read"
    );
    for (dropped, rest) in [
        ("trunk", ["left", "right"]),
        ("left", ["trunk", "right"]),
        ("right", ["trunk", "left"]),
    ] {
        let short = arm.replacen(&format!("visit({dropped});"), "", 1);
        let walked = walked_child_fields(&WALK_SOURCE.replacen(arm, &short, 1));
        assert_eq!(walked["BranchJoin"], rest, "without visit({dropped})");
    }
}

#[test]
fn children_come_in_field_order() {
    let a = SdfNode::sphere(1.0);
    let b = SdfNode::sphere(2.0);
    let shown = |n: &SdfNode| -> Vec<String> { n.children().map(|k| format!("{k:?}")).collect() };

    let u = a.clone().union(b.clone());
    assert_eq!(shown(&u), vec![format!("{a:?}"), format!("{b:?}")]);

    let m = SdfNode::metric_blend(a.clone(), b.clone(), glam::Vec3::ZERO, 1.0, 0.1);
    assert_eq!(shown(&m), vec![format!("{a:?}"), format!("{b:?}")]);

    let t = a.clone().translate(1.0, 0.0, 0.0);
    assert_eq!(shown(&t), vec![format!("{a:?}")]);
    assert!(shown(&a).is_empty());
}

fn nested(levels: usize) -> SdfNode {
    let mut node = SdfNode::sphere(1.0);
    for _ in 0..levels {
        node = node.translate(0.0, 0.0, 1.0);
    }
    node
}

fn on_stack<T: Send + 'static>(stack: usize, f: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new()
        .stack_size(stack)
        .spawn(f)
        .expect("a thread")
        .join()
        .expect("no panic")
}

/// A chain of `n` translations around a sphere is `n + 1` deep, counted on an 8 MiB thread
/// (a default main thread) at every size: the count does not use the native stack.
#[test]
fn the_depth_of_a_chain_is_its_length_on_a_default_stack() {
    for n in [0, 1, 2, 10, 1_000, 100_000] {
        let depth = on_stack(8 << 20, move || nested(n).nesting_depth());
        assert_eq!(depth, n + 1, "{n}");
    }
}

/// The longest path counts, whichever side it is on.
#[test]
fn the_depth_follows_the_deepest_branch() {
    let shallow = SdfNode::sphere(1.0);
    let deep = nested(7);
    assert_eq!(shallow.clone().union(deep.clone()).nesting_depth(), 9);
    assert_eq!(deep.union(shallow).nesting_depth(), 9);
}

/// Each level unions two copies of the level below; a copy shares its children, so 64
/// levels are about 130 distinct nodes and 2^64 paths. The depth is 65, counted without
/// walking every path (this test would not finish otherwise).
#[test]
fn a_shared_subtree_is_counted_by_depth_not_by_paths() {
    let mut node = SdfNode::sphere(1.0);
    for _ in 0..64 {
        node = node.clone().union(node);
    }
    assert_eq!(node.nesting_depth(), 65);
}
