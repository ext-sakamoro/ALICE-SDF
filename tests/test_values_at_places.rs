//! Recorded values of stored trees at given places
//!
//! `tests/fixtures/values_at_places/` holds one tree per scene (`<scene>.json`, the tree JSON without an
//! identifier of the arithmetic, so it stays readable when that moves) and its places
//! (`<scene>.places`, `x y z` per line). `values.tsv` records the bits of every value. A program outside
//! this crate reads the same two files; this crate's values of a scene are also what
//! `cargo run --example values_at_places -- <scene>.json < <scene>.places` prints.
//!
//! Second sources: the 12 rows of `smooth_blend_soft_fifth` were worked out apart from this crate, and so were the
//! 16 rows of `bent_section_stack_two_ends` (a round tube, the closed form with 40 digits), and 5 rows of
//! `profiled_bar_through` are recorded in `test_profiled_bar_oracle.rs` as well. The 12 rows of
//! `turn_and_nod_by_height`, the one scene with ellipsoids, were worked out from its numbers with 40 digits (the two
//! turns, the true distance to an ellipsoid, the cubic blend) and lie within `1e-7` of that.
//! It shows that these values are right, not that the ones recorded before the ellipsoid's search was mended were
//! wrong: those lie as close and differ in the rounding. The other rows were recorded with
//! this crate on one platform and have no second source: they hold the values fast, they don't show them right.
//!
//! The places of the scenes from `bars_twisted_to_a_stop` on were chosen so that a change of any number of the
//! tree that has an effect somewhere shows in at least one row.
//!
//! A row that is missing or differs is named with the value found, in the form of the table, all rows at once.
//!
//! Author: Moroya Sakamoto

use alice_sdf::io::load_asdf_json_unverified;
use alice_sdf::prelude::*;
use std::collections::BTreeMap;
use std::path::PathBuf;

const SCENES: [&str; 16] = [
    "smooth_blend_soft_fifth",
    "join_around_least_width",
    "branch_join",
    "profiled_bar_through",
    "profiled_bar_linear",
    "value_along_line",
    "bent_section_stack",
    "bars_twisted_to_a_stop",
    "join_around_swell",
    "join_around_bare",
    "add_by_place_fades",
    "turn_and_nod_by_height",
    "bent_section_stack_straight",
    "branch_join_no_swell",
    "branch_join_wide_cleft",
    "bent_section_stack_two_ends",
];

fn file(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/values_at_places")
        .join(name)
}

fn text(name: &str) -> String {
    std::fs::read_to_string(file(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn places(scene: &str) -> Vec<Vec3> {
    text(&format!("{scene}.places"))
        .lines()
        .map(|line| {
            let n: Vec<f32> = line
                .split_whitespace()
                .map(|v| v.parse().expect("a number"))
                .collect();
            let &[x, y, z] = n.as_slice() else {
                panic!("{scene}: a place is three numbers: {line:?}");
            };
            Vec3::new(x, y, z)
        })
        .collect()
}

/// The recorded bits by `<scene><TAB><place>`
fn recorded() -> BTreeMap<String, String> {
    let rows: Vec<(String, String)> = text("values.tsv")
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let (at, bits) = l.rsplit_once('\t').expect("scene<TAB>place<TAB>bits");
            (at.to_owned(), bits.to_owned())
        })
        .collect();
    let count = rows.len();
    let map: BTreeMap<String, String> = rows.into_iter().collect();
    assert_eq!(map.len(), count, "a row of values.tsv is there twice");
    map
}

#[test]
fn every_value_keeps_its_bits() {
    let mut table = recorded();
    let (mut compared, mut differ) = (0, Vec::new());
    for scene in SCENES {
        let (tree, _) = load_asdf_json_unverified(file(&format!("{scene}.json")))
            .unwrap_or_else(|e| panic!("{scene}: {e}"))
            .into_parts();
        let places = places(scene);
        assert!(places.len() >= 5, "{scene}: {} places", places.len());
        for (i, &p) in places.iter().enumerate() {
            let value = eval(&tree.root, p);
            let got = format!("0x{:08x}", value.to_bits());
            match table.remove(&format!("{scene}\t{i}")) {
                Some(want) if want == got => compared += 1,
                want => differ.push(format!(
                    "{scene}\t{i}\t{got}\t({value:e}, recorded {})",
                    want.as_deref().unwrap_or("nothing")
                )),
            }
        }
    }
    differ.extend(table.keys().map(|at| format!("{at}\trecorded, no place")));
    assert!(
        differ.is_empty(),
        "{compared} the same, {} differ:\n{}",
        differ.len(),
        differ.join("\n")
    );
    assert!(compared > 0, "nothing compared");
}

/// The largest number of patches a stack of sections looks at for one place, over the recorded scenes and a net of
/// places round each: a third of the limit at most, so the limit is far from every one of them
///
/// The number goes to the error stream itself, so it stands in the log of a run that passes
#[test]
fn the_recorded_stacks_stay_far_under_the_limit_of_patches() {
    use std::io::Write;
    const LIMIT: u64 = 1 << 24;
    let (mut stacks, mut read, mut most) = (0, 0_u32, (0, String::new()));
    for scene in SCENES {
        let (tree, _) = load_asdf_json_unverified(file(&format!("{scene}.json")))
            .unwrap_or_else(|e| panic!("{scene}: {e}"))
            .into_parts();
        let mut open = vec![&tree.root];
        while let Some(node) = open.pop() {
            open.extend(node.children());
            let SdfNode::BentSectionStack(stack) = node else {
                continue;
            };
            stacks += 1;
            // the scene's own places and a net that holds the middle line, where the most skin is equally near
            let net = (0..7).flat_map(|i| {
                (0..15).flat_map(move |j| {
                    (0..13).map(move |k| {
                        Vec3::new(0.5 * i as f32, -1.0 + 0.5 * j as f32, -3.0 + 0.5 * k as f32)
                    })
                })
            });
            for p in places(scene).into_iter().chain(net) {
                let got = stack.eval_counted(p);
                assert!(!got.stopped, "{scene}: stopped at {p}");
                assert_eq!(got.value.to_bits(), stack.eval(p).to_bits(), "{scene}: {p}");
                read += 1;
                if got.patches > most.0 {
                    most = (got.patches, format!("{scene} at {p}"));
                }
            }
        }
    }
    writeln!(
        std::io::stderr(),
        "most patches for one place: {} of {LIMIT} ({}), {stacks} stacks, {read} places",
        most.0,
        most.1
    )
    .expect("written");
    assert_eq!(stacks, 3, "one in each of three scenes");
    assert!(read > 3 * 1_365, "{read} places");
    assert!(most.0 <= LIMIT / 3, "{} patches: {}", most.0, most.1);
}

/// The places read the parts the scenes are there for: the value is not that of the operands alone
#[test]
fn the_joins_and_the_added_value_are_at_work() {
    let mut scenes = 0;
    for scene in SCENES {
        let (tree, _) = load_asdf_json_unverified(file(&format!("{scene}.json")))
            .unwrap_or_else(|e| panic!("{scene}: {e}"))
            .into_parts();
        let operands: Vec<&SdfNode> = match &tree.root {
            SdfNode::SmoothBlend { a, b, .. } | SdfNode::JoinAround { a, b, .. } => vec![a, b],
            SdfNode::BranchJoin {
                trunk, left, right, ..
            } => vec![trunk, left, right],
            SdfNode::AddByPlace { child, .. } => vec![child],
            _ => continue,
        };
        scenes += 1;
        let changed = places(scene)
            .iter()
            .filter(|&&p| {
                let plain = operands.iter().map(|n| eval(n, p)).fold(f32::MAX, f32::min);
                (eval(&tree.root, p) - plain).abs() > 1e-4
            })
            .count();
        assert!(
            changed >= 6,
            "{scene}: the value changes at {changed} places"
        );
    }
    assert_eq!(scenes, 9);
}
