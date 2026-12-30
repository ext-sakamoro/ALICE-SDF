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
//! `profiled_bar_through` are recorded in `test_profiled_bar_oracle.rs` as well. The other rows were recorded with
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
