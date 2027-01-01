//! `alice_sdf::SDF_SEMANTICS_ID`: what it folds, and that it moves with each entry
//! (ALICE-Law G6)
//!
//! The expected values come from the sources the entries pin: the golden table is read
//! from `tests/test_det_golden.rs`, the rule entries are the SHA-256 of their text, and
//! each det-math entry is the resolved crate's identifier of that function. The fold is
//! written out here.

use alice_det_math::SemanticsCheck;
use alice_sdf::semantics::{MAX_MIN_RULE, MUL_ADD_RULE, SDF_SEMANTICS_PINS};
use alice_sdf::{
    check_sdf_semantics, DET_MATH_FUNCTIONS, DET_MATH_PINS, PREVIOUS_SDF_SEMANTICS_IDS,
    SDF_SEMANTICS_BY_DET_MATH, SDF_SEMANTICS_ID,
};
use sha2::{Digest, Sha256};

const GOLDEN_SOURCE: &str = include_str!("test_det_golden.rs");
// each alice-det-math function the crate calls folded as its own entry; no earlier identifier is
// reproduced: an ellipsoid has other values beside its middle plane than under `443238e4…`, and the
// repeat_finite fix moved three golden rows before that, see `ROWS_MOVED_AFTER_D7389231`
const RECORDED_HEX: &str = "561deadcee214c39d57e5dcba4121ccd3c214fd8ec50846a74732cc7eb33b6d6";

/// The alice-det-math entry of the generations that folded it whole: its 0.5.2 at 2d01c63f
/// identifier
const DET_MATH_2D01C63F: &str = "a2a11b9b826227fa7a9ed8ab2c1ce63dbb07ad4c39aa2c46a363ddea6b47dbe9";

/// The golden rows added after `ad04549c…`: new nodes, no row of that build changed
const ROWS_ADDED_AFTER_AD04549C: &[&str] = &["grid_warp", "pose"];

/// The golden rows added after `0f6ffc20…` (and so after every earlier identifier): the lofts and
/// the section stacks, new nodes, no row of that build changed
const ROWS_ADDED_AFTER_0F6FFC20: &[&str] = &[
    "loft",
    "loft_curves",
    "loft_faded",
    "loft_nofade",
    "section_stack",
    "smooth_section_stack",
];

/// The golden rows added after `72277bd6…` (and so after every earlier identifier): the
/// smooth blends (circular / quartic / sigmoid kernel × union / intersection / subtraction),
/// new nodes, no row of that build changed
const ROWS_ADDED_AFTER_72277BD6: &[&str] = &[
    "smooth_blend_circular_union",
    "smooth_blend_circular_intersection",
    "smooth_blend_circular_subtract",
    "smooth_blend_quartic_union",
    "smooth_blend_quartic_intersection",
    "smooth_blend_quartic_subtract",
    "smooth_blend_sigmoid_union",
    "smooth_blend_sigmoid_intersection",
    "smooth_blend_sigmoid_subtract",
];

/// The golden rows added after `d2d2f0df…` (and so after every earlier identifier): the band of
/// the heightmap face blend, sampled across the face ties
const ROWS_ADDED_AFTER_D2D2F0DF: &[&str] = &["heightmap_face_tie_band"];

/// The golden rows whose bits moved after `d2d2f0df…`, with the hash they had then: the heightmap
/// displacement blends the faces within 1/16 of the dominant component, and the shared point grid
/// holds axis ties. Every earlier identifier saw these rows with the old hash
const ROWS_MOVED_AFTER_D2D2F0DF: &[(&str, &str)] = &[(
    "heightmap_displacement",
    "ed9247293c2854118bdc2d56615ba5efdf65dadcfeaa9160ef767b27a03cd600",
)];

/// The golden rows added after `dca9b092…` (and so after every earlier identifier): the bell pull,
/// a new node; no row moved then (the repeat_finite fix moved rows later)
const ROWS_ADDED_AFTER_DCA9B092: &[&str] = &["bell_pull"];

/// The golden rows added after `db7ff4a4…` (and so after every earlier identifier): the cell
/// repetition, a new node; no row moved then (the repeat_finite fix moved rows later)
const ROWS_ADDED_AFTER_DB7FF4A4: &[&str] = &[
    "repeat_cells_mirror",
    "repeat_cells_finite_mirror",
    "repeat_cells_finite_plain",
];

/// The golden rows whose bits moved after `d7389231…`, with the hash they had then: a finite
/// repetition clamps its cell index to ±floor(count/2) (whole copies on the lattice), so an odd
/// count no longer draws the half-children at ±(count/2)·spacing. Every earlier identifier saw these
/// rows with the old hash; `golden_before` puts them back for every earlier build
const ROWS_MOVED_AFTER_D7389231: &[(&str, &str)] = &[
    (
        "repeat_finite",
        "fa7823d2ce3fe10f023d8b7569155d1402ca4f04b5e2386c587f291c63e39301",
    ),
    (
        "repeat_finite_tie_translate",
        "edf9aa7adee9e4629a5fd5a7d1b9046a22ace79e04cf617609b9635378c399b1",
    ),
    (
        "repeat_finite_offset",
        "acd98d6c0894cd2f19831a1d9f17b577b189850d682115915f4597847698a162",
    ),
];

/// The golden rows added after `443238e4…` (and so after every earlier identifier): the cubic
/// kernel of the smooth blends, the quadratic one with a soft end, the lengths added to a join's
/// width, the bars, and the ellipsoid beside its middle plane
const ROWS_ADDED_AFTER_443238E4: &[&str] = &[
    "smooth_blend_cubic_union",
    "smooth_blend_cubic_intersection",
    "smooth_blend_cubic_subtract",
    "smooth_blend_quadratic_soft_fifth_union",
    "smooth_blend_quadratic_soft_fifth_intersection",
    "smooth_blend_quadratic_soft_fifth_subtract",
    "branch_join_added_length_sides",
    "branch_join_added_length_cleft",
    "join_around_added_length",
    "profiled_bar_one_place",
    "profiled_bar_one_place_stretched",
    "profiled_bar_straight",
    "profiled_bar_straight_eased",
    "profiled_bar_flattening_eased",
    "join_around_least_width_and_swell",
    "twist_stop_no_angle",
    "ellipsoid_beside_middle_plane",
];

/// The golden rows added after `338e6630…` (and so after every earlier identifier): the soft far form of the bent
/// section stack and the round bottom of a join whose width closes, no row of that build changed
const ROWS_ADDED_AFTER_338E6630: &[&str] =
    &["bent_section_stack_soft_far", "join_around_round_bottom"];

/// The golden row whose bits moved after `443238e4…`, with the hash it had then: the root search of the
/// exact ellipsoid is mended close to the plane at right angles to its smallest half axis. This row's places
/// aren't close to it: 41 of the 577 differ, by at most 6 last places (2.4e-7), as the root is now rounded in
/// another form. Every earlier identifier saw the row with the old hash; `golden_then` puts it back for all of
/// them. The places beside that plane are the row `ellipsoid_beside_middle_plane`, which no earlier build had
const ROWS_MOVED_AFTER_443238E4: &[(&str, &str)] = &[(
    "ellipsoid",
    "36b81d6f2e5f6c019d6fa4ed6331b52ae953ec1bd4473696730f8c7b4ebfd9b6",
)];

/// The alice-det-math functions folded since `443238e4…` (and so in no earlier identifier's fold)
const FUNCTIONS_ADDED_AFTER_443238E4: &[&str] = &["acos64", "hypot64", "powf64", "sin_cos64"];

/// The alice-det-math functions folded since `338e6630…`: the soft far form calls them
const FUNCTIONS_ADDED_AFTER_338E6630: &[&str] = &["exp64", "ln64"];

/// [`golden_then`] for a build before the repeat_finite fix, whose three rows go back as well
fn golden_before(added: &[&[&str]], moved: &[(&str, &str)]) -> [u8; 32] {
    let moved: Vec<(&str, &str)> = ROWS_MOVED_AFTER_D7389231
        .iter()
        .chain(moved)
        .copied()
        .collect();
    golden_then(added, &moved)
}

/// [`golden_of`] for `443238e4…` and every build before it: [`ROWS_ADDED_AFTER_338E6630`] always
/// among the added rows and [`ROWS_MOVED_AFTER_443238E4`] always among the moved ones
fn golden_then(added: &[&[&str]], moved: &[(&str, &str)]) -> [u8; 32] {
    let added: Vec<&[&str]> = std::iter::once(ROWS_ADDED_AFTER_338E6630)
        .chain(added.iter().copied())
        .collect();
    let moved: Vec<(&str, &str)> = ROWS_MOVED_AFTER_443238E4
        .iter()
        .chain(moved)
        .copied()
        .collect();
    golden_of(&added, &moved)
}

/// The golden table digest of an earlier build: without the rows named in `added` (each must be a
/// row of the table) and with each row in `moved` back at the hash it had then (each must be a row
/// whose hash now differs)
fn golden_of(added: &[&[&str]], moved: &[(&str, &str)]) -> [u8; 32] {
    let mut rows = golden_rows();
    for (name, then) in moved {
        let row = rows
            .iter_mut()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("moved row {name} is not a row"));
        assert_ne!(
            row.1, *then,
            "row {name} is listed as moved but has its old hash"
        );
        (*then).clone_into(&mut row.1);
    }
    let all = rows.len();
    let names: Vec<&str> = added.iter().flat_map(|l| l.iter().copied()).collect();
    rows.retain(|(n, _)| !names.contains(&n.as_str()));
    assert_eq!(rows.len() + names.len(), all, "every added row is a row");
    rows.sort();
    let canon = rows.iter().fold(String::new(), |mut s, (n, h)| {
        use std::fmt::Write;
        writeln!(s, "{n}={h}").expect("writing to a String");
        s
    });
    sha(canon.as_bytes())
}

fn sha(b: &[u8]) -> [u8; 32] {
    Sha256::digest(b).into()
}

fn hex(b: &[u8; 32]) -> String {
    b.iter().fold(String::new(), |mut s, x| {
        use std::fmt::Write;
        write!(s, "{x:02x}").expect("writing to a String");
        s
    })
}

fn fold(pins: &[(&str, [u8; 32])]) -> [u8; 32] {
    let mut sorted: Vec<_> = pins.to_vec();
    sorted.sort_by(|a, b| a.0.cmp(b.0));
    let mut h = Sha256::new();
    for (name, digest) in sorted {
        h.update((name.len() as u32).to_be_bytes());
        h.update(name.as_bytes());
        h.update(digest);
    }
    h.finalize().into()
}

/// (name, hash) rows of `GOLDEN` in tests/test_det_golden.rs
fn golden_rows() -> Vec<(String, String)> {
    let start = GOLDEN_SOURCE
        .find("const GOLDEN: &[(&str, &str)] = &[")
        .expect("the GOLDEN table");
    let body = &GOLDEN_SOURCE[start..];
    let body = &body[..body.find("];").expect("the end of the table")];
    let strings: Vec<&str> = body.split('"').skip(1).step_by(2).collect();
    assert_eq!(strings.len() % 2, 0, "rows of two strings");
    strings
        .chunks(2)
        .map(|c| (c[0].to_string(), c[1].to_string()))
        .collect()
}

fn unhex(s: &str) -> [u8; 32] {
    core::array::from_fn(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
}

/// The entries SDF_SEMANTICS_ID folds: SDF_SEMANTICS_PINS and one `det-math <function>` entry per
/// DET_MATH_PINS row
fn all_entries() -> Vec<(String, [u8; 32])> {
    let mut out: Vec<(String, [u8; 32])> = SDF_SEMANTICS_PINS
        .iter()
        .map(|&(n, d)| (n.to_owned(), d))
        .collect();
    out.extend(
        DET_MATH_PINS
            .iter()
            .map(|&(n, d)| (format!("det-math {n}"), d)),
    );
    out
}

/// [`entries_without`] for `443238e4…` and every build before it that folded function by function
fn entries_before(golden: [u8; 32]) -> Vec<(String, [u8; 32])> {
    entries_without(
        golden,
        &[
            FUNCTIONS_ADDED_AFTER_338E6630,
            FUNCTIONS_ADDED_AFTER_443238E4,
        ],
    )
}

/// The entries an earlier build folded one by one: this build's, with the golden pin `golden` and
/// without the functions added since (each must be an entry)
fn entries_without(golden: [u8; 32], added: &[&[&str]]) -> Vec<(String, [u8; 32])> {
    let added: Vec<String> = added
        .iter()
        .flat_map(|l| l.iter())
        .map(|f| format!("det-math {f}"))
        .collect();
    let mut entries = all_entries();
    let all = entries.len();
    entries.retain(|(n, _)| !added.contains(n));
    assert_eq!(
        entries.len() + added.len(),
        all,
        "every added function is an entry"
    );
    for (n, d) in &mut entries {
        if n.starts_with("golden ") {
            *d = golden;
        }
    }
    entries
}

fn fold_owned(entries: &[(String, [u8; 32])]) -> [u8; 32] {
    let pins: Vec<(&str, [u8; 32])> = entries.iter().map(|(n, d)| (n.as_str(), *d)).collect();
    fold(&pins)
}

/// SDF_SEMANTICS_PINS with the golden pin replaced by `golden` and the whole alice-det-math entry
/// of 2d01c63f: the fold of the generations before the per-function entries
fn whole_det_math_fold(golden: Option<[u8; 32]>) -> [u8; 32] {
    let mut pins: Vec<(&str, [u8; 32])> = SDF_SEMANTICS_PINS
        .iter()
        .map(|&(n, d)| match golden {
            Some(g) if n.starts_with("golden ") => (n, g),
            _ => (n, d),
        })
        .collect();
    pins.push(("alice-det-math", unhex(DET_MATH_2D01C63F)));
    fold(&pins)
}

fn pin(name: &str) -> [u8; 32] {
    SDF_SEMANTICS_PINS
        .iter()
        .find(|(n, _)| *n == name)
        .unwrap_or_else(|| panic!("no pin {name}"))
        .1
}

#[test]
fn every_entry_matches_its_source() {
    let mut rows = golden_rows();
    assert!(rows.len() >= 100, "read {} golden rows", rows.len());
    assert!(rows.iter().all(|(_, h)| h.len() == 64));
    rows.sort();
    let canon = rows.iter().fold(String::new(), |mut s, (n, h)| {
        use std::fmt::Write;
        writeln!(s, "{n}={h}").expect("writing to a String");
        s
    });
    assert_eq!(
        pin("golden tests/test_det_golden.rs GOLDEN"),
        sha(canon.as_bytes())
    );
    assert_eq!(pin("tag max / min rule"), sha(MAX_MIN_RULE.as_bytes()));
    assert_eq!(
        pin("tag Real::mul_add rounds twice"),
        sha(MUL_ADD_RULE.as_bytes())
    );
    assert_eq!(SDF_SEMANTICS_PINS.len(), 3);
}

/// One pin per alice-det-math function the crate calls, in the list's order, each the resolved
/// alice-det-math's own identifier of that function
#[test]
fn the_det_math_pins_are_the_resolved_function_identifiers() {
    let names: Vec<&str> = DET_MATH_PINS.iter().map(|(n, _)| *n).collect();
    assert_eq!(names, DET_MATH_FUNCTIONS);
    assert!(!DET_MATH_PINS.is_empty(), "compared nothing");
    for (name, pin) in DET_MATH_PINS {
        assert_eq!(*pin, alice_det_math::function_pin(name), "{name}");
    }
}

#[test]
fn the_identifier_is_the_fold_and_every_earlier_row_is_its_whole_det_math_fold() {
    assert!(!SDF_SEMANTICS_BY_DET_MATH.is_empty());
    for (det_math, id) in SDF_SEMANTICS_BY_DET_MATH {
        let golden = golden_before(
            &[
                ROWS_ADDED_AFTER_443238E4,
                ROWS_ADDED_AFTER_DB7FF4A4,
                ROWS_ADDED_AFTER_DCA9B092,
                ROWS_ADDED_AFTER_D2D2F0DF,
                ROWS_ADDED_AFTER_0F6FFC20,
                ROWS_ADDED_AFTER_72277BD6,
            ],
            ROWS_MOVED_AFTER_D2D2F0DF,
        );
        let mut pins: Vec<(&str, [u8; 32])> = SDF_SEMANTICS_PINS
            .iter()
            .map(|&(n, d)| {
                if n.starts_with("golden ") {
                    (n, golden)
                } else {
                    (n, d)
                }
            })
            .collect();
        pins.push(("alice-det-math", *det_math));
        assert_eq!(fold(&pins), *id, "row for {}", hex(det_math));
    }
    assert_eq!(SDF_SEMANTICS_ID, fold_owned(&all_entries()));
    assert_eq!(hex(&SDF_SEMANTICS_ID), RECORDED_HEX);
    assert_ne!(SDF_SEMANTICS_ID, alice_det_math::SEMANTICS_ID);
}

#[test]
fn the_identifier_moves_with_each_entry() {
    let entries = all_entries();
    assert_eq!(
        entries.len(),
        SDF_SEMANTICS_PINS.len() + DET_MATH_PINS.len()
    );
    for i in 0..entries.len() {
        let mut changed = entries.clone();
        changed[i].1[0] ^= 1;
        assert_ne!(fold_owned(&changed), SDF_SEMANTICS_ID, "{}", changed[i].0);
    }
}

#[test]
fn check_reads_this_identifier_and_refuses_the_earlier_ones() {
    assert_eq!(
        check_sdf_semantics(&SDF_SEMANTICS_ID),
        SemanticsCheck::Verified
    );
    // an ellipsoid has other values beside its middle plane than under `443238e4…`, and the
    // repeat_finite fix moved three golden rows before that; the stored form of two nodes has a field more than
    // under `338e6630…`: no earlier identifier names this build
    assert!(PREVIOUS_SDF_SEMANTICS_IDS.is_empty());
    // the identifiers earlier releases stamped (6e98f0be with alice-det-math 0.5.2 at 39507d1b,
    // 151079595 with 0.5.1 by 7.0.0, the det-math identifiers 6.0 / 6.1 exposed) are refused
    let mut refused = 0;
    for earlier in [
        ID_338E6630,
        ID_443238E4,
        ID_D7389231,
        ID_DB7FF4A4,
        ID_DCA9B092,
        ID_D2D2F0DF,
        ID_72277BD6,
        ID_0F6FFC20,
        ID_0F6C58D0,
        AD04549C,
        "6e98f0bed3f8691ca470ae2fe2c404c893856a3e3f6a9cda9d67528ae8074b37",
        "151079595c1e8d8fc661909bac7ea0dde0ba5a8b3ef500019d01c6af64defb69",
        "85e0884623b154a3b2b264374907b6cbac09307ca3f9a08339e48c567d3cb315",
        "135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000",
    ] {
        let id: [u8; 32] =
            core::array::from_fn(|i| u8::from_str_radix(&earlier[2 * i..2 * i + 2], 16).unwrap());
        assert_eq!(
            check_sdf_semantics(&id),
            SemanticsCheck::Mismatch,
            "{earlier}"
        );
        refused += 1;
    }
    assert_eq!(refused, 14);
    assert_eq!(check_sdf_semantics(&[0u8; 32]), SemanticsCheck::Mismatch);
}

/// The pins of `6e98f0be…` (alice-det-math 0.5.2 at 39507d1b), frozen as they were: the golden
/// table digest of that build, the two rule tags and its det-math entry
const PINS_6E98F0BE: &[(&str, &str)] = &[
    (
        "golden tests/test_det_golden.rs GOLDEN",
        "f13e0794beaee9943112db526bfe522eca30e77272647ebe20bea589d2484cf3",
    ),
    (
        "tag max / min rule",
        "f1afc99dfe0c89acaeb21672974f99532b90735aae6ade6c6f5e70cbf032a329",
    ),
    (
        "tag Real::mul_add rounds twice",
        "24aab83311c38b3d2de5aacaa4f3bb4e0ff5db6497ac3c4c9e74d993c29f1553",
    ),
    (
        "alice-det-math",
        "a2e46794a49b62730d8eb75d10e6dbfdd59d6562a985ae94c716fc637a57e3cf",
    ),
];

/// The golden windows added with alice-det-math 2d01c63f, as the 39507d1b build computes them
/// (recorded from that build with this file's `far_scenes`)
const WINDOWS_AT_39507D1B: &[(&str, &str)] = &[
    (
        "twist_plane_below_2_13",
        "7fd43fd5396e0bf562926b6705a47427baa60913aa30025f9b5d0dc5a9d832e0",
    ),
    (
        "twist_plane_from_2_13",
        "f100134c107aa2be3c924643c986cdca4799e8894c7674754491823577838350",
    ),
    (
        "infinite_cylinder_r0_normal",
        "a46ef0bdb3b688dfdf62392950f9a1b421e7f38bacd4f7c7db94bf8d9a9bb760",
    ),
    (
        "infinite_cylinder_r0_subnormal",
        "5341e6b2646979a70e57653007a1f310169421ec9bdd9f1a5648f75ade005af1",
    ),
];

/// `6e98f0be…` is no longer an identifier of this build, and the reason is exactly this
/// generation's changes: every golden row of that build is unchanged (the rows of this table
/// without the added windows hash to its golden pin), and of the windows added with it the ones
/// below the change have the bits they have under 39507d1b while the `sin_cos` window from `2^13`
/// and the `hypot` window of two subnormals moved. A further change to any law moves this and
/// fails here.
#[test]
fn the_6e98f0be_identifier_is_rejected_because_exactly_these_windows_moved() {
    let frozen: Vec<(&str, [u8; 32])> = PINS_6E98F0BE.iter().map(|&(n, d)| (n, unhex(d))).collect();
    assert_eq!(
        hex(&fold(&frozen)),
        "6e98f0bed3f8691ca470ae2fe2c404c893856a3e3f6a9cda9d67528ae8074b37"
    );
    let rows = golden_rows();
    let windows: Vec<&str> = WINDOWS_AT_39507D1B.iter().map(|(n, _)| *n).collect();
    let mut older: Vec<(String, String)> = rows
        .iter()
        .filter(|(n, _)| {
            !windows.contains(&n.as_str())
                && !ROWS_ADDED_AFTER_AD04549C.contains(&n.as_str())
                && !ROWS_ADDED_AFTER_0F6FFC20.contains(&n.as_str())
                && !ROWS_ADDED_AFTER_72277BD6.contains(&n.as_str())
                && !ROWS_ADDED_AFTER_D2D2F0DF.contains(&n.as_str())
                && !ROWS_ADDED_AFTER_DCA9B092.contains(&n.as_str())
                && !ROWS_ADDED_AFTER_DB7FF4A4.contains(&n.as_str())
                && !ROWS_ADDED_AFTER_443238E4.contains(&n.as_str())
                && !ROWS_ADDED_AFTER_338E6630.contains(&n.as_str())
        })
        .cloned()
        .map(|(n, h)| {
            match ROWS_MOVED_AFTER_D2D2F0DF
                .iter()
                .chain(ROWS_MOVED_AFTER_D7389231)
                .chain(ROWS_MOVED_AFTER_443238E4)
                .find(|(m, _)| *m == n)
            {
                Some((_, then)) => {
                    assert_ne!(h, *then, "row {n} is listed as moved but has its old hash");
                    (n, (*then).to_owned())
                }
                None => (n, h),
            }
        })
        .collect();
    assert_eq!(
        older.len()
            + windows.len()
            + ROWS_ADDED_AFTER_AD04549C.len()
            + ROWS_ADDED_AFTER_0F6FFC20.len()
            + ROWS_ADDED_AFTER_72277BD6.len()
            + ROWS_ADDED_AFTER_D2D2F0DF.len()
            + ROWS_ADDED_AFTER_DCA9B092.len()
            + ROWS_ADDED_AFTER_DB7FF4A4.len()
            + ROWS_ADDED_AFTER_443238E4.len()
            + ROWS_ADDED_AFTER_338E6630.len(),
        rows.len(),
        "every window is a row"
    );
    older.sort();
    let canon = older.iter().fold(String::new(), |mut s, (n, h)| {
        use std::fmt::Write;
        writeln!(s, "{n}={h}").expect("writing to a String");
        s
    });
    assert_eq!(
        hex(&sha(canon.as_bytes())),
        PINS_6E98F0BE[0].1,
        "an older golden row moved"
    );
    let mut moved = Vec::new();
    for (name, then) in WINDOWS_AT_39507D1B {
        let now = &rows
            .iter()
            .find(|(n, _)| n == name)
            .expect("a window row")
            .1;
        if now != then {
            moved.push(*name);
        }
    }
    assert_eq!(
        moved,
        ["twist_plane_from_2_13", "infinite_cylinder_r0_subnormal"]
    );
}

/// The oracle that shows this build reproduces what an earlier identifier stamped:
/// `(identifier, test file, test function)`; every identifier in `PREVIOUS_SDF_SEMANTICS_IDS` has one
const PREVIOUS_ORACLES: &[(&str, &str, &str)] = &[];

const ID_338E6630: &str = "338e6630a36308ff85c416c9fa96266c6dcd6b0d218240c869ec7d94205e947b";

/// `338e6630…` (before the soft far form and the round bottom) was an identifier of an earlier build: the golden
/// table without `ROWS_ADDED_AFTER_338E6630` is that build's golden pin, which folds without
/// `FUNCTIONS_ADDED_AFTER_338E6630` to it. So no row moved; one that did, or a row added without being listed, fails
/// here. It is refused all the same: the stored numbers of a bent section stack and of a join around a place have a
/// field more since, and the binary form is read by position
#[test]
fn the_338e6630_identifier_was_these_rows_and_is_refused() {
    let golden = golden_of(&[ROWS_ADDED_AFTER_338E6630], &[]);
    assert_eq!(
        hex(&golden),
        "96df891c1f14cfb08deb6b6cafeb98a074ec21e5c1a14e1496334ea125193ea1"
    );
    assert_eq!(
        hex(&fold_owned(&entries_without(
            golden,
            &[FUNCTIONS_ADDED_AFTER_338E6630]
        ))),
        ID_338E6630
    );
    assert_eq!(
        check_sdf_semantics(&unhex(ID_338E6630)),
        SemanticsCheck::Mismatch
    );
}

const ID_443238E4: &str = "443238e4a561285522719dad6a7cec11e988f39406108593c375cd5762cb133d";

/// `443238e4…` (after the repeat_finite fix, before the ellipsoid's root search was mended) was an
/// identifier of an earlier build: the golden table without `ROWS_ADDED_AFTER_443238E4` and with the
/// ellipsoid's row back at its old hash is that build's golden pin, which folds with this build's rule and
/// det-math entries (`entries_before`) to it. So 1 row moved, and no other; a second one, or a row added
/// without being listed, fails here. It is refused because of that row:
/// `tests/test_ellipsoid_middle_plane_oracle.rs` compares the new values with known distances
#[test]
fn the_443238e4_identifier_was_these_rows_and_is_refused() {
    let golden = golden_then(&[ROWS_ADDED_AFTER_443238E4], &[]);
    assert_eq!(
        hex(&golden),
        "dac26797b8e948882ae85036ba6dcd0c8596d50d61907915af9e917b3bc4cf7f"
    );
    assert_eq!(hex(&fold_owned(&entries_before(golden))), ID_443238E4);
    assert_eq!(
        check_sdf_semantics(&unhex(ID_443238E4)),
        SemanticsCheck::Mismatch
    );
    assert_eq!(ROWS_MOVED_AFTER_443238E4.len(), 1);
    assert!(ROWS_ADDED_AFTER_443238E4.contains(&"ellipsoid_beside_middle_plane"));
}

const ID_D7389231: &str = "d7389231c17a0dade9a46c5610ed9911ab97b725dfdbc0d8b9d33c3e2113974c";

/// `d7389231…` (after the cell repetition, before the repeat_finite fix) is refused, and the reason
/// is exactly the three repeat_finite rows: the table without `ROWS_ADDED_AFTER_443238E4` and with
/// `ROWS_MOVED_AFTER_D7389231` back at their old hashes (`golden_before` puts them back) is that
/// build's golden pin, which folds with this build's rule and det-math entries (`entries_before`)
/// to it. Any other moved row, or a moved row not listed, fails here
#[test]
fn the_d7389231_identifier_is_refused_because_exactly_the_repeat_finite_rows_moved() {
    let golden = golden_before(&[ROWS_ADDED_AFTER_443238E4], &[]);
    assert_eq!(hex(&fold_owned(&entries_before(golden))), ID_D7389231);
    assert_eq!(
        check_sdf_semantics(&unhex(ID_D7389231)),
        SemanticsCheck::Mismatch
    );
    assert_eq!(ROWS_MOVED_AFTER_D7389231.len(), 3);
}

const ID_DB7FF4A4: &str = "db7ff4a4b7daf3f242f353fc7af2c448832e8625c19f2522561d3b83a496f775";

/// `db7ff4a4…` (after the bell pull, before the cell repetition) is refused, and the reason is
/// the repeat_finite rows: the golden table without `ROWS_ADDED_AFTER_DB7FF4A4` and with the
/// moved rows back at their old hashes hashes to its golden pin, and that pin folds with this
/// build's rule and det-math entries to it. Any other moved row of that build, or a row added
/// without being listed, fails here
#[test]
fn the_db7ff4a4_identifier_was_these_rows_and_is_refused() {
    let golden = golden_before(&[ROWS_ADDED_AFTER_443238E4, ROWS_ADDED_AFTER_DB7FF4A4], &[]);
    assert_eq!(
        hex(&golden),
        "08621647ba1fa80888533c53e4b012c40a52180962e9d2d98cf08801c1106344"
    );
    assert_eq!(hex(&fold_owned(&entries_before(golden))), ID_DB7FF4A4);
    assert_eq!(
        check_sdf_semantics(&unhex(ID_DB7FF4A4)),
        SemanticsCheck::Mismatch
    );
}

const ID_DCA9B092: &str = "dca9b09275b952e2e45ab7cd9426cd99f86e3cc65a16ffc2ffd76b188b01780f";

/// `dca9b092…` (after the heightmap face blend, before the bell pull) is refused, and the reason is
/// the repeat_finite rows: the golden table without `ROWS_ADDED_AFTER_DCA9B092` and with the moved
/// rows back at their old hashes hashes to its golden pin, and that pin folds with this build's
/// rule and det-math entries to it. Any other moved row of that build, or a row added without
/// being listed, fails here
#[test]
fn the_dca9b092_identifier_was_these_rows_and_is_refused() {
    let golden = golden_before(
        &[
            ROWS_ADDED_AFTER_443238E4,
            ROWS_ADDED_AFTER_DB7FF4A4,
            ROWS_ADDED_AFTER_DCA9B092,
        ],
        &[],
    );
    assert_eq!(
        hex(&golden),
        "971e07cc5904ec6c28de7295bf5bef53bb4ea1c45d1553481d31b911fe05099b"
    );
    assert_eq!(hex(&fold_owned(&entries_before(golden))), ID_DCA9B092);
    assert_eq!(
        check_sdf_semantics(&unhex(ID_DCA9B092)),
        SemanticsCheck::Mismatch
    );
}

const ID_72277BD6: &str = "72277bd65112b8f7faa5884d6f12dfd507d6f891d4cdc4c12ff060888cf6d936";

/// `72277bd6…` (the per-function fold before the smooth blends) was an identifier of an earlier
/// build, refused now that the heightmap row moved: the golden table without `ROWS_ADDED_AFTER_72277BD6` hashes to its golden pin,
/// and that pin folds with this build's rule entries and det-math function entries to it. Any
/// moved row of that build, or a row added without being listed, fails here
#[test]
fn the_72277bd6_identifier_was_these_rows_and_is_refused() {
    let golden = golden_before(
        &[
            ROWS_ADDED_AFTER_443238E4,
            ROWS_ADDED_AFTER_DB7FF4A4,
            ROWS_ADDED_AFTER_DCA9B092,
            ROWS_ADDED_AFTER_D2D2F0DF,
            ROWS_ADDED_AFTER_72277BD6,
        ],
        ROWS_MOVED_AFTER_D2D2F0DF,
    );
    assert_eq!(
        hex(&golden),
        "9014e45fd46635353576228b3e8cd1eedc54f3274895249b7718bfb88caf551c"
    );
    assert_eq!(hex(&fold_owned(&entries_before(golden))), ID_72277BD6);
    assert_eq!(
        check_sdf_semantics(&unhex(ID_72277BD6)),
        SemanticsCheck::Mismatch
    );
}

const ID_0F6FFC20: &str = "0f6ffc20efe7737c4cfbb95d35e74c62edd16c1c0d562faf35a2abdcc5ccb7e7";

/// `0f6ffc20…` (the per-function fold before the lofts and the section stacks) was an identifier
/// of an earlier build, refused now that the heightmap row moved: the golden table without `ROWS_ADDED_AFTER_0F6FFC20` hashes to its
/// golden pin, and that pin folds with this build's rule entries and det-math function entries to
/// it. Any moved row of that build, or a row added without being listed, fails here
#[test]
fn the_0f6ffc20_identifier_was_these_rows_and_is_refused() {
    let golden = golden_before(
        &[
            ROWS_ADDED_AFTER_443238E4,
            ROWS_ADDED_AFTER_DB7FF4A4,
            ROWS_ADDED_AFTER_DCA9B092,
            ROWS_ADDED_AFTER_D2D2F0DF,
            ROWS_ADDED_AFTER_0F6FFC20,
            ROWS_ADDED_AFTER_72277BD6,
        ],
        ROWS_MOVED_AFTER_D2D2F0DF,
    );
    assert_eq!(
        hex(&golden),
        "ecfb9c749cac3ec06f9fec60bf1735ee9aff187f0d2873825895e744682750a5"
    );
    assert_eq!(hex(&fold_owned(&entries_before(golden))), ID_0F6FFC20);
    assert_eq!(
        check_sdf_semantics(&unhex(ID_0F6FFC20)),
        SemanticsCheck::Mismatch
    );
}

const ID_0F6C58D0: &str = "0f6c58d0244a39c92712977c7cdbd2282e5c13d3cbd435f57189f79d2f6b69a4";

/// `0f6c58d0…` (alice-det-math 0.5.2 at 2d01c63f folded whole) was an identifier of an earlier
/// build, refused now that the heightmap row moved: every golden row has the bits it had then (the golden pin, checked against the table by
/// `every_entry_matches_its_source`, folds with that build's rule entries and its whole
/// alice-det-math entry to it). A moved golden row fails here
#[test]
fn the_0f6c58d0_identifier_was_this_golden_and_is_refused() {
    let golden = golden_before(
        &[
            ROWS_ADDED_AFTER_443238E4,
            ROWS_ADDED_AFTER_DB7FF4A4,
            ROWS_ADDED_AFTER_DCA9B092,
            ROWS_ADDED_AFTER_D2D2F0DF,
            ROWS_ADDED_AFTER_0F6FFC20,
            ROWS_ADDED_AFTER_72277BD6,
        ],
        ROWS_MOVED_AFTER_D2D2F0DF,
    );
    assert_eq!(
        hex(&golden),
        "ecfb9c749cac3ec06f9fec60bf1735ee9aff187f0d2873825895e744682750a5"
    );
    assert_eq!(hex(&whole_det_math_fold(Some(golden))), ID_0F6C58D0);
    assert_eq!(
        check_sdf_semantics(&unhex(ID_0F6C58D0)),
        SemanticsCheck::Mismatch
    );
}

const AD04549C: &str = "ad04549c331ec33377ef1d4419c0c6756cef6a852520e470a53f642257da4938";

/// `ad04549c…` was an identifier of an earlier build, refused now that the heightmap row moved: the golden table without the rows added
/// after it hashes to its golden pin, and that pin folds with this build's rule entries and the
/// whole alice-det-math entry of 2d01c63f to it. Any moved row of that build, or a row added without being listed in
/// `ROWS_ADDED_AFTER_AD04549C`, fails here
#[test]
fn the_ad04549c_identifier_was_these_rows_and_is_refused() {
    let golden = golden_before(
        &[
            ROWS_ADDED_AFTER_443238E4,
            ROWS_ADDED_AFTER_DB7FF4A4,
            ROWS_ADDED_AFTER_DCA9B092,
            ROWS_ADDED_AFTER_D2D2F0DF,
            ROWS_ADDED_AFTER_AD04549C,
            ROWS_ADDED_AFTER_0F6FFC20,
            ROWS_ADDED_AFTER_72277BD6,
        ],
        ROWS_MOVED_AFTER_D2D2F0DF,
    );
    assert_eq!(
        hex(&golden),
        "84831086d072608aa773445b0a838e5aa530c32d936fc1d6bf62ff02325b709d"
    );
    assert_eq!(hex(&whole_det_math_fold(Some(golden))), AD04549C);
    assert_eq!(
        check_sdf_semantics(&unhex(AD04549C)),
        SemanticsCheck::Mismatch
    );
}

const ID_D2D2F0DF: &str = "d2d2f0df6d15b8a1ecc092d47c5c86813767e0c44be2f447fff1ed0ee4609545";

/// `d2d2f0df…` (after the smooth blends, before the heightmap face blend) is refused, and the
/// reason is exactly the heightmap row: the table without `ROWS_ADDED_AFTER_D2D2F0DF` and with
/// `ROWS_MOVED_AFTER_D2D2F0DF` back at their old hashes is that build's golden pin, which folds
/// with this build's rule and det-math entries to it. Any other moved row, or a moved row not
/// listed, fails here
#[test]
fn the_d2d2f0df_identifier_is_refused_because_exactly_the_heightmap_row_moved() {
    let golden = golden_before(
        &[
            ROWS_ADDED_AFTER_443238E4,
            ROWS_ADDED_AFTER_DB7FF4A4,
            ROWS_ADDED_AFTER_DCA9B092,
            ROWS_ADDED_AFTER_D2D2F0DF,
        ],
        ROWS_MOVED_AFTER_D2D2F0DF,
    );
    assert_eq!(
        hex(&golden),
        "2086642eedf9958d1ebd7ff9c336cf0c758798394107661a9b4078ce186d601a"
    );
    assert_eq!(hex(&fold_owned(&entries_before(golden))), ID_D2D2F0DF);
    assert_eq!(
        check_sdf_semantics(&unhex(ID_D2D2F0DF)),
        SemanticsCheck::Mismatch
    );
    // the moved row is the heightmap row, and only it: the current table differs from that
    // build's in exactly the listed rows (the added band row aside)
    assert_eq!(ROWS_MOVED_AFTER_D2D2F0DF.len(), 1);
}

/// Every previous identifier has an oracle that exists as a test (the file holds `#[test]` and
/// that function), and every oracle names a previous identifier: an identifier without one, or an
/// oracle removed from its file, fails here
#[test]
fn every_previous_identifier_has_an_oracle_that_exists() {
    let previous: Vec<String> = PREVIOUS_SDF_SEMANTICS_IDS.iter().map(hex).collect();
    let mut a = previous;
    a.sort();
    let mut b: Vec<String> = PREVIOUS_ORACLES
        .iter()
        .map(|(id, _, _)| (*id).to_owned())
        .collect();
    b.sort();
    assert_eq!(
        a, b,
        "PREVIOUS_SDF_SEMANTICS_IDS and the identifiers with an oracle"
    );
    for (id, file, test) in PREVIOUS_ORACLES {
        let src =
            std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(file))
                .unwrap_or_else(|e| panic!("{id}: {file}: {e}"));
        let at = src
            .find(&format!("fn {test}()"))
            .unwrap_or_else(|| panic!("{id}: {file} has no fn {test}"));
        assert!(
            src[..at].trim_end().ends_with("#[test]"),
            "{id}: {file}::{test} is not a #[test]"
        );
    }
    assert!(!PREVIOUS_SDF_SEMANTICS_IDS.contains(&SDF_SEMANTICS_ID));
}
