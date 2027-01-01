//! A stored tree of the binary form is refused by its identifier BEFORE its bytes are decoded.
//!
//! The binary form has no names, so a field added to a node moves every byte after it: a file from
//! before must never reach the decoder. Each route is given a body that is no tree at all, with a
//! right checksum. Under the identifier of a build whose stored form differs the answer has to be the
//! identifier's refusal; under this build's own the same body has to be a decoding error, which shows
//! that the body is what it claims to be. The routes are found in the sources, not only listed here.
//!
//! Author: Moroya Sakamoto
#![cfg(feature = "asdf")]

use alice_sdf::io::{
    from_json_string, from_json_string_unverified, load, load_asdf, load_asdf_json,
    load_asdf_json_unverified, load_asdf_unverified, save_asdf_json_with_provenance,
    save_asdf_with_provenance, to_json_string_with_provenance, AsdfHeader, IoError,
};
use alice_sdf::llm_schema::validate_sdf_json;
use alice_sdf::provenance::{Provenance, ProvenanceError, StoredForm};
use alice_sdf::types::{SdfNode, SdfTree};
use alice_sdf::{PREVIOUS_SDF_SEMANTICS_IDS, SDF_SEMANTICS_ID};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The build that first stored `BranchJoin`, `JoinAround` and `BentSectionStack`, with fewer fields.
const FEWER_FIELDS: &str = "6730c5153e197b10d3de648c6e6f52c871f349312aad4f032f804ec184579cf0";

/// The build before the soft far form and the round bottom: `BentSectionStack` and `JoinAround` were stored with
/// one field fewer.
const BEFORE_THE_SOFT_FORM: &str =
    "338e6630a36308ff85c416c9fa96266c6dcd6b0d218240c869ec7d94205e947b";

/// The build before the ellipsoid's root search was mended: beside the plane at right angles to its
/// smallest half axis an ellipsoid has other values here, so nothing that build stamped is read.
const BEFORE_THE_ELLIPSOID: &str =
    "443238e4a561285522719dad6a7cec11e988f39406108593c375cd5762cb133d";

/// What a refusal by the identifier has to tell its reader to do; the file may be older or newer than
/// this build.
const WHAT_TO_DO: &str =
    "build it again from its source with this version and save it again, or read \
                          it with the version that wrote it";

/// Every source that decodes a tree from the binary form, with the number of its decoding calls.
const DECODERS: [(&str, usize); 2] = [("asp_bridge.rs", 1), ("io/asdf.rs", 1)];

fn bytes_of(hex: &str) -> [u8; 32] {
    std::array::from_fn(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("two hex digits"))
}

fn fewer_fields() -> [u8; 32] {
    bytes_of(FEWER_FIELDS)
}

/// No tree: every length read from it is far beyond the bytes that are left.
const RUBBISH: [u8; 64] = [0xff; 64];

/// What a route answers to the rubbish body under the identifier `id`.
type Answers = Vec<(&'static str, String)>;

fn file_answers(id: [u8; 32]) -> Answers {
    // one file for each process and identifier: the tests of this file run side by side
    let name = format!("binary_refusal_{}_{:02x}.asdf", std::process::id(), id[0]);
    let path = std::env::temp_dir().join(name);
    let tree = SdfTree::new(SdfNode::sphere(1.0));
    let mut header = AsdfHeader::new(&tree, crc32fast::hash(&RUBBISH));
    header.semantics_id = Some(id);
    let mut bytes = header.to_bytes();
    bytes.extend_from_slice(&RUBBISH);
    std::fs::write(&path, bytes).expect("written");
    let said = vec![
        ("load", load(&path).expect_err("refused").to_string()),
        (
            "load_asdf",
            load_asdf(&path).expect_err("refused").to_string(),
        ),
        (
            "load_asdf_unverified",
            load_asdf_unverified(&path)
                .expect_err("refused")
                .to_string(),
        ),
    ];
    std::fs::remove_file(&path).expect("removed");
    said
}

#[cfg(feature = "asp")]
fn packet_answers(id: [u8; 32]) -> Answers {
    use alice_sdf::asp_bridge::{
        create_sdf_i_packet, decode_sdf_i_packet, decode_sdf_i_packet_unverified,
    };
    /// Sets every entry `[index, 0, value]` of the list of coefficients, wherever it stands.
    fn overwrite(v: &mut serde_json::Value, id: &[u8; 32], n: &mut usize) {
        match v {
            serde_json::Value::Object(map) => {
                for (key, v) in map {
                    if key == "dct_coefficients" {
                        for (i, entry) in v.as_array_mut().expect("a list").iter_mut().enumerate() {
                            let byte = id.get(i).copied().unwrap_or(0xff);
                            entry[2] = serde_json::json!(f32::from(byte));
                            *n += 1;
                        }
                    } else {
                        overwrite(v, id, n);
                    }
                }
            }
            serde_json::Value::Array(all) => all.iter_mut().for_each(|v| overwrite(v, id, n)),
            _ => {}
        }
    }
    let tree = SdfTree::new(SdfNode::sphere(1.0));
    let packet = create_sdf_i_packet(&tree, 1).expect("a packet");
    let mut text = serde_json::to_value(&packet).expect("written");
    let mut changed = 0;
    overwrite(&mut text, &id, &mut changed);
    assert!(changed > 32, "{changed} entries: the identifier and a body");
    let packet = serde_json::from_value(text).expect("read");
    vec![
        (
            "decode_sdf_i_packet",
            decode_sdf_i_packet(&packet).expect_err("refused"),
        ),
        (
            "decode_sdf_i_packet_unverified",
            decode_sdf_i_packet_unverified(&packet).expect_err("refused"),
        ),
    ]
}

fn answers(id: [u8; 32]) -> Answers {
    #[allow(unused_mut)]
    let mut all = file_answers(id);
    #[cfg(feature = "asp")]
    all.extend(packet_answers(id));
    all
}

#[test]
fn a_body_with_fewer_fields_is_refused_before_it_is_decoded() {
    let routes = if cfg!(feature = "asp") { 5 } else { 3 };
    let (old, own) = (answers(fewer_fields()), answers(SDF_SEMANTICS_ID));
    assert_eq!((old.len(), own.len()), (routes, routes), "routes compared");
    for ((route, said), (_, control)) in old.iter().zip(&own) {
        assert!(
            said.contains(&format!("stored {FEWER_FIELDS}")),
            "{route} has to name the identifier it refuses: {said}"
        );
        assert!(
            !control.contains("identifier"),
            "{route} has to reach the body under this build's identifier: {control}"
        );
    }
}

/// What the build before the soft far form stamped is refused by that identifier, by name, on every route: a body
/// that can't be decoded shows that the identifier is judged first (read by position, the fields after the missing
/// one would be taken from the wrong place), a whole tree that the refusal doesn't hang on the body. This build's
/// own file of the same tree is read. That the unreadable body is reached under this build's identifier is shown by
/// `a_body_with_fewer_fields_is_refused_before_it_is_decoded`.
#[test]
fn a_body_from_before_the_soft_form_is_refused_before_it_is_decoded() {
    let (rubbish, whole) = if cfg!(feature = "asp") {
        (5, 11)
    } else {
        (3, 9)
    };
    let old = bytes_of(BEFORE_THE_SOFT_FORM);
    assert_ne!(SDF_SEMANTICS_ID, old);
    let named = format!("stored {BEFORE_THE_SOFT_FORM}");
    let said = answers(old);
    assert_eq!(said.len(), rubbish, "routes compared");
    for (route, said) in &said {
        assert!(
            said.contains(&named),
            "{route} has to name the identifier it refuses: {said}"
        );
    }
    let name = "before_the_soft_form";
    let node = SdfNode::sphere(1.0);
    let said = whole_tree_answers(name, &node, old);
    let own = whole_tree_answers(name, &node, SDF_SEMANTICS_ID);
    assert_eq!((said.len(), own.len()), (whole, whole), "routes compared");
    for ((route, said), (_, control)) in said.iter().zip(&own) {
        assert_eq!(*control, None, "{route}: this build's own file");
        assert!(
            said.as_ref().is_some_and(|s| s.contains(&named)),
            "{route} has to name the identifier it refuses: {said:?}"
        );
    }
}

/// The text form names its fields, so it could be read; its identifier refuses it all the same.
#[test]
fn a_text_stamped_with_fewer_fields_is_refused_too() {
    let tree = SdfTree::new(SdfNode::sphere(1.0));
    let old = Provenance::new(fewer_fields());
    let text = to_json_string_with_provenance(&tree, &old).expect("written");
    let said = [
        from_json_string(&text).map(|_| ()),
        from_json_string_unverified(&text).map(|_| ()),
    ];
    for answer in said {
        let answer = answer.expect_err("refused").to_string();
        assert!(
            answer.contains(&format!("stored {FEWER_FIELDS}")),
            "{answer}"
        );
    }
    let own = to_json_string_with_provenance(&tree, &Provenance::sdf()).expect("written");
    assert!(from_json_string(&own).is_ok());
}

/// The identifier is judged before the tree is decoded in the text form too: a text whose tree can't be read
/// is refused by its identifier, and by its tree only under this build's own.
#[test]
fn a_text_is_refused_by_its_identifier_before_its_tree_is_read() {
    let tree = SdfTree::new(SdfNode::sphere(1.0));
    let said = |id: [u8; 32]| {
        let text = to_json_string_with_provenance(&tree, &Provenance::new(id)).expect("written");
        let mut value: serde_json::Value = serde_json::from_str(&text).expect("a document");
        assert!(value["root"].is_object());
        value["root"] = serde_json::json!(7);
        let text = value.to_string();
        [
            from_json_string(&text).expect_err("refused").to_string(),
            from_json_string_unverified(&text)
                .expect_err("refused")
                .to_string(),
            validate_sdf_json(&text).expect_err("refused"),
        ]
    };
    let (old, own) = (said(fewer_fields()), said(SDF_SEMANTICS_ID));
    for (answer, control) in old.iter().zip(&own) {
        assert!(
            answer.contains(&format!("stored {FEWER_FIELDS}")),
            "the identifier has to be named: {answer}"
        );
        assert!(
            !control.contains("identifier"),
            "the tree has to be reached under this build's identifier: {control}"
        );
    }
}

#[test]
fn the_identifier_with_fewer_fields_is_not_an_accepted_one() {
    assert_ne!(SDF_SEMANTICS_ID, fewer_fields());
    assert!(!PREVIOUS_SDF_SEMANTICS_IDS.contains(&fewer_fields()));
}

/// What every route of a stored tree says to `node` stamped with `id`: `None` where it reads it.
fn whole_tree_answers(
    name: &str,
    node: &SdfNode,
    id: [u8; 32],
) -> Vec<(&'static str, Option<String>)> {
    let tree = SdfTree::new(node.clone());
    let stamp = Provenance::new(id);
    let base = format!("stored_{}_{name}_{:02x}", std::process::id(), id[0]);
    let binary = std::env::temp_dir().join(format!("{base}.asdf"));
    let text = std::env::temp_dir().join(format!("{base}.asdf.json"));
    save_asdf_with_provenance(&tree, &binary, &stamp).expect("written");
    save_asdf_json_with_provenance(&tree, &text, &stamp).expect("written");
    let json = to_json_string_with_provenance(&tree, &stamp).expect("written");
    let said = |e: IoError| e.to_string();
    #[allow(unused_mut)]
    let mut all = vec![
        ("load, binary", load(&binary).err().map(said)),
        ("load_asdf", load_asdf(&binary).err().map(said)),
        (
            "load_asdf_unverified",
            load_asdf_unverified(&binary).err().map(said),
        ),
        ("load, text", load(&text).err().map(said)),
        ("load_asdf_json", load_asdf_json(&text).err().map(said)),
        (
            "load_asdf_json_unverified",
            load_asdf_json_unverified(&text).err().map(said),
        ),
        ("from_json_string", from_json_string(&json).err().map(said)),
        (
            "from_json_string_unverified",
            from_json_string_unverified(&json).err().map(said),
        ),
        ("validate_sdf_json", validate_sdf_json(&json).err()),
    ];
    #[cfg(feature = "asp")]
    {
        use alice_sdf::asp_bridge::{
            create_sdf_i_packet_with_provenance, decode_sdf_i_packet,
            decode_sdf_i_packet_unverified,
        };
        let packet = create_sdf_i_packet_with_provenance(&tree, 1, &stamp).expect("a packet");
        all.push(("decode_sdf_i_packet", decode_sdf_i_packet(&packet).err()));
        all.push((
            "decode_sdf_i_packet_unverified",
            decode_sdf_i_packet_unverified(&packet).err(),
        ));
    }
    std::fs::remove_file(&binary).expect("removed");
    std::fs::remove_file(&text).expect("removed");
    all
}

/// A file stamped before the ellipsoid was mended is refused on every route, also by the
/// `_unverified` readers, whether or not its tree holds an ellipsoid: the identifier is judged before
/// the tree is known. The same trees under this build's own identifier are read.
#[test]
fn a_file_from_before_the_ellipsoid_was_mended_is_refused() {
    let routes = if cfg!(feature = "asp") { 11 } else { 9 };
    let mut refused = 0;
    for (name, node) in [
        ("ellipsoid", SdfNode::ellipsoid(0.6, 0.4, 0.3)),
        ("sphere", SdfNode::sphere(1.0)),
    ] {
        let old = whole_tree_answers(name, &node, bytes_of(BEFORE_THE_ELLIPSOID));
        let own = whole_tree_answers(name, &node, SDF_SEMANTICS_ID);
        assert_eq!((old.len(), own.len()), (routes, routes), "routes compared");
        for ((route, said), (_, control)) in old.iter().zip(&own) {
            assert_eq!(*control, None, "{name}, {route}: this build's own file");
            let said = said
                .as_ref()
                .unwrap_or_else(|| panic!("{name}, {route}: the file was read"));
            assert!(
                said.contains(&format!("stored {BEFORE_THE_ELLIPSOID}")),
                "{name}, {route} has to name the identifier it refuses: {said}"
            );
            refused += 1;
        }
    }
    assert_eq!(refused, 2 * routes);
}

/// A refusal by the identifier says what to do about it, in every error type that has one. The two of the
/// shader readers stand beside the features they need: `src/compiled/wgsl/gpu_eval.rs`, `tests/test_g8_example_text.rs`.
#[test]
fn a_refusal_by_the_identifier_says_what_to_do() {
    let stored = Provenance::new(fewer_fields());
    let expected = Provenance::sdf();
    #[allow(unused_mut)]
    let mut said = vec![
        IoError::SemanticsMismatch {
            format: "ASDF",
            stored,
            expected,
        }
        .to_string(),
        IoError::MeaningMismatch {
            format: "PLY",
            form: StoredForm::Ply,
            version: 1,
            stored: stored.hex(),
            expected: expected.hex(),
        }
        .to_string(),
        ProvenanceError::Mismatch { stored, expected }.to_string(),
        ProvenanceError::MeaningMismatch {
            form: StoredForm::Ply,
            version: 1,
            stored: stored.hex(),
            expected: expected.hex(),
        }
        .to_string(),
        alice_sdf::mesh::mesh_codec::CodecError::SemanticsMismatch { stored, expected }.to_string(),
    ];
    #[cfg(feature = "codec")]
    said.push(
        alice_sdf::codec_bridge::DecodeError::SemanticsMismatch { stored, expected }.to_string(),
    );
    assert!(said.len() >= 5, "{} error types", said.len());
    for text in &said {
        assert!(text.contains(WHAT_TO_DO), "{text}");
        assert!(
            text.contains(FEWER_FIELDS) && text.contains(&expected.hex()),
            "{text}"
        );
    }
}

fn sources(dir: &Path, all: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("a directory of sources") {
        let path = entry.expect("an entry").path();
        if path.is_dir() {
            sources(&path, all);
        } else if path.extension().is_some_and(|e| e == "rs") {
            all.push(path);
        }
    }
}

/// A new decoder has to come into the table and into the routes above.
#[test]
fn every_decoder_of_the_binary_form_is_known() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    sources(&root, &mut files);
    assert!(files.len() > 100, "{} sources", files.len());
    let mut found = BTreeMap::new();
    for file in files {
        let text = std::fs::read_to_string(&file).expect("a source");
        let calls: usize = text
            .lines()
            .map(|l| l.split("//").next().unwrap_or(""))
            .map(|l| l.matches("bincode1::from_").count())
            .sum();
        if calls > 0 {
            let name = file.strip_prefix(&root).expect("below src");
            found.insert(name.to_string_lossy().replace('\\', "/"), calls);
        }
    }
    let known: BTreeMap<_, _> = DECODERS.map(|(f, n)| (f.to_string(), n)).into();
    assert_eq!(found, known);
}
