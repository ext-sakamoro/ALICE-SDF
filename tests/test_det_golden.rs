//! Cross-platform bit pins for the evaluator (3.1.0, alice-det-math).
//!
//! `test_det_parity.rs` proves every CPU path agrees with the tree evaluator
//! on this machine; this test pins the tree evaluator's *bits* so CI's
//! macOS-ARM / Linux-x86 / Windows / wasm32 lanes prove they agree with each
//! other. One SHA-256 per corpus node over a fixed, libm-free point grid
//! (a grid built with the platform `powf` / `sin` would itself differ per
//! target). A mismatch on one lane means an operation in that law is not
//! IEEE-basic there — never a reason to relax the pin.
//!
//! `ALICE_SDF_PRINT_DET_GOLDEN=1 cargo test --test test_det_golden -- --nocapture`
//! prints the table for re-pinning after an intentional law change (the
//! CHANGELOG must then say which laws moved).
//!
//! Author: Moroya Sakamoto

mod common;

use alice_sdf::prelude::*;
use common::corpus::corpus;
use sha2::{Digest, Sha256};

/// 512 LCG points in a ±3 box plus the axis / cell / sector ties.
fn grid() -> Vec<Vec3> {
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 40) as f32) / ((1u64 << 24) as f32) * 6.0 - 3.0
    };
    let mut pts: Vec<Vec3> = (0..512)
        .map(|_| Vec3::new(next(), next(), next()))
        .collect();
    for i in -6..=6 {
        let v = i as f32 * 0.5;
        pts.push(Vec3::new(v, 0.0, 0.0));
        pts.push(Vec3::new(0.0, v, 0.0));
        pts.push(Vec3::new(0.0, 0.0, v));
        pts.push(Vec3::new(v, v, -v));
        pts.push(Vec3::new(-v, 0.25, 0.0));
    }
    pts
}

fn hash_node(node: &SdfNode, pts: &[Vec3]) -> String {
    let mut h = Sha256::new();
    for &p in pts {
        h.update(eval(node, p).to_bits().to_le_bytes());
    }
    format!("{:x}", h.finalize())
}

/// NaN operands (ALICE-Law G4): one NaN gives the other operand, two give the
/// canonical quiet NaN whatever their payloads. Kept out of the shared corpus, whose
/// geometric oracles (bounds, intervals, gradients) are not defined for a NaN shape
fn nan_scenes() -> Vec<(&'static str, SdfNode)> {
    let one = || SdfNode::sphere(1.0);
    vec![
        ("nan_union", SdfNode::sphere(f32::NAN).union(one())),
        ("nan_subtract", one().subtract(SdfNode::sphere(f32::NAN))),
        (
            "nan_pair_intersection",
            SdfNode::sphere(f32::from_bits(0xffc0_0456))
                .intersection(SdfNode::sphere(f32::from_bits(0x7fc0_0123))),
        ),
    ]
}

/// Compares each `(name, hash)` with its entry in `golden`: returns the names with no
/// entry and the entries whose hash differs. The test below and its canary share it, so
/// the canary checks the comparison the golden test really makes
fn compare(got: &[(&str, String)], golden: &[(&str, &str)]) -> (Vec<String>, Vec<String>) {
    let mut mismatches = Vec::new();
    let mut missing = Vec::new();
    for (name, hash) in got {
        match golden.iter().find(|(n, _)| n == name) {
            Some((_, want)) if want == hash => {}
            Some((_, want)) => mismatches.push(format!("{name}: got {hash} want {want}")),
            None => missing.push((*name).to_string()),
        }
    }
    (missing, mismatches)
}

/// Scenes whose arithmetic alice-det-math 2d01c63f changed, each with its own points, in pairs:
/// the window just below the change (same bits as before) and the window where it applies.
///
/// * `twist_plane_*`: the plane `x = 0` twisted with strength 1, so the rotation angle is the
///   point's `y` and the distance is the rotated `x`, which reads `sin_cos(y)` directly; `y` is
///   every integer in `8128..8192` (below `2^13`, the single-precision reduction) or in
///   `8192..8256` (from `2^13`, reduced in double precision since 2d01c63f).
/// * `infinite_cylinder_r0_*`: radius 0, so the distance is `hypot(x, z)`; `x` and `z` are the
///   64 smallest normal values from `2^-126` up, or 64 subnormals (two subnormal operands are
///   evaluated in `f64` since 2d01c63f, where the result was `+0` before).
///
/// `ellipsoid_beside_middle_plane` is about this crate's own arithmetic: the root search of the exact
/// ellipsoid close to the plane at right angles to its smallest half axis, on both sides of it. The heights
/// are that half axis times `2^-3` to `2^-44`, past the `2^-40` at and below which a place counts as on the plane;
/// over the inner four places the nearest point leaves the plane, over the outer two it doesn't.
fn far_scenes() -> Vec<(&'static str, SdfNode, Vec<Vec3>)> {
    let twist = || SdfNode::plane(Vec3::X, 0.0).twist(1.0);
    let heights = |from: i32| -> Vec<Vec3> {
        (from..from + 64)
            .map(|y| Vec3::new(0.75, y as f32, 0.25))
            .collect()
    };
    let tiny = |first_bits: u32| -> Vec<Vec3> {
        (0..64u32)
            .map(|i| {
                Vec3::new(
                    f32::from_bits(first_bits + 3 * i),
                    0.5,
                    f32::from_bits(first_bits + 5 * i + 1),
                )
            })
            .collect()
    };
    let cylinder = || SdfNode::infinite_cylinder(0.0);
    let beside_the_plane = || -> Vec<Vec3> {
        let mut pts = Vec::new();
        for (x, y) in [
            (0.0, 0.0625),
            (0.0625, 0.03125),
            (0.25, 0.0625),
            (0.375, 0.015625),
            (0.5, 0.125),
            (0.75, 0.25),
        ] {
            for k in 3..=44u32 {
                let z = 0.3 / (1u64 << k) as f32;
                pts.push(Vec3::new(x, y, z));
                pts.push(Vec3::new(-x, y, -z));
            }
        }
        pts
    };
    // heightmap displacement across the face ties: an 8x8 map with large neighbour differences,
    // points on each tie plane (|x| = |y|, |y| = |z|, |x| = |z|) and stepped across the band of
    // 1/16 of the dominant component, where the faces are blended (plain arithmetic, no libm)
    let heightmap = || {
        let map: Vec<f32> = (0..64u32).map(|i| ((i * 37) % 17) as f32 / 17.0).collect();
        SdfNode::sphere(1.0).heightmap_displacement(map, 8, 8, 0.1, 1.0)
    };
    let band = || -> Vec<Vec3> {
        let mut pts = Vec::new();
        for k in 0..24u32 {
            let c = 0.6 + 0.05 * k as f32;
            let off = c * (k % 8) as f32 / 112.0; // 0 to 7/112 of c: across the 1/16 band
            let s = (k % 5) as f32 * 0.1 - 0.2;
            pts.push(Vec3::new(c, c - off, s * c));
            pts.push(Vec3::new(s * c, c, -(c - off)));
            pts.push(Vec3::new(-(c - off), s * c, c));
        }
        pts
    };
    vec![
        ("heightmap_face_tie_band", heightmap(), band()),
        ("twist_plane_below_2_13", twist(), heights(8128)),
        ("twist_plane_from_2_13", twist(), heights(8192)),
        ("infinite_cylinder_r0_normal", cylinder(), tiny(0x0080_0000)),
        ("infinite_cylinder_r0_subnormal", cylinder(), tiny(1)),
        (
            "ellipsoid_beside_middle_plane",
            SdfNode::ellipsoid(0.6, 0.4, 0.3),
            beside_the_plane(),
        ),
    ]
}

/// A length added to a join whose fade has ended, once for each width that takes one: the joins of the
/// `BranchJoin`'s two sides, its cleft, and `JoinAround`. The points lie near the crease, where the two
/// values differ by less than the length, since it shows nowhere else. The rows are those of 1/8.
fn added_length_scenes(length: f32) -> Vec<(&'static str, SdfNode, Vec<Vec3>)> {
    use alice_sdf::operations::{Fade, FadeOf, JoinAroundData, SmoothKernel};
    use alice_sdf::types::{BranchCleft, BranchFade, BranchJoin, BranchSide, BranchSwell};
    let gone = BranchFade { from: 0.1, to: 0.2 };
    let side = |x: f32, extra: f32| BranchSide {
        point: Vec3::new(x, 8.0, 0.0),
        width: 0.25,
        extra,
        fade: gone,
        forward: Vec3::Z,
        front: gone,
        cut: 0.0,
        swell: BranchSwell {
            amount: 0.0,
            reach: 1.0,
            skin: 1.0,
            towards: Vec3::Z,
            turned: gone,
            fade: gone,
        },
    };
    let branch = |sides: f32, cleft: f32| {
        let join = BranchJoin {
            sides: [side(0.5, sides), side(-0.5, sides)],
            cleft: BranchCleft {
                width: 0.25,
                extra: cleft,
                full: 0.125,
                soften: 0.001,
                turn: 0.25,
                meet: 0.0,
                fade: gone,
            },
        };
        let ball = |x: f32, y: f32| SdfNode::sphere(0.75).translate(x, y, 0.0);
        SdfNode::branch_join(ball(0.0, 0.75), ball(0.5, 0.0), ball(-0.5, 0.0), join)
            .expect("a join in range")
    };
    let around = SdfNode::sphere(0.75)
        .translate(0.5, 0.0, 0.0)
        .join_around(
            SdfNode::sphere(0.75).translate(-0.5, 0.0, 0.0),
            JoinAroundData {
                width: 0.25,
                extra: length,
                kernel: SmoothKernel::Cubic,
                fade: Fade {
                    of: FadeOf::Distance {
                        point: Vec3::new(0.0, 8.0, 0.0),
                    },
                    from: 0.2,
                    to: 0.1,
                },
                least: None,
                round: None,
                swell: None,
            },
        )
        .expect("a join in range");
    // the plane between the two sides, and the one between the trunk and the right side
    let steps = || (0..256u32).map(|i| ((i % 7) as f32, (i % 16) as f32, (i / 16) as f32));
    let middle: Vec<Vec3> = steps()
        .map(|(off, i, j)| Vec3::new((off - 3.0) / 128.0, (i - 12.0) / 16.0, (j - 7.5) / 8.0))
        .collect();
    let beside: Vec<Vec3> = steps()
        .map(|(off, i, j)| {
            // half way between (0, 3/4) and (1/2, 0), along the plane at right angles to that line
            let t = (i - 4.0) / 16.0;
            Vec3::new(
                0.25 + 0.75 * t + (off - 3.0) / 256.0,
                0.375 + 0.5 * t,
                (j - 7.5) / 8.0,
            )
        })
        .collect();
    vec![
        (
            "branch_join_added_length_sides",
            branch(length, 0.0),
            beside,
        ),
        (
            "branch_join_added_length_cleft",
            branch(0.0, length),
            middle.clone(),
        ),
        ("join_around_added_length", around, middle),
    ]
}

/// The three rows above are about the added length: without it most of their values are others.
#[test]
fn the_added_length_shows_in_its_golden_rows() {
    let mut rows = 0;
    let bare = added_length_scenes(0.0);
    for ((name, node, pts), (_, bare, _)) in added_length_scenes(0.125).into_iter().zip(bare) {
        let told = pts
            .iter()
            .filter(|&&p| eval(&node, p).to_bits() != eval(&bare, p).to_bits())
            .count();
        assert!(2 * told > pts.len(), "{name}: {told} of {}", pts.len());
        rows += 1;
    }
    assert_eq!(rows, 3);
    // These two are equal, and not by a mistake in copying: the same two balls, joined over the same width by the
    // same cubic, at the same places, where the trunk is never the nearest. Each node adds the length in its own code
    let of = |name: &str| GOLDEN.iter().find(|(n, _)| *n == name).expect("a row").1;
    assert_eq!(
        of("branch_join_added_length_cleft"),
        of("join_around_added_length"),
        "one of the two nodes adds the length in another way"
    );
}

/// Cases of the bar, the join around and the stopped twist between those of the corpus: a bar whose ends are one
/// place, one without a bow, a least width and a swell in one join, a twist by no angle. Beside each: the same
/// tree with one thing changed that the row is about.
fn bar_join_turn_scenes() -> Vec<(&'static str, SdfNode, Vec<SdfNode>)> {
    use alice_sdf::operations::{Fade, FadeOf, JoinAroundData, LeastWidth, SmoothKernel, Swell};
    use alice_sdf::types::{BarDivisor, BarRadii, ProfiledBar, TwistStop};
    let bar = |b: Vec3, flatten: f32, ease: f32, divisor: BarDivisor| {
        SdfNode::profiled_bar(ProfiledBar {
            a: Vec3::new(0.0, -0.5, 0.0),
            b,
            radii: BarRadii::Through([0.25, 0.375, 0.3125, 0.1875]),
            bow: 0.0,
            across: Vec3::new(0.6, 0.0, 0.8),
            flatten,
            ease,
            shortest: 1e-3,
            divisor,
        })
        .expect("a bar in range")
    };
    let (same, far) = (Vec3::new(0.0, -0.5, 0.0), Vec3::new(0.25, 0.75, 0.125));
    let full = BarDivisor::Full;
    let flat = BarDivisor::Flattening;
    let join = |least: bool, height: f32| {
        let fade = |of, from, to| Fade { of, from, to };
        let around = |y| FadeOf::Distance {
            point: Vec3::new(0.0, y, 0.0),
        };
        let data = JoinAroundData {
            width: 0.5,
            extra: 0.0,
            kernel: SmoothKernel::Cubic,
            fade: fade(around(0.25), 1.0, 0.25),
            least: least.then_some(LeastWidth {
                least: 0.0625,
                turn: 0.09375,
            }),
            round: None,
            swell: Some(Swell {
                height,
                reach: 0.625,
                fades: vec![fade(FadeOf::Value, 0.5, 0.0), fade(around(0.125), 1.5, 0.5)],
            }),
        };
        let ball = |x: f32| SdfNode::sphere(0.75).translate(x, 0.0, 0.0);
        ball(-0.625)
            .join_around(ball(0.625), data)
            .expect("a join in range")
    };
    let turned = |angle: f32| {
        SdfNode::box3d(1.0, 2.5, 0.5)
            .twist_stop(TwistStop {
                angle,
                start: -0.5,
                length: 1.25,
                ease: 0.5,
            })
            .expect("a twist in range")
    };
    vec![
        (
            "profiled_bar_one_place",
            bar(same, 1.0, 0.0, full),
            vec![bar(same, 1.0625, 0.0, full)],
        ),
        (
            "profiled_bar_one_place_stretched",
            bar(same, 1.25, 0.0, full),
            vec![bar(same, 1.0, 0.0, full), bar(same, 1.1875, 0.0, full)],
        ),
        (
            "profiled_bar_straight",
            bar(far, 1.0, 0.0, full),
            vec![bar(far, 1.0, 0.0, flat)],
        ),
        (
            "profiled_bar_straight_eased",
            bar(far, 1.0, 0.5, full),
            vec![bar(far, 1.0, 0.0, full)],
        ),
        (
            "profiled_bar_flattening_eased",
            bar(far, 0.75, 0.5, flat),
            vec![bar(far, 0.75, 0.0, flat), bar(far, 0.75, 0.5, full)],
        ),
        (
            "join_around_least_width_and_swell",
            join(true, 0.0625),
            vec![join(false, 0.0625), join(true, 0.0)],
        ),
        ("twist_stop_no_angle", turned(0.0), vec![turned(0.0625)]),
    ]
}

/// The soft form of a bent stack far from its skin, and the round bottom of a fading join, each beside the same tree
/// with one thing changed that the row is about
fn soft_and_round_scenes() -> Vec<(&'static str, SdfNode, Vec<SdfNode>)> {
    use alice_sdf::operations::{Fade, FadeOf, JoinAroundData, RoundBottom, SmoothKernel};
    use alice_sdf::primitives::{BentLine, BentSectionStackData, SectionRow, SoftFar};
    let column = |radius: Option<f32>| {
        SdfNode::bent_section_stack(BentSectionStackData {
            rows: vec![
                SectionRow {
                    half_width: 0.5,
                    front: 0.5,
                    back: -0.5,
                    middle: 0.0,
                };
                5
            ],
            first: -1.0,
            spacing: 0.5,
            exponent: 2.0,
            line: BentLine {
                start: 0.5,
                length: 1.0,
                angle: 0.375,
                ease: 0.0,
                depth: 0.0,
            },
            lowest: -1.0,
            highest: 1.0,
            end_join: 0.125,
            reach: [0.75; 2],
            inward: 0.0,
            rest: [0.0; 2],
            soft: radius.map(|radius| SoftFar {
                width: 0.023_437_5,
                from: 0.093_75,
                full: 0.281_25,
                spacing: 0.093_75,
                radius,
            }),
        })
        .expect("a stack in range")
    };
    let join = |round: Option<(f32, f32)>| {
        let ball = |x: f32| SdfNode::sphere(0.75).translate(x, 0.0, 0.0);
        ball(-0.625)
            .join_around(
                ball(0.625),
                JoinAroundData {
                    width: 0.5,
                    extra: 0.0,
                    kernel: SmoothKernel::Cubic,
                    fade: Fade {
                        of: FadeOf::Distance {
                            point: Vec3::new(0.0, 0.25, 0.0),
                        },
                        from: 1.0,
                        to: 0.25,
                    },
                    least: None,
                    round: round.map(|(radius, half_angle)| RoundBottom { radius, half_angle }),
                    swell: None,
                },
            )
            .expect("a join in range")
    };
    vec![
        (
            "bent_section_stack_soft_far",
            column(Some(0.4375)),
            vec![column(None), column(Some(0.468_75))],
        ),
        (
            "join_around_round_bottom",
            join(Some((0.125, 0.593_75))),
            vec![
                join(None),
                join(Some((0.1875, 0.593_75))),
                join(Some((0.125, 0.656_25))),
            ],
        ),
    ]
}

/// Half the grid's size, and every second place close to the plane between the join's two balls
fn near_grid() -> Vec<Vec3> {
    grid()
        .into_iter()
        .enumerate()
        .map(|(i, p)| {
            let p = p * 0.5;
            Vec3::new(if i % 2 == 0 { p.x } else { p.x * 0.125 }, p.y, p.z)
        })
        .collect()
}

/// What each of these rows is about shows in it: with that changed, many of its values are others. A twist by no
/// angle is its child, bit for bit.
#[test]
fn the_bar_join_and_turn_rows_show_what_they_are_about() {
    let pts = near_grid();
    let bits = |n: &SdfNode| -> Vec<u32> { pts.iter().map(|&p| eval(n, p).to_bits()).collect() };
    let mut read = 0;
    for (name, node, changed) in bar_join_turn_scenes()
        .into_iter()
        .chain(soft_and_round_scenes())
    {
        let own = bits(&node);
        for (i, other) in changed.iter().enumerate() {
            let told = own
                .iter()
                .zip(bits(other))
                .filter(|(a, b)| **a != *b)
                .count();
            assert!(told > 40, "{name}, change {i}: {told} of {}", pts.len());
            read += 1;
        }
        if name == "twist_stop_no_angle" {
            assert_eq!(own, bits(&SdfNode::box3d(1.0, 2.5, 0.5)), "{name}");
        }
    }
    assert_eq!(read, 15);
}

fn far_hashes() -> Vec<(&'static str, String)> {
    far_scenes()
        .into_iter()
        .chain(added_length_scenes(0.125))
        .chain(
            bar_join_turn_scenes()
                .into_iter()
                .chain(soft_and_round_scenes())
                .map(|(name, node, _)| (name, node, near_grid())),
        )
        .map(|(name, node, pts)| (name, hash_node(&node, &pts)))
        .collect()
}

fn corpus_hashes() -> Vec<(&'static str, String)> {
    let pts = grid();
    corpus()
        .into_iter()
        .chain(nan_scenes())
        .map(|(name, node)| (name, hash_node(&node, &pts)))
        .chain(far_hashes())
        .collect()
}

#[test]
fn tree_evaluator_bits_match_recorded_hashes() {
    let got = corpus_hashes();
    if std::env::var_os("ALICE_SDF_PRINT_DET_GOLDEN").is_some() {
        for (name, hash) in &got {
            println!("    (\"{name}\", \"{hash}\"),");
        }
        return;
    }
    assert!(!got.is_empty(), "the corpus is empty: nothing was compared");
    let (missing, mismatches) = compare(&got, GOLDEN);
    let rows: Vec<String> = got
        .iter()
        .filter(|(name, _)| missing.iter().any(|m| m == name))
        .map(|(name, hash)| format!("    (\"{name}\", \"{hash}\"),"))
        .collect();
    assert!(
        missing.is_empty(),
        "corpus nodes without a golden entry (re-pin):\n{}\n{} golden mismatches:\n{}",
        rows.join("\n"),
        mismatches.len(),
        mismatches.join("\n")
    );
    assert!(
        mismatches.is_empty(),
        "{} golden mismatches:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
}

/// ALICE-Law G11 canary: the comparison above fails when one recorded hash is wrong
/// (its first hex digit changed) and when a node has no entry, so a comparison that
/// accepted any hash could not pass the golden test
#[test]
fn checker_rejects_a_wrong_hash() {
    let got = corpus_hashes();
    let (missing, mismatches) = compare(&got, GOLDEN);
    assert!(missing.is_empty() && mismatches.is_empty());
    let (name, hash) = &got[0];
    let flipped: String = hash
        .chars()
        .enumerate()
        .map(|(i, c)| match (i, c) {
            (0, '0') => '1',
            (0, _) => '0',
            _ => c,
        })
        .collect();
    let wrong: Vec<(&str, &str)> = GOLDEN
        .iter()
        .map(|&(n, h)| {
            if n == *name {
                (n, flipped.as_str())
            } else {
                (n, h)
            }
        })
        .collect();
    let (missing, mismatches) = compare(&got, &wrong);
    assert!(missing.is_empty());
    assert_eq!(mismatches.len(), 1, "{mismatches:?}");
    assert!(mismatches[0].starts_with(name));
    let without: Vec<(&str, &str)> = GOLDEN.iter().copied().filter(|(n, _)| n != name).collect();
    let (missing, mismatches) = compare(&got, &without);
    assert_eq!(missing, vec![(*name).to_string()]);
    assert!(mismatches.is_empty());
}

/// `alice_sdf::SEMANTICS_ID`, the identifier of the arithmetic the hashes
/// below were recorded with (alice-det-math 0.4.0)
///
/// The per-node hashes only move when a law this corpus exercises changes bits;
/// this pin moves when any kernel of the dependency does, including one no
/// corpus node reaches (0.4.0 changed `atan64` / `atan2_64`, which no
/// evaluator path calls, and every hash below stayed put). A failure here is a
/// dependency move: re-check the table, then re-pin both with the CHANGELOG
/// saying which `alice-det-math` the crate now evaluates with.
// alice-det-math 0.6.1 at 8c4c9132 (a2a11b9b… with 0.5.2 at 2d01c63f, a2e46794… at 39507d1b,
// 85e08846… with 0.5.1); every hash below stayed put with the move from 2d01c63f
const SEMANTICS_ID_HEX: &str = "6fc214e924c53557f33775df51f1f8dfe2f246d67a9e493d6fb5837d999022f2";

/// The identifier `alice-det-math` 0.5.0 published, which 6.0 exposed as this crate's own: no
/// longer a recognised previous one (2d01c63f moved `sin` / `cos` from `2^13` on and `hypot` of
/// two subnormals, which the far-scene rows of `GOLDEN` show), so data stamped with it is refused
const PREVIOUS_SEMANTICS_ID_HEX: &str =
    "135c407d4249c1c200e4d1be79a12e848ce5c355fc3a918da965849e697ef000";

#[test]
fn semantics_id_matches_recorded_hex() {
    let got = alice_sdf::SEMANTICS_ID
        .iter()
        .fold(String::with_capacity(64), |mut s, b| {
            use std::fmt::Write;
            write!(s, "{b:02x}").expect("writing to a String cannot fail");
            s
        });
    assert_eq!(got.len(), 64, "SEMANTICS_ID is not 32 bytes");
    assert_eq!(
        got, SEMANTICS_ID_HEX,
        "alice-det-math SEMANTICS_ID moved: the dependency's arithmetic changed"
    );
}

#[test]
fn the_det_math_0_5_0_identifier_is_refused() {
    let id: [u8; 32] = core::array::from_fn(|i| {
        u8::from_str_radix(&PREVIOUS_SEMANTICS_ID_HEX[2 * i..2 * i + 2], 16).expect("hex")
    });
    assert!(
        !alice_sdf::PREVIOUS_SDF_SEMANTICS_IDS.contains(&id),
        "alice-sdf lists alice-det-math 0.5.0's identifier as a previous one"
    );
    assert_eq!(
        alice_sdf::check_sdf_semantics(&id),
        alice_det_math::SemanticsCheck::Mismatch
    );
    assert_ne!(alice_sdf::SEMANTICS_ID, id);
}

const GOLDEN: &[(&str, &str)] = &[
    (
        "sphere",
        "95671da687da423b84989c3a4f5b14f2ff7aecf4f8c29c05a070489dfea89a07",
    ),
    (
        "box3d",
        "43b86a346c5a72263761b0fabac74070e7997e9468f9481fc38daa6210d9bad0",
    ),
    (
        "cylinder",
        "e3fdeacbbd73c2037217e458d214d325522384b349276bfe3b3c0b6aad32351e",
    ),
    (
        "torus",
        "0e86169462f01a53fb296a289917ccf51fe448a7d86039d1aa6ba8045f44c1a7",
    ),
    (
        "plane",
        "51da8b0ea90bb3d46502b0b20c8413b4c446e1ee5462f0dde7bff237cd25ecb8",
    ),
    (
        "capsule",
        "80f30777eb03d4d7af296e9348cfe49a1be5c7240386407a45d4493853733876",
    ),
    (
        "cone",
        "2b075e2c0cc42a32e2d73a13387e8b275f43e0509140147dfc2db0f3ee948cb6",
    ),
    (
        "ellipsoid",
        "69ee1ed9891a59ed6684e08928ff9d17e9f8d22a785e31bdcf7baceed75c1b69",
    ),
    (
        "rounded_cone",
        "ed953c74749bfcf9681ace1add8ea06f48ecac152ae9f0ddea4ca57bcddb60bc",
    ),
    (
        "pyramid",
        "80e4d699f7f37bdaf0521763cb19985b6ae309a07885a6234aa0d5c57d5bcfef",
    ),
    (
        "octahedron",
        "5e8a09c50e037a5276bdbf7a32b716708ac10e649c5800d581ce85cf4ef62529",
    ),
    (
        "hex_prism",
        "a48ff35c765eaf19d0e8125347a206794874dc27a14e2558b9f7b3ed46e771b6",
    ),
    (
        "link",
        "4d85476c3e037fa96258821bc32076011fd54fdc9bb904249ac617758dfede23",
    ),
    (
        "rounded_box",
        "1e734b8cb70f6e16ea1d5d0ba43e487ae5ec8c44a5a88f2b10ed6c5c64977caf",
    ),
    (
        "capped_cone",
        "c3865efda23996324d6ff63f447dbdcce453ee3e030e8b7857b7151940d6daac",
    ),
    (
        "capped_torus",
        "0758c39ae574ff3727172490209df6a8029b3bb1562aa8de4623aff694a24057",
    ),
    (
        "rounded_cylinder",
        "a2b3cfe9701cac5ee51cda15c8d006eb40e16d7bc022a45b929f276eab6de295",
    ),
    (
        "triangular_prism",
        "662882dfc3a1a71bdbf62899597501958270567ae62f5d3734d57407497e3867",
    ),
    (
        "cut_sphere",
        "2265f5d5b1067984d940e3959dbdd42e0a5fcc2648a655d4d095b0fce8acadcb",
    ),
    (
        "cut_hollow_sphere",
        "e2a902a394068550c4e4e0709b9a91d0da018d251e06d5888b1d201889b05646",
    ),
    (
        "death_star",
        "68967919248821854dc11e7d492b57e11acec4c1fc65c10d86bc87e8f3347ed8",
    ),
    (
        "solid_angle",
        "57cae34999d8f15844def0db80f9a9cb28dad994c43faf173f153fd48af762a5",
    ),
    (
        "rhombus",
        "4d73a1137f409c0c54662f746a88cc3a3f0c425b775c19ad5a943d69ab10aa88",
    ),
    (
        "horseshoe",
        "f1c8edecd5f98553195a6a365e52503d371fd749ca408836f093331df02d157b",
    ),
    (
        "vesica",
        "85b7cb7de45ce1b5df46e7e9130656dd10b79afb76256c416cdfc11e000fffa6",
    ),
    (
        "infinite_cylinder",
        "77e2d6a8ed71e4cc94c31de253bb82504dc3337654d2dfb9a8de7855f4145086",
    ),
    (
        "infinite_cone",
        "bdf4e4c3328d2780a0334171908caedf346efca0f30c970fd1d329ff5580369c",
    ),
    (
        "gyroid",
        "49dd641085744bd4625035b3915044775639709ec613f9b7fd620e1c805bf130",
    ),
    (
        "metric_ball_cube",
        "2bd2d0cbb982cad88fb13aa90b4a90a0321cfc83ac074d70fca778a791817509",
    ),
    (
        "metric_ball_octahedron",
        "d8d7bbf923d9853c1545c0e275ab75efa1b49a04ae5e5742788bacd19b8437f7",
    ),
    (
        "metric_ball_mix",
        "865c3236825be98605bcbb1743924a9dd44ce6ed19a33a48d2514123bd464b9c",
    ),
    (
        "metric_blend",
        "c072fb77ad023604e1251888c06a4a02cf8165686e277ec30af81ad433c545d4",
    ),
    (
        "heart",
        "a67b187d36dd9f427377a9dc272868df3c321448849b543cf3f7436e9d3704a1",
    ),
    (
        "tube",
        "1fa7803d3ec8b1c6ce737e11ee6381a9353c5c2e9372f72bc3cab015b17e41a1",
    ),
    (
        "barrel",
        "3cffb02ab1b74de4cffa268fe5a337c881a294afc00ad430e09df0d8047c14df",
    ),
    (
        "diamond",
        "eb39a2de5fc187ea931787b107edbf34f1c40faa6ad767a0cbe39fd7208b0e6f",
    ),
    (
        "chamfered_cube",
        "c56745560cb0437da12aa459ef998fc4c9f16bf69ce3f2b0395c9f90e7fa04e0",
    ),
    (
        "schwarz_p",
        "b24e2bca040c51dd12a36b4ef3bb820e1106bab904ff476b1eac5fffeea4f6f4",
    ),
    (
        "superellipsoid",
        "ee4eafa6f8694b19035974bb4687898f6960d0392de1973ffb52a486e3d0e595",
    ),
    (
        "rounded_x",
        "5fd8084d8da7ae11ec85e5ab4b732dda8abf12733d75788f50a14f8b1c5948de",
    ),
    (
        "pie",
        "1c6f49ca5ab479d8b53fec709aa29acff25f80abd245df6f05c442abedf3b3d3",
    ),
    (
        "trapezoid",
        "c4651f1c2a0dda3397f4368a94e80a7f673118447d01d1a45db075d539978418",
    ),
    (
        "parallelogram",
        "82a7bc5ec3ef08777d5401238e375b476dc36946b64eb2e9373c3ca514aa3db3",
    ),
    (
        "tunnel",
        "1bf5519b0e7decaffe32ec62bf56d5a51feedef3a563e25e9e2a7595537c0327",
    ),
    (
        "uneven_capsule",
        "a9464819876366aa00cae174aff76bea76f5c270829aed4fcfd144929d3e5c27",
    ),
    (
        "egg",
        "c9f2ca92eb08e5bc4023ccd65284677999fe49ef075c9b12695d156224736ede",
    ),
    (
        "arc_shape",
        "1624f424767bd4da0056c205ad0c4eb8e20ae80f1a9f45aee48ae5b3ea48734d",
    ),
    (
        "moon",
        "ee25b26a21854800e9a3e2a64b5b57ba2c97bdd7ab9451338e39736db01dab98",
    ),
    (
        "cross_shape",
        "33aba9a8d248373788ed56a5bc1d874cd7254be1d889eaae482d2cf866ce24c2",
    ),
    (
        "blobby_cross",
        "55160ecb2dad3122acdb48ccc6797374002b8cbafbb524621de3501cf30d9077",
    ),
    (
        "parabola_segment",
        "d50caf335ea24d510b72e2d239299e00ccdae2992f3f4cecaa6aefc1be5ff55c",
    ),
    (
        "regular_polygon",
        "45ffd8298c9d28fe96f943e067da27ba64842685a55338e56283855dfb2449db",
    ),
    (
        "star_polygon",
        "c94743d37195ce65bd0283412e1fc06f1729f7d541ca24d2987277da28a1c10a",
    ),
    (
        "stairs",
        "e932b908e384a0b72f9e617d7e61c6eb142de0924e7bb55c8a37210c3fc5dfbf",
    ),
    (
        "helix",
        "1ffa278889d2fbe0af505056a94e047f2d1c62fb6e063c349db967696bdf182f",
    ),
    (
        "tetrahedron",
        "a22f351ad188015125c4181baa4492c352f0092cf4de025830cb08e8ac86e66d",
    ),
    (
        "dodecahedron",
        "15ce6fb7c34b040af7bcd6900b04870af660b0202727d45f297c5ada4a7a47ab",
    ),
    (
        "icosahedron",
        "9819a3ab282d19c5bdfed657816d1c25b4f60cbf0908976dcc734903eef0a0c9",
    ),
    (
        "truncated_octahedron",
        "4aef838e0f459031e80ba456fcffd7a8cacacb923754c979053532b9ccd3a09d",
    ),
    (
        "truncated_icosahedron",
        "8ab9db52bdb86719cb43e3d712a93728852e6255d54af7b4eaa79e5128b625b4",
    ),
    (
        "box_frame",
        "4d72fdcfca1cb69a789c818dca6e323b060387592f7c44ad3d9be1264a1d9c11",
    ),
    (
        "diamond_surface",
        "b8826c533721e3c6fe8d9301d3a7510162638f3f5de1d95117f1eddbf1193085",
    ),
    (
        "neovius",
        "6377ac406ae00bc2fa467dbd2185c45efeef017c1b5c06182abf0b81470eb6ed",
    ),
    (
        "lidinoid",
        "e00200c0d4b178d4a8e5e03171c4bd72b42b69b8cb012c4da236ea2210b6e8f6",
    ),
    (
        "iwp",
        "91a03ee9b69344d3470440654dc974c41586a9f00617115e10966c9e729617fb",
    ),
    (
        "frd",
        "9f4237fe0e9f2c93bec8eb00480f842c23ea395acd9c96ed4fbb6952895fa05d",
    ),
    (
        "fischer_koch_s",
        "6b86df32134fec45d2ab523415fa97caf331f762694f8049bd907f93b5de1d3b",
    ),
    (
        "pmy",
        "2fd6e5edc89436d741b241ddcee5dbecac31a2e8ee5f781e086d49256bdda327",
    ),
    (
        "circle_2d",
        "42b0ea9ae425ba183bef4c58c7ce46b88eef07d07149bf52188eac0f6f0456e1",
    ),
    (
        "rect_2d",
        "a9862db5c3cbd81f28a228e02b1f61025717ed4982cb12507e5cc0980b30ef4b",
    ),
    (
        "rounded_rect_2d",
        "ebce17563e623ab06e23ccb19079951be5f03a26d5b16152de3a169d92069b87",
    ),
    (
        "segment_2d",
        "61019c46aa1a375ccdf1f68e80cfefde74e820d8c639fe511b01e5677af1b4bf",
    ),
    (
        "polygon_2d",
        "67c7e75519deb3b0b4108a96d57984d679ff8c869457f9980e2905a5b5b8c62d",
    ),
    (
        "annular_2d",
        "9faa98ad04fe5f7261cf717146000b9bc994f11dd898bd131cd7b9a789a737db",
    ),
    (
        "union",
        "c0a01e660b79e7f23d94b40909bb0e59c916f50eb2802cae57a1013a6fd9754f",
    ),
    (
        "intersection",
        "6de0ff023f971e1227c0a71b21e579ed9f9f7a5bfb72908262257cc70da2d89e",
    ),
    (
        "subtract",
        "c54f783ed76016ee36bb6ab9f0134c4c473825a6c44196d7b7ab883aa16a3188",
    ),
    (
        "smooth_union",
        "c56c2d94553f4cbe6515f19c53fe06be27407752187f293b7f9dcdb6fa2fbf10",
    ),
    (
        "smooth_intersection",
        "21b0068b022130c436f29c55a3aad4146a4928cd058eefcc7a3cbc64c76591c4",
    ),
    (
        "smooth_subtract",
        "dacb8177daabac943b22308e524fca37e7f78bf29f19eadb12c800d34f180a5e",
    ),
    (
        "chamfer_union",
        "02af369b18704c0801e2250638121da0c15aab6dc8a6dd90268488fc6f7358f8",
    ),
    (
        "chamfer_intersection",
        "f7bdc205635eeff83e15de6806754b3072b63470f8c0204924db8911c49737be",
    ),
    (
        "chamfer_subtract",
        "a96f54e0be885c8fc69367cfe780b7960f459b4d0757853f55d0252be3c97e4e",
    ),
    (
        "stairs_union",
        "ed3776e9e7caf68142c13835251ea1b89b66f98984072a36609c398591e3c09b",
    ),
    (
        "stairs_intersection",
        "0813c4a5f16e01fca9c2c7abab758d2e3ebaaf1eb78b3643aa22e4eb8fabdbaa",
    ),
    (
        "stairs_subtract",
        "0f2930fdf5e85a0eeef4caf15577b7b0e52349497d4e61e56629674d4aec8ae5",
    ),
    (
        "xor",
        "3a04fb3b774241cf5448e168bd08a1c9f141024df8906747dc5794d108014ba1",
    ),
    (
        "morph",
        "ca424ea3735c33523665a1985d97533b61c32b5a8b7352afb839495b50242d21",
    ),
    (
        "columns_union",
        "51119ec4021218ba7f5849d646c7f753393bd31e767cf10fbed148ffb004f942",
    ),
    (
        "columns_intersection",
        "8b9383f369431b5df59e0b67af92bf0234d59d80b82d24b0baed796ec614695b",
    ),
    (
        "columns_subtract",
        "74d75023b6baabc866c8a359228c0034a0eb66e07ca80ef06c04f3588b4a02a7",
    ),
    (
        "pipe",
        "0dbc7a89d7bfbf27215808d8dde85b4b6f05138530b7d02c7555a1eea3d77d52",
    ),
    (
        "engrave",
        "2d19d9df4149596837a5cced685edf7a5f76cac69e40dc5babcac5f2c9ca2aec",
    ),
    (
        "groove",
        "4d6fa259ed8d24bf56ef7f3d1344e83a09579a92cdc18d4a80c7956042b4251c",
    ),
    (
        "tongue",
        "2066447f735204276b24197af40a9254ec2190371ebf2f079cdab2a07e89ecf9",
    ),
    (
        "exp_smooth_union",
        "233ae62afb6e4c96421f26ec7cd42cebe0b150ab66a165eba4984cee65410327",
    ),
    (
        "exp_smooth_intersection",
        "ffdd80e42eba857624efe3223d6037b3a7585f15ba20cddc59532cd2e11fb12f",
    ),
    (
        "exp_smooth_subtract",
        "657193dc3aec2b05d0289ea7016a483a77f9f965085a703c79be915471fc5261",
    ),
    (
        "smooth_blend_circular_union",
        "7bf7e1afb075cae105da42c98ce68e9d9ff4865a21e5500af7a4e9ef2e17215d",
    ),
    (
        "smooth_blend_circular_intersection",
        "397f3e55924a3a6cee99b4e609da19e3c4b44e917b836bbe3223a90faeb56975",
    ),
    (
        "smooth_blend_circular_subtract",
        "b1c08c6af8daac4cb87dd0711f454fcc3da649f471b90aae4fb328a1eea7cd4b",
    ),
    (
        "smooth_blend_quartic_union",
        "32795017b0e39df8d432baff769a3298003aeab76856c396629c2663dfb7dde6",
    ),
    (
        "smooth_blend_quartic_intersection",
        "12c268d2fbbc390a21e9107b1c023f73db7278730ac51c088f3e71ba6df5839d",
    ),
    (
        "smooth_blend_quartic_subtract",
        "dbe3fe5a2aaeabfdfd55d3c62ff22a468d86d453560ffc5f1fba4e5ee2d440be",
    ),
    (
        "smooth_blend_sigmoid_union",
        "d023ac3cce49e898ca8b5739f0763d41215d98e14b512368fb226f822fd337c9",
    ),
    (
        "smooth_blend_sigmoid_intersection",
        "662b75fad0d4843b7bf4d492dc29600e8cf0b168a1f5753cb17e3acdb0ae37ae",
    ),
    (
        "smooth_blend_sigmoid_subtract",
        "f8a3d7dd43748f68d794f2fb154cdc81523ebf81096c3db978f2d9ef500ab6cc",
    ),
    (
        "smooth_blend_cubic_union",
        "b3ff01d4d1d5456238428ac64bdab663a824615f46cbd36aaf47d0d302571db9",
    ),
    (
        "smooth_blend_cubic_intersection",
        "998b0413ee1ad3d20e60fa2229f71694a5b13177989fde4f4e0a76fd141a51b8",
    ),
    (
        "smooth_blend_cubic_subtract",
        "a7685fbcae1c873d955a68196b4fe1206a144d6aaa9ca63c84bf7f35a0f30a08",
    ),
    (
        "smooth_blend_quadratic_soft_fifth_union",
        "3bce7e9cf1531acf549652015343c7a8a204e6910de8378cb12c4a482e9d8614",
    ),
    (
        "smooth_blend_quadratic_soft_fifth_intersection",
        "dfdc83ffc065db198dbd37a9cbfecbef983dcff176ccd5ce22e3e41c11b8b97b",
    ),
    (
        "smooth_blend_quadratic_soft_fifth_subtract",
        "3b9992b83a6788f2e6f55df4069fc93581f21e03919f90a378361dff0295ad96",
    ),
    (
        "translate",
        "0cc45d8562b4c872bf3ff6e9dba6cc54bb1442c5eb63f37066aba261587e33ef",
    ),
    (
        "rotate",
        "3eb60144fe37ad5f9a89039657f39c2fb0bb0ae547c6d0001f768b7bd667d431",
    ),
    (
        "scale",
        "b28922d54fcf9bb192a928008f957cb917fecc494d588422628e49f4010cbbfd",
    ),
    (
        "scale_xyz",
        "af77db57ccc8d30fdb3872490ef9bef55504d4e87729774f8cf4879694131b4e",
    ),
    (
        "scale_xyz_interior",
        "7d84b2615bc0c9ec9616c8243f7deace0d51953a78d86fef3cbaaa039ffb4b39",
    ),
    (
        "projective_transform",
        "43b86a346c5a72263761b0fabac74070e7997e9468f9481fc38daa6210d9bad0",
    ),
    (
        "lattice_deform",
        "41bbdf881feb357c120c4986cd16f214515b9ce5921cee9067b3342b8d80b5cc",
    ),
    (
        "sdf_skinning",
        "43b86a346c5a72263761b0fabac74070e7997e9468f9481fc38daa6210d9bad0",
    ),
    (
        "grid_warp",
        "b4ffba3cf8d89dbc35b083b95725176797ed2d3876691f159bae43e0dff5630c",
    ),
    (
        "bell_pull",
        "ab95d4cad25d2f2e9da762a95a05c7ae4d515fc572fb7c9a76f9e731ac64c146",
    ),
    (
        "pose",
        "ef8a58c351ca0999bb0bd2f3adbfc3e358f363bb882ccc510f1c46619524a00e",
    ),
    (
        "sdf_skinning_two_bones",
        "b6ecdcaa34bd4cfcfde568a2f4be1849960e23f4712d8561e97bc0e835bb9be3",
    ),
    (
        "twist",
        "9d468c4206d439098ed0eccaac2dceefb0972f2ae08e7ce96f26e38859ea0ba7",
    ),
    (
        "bend",
        "733d510c1990c12857c1a5be66480d8306e309865fd9507a807d2b863741592a",
    ),
    (
        "repeat_infinite",
        "02a339ec31cffceff7fdcdafbecd0de9394f8d22680c6354cfe746d49402a901",
    ),
    (
        "repeat_cells_mirror",
        "0dd2935612a3af29a96035ac15b80267ab8af4b3509e05f4ff5879e37d5b47c0",
    ),
    (
        "repeat_cells_finite_mirror",
        "e467cd32a2a5670ee10b81218c8f4e4af9a15d21d3a787127ca1bfa39132bb6b",
    ),
    (
        "repeat_cells_finite_plain",
        "2db5a25c7cc78f988f324b293f021a424977d7933801fb0fab7eb47153a7eee9",
    ),
    (
        "repeat_finite",
        "ff97282df31b2308f7d0970bd096b9cd48fd2da60131d1abf866c06c49e99a72",
    ),
    (
        "scale_exp_smooth_union",
        "0c0edd396ff4b84701c4e009832390dfbee26c25d13784005e3c14ef09c13f98",
    ),
    (
        "scale_smooth_union",
        "e8d0818de5571fea0f62ab44ef1aa9fa516638732915c0f33fc48ef45f48a2e8",
    ),
    (
        "scale_chamfer_union",
        "652ffa4318e6a45110b2234796d57e02b52a0bdbaa9f9c489e50ab64b6f41b52",
    ),
    (
        "scale_stairs_union",
        "2f424f3b6e32097fe4d80dd2a1cc997aad9dcc0f63012c39492fadae3fa738f0",
    ),
    (
        "scale_round",
        "f0dbb185347156feae84e98ebe0f084ab972832e74fb23ba50312be7bf7744a2",
    ),
    (
        "scale_onion",
        "b3b21b3c7e0a2b764dd916d58eb5ddae2cd111a213c16dd3351d441d430e7265",
    ),
    (
        "scale_xyz_smooth_union",
        "c2f16c72433e70323525d286731c64756748afd702cece6d0647593c8482c70e",
    ),
    (
        "scale_nested",
        "abe7eed855a0e4c534f257aa4bcf33240c765e809bdf7595b58adfe56a965541",
    ),
    (
        "exp_smooth_union_far",
        "d100e5537bb9473badbf732c7bcbd37a2f3b2522b7d00233770329c58fc5fd12",
    ),
    (
        "polar_repeat_7_offset",
        "d2a4f250b35e496afcc4b2d8d5238dd27e666c318aa6663e5f55742393a04811",
    ),
    (
        "repeat_finite_tie_translate",
        "2bd655bd5cbcaaeda24ee3883e1978d8c3a25ff04257031b5d4d70a596ee92dc",
    ),
    (
        "rotate_pyramid",
        "e0362087fc4005252e43bd53f103643678d4fd3df1818a0a11c3c1e784cbbccc",
    ),
    (
        "polar_repeat_nested",
        "bd21ca2a9a140842ab8437893a1aedb13cb079f9aa62f4151918c679fc2f4668",
    ),
    (
        "pyramid_base",
        "66f00dbc9a740ead43e6807c3000775cb43dc1c5ee347e5153d62d17a25b655b",
    ),
    (
        "repeat_infinite_offset",
        "729f6501f9423e0e71819c5dedafbeeb4c27a488226ce028b2ee217346fc7636",
    ),
    (
        "repeat_finite_offset",
        "8dec2cadb63a270aa445dcedf4a7aef901a65b6a172e65aef3dbe083cab1f5a1",
    ),
    (
        "noise",
        "25bbd6a8d0d9717634bc7a6c8f14bc1d248af688dbfda10a3288a42d69ab75fc",
    ),
    (
        "round",
        "be72ffa619d14b1a5d5011ed99f6d085162e851adb1596ec5ac8b705d8b0dad6",
    ),
    (
        "onion",
        "ff7661743203712c69d76d1b05e0a1028f7a36ef48ce0dd7b5d63b2051ef122e",
    ),
    (
        "elongate",
        "ec4c9c563d272bd4a1bde5f6490c06f0c865b3a31b9fd7daf9f020147c3fa35a",
    ),
    (
        "mirror",
        "b9ba3fb686e352af2be73d4b8e9eab8bdffb339b4b19efe6fc4f92758a912045",
    ),
    (
        "revolution",
        "c01b138c78d81f29c89ca343e32ca879a3e642709d53505d2aea14f808333754",
    ),
    (
        "extrude",
        "098837de9e694b793945ad3a898379b4c79b84a7c658d8ea48dac47afc218fdb",
    ),
    (
        "sweep_bezier",
        "dcc34097d512b7bcf759c3f983da09bf896f30cb5257e491dec04010dc0b7d98",
    ),
    (
        "taper",
        "b92cb6745b90ec58b79488cdb452a84e0b3553574728bec428e45154fab147a3",
    ),
    (
        "displacement",
        "8d988be63f5e4e9f75a456a4dcfcfbf49b4f1787d8443ce8359169753062bc7f",
    ),
    (
        "sine_displacement",
        "2d1b1d2256c172ff9f8b9be005fea5d95c2201c3890f9c18f8d0fa74cb3c33a9",
    ),
    (
        "polar_repeat",
        "1df618eac60e782a98b502776e89af278a0f6afba2bcf39fc978dbde1ccbcc88",
    ),
    (
        "polar_repeat_2",
        "3f82a885abd1d5dccabb4178cfd75a9d3b078a2c8fc5d567d84e7de30d7a07e5",
    ),
    (
        "polar_repeat_1",
        "e53315ab7af8b369874c5fbec803aa2a25d676c4a1dc2c1e409b1efa40ea4a51",
    ),
    (
        "octant_mirror",
        "3586d80c0be02987484d3d6c4589436afe7685081bd36e65db9ce9881666902f",
    ),
    (
        "shear",
        "403051a7ffc3a667081710828c3c8e587854e7989d659ab110f99ef2a5ffcf16",
    ),
    (
        "animated",
        "95671da687da423b84989c3a4f5b14f2ff7aecf4f8c29c05a070489dfea89a07",
    ),
    (
        "with_material",
        "95671da687da423b84989c3a4f5b14f2ff7aecf4f8c29c05a070489dfea89a07",
    ),
    (
        "icosahedral_symmetry",
        "d80b202897518937ba26e74f6dd17855835ddab212996bd3a48ecb999667a5b9",
    ),
    (
        "ifs",
        "95671da687da423b84989c3a4f5b14f2ff7aecf4f8c29c05a070489dfea89a07",
    ),
    (
        "ifs_scale_rotate",
        "f1cc285452542b2152442bda1eed4a0785659ec7a85e582f327a34c18764752b",
    ),
    (
        "surface_roughness",
        "684eb6377f1fe9c4f055077858bf188d6e55f3d87404171ec6b0b3dfe6d7ac9d",
    ),
    (
        "terrain",
        "2368282c5b971c2fc1759bb428b1326c46e092dd35a6ad95a8d8b4b4387218e9",
    ),
    (
        "heightmap_displacement",
        "d0fa80b194968ee14caa08cba5823319ff40fd41d7bf21c00255294daf4cc6ce",
    ),
    (
        "nested",
        "7b73b19c40cdace128e3d373bb8a334e072dcb464955818748b3fbcda0422c75",
    ),
    (
        "nan_union",
        "08d0aee508233868e9729276f6c8f3c2885bef383687240625dc81df8770be15",
    ),
    (
        "nan_subtract",
        "08d0aee508233868e9729276f6c8f3c2885bef383687240625dc81df8770be15",
    ),
    (
        "nan_pair_intersection",
        "93c0bc9f17a70ce2700ec245a89580ae6622ee59ab5e72cdf35a2bbc48fdda7c",
    ),
    (
        "heightmap_face_tie_band",
        "3acc35993d7fe8bf003c0bb4d2c46dbe7932516d0a15d8cfc7c291f972f675b5",
    ),
    (
        "twist_plane_below_2_13",
        "7fd43fd5396e0bf562926b6705a47427baa60913aa30025f9b5d0dc5a9d832e0",
    ),
    (
        "twist_plane_from_2_13",
        "c452dd9cad2cf1eef7585b3644f50d63fbfdf91bdbfd09287d18c331a76f2cb4",
    ),
    (
        "infinite_cylinder_r0_normal",
        "a46ef0bdb3b688dfdf62392950f9a1b421e7f38bacd4f7c7db94bf8d9a9bb760",
    ),
    (
        "infinite_cylinder_r0_subnormal",
        "9f648ada5d9fdfc89282d8e4f9cd659b6df83ece847148c3ae83fa33bc31f1c9",
    ),
    (
        "loft",
        "6258dee5099a782ffff6963c7ea7a572bac024bbeeb4e4861758375adba7bcbe",
    ),
    (
        "loft_curves",
        "2b0407e8a915d5d90b720ffe0e0c0752b35625e890ce7dd762e4a4fd41a1c9aa",
    ),
    (
        "loft_nofade",
        "57a5d5c9944234eebcd91f0ec8b45f68119f83006e6a4d1c9b125e2a01d0c113",
    ),
    (
        "loft_faded",
        "23cc904f280eb82037ed5bdb95313df50888520ca2c3265b84d9951bc53ab2f4",
    ),
    (
        "section_stack",
        "c6d1cf4949339cd4173b3d8a049360b91c909731217c6f5dceed63a1c14551f4",
    ),
    (
        "smooth_section_stack",
        "6a55c1a969935742641734035df5eb9d74b5d10905276b2197ab355fc7a1c3fe",
    ),
    (
        "branch_join_added_length_sides",
        "683a9eb3416835420a1e7d1ac405974b5cea0e0601e84df22095f872792c81a0",
    ),
    (
        "branch_join_added_length_cleft",
        "7e130e19073651842478fea92c6ba4573fba0803d0c1d6e58dcc900ad4acc90f",
    ),
    (
        "join_around_added_length",
        "7e130e19073651842478fea92c6ba4573fba0803d0c1d6e58dcc900ad4acc90f",
    ),
    (
        "profiled_bar_one_place",
        "a490cb08cec58669793de7feb96cbf928719a95ee490f7a6a091aecebc60893b",
    ),
    (
        "profiled_bar_one_place_stretched",
        "056894d9bf4e7a7e5a7b77fb1dce181743940f6133a5304497d77a03ebbdeab2",
    ),
    (
        "profiled_bar_straight",
        "1b2112eb1876e3a4043b04aa7255e3a33012fdb978f9dd026ec0e2828e16735d",
    ),
    (
        "profiled_bar_straight_eased",
        "d51b38d5ebba1f370aab93e900f957b35c052c278e405d594a22e2828db0a3d7",
    ),
    (
        "profiled_bar_flattening_eased",
        "ace6df2e2842d87a3bc3446bf538cc37d562fbf1f8125677410e50418d1ed178",
    ),
    (
        "join_around_least_width_and_swell",
        "fb65d1422c64fa24da71c28f31fe71dcbea4b29900b19ce2622e724162d340db",
    ),
    (
        "twist_stop_no_angle",
        "bc5df7d8a5998121f7bd6ac0b080238c4f8552e809b370395d507d0cfe099de0",
    ),
    (
        "ellipsoid_beside_middle_plane",
        "ff1ccabd0da5869f342922b721ae84bfb49ab63c7954b12602e99a3f8af01328",
    ),
    (
        "bent_section_stack_soft_far",
        "5b96017b3484509fd514879ac9dfc0b6f85c7c1fcaae8a7b34e8b2f12a7d1f45",
    ),
    (
        "join_around_round_bottom",
        "d422d6303e4159b23ba90cadf800c6f53159d1a1ffb74bf629079fbd2572690f",
    ),
];
