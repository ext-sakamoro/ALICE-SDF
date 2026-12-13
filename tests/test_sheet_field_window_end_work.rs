//! The work the window-end sample adds to a ray that misses, counted without the device.
//!
//! The march samples the end of its window: the last step is cut at `tmax` and checked like any other step before a
//! miss is returned. A ray that hits stops at its crossing and never reaches that sample; a ray that misses runs one
//! more march iteration, at `p_end = o + d * tmax`. That iteration ticks the per-ray work counter:
//!
//! - 1 for the step loop;
//! - the union's BVH walk at `p_end` (`eval_union`): 1 a visit, and in a leaf 1 for each entry looked at plus 1 for
//!   the loop's end test when the leaf holds fewer than `SHEET_BVH_LEAF` entries;
//! - 0 for the live-sheet walk, which returns before its loop when `p_end` is outside the root box;
//! - 1 for the live loop (no live sheet: it ends at its first test) and 1 for the copy loop (the same).
//!
//! This file replays the union's walk on the field's own flattened BVH (the words the device reads), counts its ticks
//! by that rule, and asserts the total for each missing ray of `test_sheet_field_graze_budget.rs`: 3 + 253 = 256,
//! the amount by which those rays' work exceeded the table measured before the window-end sample. The walk's
//! pruning compares box distances; in this scene every sheet box holds `p_end`'s z and has the same x and y extent,
//! so every box is at the same distance, bit for bit (asserted), and the count does not depend on how the device
//! rounds the distance.
//!
//! The tree, derived from `BvhNode::build_over_boxes` before the walk is counted (the test prints it and asserts
//! it): every box is 16 x 16 in x and y at the same place, and sheet k spans z `[z_k - 0.993, z_k + 1.007]` with
//! `z_k = 0.01 k`. A node splits when it holds more than `SHEET_BVH_LEAF` = 4. Its entries are sorted by the centre on
//! the longest axis; along x and y every centre is equal and along z they already ascend, so the sort leaves the
//! order as it is (an already sorted slice is returned unchanged) and every node holds a run of consecutive sheets.
//! The split is the SAH candidate of least cost among `mid = b n / B`, `B = clamp(n, 2, 16)`, `b = 1..B`. With
//! `m` consecutive sheets the z extent is `2 + 0.01 (m - 1)`, the x and y extent 16, so the cost is a constant plus
//! `0.64 (mid (mid - 1) + (n - mid) (n - mid - 1))`, least at the candidate nearest `n / 2`:
//!
//! - 100 -> 50 + 50 (candidate b = 8 is 50), 50 -> 25 + 25 (b = 8 is 25);
//! - 25: candidates 12 and 14 around 12.5; 12 costs 288, 14 costs 292, so 12 + 13;
//! - 12 -> 6 + 6; 13 -> 6 + 7 (6 and 7 cost the same; either order gives one 6 and one 7);
//! - 6 -> 3 + 3; 7 -> 3 + 4 (the same tie).
//!
//! So each 25 is 8 leaves, seven of 3 and one of 4: L = 32 leaves, s = 28 of them under 4 entries, L - 1 = 31
//! internal nodes. The walk visits every node (every box is at the same distance, so no subtree is skipped): 3 visits
//! an internal node (down, back from the left, back from the right), 1 a leaf, and 4 entry-loop ticks a leaf (3
//! entries and the end test, or 4 entries): 3 x 31 + 32 + 4 x 32 = 253.
#![allow(
    clippy::unwrap_used,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

use alice_sdf::sheet_field::build::{level_from_fn, sheet};
use alice_sdf::sheet_field::{Sheet, SheetField, ValidRule, SHEET_BVH_LEAF};
use glam::Vec3;

const LEAF: u32 = 0x8000_0000;
const NONE: u32 = u32::MAX;
const TMAX: f32 = 30.0;

fn square(z: f32, half: f32) -> Sheet {
    let lo = Vec3::new(-8.0 + 0.013, -8.0 + 0.021, z - 1.0 + 0.007);
    let lv = level_from_fn(
        lo,
        0.25,
        [8, 8, 1],
        |_c, _e| true,
        |p| {
            let (dx, dy) = (p.x.abs() - half, p.y.abs() - half);
            vec![
                p.z - z,
                Vec3::new(dx.max(0.0), dy.max(0.0), 0.0).length() + dx.max(dy).min(0.0),
            ]
        },
    )
    .unwrap();
    sheet(vec![lv]).unwrap()
}

/// The scene of `test_sheet_field_graze_budget.rs`
fn deep() -> SheetField {
    SheetField::new(
        (0..100).map(|k| square(0.01 * k as f32, 5.0)).collect(),
        ValidRule::CellV1,
    )
}

/// The rays of `test_sheet_field_graze_budget.rs` that miss (index in its table, origin, direction)
const MISS_RAYS: &[(usize, [f32; 3], [f32; 3])] = &[
    (
        1,
        [-7.0, -2.5520484, 0.6362223],
        [0.932739, -0.36055, -0.0013063821],
    ),
    (
        3,
        [-7.0, -3.7878048, 0.75843745],
        [0.96755993, -0.2526406, -0.00064476667],
    ),
    (
        7,
        [-7.0, -0.9220914, 0.19609874],
        [0.89985186, -0.43619442, -0.0010622086],
    ),
    (
        15,
        [-7.0, 4.476365, 0.10405451],
        [0.9500032, -0.31223944, -0.00053506216],
    ),
    (
        24,
        [-7.0, -0.44085377, 0.49510592],
        [0.94426864, 0.32917544, -0.00050643896],
    ),
    (
        25,
        [-7.0, 3.6062777, 0.9360616],
        [0.94426864, 0.32917544, -0.00050643896],
    ),
    (
        28,
        [-7.0, 2.2779963, 0.31402582],
        [0.933188, 0.3593868, -0.0011174774],
    ),
    (
        31,
        [-7.0, -3.0389085, 0.67602223],
        [0.8955334, -0.44499296, -0.0011708236],
    ),
];

fn box_distance(p: Vec3, lo: Vec3, hi: Vec3) -> f32 {
    (lo - p).max(p - hi).max(Vec3::ZERO).length()
}

struct Flat<'a> {
    nodes: &'a [u32],
    leaf_entries: &'a [u32],
    parents: &'a [u32],
}

impl Flat<'_> {
    fn node(&self, i: u32) -> (Vec3, Vec3, u32, u32) {
        let n = &self.nodes[i as usize * 8..i as usize * 8 + 8];
        let f = f32::from_bits;
        (
            Vec3::new(f(n[0]), f(n[1]), f(n[2])),
            Vec3::new(f(n[4]), f(n[5]), f(n[6])),
            n[3],
            n[7],
        )
    }
}

/// The ticks of the union's walk at `p` (the shader's `eval_union`, step for step), and whether the walk ended at
/// the root; every sheet it looks at must be outside its box (the in-box branch samples the sheet, not replayed)
fn union_walk_ticks(field: &SheetField, flat: &Flat, p: Vec3) -> (u64, bool) {
    let mut ticks = 0u64;
    let mut rf = f32::INFINITY;
    let mut rk = NONE;
    let (mut at, mut prev) = (0u32, NONE);
    let visits = 3 * (flat.nodes.len() as u32 / 8) + 1;
    for _ in 0..visits {
        ticks += 1;
        let (_, _, a, b) = flat.node(at);
        let mut up = true;
        if a & LEAF != 0 {
            let first = a & !LEAF;
            for e in 0..SHEET_BVH_LEAF {
                ticks += 1;
                if e >= b {
                    break;
                }
                let k = flat.leaf_entries[(first + e) as usize];
                let sh = &field.sheets[k as usize];
                let d = box_distance(p, sh.lo, sh.hi);
                assert!(
                    d > 0.0,
                    "sheet {k} holds p_end: the in-box branch is not replayed"
                );
                let v = d.max(3.0 * sh.hc);
                if v < rf || (v == rf && k < rk) {
                    rf = v;
                    rk = k;
                }
            }
        } else {
            let (llo, lhi, _, _) = flat.node(a);
            let (blo, bhi, _, _) = flat.node(b);
            let (dl, dr) = (box_distance(p, llo, lhi), box_distance(p, blo, bhi));
            let (first, df, second, ds) = if dr < dl {
                (b, dr, a, dl)
            } else {
                (a, dl, b, dr)
            };
            if prev == NONE || prev == flat.parents[at as usize] {
                if df <= rf {
                    prev = at;
                    at = first;
                    up = false;
                } else if ds <= rf {
                    prev = at;
                    at = second;
                    up = false;
                }
            } else if prev == first && ds <= rf {
                prev = at;
                at = second;
                up = false;
            }
        }
        if up {
            if at == 0 {
                return (ticks, true);
            }
            prev = at;
            at = flat.parents[at as usize];
        }
    }
    (ticks, false)
}

#[test]
fn the_window_end_sample_adds_256_ticks_to_each_missing_ray() {
    let field = deep();
    let idx = field.index();
    let flat = Flat {
        nodes: &idx.nodes,
        leaf_entries: &idx.leaf_entries,
        parents: &idx.parents,
    };
    let (rlo, rhi, _, _) = flat.node(0);
    // the tree's shape, against the derivation in the file doc
    let nodes = flat.nodes.len() / 8;
    let leaves: Vec<u32> = (0..nodes as u32)
        .map(|i| flat.node(i))
        .filter(|n| n.2 & LEAF != 0)
        .map(|n| n.3)
        .collect();
    let l = leaves.len();
    let s = leaves.iter().filter(|&&b| b < SHEET_BVH_LEAF).count();
    eprintln!(
        "tree: {nodes} nodes, L = {l} leaves of sizes {leaves:?}, s = {s} under {SHEET_BVH_LEAF}"
    );
    assert_eq!(
        (nodes, l, s),
        (63, 32, 28),
        "the tree differs from the derived split"
    );
    assert_eq!(leaves.iter().sum::<u32>(), 100);
    let mut counted = 0;
    for &(i, o, d) in MISS_RAYS {
        let (o, d) = (Vec3::from_array(o), Vec3::from_array(d));
        // the shader forms p = o + d * t; with or without a fused multiply-add the count must be the same
        let p = o + d * TMAX;
        #[allow(
            clippy::disallowed_methods,
            reason = "test code: mul_add is the reference for a contracted o + d * t"
        )]
        let p_fused = Vec3::new(
            d.x.mul_add(TMAX, o.x),
            d.y.mul_add(TMAX, o.y),
            d.z.mul_add(TMAX, o.z),
        );
        for q in [p, p_fused] {
            assert!(
                !(q.cmpge(rlo).all() && q.cmple(rhi).all()),
                "ray {i}: p_end {q} is inside the root box, so the live-sheet walk ticks"
            );
            // every sheet box is at the same distance: the walk's compares are ties, not roundings
            let d0 = box_distance(q, field.sheets[0].lo, field.sheets[0].hi);
            for (k, sh) in field.sheets.iter().enumerate() {
                assert_eq!(
                    box_distance(q, sh.lo, sh.hi).to_bits(),
                    d0.to_bits(),
                    "ray {i}: sheet {k} box distance differs"
                );
            }
            let (walk, done) = union_walk_ticks(&field, &flat, q);
            assert!(done, "ray {i}: the walk did not end at the root");
            let total = 1 + walk + 1 + 1;
            eprintln!("ray {i}: p_end {q}, union walk {walk} ticks, iteration {total}");
            assert_eq!(walk, 253, "ray {i}: union walk ticks");
            assert_eq!(total, 256, "ray {i}: window-end iteration ticks");
        }
        counted += 1;
    }
    assert_eq!(counted, 8);
}
